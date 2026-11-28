"""Golden outputs of ocr_workflow.py: pure helpers plus complete OCR jobs run
by the unmodified Python OcrJobRunner against the native fake_llama_server
(its /v1/chat/completions answer describes the received PNG).

Usage (repository root, after a build):
  python tests/parity/generate_ocr_golden.py [--fake-server PATH] [--refresh-fixtures]
The fixture documents (tests/fixtures/ocr) are created once and committed;
--refresh-fixtures recreates them (changes their SHA-256 values).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from python_repo import python_repo  # noqa: E402

HERE = Path(__file__).resolve().parent
NATIVE = HERE.parent.parent
REPO = python_repo()
FIX = HERE.parent / "fixtures" / "ocr"
OUT = HERE.parent / "fixtures" / "golden" / "ocr.json"
sys.path.insert(0, str(REPO))

import ocr_workflow as ow  # noqa: E402


# ---------------------------------------------------------------- fixtures --
def _png_with_ihdr(path: Path, width: int, height: int) -> None:
    """A tiny PNG whose header claims width x height (decompression bomb)."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    raw = zlib.compress(b"\x00\x00\x00\x00")
    data = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    data += chunk(b"IDAT", raw) + chunk(b"IEND", b"")
    path.write_bytes(data)


def make_fixtures() -> None:
    from PIL import Image, ImageDraw
    import pymupdf

    inputs = FIX / "inputs"
    tree = FIX / "tree"
    docs = FIX / "docs"
    for d in (inputs, tree / "a", tree / "Z", tree / "empty", docs, FIX / "office", FIX / "textonly"):
        d.mkdir(parents=True, exist_ok=True)

    rgba = Image.new("RGBA", (40, 30), (255, 0, 0, 255))
    ImageDraw.Draw(rgba).rectangle([0, 0, 19, 29], fill=(0, 0, 255, 0))
    rgba.save(inputs / "rgba.png")
    gray = Image.new("L", (25, 20), 90)
    ImageDraw.Draw(gray).line([0, 0, 24, 19], fill=250)
    gray.save(inputs / "gray.png")
    pal = Image.new("P", (30, 30), 1)
    pal.putpalette([0, 0, 0, 200, 50, 50] + [0] * (254 * 3))
    pal.info["transparency"] = 0
    ImageDraw.Draw(pal).rectangle([0, 0, 9, 9], fill=0)
    pal.save(inputs / "palette.png", transparency=0)
    photo = Image.new("RGB", (60, 40), (10, 120, 200))
    exif = Image.Exif()
    exif[0x0112] = 6  # orientation: rotate 90 CW -> 40x60 after transpose
    photo.save(inputs / "photo.jpg", quality=90, exif=exif.tobytes())
    frames = [Image.new("P", (20, 10), i) for i in range(3)]
    frames[0].save(inputs / "anim.gif", save_all=True, append_images=frames[1:], duration=50)
    Image.new("RGB", (50, 70), (0, 200, 0)).save(
        inputs / "scan.tif", save_all=True, append_images=[Image.new("RGB", (30, 20), (9, 9, 9))])
    Image.new("RGB", (33, 22), (1, 2, 3)).save(inputs / "img.bmp")
    Image.new("RGB", (26, 18), (40, 50, 60)).save(inputs / "img.webp", lossless=True)
    Image.new("RGB", (37, 10), (0, 0, 0)).save(inputs / "fail37.png")
    Image.new("RGB", (38, 10), (0, 0, 0)).save(inputs / "empty38.png")
    _png_with_ihdr(inputs / "bomb.png", 20000, 6000)
    (inputs / "corrupt.png").write_bytes(b"not an image at all\n" * 4)

    Image.new("RGB", (12, 14), (5, 5, 5)).save(tree / "a" / "B.png")
    (tree / "a" / "c.txt").write_text("ignored\n", encoding="utf-8")
    Image.new("L", (16, 9), 7).save(tree / "b.jpeg")
    (tree / ".hidden.png").write_bytes((inputs / "gray.png").read_bytes())
    (tree / "noext").write_text("x", encoding="utf-8")
    (FIX / "textonly" / "readme.txt").write_text("nothing to OCR\n", encoding="utf-8")
    (FIX / "office" / "memo.docx").write_bytes(b"PK\x03\x04 not really a docx")
    ensure_rtf()

    def pdf(path: Path, sizes) -> None:
        doc = pymupdf.open()
        for index, (w, h, rotate) in enumerate(sizes):
            page = doc.new_page(width=w, height=h)
            page.insert_text((20, 40), f"Page {index + 1}", fontsize=18)
            page.draw_rect(pymupdf.Rect(10, 10, w - 10, h - 10), color=(0, 0, 0))
            if rotate:
                page.set_rotation(rotate)
        doc.set_metadata({"creationDate": "D:20260101000000", "modDate": "D:20260101000000",
                          "producer": "AutoTuner fixture", "creator": "AutoTuner fixture"})
        doc.save(path, no_new_id=True, garbage=3, deflate=True)

    pdf(docs / "three.pdf", [(595.276, 841.89, 0), (612, 792, 90), (300.5, 200.25, 0)])
    pdf(tree / "Z" / "x.PDF", [(144, 72, 0)])
    pdf(docs / "huge.pdf", [(10000, 10001, 0)])


def ensure_extra() -> None:
    """Fixtures added after the first set (created only when missing)."""
    import random

    from PIL import Image

    webp = FIX / "inputs" / "img.webp"
    if not webp.exists() or webp.stat().st_size < 1000:
        # A realistic lossless WebP; Qt's WebP plugin rejects tiny (tens of
        # bytes) lossless files, see FEATURE_MATRIX deviations.
        rng = random.Random(3)
        noise = Image.new("RGB", (200, 150))
        noise.putdata([(rng.randrange(256), rng.randrange(256), rng.randrange(256)) for _ in range(200 * 150)])
        noise.save(webp, lossless=True)
    gif = FIX / "inputs" / "anim3.gif"
    if not gif.exists():
        frames = [Image.new("RGB", (20, 10), c).convert("P") for c in ((255, 0, 0), (0, 255, 0), (0, 0, 255))]
        frames[0].save(gif, save_all=True, append_images=frames[1:], duration=50, loop=0)


def ensure_rtf() -> None:
    target = FIX / "office" / "letter.rtf"
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(rb"{\rtf1\ansi\deff0{\fonttbl{\f0 Arial;}}\paperw11906\paperh16838"
                           rb"\f0\fs24 Hello OCR fixture.\par Second paragraph.\par}" + b"\n")


# ------------------------------------------------------------ fake server --
def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class FakeServer:
    def __init__(self, exe: str, alias: str = "ocr-alias") -> None:
        self.port = free_port()
        self.alias = alias
        self.proc = subprocess.Popen([exe, "--port", str(self.port), "-a", alias], stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            try:
                with socket.create_connection(("127.0.0.1", self.port), 0.2):
                    return
            except OSError:
                time.sleep(0.05)
        raise SystemExit("fake server did not start")

    def stop(self) -> None:
        self.proc.kill()
        self.proc.wait()


# -------------------------------------------------------------- recording --
def norm_text(value: str, out_root: Path, port: int) -> str:
    # Plain paths and repr() paths (doubled backslashes) alike.
    for root, token in ((str(out_root), "<OUT>"), (str(FIX.resolve()), "<FIX>"), (str(FIX), "<FIX>")):
        value = value.replace(root.replace("\\", "\\\\"), token).replace(root, token)
    return value.replace(f"127.0.0.1:{port}", "127.0.0.1:<PORT>")


def norm_job_dir(value: str) -> str:
    import re

    return re.sub(r"AutoTuner-OCR-\d{8}-\d{6}(-\d+)?", "AutoTuner-OCR-<STAMP>", value)


def normalise(obj, out_root: Path, port: int):
    if isinstance(obj, dict):
        out = {}
        for key, value in obj.items():
            if key == "created_utc":
                out[key] = "<TS>"
            elif key == "elapsed_seconds":
                out[key] = 0
            else:
                out[key] = normalise(value, out_root, port)
        return out
    if isinstance(obj, list):
        return [normalise(v, out_root, port) for v in obj]
    if isinstance(obj, str):
        return norm_job_dir(norm_text(obj, out_root, port))
    return obj


def snapshot(out_root: Path, port: int) -> dict:
    from PIL import Image

    files = {}
    for path in sorted(out_root.rglob("*")):
        if path.is_dir():
            continue
        rel = norm_job_dir(path.relative_to(out_root).as_posix())
        if path.suffix == ".png":
            with Image.open(path) as image:
                files[rel] = {"png": [image.width, image.height, "gray" if image.mode == "L" else "rgb"]}
        elif path.suffix.lower() == ".pdf":
            files[rel] = {"pdf": True}
        elif path.name == "manifest.json":
            files[rel] = {"json": normalise(json.loads(path.read_bytes().decode("utf-8")), out_root, port)}
        else:
            files[rel] = {"text": normalise(path.read_bytes().decode("utf-8"), out_root, port)}
    return files


JOBS = [
    dict(name="images", inputs=["inputs/rgba.png", "inputs/gray.png", "inputs/palette.png", "inputs/photo.jpg",
                                "inputs/img.bmp", "inputs/img.webp"],
         prompt="Read this.", max_tokens=1234, keep_rendered=True),
    dict(name="frames", inputs=["inputs/anim.gif", "inputs/anim3.gif", "inputs/scan.tif"], prompt="Frames",
         page_range="2",
         keep_rendered=True),
    dict(name="pdf-text", inputs=["docs/three.pdf"], prompt="PDF", dpi=100, page_range="1,3", output_format="text",
         keep_rendered=True),
    dict(name="pdf-all-rotated", inputs=["docs/three.pdf"], prompt="PDF", dpi=72, keep_rendered=True),
    dict(name="folder", inputs=["tree", "tree/b.jpeg", "inputs/gray.png", "inputs/../inputs/gray.png"],
         prompt="Folder", dpi=72),
    dict(name="errors-continue", inputs=["inputs/fail37.png", "inputs/empty38.png", "inputs/gray.png"],
         prompt="Errors"),
    dict(name="errors-stop", inputs=["inputs/gray.png", "inputs/fail37.png", "inputs/rgba.png"], prompt="Stop",
         continue_on_error=False),
    dict(name="grounding-strip", inputs=["inputs/gray.png"], prompt="GROUND please", strip_grounding=True),
    dict(name="grounding-keep", inputs=["inputs/gray.png"], prompt="GROUND please", strip_grounding=False),
    dict(name="content-list", inputs=["inputs/gray.png"], prompt="LIST parts", output_format="TEXT "),
    dict(name="huge-page", inputs=["docs/huge.pdf"], prompt="Huge", dpi=72),
    dict(name="range-too-large", inputs=["docs/three.pdf"], prompt="x", page_range="9"),
    dict(name="range-invalid", inputs=["docs/three.pdf"], prompt="x", page_range="a-b"),
    dict(name="missing-input", inputs=["inputs/does-not-exist.png"], prompt="x"),
    dict(name="no-supported", inputs=["textonly"], prompt="x"),
    dict(name="office-without-libreoffice", inputs=["office/memo.docx"], prompt="x", hide_libreoffice=True),
    dict(name="office-rtf", inputs=["office/letter.rtf"], prompt="Office", dpi=72, keep_rendered=True,
         needs_libreoffice=True),
    dict(name="bomb", inputs=["inputs/bomb.png"], prompt="x"),
    dict(name="corrupt", inputs=["inputs/corrupt.png"], prompt="x"),
]


def run_job(case: dict, server: FakeServer) -> dict:
    out_root = Path(tempfile.mkdtemp(prefix="ocr-golden-")).resolve()
    events = []
    options = ow.OcrJobOptions(
        inputs=[FIX / p for p in case["inputs"]],
        output_dir=out_root / "out",
        prompt=case["prompt"],
        max_tokens=case.get("max_tokens", 4096),
        dpi=case.get("dpi", 220),
        page_range=case.get("page_range", ""),
        output_format=case.get("output_format", "markdown"),
        keep_rendered=case.get("keep_rendered", False),
        strip_grounding=case.get("strip_grounding", False),
        continue_on_error=case.get("continue_on_error", True),
    )
    runner = ow.OcrJobRunner(f"http://127.0.0.1:{server.port}", server.alias, options, model_name="Fake OCR",
                             llama_build=12345, server_command=["llama-server", "--api-key", "secret", "-m", "x.gguf"],
                             progress=lambda *e: events.append(list(e)))
    record = {"name": case["name"], "case": case}
    saved_env = {k: os.environ.get(k) for k in ("PATH", "PROGRAMFILES", "PROGRAMFILES(X86)")}
    if case.get("hide_libreoffice"):
        os.environ["PATH"] = os.pathsep.join(p for p in os.environ["PATH"].split(os.pathsep)
                                             if "libreoffice" not in p.lower())
        os.environ["PROGRAMFILES"] = os.environ["PROGRAMFILES(X86)"] = str(out_root / "no-program-files")
        assert ow.find_libreoffice() is None
    try:
        result = runner.run()
        record["result"] = {"total_pages": result.total_pages, "completed_pages": result.completed_pages,
                            "failed_pages": result.failed_pages, "cancelled": result.cancelled,
                            "combined_output": norm_job_dir(norm_text(str(result.combined_output), out_root, server.port))}
    except Exception as exc:  # noqa: BLE001 - recorded verbatim
        record["exception"] = {"type": type(exc).__name__, "message": norm_text(str(exc), out_root, server.port)}
    finally:
        for key, value in saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    record["events"] = [normalise(e, out_root, server.port) for e in events]
    record["files"] = snapshot(out_root, server.port)
    shutil.rmtree(out_root, ignore_errors=True)
    return record


# ------------------------------------------------------------ pure helpers --
PAGE_RANGES = [("", 3), ("1-3,5", 5), (" 2 , 4-4 ", 4), ("3-1", 3), ("0", 3), ("1-", 3), ("-2", 3), ("a", 3),
               ("1,,2", 3), ("5", 3), ("²", 3), ("١-٢", 3), ("1-2-3", 3), ("  ", 2), (",", 2), ("", 0),
               ("1", -1), ("1 - 2", 3), ("01-002", 3), ("2,1,2", 3), ("1-1", 0)]
GROUNDING = [
    "plain text",
    "<|ref|>Title<|/ref|><|det|>[[1,2,3,4]]<|/det|>\nBody",
    "<|DET|>multi\nline<|/det|>keep",
    "text [1, 2, 3, 4] hello\nTable [5,6,7,8]\n  title [9] x\nnot a box [1,2]",
    "Answer<|endoftext|><|EOS|><|end_of_sentence|>",
    "The image is too blurry to read.\nline 2\nline 3\n" + "x" * 120,
    "Cannot recognize this.\nshort\nlines\nonly",
    "No readable text found\n\n\n" + "y" * 99,
    "No text content\na\nb\n" + "z" * 100,
    "  \n header [1,2] \n",
    "first\r\nsecond\rthird\u2028fourth\x0bfifth",
]
COMMANDS = [["llama-server", "--api-key", "s3cret", "-m", "m.gguf"], ["x", "--hf-token=abc", "-hft", "t", "--port", "1"],
            ["x", "--mcp-servers-json"], ["--connect-code=1=2", "--api-keys", "v"]]
STEMS = ["C:/docs/Report 2026 (final).pdf", "a/.hidden.png", "x/---.png", "y/ü-ß.png", "z/" + "a" * 130 + ".png",
         "plain.tar.gz", "noext", "dir/name.", "..."]
URLS = [("127.0.0.1", 8080), ("0.0.0.0", 1), ("", 2), ("::", 3), ("[::]", 4), ("::1", 5), ("[fe80::1]", 6),
        (" host.local ", 7)]
OPTIONS = [dict(fmt=" TEXT ", dpi=10, tokens=0, timeout=5, inputs=["a/b/", "C:/x//y/./z.pdf"], out="out//dir/"),
           dict(fmt="html", dpi=9999, tokens=999999, timeout=99999, inputs=[], out=""),
           dict(fmt="", dpi=220, tokens=4096, timeout=1200, inputs=["."], out=".")]
SPLITLINES = ["a\nb", "a\r\nb\rc", "a\n", "\n", "", "x\u2028y\u2029z\x85w", "a\x1cb\x1dc\x1ed\x0be\x0cf", "a\n\nb"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake-server", default=str(NATIVE / "build" / "ci" / "fake_llama_server.exe"))
    ap.add_argument("--qt-bin", default=os.environ.get("AUTOTUNER_QT_BIN", r"C:\Qt\6.10.3\msvc2022_64\bin"))
    ap.add_argument("--refresh-fixtures", action="store_true")
    args = ap.parse_args()
    if args.refresh_fixtures and FIX.exists():
        shutil.rmtree(FIX)
    if not FIX.exists():
        make_fixtures()
    ensure_rtf()
    ensure_extra()
    os.environ["PATH"] = args.qt_bin + os.pathsep + os.environ.get("PATH", "")
    if ow.find_libreoffice() is None:
        raise SystemExit("LibreOffice is needed once to record the office-rtf case")

    out = {"fixtures_root": str(FIX)}

    def page_range(spec, count):
        try:
            return {"spec": spec, "count": count, "out": list(ow.parse_page_range(spec, count))}
        except ValueError as exc:
            return {"spec": spec, "count": count, "error": str(exc)}

    out["page_ranges"] = [page_range(s, c) for s, c in PAGE_RANGES]
    out["grounding"] = [{"in": t, "out": ow.strip_grounding_markup(t)} for t in GROUNDING]
    out["redact"] = [{"in": c, "out": ow._redact_command(c)} for c in COMMANDS]
    out["stems"] = [{"in": s, "out": ow._safe_stem(Path(s))} for s in STEMS]
    out["urls"] = [{"host": h, "port": p, "out": ow.client_base_url(h, p)} for h, p in URLS]
    out["splitlines"] = [{"in": t, "out": t.splitlines()} for t in SPLITLINES]
    opts = []
    for o in OPTIONS:
        n = ow.OcrJobOptions(inputs=[Path(p) for p in o["inputs"]], output_dir=Path(o["out"]), prompt=" p ",
                             max_tokens=o["tokens"], dpi=o["dpi"], output_format=o["fmt"],
                             request_timeout_seconds=o["timeout"], page_range="  1-2 ").normalized()
        opts.append({"in": o, "out": {"inputs": [str(p) for p in n.inputs], "output_dir": str(n.output_dir),
                                      "prompt": n.prompt, "max_tokens": n.max_tokens, "dpi": n.dpi,
                                      "page_range": n.page_range, "output_format": n.output_format,
                                      "request_timeout_seconds": n.request_timeout_seconds}})
    out["options"] = opts
    discovered = ow.discover_input_files([FIX / "tree", FIX / "inputs" / "gray.png", FIX / "tree" / "b.jpeg"])
    out["discover"] = [norm_text(str(p), Path("<none>"), 0) for p in discovered]

    server = FakeServer(args.fake_server)
    try:
        out["jobs"] = [run_job(case, server) for case in JOBS]
        out["models"] = ow.server_model_ids(f"http://127.0.0.1:{server.port}")
        out["port_in_use"] = ow.tcp_port_in_use("0.0.0.0", server.port)
    finally:
        server.stop()
    out["port_free"] = ow.tcp_port_in_use("127.0.0.1", free_port())
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for job in out["jobs"]:
        print(f"{job['name']:<28} {job.get('exception', {}).get('type', 'ok')}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
