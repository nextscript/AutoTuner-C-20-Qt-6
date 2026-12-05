"""Golden outputs of the support report (diagnostics.format_support_report and
helpers) and the full metadata inventory (get_metadata.py).

Machine-specific values never enter the golden file: paths are written as
placeholders ({HOME}, {MODELS}, {FORK1}, {APP}, {TREE}) that both sides
substitute at run time, and the header lines that name the running process
(time, version, interpreter, platform) are masked.

Usage (repository root): python tests/parity/generate_support_golden.py
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
from python_repo import python_repo  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = python_repo()
FIXTURES = HERE.parent / "fixtures"
MODELS = FIXTURES / "gguf"
SUPPORT = FIXTURES / "support"
OUT = FIXTURES / "golden" / "support.json"
sys.path.insert(0, str(REPO))
os.environ["AUTOTUNER_METADATA_CACHE"] = "off"

import generate_golden as gg  # noqa: E402  (GGUF writer)
import diagnostics  # noqa: E402
import get_metadata  # noqa: E402
import scanner  # noqa: E402
from hardware import GPUInfo, SystemInfo  # noqa: E402

CACHE = {"entries": 7, "hits": 3, "misses": 4, "workers": 2}
MASK = [
    "Generated (UTC): <GENERATED>",
    "AutoTuner: v<VERSION>",
    "<RUNTIME_LINE>",
    "Runtime: <RUNTIME>",
    "Platform: <PLATFORM>",
    "Machine: <MACHINE>",
]


def build_edge_fixture() -> None:
    if SUPPORT.exists():
        shutil.rmtree(SUPPORT)
    kv = gg.arch_kv("llama", 2, 4096, [
        ("general.name", gg.STR, "pipe | name\nsecond line"),
        ("general.description", gg.STR, "d" * 161),
        ("general.license", gg.STR, "MIT | Apache\r"),
        ("general.short", gg.STR, "e" * 160),
        ("edge.Template_Name", gg.STR, "short"),
        ("edge.unicode", gg.STR, "Grüße ☃ \U0001F600"),
        ("edge.wide", gg.STR, "\U0001F600" * 100),
        ("edge.flag", gg.BOOL, True),
        ("edge.off", gg.BOOL, False),
        ("edge.big", gg.U64, 2**63 + 5),
        ("edge.neg", gg.I8, -5),
        ("edge.f32", gg.F32, 0.1),
        ("edge.f64", gg.F64, 1e-7),
        ("edge.f64_int", gg.F64, 3.0),
        ("edge.scores", gg.ARR, (gg.F32, [0.1, 0.5, -2.0])),
        ("edge.strings", gg.ARR, (gg.STR, ["a'b", 'c"d', "ü", "\\", "tab\tx"])),
        ("edge.bools", gg.ARR, (gg.BOOL, [True, False])),
    ])
    gg.write_gguf(SUPPORT / "Edge-Model-Q4_K_M.gguf", kv, gg.blk_tensors(2))


def rel(path: Path) -> str:
    return path.resolve().relative_to(FIXTURES.resolve()).as_posix()


def system_json(system):
    if system is None:
        return None
    return {
        "os_name": system.os_name, "cpu_name": system.cpu_name,
        "cpu_cores_physical": system.cpu_cores_physical, "cpu_cores_logical": system.cpu_cores_logical,
        "total_ram_gb": system.total_ram_gb, "free_ram_gb": system.free_ram_gb,
        "gpus": [{
            "index": g.index, "name": g.name, "vendor": g.vendor, "total_vram_mb": g.total_vram_mb,
            "free_vram_mb": g.free_vram_mb, "runtime_backend": g.runtime_backend, "runtime_device": g.runtime_device,
        } for g in system.gpus],
    }


def make_system(gpus):
    return SystemInfo(
        os_name="Windows 11 Pro", cpu_name="AMD Ryzen 9 7950X", cpu_cores_physical=16, cpu_cores_logical=32,
        total_ram_gb=63.95, free_ram_gb=40.04, gpus=gpus,
    )


SYSTEMS = [
    None,
    make_system([]),
    make_system([
        GPUInfo(index=0, name="Radeon RX 9070 XT", vendor="amd", total_vram_mb=16304, free_vram_mb=15000,
                runtime_backend="Vulkan", runtime_device="Vulkan0"),
        GPUInfo(index=1, name="RTX 4090", vendor="nvidia", total_vram_mb=24564, free_vram_mb=1023),
        GPUInfo(index=2, name="Empty backend", vendor="intel", total_vram_mb=0, free_vram_mb=0,
                runtime_backend="", runtime_device=""),
    ]),
]


def placeholders(tmp: Path) -> dict:
    return {
        "{HOME}": str(Path.home().resolve()),
        "{MODELS}": str(MODELS.resolve()),
        "{FORK1}": str((tmp / "forks" / "llama-b9999-vulkan").resolve()),
        "{FORK2}": str((tmp / "forks" / "ik_llama-cuda").resolve()),
        "{APP}": str(Path(diagnostics.__file__).resolve().parent),
        "{TMP}": str(tmp.resolve()),
    }


def fill(text: str, values: dict) -> str:
    for key, value in values.items():
        text = text.replace(key, value)
        text = text.replace(key.replace("{", "{/").replace("}", "/}"), value.replace("\\", "/"))
        text = text.replace(key.replace("{", "{^").replace("}", "^}"), value.upper())
    return text


LOG = "\n".join([
    "[2026-11-28 10:00:00] AutoTuner started from {APP}",
    "Scanning {MODELS}\\plain and {/MODELS/}/vision",
    "Home config {HOME}\\.autotuner\\autotuner_settings.json",
    "Build {FORK1}\\llama-server.exe and {/FORK2/}/bin/llama-server",
    "Authorization: Bearer sk-abc.DEF_123/xyz=",
    "curl -H 'Bearer  tok~en+1' --api-key s3cret --hf-token=hf_ABC --connect-code \"quoted\"",
    "args: --API-KEY <redacted> --connect-code=abc123",
    "hf: -hft hf_SHORT -HFT=x --hft y -hftz q",
    "api_key = sk-live-123, password: hunter2; secret=xyz",
    "ACCESS-TOKEN:abc\r\nAPI_KEY=1\rnext\x0bvt\x0cff\x1cfs\x85nel ls",
    "not_a_secret=fine, bearer",
    "Unicode üñîçødé \U0001F600 path {MODELS}\\ümläut",
    "",
    "trailing",
])

BIG_LOG_LINES = 9000


def big_log() -> bytes:
    # > 512 KiB so the tail starts inside a multi-byte character, > 400 lines.
    parts = []
    for i in range(BIG_LOG_LINES):
        parts.append(f"line {i:05d} äöü€ {'x' * (i % 37)} token=abc{i}".encode("utf-8"))
    return b"\n".join(parts) + b"\n"


def report_cases(tmp: Path, entries):
    values = placeholders(tmp)
    log_path = tmp / "logs" / "autotuner.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_bytes(fill(LOG, values).encode("utf-8"))
    big_path = tmp / "logs" / "big.log"
    big_path.write_bytes(big_log())
    forks = [("llama-b9999-vulkan", "{FORK1}"), ("ik_llama-cuda", "{FORK2}")]
    many_forks = [(f"fork-{i:03d}", "{TMP}\\forks\\fork-%03d" % i) for i in range(130)]
    cases = [
        {"name": "full", "models": "all", "system": 2, "forks": forks, "active_fork": "{FORK1}",
         "model_roots": ["{MODELS}"], "log": "small", "debug": True},
        {"name": "empty", "models": "none", "system": 0, "forks": [], "active_fork": None,
         "model_roots": [], "log": None, "debug": False},
        {"name": "big-log", "models": "none", "system": 1, "forks": forks[:1], "active_fork": "{FORK2}",
         "model_roots": ["{MODELS}", "{TMP}\\missing-root"], "log": "big", "debug": True},
        {"name": "many-forks", "models": "none", "system": 1, "forks": many_forks, "active_fork": None,
         "model_roots": [], "log": "missing", "debug": False},
    ]
    out = []
    saved = diagnostics.metadata_cache_stats
    diagnostics.metadata_cache_stats = lambda: dict(CACHE)
    try:
        for case in cases:
            log = {"small": log_path, "big": big_path, "missing": tmp / "logs" / "missing.log", None: None}[case["log"]]
            text = diagnostics.format_support_report(
                entries if case["models"] == "all" else [],
                system=SYSTEMS[case["system"]],
                forks=[(name, Path(fill(path, values))) for name, path in case["forks"]],
                active_fork=Path(fill(case["active_fork"], values)) if case["active_fork"] else None,
                model_roots=[Path(fill(r, values)) for r in case["model_roots"]],
                app_log_path=log,
                debug_enabled=case["debug"],
            )
            lines = text.split("\n")
            assert lines[4].startswith("Python: ") and lines[5].startswith("Runtime: "), lines[2:8]
            lines[2:8] = MASK
            text = "\n".join(lines)
            for key, value in values.items():
                assert value not in text, (case["name"], key)
            out.append({**case, "forks": [list(f) for f in case["forks"]], "text": text})
    finally:
        diagnostics.metadata_cache_stats = saved
    return out


def redact_cases(tmp: Path):
    values = placeholders(tmp)
    roots = ["{MODELS}", "{FORK1}", "{FORK2}", "{TMP}\\nested"]
    texts = [
        LOG,
        "{TMP}\\nested\\x and {/TMP/}/nested",
        "Upper case {^MODELS^}\\moe and {^HOME^}\\x (matches on Windows only)",
        "--hf-token  value --hf-token=<redacted> --connect-code\t'q'",
        "",
    ]
    out = []
    for text in texts:
        filled = fill(text, values)
        resolved_roots = [Path(fill(r, values)) for r in roots]
        nt = diagnostics._redact_support_text(filled, resolved_roots)
        real_os = diagnostics.os
        diagnostics.os = SimpleNamespace(name="posix")
        try:
            posix = diagnostics._redact_support_text(filled, resolved_roots)
        finally:
            diagnostics.os = real_os
        assert os.name == "nt", "record the golden file on Windows"
        case = {"template": text, "roots": roots, "nt": nt}
        if "{^" not in text:
            case["posix"] = posix
        for value in values.values():
            assert value not in nt and value.upper() not in nt, text
        out.append(case)
    return out


def tail_cases(tmp: Path):
    path = tmp / "tail.bin"
    data = "ä€\U0001F600 end".encode("utf-8")
    path.write_bytes(data)
    out = []
    for max_bytes in (1, 2, 3, 4, 5, 6, 7, 8, 9, 100):
        out.append({"bytes": list(data), "max_bytes": max_bytes,
                    "text": diagnostics._tail_text(path, max_bytes=max_bytes)})
    out.append({"bytes": list(b"ok\xff\xfe\xc3(\xe2\x82 x\xf0\x9f\x98"), "max_bytes": 100})
    path.write_bytes(bytes(out[-1]["bytes"]))
    out[-1]["text"] = diagnostics._tail_text(path, max_bytes=100)
    return out


def inventory_cases(tmp: Path):
    tree = tmp / "tree"
    (tree / "a").mkdir(parents=True)
    shutil.copyfile(MODELS / "plain" / "Llama-3-8B-Instruct-Q4_K_M.gguf", tree / "a" / "Model.gguf")
    (tree / "a" / "notes.txt").write_text("not a model", encoding="utf-8")
    (tree / "b" / "dir.gguf").mkdir(parents=True)
    (tree / "b" / "dir.gguf" / "inner.gguf").write_bytes(b"GGUF")
    (tree / ".hidden").mkdir()
    shutil.copyfile(SUPPORT / "Edge-Model-Q4_K_M.gguf", tree / ".hidden" / "z-edge.gguf")
    values = {"{MODELS}": str(MODELS.resolve()), "{SUPPORT}": str(SUPPORT.resolve()), "{TREE}": str(tree.resolve()),
              "{TMP}": str(tmp.resolve())}
    cases = [
        ["{MODELS}"],
        ["{MODELS}\\moe", "{MODELS}\\vision", "{TMP}\\does-not-exist"],
        ["{MODELS}", "{MODELS}\\moe", "{SUPPORT}"],
        ["{TREE}"],
        ["{SUPPORT}", "{TREE}\\a"],
        [],
    ]
    out = []
    for roots in cases:
        real = [Path(fill(r, values)) for r in roots]
        normalized = [r.expanduser().resolve(strict=False) for r in real]
        files = get_metadata.discover_gguf_files(normalized)
        metadata = scanner.read_gguf_metadata_many(files)
        markdown = get_metadata.format_metadata_markdown(files, metadata, normalized)
        events = []
        output = tmp / "reports" / f"inventory-{len(out)}.md"
        written, count = get_metadata.write_metadata_report(real, output, progress=lambda *a: events.append(list(a)))
        assert written.read_text(encoding="utf-8") == markdown and count == len(files)
        rel_files = []
        for f in files:
            text = str(f)
            for key, value in sorted(values.items(), key=lambda kv: -len(kv[1])):
                if text.startswith(value):
                    text = key + text[len(value):]
                    break
            rel_files.append(text)
        for value in values.values():
            assert value not in markdown
        out.append({"roots": roots, "files": rel_files, "markdown": markdown, "events": events})
    return out


def main() -> None:
    build_edge_fixture()
    entries = scanner.scan_models(MODELS)
    with tempfile.TemporaryDirectory(prefix="at-support-") as raw:
        tmp = Path(raw)
        golden = {
            "cache": CACHE,
            "mask": MASK,
            "systems": [{"system": system_json(s), "lines": diagnostics._format_system_support(s)} for s in SYSTEMS],
            "log_template": LOG,
            "big_log_lines": BIG_LOG_LINES,
            "reports": report_cases(tmp, entries),
            "redact": redact_cases(tmp),
            "tail": tail_cases(tmp),
            "inventory": inventory_cases(tmp),
            "render": [
                {"value": v, "text": get_metadata._render_value(v)}
                for v in (None, "text", 1, -2, 0.5, 1e-7, 3.0, True, False, [1, "a'b", None, 0.25], [])
            ],
        }
    OUT.write_text(json.dumps(golden, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {OUT.relative_to(HERE.parent.parent)} ({len(golden['reports'])} reports, "
          f"{len(golden['inventory'])} inventories)")


if __name__ == "__main__":
    main()
