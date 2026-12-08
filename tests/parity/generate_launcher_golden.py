"""Golden transcripts of the unmodified auto_tuner.py terminal launcher.

Usage (repository root): python tests/parity/generate_launcher_golden.py

Every case runs `launcher_runner.py` (auto_tuner.main with the shared test
hooks) as a separate process with a fixed environment, stdin text and
SystemInfo, and records stdout, stderr and the exit code. Machine-specific
paths are replaced by placeholders: <MODELS>, <SETTINGS>, <DATA>, <SYS>.
The C++ test runs the native `autotuner-cli` binary the same way.
"""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from python_repo import python_repo  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = python_repo()
OUT = HERE.parent / "fixtures" / "golden" / "launcher.json"
MODELS = HERE.parent / "fixtures" / "gguf"
# The mirrored profile folder (identical to the Python checkout, see
# scripts/sync_upstream_resources.py --check); its path is long enough for the
# native test to stage a copy with the same length on any runner.
SETTINGS = HERE.parent.parent / "resources" / "settings"
MISSING = r"C:\nonexistent\llama-server.exe"


def gpu(i, name, vendor, total, free, hip=None, backend=None, device=None, unified=False):
    return dict(index=i, name=name, vendor=vendor, total_vram_mb=total, free_vram_mb=free, gpu_util_percent=0.0,
                hip_index=hip, pci_device_id=None, runtime_backend=backend, runtime_device=device,
                unified_memory=unified, is_integrated=None)


SYSTEMS = {
    "nv16": dict(os_name="Windows", cpu_name="AMD Ryzen 7 5800X3D 8-Core Processor", cpu_cores_physical=8,
                 cpu_cores_logical=16, total_ram_gb=63.9, free_ram_gb=48.2,
                 gpus=[gpu(0, "NVIDIA GeForce RTX 5060 Ti", "nvidia", 16311, 15100, 0, "CUDA", "CUDA0")]),
    "cpu": dict(os_name="Linux", cpu_name="Generic CPU", cpu_cores_physical=4, cpu_cores_logical=8, total_ram_gb=16.0,
                free_ram_gb=11.5, gpus=[]),
    "dual": dict(os_name="Windows", cpu_name="AMD Ryzen 9 7950X", cpu_cores_physical=16, cpu_cores_logical=32,
                 total_ram_gb=128.0, free_ram_gb=100.0,
                 gpus=[gpu(0, "AMD Radeon AI PRO R9700", "amd", 32624, 30900, 1, "Vulkan", "Vulkan1"),
                       gpu(1, "AMD Radeon RX 9070 XT", "amd", 16304, 14800, 0, "Vulkan", "Vulkan0")]),
}

OCR_MODELS = HERE.parent / "fixtures" / "gguf-ocr"
OCR_FIX = HERE.parent / "fixtures" / "ocr"
FAKE_SERVER = HERE.parent.parent / "build" / "ci" / "fake_llama_server.exe"
QT_BIN = os.environ.get("AUTOTUNER_QT_BIN", r"C:\Qt\6.10.3\msvc2022_64\bin")


def build_ocr_models():
    """Two OCR models in their own folder (the main fixture menus stay unchanged)."""
    if OCR_MODELS.exists():
        return
    import generate_golden as gg

    gg.write_gguf(OCR_MODELS / "glm" / "GLM-OCR-0.9B-Q8_0.gguf", gg.arch_kv("llama", 4, 8192), gg.blk_tensors(4))
    gg.write_gguf(OCR_MODELS / "glm" / "mmproj-GLM-OCR-0.9B-F16.gguf", [("general.architecture", gg.STR, "clip")])
    gg.write_gguf(OCR_MODELS / "unlimited" / "Unlimited-OCR-3B-Q4_K_M.gguf", gg.arch_kv("llama", 4, 8192),
                  gg.blk_tensors(4))
    gg.write_gguf(OCR_MODELS / "unlimited" / "mmproj-Unlimited-OCR-3B-F16.gguf",
                  [("general.architecture", gg.STR, "clip")])


def free_port():
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


M = ["--models-path", "<MODELS>", "--settings-path", "<SETTINGS>"]
O = ["--models-path", "<OCRMODELS>", "--settings-path", "<SETTINGS>"]
OCR_IN = ["--ocr-input", r"<OCRFIX>\inputs\gray.png", "--ocr-input", r"<OCRFIX>\docs", "--ocr-output", r"<DATA>\ocr"]
S = ["--server", MISSING]
CASES = [
    # argparse surface
    dict(name="help-100", argv=["--help"], columns=100),
    dict(name="help-80", argv=["--help"], columns=80),
    dict(name="help-60-plain", argv=["--plain", "-h"], columns=60),
    dict(name="version", argv=["--version"]),
    dict(name="err-choice", argv=["--mode", "x"]),
    dict(name="err-ambiguous", argv=["--s", "x"]),
    dict(name="err-int", argv=["--port", "x"]),
    dict(name="err-extra", argv=["foo", "bar"]),
    dict(name="err-explicit", argv=["--dry-run=1"]),
    dict(name="err-missing-value", argv=["--model"]),
    dict(name="err-short-combined", argv=["-yx"]),
    dict(name="err-target", argv=["--performance-target", "turbo"]),
    dict(name="err-category", argv=["--debug-category", "gpu"]),
    # guard rails
    dict(name="noninteractive-needs-model", argv=["--non-interactive", *M, *S]),
    dict(name="models-missing", argv=["--models-path", "<MODELS>/nope", "--model", "x", "--dry-run", *S]),
    dict(name="model-ambiguous", argv=[*M, *S, "--model", "Qwen3.6", "--dry-run"]),
    dict(name="model-none", argv=[*M, *S, "--model", "doesnotexist", "--dry-run"]),
    # dry runs through compute_config + build_command
    dict(name="dry-plain", argv=[*M, *S, "--model", "Llama-3-8B", "--dry-run"]),
    dict(name="dry-plain-plainflag", argv=[*M, *S, "--model", "Llama-3-8B", "--dry-run", "--plain"]),
    dict(name="dry-vision", argv=[*M, *S, "--model", "Qwen3.6-27B-Q4", "--dry-run"]),
    dict(name="dry-vision-off", argv=[*M, *S, "--model", "Qwen3.6-27B-Q4 novision", "--dry-run"]),
    dict(name="dry-mtp", argv=[*M, *S, "--model", "27B-MTP", "--dry-run", "--no-ngram"]),
    dict(name="dry-moe", argv=[*M, *S, "--model", "Mixtral", "--dry-run", "--performance-target", "throughput"]),
    dict(name="dry-mxfp4", argv=[*M, *S, "--model", "mxfp4_moe", "--dry-run", "--ctx", "65536"]),
    dict(name="dry-split", argv=[*M, *S, "--model", "Big-Model", "--dry-run", "--no-prompt-cache"]),
    dict(name="dry-diffusion", argv=[*M, *S, "--model", "LLaDA", "--dry-run", "--prompt", "Hi"]),
    dict(name="dry-assist", argv=[*M, *S, "--model", "Qwen3-32B-Q4", "--dry-run", "--nodraft"]),
    dict(name="dry-gemma", argv=[*M, *S, "--model", "gemma-4-12B-it-qat-UD", "--dry-run", "--mode", "coding"]),
    dict(name="dry-options", argv=[*M, *S, "--model", "Llama-3-8B", "--dry-run", "--cache-ram-mib", "-1",
                                   "--no-metrics", "--slots-api", "--gpu", "5060", "--host", "0.0.0.0",
                                   "--port=8088", "--debug-category", "config", "--", "--threads", "8"]),
    dict(name="dry-cpu", argv=[*M, *S, "--model", "Llama-3-8B", "--dry-run", "--force-mlock"], system="cpu"),
    dict(name="dry-dual", argv=[*M, *S, "--model", "Qwen3.6-27B-Q4", "--dry-run", "-y"], system="dual"),
    dict(name="dry-abbrev", argv=[*M, *S, "--mod", "Llama-3-8B", "--dry", "--perf", "safe"]),
    # 5.7.4: parallel slots and reasoning options
    dict(name="dry-parallel", argv=[*M, *S, "--model", "Llama-3-8B", "--dry-run", "--parallel", "3"]),
    dict(name="dry-np", argv=[*M, *S, "--model", "Llama-3-8B", "--dry-run", "-np", "2"]),
    dict(name="dry-reasoning-off", argv=[*M, *S, "--model", "Llama-3-8B", "--dry-run", "--reasoning", "off"]),
    dict(name="dry-reasoning-effort", argv=[*M, *S, "--model", "Llama-3-8B", "--dry-run", "--reasoning", "high",
                                            "--reasoning-budget", "2048", "--reasoning-budget-min", "512"]),
    dict(name="err-reasoning", argv=["--reasoning", "bogus"]),
    # launch path (binary missing -> 127)
    dict(name="launch-missing", argv=[*M, *S, "--model", "Llama-3-8B", "--yes"]),
    # --gui (qt_log_viewer): accepted with dry runs, ignored for diffusion,
    # and a server that cannot start returns to the model loop.
    dict(name="gui-dry", argv=[*M, *S, "--model", "Llama-3-8B", "--dry-run", "--gui"]),
    dict(name="gui-abbrev-dry", argv=[*M, *S, "--model", "Llama-3-8B", "--gu", "--dry-run"]),
    dict(name="gui-diffusion", argv=[*M, *S, "--model", "LLaDA", "--yes", "--gui", "--prompt", "Hi"]),
    dict(columns=1000, name="gui-start-fails", argv=[*M, *S, "--gui"], tty=True, stdin="1\n\ny\nq\n"),
    dict(name="err-gui-value", argv=["--gui=1"]),
    # interactive (stdin reported as a terminal)
    dict(name="tty-menu-quit", argv=[*M, *S], tty=True, stdin="q\n"),
    dict(name="tty-menu-invalid", argv=[*M, *S], tty=True, stdin="abc\n999\n\n"),
    dict(name="tty-walk-skip", argv=[*M, *S], tty=True, stdin="6\nn\n\nn\nq\n"),
    dict(name="tty-vision-prompts", argv=[*M, *S], tty=True, stdin="18 --nodraft\nn\ny\n\nn\nq\n"),
    dict(name="tty-eof", argv=[*M, *S], tty=True, stdin=""),
    dict(name="tty-launch", argv=[*M, *S, "--model", "Llama-3-8B"], tty=True, stdin="\n\ny\nn\n"),
    # --diagnose
    dict(name="diagnose-all", argv=[*M, *S, "--diagnose"]),
    dict(name="diagnose-filter", argv=[*M, *S, "--diagnose", "qwen"]),
    dict(name="diagnose-none", argv=[*M, *S, "--diagnose", "zzz"]),
    dict(name="diagnose-no-server", argv=[*M, "--diagnose=Mixtral"]),
    # fork discovery on this machine (no --server)
    dict(name="forks-dry", argv=[*M, "--model", "Llama-3-8B", "--dry-run"]),
    # OCR workflow (own model folder; <FAKE> is the native fake_llama_server)
    dict(columns=1000, name="ocr-dry", argv=[*O, *S, "--model", "GLM-OCR", "--non-interactive", "--dry-run", *OCR_IN]),
    dict(columns=1000, name="ocr-novision", argv=[*O, *S, "--model", "GLM-OCR", "--non-interactive", "--dry-run", "--novision",
                                    *OCR_IN]),
    dict(columns=1000, name="ocr-unlimited-dry", argv=[*O, *S, "--model", "Unlimited-OCR", "--non-interactive", "--dry-run",
                                         "--ocr-prompt", "Custom prompt", "--ocr-format", "text", *OCR_IN]),
    # Interactive: --model with --dry-run is non-interactive in auto_tuner.py, so
    # the menu is used: pick 1, features, OCR prompts, decline the run, quit.
    dict(columns=1000, tty=True, name="ocr-interactive-accept", argv=[*O, *S],
         stdin="1\n\n\ny\n<OCRFIX>\\inputs\\gray.png; <OCRFIX>\\inputs\\rgba.png ;\n<DATA>\\ocr\nMy prompt\nn\nq\n"),
    dict(columns=1000, tty=True, name="ocr-interactive-defaults", argv=[*O, *S],
         stdin="1\n\n\n\n<OCRFIX>\\inputs\\gray.png\n\n\nn\nq\n"),
    dict(columns=1000, tty=True, name="ocr-interactive-decline", argv=[*O, *S], stdin="1\n\n\nn\nn\nq\n"),
    dict(columns=1000, tty=True, name="ocr-interactive-no-input", argv=[*O, *S], stdin="1\n\n\ny\n  \n"),
    dict(columns=1000, tty=True, name="ocr-interactive-eof", argv=[*O, *S], stdin="1\n\n\ny\n"),
    dict(columns=1000, name="ocr-job", argv=[*O, "--server", "<FAKE>", "--port", "<PORT>", "--model", "GLM-OCR", "--non-interactive",
                               "--ocr-input", r"<OCRFIX>\inputs\gray.png", "--ocr-input", r"<OCRFIX>\docs\three.pdf",
                               "--ocr-pages", "1", "--ocr-dpi", "72", "--ocr-output", r"<DATA>\ocr"]),
    dict(columns=1000, name="ocr-job-bad-range", argv=[*O, "--server", "<FAKE>", "--port", "<PORT>", "--model", "GLM-OCR",
                                         "--non-interactive", "--ocr-input", r"<OCRFIX>\docs\three.pdf",
                                         "--ocr-pages", "9", "--ocr-output", r"<DATA>\ocr"]),
]


OCR_SPECS = [
    ("Unlimited-OCR-3B-Q8_0", {}), ("DeepSeek-OCR-Q4", {}), ("model", {"general.architecture": "deepseek2-ocr"}),
    ("PaddleOCR-VL-0.9B", {}), ("x", {"general.architecture": "paddleocr"}), ("GLM-4-OCR", {}),
    ("y", {"general.architecture": "glm-ocr"}), ("dots.ocr-Q8", {}), ("z", {"general.architecture": "dotsocr"}),
    ("Hunyuan-OCR-1B", {}), ("LightOnOCR-2-1B", {}), ("Qianfan-OCR-4B", {}), ("granite-docling-258M", {}),
    ("Some-Model", {"general.name": "Fancy OCR Reader"}), ("Llama-3-8B", {}), ("Qwen3-VL", {"general.name": "Qwen"}),
    ("UNLIMITED-ocr", {"general.architecture": "LLAMA"}), ("glm-4", {}), ("w", {"general.architecture": " OCRNet "}),
]


def app_version():
    """Python version shown in the transcripts (the native port has its own)."""
    for line in (REPO / "autotuner_version.py").read_text(encoding="utf-8").splitlines():
        if line.startswith('VERSION = "'):
            return line.split('"')[1]
    raise SystemExit("error: VERSION not found in autotuner_version.py")


def ocr_cases():
    sys.path.insert(0, str(REPO))
    import ocr_workflow
    import scanner
    rows = []
    for name, md in OCR_SPECS:
        entry = scanner.ModelEntry(path=Path(name + ".gguf"), name=name, group=".", size_bytes=1, metadata=dict(md))
        preset = ocr_workflow.ocr_model_preset(entry)
        rows.append({"name": name, "md": md, "family": ocr_workflow.ocr_model_family(entry),
                     "is_ocr": ocr_workflow.is_ocr_model(entry), "preset": dataclasses.asdict(preset),
                     "warning": ocr_workflow.ocr_projector_warning(entry)})
    return rows


def env_for(case, data_dir, sys_file):
    env = {k: v for k, v in os.environ.items()
           if k not in ("LLAMA_SERVER", "LLAMA_CPP_DIR", "AUTOTUNER_MODELS", "NO_COLOR", "AUTOTUNER_DEBUG")}
    env.update(COLUMNS=str(case.get("columns", 100)), AUTOTUNER_DATA_DIR=str(data_dir),
               AUTOTUNER_METADATA_CACHE="off", AUTOTUNER_SYSTEM_JSON=str(sys_file), PYTHONIOENCODING="utf-8",
               PYTHONUTF8="1")
    if case.get("tty"):
        env["AUTOTUNER_TEST_STDIN_TTY"] = "1"
    else:
        env.pop("AUTOTUNER_TEST_STDIN_TTY", None)
    return env


def main():
    build_ocr_models()
    if not FAKE_SERVER.is_file():
        raise SystemExit(f"build first: {FAKE_SERVER} is needed for the OCR job transcripts")
    os.environ["PATH"] = QT_BIN + os.pathsep + os.environ.get("PATH", "")
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        sys_files = {}
        for key, spec in SYSTEMS.items():
            sys_files[key] = tmp / f"system-{key}.json"
            sys_files[key].write_text(json.dumps(spec), encoding="utf-8")
        for case in CASES:
            data_dir = tmp / f"data-{case['name']}"
            data_dir.mkdir()
            port = str(free_port())
            subst = {"<MODELS>": str(MODELS), "<SETTINGS>": str(SETTINGS), "<OCRMODELS>": str(OCR_MODELS),
                     "<OCRFIX>": str(OCR_FIX), "<FAKE>": str(FAKE_SERVER), "<PORT>": port, "<DATA>": str(data_dir)}

            def fill(text: str) -> str:
                for k, v in subst.items():
                    text = text.replace(k, v)
                return text

            argv = [fill(a) for a in case["argv"]]
            sys_file = sys_files[case.get("system", "nv16")]
            proc = subprocess.run([sys.executable, str(HERE / "launcher_runner.py"), *argv],
                                  input=fill(case.get("stdin", "")).encode("utf-8"), capture_output=True,
                                  env=env_for(case, data_dir, sys_file), cwd=str(REPO), timeout=300)

            def norm(raw: bytes) -> str:
                import re

                text = raw.decode("utf-8", errors="replace").replace("\r\n", "\n")
                for token, value in (("<OCRMODELS>", str(OCR_MODELS)), ("<MODELS>", str(MODELS)),
                                     ("<SETTINGS>", str(SETTINGS)), ("<OCRFIX>", str(OCR_FIX)),
                                     ("<FAKE>", str(FAKE_SERVER)), ("<DATA>", str(data_dir)),
                                     ("<SYS>", str(sys_file)), ("<CWD>", str(REPO))):
                    text = text.replace(value, token)
                # The OS error text is localised: compare it as a placeholder.
                text = re.sub(r"\[WinError 2\][^\n]*", "<WINERROR2>", text)
                if case["name"].startswith("ocr-job"):
                    text = text.replace(port, "<PORT>")
                return re.sub(r"AutoTuner-OCR-\d{8}-\d{6}(-\d+)?", "AutoTuner-OCR-<STAMP>", text)

            rows.append({**case, "out": norm(proc.stdout), "err": norm(proc.stderr), "code": proc.returncode})
            print(f"{case['name']:<28} exit {proc.returncode}")
    OUT.write_text(json.dumps({"models_path": str(MODELS), "settings_path": str(SETTINGS),
                               "ocr_models_path": str(OCR_MODELS),
                               "fake_server_path": str(FAKE_SERVER), "app_version": app_version(), "systems": SYSTEMS, "missing_server": MISSING, "cases": rows, "ocr": ocr_cases()}, ensure_ascii=False,
                              indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT}: {len(rows)} transcripts")


if __name__ == "__main__":
    main()
