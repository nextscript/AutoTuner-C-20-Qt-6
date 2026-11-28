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
SETTINGS = REPO / "settings"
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

M = ["--models-path", "<MODELS>", "--settings-path", "<SETTINGS>"]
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
    # launch path (binary missing -> 127)
    dict(name="launch-missing", argv=[*M, *S, "--model", "Llama-3-8B", "--yes"]),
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
            subst = {"<MODELS>": str(MODELS), "<SETTINGS>": str(SETTINGS)}
            argv = []
            for a in case["argv"]:
                for k, v in subst.items():
                    a = a.replace(k, v)
                argv.append(a)
            sys_file = sys_files[case.get("system", "nv16")]
            proc = subprocess.run([sys.executable, str(HERE / "launcher_runner.py"), *argv],
                                  input=case.get("stdin", "").encode("utf-8"), capture_output=True,
                                  env=env_for(case, data_dir, sys_file), cwd=str(REPO), timeout=300)

            def norm(raw: bytes) -> str:
                text = raw.decode("utf-8", errors="replace").replace("\r\n", "\n")
                for token, value in (("<MODELS>", str(MODELS)), ("<SETTINGS>", str(SETTINGS)),
                                     ("<DATA>", str(data_dir)), ("<SYS>", str(sys_file))):
                    text = text.replace(value, token)
                return text

            rows.append({**case, "out": norm(proc.stdout), "err": norm(proc.stderr), "code": proc.returncode})
            print(f"{case['name']:<28} exit {proc.returncode}")
    OUT.write_text(json.dumps({"models_path": str(MODELS), "app_version": app_version(), "systems": SYSTEMS, "missing_server": MISSING, "cases": rows, "ocr": ocr_cases()}, ensure_ascii=False,
                              indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT}: {len(rows)} transcripts")


if __name__ == "__main__":
    main()
