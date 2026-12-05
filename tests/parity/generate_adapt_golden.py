"""Golden outputs of tuner.py's per-binary command adaptation.

Usage (repository root): python tests/parity/generate_adapt_golden.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from python_repo import python_repo  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = python_repo()
OUT = HERE.parent / "fixtures" / "golden" / "adapt.json"
sys.path.insert(0, str(REPO))

import hardware  # noqa: E402
import tuner  # noqa: E402

MODERN = sorted({"-m", "--model", "-c", "--ctx-size", "-ngl", "--load-mode", "-lm", "--lazy-mode", "--spec-type",
                 "-md", "--spec-draft-n-max", "--cache-ram", "--port", "--fit", "-fa", "--flash-attn", "-ctk", "-ctv",
                 "--spec-ngram-mod-n-match", "--override-tensor", "-ot", "--jinja", "--metrics"})
OLD_LAZY = sorted(set(MODERN) - {"--lazy-mode"} | {"--tensor-read-lazy"})
LEGACY = sorted({"-m", "--model", "-c", "-ngl", "--mlock", "--no-mmap", "--mmap", "--spec-type", "-md", "--port"})

RUNTIMES = [
    {"build": None, "flags": None},
    {"build": None, "flags": MODERN},
    {"build": 10100, "flags": LEGACY},
    {"build": 10100, "flags": MODERN},
    {"build": 10150, "flags": OLD_LAZY},
    {"build": 10745, "flags": MODERN},
    {"build": 12187, "flags": MODERN},
    {"build": 12187, "flags": ["--port"]},
]

COMMANDS = [
    ["llama-server", "-m", "a.gguf", "-c", "8192", "--no-mmap", "--mlock", "--port", "1234"],
    ["llama-server", "-m", "a.gguf", "--load-mode", "mmap+mlock", "--lazy-mode", "on", "--cache-ram", "-1"],
    ["llama-server", "-m", "a.gguf", "-lm=mlock", "--tensor-read-lazy=auto", "--fit", "on"],
    ["llama-server", "-m", "a.gguf", "--spec-type", "draft-dspark,ngram-mod", "-md", "d.gguf",
     "--spec-draft-n-max", "7", "--spec-ngram-mod-n-match", "24"],
    ["llama-server", "-m", "a.gguf", "--spec-type=draft-mtp", "--spec-draft-p-min=0.5", "-md", "h.gguf", "--metrics"],
    ["llama-server", "-m", "a.gguf", "--spec-type", "draft-mtp,ngram-map-k4v", "--direct-io", "-ndio",
     "--unknown-flag", "value", "--perf", "-ot", "exps=CPU", "--override-tensor", "x=CPU"],
    ["llama-server", "-m", "a.gguf", "--mmap", "--load-mode", "none", "--mlock", "-n", "-1", "--jinja"],
    # 5.6.9: two-value flags, newly registered value flags and aliases (-kvu, -mm, --n-predict)
    ["llama-server", "-m", "a.gguf", "--control-vector-layer-range", "2", "-5", "--rpc", "-host:1",
     "-kvu", "--n-predict", "-1", "-mm", "p.gguf", "--port", "1"],
    ["llama-server", "-m", "a.gguf", "--control-vector-layer-range=1", "3", "--control-vector-layer-range", "7"],
    ["llama-server"],
]


def main():
    cases = {"runtimes": RUNTIMES, "commands": COMMANDS, "prepare": [], "normalize": [], "gpu_match": [],
             "params": [], "kv_f16": [], "gemma_ik": []}
    for ri, rt in enumerate(RUNTIMES):
        tuner._probe_binary_build_number = lambda binary, rt=rt: rt["build"]
        tuner.probe_binary_build_number = lambda binary, rt=rt: rt["build"]
        tuner._probe_supported_flags = lambda binary, rt=rt: set(rt["flags"]) if rt["flags"] is not None else None
        for ci, cmd in enumerate(COMMANDS):
            try:
                out, notes = tuner.prepare_command_for_binary(list(cmd))
                cases["prepare"].append({"runtime": ri, "command": ci, "out": out, "notes": notes})
            except ValueError as exc:
                cases["prepare"].append({"runtime": ri, "command": ci, "raises": "ValueError", "msg": str(exc)})
        for name in ("Gemma-4-12B-it", "gemma4-mini", "Qwen3"):
            for use in (False, True):
                cases["gemma_ik"].append({"runtime": ri, "name": name, "use": use,
                                          "result": tuner.gemma_draft_needs_ik_fork(name, use, "llama-server")})
    for cmd in COMMANDS:
        try:
            out, notes = tuner._normalize_legacy_load_flags(list(cmd[1:]))
            cases["normalize"].append({"args": cmd[1:], "out": out, "notes": notes})
        except ValueError as exc:
            cases["normalize"].append({"args": cmd[1:], "raises": str(exc)})
    cases["normalize"].append({"args": ["--mlock=1"], "raises": "--mlock was a value-less switch; use --load-mode MODE instead."})
    gpus = [hardware.GPUInfo(index=0, name="AMD Radeon AI PRO R9700", vendor="amd", total_vram_mb=32624, free_vram_mb=1),
            hardware.GPUInfo(index=1, name="AMD Radeon RX 9070 XT (RADV NAVI48)", vendor="amd", total_vram_mb=16304,
                             free_vram_mb=1),
            hardware.GPUInfo(index=2, name="NVIDIA GeForce RTX 3060 Ti", vendor="nvidia", total_vram_mb=8192, free_vram_mb=1)]
    for token in ("R9700", "9070", "Radeon RX 9070 XT", "amd radeon ai pro r9700", "3060ti", "rtx 3060 ti", "",
                  "  ", "48", "navi48", "nothing", "GeForce"):
        found = tuner.match_gpu_by_token(token, gpus)
        cases["gpu_match"].append({"token": token, "result": gpus.index(found) if found is not None else None})
    cases["gpus"] = [{"name": g.name} for g in gpus]
    for name in ("Qwen3.6-35B-A3B-Q4_K_M", "Llama-3.1-8B", "Kimi-K2-1T", "gemma-3n-E4B-it", "model-0.6B-x",
                 "Mixtral-8x7B", "DeepSeek-V3-671B-UD", "no-size", "x-1.5 B", "x-2.5T-y", "BB-7B"):
        cases["params"].append({"name": name, "result": tuner.extract_params_billion(name)})
    for p in (0, 1, 1.5, 3.9, 8, 15.9, 31, 69, 70, 400):
        cases["kv_f16"].append({"p": p, "result": tuner.kv_per_token_mb_f16(p)})
    OUT.write_text(json.dumps(cases, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT}: {len(cases['prepare'])} prepare cases")


if __name__ == "__main__":
    main()
