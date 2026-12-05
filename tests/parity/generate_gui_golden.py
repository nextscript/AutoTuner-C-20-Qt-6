"""Golden outputs of GUI-side pure helpers (qt_launcher, single_instance,
startup_manager).

Usage (repository root): python tests/parity/generate_gui_golden.py
The user name is pinned via LOGNAME so the instance key is reproducible.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from python_repo import python_repo  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = python_repo()
OUT = HERE.parent / "fixtures" / "golden" / "gui.json"
sys.path.insert(0, str(REPO))
os.environ["LOGNAME"] = "parity-user"
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import qt_launcher as ql  # noqa: E402
import single_instance  # noqa: E402
import startup_manager  # noqa: E402

DIRS = [r"C:\Users\Example\.autotuner", r"D:\Data\AutoTuner Data", r"c:\temp\x"]
ARGS = [["C:\\Program Files\\AutoTuner\\AutoTuner.exe", "--autostart"], ["a b", "c\"d", "e\\\\", "f\\\" g", ""],
        ["plain"], ["back\\slash end\\"], ["tab\there"]]
NAMES = ["Qwen3.6-27B-Q4_K_M", "gemma-4-12B-it-qat-UD-Q4_K_XL", "Llama-3-8B-Instruct-IQ4_XS", "model-bf16",
         "Mistral-7B-v0.3-Q8_0", "x-UD", "Model-unsloth", "Foo-iq2_xxs-2.5bpw", "Plain", "Name-TQ1_0", "a_f32"]
GPUS = ["AMD Radeon AI PRO R9700", "AMD Radeon RX 9070 XT", "NVIDIA GeForce RTX 5060 Ti", "Apple M3 Max",
        "Intel(R) Arc(TM) A770 (16GB)", "Generic", "", "  "]
EXTRAS = [
    [], ["--jinja"], ["--reasoning", "off"], ["--reasoning", "on", "--verbose"], ["--reasoning", "FALSE"],
    ["--think", "0"], ["--think", "abc"], ["--reasoning-budget", "512"], ["--think-budget", "-1"],
    ["--reasoning-budget", "x1"], ["--chat-template-kwargs", '{"reasoning_effort":"high"}'],
    ["--chat-template-kwargs", '{"reasoning_effort" : "NONE"}'], ["--chat-template-kwargs", '{"reasoning_effort":"weird"}'],
    ["--chat-template-kwargs", '{"enable_thinking":false}'], ["--reasoning"], ["--think-budget"],
    ["--metrics", "--REASONING", "off", "--slots", "--chat-template-kwargs", '{"reasoning_effort":"extra_high"}', "-x"],
]

CONTROL_NAMES = ["Qwen3.6-27B-Q4_K_M", "gemma-4-12B-it-qat-UD-Q4_K_XL", "  --weird name!!  ", "", "a" * 120 + "-x",
                 "Model.IQ2_XXS.gguf", "Llama-3-8B-i1-IQ4_XS", "MiniCPM-V-4_7-35B-A3B-IQ3_XS", "gpt-oss-20b-MXFP4_MOE",
                 "Foo-bf16", "bar-F32-v2", "x-TQ1_0", "NVFP4-model", "q4_k_m-lower", "Q8_0"]
CONTROL_PATHS = [r"M:\airllm-main\lmstudio-models\a\b.gguf", r"C:\Models\X Y\model.gguf", r"d:\m\..\n\q.gguf"]
RUNTIME_LABELS = ["b16_cuda_tritq_vllm_llama.cpp", "llama.cpp", "  ", "📁 my build", "ik_llama.cpp (HIP)", "Z" * 120]
BACKEND_CASES = [("b123_hip_llama.cpp", ""), ("x", r"C:\rocm\llama-server.exe"), ("vulkan build", ""),
                 ("b1_cuda_x", ""), ("oneapi-build", ""), ("metal", ""), ("_opencl_", ""), ("cpu-only build", ""),
                 ("plain", "llama-server"), ("hip/llama", "")]
COMMANDS = [
    (["llama-server", "-m", "a.gguf", "-c", "4096", "--ctx-size=8192"], ["-c", "--ctx-size"]),
    (["x", "-md", "d.gguf"], ["-md", "--model-draft"]),
    (["x", "-md"], ["-md", "--model-draft"]),
    (["x", "--mmproj=p.gguf"], ["--mmproj"]),
    (["x"], ["-np", "--parallel"]),
]
REDACT = [
    ["llama-server", "--api-key", "secret", "--port", "1"],
    ["llama-server", "--api-key=secret", "--hf-token", "t", "-hft=z", "--connect-code"],
    [],
]
API_KEYS = [["x", "--api-key", "k1"], ["x", "--api-key="], ["x", "--api-key=k2"], ["x"], ["x", "--api-key", ""]]


def control_golden():
    return {
        "model_ids": [
            {"name": n, "path": pth, "out": ql._control_model_id(type("E", (), {"name": n, "path": Path(pth)})())}
            for n in CONTROL_NAMES[:6] for pth in CONTROL_PATHS
        ],
        "quant": [{"name": n, "out": ql._control_quant_label(n)} for n in CONTROL_NAMES],
        "runtime_ids": [{"label": l, "out": ql._control_runtime_id(l)} for l in RUNTIME_LABELS],
        "backends": [{"label": l, "binary": b, "out": ql._control_runtime_backend(l, b)} for l, b in BACKEND_CASES],
        "command_values": [{"command": c, "flags": f, "out": ql._command_value(c, *f)} for c, f in COMMANDS],
        "redacted": [{"command": c, "out": ql._redacted_command_list(c)} for c in REDACT],
        "api_keys": [{"command": c, "out": ql._extract_server_api_key(c)} for c in API_KEYS],
    }


def theme_golden():
    import theme_dialog
    import theme_manager
    from PyQt6.QtGui import QColor

    colors = ["#000000", "#ffffff", "#777777", "#808080", "#1e1e2e", "#ff0000", "#00ff00", "#0000ff", "#f5c2e7", "#3a3a3a"]
    roles = list(theme_manager.COLOR_ROLES) + ["a_b_c", "mixedCase_role", "x1_y"]
    base = theme_manager.ThemeDefinition(id="dark", name="Dark", description="d", colors={}, source="builtin")
    user = theme_manager.ThemeDefinition(id="Mine", name="Mine", description="d", colors={}, source="user")
    cases = []
    for original in (base, user):
        for edited_id in ("dark", "DARK", "mine", "other"):
            edited = theme_manager.ThemeDefinition(id=edited_id, name="x", description="", colors={}, source="user")
            cases.append({"source": original.source, "id": original.id, "edited": edited_id,
                          "out": __import__("qt_launcher")._theme_replace_id(original, edited) or ""})
    copies = []
    for t in (base, user):
        c = theme_dialog.editable_theme_copy(t)
        copies.append({"source": t.source, "id": t.id, "name": t.name, "out_id": c.id, "out_name": c.name,
                       "out_source": c.source})
    return {
        "labels": [{"role": r, "out": theme_dialog._label(r)} for r in roles],
        "swatch": [{"color": c, "out": theme_dialog._swatch_text_color(QColor(c)),
                    "lum": theme_dialog._relative_luminance(QColor(c))} for c in colors],
        "replace_ids": cases,
        "copies": copies,
    }


def benchmark_plan_golden():
    """_benchmark_backend_key, _benchmark_environment_fingerprint,
    _benchmark_limits_for_workload and MainWindow._benchmark_snapshot."""
    import dataclasses

    import hardware
    import tuner

    def gpu(name, backend, device, vram=16384):
        return hardware.GPUInfo(index=0, name=name, vendor="amd", total_vram_mb=vram, free_vram_mb=vram // 2,
                                runtime_backend=backend, runtime_device=device)

    systems = {
        "none": [],
        "hip": [gpu("AMD Radeon RX 9070 XT", "ROCm", "ROCm0")],
        "mixed": [gpu("RX 9070 XT", "hip", "ROCm0"), gpu("RTX 5060 Ti", "cuda", "CUDA0", 16000)],
        "other-only": [gpu("Mystery", "weird", "W0")],
        "empty-backend": [gpu("RX 6600", None, None, 8192), gpu("iGPU", "", "", 512)],
    }

    def system(key):
        return hardware.SystemInfo(os_name="Windows 10", cpu_name="AMD Ryzen 7 5800X3D", cpu_cores_physical=8,
                                   cpu_cores_logical=16, total_ram_gb=64.0, free_ram_gb=40.0, gpus=systems[key])

    def sys_json(key):
        return {"os_name": "Windows 10", "cpu_name": "AMD Ryzen 7 5800X3D", "cpu_cores_physical": 8,
                "cpu_cores_logical": 16, "total_ram_gb": 64.0, "free_ram_gb": 40.0,
                "gpus": [{"name": g.name, "total_vram_mb": g.total_vram_mb, "free_vram_mb": g.free_vram_mb,
                          "runtime_backend": g.runtime_backend, "runtime_device": g.runtime_device}
                         for g in systems[key]]}

    runtimes = ["C:/llama/b9000_hip_llama.cpp/llama-server.exe", "D:/x/vulkan-build/llama-server",
                "llama-server-cuda", "/opt/cpu_only/llama-server", "plain", "x-sycl-y", "rocm"]
    backend_keys = [{"runtime": r, "build_name": b, "system": k, "out": ql._benchmark_backend_key(r, system(k), b)}
                    for r in runtimes for b in ("", "Metal build", "foo_cuda_bar") for k in systems]
    repo = str(REPO)
    readme = str(REPO / "README.md")
    configs = {
        "plain": dict(ctx=32768, ngl=999, threads=8, batch_threads=16, batch=2048, ubatch=512, cache_k="q8_0",
                      cache_v="q8_0", flash_attn=True, sampling={"temperature": 0.6, "top_k": 20, "top_p": 0.95}),
        "rich": dict(ctx=131072, ngl=40, threads=12, batch_threads=24, batch=4096, ubatch=1024, cache_k="q4_0",
                     cache_v="f16", flash_attn=False, n_cpu_moe=7, tensor_split="0.400,0.600", main_gpu=1,
                     no_kv_offload=True, rope_scaling=True, rope_scale_factor=4.0, draft_n_max=6, numa="distribute",
                     load_mode="mmap", metrics_enabled=False, slots_api_enabled=True,
                     extra_cli_flags=["--jinja", "--reasoning", "off", "--reasoning-budget", "512", "--verbose",
                                      "--reasoning-preserve", "--foo", "bar", "--metrics"],
                     sampling={"temperature": 1, "top_k": "30", "min_p": 0.0, "repeat_penalty": 1.1,
                               "presence_penalty": 0.5}),
        "zero": dict(ctx=4096, ngl=0, threads=1, batch_threads=1, batch=128, ubatch=64, cache_k="f16", cache_v="f16",
                     flash_attn=False, rope_scale_factor=0.0, numa="", mlock=True, sampling={}),
    }
    fingerprints = []
    for runtime in (readme, "C:/definitely/missing/llama-server.exe"):
        for build in (None, 12623):
            for key in ("none", "mixed"):
                for cname, cfg in configs.items():
                    out = ql._benchmark_environment_fingerprint(runtime, build, system(key), tuner.TunedConfig(**cfg))
                    fingerprints.append({"runtime": runtime.replace(repo, "{REPO}"), "build": build, "system": key,
                                         "config": cname, "out": out})
    limits = [{"type": t, "fraction": f, "out": dataclasses.asdict(ql._benchmark_limits_for_workload(t, f))}
              for t in ("fast", "quick", "custom", "other") for f in (0.03125, 0.125, 0.5)]
    snapshots = []
    for cname, cfg in configs.items():
        for validated in (False, True):
            snap = ql.MainWindow._benchmark_snapshot(tuner.TunedConfig(**cfg), validated_exact_context=validated)
            snap.pop("saved_at")
            snapshots.append({"config": cname, "validated": validated, "out": snap})
    for fp in fingerprints:
        rp = fp["out"]["runtime_path"]
        for variant in (repo, repo.lower(), repo.replace("\\", "/"), repo.replace("\\", "/").lower()):
            rp = rp.replace(variant, "{REPO}")
        fp["out"]["runtime_path"] = rp.replace("\\", "/")
    return {"systems": {k: sys_json(k) for k in systems}, "backend_keys": backend_keys,
            "configs": {k: dataclasses.asdict(tuner.TunedConfig(**v)) for k, v in configs.items()},
            "fingerprints": fingerprints, "limits": limits, "snapshots": snapshots}


def modeled_golden():
    extras_lists = [[], ["--reasoning-format", "deepseek", "--sleep-idle-seconds", "90000", "--spec-draft-sampling",
                         "GREEDY", "--spec-draft-n-ubatch", "99999", "--x"],
                    ["--reasoning-format", "bogus", "--sleep-idle-seconds", "x", "--spec-draft-sampling", "fast",
                     "--spec-draft-n-ubatch", "1.5", "--sleep-idle-seconds"],
                    ["--Sleep-Idle-Seconds", " -7 ", "--spec-draft-n-ubatch", "-4", "--reasoning-format"],
                    ["--reasoning-effort", "default", "--reasoning-effort", "None", "--reasoning-effort", "xhigh",
                     "--reasoning-effort", "bogus", "--chat-template-kwargs", '{"reasoning_effort": "max"}']]
    modeled = []
    for ex in extras_lists:
        r, b, left = ql.ExpertPanel._parse_reasoning_from_extras(list(ex))
        fmt, sleep, samp, ub, left2 = ql.ExpertPanel._parse_modeled_value_extras(list(left))
        modeled.append({"in": ex, "reasoning": r, "budget": b, "format": fmt, "sleep": sleep,
                               "sampling": samp, "ubatch": ub, "leftover": left2})
    return modeled


def main():
    out = {
        "user": "parity-user",
        "instance_keys": [{"dir": d, "key": single_instance.instance_key(Path(d))} for d in DIRS],
        "list2cmdline": [{"args": a, "out": subprocess.list2cmdline(a)} for a in ARGS],
        "desktop": [{"args": a, "out": startup_manager._linux_exec_line(a)} for a in ARGS],
        "clean_names": [{"name": n, "out": ql._clean_model_name(n)} for n in NAMES],
        "reasoning_extras": [
            dict(zip(("reasoning", "budget", "leftover"), ql.ExpertPanel._parse_reasoning_from_extras(e)), extras=e)
            for e in EXTRAS
        ],
        "modeled_extras": modeled_golden(),
        "control": control_golden(),
        "theme": theme_golden(),
        "gpu_labels": [{"name": n, "out": ql.MainWindow._gpu_short_label(n)} for n in GPUS],
        "benchmark_plan": benchmark_plan_golden(),
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
