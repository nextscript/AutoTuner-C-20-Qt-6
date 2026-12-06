"""Golden outputs of tuner._compute_config on synthetic models and systems.

Usage (repository root): python tests/parity/generate_compute_golden.py

Host-dependent probes are pinned so the goldens are reproducible:
platform.system() -> "Windows", IsUserAnAdmin() -> the case's is_admin and
_memlock_limit_gb() -> None. mmproj paths do not exist, so Python uses its
6.0 GB fallback and a zero non-causal vision budget (as C++ does).
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from python_repo import python_repo  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = python_repo()
OUT = HERE.parent / "fixtures" / "golden" / "compute.json"
sys.path.insert(0, str(REPO))

import hardware  # noqa: E402
import performance_target  # noqa: E402
import scanner  # noqa: E402
import settings_loader  # noqa: E402
import tuner  # noqa: E402

GB = 1024 ** 3

_ADMIN = {"value": False}
tuner.platform = types.SimpleNamespace(system=lambda: "Windows")
tuner.ctypes = types.SimpleNamespace(
    windll=types.SimpleNamespace(shell32=types.SimpleNamespace(IsUserAnAdmin=lambda: 1 if _ADMIN["value"] else 0)))
tuner._memlock_limit_gb = lambda: None


def llama(layers, ctx, emb=4096, heads=32, kv=8):
    return {"general.architecture": "llama", "llama.block_count": layers, "llama.context_length": ctx,
            "llama.attention.head_count": heads, "llama.attention.head_count_kv": kv, "llama.embedding_length": emb}


def gpt_oss_exact():
    md = {"general.architecture": "gpt-oss", "gpt-oss.block_count": 24, "gpt-oss.context_length": 131072,
          "gpt-oss.attention.head_count": 64, "gpt-oss.attention.head_count_kv": 8,
          "gpt-oss.attention.key_length": 64, "gpt-oss.attention.value_length": 64,
          "gpt-oss.attention.sliding_window": 128, "gpt-oss.expert_count": 32, "gpt-oss.expert_used_count": 4,
          "__exact_moe_placement__": True, "__moe_expert_bytes_by_layer__": [int(0.48 * GB)] * 24,
          "__input_embedding_bytes__": int(0.55 * GB), "__tied_output_embedding__": True,
          "__prefer_cpu_tied_output__": False}
    return md


QWEN35 = {"general.architecture": "qwen35", "qwen35.block_count": 64, "qwen35.context_length": 262144,
          "qwen35.attention.head_count": 24, "qwen35.attention.head_count_kv": 4, "qwen35.attention.key_length": 256,
          "qwen35.attention.value_length": 256, "qwen35.embedding_length": 5120, "qwen35.ssm.conv_kernel": 4,
          "qwen35.ssm.inner_size": 6144, "qwen35.ssm.state_size": 128, "qwen35.ssm.group_count": 16,
          "qwen35.attention.recurrent_layers": [True, True, True, False] * 16}

MODELS = {
    "dense8b": dict(name="Llama-3.1-8B-Instruct-Q4_K_M", size=4.9, md=llama(32, 131072)),
    "dense70b": dict(name="Llama-3.3-70B-Instruct-Q4_K_M", size=40.0, md=llama(80, 131072, 8192, 64, 8)),
    "dense3b-short": dict(name="Phi-3-mini-4k-Q8_0", size=3.8, md=llama(32, 4096, 3072, 32, 32)),
    "moe30b": dict(name="Qwen3-30B-A3B-Q4_K_M", size=17.3, md={
        "general.architecture": "qwen3moe", "qwen3moe.block_count": 48, "qwen3moe.context_length": 262144,
        "qwen3moe.attention.head_count": 32, "qwen3moe.attention.head_count_kv": 4,
        "qwen3moe.attention.key_length": 128, "qwen3moe.attention.value_length": 128,
        "qwen3moe.embedding_length": 2048, "qwen3moe.expert_count": 128, "qwen3moe.expert_used_count": 8}),
    "moe235b": dict(name="Qwen3-235B-A22B-Q3_K_M", size=104.0, md={
        "general.architecture": "qwen3moe", "qwen3moe.block_count": 94, "qwen3moe.context_length": 131072,
        "qwen3moe.attention.head_count": 64, "qwen3moe.attention.head_count_kv": 4,
        "qwen3moe.attention.key_length": 128, "qwen3moe.attention.value_length": 128,
        "qwen3moe.expert_count": 128}),
    "gptoss-exact": dict(name="gpt-oss-20b-MXFP4", size=12.1, md=gpt_oss_exact()),
    "hybrid27b": dict(name="Qwen3.5-27B-Q4_K_M", size=16.2, md=dict(QWEN35)),
    "hybrid-mtp": dict(name="Qwen3.5-27B-MTP-Q4_K_M", size=16.6, md={**QWEN35, "qwen35.nextn_predict_layers": 1}),
    "vision12b": dict(name="gemma-3-12b-it-Q4_K_M", size=7.3, mmproj="missing-mmproj-gemma3.gguf", md={
        "general.architecture": "gemma3", "gemma3.block_count": 48, "gemma3.context_length": 131072,
        "gemma3.attention.head_count": 16, "gemma3.attention.head_count_kv": 8, "gemma3.attention.key_length": 256,
        "gemma3.attention.value_length": 256, "gemma3.attention.sliding_window": 1024,
        "gemma3.embedding_length": 3840}),
    "qwen4exp": dict(name="Qwen4exp-30B-Q4_K_M", size=18.0, md={
        "general.architecture": "qwen4exp", "qwen4exp.block_count": 48, "qwen4exp.context_length": 262144,
        "qwen4exp.attention.head_count": 16, "qwen4exp.attention.head_count_kv": 2,
        "qwen4exp.attention.key_length": 256, "qwen4exp.attention.value_length": 256,
        "qwen4exp.full_attention_interval": 4, "qwen4exp.attention.indexer.key_length": 128,
        "qwen4exp.ssm.conv_kernel": 4, "qwen4exp.ssm.inner_size": 4096, "qwen4exp.ssm.state_size": 128,
        "qwen4exp.ssm.group_count": 16}),
    "grok": dict(name="grok-2-Q2_K", size=80.0, md={
        "general.architecture": "grok", "grok.block_count": 64, "grok.context_length": 131072,
        "grok.attention.head_count": 64, "grok.attention.head_count_kv": 8, "grok.embedding_length": 8192,
        "grok.expert_count": 8}),
    "lazy": dict(name="gemma-3n-E4B-it-Q8_0", size=7.4, md={
        **llama(35, 32768, 2048, 8, 2), "__read_lazy_tensor_bytes__": int(4.2 * GB)}),
    "decision": dict(name="Clef-Flash-Decision", size=1.2, md={
        "general.architecture": "qwen3", "qwen3.block_count": 28, "qwen3.context_length": 262144,
        "qwen3.attention.head_count": 16, "qwen3.attention.head_count_kv": 8, "qwen3.embedding_length": 1024,
        "qwen3.decision.type": "clef"}),
    "sampling-gguf": dict(name="Mistral-Small-24B-Q4_K_M", size=14.3, md={
        **llama(40, 32768, 5120, 32, 8), "general.sampling.temp": 0.15, "general.sampling.top_k": 64,
        "general.sampling.top_p": 0.95}),
}
SPANS48 = [int(0.3 * GB)] * 48
MODELS["moe-spans"] = dict(name="Qwen3-30B-A3B-Instruct-Q4_K_M", size=17.3, md={
    **MODELS["moe30b"]["md"], "__moe_expert_bytes_by_layer__": SPANS48, "__input_embedding_bytes__": int(0.3 * GB)})
MODELS["moe-spans-tied"] = dict(name="Qwen3-30B-A3B-Tied-Q4_K_M", size=17.3, mmproj="missing-mmproj-qwen.gguf", md={
    **MODELS["moe-spans"]["md"], "__tied_output_embedding__": True})
MODELS["moe-spans-big"] = dict(name="Qwen3-Coder-80B-A3B-Q4_K_M", size=30.0, md={
    **MODELS["moe30b"]["md"], "__moe_expert_bytes_by_layer__": [int(0.55 * GB)] * 48})
# 5.7.2: looped Inkling 2 Mini (24 physical blocks -> 48 cache slots) and an all-SWA drafter target
_INK_PAT = [i % 6 != 5 for i in range(24)]
MODELS["inkling-loop"] = dict(name="Inkling-2-Mini-IQ3_S", size=40.0, md={
    "general.architecture": "inkling2_loop", "inkling2_loop.block_count": 24, "inkling2_loop.context_length": 1048576,
    "inkling2_loop.loop.start": 6, "inkling2_loop.loop.end": 18, "inkling2_loop.loop.count": 3,
    "inkling2_loop.attention.head_count": 18, "inkling2_loop.attention.head_count_kv": 8,
    "inkling2_loop.attention.key_length": 128, "inkling2_loop.attention.value_length": 128,
    "inkling2_loop.embedding_length": 2304, "inkling2_loop.attention.sliding_window": 1024,
    "inkling2_loop.attention.sliding_window_pattern": _INK_PAT, "inkling2_loop.shortconv.l_cache": 4,
    "inkling2_loop.expert_count": 64, "inkling2_loop.expert_used_count": 8})
MODELS["inkling-dense-loop"] = dict(name="Inkling-2-Mini-Dense-Q8_0", size=9.0, md={
    **{k: v for k, v in MODELS["inkling-loop"]["md"].items() if "expert" not in k}})
MODELS["swa-mla"] = dict(name="Ling-3.0-flash-Q4_K_M", size=20.0, md={
    "general.architecture": "bailingmoe3", "bailingmoe3.block_count": 8, "bailingmoe3.context_length": 131072,
    "bailingmoe3.attention.head_count": 32, "bailingmoe3.attention.head_count_kv": [1, 1, 0, 1] * 2,
    "bailingmoe3.attention.key_length": 576, "bailingmoe3.attention.value_length": 512,
    "bailingmoe3.attention.key_length_mla": 192, "bailingmoe3.attention.value_length_mla": 128,
    "bailingmoe3.attention.sliding_window": 4096,
    "bailingmoe3.attention.sliding_window_pattern": [False, True, True, True] * 2, "bailingmoe3.expert_count": 64})
DRAFT = dict(name="Llama-3.2-1B-Instruct-Q8_0", size=1.3, md=llama(16, 131072, 2048, 32, 8))


def gpu(i, name, vendor, total, free, hip=None, backend=None, device=None, unified=False):
    return dict(index=i, name=name, vendor=vendor, total_vram_mb=total, free_vram_mb=free, hip_index=hip,
                runtime_backend=backend, runtime_device=device, unified_memory=unified)


SYSTEMS = {
    "cpu": dict(phys=8, log=16, ram=(32.0, 24.0), gpus=[]),
    "nv16": dict(phys=8, log=16, ram=(64.0, 48.0),
                 gpus=[gpu(0, "NVIDIA GeForce RTX 5060 Ti", "nvidia", 16311, 15100, 0, "CUDA", "CUDA0")]),
    "amd8": dict(phys=6, log=12, ram=(16.0, 10.0), gpus=[gpu(0, "AMD Radeon RX 7600", "amd", 8176, 7300)]),
    "dual-vk": dict(phys=16, log=32, ram=(128.0, 100.0), gpus=[
        gpu(0, "AMD Radeon AI PRO R9700", "amd", 32624, 30900, 1, "Vulkan", "Vulkan1"),
        gpu(1, "AMD Radeon RX 9070 XT", "amd", 16304, 14800, 0, "Vulkan", "Vulkan0")]),
    "dual-nohip": dict(phys=12, log=24, ram=(64.0, 50.0), gpus=[
        gpu(0, "AMD Radeon RX 9070 XT", "amd", 16304, 14800),
        gpu(1, "AMD Radeon AI PRO R9700", "amd", 32624, 30900)]),
    "dual-cuda": dict(phys=24, log=48, ram=(256.0, 220.0), gpus=[
        gpu(0, "NVIDIA GeForce RTX 3090", "nvidia", 24576, 23500, 0, "CUDA", "CUDA0"),
        gpu(1, "NVIDIA GeForce RTX 4090", "nvidia", 24564, 23800, 1, "CUDA", "CUDA1")]),
    "apple": dict(phys=12, log=12, ram=(64.0, 46.0),
                  gpus=[gpu(0, "Apple M3 Max", "apple", 49152, 44000, 0, "Metal", "MTL0", True)]),
    "vk8": dict(phys=8, log=16, ram=(32.0, 26.0),
                gpus=[gpu(0, "AMD Radeon RX 7600", "amd", 8176, 7400, 0, "Vulkan", "Vulkan0")]),
    "vk12": dict(phys=6, log=12, ram=(16.0, 12.5),
                 gpus=[gpu(0, "AMD Radeon RX 6700 XT", "amd", 12272, 11000, 0, "Vulkan", "Vulkan0")]),
    "vk8-linux": dict(os="Linux", phys=8, log=16, ram=(32.0, 26.0),
                      gpus=[gpu(0, "AMD Radeon RX 7600", "amd", 8176, 7400, 0, "Vulkan", "Vulkan0")]),
    "dual-cuda-linux": dict(os="Linux", phys=24, log=48, ram=(256.0, 220.0), gpus=[
        gpu(0, "NVIDIA GeForce RTX 3090", "nvidia", 24576, 23500, 0, "CUDA", "CUDA0"),
        gpu(1, "NVIDIA GeForce RTX 4090", "nvidia", 24564, 23800, 1, "CUDA", "CUDA1")]),
    # 5.7.2: Windows ROCm ignores HIP_VISIBLE_DEVICES order -> explicit --device
    "dual-hip": dict(phys=16, log=32, ram=(128.0, 100.0), gpus=[
        gpu(0, "AMD Radeon AI PRO R9700", "amd", 32624, 30900, 0, "ROCm", "ROCm0"),
        gpu(1, "AMD Radeon RX 9070 XT", "amd", 16304, 14800, 1, "ROCm", "ROCm1")]),
    "dual-hip-linux": dict(os="Linux", phys=16, log=32, ram=(128.0, 100.0), gpus=[
        gpu(0, "AMD Radeon AI PRO R9700", "amd", 32624, 30900, 0, "ROCm", "ROCm0"),
        gpu(1, "AMD Radeon RX 9070 XT", "amd", 16304, 14800, 1, "ROCm", "ROCm1")]),
    "dual-vk-small-first": dict(phys=16, log=32, ram=(128.0, 100.0), gpus=[
        gpu(0, "AMD Radeon RX 9070 XT", "amd", 16304, 14800, 0, "Vulkan", "Vulkan0"),
        gpu(1, "AMD Radeon AI PRO R9700", "amd", 32624, 30900, 1, "Vulkan", "Vulkan1")]),
    "tiny": dict(phys=4, log=4, ram=(8.0, 2.5), gpus=[gpu(0, "NVIDIA GeForce GTX 1650", "nvidia", 4096, 3500)]),
}

PROFILES = {
    "fallback": dict(display_name="Default", sampling={"temperature": 0.7, "top_k": 40, "repeat_penalty": 1.1}),
    "matched": dict(display_name="Llama", patterns=["llama"], max_context=131072, extra_args=["--jinja", ""],
                    sampling={"chat": {"temperature": 0.6, "top_p": 0.9}, "coding": {"temperature": 0.2,
                                                                                  "top_k": 20}}),
    "rope": dict(display_name="Qwen", patterns=["qwen"], max_context=262144, rope_scale_enabled=True,
                 rope_scale_max_ctx=1048576, rope_scale_factor=4.0, recommended_kv_quant="q8_0",
                 sampling={"coding": {"temperature": 0.3}}),
    "noflash": dict(display_name="NoFA", patterns=["x"], max_context=32768, flash_attn=False,
                    recommended_kv_quant="q4_0"),
    "diffusion": dict(display_name="DiffusionGemma", patterns=["gemma"], max_context=4096,
                      runner="llama-diffusion-gemma-server"),
    "low": dict(display_name="LowVRAM", patterns=["m"], max_context=65536, performance_target="low_vram"),
}


def model_of(spec):
    return scanner.ModelEntry(path=Path(spec["name"] + ".gguf"), name=spec["name"], group=".",
                              size_bytes=int(spec["size"] * GB), metadata=dict(spec["md"]),
                              mmproj=Path(spec["mmproj"]) if spec.get("mmproj") else None)


def system_of(spec):
    total_ram, free_ram = spec["ram"]
    return hardware.SystemInfo(os_name=spec.get("os", "Windows"), cpu_name="cpu", cpu_cores_physical=spec["phys"],
                               cpu_cores_logical=spec["log"], total_ram_gb=total_ram, free_ram_gb=free_ram,
                               gpus=[hardware.GPUInfo(**g) for g in spec["gpus"]])


def run(case):
    _ADMIN["value"] = case.get("admin", False)
    model = model_of(MODELS[case["model"]])
    system = system_of(SYSTEMS[case["system"]])
    profile = settings_loader.ModelProfile(**PROFILES[case["profile"]])
    kwargs = dict(case.get("kw", {}))
    if case.get("target"):
        kwargs["perf_target"] = performance_target.resolve_performance_target(case["target"])
    if case.get("draft"):
        kwargs["draft_model"] = model_of(DRAFT)
    fn = tuner.compute_config if case.get("full") else tuner._compute_config
    try:
        cfg = fn(model, system, profile, **kwargs)
    except (MemoryError, ValueError) as exc:
        return {"raises": [type(exc).__name__, str(exc)]}
    return {"out": dataclasses.asdict(cfg)}


def cases():
    out = []
    for m, s, t in itertools.product(MODELS, SYSTEMS, (None, "safe", "throughput", "low_vram")):
        prof = {"dense8b": "matched", "dense70b": "matched", "moe30b": "rope", "hybrid27b": "rope",
                "hybrid-mtp": "rope", "qwen4exp": "rope", "dense3b-short": "noflash"}.get(m, "fallback")
        out.append({"model": m, "system": s, "profile": prof, "target": t})
    variants = [
        {"kw": {"user_ctx": 65536}}, {"kw": {"user_ctx": 1000000}}, {"kw": {"user_ctx": 3000}},
        {"kw": {"force_cache_k": "f16", "force_cache_v": "f16"}}, {"kw": {"force_cache_k": "q4_0"}},
        {"kw": {"turbo_kv": True}}, {"kw": {"turbo_kv": True, "force_cache_k": "q8_0", "force_cache_v": "q4_0"}},
        {"kw": {"force_flash_attn": False}}, {"kw": {"force_ngl": 10}}, {"kw": {"force_ngl": 999}},
        {"kw": {"force_n_cpu_moe": 12}}, {"kw": {"force_n_cpu_moe": 0}}, {"kw": {"force_n_parallel": 3}},
        {"kw": {"force_draft_n_max": 6}}, {"kw": {"force_rope_scale": True}}, {"kw": {"force_rope_scale": False}},
        {"kw": {"force_rope_scale": True, "user_ctx": 400000}},
        {"kw": {"gpu_priorities": {"AMD Radeon RX 9070 XT": 5}}}, {"kw": {"gpu_priorities": {"rx 9070": 3}}},
        {"kw": {"gpu_priorities": {"radeon 4090": 9}}}, {"kw": {"force_gpu": "9070"}}, {"kw": {"force_gpu": "1"}},
        {"kw": {"no_mmproj_offload": True}}, {"kw": {"prompt_cache_ram_mib": -1}},
        {"kw": {"prompt_cache_ram_mib": 0}}, {"kw": {"ram_safety_gb": 6.0, "vram_safety_gb": 2.0}},
        {"kw": {"force_mlock": True}}, {"kw": {"force_mlock": True}, "admin": True}, {"admin": True},
        {"kw": {"mode": "coding"}}, {"draft": True}, {"draft": True, "kw": {"force_draft_n_max": 3}},
    ]
    for (m, prof), s, v in itertools.product(
            (("dense8b", "matched"), ("moe30b", "rope"), ("vision12b", "fallback"), ("dense70b", "matched"),
             ("hybrid27b", "rope"), ("gptoss-exact", "low")),
            ("nv16", "dual-vk", "dual-nohip", "dual-cuda", "cpu", "apple"), variants):
        out.append({"model": m, "system": s, "profile": prof, **v})
    for s in ("nv16", "dual-vk", "apple"):
        out.append({"model": "vision12b", "system": s, "profile": "diffusion"})
        out.append({"model": "vision12b", "system": s, "profile": "diffusion", "kw": {"user_ctx": 16384}})
        out.append({"model": "dense8b", "system": s, "profile": "low"})
    full_models = ("dense8b", "dense70b", "moe30b", "moe235b", "gptoss-exact", "hybrid27b", "vision12b", "qwen4exp",
                   "decision", "lazy", "moe-spans", "moe-spans-tied", "moe-spans-big")
    for m, s, t in itertools.product(full_models, SYSTEMS, (None, "throughput", "low_vram")):
        prof = {"dense8b": "matched", "dense70b": "matched", "moe30b": "rope", "hybrid27b": "rope",
                "qwen4exp": "rope", "moe-spans": "rope"}.get(m, "fallback")
        out.append({"full": True, "model": m, "system": s, "profile": prof, "target": t})
    full_variants = [{"kw": {"user_ctx": 32768}}, {"kw": {"prompt_cache_ram_mib": 0}}, {"kw": {"force_mlock": True}},
                     {"draft": True}, {"kw": {"force_n_parallel": 2}}, {"kw": {"ram_safety_gb": 4.0}},
                     {"kw": {"force_rope_scale": True}}, {"kw": {"no_mmproj_offload": True}}]
    for (m, prof), s, v in itertools.product(
            (("moe-spans", "rope"), ("moe-spans-tied", "fallback"), ("moe-spans-big", "fallback"),
             ("dense70b", "matched"), ("moe235b", "fallback"), ("vision12b", "diffusion")),
            ("vk8", "vk12", "vk8-linux", "dual-vk", "dual-cuda", "dual-cuda-linux"), full_variants):
        out.append({"full": True, "model": m, "system": s, "profile": prof, **v})
    # 5.7.2 cases
    for m, s, v in itertools.product(
            ("inkling-loop", "inkling-dense-loop", "swa-mla", "moe30b", "dense8b", "hybrid-mtp", "qwen4exp"),
            ("dual-hip", "dual-hip-linux", "dual-vk-small-first", "dual-vk", "nv16"),
            ({}, {"draft": True}, {"target": "throughput"}, {"kw": {"user_ctx": 65536}},
             {"kw": {"force_cache_k": "q4_0", "force_cache_v": "q4_0"}}, {"full": True},
             {"full": True, "draft": True})):
        prof = {"dense8b": "matched", "moe30b": "rope", "hybrid-mtp": "rope", "qwen4exp": "rope"}.get(m, "fallback")
        out.append({"model": m, "system": s, "profile": prof, **v})
    return out


def buffers():
    rows = []
    for ctx, ub, split, gpu_, embd in itertools.product((0, 4096, 262144, 1048576), (0, 128, 512, 4096),
                                                        (False, True), (False, True), (0, 2048, None)):
        args = (ctx, ub, split, gpu_) + (() if embd is None else (embd,))
        rows.append({"in": [ctx, ub, split, gpu_, embd], "out": list(tuner.compute_buffer_estimate_gb(*args))})
    splits = []
    for ts in (None, "", "1.000", "0.000,1.000", "0.4,0.6", "12.000,36.000,0", "x,1", " 2 ,nan,inf", "-1,3"):
        cfg = tuner.TunedConfig(ctx=1, ngl=1, threads=1, batch_threads=1, batch=1, ubatch=1, cache_k="f16",
                                cache_v="f16", flash_attn=True, sampling={}, mlock=False, no_mmap=False, numa=None,
                                tensor_split=ts)
        splits.append({"ts": ts, "count": tuner._split_device_count(cfg)})
    return {"estimate": rows, "split_count": splits}


def main():
    rows = []
    for case in cases():
        rows.append({**case, **run(case)})
    data = {"buffers": buffers(), "models": MODELS, "draft": DRAFT, "systems": SYSTEMS, "profiles": PROFILES, "cases": rows}
    OUT.write_text(json.dumps(data, ensure_ascii=False, indent=0) + "\n", encoding="utf-8")
    raised = sum(1 for r in rows if "raises" in r)
    print(f"wrote {OUT}: {len(rows)} cases ({raised} raise)")


if __name__ == "__main__":
    main()
