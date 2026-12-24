"""Golden outputs of tuner.build_command and the diffusion command builders.

Usage (repository root): python tests/parity/generate_command_golden.py

The llama-server probes are replaced by fixed tables per fake binary name
(build number and the --help flag set), so no binary is executed.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from python_repo import python_repo  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = python_repo()
OUT = HERE.parent / "fixtures" / "golden" / "command.json"
sys.path.insert(0, str(REPO))

import scanner  # noqa: E402
import settings_loader  # noqa: E402
import tuner  # noqa: E402

GB = 1024 ** 3
SPEC = ["--spec-type", "--spec-draft-n-max", "-md", "--cache-ram", "--fit"]
RUNTIMES = {
    "srv-new": {"build": 11700, "flags": SPEC},
    "srv-old": {"build": 9000, "flags": ["--cache-ram", "--fit"]},
    "srv-unknown": {"build": None, "flags": None},
    "srv-broken": {"build": 11000, "flags": SPEC},
    "": {"build": None, "flags": None},
}
tuner.probe_binary_build_number = lambda b: RUNTIMES.get(b, {}).get("build")
tuner._probe_binary_build_number = lambda b: RUNTIMES.get(b, {}).get("build")
tuner._probe_supported_flags = lambda b: (set(RUNTIMES[b]["flags"]) if RUNTIMES.get(b, {}).get("flags") is not None
                                          else None)

QWEN35 = {"general.architecture": "qwen35", "qwen35.block_count": 64, "qwen35.context_length": 262144}
MODELS = {
    "dense": dict(name="Llama-3.1-8B-Instruct-Q4_K_M", md={"general.architecture": "llama", "llama.block_count": 32}),
    "vision": dict(name="gemma-3-12b-it-Q4_K_M", mmproj="mmproj-gemma3.gguf",
                   md={"general.architecture": "gemma3", "gemma3.block_count": 48}),
    "mtp": dict(name="Qwen3.6-27B-Q4_K_M", md={**QWEN35, "qwen35.nextn_predict_layers": 1}),
    "qwen35-vision": dict(name="Qwen3.8-27B-Q4_K_M", mmproj="mmproj-qwen.gguf", md=dict(QWEN35)),
    "qwen4exp": dict(name="Qwen4exp-30B-Q4_K_M", md={"general.architecture": "qwen4exp", "qwen4exp.block_count": 48,
                                                     "qwen4exp.nextn_predict_layers": 1}),
    # 5.7.1: official Qwen4 (pre-tokenizer qwen4) keeps embedded draft-mtp
    "qwen4": dict(name="Qwen4-35B-A3B-UD-Q6_K_XL", md={"general.architecture": "qwen4exp", "qwen4exp.block_count": 41,
                                                       "qwen4exp.nextn_predict_layers": 1,
                                                       "tokenizer.ggml.pre": "qwen4"}),
    "lazy": dict(name="gemma-3n-E4B-it-Q8_0", md={"general.architecture": "gemma3n", "gemma3n.block_count": 35,
                                                   "__read_lazy_tensor_bytes__": int(4.2 * GB)}),
    "kolibri": dict(name="Kolibri-1-7B-Q8_0", md={"general.architecture": "kolibri1", "kolibri1.block_count": 28}),
    "blocked": dict(name="VoxCPM2-BaseLM-Q8_0", md={"general.architecture": "minicpm"}),
    # 5.7.2: looped Inkling 2 Mini (24 physical blocks -> 48 cache slots)
    "inkling-loop": dict(name="Inkling-2-Mini-IQ3_S", md={
        "general.architecture": "inkling2_loop", "inkling2_loop.block_count": 24, "inkling2_loop.loop.start": 6,
        "inkling2_loop.loop.end": 18, "inkling2_loop.loop.count": 3}),
}
# 5.8.9 (upstream 5.8.7): models without shiftable cache or without generated tokens. Kept out of the large
# product below.
def _swa(window):
    return {"general.architecture": "gemma3", "gemma3.block_count": 48, "gemma3.attention.sliding_window": window}


CACHE_MODELS = {
    "kev": dict(name="Kev-4B-Q4_K_M", md={**QWEN35, "qwen35.decision.type": "kev"}),
    "clef2": dict(name="CLEF-2-Q8", md={"general.architecture": "clef2"}),
    "encoder": dict(name="embeddinggemma-2-Q8_0", md={"general.architecture": "gemma-embedding2",
                                                      "gemma-embedding2.attention.causal": False}),
    "mrope": dict(name="Qwen3.5-35B-A3B-Q6_K", md={**QWEN35, "qwen35.rope.dimension_sections": [11, 11, 10, 0]}),
    "mrope-zero": dict(name="Qwen3.5-text-Q6_K", md={**QWEN35, "qwen35.rope.dimension_sections": [0, 0, 0, 0]}),
    "swa-partial": dict(name="gemma-3-12b-text-Q8_0", md=_swa(1024)),
    "swa-equal": dict(name="gemma-3-12b-equal-Q8_0", md=_swa(32768)),
    "swa-odd": dict(name="gemma-3-12b-odd-Q8_0", md=_swa("n/a")),
    "step35": dict(name="Step-3.5-Flash-Q4_K_M", md={"general.architecture": "step35"}),
    "deepseek41": dict(name="DeepSeek-V4.1-Flash", md={"general.architecture": "deepseek41"}),
}
DRAFTS = {
    "none": None,
    "sibling": dict(name="Llama-3.2-1B-Instruct-Q8_0", md={"general.architecture": "llama", "llama.block_count": 16}),
    "assistant": dict(name="gemma-4-assistant-Q8_0", md={"general.architecture": "gemma4-assistant"}),
    "eagle3": dict(name="EAGLE3-Qwen3-8B", md={"general.architecture": "eagle3"}),
    "dflash": dict(name="Qwen3-8B-DFlash", md={"general.architecture": "dflash"}),
    "dflash2": dict(name="Qwen3.8-27B-DFlash2", md={"general.architecture": "dflash", "dflash.conv_kernel_size": 3,
                                                   "dflash.conv_group_size": 4, "dflash.selector_rank": 8,
                                                   "dflash.selector_top_k": 4}),
    "dspark": dict(name="Qwen3-8B-DSpark-Q8_0", md={"general.architecture": "dflash"}),
    "lilicorr": dict(name="Nemotron-LiLiCorr", md={"general.architecture": "dflash", "lilicorr.candidate_topk": 8}),
    "mtp-head": dict(name="Tess-4-MTP-head", md={**QWEN35, "qwen35.nextn_predict_layers": 1}),
    "blocked": dict(name="VoxCPM2-draft", md={"general.architecture": "minicpm"}),
    # 5.7.2: DSpark without confidence head (Inkling-2-Mini), anchored DSpark, renamed DFlash
    "dspark-nohead": dict(name="dspark-Inkling-2-Mini-Q8_0", md={
        "general.architecture": "dflash", "__dspark_scan__": "found", "__tensor_scan_complete__": True,
        "dflash.has_confidence_head": False, "dflash.block_size": 8, "dflash.sample_from_anchor": False,
        "dflash.has_markov_context": True}),
    "dspark-anchor": dict(name="Model-DSpark-anchor", md={
        "general.architecture": "dspark", "dflash.has_confidence_head": True, "dflash.block_size": 4,
        "dflash.sample_from_anchor": "yes", "dflash.has_markov_context": 1}),
    "dspark-strhead": dict(name="Model-DSpark-str", md={
        "general.architecture": "dspark", "dflash.has_confidence_head": "no", "dflash.block_size": "6",
        "dflash.sample_from_anchor": "maybe", "dflash.has_markov_context": "on"}),
    "dspark-renamed": dict(name="dspark-gemma-4-12B-it-Q8_0", md={
        "general.architecture": "dflash", "__dspark_scan__": "absent", "__tensor_scan_complete__": True,
        "dflash.block_size": 16}),
}
PROFILES = {
    "plain": dict(display_name="P", patterns=["x"], extra_args=["--jinja", "--no-context-shift"],
                  sampling={"chat": {"temperature": 0.6}}),
    "k4v": dict(display_name="K", patterns=["x"], ngram_method="ngram-map-k4v", ngram_k4v_size_n=0, draft_max=6,
                draft_p_min=0.6),
    "cache": dict(display_name="C", patterns=["x"], ngram_method="ngram-cache", ngram_n_match=0, ngram_n_min=12,
                  extra_args=["--reasoning-format", "none"]),
    "embed": dict(display_name="E", patterns=["x"], extra_args=["--embeddings"]),
    "blocked": dict(display_name="B", patterns=["x"], runtime_block_reason="Profile requires a fork build."),
    "diff": dict(display_name="D", patterns=["x"], sampling={"temperature": 0.25},
                 diffusion={"steps": 48, "algorithm": "entropy", "eps": 0.001, "n_predict": "256", "visual": 1,
                            "fork_args": ["--diffusion-eb", 3]}),
    "diff2": dict(display_name="D2", patterns=["x"], sampling={"chat": {}, "temperature": "hot"},
                  diffusion={"steps": "x", "algorithm": "7", "eps": 0.5, "block_length": 32}),
    "diff3": dict(display_name="D3", patterns=["x"], sampling={"chat": {"temperature": 1}},
                  diffusion={"algorithm": True, "eps": "1e-4", "n_predict": 0}),
    "diff4": dict(display_name="D4", patterns=["x"], diffusion={"algorithm": 2, "block_length": "z", "steps": 12.9}),
}
BASE_CFG = dict(ctx=32768, ngl=999, threads=8, batch_threads=16, batch=2048, ubatch=512, cache_k="q8_0",
                cache_v="q8_0", flash_attn=True,
                sampling={"temperature": 0.7, "top_k": 40, "top_p": 0.9, "min_p": 0.05, "repeat_penalty": 1.05,
                          "presence_penalty": 0.0},
                mlock=False, no_mmap=False, numa=None)
CONFIGS = {
    "base": {},
    "split-pinned": dict(tensor_split="0.000,1.000", main_gpu=1, draft_device="Vulkan1", mmproj_device="Vulkan1"),
    "split-wrong-main": dict(tensor_split="1.000,0.000", main_gpu=1, draft_device="Vulkan1", ngl=999),
    "split-nodevice": dict(tensor_split="0.400,0.600", main_gpu=0),
    "adaptive": dict(adaptive_memory=True, memory_disable_vision=True, memory_disable_draft=True, batch=2048,
                     ubatch=2048, prompt_cache_ram_mib=0, extra_cli_flags=["--op-offload", "--no-op-offload"]),
    "adaptive-keep": dict(adaptive_memory=True, n_cpu_moe=20, ngl=48, prompt_cache_ram_mib=512),
    "rich": dict(numa="distribute", no_context_shift=True, no_kv_offload=True, rope_scaling=True, rope_scale_factor=4.0,
                 n_cpu_moe=12, load_mode="mmap", no_mmproj_offload=True, mmproj_device="CUDA0", draft_n_max=3,
                 metrics_enabled=False, slots_api_enabled=True, prompt_cache_ram_mib=-1,
                 sampling={"temperature": 1.0, "top_k": 20, "top_p": 0.95, "min_p": 0.0, "repeat_penalty": 1.0}),
    "noflash": dict(flash_attn=False, rope_scaling=True, rope_scale_factor=1.0, mlock=True, no_mmap=True),
    "extras": dict(extra_cli_flags=["--jinja", "-c", "4096", "--load-mode=none", "--override-tensor", "a=CPU",
                                    "--override-tensor", "b=CPU", "-ot", "a=CPU", "--flash-attn", "off",
                                    "--tensor-read-lazy", "--no-mmap"]),
    "extras-swa-full": dict(extra_cli_flags=["--swa-full"]),
    "extras-mlock": dict(extra_cli_flags=["--load-mode", "mlock"]),
    "extras-lazy-off": dict(extra_cli_flags=["--lazy-mode", "off"]),
    "extras-legacy": dict(extra_cli_flags=["--mlock"]),
    # 5.6.5 / 5.6.6 flags: --ple/--shard (alias, repeatable), TTS options, MoE cache share
    "extras-shard": dict(extra_cli_flags=["--shard", "a.gguf", "--ple", "b.gguf", "--shard", "a.gguf",
                                          "--tts-voice", "alba", "--tts-lang", "de", "--tts-voice", "bert",
                                          "--moe-cache-cpu-share", "0.5", "--moe-cache-cpu-share", "0.25"]),
    # 5.6.9: two-value flags, merge-only aliases, new repeatable and value flags
    "extras-two": dict(extra_cli_flags=["--control-vector-layer-range", "1", "4", "--control-vector-layer-range",
                                        "2", "5", "--webui-config", "a.json", "--ui-config", "b.json", "-r", "x",
                                        "--reverse-prompt", "y", "-r", "x", "--n-predict", "5", "-n", "6",
                                        "--logit-bias", "1+2", "-l", "1+2", "--draft-p-min", "0.4",
                                        "--spec-draft-p-min", "0.3", "-s", "-1", "--seed", "7"]),
    "extras-two-short": dict(extra_cli_flags=["--draft-max", "3", "--control-vector-layer-range", "1"]),
    "no-sampling": dict(sampling={"temperature": 0.7}),
    # 5.7.2: Windows HIP --device reorder, single-GPU draft device, partial-ngl split
    "device-order": dict(tensor_split="12.000,36.000", main_gpu=1, device_order="ROCm1,ROCm0", draft_device="ROCm0",
                         mmproj_device="ROCm0"),
    "single-devd": dict(draft_device="CUDA0", mmproj_device="CUDA0", main_gpu=0),
    "split-ngl30": dict(tensor_split="0.000,1.000", main_gpu=0, draft_device="Vulkan1", ngl=30),
}
OPTIONS = {
    "default": {},
    "ngram": dict(enable_ngram=True),
    "nospec": dict(enable_speculative=False, enable_ngram=True),
    "nocache": dict(enable_prompt_cache=False, enable_metrics=True, enable_slots_api=False),
    "cache-arg": dict(prompt_cache_ram_mib=4096, extra_args=["--jinja", "--ctx-size", "999", "--cache-reuse", "0"],
                      host="0.0.0.0", port=8081),
}


def entry(spec):
    if spec is None:
        return None
    return scanner.ModelEntry(path=Path(spec["name"] + ".gguf"), name=spec["name"], group=".", size_bytes=GB,
                              metadata=dict(spec["md"]),
                              mmproj=Path(spec["mmproj"]) if spec.get("mmproj") else None)


def config_of(key):
    return tuner.TunedConfig(**{**BASE_CFG, **CONFIGS[key]})


def run(fn):
    try:
        return {"out": fn()}
    except ValueError as exc:
        return {"raises": ["ValueError", str(exc)]}
    except KeyError as exc:
        return {"raises": ["KeyError", str(exc)]}


def main():
    rows = []
    combos = itertools.product(MODELS, ("srv-new", "srv-old", "srv-unknown", "srv-broken"), DRAFTS,
                               ("base", "split-pinned", "split-nodevice", "adaptive", "rich"), ("default", "ngram"),
                               ("plain", "k4v"))
    for m, rt, d, c, o, p in combos:
        rows.append(dict(model=m, runtime=rt, draft=d, config=c, options=o, profile=p))
    for m, c, o, p in itertools.product(("dense", "vision", "lazy", "mtp", "qwen4exp", "qwen4"), CONFIGS, OPTIONS,
                                        ("plain", "cache", "blocked")):
        rows.append(dict(model=m, runtime="srv-new", draft="none", config=c, options=o, profile=p))
    for m, d in itertools.product(MODELS, DRAFTS):
        rows.append(dict(model=m, runtime="", draft=d, config="split-wrong-main", options="nospec", profile="cache"))
        rows.append(dict(model=m, runtime="srv-new", draft=d, config="split-wrong-main", options="default",
                         profile="plain"))
    for m, d, c, p in itertools.product(("dense", "inkling-loop", "qwen4"),
                                        ("none", "dspark", "dspark-nohead", "dspark-anchor", "dspark-strhead",
                                         "dspark-renamed", "dflash", "sibling"),
                                        ("base", "device-order", "single-devd", "split-ngl30", "split-pinned", "rich"),
                                        ("plain", "k4v")):
        rows.append(dict(model=m, runtime="srv-new", draft=d, config=c, options="default", profile=p))
    MODELS.update(CACHE_MODELS)
    for m, d, c, o, p in itertools.product((*CACHE_MODELS, "dense"), ("none", "sibling"),
                                           ("base", "extras-swa-full", "adaptive"), OPTIONS, ("plain", "embed")):
        rows.append(dict(model=m, runtime="srv-new", draft=d, config=c, options=o, profile=p))
    for r in rows:
        kw = dict(OPTIONS[r["options"]])
        r.update(run(lambda: tuner.build_command(
            entry(MODELS[r["model"]]), config_of(r["config"]),
            settings_loader.ModelProfile(**PROFILES[r["profile"]]), draft_model=entry(DRAFTS[r["draft"]]),
            server_binary=r["runtime"], **kw)))

    diffusion = []
    for m, c, p in itertools.product(("dense", "vision"), ("base", "split-pinned", "rich", "noflash"),
                                     ("plain", "diff", "diff2", "diff3", "diff4")):
        model, cfg = entry(MODELS[m]), config_of(c)
        prof = settings_loader.ModelProfile(**PROFILES[p])
        diffusion.append(dict(model=m, config=c, profile=p, kind="cli", **run(lambda: tuner.build_diffusion_command(
            model, cfg, prof, prompt="Hi" if c == "rich" else None, extra_args=["-s", "1"] if p == "diff" else None))))
        diffusion.append(dict(model=m, config=c, profile=p, kind="server",
                              **run(lambda: tuner.build_diffusion_server_command(
                                  model, cfg, prof, alias="dg" if c == "rich" else None,
                                  extra_args=["--api-key", "k"] if p == "diff" else None,
                                  enable_metrics=False if c == "noflash" else None,
                                  enable_slots_api=True if c == "noflash" else None))))
    alg = [{"in": v, "out": tuner._diffusion_algorithm_value(v)}
           for v in (None, "", True, False, 0, 4, 5, -1, "3", " 2 ", "9", "Confidence", "margin_based", "x", 2.0)]
    data = {"runtimes": RUNTIMES, "models": MODELS, "drafts": DRAFTS, "profiles": PROFILES, "base_config": BASE_CFG,
            "configs": {k: dataclasses.asdict(config_of(k)) for k in CONFIGS}, "options": OPTIONS, "cases": rows,
            "diffusion": diffusion, "algorithm": alg}
    OUT.write_text(json.dumps(data, ensure_ascii=False, indent=0) + "\n", encoding="utf-8")
    raised = sum(1 for r in rows if "raises" in r)
    print(f"wrote {OUT}: {len(rows)} build_command cases ({raised} raise), {len(diffusion)} diffusion, {len(alg)} alg")


if __name__ == "__main__":
    main()
