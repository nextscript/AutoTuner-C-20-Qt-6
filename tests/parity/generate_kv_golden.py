"""Golden outputs of tuner.py's KV / recurrent / MoE sizing helpers.

Usage (repository root): python tests/parity/generate_kv_golden.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from python_repo import python_repo  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = python_repo()
OUT = HERE.parent / "fixtures" / "golden" / "kv.json"
sys.path.insert(0, str(REPO))

import scanner  # noqa: E402
import tuner  # noqa: E402

G4 = [8, 8, 8, 8, 8, 2] * 5
# Inkling-2-Mini (inkling2_loop): core [6, 18) x 3 passes, 4 of 24 physical blocks full attention
_INK_PAT = [i % 6 != 5 for i in range(24)]
INK_LOOP = {"general.architecture": "inkling2_loop", "inkling2_loop.block_count": 24,
            "inkling2_loop.loop.start": 6, "inkling2_loop.loop.end": 18, "inkling2_loop.loop.count": 3,
            "inkling2_loop.attention.head_count": 18, "inkling2_loop.attention.head_count_kv": 8,
            "inkling2_loop.attention.key_length": 128, "inkling2_loop.attention.value_length": 128,
            "inkling2_loop.embedding_length": 2304, "inkling2_loop.attention.sliding_window": 1024,
            "inkling2_loop.attention.sliding_window_pattern": _INK_PAT, "inkling2_loop.shortconv.l_cache": 4,
            "inkling2_loop.expert_count": 64}
P4 = [True, True, True, True, True, False] * 5
CASES = [
    ("llama-gqa", {"general.architecture": "llama", "llama.block_count": 32, "llama.attention.head_count": 32,
                   "llama.attention.head_count_kv": 8, "llama.embedding_length": 4096}),
    ("no-gqa", {"general.architecture": "llama", "llama.block_count": 24, "llama.attention.head_count": 16,
                "llama.embedding_length": 2048}),
    ("explicit-dims", {"general.architecture": "qwen3", "qwen3.block_count": 36, "qwen3.attention.head_count": 32,
                       "qwen3.attention.head_count_kv": 8, "qwen3.attention.key_length": 128,
                       "qwen3.attention.value_length": 96, "qwen3.embedding_length": 4096}),
    ("gemma4-swa", {"general.architecture": "gemma4", "gemma4.block_count": 30, "gemma4.attention.head_count": 16,
                    "gemma4.attention.head_count_kv": G4, "gemma4.attention.sliding_window_pattern": P4,
                    "gemma4.attention.key_length": 256, "gemma4.attention.value_length": 256,
                    "gemma4.attention.sliding_window": 1024}),
    ("gemma4-nopattern", {"general.architecture": "gemma4", "gemma4.block_count": 30, "gemma4.attention.head_count": 16,
                          "gemma4.attention.head_count_kv": G4, "gemma4.embedding_length": 2816}),
    ("broadcast", {"general.architecture": "diffusion-gemma", "diffusion-gemma.block_count": 30,
                   "diffusion-gemma.attention.head_count_kv": [2], "diffusion-gemma.attention.sliding_window_pattern": [False],
                   "diffusion-gemma.attention.key_length": 256, "diffusion-gemma.attention.value_length": 256}),
    ("hybrid-qwen35", {"general.architecture": "qwen35", "qwen35.block_count": 64, "qwen35.attention.head_count": 24,
                       "qwen35.attention.head_count_kv": 4, "qwen35.attention.key_length": 256,
                       "qwen35.attention.value_length": 256, "qwen35.embedding_length": 5120,
                       "qwen35.ssm.conv_kernel": 4, "qwen35.ssm.inner_size": 6144, "qwen35.ssm.state_size": 128,
                       "qwen35.ssm.group_count": 16, "qwen35.attention.recurrent_layers": [True, True, True, False] * 16}),
    ("gpt-oss", {"general.architecture": "gpt-oss", "gpt-oss.block_count": 24, "gpt-oss.attention.head_count": 64,
                 "gpt-oss.attention.head_count_kv": 8, "gpt-oss.attention.key_length": 64,
                 "gpt-oss.attention.value_length": 64, "gpt-oss.attention.sliding_window": 128,
                 "gpt-oss.expert_count": 32}),
    ("mla", {"general.architecture": "deepseek2", "deepseek2.block_count": 61, "deepseek2.attention.head_count": 128,
             "deepseek2.attention.head_count_kv": 1, "deepseek2.attention.key_length": 576,
             "deepseek2.attention.value_length": 512, "deepseek2.attention.key_length_mla": 192,
             "deepseek2.attention.value_length_mla": 128, "deepseek2.expert_count": 256}),
    ("qwen4exp", {"general.architecture": "qwen4exp", "qwen4exp.block_count": 48, "qwen4exp.attention.head_count": 16,
                  "qwen4exp.attention.head_count_kv": 2, "qwen4exp.attention.key_length": 256,
                  "qwen4exp.attention.value_length": 256, "qwen4exp.full_attention_interval": 4,
                  "qwen4exp.attention.indexer.key_length": 128, "qwen4exp.ssm.conv_kernel": 4,
                  "qwen4exp.ssm.inner_size": 4096, "qwen4exp.ssm.state_size": 128, "qwen4exp.ssm.group_count": 16}),
    ("rwkv7", {"general.architecture": "rwkv7", "rwkv7.block_count": 24, "rwkv7.embedding_length": 2048,
               "rwkv7.wkv.head_size": 64, "rwkv7.token_shift_count": 2}),
    ("mamba2", {"general.architecture": "mamba2", "mamba2.block_count": 48, "mamba2.ssm.conv_kernel": 4,
                "mamba2.ssm.inner_size": 5120, "mamba2.ssm.state_size": 128, "mamba2.ssm.group_count": 8}),
    ("lfm2", {"general.architecture": "lfm2", "lfm2.block_count": 16, "lfm2.embedding_length": 2048,
              "lfm2.shortconv.l_cache": 3, "lfm2.attention.head_count": 32, "lfm2.attention.head_count_kv": 8}),
    ("kimi-kda", {"general.architecture": "kimi-linear", "kimi-linear.block_count": 48,
                  "kimi-linear.attention.head_count": 32, "kimi-linear.kda.head_dim": 128,
                  "kimi-linear.ssm.conv_kernel": 4, "kimi-linear.attention.head_count_kv": 32,
                  "kimi-linear.attention.key_length": 128, "kimi-linear.attention.value_length": 128}),
    ("minimax", {"general.architecture": "minimax-01", "minimax-01.block_count": 80, "minimax-01.embedding_length": 6144,
                 "minimax-01.attention.head_count": 64}),
    ("legacy-prefix", {"general.architecture": "newarch", "oldarch.block_count": 28, "oldarch.attention.head_count": 28,
                       "oldarch.attention.head_count_kv": 4, "oldarch.embedding_length": 3584}),
    ("empty", {}),
    ("no-arch", {"llama.block_count": 32}),
    ("moe-alt", {"general.architecture": "custom", "custom.num_local_experts": "64"}),
    ("moe-arch", {"general.architecture": "qwen3moe"}),
    ("dense", {"general.architecture": "qwen3"}),
    # 5.6.5 / 5.6.6 MoE and hybrid architectures
    ("zaya1", {"general.architecture": "zaya1"}),
    ("inkling2", {"general.architecture": "inkling2"}),
    ("inkling2-loop", {"general.architecture": "inkling2_loop"}),
    ("raon1", {"general.architecture": "raon1"}),
    ("raon1nano", {"general.architecture": "raon1nano"}),
    ("sensenova-loop", {"general.architecture": "sensenova_loop"}),
    ("zonos3", {"general.architecture": "zonos3"}),
    ("hy4-flash", {"general.architecture": "hy_v4_flash"}),
    # 5.6.9 / 5.7.0 MoE architectures and Ergo's 1-in-4 attention layout
    ("minicpm5-moe", {"general.architecture": "minicpm5_moe"}),
    ("clef-omni", {"general.architecture": "clef-omni"}),
    ("olala", {"general.architecture": "olala"}),
    ("ergo", {"general.architecture": "ergo", "ergo.block_count": 64, "ergo.attention.head_count": 64,
              "ergo.attention.head_count_kv": 8, "ergo.attention.key_length": 128,
              "ergo.attention.value_length": 128, "ergo.attention.sliding_window": 512}),
    # 5.7.1: dense qwen4exp (n_expert == 0) is not MoE; stubs keep the MoE fallback
    ("qwen4-dense", {"general.architecture": "qwen4exp", "qwen4exp.expert_count": 0}),
    ("qwen4-dense-ffn", {"general.architecture": " qwen4exp ", " qwen4exp .feed_forward_length": 1,
                         "qwen4exp.feed_forward_length": 12288}),
    ("qwen4-moe-ffn", {"general.architecture": "qwen4exp", "qwen4exp.feed_forward_length": 12288,
                       "qwen4exp.expert_feed_forward_length": 768}),
    ("qwen4-stub", {"general.architecture": "qwen4exp"}),
    ("qwen4-bad", {"general.architecture": "qwen4exp", "qwen4exp.expert_count": "many",
                   "qwen4exp.feed_forward_length": 12288}),
    # 5.7.2: inkling2_loop expands 24 physical blocks to 48 cache slots
    ("inkling2-loop-full", INK_LOOP),
    ("inkling2-loop-badloop", dict(INK_LOOP, **{"inkling2_loop.loop.count": 1})),
    ("inkling2-loop-strloop", dict(INK_LOOP, **{"inkling2_loop.loop.start": "x"})),
    ("inkling2-plain", {k.replace("inkling2_loop", "inkling2"): v for k, v in INK_LOOP.items()
                        if ".loop." not in k}),
    ("sensenova-unrolled", {"general.architecture": "sensenova_loop", "sensenova_loop.block_count": 57,
                            "sensenova_loop.loop.start": 4, "sensenova_loop.loop.end": 28,
                            "sensenova_loop.loop.count": 3, "sensenova_loop.attention.head_count": 16,
                            "sensenova_loop.attention.head_count_kv": 4, "sensenova_loop.embedding_length": 2048,
                            "sensenova_loop.nextn_predict_layers": 1,
                            "sensenova_loop.attention.recurrent_layers": [i % 4 != 3 for i in range(56)] + [False]}),
    # all-SWA drafter (dflash2-Qwen4-35B-A3B style)
    ("all-swa-drafter", {"general.architecture": "dflash", "dflash.block_count": 5, "dflash.attention.head_count": 32,
                         "dflash.attention.head_count_kv": 4, "dflash.attention.key_length": 128,
                         "dflash.attention.value_length": 128, "dflash.attention.sliding_window": 2048,
                         "dflash.attention.sliding_window_pattern": [True] * 5}),
    ("almost-all-swa", {"general.architecture": "dflash", "dflash.block_count": 5, "dflash.attention.head_count": 32,
                        "dflash.attention.head_count_kv": 4, "dflash.attention.key_length": 128,
                        "dflash.attention.value_length": 128, "dflash.attention.sliding_window": 2048,
                        "dflash.attention.sliding_window_pattern": [True] * 4 + [False]}),
    ("swa-short-pattern", {"general.architecture": "dflash", "dflash.block_count": 5, "dflash.attention.head_count": 32,
                           "dflash.attention.head_count_kv": [4], "dflash.attention.key_length": 128,
                           "dflash.attention.value_length": 128, "dflash.attention.sliding_window": "2048",
                           "dflash.attention.sliding_window_pattern": [True]}),
    # interleaved MLA (bailingmoe3 / Ling-3.0-flash): V = 0
    ("interleaved-mla", {"general.architecture": "bailingmoe3", "bailingmoe3.block_count": 8,
                         "bailingmoe3.attention.head_count": 32, "bailingmoe3.attention.head_count_kv": [1, 1, 0, 1] * 2,
                         "bailingmoe3.attention.key_length": 576, "bailingmoe3.attention.value_length": 512,
                         "bailingmoe3.attention.key_length_mla": 192, "bailingmoe3.attention.value_length_mla": 128,
                         "bailingmoe3.attention.sliding_window": 4096,
                         "bailingmoe3.attention.sliding_window_pattern": [False, True, True, True] * 2,
                         "bailingmoe3.expert_count": 64}),
    # embedded MTP (Qwen3.8-27B style hybrid with nextn)
    ("hybrid-nextn", {"general.architecture": "qwen35", "qwen35.block_count": 65, "qwen35.attention.head_count": 24,
                      "qwen35.attention.head_count_kv": 4, "qwen35.attention.key_length": 256,
                      "qwen35.attention.value_length": 256, "qwen35.embedding_length": 5120,
                      "qwen35.full_attention_interval": 4, "qwen35.nextn_predict_layers": 1,
                      "qwen35.ssm.conv_kernel": 4, "qwen35.ssm.inner_size": 6144, "qwen35.ssm.state_size": 128,
                      "qwen35.ssm.group_count": 16}),
    ("hybrid-nextn-rec", {"general.architecture": "qwen35", "qwen35.block_count": 65, "qwen35.attention.head_count": 24,
                          "qwen35.attention.head_count_kv": 4, "qwen35.attention.key_length": 256,
                          "qwen35.attention.value_length": 256, "qwen35.embedding_length": 5120,
                          "qwen35.nextn_predict_layers": 1, "qwen35.ssm.conv_kernel": 4,
                          "qwen35.ssm.inner_size": 6144, "qwen35.ssm.state_size": 128, "qwen35.ssm.group_count": 16,
                          "qwen35.attention.recurrent_layers": [True, True, True, False] * 16 + [False]}),
    ("dense-nextn", {"general.architecture": "glm4moe", "glm4moe.block_count": 47, "glm4moe.attention.head_count": 96,
                     "glm4moe.attention.head_count_kv": 8, "glm4moe.embedding_length": 5120,
                     "glm4moe.nextn_predict_layers": 1}),
    ("falcon-h1", {"general.architecture": "falcon_h1", "falcon_h1.block_count": 36,
                   "falcon_h1.attention.head_count": 8, "falcon_h1.attention.head_count_kv": 2,
                   "falcon_h1.embedding_length": 2048, "falcon_h1.ssm.conv_kernel": 4,
                   "falcon_h1.ssm.inner_size": 3072, "falcon_h1.ssm.state_size": 256,
                   "falcon_h1.ssm.group_count": 1}),
]

# 5.8.2: deepseek41 CSA2/HCA keeps K-only KV on the kv_source_layers plus a raw SWA cache
DS41 = {"general.architecture": "deepseek41", "deepseek41.block_count": 40, "deepseek41.context_length": 1048576,
        "deepseek41.embedding_length": 5120, "deepseek41.attention.head_count": 64,
        "deepseek41.attention.head_count_kv": 1, "deepseek41.attention.key_length": 512,
        "deepseek41.attention.value_length": 512, "deepseek41.attention.sliding_window": 128,
        "deepseek41.attention.kv_source_layers": [2, 8, 14, 20],
        "deepseek41.attention.compress_ratios": [0, 0] + [2] * 18 + [1] * 20 + [0, 0, 0],
        "deepseek41.attention.indexer.key_length": 128, "deepseek41.expert_count": 384}
CASES += [
    ("deepseek41", DS41),
    ("deepseek41-no-ratios", {k: v for k, v in DS41.items() if "compress_ratios" not in k}),
    ("deepseek41-odd", dict(DS41, **{"deepseek41.attention.kv_source_layers": [2, "x", 99, -1, 0],
                                     "deepseek41.attention.compress_ratios": [0, 0, "y"]})),
    ("deepseek41-bad-sources", dict(DS41, **{"deepseek41.attention.kv_source_layers": ["x"]})),
    ("deepseek41-no-sources", {k: v for k, v in DS41.items() if "kv_source" not in k}),
    ("deepseek41-no-kl", {k: v for k, v in DS41.items() if "key_length" not in k and "value_length" not in k}),
]
# 5.8.3: NemoChonk marks GDP layers by head_count_kv == 0, has a K-only indexer cache and Householder GDP state
NEMO_KV = [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1,
           0, 0, 0, 1]
NEMO = {"general.architecture": "nemochonk", "nemochonk.block_count": 41, "nemochonk.context_length": 1048576,
        "nemochonk.embedding_length": 3072, "nemochonk.attention.head_count": 16,
        "nemochonk.attention.head_count_kv": NEMO_KV, "nemochonk.attention.key_length": 256,
        "nemochonk.attention.value_length": 256, "nemochonk.attention.indexer.head_count": 4,
        "nemochonk.attention.indexer.key_length": 128, "nemochonk.attention.indexer.top_k": 2048,
        "nemochonk.nextn_predict_layers": 1, "nemochonk.expert_count": 512, "nemochonk.expert_used_count": 10,
        "nemochonk.ssm.conv_kernel": 4, "nemochonk.ssm.group_count": 24, "nemochonk.ssm.state_size": 128,
        "nemochonk.ssm.inner_size": 1536}
QUOKKA = {"general.architecture": "quokka", "quokka.block_count": 96, "quokka.embedding_length": 4096,
          "quokka.attention.head_count": 32, "quokka.attention.head_count_kv": 8, "quokka.attention.key_length": 128,
          "quokka.attention.value_length": 128, "quokka.ssm.conv_kernel": 4, "quokka.ssm.inner_size": 4096,
          "quokka.ssm.state_size": 128, "quokka.ssm.group_count": 32}
CASES += [
    ("nemochonk", NEMO),
    ("nemochonk-scalar-kv", dict(NEMO, **{"nemochonk.attention.head_count_kv": 1})),
    ("nemochonk-no-zeros", dict(NEMO, **{"nemochonk.attention.head_count_kv": [1] * 41})),
    ("nemochonk-bad-kv", dict(NEMO, **{"nemochonk.attention.head_count_kv": [0, "x"] + [1] * 39})),
    ("nemochonk-short-kv", dict(NEMO, **{"nemochonk.attention.head_count_kv": NEMO_KV[:20]})),
    ("nemochonk-no-indexer", {k: v for k, v in NEMO.items() if "indexer" not in k}),
    ("nemochonk-no-ssm", {k: v for k, v in NEMO.items() if ".ssm." not in k}),
    ("quokka", QUOKKA),
    ("quokka-kv-array", dict(QUOKKA, **{"quokka.attention.head_count_kv": [0, 0, 0, 8] * 24})),
]
# 5.8.8 (upstream 5.8.5): Quark marks its 12 local shortconv layers by head_count_kv == 0 next to 4 global GQA layers.
QUARK_KV = [0, 0, 0, 4] * 4
QUARK = {"general.architecture": "quark", "quark.block_count": 16, "quark.context_length": 1048576,
         "quark.embedding_length": 768, "quark.attention.head_count": 12, "quark.attention.head_count_kv": QUARK_KV,
         "quark.attention.key_length": 64, "quark.attention.value_length": 64,
         "quark.attention.sliding_window": 256, "quark.shortconv.l_cache": 4}
CASES += [
    ("quark", QUARK),
    ("quark-scalar-kv", dict(QUARK, **{"quark.attention.head_count_kv": 4})),
    ("quark-no-shortconv", {k: v for k, v in QUARK.items() if "shortconv" not in k}),
]
NAMES = ["Qwen3.6-35B-A3B-Q4_K_M", "Llama-3.1-8B-Instruct", "gemma-4-26B-A4B-it", "Model-7B", "Thing-30B_a3b"]
QUANTS = ["f16", "BF16", "q8_0", "q8", "q5_1", "q4_0", "iq4_nl", "turbo4", "turbo3", "tq3_0", "turbo3_tcq", "turbo2",
          "turbo2_tcq", "f8_e4m3", "FP8", "weird", "f32", "FP32", "q8_1", "Q8_1"]
SWA_ARGS = [("f16", "f16", 1, 512), ("f16", "f16", 4, 512), ("q8_0", "q4_0", 4, 512), ("q4_0", "f16", 2, 100), ("f16", "f16", 0, 0)]


def entry(name, md):
    return scanner.ModelEntry(path=Path(name + ".gguf"), name=name, group=".", size_bytes=1, metadata=md)


def main():
    out = {"cases": [], "quants": []}
    for key, md in CASES:
        for name in NAMES[:2] if key not in ("dense", "empty") else NAMES:
            model = entry(name, dict(md))
            out["cases"].append({
                "key": key, "name": name, "md": md,
                "total": tuner._kv_per_token_total_mb_from_metadata(md),
                "parts": list(tuner.kv_per_token_parts_mb_from_metadata(md)),
                "recurrent": [tuner.recurrent_state_gb_from_metadata(md, n, s) for n, s in ((1, 0), (4, 2))],
                "resolve": tuner._resolve_kv_per_token_mb(model, 7.0),
                "resolve_parts": list(tuner._resolve_kv_per_token_parts_mb(model, 30.0)),
                "experts": tuner._moe_expert_count(model),
                "mla": tuner._metadata_is_mla(md, str(md.get("general.architecture") or "")),
                "hybrid": scanner.metadata_is_hybrid_architecture(md),
                # 5.7.2
                "loop": list(scanner.metadata_loop_params(md) or ()),
                "eff_layers": scanner.metadata_effective_layer_count(md),
                "attn_layers": scanner.metadata_attention_layer_count(md),
                "all_swa": scanner.metadata_is_all_sliding_window(md),
                "expand": scanner.metadata_expand_loop_array(md, list(range(scanner.metadata_layer_count(md)))),
                "swa": [tuner.swa_kv_cache_gb_from_metadata(md, *a) for a in SWA_ARGS],
                "mtp_parts": list(tuner._embedded_mtp_kv_parts_mb(model, 0.5, 0.25)),
            })
    for q in QUANTS:
        out["quants"].append({"q": q, "factor": tuner.kv_quant_factor(q)})
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT}: {len(out['cases'])} cases")


if __name__ == "__main__":
    main()
