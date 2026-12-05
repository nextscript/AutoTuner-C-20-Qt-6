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
]
NAMES = ["Qwen3.6-35B-A3B-Q4_K_M", "Llama-3.1-8B-Instruct", "gemma-4-26B-A4B-it", "Model-7B", "Thing-30B_a3b"]
QUANTS = ["f16", "BF16", "q8_0", "q8", "q5_1", "q4_0", "iq4_nl", "turbo4", "turbo3", "tq3_0", "turbo3_tcq", "turbo2",
          "turbo2_tcq", "f8_e4m3", "FP8", "weird"]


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
            })
    for q in QUANTS:
        out["quants"].append({"q": q, "factor": tuner.kv_quant_factor(q)})
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT}: {len(out['cases'])} cases")


if __name__ == "__main__":
    main()
