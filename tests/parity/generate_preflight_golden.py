"""Golden outputs of tuner.py's launch preflight for synthetic models.

probe_binary_build_number, _probe_binary_version_output,
_runtime_has_required_markers and scanner.read_gguf_metadata are replaced by
per-case fakes so every gate can be exercised without real binaries.

Usage (repository root): python tests/parity/generate_preflight_golden.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from python_repo import python_repo  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = python_repo()
OUT = HERE.parent / "fixtures" / "golden" / "preflight.json"
sys.path.insert(0, str(REPO))

import scanner  # noqa: E402
import settings_loader  # noqa: E402
import tuner  # noqa: E402

COMPLETE = {"__tensor_scan_complete__": True, "__mtp_scan__": "found"}

MODELS = {
    "plain": {"name": "Llama-3-8B-Q4_K_M", "md": {"general.architecture": "llama", "llama.block_count": 32}},
    "voxcpm": {"name": "VoxCPM2-BaseLM-F16", "md": {"general.architecture": "minicpm"}},
    "v41-old": {"name": "DeepSeek-V4.1-Flash-Q4", "md": {"general.architecture": "deepseek4"}},
    "v41-engram": {"name": "DS-Q4", "md": {"general.architecture": "deepseek4", "deepseek4.engram.x": 1}},
    "v41-new": {"name": "DeepSeek-V4.1-Flash-Q4", "md": {"general.architecture": "deepseek41"}},
    "prism": {"name": "Bonsai-2-PTQ1", "md": {"general.architecture": "qwen3", "prism.hadamard.size": 128,
                                              "__ggml_types__": [0, 143]}},
    "prism-ft": {"name": "Bonsai-2-PQ2", "md": {"general.architecture": "qwen3", "prism.hadamard.size": 128,
                                                "general.file_type": 141}},
    "prism-mainline": {"name": "Bonsai-2-Q1_0", "md": {"general.architecture": "qwen3", "prism.hadamard.size": 128,
                                                       "__ggml_types__": [41]}},
    "rocmfpx": {"name": "Agnes-ROCmFP4", "md": {"general.architecture": "qwen35", "__ggml_types__": [101, 100, 2],
                                                "general.file_type": 106}},
    "rocmfpx-ft": {"name": "Agnes-ROCmFP8", "md": {"general.architecture": "qwen35", "general.file_type": 111}},
    "escha-dense": {"name": "Qwen3.8-27B-Escha-W2", "md": {"general.architecture": "qwen35", "qwen35.escha.version": 2}},
    "escha-moe": {"name": "Qwen3.6-35B-Escha-W2", "md": {"general.architecture": "qwen35moe",
                                                          "qwen35moe.expert_count": 128,
                                                          "__root_tensors__": ["escha_lut", "token_embd.weight"]}},
    "ling3vl": {"name": "Ling-3.0-flash-VL", "md": {"general.architecture": "bailingmoe3",
                                                     "bailingmoe3.rope.dimension_sections": [0, 16, 24]}},
    "arch-floor": {"name": "Metis-16-Q4", "md": {"general.architecture": "metis16"}},
    "decision": {"name": "Clef-Q8", "md": {"general.architecture": "qwen3", "qwen3.decision.type": "Nimble"}},
    "fork-decision": {"name": "Decision-2.0", "md": {"general.architecture": "qwen3", "qwen3.decision.type": "decision2"}},
    "tokenizer": {"name": "PLaMo-3", "md": {"general.architecture": "plamo3", "tokenizer.ggml.model": "plamo3"}},
    "projector": {"name": "LFM3-VL", "md": {"general.architecture": "lfm3"}, "mmproj": "mmproj-lfm3.gguf",
                  "mmproj_md": {"clip.projector_type": "LFM3VL"}},
    "clef-old": {"name": "Clef-Flash", "md": {"general.architecture": "clef",
                                              "tokenizer.chat_template.systemone": "{{ text }}"},
                 "mmproj": "mmproj-clef.gguf"},
    "clef-new": {"name": "Clef-Flash", "md": {"general.architecture": "clef",
                                              "tokenizer.chat_template.systemone": "{{ images }}"},
                 "mmproj": "mmproj-clef.gguf"},
    "nemotron-latent": {"name": "Nemotron-3-Super", "md": {"general.architecture": "nemotron_h_moe",
                                                          "nemotron_h_moe.moe_latent_size": 1024,
                                                          "nemotron_h_moe.nextn_predict_layers": 1, **COMPLETE}},
    "qwen4exp-mtp": {"name": "Qwen3.8-Flash-Next-MTP", "md": {"general.architecture": "qwen4exp",
                                                              "qwen4exp.nextn_predict_layers": 1, **COMPLETE}},
    "nextn-arrays": {"name": "Qwen3.6-27B-MTP", "md": {"general.architecture": "qwen35", "qwen35.block_count": 5,
                                                       "qwen35.nextn_predict_layers": 1,
                                                       "qwen35.feed_forward_length": [1, 2, 3, 4, 5], **COMPLETE}},
    "nextn-scalar": {"name": "Qwen3.6-27B-MTP", "md": {"general.architecture": "qwen35", "qwen35.block_count": 5,
                                                       "qwen35.nextn_predict_layers": 1,
                                                       "qwen35.feed_forward_length": 17408, **COMPLETE}},
    "kolibri": {"name": "Kolibri-1", "md": {"general.architecture": "kolibri1", "tokenizer.ggml.pre": "kolibri1",
                                            "kolibri1.expert_gating_func": 5}},
    # 5.7.7: Kolibri-1.1 / Bienenelfe-1.1 (PR #32891 runtime marker "kolibri-1.1").
    "kolibri11": {"name": "Bienenelfe-1.1-Q4_K_M", "md": {"general.architecture": "kolibri1",
                                                          "kolibri1.leading_dense_block_count": 3}},
    "kolibri11-kvmap": {"name": "Bienenelfe-1.1-IQ4", "md": {"general.architecture": "kolibri1",
                                                             "kolibri1.attention.kv_source_map": [0, 0, 2]}},
    "kolibri11-zero": {"name": "Kolibri-1-Q8", "md": {"general.architecture": "kolibri1",
                                                      "kolibri1.leading_dense_block_count": 0}},
    # 5.7.6: external PLE / n-gram shard (--ple, b12233+) and a split model whose table shard is missing.
    "ple-paired": {"name": "Qwen4-35B-A3B-GSQ-RCO-IQ3_S", "ple_shard": "Qwen4-35B-A3B-ngram-Q8_0.gguf",
                   "md": {"general.architecture": "qwen4exp", "tokenizer.ggml.pre": "qwen4", "split.count": 2,
                          "__read_lazy_tensor_bytes__": 600}},
    "ple-missing": {"name": "Qwen4-35B-A3B-GSQ-RCO-IQ3_S", "md": {"general.architecture": "qwen4exp",
                                                                   "tokenizer.ggml.pre": "qwen4", "split.count": 2}},
    "ple-missing-gemma": {"name": "Gemma-4-E4B", "md": {"general.architecture": "llama", "split.count": "3",
                                                        "llama.embedding_length_per_layer_input": 256}},
    "ple-complete": {"name": "Qwen4-35B-A3B-Q4", "md": {"general.architecture": "qwen4exp", "split.count": 1}},
    "qwen4-name": {"name": "Qwen4-35B-A3B-Cyber-IQ4_XS", "md": {"general.architecture": "qwen4exp"}},
    "kimi-k3": {"name": "Kimi-K3", "md": {"general.architecture": "kimi-k3"}},
    "laya": {"name": "Laya", "md": {"general.architecture": "modern-bert", "modern-bert.attention.causal": False}},
    # 5.6.5 / 5.6.6: early Inkling 2 Mini layouts, new architecture and projector floors
    "inkling2-loops": {"name": "Inkling-2-Mini-Q4", "md": {"general.architecture": "inkling2", "inkling2.num_loops": 2}},
    "inkling2-core": {"name": "Inkling-2-Mini-Q4", "md": {"general.architecture": "inkling2",
                                                          "inkling2.loop.core_start": 4}},
    "inkling2": {"name": "Inkling-2-Q4", "md": {"general.architecture": "inkling2"}},
    "inkling2-loop": {"name": "Inkling-2-Mini-Q4", "md": {"general.architecture": "inkling2_loop"}},
    "zaya1": {"name": "Zaya1-Q4", "md": {"general.architecture": "zaya1"}},
    "hy4-flash": {"name": "HY4-Flash", "md": {"general.architecture": "hy_v4_flash"}, "mmproj": "mmproj-hy4.gguf",
                  "mmproj_md": {"clip.projector_type": "hy_v4_flash"}},
    # 5.6.9 / 5.7.0: new architecture floors, Apertus v1.5, GLM-5.3-Flash, Mellum 2.1 MTP, LFM3 Hadamard
    "minicpm5": {"name": "MiniCPM5-MoE", "md": {"general.architecture": "minicpm5_moe"}},
    "ergo": {"name": "Ergo-1.1T", "md": {"general.architecture": "ergo"}},
    "clef-omni": {"name": "Clef-Omni-30B", "md": {"general.architecture": "clef-omni",
                                                  "clef-omni.decision.type": " Cloudflare-Clef-Omni "}},
    "apertus": {"name": "Apertus-8B", "md": {"general.architecture": "apertus"}},
    "apertus15": {"name": "Apertus-v1.5-8B", "md": {"general.architecture": "apertus",
                                                    "apertus.vocab_size_out": 131072}},
    "apertus-bad": {"name": "Apertus-v1.5-8B", "md": {"general.architecture": "apertus",
                                                      "apertus.vocab_size_out": "wide"}},
    "glm5-next": {"name": "GLM-5.3-Flash", "md": {"general.architecture": "glm5-next"},
                  "mmproj": "mmproj-glm5v.gguf", "mmproj_md": {"clip.projector_type": "glm5v"}},
    "glm5-next-mtp": {"name": "GLM-5.3-Flash-MTP", "md": {"general.architecture": "glm5-next",
                                                         "glm5-next.nextn_predict_layers": 1, **COMPLETE}},
    "glm5next-legacy": {"name": "GLM-5.3-Flash-PR", "md": {"general.architecture": "glm5next"}},
    "mellum-mtp": {"name": "Mellum-2.1", "md": {"general.architecture": "mellum", "mellum.nextn_predict_layers": 1,
                                                **COMPLETE}},
    "lfm3-hadamard": {"name": "LFM3-Prism", "md": {"general.architecture": "lfm3", "prism.hadamard.block": 64}},
    "lfm2-hadamard": {"name": "LFM2-Prism", "md": {"general.architecture": "lfm2", "prism.hadamard.block": 64}},
    # 5.7.1: qwen4 pre-tokenizer and dense qwen4exp floors (b12969), official Qwen4 embedded MTP
    "qwen4-mtp": {"name": "Qwen4-35B-A3B-MTP", "md": {"general.architecture": "qwen4exp",
                                                     "tokenizer.ggml.pre": " Qwen4 ",
                                                     "qwen4exp.expert_count": 256,
                                                     "qwen4exp.nextn_predict_layers": 1, **COMPLETE}},
    "qwen4-renamed": {"name": "opaque-model", "md": {"general.architecture": "llama", "tokenizer.ggml.pre": "qwen4"}},
    "qwen4-dense": {"name": "Qwen4-9B", "md": {"general.architecture": "qwen4exp", "qwen4exp.expert_count": 0}},
    "qwen4-dense-str": {"name": "Qwen4-9B", "md": {"general.architecture": "qwen4exp", "qwen4exp.expert_count": "0"}},
    "qwen4-dense-ffn": {"name": "Qwen4-9B", "md": {"general.architecture": "qwen4exp",
                                                   "qwen4exp.feed_forward_length": 12288}},
    "qwen4exp-moe-ffn": {"name": "Qwen4exp-30B", "md": {"general.architecture": "qwen4exp",
                                                        "qwen4exp.feed_forward_length": 12288,
                                                        "qwen4exp.expert_used_count": 8}},
    "qwen4exp-stub": {"name": "Qwen4exp-30B", "md": {"general.architecture": "qwen4exp"}},
    "moshi": {"name": "Moshi", "md": {"general.architecture": "moshi"}, "mmproj": "mmproj-moshi.gguf",
              "mmproj_md": {"clip.projector_type": "moshi_gen"}},
    # 5.7.5: skip-only NextN architectures, SenseNova-Loop v1 keys, Raon-1 Nano MTP block
    "glm4-nextn": {"name": "GLM-OCR-Q8_0", "md": {"general.architecture": "glm4", "glm4.nextn_predict_layers": 1,
                                                  **COMPLETE}},
    "exaone4-nextn": {"name": "EXAONE-4-MTP", "md": {"general.architecture": " EXAONE4 ",
                                                     "exaone4.nextn_predict_layers": 1, **COMPLETE}},
    "sensenova-v1": {"name": "SenseNova-Loop-9B-BF16", "md": {"general.architecture": "sensenova_loop",
                                                              "sensenova_loop.mhc.start": 2}},
    "sensenova-v2": {"name": "SenseNova-Loop-9B-v2-BF16", "md": {"general.architecture": "sensenova_loop",
                                                                 "sensenova_loop.mhc.start": 2,
                                                                 "sensenova_loop.hyper_connection.start": 2}},
    "raon-mtp": {"name": "raon-1-nano-Q8_0_MTP", "md": {"general.architecture": "raon1nano",
                                                        "raon1nano.nextn_predict_layers": 1, **COMPLETE}},
    "raon-plain": {"name": "raon-1-nano-Q8_0", "md": {"general.architecture": "raon1nano"}},
    # 5.8.0 / 5.8.1: mainline PTQ1_0 (b13279), qwen4exp Hadamard (b13323), Bienenelfe-1.1 (b13172),
    # new architecture / projector / tokenizer / decision floors, encoder-decoder models.
    "ptq1": {"name": "Bonsai-2-PTQ1-plain", "md": {"general.architecture": "qwen3", "__ggml_types__": [0, 143]}},
    "ptq1-ft": {"name": "Bonsai-2-PTQ1-ft", "md": {"general.architecture": "qwen3", "general.file_type": 129}},
    "qwen4-hadamard": {"name": "Qwen4-35B-A3B-Hadamard", "md": {"general.architecture": "qwen4exp",
                                                                "tokenizer.ggml.pre": "qwen4",
                                                                "prism.hadamard.size": 128}},
    "bienenelfe11": {"name": "Bienenelfe-1.1-Q4", "md": {"general.architecture": "bienenelfe1",
                                                         "bienenelfe1.leading_dense_block_count": 3,
                                                         "tokenizer.ggml.pre": "kolibri1",
                                                         "bienenelfe1.expert_gating_func": 5}},
    "bienenelfe-kolibri-keys": {"name": "Bienenelfe-1.1-IQ4", "md": {"general.architecture": "bienenelfe1",
                                                                     "kolibri1.attention.kv_source_map": [0, 2]}},
    "clef2": {"name": "CLEF-2-Q8", "md": {"general.architecture": "clef2"}},
    "aion": {"name": "Aion-1.0-Instruct-2.3B-Q8_0", "md": {"general.architecture": "aion"}},  # 5.8.2
    "quark": {"name": "Quark-150M-1M-Q8_0", "md": {"general.architecture": "quark"}},  # 5.8.8 (upstream 5.8.5)
    # 5.8.3: NemoChonk (b13444, embedded MTP b13448) and the Muse Glimmer 1.5 projector (b13489).
    "nemochonk": {"name": "NemoChonk-Nano-95B-A7B", "md": {"general.architecture": "nemochonk",
                                                             "nemochonk.nextn_predict_layers": 1,
                                                             "__tensor_scan_complete__": True, "__mtp_scan__": "absent"}},
    "nemochonk-mtp": {"name": "NemoChonk-Nano-95B-A7B-MTP", "md": {"general.architecture": "nemochonk",
                                                                     "nemochonk.nextn_predict_layers": 1, **COMPLETE}},
    "muse15": {"name": "Muse-Glimmer-1.5-30B", "md": {"general.architecture": "muse-glimmer"},
               "mmproj": "mmproj-muse15.gguf", "mmproj_md": {"clip.projector_type": "muse-glimmer-1.5"}},
    "cohere-asr": {"name": "Cohere-Transcribe-2", "md": {"general.architecture": "cohere_asr_v2"},
                   "mmproj": "mmproj-cohere-asr.gguf", "mmproj_md": {"clip.projector_type": "cohere_asr_v2"}},
    "reverb": {"name": "Reverb-TTS", "md": {"general.architecture": "qwen3"}, "mmproj": "mmproj-reverb.gguf",
               "mmproj_md": {"clip.projector_type": "reverb_gen"}},
    "bilge": {"name": "Bilge-7B", "md": {"general.architecture": "llama", "tokenizer.ggml.pre": "bilge"}},
    "nemotron-decision": {"name": "Nemotron-Decision", "md": {"general.architecture": "qwen3",
                                                              "qwen3.decision.type": "nvidia-nemotron-decision"}},
    "t5": {"name": "T5-Base", "md": {"general.architecture": "t5"}},
}

DRAFTS = {
    "none": None,
    "mtp-head": {"name": "mtp-gemma-4", "md": {"general.architecture": "gemma4-assistant"}},
    "lilicorr": {"name": "lilicorr-x", "md": {"general.architecture": "dflash", "lilicorr.candidate_topk": 4}},
    "gemma-dflash": {"name": "dflash-gemma", "md": {"general.architecture": "dflash",
                                                     "dflash.hidden_activation": "gelu_pytorch_tanh"}},
    "mimo2": {"name": "mimo2-mtp", "md": {"general.architecture": "mimo2", "mimo2.nextn_predict_layers": 1}},
    "qwen4exp-head": {"name": "mtp-qwen38", "md": {"general.architecture": "qwen4exp",
                                                   "qwen4exp.nextn_predict_layers": 1}},
    "dflash-embd": {"name": "dflash-nemo", "md": {"general.architecture": "dflash", "__tensor_scan_complete__": True,
                                                   "__root_tensors__": ["token_embd.weight", "fc.weight"]}},
    "dflash2": {"name": "dflash2-q38", "md": {"general.architecture": "dflash", "dflash.conv_kernel_size": 4,
                                               "dflash.conv_group_size": 2, "dflash.selector_rank": 8,
                                               "dflash.selector_top_k": 4, "dflash.block_size": 8}},
    "sidecar-missing": {"name": "mtp-qwen35", "md": {"general.architecture": "qwen35",
                                                     "qwen35.nextn_predict_layers": 1, "__tensor_scan_complete__": True,
                                                     "__root_tensors__": ["output_norm.weight"]}},
    # 5.6.9: standalone Mellum 2.1 MTP head
    "mellum-head": {"name": "mtp-Mellum-2.1", "md": {"general.architecture": "mellum",
                                                     "mellum.nextn_predict_layers": 1, **COMPLETE}},
    "mellum-head-absent": {"name": "mtp-Mellum-2.1", "md": {"general.architecture": "mellum",
                                                            "mellum.nextn_predict_layers": 1, **COMPLETE,
                                                            "__mtp_scan__": "absent"}},
    # 5.6.6: Inkling 2 DSpark / DFlash2 and multi-stream DFlash drafters
    "inkling-dspark": {"name": "dspark-inkling2", "md": {"general.architecture": "dflash",
                                                         "dflash.has_markov_context": True}},
    "inkling-dflash2": {"name": "dflash2-inkling2-mini", "md": {"general.architecture": "dflash",
                                                               "dflash.selector_softcap_after_correction": 1}},
    "multistream": {"name": "dflash-raon1", "md": {"general.architecture": "dflash",
                                                   "dflash.target_hidden_size": 10240,
                                                   "dflash.embedding_length": 2560}},
    "multistream-equal": {"name": "dflash-equal", "md": {"general.architecture": "dflash",
                                                         "dflash.target_hidden_size": 2560,
                                                         "dflash.embedding_length": 2560}},
    "multistream-bad": {"name": "dflash-bad", "md": {"general.architecture": "DFlash ",
                                                     "dflash.target_hidden_size": "wide",
                                                     "dflash.embedding_length": 2560}},
    "multistream-float": {"name": "dflash-float", "md": {"general.architecture": "dflash",
                                                         "dflash.target_hidden_size": 10240.0,
                                                         "dflash.embedding_length": "2560"}},
    # 5.7.5: custom dflash.decoder_arch and out-of-range target_layers
    "decoder-laguna": {"name": "dflash-laguna-s", "md": {"general.architecture": "dflash",
                                                         "dflash.decoder_arch": " Laguna "}},
    "decoder-qwen": {"name": "dflash-qwen", "md": {"general.architecture": "dflash", "dflash.decoder_arch": "qwen3"}},
    "layers-sentinel": {"name": "dflash2-sensenova", "md": {"general.architecture": "dflash",
                                                            "dflash.target_layers": [4, 1000, "x", -1]}},
    "layers-ok": {"name": "dflash-layers-ok", "md": {"general.architecture": "dflash",
                                                     "dflash.target_layers": [0, 16, 32]}},
    "layers-eagle3": {"name": "eagle3-layers", "md": {"general.architecture": "eagle3",
                                                      "eagle3.target_layers": [2, 33]}},
    # 5.8.0 / 5.8.1: Spark 2.5 DSpark fc_norm (b13178), Qwen4 DFlash2 attn_input tap (b13382).
    "spark25-dspark": {"name": "dspark-spark2.5", "md": {"general.architecture": "dflash",
                                                         "__tensor_scan_complete__": True,
                                                         "__root_tensors__": ["fc.weight", "fc_norm.weight"]}},
    "qwen4-tap": {"name": "dflash2-qwen4-tap", "md": {"general.architecture": "dflash",
                                                      "dflash.target_feature_tap": "attn_input"}},
    "qwen4-notap": {"name": "dflash-qwen4-legacy", "md": {"general.architecture": "dflash"}},
}
# A target with a known layer count (33 blocks, 1 NextN block -> n_layer 32).
TARGET_BLOCKS = {"name": "SenseNova-Loop-9B-v2", "md": {"general.architecture": "llama", "llama.block_count": 33,
                                                        "llama.nextn_predict_layers": 1}}
TARGET_QWEN35 = {"name": "Qwen3.6-27B", "md": {"general.architecture": "qwen35", "__tensor_scan_complete__": True,
                                                "__root_tensors__": ["token_embd.weight", "output_norm.weight",
                                                                     "output.weight", "rope_freqs.weight"]}}

RUNTIMES = [
    {"build": None, "markers": False, "version": ""},
    {"build": 10745, "markers": False, "version": "version: 0.2 (build 10745, commit 5ecbe1ac0)"},
    {"build": 11000, "markers": False, "version": "version: 11000 (abcdef1)"},
    {"build": 11400, "markers": True, "version": "version: 0.3 (build 11400, commit 1234567)"},
    {"build": 12187, "markers": False, "version": "version: 0.7 (build 12187, commit e6d624b9a) dflash2"},
    {"build": 12719, "markers": False, "version": "version: 12719 (aaaaaaa)"},
    {"build": 12784, "markers": False, "version": "version: 12784 (bbbbbbb)"},
    {"build": 12811, "markers": False, "version": "version: 12811 (ccccccc)"},
    {"build": 12937, "markers": True, "version": "version: 12937 (eeeeeee)"},
    {"build": 12968, "markers": False, "version": "version: 12968 (ddddddd)"},
    {"build": 12977, "markers": False, "version": "version: 1.1.1 (build 12977, commit 1579b0254)"},
    # 5.7.5: "markers" may also be the list of capability markers the runtime carries
    {"build": 13044, "markers": False, "version": "version: 1.1.1-dev (build 13044, commit d9fdc03b8)"},
    {"build": 13045, "markers": False, "version": "version: 13045 (330e9e899)"},
    # 5.7.6 / 5.7.7: --ple floor, the LLAMA_ARG_SHARD marker, the Kolibri-1.1 fork, b13145 / b13146.
    {"build": 12232, "markers": False, "version": "version: 12232 (1111111)"},
    {"build": 12232, "markers": ["llama_arg_shard"], "version": "version: 12232 (2222222)"},
    {"build": 12933, "markers": ["kolibri-1.1"], "version": "version: 12933 (37cd00f7c)"},
    {"build": 13145, "markers": False, "version": "version: 13145 (3333333)"},
    {"build": 13146, "markers": False, "version": "version: 13146 (4444444)"},
    {"build": 12952, "markers": ["sensenova_loop", "hyper_connection.start"], "version": "version: 12952 (b7146929e)"},
    {"build": 11909, "markers": ["raon1nano"], "version": "version: 11909 (pr32200)"},
    {"build": 11910, "markers": ["raon1nano", "raon-1 nano mtp has a single block",
                                 "dflash 'target_hidden_size' must be positive", "decoder_arch"],
     "version": "version: 11910 (b66263588)"},
    # 5.8.0 / 5.8.1 build floors.
    {"build": 13178, "markers": False, "version": "version: 13178 (5555555)"},
    {"build": 13279, "markers": False, "version": "version: 13279 (6666666)"},
    {"build": 13323, "markers": False, "version": "version: 13323 (7777777)"},
    {"build": 13382, "markers": False, "version": "version: 13382 (8888888)"},
    {"build": 13414, "markers": False, "version": "version: 13414 (9999999)"},
    # 5.8.2: aion (b13433) and the blockers verified through b13435.
    {"build": 13432, "markers": False, "version": "version: 13432 (aaaaaa1)"},
    {"build": 13435, "markers": False, "version": "version: 1.2.0-dev (build 13435, commit 0c93da0d7)"},
    # 5.8.3 floors and the blockers verified through b13505.
    {"build": 13444, "markers": False, "version": "version: 13444 (aaaaaa2)"},
    {"build": 13448, "markers": False, "version": "version: 13448 (aaaaaa3)"},
    {"build": 13489, "markers": False, "version": "version: 13489 (aaaaaa4)"},
    {"build": 13505, "markers": False, "version": "version: 1.2.0-dev (build 13505, commit 918ce9594)"},
    {"build": 13506, "markers": False, "version": "version: 13506 (aaaaaa5)"},
    # 5.8.8 (upstream 5.8.4 / 5.8.5): quark (b13559) and the blockers verified through b13581.
    {"build": 13525, "markers": False, "version": "version: 1.2.0-dev (build 13525, commit a902b6a89)"},
    {"build": 13558, "markers": False, "version": "version: 13558 (aaaaaa6)"},
    {"build": 13559, "markers": False, "version": "version: 13559 (aaaaaa7)"},
    {"build": 13581, "markers": False, "version": "version: 1.2.0-dev (build 13581, commit 50283ac0e)"},
    {"build": 13582, "markers": False, "version": "version: 13582 (aaaaaa8)"},
    # 5.8.9 (upstream 5.8.7): the blockers verified through b13604.
    {"build": 13604, "markers": False, "version": "version: 1.2.0-dev (build 13604, commit eab7ba7ff)"},
    {"build": 13605, "markers": False, "version": "version: 13605 (aaaaaa9)"},
]

PROFILES = [
    {"display_name": "Plain", "min_llama_build": 0, "required_runtime_markers": [], "runtime_block_reason": ""},
    {"display_name": "Gated", "min_llama_build": 11300, "required_runtime_markers": [], "runtime_block_reason": ""},
    {"display_name": "Fork", "min_llama_build": 0, "required_runtime_markers": ["Kolibri1 "], "runtime_block_reason": ""},
    {"display_name": "Blocked", "min_llama_build": 0, "required_runtime_markers": [],
     "runtime_block_reason": "not validated yet"},
]


def entry(spec):
    if spec is None:
        return None
    path = Path("/models") / (spec["name"] + ".gguf")
    return scanner.ModelEntry(path=path, name=spec["name"], group=".", size_bytes=1000, metadata=dict(spec["md"]),
                              mmproj=Path("/models") / spec["mmproj"] if spec.get("mmproj") else None,
                              part_paths=[path],
                              ple_shard=Path("/models") / spec["ple_shard"] if spec.get("ple_shard") else None)


def install(rt, side_md):
    tuner.probe_binary_build_number = lambda binary: rt["build"]
    tuner._probe_binary_version_output = lambda binary: rt["version"]
    present = rt["markers"]
    tuner._runtime_has_required_markers = lambda binary, markers: (
        all(str(m).strip().lower() in present for m in markers) if isinstance(present, list) else present)
    scanner.read_gguf_metadata = lambda path: dict(side_md.get(Path(path).name, {}))
    # No real binary: the --help capability probe is "not probed" (build/marker fallback).
    tuner.probe_runtime_capabilities = lambda binary: tuner.RuntimeCapabilities()


def triple(result):
    ok, msg, detected = result
    return [ok, msg, detected]


def main():
    side = {spec["mmproj"]: spec.get("mmproj_md", {}) for spec in MODELS.values() if spec.get("mmproj")}
    cases = {"models": MODELS, "drafts": DRAFTS, "target_qwen35": TARGET_QWEN35, "target_blocks": TARGET_BLOCKS,
             "runtimes": RUNTIMES,
             "profiles": PROFILES, "side_metadata": side, "model_checks": [], "draft_checks": [],
             "profile_checks": [], "helpers": []}
    for ri, rt in enumerate(RUNTIMES):
        install(rt, side)
        for key, spec in MODELS.items():
            model = entry(spec)
            cases["model_checks"].append({"model": key, "runtime": ri,
                                          "result": triple(tuner.check_model_build(model, "llama-server"))})
            cases["helpers"].append({
                "model": key, "runtime": ri,
                "kolibri": tuner.kolibri_mainline_overrides(model, rt["build"]),
                "decision": tuner.decision_model_type(model),
                "single_batch": tuner.single_batch_prompt_tokens(model),
                "escha": tuner.is_escha_model(model),
                "block_reason": tuner._model_runtime_block_reason(model),
                "kolibri11": tuner.is_kolibri11_model(model),
                "official_qwen4": tuner._is_official_qwen4_model(model),
                "enc_dec": tuner.is_enc_dec_model(model),
                "hip_graphs": [tuner.qwen4_hip_disable_graphs_needed(model, backend, ngl)
                               for backend, ngl in (("hip", 99), ("HIP ", 1), ("hip", 0), ("vulkan", 99),
                                                    ("cuda", 99), ("cpu", 0))],
            })
        for dkey, dspec in DRAFTS.items():
            for tkey, tspec in (("none", None), ("qwen35", TARGET_QWEN35), ("kimi", MODELS["kimi-k3"]),
                                ("escha", MODELS["escha-dense"]), ("blocks", TARGET_BLOCKS),
                                ("qwen4", MODELS["qwen4-name"])):
                result = tuner.check_draft_model_build(entry(dspec), "llama-server", entry(tspec))
                cases["draft_checks"].append({"draft": dkey, "target": tkey, "runtime": ri, "result": triple(result)})
        for pi, pspec in enumerate(PROFILES):
            prof = settings_loader.ModelProfile(**pspec)
            cases["profile_checks"].append({"profile": pi, "runtime": ri,
                                            "result": triple(tuner.check_profile_build(prof, "llama-server"))})
    nmax = []
    for draft_max in (0, 3, 16):
        prof = settings_loader.ModelProfile(display_name="p", draft_max=draft_max)
        for dkey in ("none", "dflash2", "lilicorr"):
            for forced in (None, 0, 5):
                nmax.append({"draft_max": draft_max, "draft": dkey, "forced": forced,
                             "result": tuner.resolve_draft_n_max(prof, entry(DRAFTS[dkey]), forced)})
    cases["draft_n_max"] = nmax
    cases["p_min"] = [{"value": v, "result": tuner._profile_draft_p_min(
        settings_loader.ModelProfile(display_name="p", draft_p_min=v))} for v in (0.0, 0.5, 1.0, 1.5, -0.1)]
    OUT.write_text(json.dumps(cases, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT}: {len(cases['model_checks'])} model, {len(cases['draft_checks'])} draft, "
          f"{len(cases['profile_checks'])} profile checks")


if __name__ == "__main__":
    main()
