"""Golden outputs of the upstream 5.7.3 override helpers.

tuner.model_expert_override_info / align_indexer_top_k /
model_indexer_top_k_info / normalize_yarn_attn_factor / _format_clean_float /
_existing_override_kv_keys / model_kv_override_args, the --help capability
flags and qt_launcher's reasoning-budget flags and cascading pins.

Usage (repository root): python tests/parity/generate_overrides_golden.py
(AUTOTUNER_PYTHON_REPO must point at an upstream checkout >= 5.7.3.)
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
from python_repo import python_repo  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = python_repo()
OUT = HERE.parent / "fixtures" / "golden" / "overrides.json"
sys.path.insert(0, str(REPO))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import qt_launcher as ql  # noqa: E402
import scanner  # noqa: E402
import tuner  # noqa: E402


def entry(name, md):
    return scanner.ModelEntry(path=Path(name + ".gguf"), name=name, group=".", size_bytes=1, metadata=md)


def q4(top_k=2048, kpool=4, ctx=262144, **extra):
    md = {"general.architecture": "qwen4exp", "qwen4exp.context_length": ctx,
          "qwen4exp.attention.indexer.top_k": top_k}
    if kpool is not None:
        md["qwen4exp.attention.indexer.kpool"] = kpool
    md.update(extra)
    return md


MODELS = [
    ("dense", "Llama-3.1-8B-Instruct", {"general.architecture": "llama", "llama.block_count": 32}),
    ("empty", "Model-7B", {}),
    ("no-arch", "Model-7B", {"llama.expert_used_count": 4, "llama.expert_count": 8}),
    ("moe-scalar", "Qwen3.6-35B-A3B-Q4_K_M", {"general.architecture": "qwen3moe", "qwen3moe.expert_count": 128,
                                               "qwen3moe.expert_used_count": 8}),
    ("moe-name-only", "Qwen3.6-35B-A3B-Q4_K_M", {"general.architecture": "qwen3moe",
                                                  "qwen3moe.expert_used_count": 8}),
    ("moe-array", "Nemotron-H-MoE", {"general.architecture": "nemotron_h_moe", "nemotron_h_moe.expert_count": 64,
                                     "nemotron_h_moe.expert_used_count": [0, 4, 6, "x", 2]}),
    ("moe-array-empty", "Nemotron-H-MoE", {"general.architecture": "nemotron_h_moe",
                                           "nemotron_h_moe.expert_count": 64,
                                           "nemotron_h_moe.expert_used_count": []}),
    ("moe-null", "Thing-30B_a3b", {"general.architecture": "x", "x.expert_count": 16, "x.expert_used_count": None}),
    ("moe-one", "Model-7B", {"general.architecture": "x", "x.expert_count": 1, "x.expert_used_count": 1}),
    ("moe-zero-used", "Model-7B", {"general.architecture": "x", "x.expert_count": 16, "x.expert_used_count": 0}),
    ("moe-bad-used", "Model-7B", {"general.architecture": "x", "x.expert_count": 16, "x.expert_used_count": "many"}),
    ("moe-spaces", "Model-7B", {"general.architecture": " gpt-oss ", "gpt-oss.expert_count": 32,
                                "gpt-oss.expert_used_count": 4}),
    ("q4", "Qwen4-Exp-35B-A3B", q4(**{"qwen4exp.expert_count": 128, "qwen4exp.expert_used_count": 8})),
    ("q4-dense", "Qwen4-Exp-9B", q4()),
    ("q4-nokpool", "Qwen4-Exp-9B", q4(kpool=None)),
    ("q4-cr-list", "Qwen4-Exp-9B", q4(kpool=None, **{"qwen4exp.attention.compress_ratios": [1, "x", 8, 16]})),
    ("q4-cr-scalar", "Qwen4-Exp-9B", q4(kpool=1, **{"qwen4exp.attention.compress_ratios": 6})),
    ("q4-zero", "Qwen4-Exp-9B", q4(top_k=0)),
    ("q4-bad", "Qwen4-Exp-9B", q4(top_k="lots")),
    ("q4-smallctx", "Qwen4-Exp-9B", q4(top_k=1000, kpool=3, ctx=4096)),
    ("q4-noctx", "Qwen4-Exp-9B", {"general.architecture": "qwen4exp", "qwen4exp.attention.indexer.top_k": 512,
                                  "qwen4exp.attention.indexer.kpool": 5}),
    ("hy-flash-tail", "Hy-V4-Flash", {"general.architecture": "hy-v4-flash", "hy-v4-flash.context_length": 131072,
                                      "hy-v4-flash.attention.indexer.top_k": 1024,
                                      "hy-v4-flash.attention.indexer.kpool": 8,
                                      "hy-v4-flash.attention.indexer.kpool_select_tail": True}),
    ("hy-flash-notail", "Hy-V4-Flash", {"general.architecture": "hy_v4_flash", "hy_v4_flash.context_length": 131072,
                                        "hy_v4_flash.attention.indexer.top_k": 1024,
                                        "hy_v4_flash.attention.indexer.kpool": 8}),
    ("hy-v4-tail", "Hy-V4", {"general.architecture": "hy-v4", "hy-v4.context_length": 65536,
                             "hy-v4.attention.indexer.top_k": 512, "hy-v4.attention.indexer.kpool": 4,
                             "hy-v4.attention.indexer.kpool_select_tail": True}),
    ("minimax-m3", "MiniMax-M3", {"general.architecture": "minimax-m3", "minimax-m3.context_length": 1000000,
                                  "minimax-m3.attention.indexer.top_k": 24}),
    ("deepseek4", "DeepSeek-V4", {"general.architecture": "deepseek4", "deepseek4.context_length": 163840,
                                  "deepseek4.attention.indexer.top_k": 2048, "deepseek4.expert_count": 256,
                                  "deepseek4.expert_used_count": 8}),
]

ALIGN = [(0, 1, 1, None), (-5, 4, 1, None), (1, 1, 1, None), (7, 4, 1, None), (6, 4, 1, None), (10, 4, 1, None),
         (14, 4, 1, None), (2048, 4, 4, None), (2050, 4, 4, None), (3, 8, 16, None), (100, 8, 16, None),
         (100, 8, 12, None), (5000, 4, 4, 4098), (5000, 4, 4, 0), (5000, 4, 4, 2), (9, 0, 0, None), (9, -3, 5, None),
         (1000000, 6, 6, 262144), (20, 8, 8, None), (12, 8, 8, None), (28, 8, 8, None)]
YARN = [None, 0, -1, -0.5, 0.05, 0.1, 0.5, 1, 1.0, 1.23456789, 2.5, 10, 11, 1e9, "1.5", " 2 ", "x", "", True,
        float("nan"), float("inf"), 0.33335, 0.00001, 3]
FLOATS = [0.0, 1.0, 1.5, 0.1, 2.25, 10.0, 0.3333, 1.2346, 100.0, 0.0001, 0.00004]
EXISTING = [
    [],
    [None, []],
    [["--override-kv", "a.b=int:1"]],
    [["--override-kv", "a.b=int:1,c.d=str:x", "--foo"], ["--override-kv=e.f=int:2", "--bar"]],
    [["--override-kv"]],
    [["--override-kv", "novalue", "--override-kv", " spaced.key =int:3"]],
    [["--override-kv", "=int:3,,x=1"], ["--override-kvx=1", "--override-kv=q.z=float:1.5,w=bool:true"]],
]
KV_ARGS = [
    # (model key, expert_used_count, indexer_top_k, existing keys)
    ("dense", 4, 512, []),
    ("moe-scalar", None, None, []),
    ("moe-scalar", 0, 0, []),
    ("moe-scalar", 4, None, []),
    ("moe-scalar", 500, None, []),
    ("moe-scalar", 4, None, ["qwen3moe.expert_used_count"]),
    ("moe-name-only", 4, None, []),
    ("moe-array", 4, None, []),
    ("moe-one", 1, None, []),
    ("q4", 6, 4096, []),
    ("q4", 6, 4097, []),
    ("q4", 6, 2, []),
    ("q4", None, 4098, ["qwen4exp.expert_used_count"]),
    ("q4", 6, 4096, ["qwen4exp.attention.indexer.top_k"]),
    ("q4", 6, 4096, ["qwen4exp.attention.indexer.top_k", "qwen4exp.expert_used_count"]),
    ("q4-dense", 6, 1024, []),
    ("q4-zero", None, 1024, []),
    ("q4-cr-list", None, 100, []),
    ("hy-flash-tail", None, 4, []),
    ("hy-flash-tail", None, 1030, []),
    ("hy-flash-notail", None, 4, []),
    ("minimax-m3", None, 30, []),
    ("deepseek4", 12, 4096, []),
]
_M = "-m,    --model FNAME   model path\n"
HELP = [
    "",
    # not a llama.cpp help page (no -m / --model): nothing is concluded
    "  --ctx-size N   context\n  --override-kv KEY=TYPE:VALUE   override\n",
    _M + "  --ctx-size N   context\n  --override-kv KEY=TYPE:VALUE   override\n",
    _M + "  --reasoning-budget N    budget\n  --reasoning-budget-message TEXT  msg\n  --yarn-attn-factor N   yarn\n",
    _M + "  --override-kv KEY=TYPE:VALUE\n  --reasoning-budget N\n  --reasoning-budget-message TEXT\n"
    "  --reasoning-budget-min N\n  --yarn-attn-factor N\n",
    _M + "  --reasoning-budget-min N   fork only\n",
    _M + "  --reasoning-budget-message TEXT   message only\n",
    "  --model FNAME\n  --threads N\n",
]
REASONING = [
    # (reasoning, budget, format, message, min, allow_min)
    ("auto", -1, "auto", "", -1, False),
    ("high", 512, "auto", "wrap up now", 64, False),
    ("high", 512, "auto", "wrap up now", 64, True),
    ("off", 0, "none", "  padded  ", 0, True),
    ("", None, "deepseek", None, None, True),
    ("auto", -1, "auto", "only message", -1, False),
    ("auto", "x", "auto", "", "y", True),
    ("low", 1024, "deepseek-legacy", "", -1, True),
    ("auto", -1, "auto", "", 128, True),
    ("auto", -1, "auto", "", 128, False),
]
PINS = [
    {},
    {"values": {"expert_used_count": 6, "indexer_top_k": 4096, "yarn_attn_factor": 1.5}},
    {"values": {"expert_used_count": 0, "indexer_top_k": 0, "yarn_attn_factor": -1.0}},
    {"values": {"expert_used_count": "x", "indexer_top_k": None, "yarn_attn_factor": "x"}},
    {"values": {"expert_used_count": "7", "indexer_top_k": 12.9, "yarn_attn_factor": 99}},
    {"pins": {"force_expert_used_count": 3, "force_indexer_top_k": None, "force_yarn_attn_factor": 2.0},
     "values": {"expert_used_count": 6, "indexer_top_k": 4096, "yarn_attn_factor": 1.5, "flash_attn": 0}},
    {"pins": {"force_ctx": 8192}, "values": {"flash_attn": True, "yarn_attn_factor": 0.05}},
]


def clean(v):
    """NaN / inf are not JSON; the test rebuilds them from the tag."""
    if isinstance(v, float) and v != v:
        return {"$float": "nan"}
    if isinstance(v, float) and v in (float("inf"), float("-inf")):
        return {"$float": "inf" if v > 0 else "-inf"}
    return v


def main():
    by_key = {k: (n, md) for k, n, md in MODELS}
    out = {"models": [], "align": [], "yarn": [], "floats": [], "existing": [], "kv_args": [], "help": [],
           "reasoning": [], "pins": []}
    for key, name, md in MODELS:
        out["models"].append({
            "key": key, "name": name, "md": md,
            "expert_md": tuner.model_expert_override_info(dict(md)),
            "expert_model": tuner.model_expert_override_info(entry(name, dict(md))),
            "indexer": tuner.model_indexer_top_k_info(dict(md)),
        })
    for v, kpool, lo, hi in ALIGN:
        out["align"].append({"args": [v, kpool, lo, hi], "out": tuner.align_indexer_top_k(v, kpool, lo, hi)})
    for v in YARN:
        out["yarn"].append({"in": clean(v), "out": tuner.normalize_yarn_attn_factor(v)})
    for v in FLOATS:
        out["floats"].append({"in": v, "out": tuner._format_clean_float(v)})
    for lists in EXISTING:
        out["existing"].append({"lists": lists, "keys": sorted(tuner._existing_override_kv_keys(*lists))})
    for key, exp, topk, existing in KV_ARGS:
        name, md = by_key[key]
        cfg = SimpleNamespace(expert_used_count=exp, indexer_top_k=topk)
        out["kv_args"].append({
            "key": key, "expert_used_count": exp, "indexer_top_k": topk, "existing": existing,
            "out": tuner.model_kv_override_args(entry(name, dict(md)), cfg, existing_keys=set(existing)),
        })
    for text in HELP:
        caps = tuner.parse_runtime_capabilities_from_help(text)
        out["help"].append({
            "text": text,
            "override_kv": caps.supports_override_kv,
            "reasoning_budget": caps.supports_reasoning_budget,
            "reasoning_budget_message": caps.supports_reasoning_budget_message,
            "reasoning_budget_min": caps.supports_reasoning_budget_min,
            "yarn_attn_factor": caps.supports_yarn_attn_factor,
        })
    for r, b, f, m, mn, allow in REASONING:
        out["reasoning"].append({
            "r": r, "b": b, "f": f, "m": m, "min": mn, "allow": allow,
            "out": ql._reasoning_flags_from_values(r, b, f, m, mn, allow_budget_min=allow),
        })
    for snap in PINS:
        out["pins"].append({"snap": snap, "out": ql._expert_cascading_pins(snap)})
    OUT.write_bytes((json.dumps(out, ensure_ascii=False, indent=1) + "\n").replace("\n", "\r\n").encode("utf-8"))
    print(f"wrote {OUT}: {sum(len(v) for v in out.values())} cases")


if __name__ == "__main__":
    main()
