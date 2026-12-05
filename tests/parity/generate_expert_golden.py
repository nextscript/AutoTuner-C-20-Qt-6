"""Golden outputs of qt_launcher's module-level Expert value helpers.

Usage (repository root): python tests/parity/generate_expert_golden.py
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from python_repo import python_repo  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = python_repo()
OUT = HERE.parent / "fixtures" / "golden" / "expert.json"
sys.path.insert(0, str(REPO))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import qt_launcher as ql  # noqa: E402
import tuner  # noqa: E402

BASES = {
    "plain": dict(ctx=32768, ngl=999, threads=8, batch_threads=16, batch=2048, ubatch=512, cache_k="q8_0",
                  cache_v="q8_0", flash_attn=True, sampling={"temperature": 0.7}, mlock=False, no_mmap=False,
                  numa=None, estimated_kv_gb=2.0, kv_vram_gb=2.0, kv_ram_gb=0.0, kv_key_fraction=0.5, n_parallel=1),
    "mla": dict(ctx=65536, ngl=40, threads=12, batch_threads=24, batch=1024, ubatch=1024, cache_k="f16",
                cache_v="q4_0", flash_attn=False, sampling={}, mlock=True, no_mmap=True, numa="distribute",
                estimated_kv_gb=6.0, kv_vram_gb=4.0, kv_ram_gb=2.0, kv_key_fraction=0.6, n_parallel=2,
                n_cpu_moe=12, load_mode="mmap", draft_n_max=4, rope_scaling=True, rope_scale_factor=2.0),
    "adaptive": dict(ctx=16384, ngl=48, threads=8, batch_threads=8, batch=2048, ubatch=2048, cache_k="q8_0",
                     cache_v="q8_0", flash_attn=True, sampling={}, mlock=False, no_mmap=False, numa=None,
                     adaptive_memory=True, n_parallel=3, extra_cli_flags=["--op-offload"], estimated_kv_gb=1.0,
                     kv_vram_gb=1.0, kv_ram_gb=0.0),
}
VALUES = [
    {},
    {"threads": 6, "batch_threads": "10", "batch": 512, "ubatch": 0, "load_mode": "MLOCK", "numa": "isolate",
     "temperature": 0.2, "top_k": 20.7, "top_p": "0.8", "min_p": 0, "repeat_penalty": 1.1, "presence_penalty": 0.5,
     "jinja": True, "verbose": 1, "reasoning": "high", "think_budget": 512, "reasoning_preserve": True,
     "extras": "  --foo bar\t--baz  ", "draft_n_max": "7", "metrics_enabled": False, "slots_api_enabled": True,
     "parallel_enabled": True, "parallel_count": 4},
    {"load_mode": "weird", "reasoning": "off", "think_budget": "x", "numa": "", "parallel_enabled": True,
     "parallel_count": "bad", "draft_n_max": None},
    {"mlock": True, "no_mmap": False, "reasoning": "auto", "think_budget": 0},
    {"mlock": False, "no_mmap": True, "reasoning": "", "extras": ""},
    {"no_mmap": False},
    {"threads": "abc", "batch": 999},
    {"temperature": "hot", "jinja": True},
    {"extras": ["--list"], "jinja": True},
    {"ctx": 8192, "cache_k": "q4_0", "cache_v": "f16", "flash_attn": False, "ngl": 20, "n_cpu_moe": "6",
     "rope_scaling": False, "rope_factor": "x", "parallel_enabled": True, "parallel_count": 2},
    {"ctx": 131072, "cache_k": "turbo3", "cache_v": "q8_0", "n_cpu_moe": 0, "rope_factor": None},
    {"ctx": "big"},
    {"ctx": None},
    {"ctx": True, "ngl": 12.9, "cache_k": None, "rope_scaling": 1, "rope_factor": 0},
    # 5.6.9: modeled llama-server switches and quote-preserving Extra CLI tokenization
    {"chat_agent": "UI-Agent", "kv_unified": "on", "backend_sampling": 1, "swa_full": True, "no_warmup": True,
     "connect": True, "sleep_idle_seconds": 300, "spec_draft_sampling": "Probabilistic", "spec_draft_n_ubatch": "256",
     "reasoning": "xhigh", "reasoning_format": "DeepSeek", "think_budget": 64,
     "extras": "--model-path 'C:\\Program Files\\m.gguf' --chat-template-kwargs \"{\\\"a\\\": 1}\" x\"y z\""},
    {"chat_agent": "agent", "kv_unified": "off", "sleep_idle_seconds": 0, "spec_draft_sampling": "greedy",
     "spec_draft_n_ubatch": 0, "reasoning": "max", "reasoning_format": "none", "extras": "--a 'unclosed b"},
    {"chat_agent": None, "kv_unified": "weird", "sleep_idle_seconds": "x", "spec_draft_sampling": "fast",
     "spec_draft_n_ubatch": "big", "reasoning_format": None, "extras": "\"a b\"c 'd' \"\" ''"},
    {"sleep_idle_seconds": None, "spec_draft_n_ubatch": 12.7, "reasoning_format": "deepseek-legacy",
     "extras": "  --x=\"1 2\"  "},
    {"sleep_idle_seconds": 12.9, "spec_draft_n_ubatch": True, "kv_unified": 0, "chat_agent": 0},
    {"sleep_idle_seconds": -5, "spec_draft_n_ubatch": -3, "reasoning_format": "auto"},
]
SPLITS = ["", "   ", "a b", "--x 'C:\\a b\\c' \"q r\"", "'a'b", "a'b c'", "\"unclosed", "x \"\"", "a\tb\nc",
          "'it''s'", "--j '{\"k\": \"v w\"}'"]
FORMATS = [[], ["a", "b c"], ["say \"hi there\""], ["it's x"], ["'q r'"], ["\"q r\""], ["", "x"], ["a\tb"],
           ["mix \"and' both"]]
HELP_TEXTS = [
    "",
    "----- common params -----\n\n-h,    --help, --usage                  print usage and exit\n"
    "--version                               show version and build info\n"
    "-t,    --threads N                      number of CPU threads to use during generation (default: -1)\n"
    "                                        (env: LLAMA_ARG_THREADS)\n"
    "--control-vector-layer-range START END  layer range to apply the control vector(s) to\n"
    "-dio, --direct-io, -ndio, --no-direct-io   use DirectIO if available\n"
    "--mlock                                 the argument has been removed; use --load-mode\n\n"
    "----- sampling params -----\n\n--temp N    temperature\n--samplers SAMPLERS  samplers\n"
    "  orphan continuation\nnot an option line\n--no-warmup\n",
    "--alone\r\n  continued\r\n----- example-specific params -----\r\n-a, --alias STRING   set alias\r\n"
    "   ,   \n-x , --y  N  M   two values\n---- weird ----\n",
]
SNAPSHOTS = [
    {}, {"pins": {"force_ctx": 4096, "force_ngl": None}}, {"pins": None, "values": {"flash_attn": 0}},
    {"pins": {"force_flash_attn": True}, "values": {"flash_attn": False}}, {"values": {"jinja": True}},
]


def cfg_of(key):
    return tuner.TunedConfig(**BASES[key])


def run(fn):
    try:
        return {"out": fn()}
    except (ValueError, TypeError, AttributeError) as exc:
        return {"raises": type(exc).__name__}


def main():
    out = {"bases": {k: dataclasses.asdict(cfg_of(k)) for k in BASES}, "apply": [], "manual": [], "sampling": [],
           "reasoning": [], "extras": [], "load_mode": [], "pins": [], "turbo": []}
    for (bk, vi) in itertools.product(BASES, range(len(VALUES))):
        vals = VALUES[vi]
        out["apply"].append({"base": bk, "vals": vals,
                             **run(lambda: dataclasses.asdict(ql.apply_expert_values(cfg_of(bk), dict(vals))))})
        out["manual"].append({"base": bk, "vals": vals,
                              **run(lambda: dataclasses.asdict(ql.expert_cfg_from_values(cfg_of(bk), dict(vals))))})
        out["load_mode"].append({"base": bk, "vals": vals,
                                 **run(lambda: ql._expert_load_mode_from_values(cfg_of(bk), vals))})
    for vals in VALUES:
        out["sampling"].append({"vals": vals, **run(lambda: ql._expert_sampling_from_values(vals))})
        out["extras"].append({"vals": vals, **run(lambda: ql._expert_extras_from_values(vals))})
    for r, b in itertools.product((None, "", "auto", "off", "High", "extra_high", 3), (None, -1, 0, 256, "12", "x", True)):
        out["reasoning"].append({"r": r, "b": b, "out": ql._reasoning_flags_from_values(r, b)})
    for r, f in itertools.product(("auto", "xhigh", "max"), (None, "", "auto", "None", " deepseek ", "deepseek-legacy",
                                                              "weird", 0)):
        out["reasoning"].append({"r": r, "b": -1, "f": f, "out": ql._reasoning_flags_from_values(r, -1, f)})
    out["split"] = [{"in": t, "out": ql._split_extra_cli_flags(t)} for t in SPLITS]
    out["format"] = [{"in": t, "out": ql._format_extra_cli_flags(t)} for t in FORMATS]
    out["help"] = []
    for text in HELP_TEXTS:
        opts = tuner.parse_server_help_options(text)
        out["help"].append({"in": text, "out": [dict(section=o.section, flags=list(o.flags), value_hint=o.value_hint,
                                                     description=o.description, is_removed=o.is_removed,
                                                     primary=o.primary_flag, takes_value=o.takes_value)
                                                for o in opts]})
    for snap in SNAPSHOTS:
        out["pins"].append({"snap": snap, "out": ql._expert_cascading_pins(snap)})
    out["turbo"] = [{"v": v, "out": ql._is_turbo_kv_type(v)} for v in ("turbo3", " TQ3_0 ", "q8_0", "", None)]
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT}: {len(out['apply'])} apply, {len(out['manual'])} manual cases")


if __name__ == "__main__":
    main()
