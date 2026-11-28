"""Golden trace of the unmodified model_benchmark.py.

Usage (repository root): python tests/parity/generate_benchmark_golden.py

A. pure functions: candidate generators, shortlist, timing parser, fixed
   prompt, prompt-token targets, statistics, draft-depth bounds;
B. complete staged searches (BenchmarkRunner.run) with a scripted
   _benchmark_candidate and a fake clock - the scripted measurements are stored
   as a table so the C++ replay feeds byte-identical numbers;
C. _benchmark_candidate itself with a fake process and a fake _request_json
   (startup polling, alias check, tokenizer calibration, warm-up, samples,
   noise and error paths). No binary is executed and no socket is opened.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from python_repo import python_repo  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = python_repo()
OUT = HERE.parent / "fixtures" / "golden" / "benchmark.json"
sys.path.insert(0, str(REPO))

import model_benchmark as mb  # noqa: E402
import scanner  # noqa: E402
import settings_loader  # noqa: E402
import tuner  # noqa: E402

GB = 1024 ** 3
RUNTIMES = {"srv-new": {"build": 11700, "flags": ["--spec-type", "--spec-draft-n-max", "-md", "--cache-ram", "--fit"]}}
tuner.probe_binary_build_number = lambda b: RUNTIMES.get(b, {}).get("build")
tuner._probe_binary_build_number = lambda b: RUNTIMES.get(b, {}).get("build")
tuner._probe_supported_flags = lambda b: (set(RUNTIMES[b]["flags"]) if b in RUNTIMES else None)
tuner._probe_binary_version_output = lambda b: ""
tuner._runtime_has_required_markers = lambda b, m: False
mb.probe_binary_build_number = lambda b: RUNTIMES.get(b, {}).get("build")
os.getpid = lambda: 4242


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def entry(spec):
    if spec is None:
        return None
    return scanner.ModelEntry(path=Path(spec["name"] + ".gguf"), name=spec["name"], group=".", size_bytes=GB,
                              metadata=dict(spec["md"]))


def cand(**kw):
    base = dict(id="seed", label="Seed", threads=8, batch_threads=16, batch=2048, ubatch=512, draft_n_max=0)
    base.update(kw)
    return mb.BenchmarkCandidate(**base)


def cdict(c):
    return dataclasses.asdict(c)


def run(fn):
    try:
        return {"out": fn()}
    except mb.BenchmarkFailure as exc:
        return {"raises": ["BenchmarkFailure", str(exc)]}
    except (ValueError, TypeError) as exc:
        return {"raises": ["ValueError", ""]}


MODEL = dict(name="Llama-3.1-8B-Instruct-Q4_K_M", md={"general.architecture": "llama", "llama.block_count": 32})
PROFILE = dict(display_name="P", patterns=["x"], extra_args=["--jinja"], sampling={"chat": {"temperature": 0.6}})
BASE_CFG = dict(ctx=32768, ngl=999, threads=8, batch_threads=16, batch=2048, ubatch=512, cache_k="q8_0",
                cache_v="q8_0", flash_attn=True, full_offload=False,
                sampling={"temperature": 0.7, "top_k": 40, "top_p": 0.9, "min_p": 0.05, "repeat_penalty": 1.05},
                env_overrides={"GGML_TEST": "1"})


def profile_of(spec):
    return settings_loader.ModelProfile(**spec)


def config(**kw):
    return tuner.TunedConfig(**{**BASE_CFG, **kw})


# ---------------------------------------------------------------- A. pure


def pure():
    out = {}
    seeds = [cand(), cand(threads=1, batch_threads=1, batch=100, ubatch=50), cand(threads=16, batch_threads=32,
                                                                                 batch=8192, ubatch=4096, draft_n_max=3),
             cand(threads=6, batch_threads=6, batch=3000, ubatch=700)]
    out["seeds"] = [cdict(s) for s in seeds]
    out["thread_candidates"] = []
    for si, seed in enumerate(seeds):
        for phys, logical, full in [(8, 16, False), (8, 16, True), (12, 24, True), (4, 4, True), (0, 0, False),
                                    (1, 1, False), (16, 8, False), (6, 12, True)]:
            out["thread_candidates"].append({"seed": si, "physical": phys, "logical": logical, "full_offload": full,
                                             "out": [cdict(c) for c in mb.thread_candidates(seed, phys, logical,
                                                                                            full_offload=full)]})
    out["batch_candidates"] = [{"seed": si, "out": [cdict(c) for c in mb.batch_candidates(s)]}
                               for si, s in enumerate(seeds)]
    out["batch_pair"] = [{"in": [b, u], "out": list(mb._batch_pair(b, u))}
                         for b, u in [(1, 1), (100, 5000), (9000, 9000), (4096, 64), (2048, 2049), (-5, -5)]]
    tried_sets = [[], [cand(batch=4096, ubatch=1024)], [cand(batch=4096, ubatch=1024), cand(batch=4096, ubatch=512)]]
    out["refine"] = [{"best": si, "tried": ti, "out": [cdict(c) for c in mb.refine_batch_candidates(seeds[si], t)]}
                     for si in range(len(seeds)) for ti, t in enumerate(tried_sets)]
    out["tried_sets"] = [[cdict(c) for c in t] for t in tried_sets]
    out["draft_candidates"] = [{"seed": si, "min": lo, "max": hi,
                                "out": [cdict(c) for c in mb.draft_candidates(seeds[si], maximum=hi, minimum=lo)]}
                               for si in range(len(seeds)) for lo, hi in [(1, 8), (0, 3), (5, 2), (3, 3), (1, 1)]]

    def rec(cid, threads, batch, ubatch, overall, samples, error="", label=None, settings_extra=None):
        settings = {"threads": threads, "batch_threads": threads * 2, "batch": batch, "ubatch": ubatch,
                    "draft_n_max": 0}
        settings.update(settings_extra or {})
        r = {"id": cid, "settings": settings, "samples": samples, "overall_tps": overall, "error": error}
        if label is not None:
            r["label"] = label
        return r

    def smp(p, g):
        return [{"prompt_tps": p, "generation_tps": g}, {"prompt_tps": p * 1.01, "generation_tps": g * 0.99}]

    good = {"candidates": [
        rec("baseline", 8, 2048, 512, 100.0, smp(1000, 50), label="Auto baseline"),
        rec("threads-16-16", 16, 2048, 512, 110.0, smp(1100, 52)),
        rec("batch-4096-1024-t8", 8, 4096, 1024, 120.0, smp(1200, 50)),
        rec("batch-1024-512-t8", 8, 1024, 512, 95.0, smp(900, 50)),
        rec("noisy", 4, 512, 256, 130.0, [{"prompt_tps": 1000, "generation_tps": 50},
                                          {"prompt_tps": 600, "generation_tps": 50}]),
        rec("single", 4, 512, 256, 140.0, smp(1000, 50)[:1]),
        rec("failed", 4, 512, 256, 150.0, smp(1000, 50), error="boom"),
        rec("threads-4-4", 4, 2048, 512, 105.0, smp(1000, 50)),
        rec("same-as-seed", 8, 2048, 512, 104.0, smp(1000, 50)),
        "garbage",
    ]}
    records = {
        "good": good,
        "too_few": {"candidates": good["candidates"][:2]},
        "not_list": {"candidates": "x"},
        "not_dict": [1, 2],
        "string_values": {"candidates": [
            rec("a", 8, 2048, 512, "101.5", [{"prompt_tps": "1000", "generation_tps": "50"},
                                             {"prompt_tps": "1001", "generation_tps": "50.2"}]),
            rec("b", 8, 2048, 1024, 99.0, smp(990, 50), settings_extra={"ubatch": 4096}),
            rec("c", 6, 1024, 512, 98.0, smp(980, 49)),
            rec("d", 6, 1024, 512, 0.0, smp(980, 49)),
            rec("e", 6, 1024, 512, float("nan"), smp(980, 49)),
        ]},
        "bad_best": {"candidates": [
            rec("a", 8, 2048, 512, 103.0, smp(1000, 50), settings_extra={"threads": "eight"}),
            rec("b", 8, 2048, 1024, 99.0, smp(990, 50)),
            rec("c", 6, 1024, 512, 98.0, smp(980, 49)),
        ]},
        "bad_member": {"candidates": [
            rec("a", 8, 2048, 512, 103.0, smp(1000, 50)),
            rec("b", 8, 2048, 1024, 99.0, smp(990, 50), settings_extra={"batch_threads": "x"}),
            rec("c", 6, 1024, 512, 98.0, smp(980, 49)),
        ]},
    }
    out["shortlist_records"] = {k: v for k, v in records.items()}
    out["shortlist"] = []
    for name in records:
        for maximum, spread in [(6, 0.2), (2, 0.2), (6, 0.5), (0, 0.2)]:
            out["shortlist"].append({"record": name, "maximum": maximum, "max_spread": spread, "result": run(
                lambda: [cdict(c) for c in mb.shortlist_candidates_from_record(records[name], seeds[0],
                                                                               maximum=maximum, max_spread=spread)])})

    payloads = [
        {"timings": {"prompt_n": 4000, "predicted_n": 256, "prompt_per_second": 1234.5, "predicted_per_second": 45.6}},
        {"timings": {"prompt_n": 4000, "predicted_n": 256, "prompt_ms": 2000.0, "predicted_ms": 5000.0}},
        {"timings": {"prompt_n": "4000", "predicted_n": 256.9, "prompt_per_second": "100",
                     "predicted_per_second": float("inf"), "predicted_ms": 1000}},
        {"tokens_evaluated": 300, "tokens_predicted": 40, "timings": {"prompt_per_second": 10, "predicted_per_second": 5}},
        {"timings": {"prompt_n": -1, "tokens_evaluated": 500, "predicted_n": None, "tokens_predicted": 64,
                     "prompt_per_second": -5, "prompt_ms": 100, "predicted_per_second": 7,
                     "draft_n": 100, "draft_n_accepted": 140}},
        {"timings": {"prompt_n": 5000, "predicted_n": 256, "prompt_per_second": 1, "predicted_per_second": 1,
                     "tokens_drafted": 80, "tokens_drafted_accepted": 30}},
        {"timings": {"prompt_n": 10, "predicted_n": 256, "prompt_per_second": 1, "predicted_per_second": 1}},
        {"timings": {"prompt_n": 100, "predicted_n": 3, "prompt_per_second": 1, "predicted_per_second": 1}},
        {"timings": {"prompt_n": 100, "predicted_n": 30, "prompt_per_second": 0, "predicted_per_second": 1}},
        {"timings": "nope"},
        {},
    ]
    out["timings"] = [{"payload": p, "elapsed": e, "min_prompt": mp, "min_gen": mg,
                       "result": run(lambda: dataclasses.asdict(mb.parse_timing_payload(p, e, min_prompt_tokens=mp,
                                                                                        min_generated_tokens=mg)))}
                      for p in payloads for e, mp, mg in [(1.5, 64, 16), (-2.0, 1, 1)]]
    out["fixed_prompt"] = []
    for target, variant in [(1, 0), (32, 0), (33, 1), (4096, 0), (4096, 1), (1000, 7), (500, 9), (0, -3), (65536, 2)]:
        text = mb._fixed_prompt(target, variant=variant)
        out["fixed_prompt"].append({"target": target, "variant": variant, "sha256": sha(text), "len": len(text),
                                    "head": text[:300]})

    limit_sets = {
        "standard": mb.BenchmarkLimits(),
        "fast": mb.BenchmarkLimits(max_candidates=7, confirmation_runs=1, total_timeout_s=0.0, generated_tokens=128,
                                   min_prompt_tokens=1024, max_prompt_tokens=16384, prompt_context_fraction=0.03125,
                                   max_draft_tokens=8),
        "custom": mb.BenchmarkLimits(prompt_context_fraction=1.0, min_prompt_tokens=1, max_prompt_tokens=None),
        "custom-small": mb.BenchmarkLimits(prompt_context_fraction=0.0001, min_prompt_tokens=1,
                                           max_prompt_tokens=None),
        "zero-cap": mb.BenchmarkLimits(max_prompt_tokens=0, generated_tokens=0),
    }
    out["limit_sets"] = {k: dataclasses.asdict(v) for k, v in limit_sets.items()}
    out["target_prompt_tokens"] = []
    for name, limits in limit_sets.items():
        runner = make_runner(limits=limits)
        for ctx in [0, 1, 300, 512, 4096, 32768, 131072, 1000000, 10000000]:
            out["target_prompt_tokens"].append({"limits": name, "context": ctx,
                                                "out": runner._target_prompt_tokens(ctx)})

    drafts = {
        "none": None,
        "sibling": dict(name="Llama-3.2-1B-Instruct-Q8_0", md={"general.architecture": "llama"}),
        "dflash": dict(name="Qwen3-8B-DFlash", md={"general.architecture": "dflash"}),
        "dflash-block16": dict(name="Qwen3-8B-DFlash", md={"general.architecture": "dflash", "dflash.block_size": 16}),
        "dflash-block1": dict(name="Qwen3-8B-DFlash", md={"general.architecture": "dflash", "dflash.block_size": 1}),
        "dflash-blockstr": dict(name="Qwen3-8B-DFlash", md={"general.architecture": "dflash",
                                                            "dflash.block_size": "8"}),
        "dflash2": dict(name="Qwen3.8-27B-DFlash2", md={"general.architecture": "dflash", "dflash.conv_kernel_size": 3,
                                                       "dflash.conv_group_size": 4, "dflash.selector_rank": 8,
                                                       "dflash.selector_top_k": 4, "dflash.block_size": 8}),
        "dflash2-tiny": dict(name="Qwen3.8-27B-DFlash2", md={"general.architecture": "dflash",
                                                            "dflash.conv_kernel_size": 3, "dflash.conv_group_size": 4,
                                                            "dflash.selector_rank": 8, "dflash.selector_top_k": 4,
                                                            "dflash.block_size": 4}),
    }
    out["drafts"] = drafts
    out["draft_bounds"] = []
    for name, spec in drafts.items():
        for max_draft, spec_on in [(64, True), (8, True), (64, False)]:
            runner = make_runner(limits=mb.BenchmarkLimits(max_draft_tokens=max_draft), draft=spec,
                                 enable_speculative=spec_on, tune=True)
            out["draft_bounds"].append({"draft": name, "max_draft_tokens": max_draft, "speculative": spec_on,
                                        "bounds": list(runner._draft_depth_bounds()),
                                        "spread_limit": runner._sample_spread_limit(),
                                        "total_runs": runner._total_runs,
                                        "spec_type": (entry(spec).drafter_spec_type if spec else None)})
    plans = [[], [cand(id="p1", threads=4), cand(id="p2", threads=4), cand(id="p3", threads=2)]]
    out["total_runs"] = [{"plan": [cdict(c) for c in plan], "limits": name,
                          "out": make_runner(limits=limit_sets[name], plan=plan)._total_runs}
                         for plan in plans for name in limit_sets]

    def sample(p, g, pt=4000, gt=256, d=0, a=0):
        return mb.BenchmarkSample(prompt_tps=p, generation_tps=g, prompt_tokens=pt, generated_tokens=gt,
                                  elapsed_s=1.0, draft_tokens=d, draft_tokens_accepted=a)

    sample_sets = {
        "a": [sample(1000.0, 50.0), sample(1010.0, 49.0)],
        "b": [sample(1100.0, 52.0, d=100, a=60), sample(1090.0, 53.0, d=100, a=70), sample(1120.0, 51.0)],
        "c": [sample(900.0, 0.0001)],
        "d": [sample(1000.0, 50.0), sample(0.5, 50.0)],
        "e": [],
    }
    out["sample_sets"] = {k: [dataclasses.asdict(s) for s in v] for k, v in sample_sets.items()}
    out["stats"] = []
    for name, samples in sample_sets.items():
        result = mb.CandidateResult(candidate=cand(), samples=list(samples))
        row = {"set": name, "valid": result.valid, "spread": result.sample_spread(),
               "draft_tokens": result.draft_tokens, "draft_tokens_accepted": result.draft_tokens_accepted,
               "draft_acceptance": result.draft_acceptance,
               "samples": [{"inference_s": s.inference_s, "overall_tps": s.overall_tps,
                            "draft_acceptance": s.draft_acceptance} for s in samples]}
        if samples:
            row.update(prompt_tps=result.prompt_tps, generation_tps=result.generation_tps,
                       overall_tps=result.overall_tps, inference_s=result.inference_s)
        row["paired"] = {}
        for other_name, other in sample_sets.items():
            other_result = mb.CandidateResult(candidate=cand(), samples=list(other))
            for metric in ("overall", "generation", "prompt"):
                row["paired"][f"{other_name}:{metric}"] = list(result.paired_ratio_bounds(other_result, metric))
        out["stats"].append(row)
    applied = cand(threads=0, batch_threads=-2, batch=0, ubatch=900, draft_n_max=-1).apply(config(n_parallel=4))
    applied2 = cand(threads=12, batch_threads=24, batch=1024, ubatch=4096, draft_n_max=5).apply(config())
    out["apply"] = [{k: getattr(c, k) for k in ("threads", "batch_threads", "batch", "ubatch", "draft_n_max",
                                                "n_parallel", "n_parallel_forced", "ctx")} for c in (applied, applied2)]
    out["baseline_candidate"] = [
        cdict(mb.baseline_candidate(config(threads=0, batch=0, ubatch=0, draft_n_max=None))),
        cdict(mb.baseline_candidate(config(ubatch=9000, draft_n_max=4))),
        cdict(mb.baseline_candidate(config(draft_n_max=4), effective_draft_n_max=-3)),
        cdict(mb.baseline_candidate(config(), effective_draft_n_max=7)),
    ]
    return out


def make_runner(*, limits=None, draft=None, enable_speculative=False, tune=False, plan=None, cfg=None,
                physical=8, logical=16):
    return mb.BenchmarkRunner(model=entry(MODEL), profile=profile_of(PROFILE), base_config=cfg or config(),
                              runtime_binary="srv-new", physical_cores=physical, logical_cores=logical,
                              draft_model=entry(draft), enable_speculative=enable_speculative,
                              tune_draft_n_max=tune, limits=limits, candidate_plan=plan)


# ---------------------------------------------------------------- B. search


class Clock:
    def __init__(self):
        self.t = 1000.0

    def monotonic(self):
        return self.t


SCENARIOS = {
    "cpu-search": dict(physical=8, logical=16, cfg={}, pp_peak=12, tg_peak=8, b_peak=4096, u_peak=2048),
    "full-offload": dict(physical=12, logical=24, cfg={"full_offload": True, "threads": 12, "batch_threads": 24},
                         pp_peak=24, tg_peak=6, b_peak=2048, u_peak=1024),
    "baseline-wins": dict(physical=8, logical=16, cfg={}, pp_peak=16, tg_peak=8, b_peak=2048, u_peak=512, flat=True),
    "failures": dict(physical=8, logical=8, cfg={}, pp_peak=8, tg_peak=8, b_peak=8192, u_peak=4096,
                     fail=["batch-4096", "threads-4-4"]),
    "confirm-noise": dict(physical=8, logical=16, cfg={}, pp_peak=16, tg_peak=16, b_peak=4096, u_peak=1024,
                          confirm_noise=["threads-16-16"]),
    "draft-sweep": dict(physical=8, logical=16, cfg={"draft_n_max": 2}, pp_peak=12, tg_peak=8, b_peak=2048,
                        u_peak=512, d_peak=5, speculative=True, tune=True, max_draft=12),
    "draft-unsupported": dict(physical=8, logical=16, cfg={"draft_n_max": 0}, pp_peak=12, tg_peak=8, b_peak=2048,
                              u_peak=512, d_peak=9, speculative=True, tune=True, max_draft=12, fail=["draft-4-"]),
    "draft-dip": dict(physical=8, logical=16, cfg={"draft_n_max": 0}, pp_peak=12, tg_peak=8, b_peak=2048, u_peak=512,
                      d_peak=6, speculative=True, tune=True, max_draft=10, dip={3: 0.985}),
    "budget": dict(physical=8, logical=16, cfg={}, pp_peak=12, tg_peak=8, b_peak=4096, u_peak=2048, total_timeout=350.0),
    "budget-baseline": dict(physical=8, logical=16, cfg={}, pp_peak=12, tg_peak=8, b_peak=4096, u_peak=2048,
                            total_timeout=50.0),
    "baseline-fails": dict(physical=8, logical=16, cfg={}, pp_peak=12, tg_peak=8, b_peak=4096, u_peak=2048,
                           fail=["baseline"]),
    "plan": dict(physical=8, logical=16, cfg={}, pp_peak=12, tg_peak=8, b_peak=4096, u_peak=2048,
                 plan=[dict(id="shortlist-a", label="A", threads=12, batch_threads=16, batch=4096, ubatch=2048),
                       dict(id="shortlist-b", label="B", threads=8, batch_threads=16, batch=2048, ubatch=512),
                       dict(id="shortlist-c", label="C", threads=6, batch_threads=6, batch=1024, ubatch=512)]),
    "small-budget": dict(physical=4, logical=4, cfg={"threads": 4, "batch_threads": 4}, pp_peak=4, tg_peak=4,
                         b_peak=1024, u_peak=512, max_candidates=3, confirmation_runs=0),
    "fast-limits": dict(physical=8, logical=16, cfg={}, pp_peak=12, tg_peak=8, b_peak=4096, u_peak=2048, fast=True),
}


def rates(c, sc, n):
    t, bt, b, u, d = c.threads, c.batch_threads, c.batch, c.ubatch, c.draft_n_max
    if sc.get("flat"):
        p = 1000.0 + 0.01 * bt
        g = 50.0 + 0.01 * t
    else:
        p = 800.0 + 30.0 * min(bt, sc["pp_peak"]) - 5.0 * max(0, bt - sc["pp_peak"]) \
            + 0.05 * min(b, sc["b_peak"]) + 0.1 * min(u, sc["u_peak"])
        g = 40.0 + 2.0 * min(t, sc["tg_peak"]) - 1.5 * max(0, t - sc["tg_peak"])
    if d:
        g = g * (1.0 + 0.08 * min(d, sc.get("d_peak", 0)) - 0.06 * max(0, d - sc.get("d_peak", 0)))
        g = g * sc.get("dip", {}).get(d, 1.0)
    samples = []
    for i in range(2):
        sp = p * (1.0 + 0.004 * i)
        sg = g * (1.0 - 0.003 * i)
        if n > 1 and c.id in sc.get("confirm_noise", []) and i == 1:
            sp = sp * 0.4
        drafted = (256 * d) // 2 if d else 0
        samples.append(mb.BenchmarkSample(prompt_tps=sp, generation_tps=sg, prompt_tokens=4000 + i,
                                          generated_tokens=256, elapsed_s=10.0 + i, draft_tokens=drafted,
                                          draft_tokens_accepted=(drafted * 3) // 5))
    return samples


def search(name, sc):
    clock = Clock()
    mb.time = types.SimpleNamespace(monotonic=clock.monotonic)
    if sc.get("fast"):
        limits = mb.BenchmarkLimits(max_candidates=7, confirmation_runs=1, total_timeout_s=0.0, generated_tokens=128,
                                    min_prompt_tokens=1024, max_prompt_tokens=16384,
                                    prompt_context_fraction=0.03125, max_draft_tokens=8)
    else:
        kwargs = {}
        if "total_timeout" in sc:
            kwargs["total_timeout_s"] = sc["total_timeout"]
        if "max_draft" in sc:
            kwargs["max_draft_tokens"] = sc["max_draft"]
        if "max_candidates" in sc:
            kwargs["max_candidates"] = sc["max_candidates"]
        if "confirmation_runs" in sc:
            kwargs["confirmation_runs"] = sc["confirmation_runs"]
        limits = mb.BenchmarkLimits(**kwargs)
    plan = [mb.BenchmarkCandidate(**p) for p in sc.get("plan", [])]
    runner = make_runner(limits=limits, cfg=config(**sc["cfg"]), physical=sc["physical"], logical=sc["logical"],
                         enable_speculative=sc.get("speculative", False), tune=sc.get("tune", False), plan=plan)
    calls = []
    table = {}
    counts = {}

    def fake(candidate):
        n = counts[candidate.id] = counts.get(candidate.id, 0) + 1
        calls.append(candidate.id)
        clock.t += 100.0
        key = f"{candidate.id}#{n}"
        if any(token in candidate.id for token in sc.get("fail", [])):
            table[key] = {"error": f"fake failure {candidate.id}"}
            raise mb.BenchmarkFailure(f"fake failure {candidate.id}")
        samples = rates(candidate, sc, n)
        table[key] = {"samples": [dataclasses.asdict(s) for s in samples], "log_tail": [f"log {candidate.id} {n}"]}
        return mb.CandidateResult(candidate=candidate, samples=samples, log_tail=[f"log {candidate.id} {n}"])

    runner._benchmark_candidate = fake
    progress = []
    runner.progress = lambda done, total, message: progress.append([done, total, message])
    row = {"name": name, "scenario": sc, "limits": dataclasses.asdict(limits), "config": dataclasses.asdict(runner.base_config),
           "plan": [cdict(c) for c in plan], "total_runs": runner._total_runs}
    try:
        result = runner.run()
        record = result.to_record(model_path="M.gguf", model_size=1, model_mtime_ns=2)
        record.pop("saved_at")
        row["record"] = record
        row["budget_exhausted"] = result.budget_exhausted
    except mb.BenchmarkFailure as exc:
        row["raises"] = str(exc)
    row["calls"] = calls
    row["table"] = table
    row["progress"] = progress
    return row


# ---------------------------------------------------------------- C. candidate


class FakeProc:
    def __init__(self, polls):
        self._polls = list(polls)

    def poll(self):
        return self._polls.pop(0) if self._polls else None

    @property
    def returncode(self):
        return 3


CANDIDATE_SCENARIOS = {
    "success": dict(health=[200], rates=[[1500.0, 60.0], [1480.0, 61.0]]),
    "slow-start": dict(health=[503, 503, 200], rates=[[1500.0, 60.0], [1490.0, 59.5]]),
    "wrong-alias": dict(health=[200], alias="other-model", rates=[[1.0, 1.0]], startup=2.0),
    "exits": dict(health=[503], polls=[None, 3], logs=["loading model", "", "error: out of memory  "], rates=[[1, 1]]),
    "no-tokenize": dict(health=[200], tokenize_fails=True, rates=[[1500.0, 60.0], [1500.0, 60.0]]),
    "noisy": dict(health=[200], rates=[[1500.0, 60.0], [700.0, 60.0]]),
    "no-timings": dict(health=[200], rates=[None, None]),
    "http-error": dict(health=[200], completion_error="HTTP 500 from /completion: boom", rates=[[1, 1]]),
    "tiny-prompt": dict(health=[200], rates=[[1500.0, 60.0], [1500.0, 60.0]], fraction=0.0001),
    "drafted": dict(health=[200], rates=[[1500.0, 60.0, 90, 50], [1500.0, 60.0, 80, 70]], speculative=True),
}


def candidate_case(name, sc):
    clock = {"t": 50.0}

    def monotonic():
        clock["t"] += 0.5
        return clock["t"]

    mb.time = types.SimpleNamespace(monotonic=monotonic)
    ports = iter(range(40001, 40100))
    mb._free_loopback_port = lambda: next(ports)
    limits = mb.BenchmarkLimits(startup_timeout_s=sc.get("startup", 300.0),
                                prompt_context_fraction=sc.get("fraction", 0.125),
                                min_prompt_tokens=1 if "fraction" in sc else 4096, generated_tokens=64)
    runner = make_runner(limits=limits, cfg=config(ctx=8192), enable_speculative=sc.get("speculative", False))
    events = []
    calls = []
    health = list(sc["health"])
    samples_served = {"n": 0}

    def factory(cmd, env_overrides=None):
        events.append({"cmd": list(cmd), "env": dict(env_overrides or {})})
        proc = types.SimpleNamespace()
        proc.proc = None
        logs = [line + "\n" for line in sc.get("logs", ["server ready"])]

        def start():
            events.append("start")
            proc.proc = FakeProc(sc.get("polls", []))

        def stop():
            events.append("stop")

        def get_logs():
            out = list(logs)
            logs.clear()
            return out

        proc.start, proc.stop, proc.get_logs = start, stop, get_logs
        return proc

    runner.process_factory = factory

    def fake_request(port, method, path, payload=None, *, timeout=None, accept_status=(200,)):
        call = {"port": port, "method": method, "path": path, "timeout": timeout, "accept": list(accept_status)}
        if payload is not None:
            shown = dict(payload)
            for key in ("prompt", "content"):
                if key in shown:
                    shown[key] = {"sha256": sha(shown[key]), "len": len(shown[key])}
            call["payload"] = shown
        calls.append(call)
        if path == "/health":
            status = health.pop(0) if len(health) > 1 else health[0]
            return status, {}
        if path == "/v1/models":
            return 200, {"data": [{"id": sc.get("alias", f"autotuner-bench-4242-{port}")}, {"id": ""}, "x"]}
        if path == "/tokenize":
            if sc.get("tokenize_fails"):
                raise mb.BenchmarkFailure("HTTP 404 from /tokenize: not found")
            return 200, {"tokens": list(range(max(1, len(payload["content"]) // 4)))}
        if path == "/completion":
            if payload.get("n_predict") == 8:
                return 200, {"content": "warm"}
            if sc.get("completion_error"):
                raise mb.BenchmarkFailure(sc["completion_error"])
            rate = sc["rates"][min(samples_served["n"], len(sc["rates"]) - 1)]
            samples_served["n"] += 1
            if rate is None:
                return 200, {"content": "x"}
            timings = {"prompt_n": max(1, len(payload["prompt"]) // 4), "predicted_n": payload["n_predict"],
                       "prompt_per_second": rate[0], "predicted_per_second": rate[1]}
            if len(rate) > 2:
                timings.update(draft_n=rate[2], draft_n_accepted=rate[3])
            return 200, {"timings": timings}
        raise AssertionError(path)

    runner._request_json = fake_request
    progress = []
    runner.progress = lambda done, total, message: progress.append([done, total, message])
    candidate = mb.BenchmarkCandidate(id="c1", label="Candidate 1", threads=6, batch_threads=12, batch=1024,
                                      ubatch=512, draft_n_max=3 if sc.get("speculative") else 0)
    row = {"name": name, "scenario": sc, "limits": dataclasses.asdict(limits),
           "config": dataclasses.asdict(runner.base_config), "candidate": cdict(candidate)}
    try:
        result = runner._run_candidate(candidate)
        row["result"] = {"samples": [dataclasses.asdict(s) for s in result.samples], "error": result.error,
                         "log_tail": result.log_tail}
    except mb.BenchmarkFailure as exc:
        row["raises"] = str(exc)
    row["events"] = events
    row["calls"] = calls
    row["progress"] = progress
    return row


def encode(value):
    """nlohmann::json cannot read NaN/Infinity: wrap them as {"__float__": "inf"}."""
    if isinstance(value, float) and value != value:
        return {"__float__": "nan"}
    if isinstance(value, float) and value in (float("inf"), float("-inf")):
        return {"__float__": "inf" if value > 0 else "-inf"}
    if isinstance(value, dict):
        return {k: encode(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode(v) for v in value]
    return value


def main():
    data = {"runtimes": RUNTIMES, "model": MODEL, "profile": PROFILE, "base_config": BASE_CFG, "pure": pure()}
    data["searches"] = [search(name, sc) for name, sc in SCENARIOS.items()]
    data["candidates"] = [candidate_case(name, sc) for name, sc in CANDIDATE_SCENARIOS.items()]
    OUT.write_text(json.dumps(encode(data), indent=1, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT}: {len(data['searches'])} searches, {len(data['candidates'])} candidate cases")


if __name__ == "__main__":
    main()
