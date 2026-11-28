"""Golden outputs of tuner.py's placement helpers and performance_target.py.

Usage (repository root): python tests/parity/generate_placement_golden.py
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
OUT = HERE.parent / "fixtures" / "golden" / "placement.json"
sys.path.insert(0, str(REPO))

import hardware  # noqa: E402
import performance_target  # noqa: E402
import scanner  # noqa: E402
import tuner  # noqa: E402


def main():
    out = {}
    rows = []
    for size, vram, layers, gpu, headroom, kv, ram in itertools.product(
            (4.0, 13.5, 33.0), (0.5, 8.0, 16.0, 24.0), (0, 32, 64), (True, False), (0.15, 0.3), (0.0, 2.5, 9.0),
            (None, 6.0, 48.0)):
        rows.append({"in": [size, vram, layers, gpu, headroom, kv, ram],
                     "out": list(tuner._decide_offload(size, vram, layers, gpu, headroom, kv, ram))})
    out["offload"] = rows

    moe = []
    spans = [0.4] * 24
    for size, vram, ram, kv_to_ram, exact, ctx, scale, fixed in itertools.product(
            (12.0, 22.0, 60.0), (8.0, 16.0, 32.0), (4.0, 31.0, 96.0), (False, True), (None, spans, [0.1] * 23),
            (4096, 65536, 262144), (None, 0.32), (0.0, 1.5)):
        args = dict(model_size_gb=size, free_vram_gb=vram, free_ram_gb=ram, n_layers=24, expert_count=128,
                    params_billion=35.0, target_ctx=ctx, base_kv_per_token_mb=0.02 if scale else 0.0,
                    ram_safety_gb=1.25, moe_vram_safety_gb=0.25, moe_placement_ctx_target=65536,
                    batch_vram_reserve_gb=0.3, n_parallel=1, rope_scaling=ctx > 100000, kv_quant_scale=scale,
                    kv_to_ram=kv_to_ram, expert_layer_gb=exact, fixed_cpu_gb=fixed)
        try:
            moe.append({"in": args, "out": list(tuner._decide_moe_offload(**args))})
        except MemoryError as exc:
            moe.append({"in": args, "raises": str(exc)})
    out["moe"] = moe

    gpus = [hardware.GPUInfo(index=0, name="a", vendor="amd", total_vram_mb=t, free_vram_mb=f)
            for t, f in ((16304, 15000), (32624, 1500), (8192, 8192), (4096, 3000), (49152, 40000))]
    out["caps"] = [{"total": g.total_vram_mb, "free": g.free_vram_mb, "primary": p,
                    "cap": tuner._gpu_usable_cap_gb(g, p)} for g in gpus for p in (True, False)]

    vis = []
    for backends, vendors in ((["CUDA", "CUDA"], ["nvidia", "nvidia"]), (["HIP", "HIP"], ["amd", "amd"]),
                              (["Vulkan", "Vulkan"], ["amd", "amd"]), (["SYCL", "SYCL"], ["intel", "intel"]),
                              (["Metal", "Metal"], ["apple", "apple"]), (["CUDA", "Vulkan"], ["nvidia", "amd"]),
                              ([None, None], ["amd", "amd"]), ([None, None], ["nvidia", "nvidia"]),
                              ([None, None], ["intel", "intel"]), ([None, None], ["amd", "nvidia"])):
        gs = [hardware.GPUInfo(index=i, name=f"g{i}", vendor=v, total_vram_mb=1, free_vram_mb=1, runtime_backend=b)
              for i, (b, v) in enumerate(zip(backends, vendors))]
        env, remaps = tuner._visibility_env_for_gpus(gs, [1, 0])
        vis.append({"backends": backends, "vendors": vendors, "env": list(env.items()), "remaps": remaps})
    out["visibility"] = vis

    split = []
    for lb, caps in (([1.0] * 10, [8.0, 8.0]), ([0.1] * 4 + [1.5] * 8, [14.0, 6.0]), ([0.2] * 20, [3.0, 1.0, 1.0]),
                     ([], [1.0]), ([1.0] * 5, []), ([0.0] * 6, [1.0, 2.0]), ([2.0] * 6, [3.0, 3.0]),
                     ([0.5, 3.0, 0.5, 3.0, 0.5], [4.0, 4.0])):
        split.append({"bytes": lb, "caps": caps, "counts": tuner._split_layers_by_bytes(lb, caps)})
    out["split"] = split

    out["turbo"] = [{"label": l, "out": tuner._turbo_quant_for(l)} for l in ("q8_0", "Q4_0", "f16", "bf16", "x")]

    f16 = []
    for name, md in (("aligned", {"general.architecture": "llama", "llama.attention.key_length": 128,
                                  "llama.attention.value_length": 128}),
                     ("odd", {"general.architecture": "phi", "phi.attention.head_count": 32, "phi.embedding_length": 2560}),
                     ("swa-array", {"general.architecture": "gemma4", "gemma4.attention.key_length": 256,
                                    "gemma4.attention.value_length": 256,
                                    "gemma4.attention.key_length_swa": [256, 80]}),
                     ("none", {"general.architecture": "x"})):
        model = scanner.ModelEntry(path=Path("m.gguf"), name="m", group=".", size_bytes=1, metadata=md)
        for fa in (True, False):
            f16.append({"name": name, "md": md, "fa": fa, "out": tuner._auto_kv_requires_f16(model, fa)})
    out["f16"] = f16

    picks = []
    for ctx, base, budget, maxctx, turbo, kp, fk, fv in itertools.product(
            (8192, 131072), (0.1, 0.0), (1.0, 6.0, 30.0), (0, 32768), (False, True), (None, (0.06, 0.04)),
            (None, "f16"), (None, "q4_0")):
        args = dict(profile_recommended="q8_0", target_ctx=ctx, base_kv_per_token_mb=base, kv_budget_gb=budget,
                    model_max_ctx=maxctx, turbo=turbo, base_k_per_token_mb=kp[0] if kp else None,
                    base_v_per_token_mb=kp[1] if kp else None, force_cache_k=fk, force_cache_v=fv)
        picks.append({"in": args, "out": list(tuner._pick_kv_quant(**args))})
    out["pick"] = picks

    out["headroom"] = [{"ctx": c, "np": n, "rope": r, "out": list(tuner._kv_headroom_reserve(c, n, r)),
                        "usable": tuner._usable_kv_budget_after_headroom(7.5, c, n, r)}
                       for c in (0, 4096, 32768, 262144, 1048576, 4000000) for n in (1, 3) for r in (False, True)]
    out["round"] = [{"x": x, "n": n, "out": round(x, n)} for x in (0.125, 0.375, 2.675, 0.6, 1.8, 0.0345, 0.0665,
                                                                   0.0855, 0.121, 1.0000000001, 1e-9)
                    for n in (2, 3)]

    load = []
    for mode, ml, nm in itertools.product(("auto", "none", "MMAP", "mlock", "mmap+mlock", "dio", "", "weird"),
                                          (False, True), (False, True)):
        cfg = tuner.TunedConfig(ctx=1, ngl=0, threads=1, batch_threads=1, batch=1, ubatch=1, cache_k="q8_0",
                                cache_v="q8_0", flash_attn=True, load_mode=mode, mlock=ml, no_mmap=nm)
        load.append({"mode": mode, "mlock": ml, "no_mmap": nm, "out": tuner.effective_load_mode(cfg)})
    out["load_mode"] = load

    veto = []
    for build, gpus_present, force in itertools.product((None, 10100, 10151), (False, True), (False, True)):
        tuner._probe_binary_build_number = lambda binary, b=build: b
        cfg = tuner.TunedConfig(ctx=1, ngl=0, threads=1, batch_threads=1, batch=1, ubatch=1, cache_k="q8_0",
                                cache_v="q8_0", flash_attn=True, load_mode="mlock")
        system = hardware.SystemInfo(os_name="x", cpu_name="c", cpu_cores_physical=1, cpu_cores_logical=1,
                                     total_ram_gb=1, free_ram_gb=1,
                                     gpus=[gpus[0]] if gpus_present else [])
        vetoed = tuner.veto_unsafe_mlock(cfg, system, force, "llama-server")
        veto.append({"build": build, "gpu": gpus_present, "force": force, "vetoed": vetoed, "mode": cfg.load_mode})
    out["veto"] = veto

    out["targets"] = {
        "names": performance_target.list_target_names(),
        "all": {n: dataclasses.asdict(t) for n, t in performance_target.PERFORMANCE_TARGETS.items()},
        "describe": performance_target.describe_targets(),
        "resolve": [{"cli": c, "profile": p, "out": performance_target.resolve_performance_target(c, p).name}
                    for c in (None, "", "SAFE", "bogus", "low_vram") for p in (None, "throughput", "nope")],
    }
    default_cfg = tuner.TunedConfig(ctx=1, ngl=2, threads=3, batch_threads=4, batch=5, ubatch=6, cache_k="q8_0",
                                    cache_v="q4_0", flash_attn=True)
    out["tuned_config_default"] = dataclasses.asdict(default_cfg)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT}: {len(rows)} offload, {len(moe)} moe, {len(picks)} kv picks")


if __name__ == "__main__":
    main()
