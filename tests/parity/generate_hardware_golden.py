"""Golden outputs of the unmodified hardware.py for synthetic inputs.

Tool outputs (nvidia-smi, rocm-smi, lspci, vulkaninfo, --list-devices) and the
per-vendor detector results are injected by monkeypatching, so the
platform-independent logic can be compared with the C++ port on any machine.

Usage (repository root): python tests/parity/generate_hardware_golden.py
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
from python_repo import python_repo  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = python_repo()
OUT = HERE.parent / "fixtures" / "golden" / "hardware.json"
sys.path.insert(0, str(REPO))

import hardware  # noqa: E402

NAMES = [
    "NVIDIA GeForce RTX 5060 Ti", "AMD Radeon RX 9070 XT", "AMD Radeon AI PRO R9700", "AMD Radeon(TM) Graphics",
    "AMD Radeon 780M", "AMD Radeon Graphics", "Radeon Vega 8", "Intel(R) Arc(TM) B580 Graphics",
    "Intel(R) Arc(TM) Graphics", "Intel(R) UHD Graphics 770", "Intel Iris Xe Graphics", "Intel Graphics",
    "Qualcomm Adreno X1-85", "NVIDIA Tegra Orin", "Apple M3 Max", "Microsoft Basic Render Driver",
    "AMD Radeon PRO W7900", "AMD Instinct MI300X", "Navi 48 [Radeon RX 9070/9070 XT/9070 GRE]", "Unknown Device",
    "Intel(R) Arc(TM) Pro A60M Graphics", "search accelerator", "", "AMD Radeon 8060S",
]


def gpu(**kw):
    base = dict(index=0, name="", vendor="unknown", total_vram_mb=0, free_vram_mb=0)
    base.update(kw)
    return hardware.GPUInfo(**base)


def asdict(g):
    return dataclasses.asdict(g)


def classification():
    out = []
    for name in NAMES:
        vendor = hardware._vendor_from_name(name)
        for total, slot in ((0, ""), (512, ""), (4096, ""), (0, "0000:00:02.0"), (16384, "0000:03:00.0")):
            out.append({"name": name, "vendor": vendor, "total": total, "slot": slot,
                        "integrated": hardware._infer_integrated_gpu(name, vendor, total, slot)})
    return out


def matching():
    cand_sets = [
        ["amd radeon rx 9070 xt", "amd radeon ai pro r9700", "intel(r) graphics"],
        ["nvidia geforce rtx 3060", "nvidia geforce rtx 3060 ti"],
        ["amd radeon graphics (radv navi48)", "llvmpipe"],
        ["radeon rx 9070 xt", "amd radeon ai pro r9700 (radv gfx1201)"],
        [],
    ]
    out = []
    for cands in cand_sets:
        for name in NAMES + ["NVIDIA GeForce RTX 3060 Ti", "AMD Radeon AI PRO R9700 [0001]"]:
            out.append({"name": name, "candidates": cands, "result": hardware._best_gpu_name_match(name, cands),
                        "tokens": sorted(hardware._gpu_match_tokens(name))})
    return out


GPU_SETS = [
    [gpu(name="AMD Radeon RX 9070 XT", total_vram_mb=16304, free_vram_mb=15000, is_integrated=False),
     gpu(index=1, name="AMD Radeon AI PRO R9700", total_vram_mb=32624, free_vram_mb=31000, is_integrated=False),
     gpu(index=2, name="Intel(R) Graphics", total_vram_mb=0, free_vram_mb=0, is_integrated=True)],
    [gpu(name="RTX A", total_vram_mb=24576, free_vram_mb=20000), gpu(index=1, name="Small", total_vram_mb=2048)],
    [gpu(name="iGPU", total_vram_mb=8192, is_integrated=True, unified_memory=True),
     gpu(index=1, name="dGPU", total_vram_mb=8192, is_integrated=False)],
    [gpu(name="only", total_vram_mb=8000)],
    [gpu(name="a", total_vram_mb=0), gpu(index=1, name="b", total_vram_mb=0)],
    [gpu(name="x", total_vram_mb=16000), gpu(index=1, name="y", total_vram_mb=16000),
     gpu(index=2, name="z", total_vram_mb=5000)],
]

DEVICE_SETS = [
    [(0, "amd radeon ai pro r9700", 32624, 31704), (1, "amd radeon rx 9070 xt", 16304, 15416)],
    [(0, "amd radeon graphics (radv navi48)", 16304, 16000), (1, "amd radeon graphics (radv navi48)", 32624, 32000)],
    [(0, "nvidia geforce rtx 5060 ti", 16283, 15172)],
    [(0, "unknown accelerator", 9000, 8000)],
]


def filtering_and_mapping():
    filt = []
    for gs in GPU_SETS:
        used, ignored = hardware._filter_inference_gpus([dataclasses.replace(g) for g in gs])
        filt.append({"gpus": [asdict(g) for g in gs], "used": [asdict(g) for g in used],
                     "ignored": [asdict(g) for g in ignored]})
    maps = []
    for gs in GPU_SETS:
        for devs in DEVICE_SETS:
            m = hardware._map_gpus_to_llama_devices(gs, devs)
            maps.append({"gpus": [asdict(g) for g in gs], "devices": [list(d) for d in devs],
                         "mapping": {str(i): list(m[id(g)]) for i, g in enumerate(gs) if id(g) in m}})
    return filt, maps


NVIDIA_SMI = [
    "0, NVIDIA GeForce RTX 5060 Ti, 16311, 15172, 3\n1, NVIDIA GeForce RTX 4090, 24564, 1000, [N/A]\n",
    "0, Broken, [N/A], 100, 5\n  \n",
    "",
]
ROCM_JSON = [
    json.dumps({"card0": {"Card Series": "Radeon RX 9070 XT", "VRAM Total Memory (B)": "17095983104",
                          "VRAM Total Used Memory (B)": "1073741824", "GPU use (%)": "3",
                          "GPU Item (%)": "12.5"},
                "card1": {"Card model": "0x7551", "Total Memory (B)": "34359738368 bytes",
                          "Used Memory (B)": "x"},
                "system": {"Driver version": "6.1"}}),
    json.dumps({"system": {}}),
    "not json",
]
ROCM_TEXT = ("GPU[0]\t\t: VRAM Total Memory (B): 17095983104\nGPU[0]\t\t: VRAM Total Used Memory (B): 536870912\n"
             "GPU[1]\t\t: VRAM Total Memory (B): 8589934592\n")
LSPCI = (
    '0000:03:00.0 "VGA compatible controller [0300]" "Advanced Micro Devices, Inc. [AMD/ATI] [1002]" '
    '"Navi 48 [Radeon RX 9070/9070 XT/9070 GRE] [7550]" -rc0 "Sapphire [1da2]" "Device [e490]"\n'
    '0000:00:02.0 "VGA compatible controller [0300]" "Intel Corporation [8086]" "Arrow Lake-S [Intel Graphics] [7d67]"\n'
    '01:00.0 "3D controller [0302]" "NVIDIA Corporation [10de]" "AD102 [GeForce RTX 4090] [2684]"\n'
    '00:1f.3 "Audio device [0403]" "Intel Corporation [8086]" "Device [7f50]"\n'
    '04:00.0 "Display controller [0380]" "Advanced Micro Devices, Inc. [1002]" "Device [7551]"\n'
    'garbage line\n'
)
VULKAN_SUMMARY = (
    "==========\nVULKANINFO\n==========\nDevices:\n========\nGPU0:\n\tapiVersion = 1.4.3\n"
    "\tdeviceID = 0x7551\n\tdeviceName = AMD Radeon AI PRO R9700\n\tdeviceName = ignored\nGPU1:\n"
    "\tdeviceName = AMD Radeon RX 9070 XT\n\tdeviceID = 0x7550\nGPU2:\n\tdeviceID = 0x1234\n"
)
VULKAN_JSON = ('WARNING: something\n{"ArrayOfVkPhysicalDeviceProperties": [{"VkPhysicalDeviceProperties": '
               '{"deviceName": "AMD Radeon RX 9070 XT"}}, {"properties": {"deviceName": " Intel(R) Graphics "}}]}')
VULKAN_TEXT = "deviceName     = AMD Radeon RX 9070 XT\n  deviceName = amd radeon rx 9070 xt\ndeviceName = llvmpipe\n"


def with_run(responses, fn, system="Linux"):
    orig_run, orig_which, orig_system = hardware._run, hardware.shutil.which, hardware.platform.system

    def fake_run(cmd, timeout=5, env=None):
        return responses.get(" ".join(cmd[1:]) if len(cmd) > 1 else "", responses.get("*"))

    hardware._run = fake_run
    hardware.shutil.which = lambda name: "/usr/bin/" + name
    hardware.platform.system = lambda: system
    try:
        return fn()
    finally:
        hardware._run, hardware.shutil.which, hardware.platform.system = orig_run, orig_which, orig_system


def parsers():
    nv = [{"input": t, "gpus": [asdict(g) for g in with_run({"*": t}, hardware._detect_nvidia)],
           "util": with_run({"*": t.replace(", 16311, 15172", "").replace(", 24564, 1000", "")},
                            hardware._get_nvidia_gpu_utilization)} for t in NVIDIA_SMI]
    for case in nv:
        case["util_input"] = case["input"].replace(", 16311, 15172", "").replace(", 24564, 1000", "")
    rocm = []
    for j in ROCM_JSON:
        resp = {"--showmeminfo vram --showproductname --json": j, "--showmeminfo vram": ROCM_TEXT}
        rocm.append({"json": j, "text": ROCM_TEXT,
                     "gpus": [asdict(g) for g in with_run(resp, hardware._detect_amd_rocm)]})
    lspci_map = with_run({"-D -nnmm": LSPCI}, hardware._linux_lspci_gpu_map)
    lines = []
    for line in LSPCI.splitlines():
        p = hardware._parse_lspci_mm_line(line)
        lines.append({"line": line, "parsed": list(p) if p else None})
    shorten = [{"name": n, "id": i, "result": hardware._shorten_gpu_display_name(n, i)} for n, i in (
        ("Advanced Micro Devices, Inc. [AMD/ATI] Navi 48 [Radeon RX 9070 XT]", None),
        ("Advanced Micro Devices, Inc. Device", None), ("Advanced Micro Devices, Inc.  x", None),
        ("Intel Corporation Arrow Lake-S [Intel Graphics]", None), ("Intel Corporation DG2 [Arc A770]", None),
        ("Intel Corporation   Device 1234", None), ("whatever", 0x7550), ("whatever", 0x7551),
        ("NVIDIA Corporation   AD102", None))]
    vk_sum = with_run({"--summary": VULKAN_SUMMARY}, hardware._detect_vulkan_summary)
    vk_json = with_run({"--json": VULKAN_JSON}, hardware._detect_vulkan_device_order)
    vk_text = with_run({"--json": "no json here", "*": VULKAN_TEXT}, hardware._detect_vulkan_device_order)
    return {
        "nvidia": nv, "rocm": rocm, "lspci_input": LSPCI,
        "lspci_map": [[k, list(v)] for k, v in lspci_map.items()], "lspci_lines": lines, "shorten": shorten,
        "vulkan_summary_input": VULKAN_SUMMARY, "vulkan_summary": [list(t) for t in vk_sum],
        "vulkan_json_input": VULKAN_JSON, "vulkan_json_order": vk_json,
        "vulkan_text_input": VULKAN_TEXT, "vulkan_text_order": vk_text,
    }


LIST_DEVICES_AMD = ("Available devices:\n  Vulkan0: AMD Radeon AI PRO R9700 (32624 MiB, 31704 MiB free)\n"
                    "  Vulkan1: AMD Radeon RX 9070 XT (16304 MiB, 15416 MiB free)\n")
SCENARIOS = [
    {"name": "windows-dual-amd-plus-igpu", "llama": LIST_DEVICES_AMD,
     "windows": [dict(index=0, name="AMD Radeon RX 9070 XT", vendor="amd", total_vram_mb=16304, free_vram_mb=14000,
                      is_integrated=False),
                 dict(index=1, name="AMD Radeon AI PRO R9700", vendor="amd", total_vram_mb=32624,
                      free_vram_mb=30000, is_integrated=False),
                 dict(index=2, name="Intel(R) Graphics", vendor="intel", total_vram_mb=128, free_vram_mb=0,
                      is_integrated=True, unified_memory=True)],
     "pci_ids": {"amd radeon rx 9070 xt": 0x7550, "amd radeon ai pro r9700": 0x7551}},
    {"name": "nvidia-skip-windows-dup", "llama": "Available devices:\n  CUDA0: NVIDIA GeForce RTX 5060 Ti "
                                                 "(16283 MiB, 15172 MiB free)\n",
     "nvidia": [dict(index=0, name="NVIDIA GeForce RTX 5060 Ti", vendor="nvidia", total_vram_mb=16311,
                     free_vram_mb=15000, gpu_util_percent=4.0, is_integrated=False)],
     "windows": [dict(index=0, name="NVIDIA GeForce RTX 5060 Ti", vendor="nvidia", total_vram_mb=16311),
                 dict(index=1, name="AMD Radeon(TM) Graphics", vendor="amd", total_vram_mb=512,
                      is_integrated=True, unified_memory=True)]},
    {"name": "linux-rocm-drm-merge", "llama": None,
     "amd": [dict(index=0, name="Radeon RX 9070 XT", vendor="amd", total_vram_mb=0, free_vram_mb=0,
                  gpu_util_percent=0.0)],
     "linux_drm": [dict(index=0, name="Radeon RX 9070 XT", vendor="amd", total_vram_mb=16304, free_vram_mb=15900,
                        gpu_util_percent=7.0, pci_device_id=0x7550, is_integrated=False),
                   dict(index=1, name="Intel Graphics", vendor="intel", total_vram_mb=0, pci_device_id=0x7d67,
                        is_integrated=True, unified_memory=True)],
     "vulkan_summary": [[0, "amd radeon rx 9070 xt (radv gfx1201)", 0x7550], [1, "intel(r) graphics", 0x7d67]]},
    {"name": "apple-metal", "llama": "Available devices:\n  Metal0: Apple M3 Max (98304 MiB, 98304 MiB free)\n",
     "apple": [dict(index=0, name="Apple Silicon (Apple M3 Max)", vendor="apple", total_vram_mb=131072,
                    free_vram_mb=60000, unified_memory=True, is_integrated=True)],
     "memory": {"total": 137438953472, "available": 40000 * 1024 * 1024}},
    {"name": "openvino-synthetic", "llama": "Available devices:\n  OPENVINO0: OpenVINO Runtime (32000 MiB, "
                                            "30000 MiB free)\n  CPU0: cpu (1 MiB, 1 MiB free)\n",
     "windows": [dict(index=0, name="Intel(R) Arc(TM) Graphics", vendor="intel", total_vram_mb=0,
                      is_integrated=True, unified_memory=True)]},
    {"name": "cpu-only-runtime", "llama": "Available devices:\n",
     "windows": [dict(index=0, name="AMD Radeon RX 9070 XT", vendor="amd", total_vram_mb=16304,
                      free_vram_mb=16000, is_integrated=False)]},
    {"name": "no-runtime-vulkan-fallback", "llama": None,
     "windows": [dict(index=0, name="AMD Radeon RX 9070 XT", vendor="amd", total_vram_mb=16304, is_integrated=False),
                 dict(index=1, name="AMD Radeon AI PRO R9700", vendor="amd", total_vram_mb=32624,
                      is_integrated=False)],
     "pci_ids": {"amd radeon ai pro r9700": 0x7551},
     "vulkan_summary": [[0, "amd radeon ai pro r9700", 0x7551]],
     "vulkan_order": ["amd radeon ai pro r9700", "amd radeon rx 9070 xt"]},
    {"name": "same-detector-similar-names", "llama": None,
     "nvidia": [dict(index=0, name="NVIDIA GeForce RTX 3060", vendor="nvidia", total_vram_mb=12288),
                dict(index=1, name="NVIDIA GeForce RTX 3060 Ti", vendor="nvidia", total_vram_mb=8192)],
     "vulkan_order": ["nvidia geforce rtx 3060 ti", "nvidia geforce rtx 3060"]},
    {"name": "no-memory-info", "llama": None, "memory": None, "windows": []},
]


def run_scenario(sc):
    def lst(key):
        return [gpu(**d) for d in sc.get(key, [])]

    def skipping(key):
        def detector(skip_names=None):
            skip = {n.lower() for n in (skip_names or set())}
            return [g for g in lst(key) if g.name.lower() not in skip]
        return detector

    mem = sc.get("memory", {"total": 64 * 1024**3, "available": 40 * 1024**3})
    patches = {
        "_detect_nvidia": lambda: lst("nvidia"), "_detect_amd_rocm": lambda: lst("amd"),
        "_detect_apple": lambda: lst("apple"), "_detect_windows_gpus": skipping("windows"),
        "_detect_linux_drm_gpus": skipping("linux_drm"), "_detect_linux_other_gpus": skipping("linux_other"),
        "_get_pci_device_ids": lambda: dict(sc.get("pci_ids", {})),
        "_resolve_llama_binary": lambda explicit: "fake-llama" if sc.get("llama") is not None else None,
        "_detect_vulkan_summary": lambda: [tuple(t) for t in sc.get("vulkan_summary", [])],
        "_detect_vulkan_device_order": lambda: list(sc.get("vulkan_order", [])),
        "_detect_cpu_name": lambda: "Test CPU",
        "_run": lambda cmd, timeout=5, env=None: sc.get("llama"),
    }
    saved = {k: getattr(hardware, k) for k in patches}
    saved_psutil = hardware.psutil
    saved_platform = (hardware.platform.system, hardware.platform.release)

    def vm():
        if mem is None:
            raise RuntimeError("no psutil")
        return SimpleNamespace(total=mem["total"], available=mem["available"])

    try:
        for k, v in patches.items():
            setattr(hardware, k, v)
        hardware.psutil = SimpleNamespace(virtual_memory=vm, cpu_count=lambda logical=True: 16 if logical else 8)
        hardware.platform.system = lambda: "TestOS"
        hardware.platform.release = lambda: "1.0"
        info = hardware.detect_system()
        return dataclasses.asdict(info), hardware.format_system(info)
    finally:
        for k, v in saved.items():
            setattr(hardware, k, v)
        hardware.psutil = saved_psutil
        hardware.platform.system, hardware.platform.release = saved_platform


def main():
    filt, maps = filtering_and_mapping()
    scenarios = []
    for sc in SCENARIOS:
        expected, formatted = run_scenario(sc)
        scenarios.append({"input": sc, "expected": expected, "formatted": formatted})
    payload = {"classification": classification(), "matching": matching(), "filter": filt, "mapping": maps,
               "parsers": parsers(), "scenarios": scenarios}
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT}: {len(scenarios)} scenarios")


if __name__ == "__main__":
    main()
