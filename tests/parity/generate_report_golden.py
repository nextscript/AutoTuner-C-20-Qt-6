"""Golden outputs of performance_report.py and the record filter of the
performance analysis dialog (qt_launcher._performance_records_for_model).

Usage (repository root): python tests/parity/generate_report_golden.py
"""

from __future__ import annotations

import copy
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
from python_repo import python_repo  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = python_repo()
OUT = HERE.parent / "fixtures" / "golden" / "report.json"
sys.path.insert(0, str(REPO))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import performance_report as pr  # noqa: E402
import qt_launcher as ql  # noqa: E402
from autotuner_version import VERSION  # noqa: E402

GENERATED = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)


def candidate(cid, label, threads, batch, pp, tg, e2e, *, draft=None, error="", samples=2, **extra):
    settings = {"threads": threads, "batch_threads": threads, "batch": batch, "ubatch": batch // 2}
    if draft is not None:
        settings["draft_n_max"] = draft
    item = {
        "id": cid,
        "label": label,
        "settings": settings,
        "prompt_tps": pp,
        "generation_tps": tg,
        "overall_tps": e2e,
        "inference_s": 2.5,
        "samples": [
            {"prompt_tps": pp - i, "generation_tps": tg + i * 0.5, "elapsed_s": 2.0 + i * 0.25,
             "prompt_tokens": 4096, "generated_tokens": 256}
            for i in range(samples)
        ],
        "error": error,
    }
    item.update(extra)
    return item


def base_record():
    """The fixture of test_performance_report.py."""
    return {
        "schema": 2,
        "model_name": "Unsafe <Model>",
        "model_path": "C:/models/<unsafe>.gguf",
        "model_size": 123,
        "model_mtime_ns": 456,
        "performance_target": "throughput",
        "benchmark_type": "quick",
        "drafter_key": "external:q4",
        "drafter_label": "DFlash2 <Q4>",
        "desired_context": 32768,
        "prompt_context_fraction": 0.125,
        "generated_token_target": 256,
        "elapsed_s": 42.0,
        "runtime_binary": "llama-server",
        "runtime_build": 10590,
        "winner_id": "winner",
        "reason": "measured winner",
        "search_strategy": "full-staged-search",
        "profile_confidence": "validated",
        "quality_frozen": {"cache_k": "q4_0", "cache_v": "q4_0", "ngl": 99},
        "hardware": {
            "os": "Windows 11", "cpu": "Example CPU", "physical_cores": 8, "logical_cores": 16,
            "total_ram_gb": 48.0, "gpus": [{"name": "Example GPU", "vram_mb": 16384}],
        },
        "candidates": [
            {
                "id": "winner", "label": "Winner <fast>",
                "settings": {"threads": 8, "batch_threads": 8, "batch": 1024, "ubatch": 512, "draft_n_max": 7},
                "prompt_tps": 250.0, "generation_tps": 55.0, "overall_tps": 180.0, "inference_s": 2.0,
                "draft_tokens": 100, "draft_tokens_accepted": 73, "draft_acceptance": 0.73,
                "samples": [{"prompt_tps": 248.0, "generation_tps": 54.0, "elapsed_s": 2.1},
                            {"prompt_tps": 252.0, "generation_tps": 56.0, "elapsed_s": 1.9}],
                "error": "",
            },
            {
                "id": "baseline", "label": "Auto baseline",
                "settings": {"threads": 6, "batch_threads": 6, "batch": 512, "ubatch": 256, "draft_n_max": 2},
                "prompt_tps": 180.0, "generation_tps": 40.0, "overall_tps": 130.0, "inference_s": 3.0,
                "draft_tokens": 80, "draft_tokens_accepted": 40, "draft_acceptance": 0.5,
                "samples": [{"prompt_tps": 179.0, "generation_tps": 39.5, "elapsed_s": 3.1},
                            {"prompt_tps": 181.0, "generation_tps": 40.5, "elapsed_s": 2.9}],
                "error": "",
            },
        ],
    }


def public_record():
    """The redaction fixture of test_public_report_redacts_paths_..."""
    record = base_record()
    record["model_name"] += " /root/private/model.gguf"
    record["performance_target"] = "balanced /opt/private/target.txt"
    record["runtime_binary"] = r"C:\\Users\\Example\\llama builds\\llama-server.exe"
    record["runtime_label"] = "HIP /var/private/runtime.txt"
    record["runtime_build"] = "/etc/private/build.txt"
    record["reason"] = r"Selected after L:\\private\\benchmarks\\winner.json"
    record["search_strategy"] = "staged /mnt/private/search.txt"
    record["profile_confidence"] = "validated /run/private/confidence.txt"
    record["drafter_label"] = r"\\server\share\draft.gguf"
    record["quality_frozen"]["cache_k"] = "/usr/local/private/cache.txt"
    record["candidates"][0]["label"] = "file:///Volumes/private/winner.json"
    record["candidates"][0]["settings"]["threads"] = "/dev/private/thread.txt"
    record["candidates"][1]["id"] = "/proc/private/candidate.txt"
    record["candidates"][1]["label"] = ""
    record["candidates"][1]["error"] = r"Failed under /home/example/private/run.log"
    record["hardware"]["os"] = "/boot/private/os.txt"
    record["hardware"]["cpu"] = "/srv/private/cpu.txt"
    record["hardware"]["gpus"][0]["name"] = "/tmp/private/gpu.txt"
    return record


def lane(model, target, backend, *, path=None, drafter="", ctx=16384, fraction=0.03125, cands=None,
         winner="a", hardware=None, **extra):
    record = {
        "model_name": model,
        "model_path": path if path is not None else f"D:\\LLM\\{model}.gguf",
        "model_size": 1000 + len(model),
        "performance_target": target,
        "benchmark_backend": backend,
        "drafter_label": drafter,
        "desired_context": ctx,
        "prompt_context_fraction": fraction,
        "generated_token_target": 256,
        "elapsed_s": 61.25,
        "runtime_binary": "D:\\llama\\b9000\\llama-server.exe",
        "runtime_build": 9000,
        "winner_id": winner,
        "reason": "fastest confirmed",
        "search_strategy": "staged",
        "profile_confidence": "validated",
        "quality_frozen": {"cache_k": "q8_0", "cache_v": "q8_0", "flash_attn": "on", "ngl": 99,
                           "n_cpu_moe": 0, "tensor_split": None, "main_gpu": 0, "rope_scaling": "none",
                           "rope_factor": 1.0, "ignored": "x"},
        "hardware": hardware if hardware is not None else {
            "os": "Windows 10", "cpu": "AMD Ryzen 9 7950X", "physical_cores": 16, "logical_cores": 32,
            "total_ram_gb": 63.65, "gpus": [{"name": "NVIDIA GeForce RTX 5060 Ti", "vram_mb": 16311},
                                            {"name": "AMD Radeon RX 9070 XT", "vram_mb": 16304}],
        },
        "candidates": cands if cands is not None else [
            candidate("a", "Auto baseline", 16, 2048, 1500.5, 60.25, 900.125),
            candidate("b", "threads 8", 8, 1024, 1400.0, 62.5, 880.0),
        ],
    }
    record.update(extra)
    return record


def mixed_dataset():
    many = [candidate(f"c{i:02d}", f"cand {i}", 4 + i, 256 * (1 + i % 4), 100.0 + i * 7.5, 20.0 + i, 50.0 + i * 3,
                      draft=(i % 3) or None, draft_tokens=10 * i, draft_tokens_accepted=7 * i)
            for i in range(15)]
    many.append(candidate("broken", "broken <x>", 2, 64, 0, 0, 0, error="server exited (code 3)\nlog <tail>"))
    many.append("not a dict")
    weird = [
        {"id": "w1", "label": None, "settings": {"threads": None, "batch": True, "ubatch": 1.5,
                                                   "batch_threads": [1, "a"], "draft_n_max": "3",
                                                   "extra": {"k": "it's"}},
         "prompt_tps": "123.456", "generation_tps": "nan", "overall_tps": "1_000.5", "inference_s": "inf",
         "draft_tokens": "40", "draft_tokens_accepted": 55, "draft_acceptance": 0,
         "samples": [{"prompt_tps": "x"}, "bad", {"generation_tps": 3, "elapsed_s": -1}], "error": None},
        {"id": 7, "settings": "nope", "prompt_tps": True, "generation_tps": -5, "overall_tps": 1e-9,
         "samples": [], "error": 0},
        {"label": "no id", "overall_tps": 12, "draft_tokens": 9, "draft_acceptance": "0.5", "error": ""},
    ]
    fast = [
        lane("Qwen3.6-27B-Q4_K_M", "throughput", "cuda", drafter="Qwen3.6 MTP head", ctx=131072,
             cands=many, winner="c14"),
        lane("Qwen3.6-27B-Q4_K_M", "balanced", "vulkan", ctx=65536, winner="b"),
        lane("qwen3.6-27b-q4_k_m", "safe", "rocm", ctx=32768, winner="missing-id"),
        lane("Straße 7B", "low_vram", "hip", ctx=8192, fraction=1 / 3, hardware={
            "os": "Linux", "cpu": "Intel Core i7", "physical_cores": "8", "logical_cores": 16.7,
            "ram_gb": 31.5, "gpus": "none"}),
        lane("STRASSE 7B", "balanced", "cpu", ctx=4096, fraction=0.0000001, hardware={
            "os": "Linux", "cpu": "Intel Core i7", "physical_cores": "8", "logical_cores": 16.7,
            "ram_gb": 31.5, "gpus": "none"}),
        lane("Ärger-Model", "unknown-target", "metal", ctx="2048", fraction="0.5", cands=weird, winner="w1",
             runtime_label="Metal b9001 <arm>", hardware={"os": "macOS", "cpu": "Apple M3 Max",
                                                           "physical_cores": 14, "logical_cores": 14,
                                                           "total_ram_gb": 0, "ram_gb": 64,
                                                           "gpus": [{"name": "Apple M3 Max", "vram_mb": "49152"},
                                                                    "bad", {"vram_mb": None}]}),
        lane("", "throughput", "sycl", path=r"E:\Models\Path Only\Phi-4-mini.Q8_0.gguf", winner="",
             status="failed", error="out of memory", hardware="none"),
        lane("Failing", "balanced", "", cands=[candidate("x", "x", 4, 512, 0, 0, 0, error="boom")], winner="x"),
        lane("NoCands", "safe", "vk", cands="not a list"),
        "not a record",
    ]
    quick = [
        lane("Gemma 4 12B", "throughput", "cuda", ctx=262144, fraction=0.125, drafter="no DRAFTER"),
        lane("Gemma 4 12B", "throughput", "cuda", ctx=262144, fraction=0.125, drafter="Gemma draft 270M",
             cands=[candidate("a", "Auto", 12, 2048, 2000.0, 80.0, 1500.0, draft=4, draft_tokens=200,
                              draft_tokens_accepted=150, draft_acceptance=0.75)]),
    ]
    custom = [
        {"model_name": "Legacy", "performance_target": "balanced", "benchmark_type": "custom",
         "prompt_context_fraction": 0.25, "desired_context": 16384},
        {"model_name": {"weird": "name"}, "model_path": ["list"], "performance_target": 5,
         "desired_context": -10, "elapsed_s": "abc", "candidates": [], "hardware": {"gpus": []}},
    ]
    return {"fast": fast, "quick": quick, "custom": custom, "ignored": [lane("Ignored", "safe", "cuda")]}


def report_cases():
    single = base_record()
    legacy = {"model_name": "Legacy", "performance_target": "balanced", "benchmark_type": "custom",
              "prompt_context_fraction": 0.25, "desired_context": 16384}
    many_lanes = {"fast": [lane("Model A", t, b, ctx=c) for t, b, c in
                           (("safe", "cuda", 8192), ("balanced", "vulkan", 16384), ("throughput", "hip", 32768),
                            ("low_vram", "cpu", 4096))],
                  "quick": [], "custom": []}
    return [
        ("test-record", {"fast": [], "quick": [single], "custom": []}, False),
        ("test-record-public", {"fast": [], "quick": [single], "custom": []}, True),
        ("redaction-public", {"fast": [], "quick": [public_record()], "custom": []}, True),
        ("redaction-local", {"fast": [], "quick": [public_record()], "custom": []}, False),
        ("legacy", {"fast": [], "quick": [], "custom": [legacy]}, False),
        ("empty", {}, False),
        ("empty-public", {"fast": [], "quick": [], "custom": []}, True),
        ("many-lanes", many_lanes, False),
        ("mixed", mixed_dataset(), False),
        ("mixed-public", mixed_dataset(), True),
    ]


REDACT = [
    "C:\\Users\\x\\a.gguf", "c:/models/a b.gguf", "see D:\\x and E:/y", "xC:\\not", "a:b", "1:\\x",
    "\\\\server\\share\\x", "//server/share", "http://host/path", "a//b", "\\\\\\triple",
    "file:///etc/x", "FILE:\\\\x", "profile:/x", "/usr/bin/x", "a/b", "1/2", "x:/y", " /tmp/x <b>", "/",
    "~/x", "//", "text /home/u\nnext /root/z", "größe /ä", "ok", "", "/.hidden", "/-x", "K:/ok",
]

VALIDATE = [
    "<!doctype html><html><body>/root/private/run.log</body></html>",
    "<!doctype html><html><body>/tmp/private/run.log</body></html>",
    "<!doctype html><html><body>/Volumes/private/run.log</body></html>",
    "<!doctype html><html><body>file:///private/run.log</body></html>",
    "<!doctype html><html><body>file:/private/run.log</body></html>",
    "<!doctype html><html><body>\\\\server\\share\\run.log</body></html>",
    "<!doctype html><html><body>//server/share/run.log</body></html>",
    "<!doctype html><html><body>C:\\\\private\\\\run.log</body></html>",
    "<html><body><p>fine</p></body></html>",
    "<html><body><a href=\"/local/x\">x</a></body></html>",
    "<html><body><a href='https://example.com/x'>x</a></body></html>",
    "<html><body><!-- C:\\x --></body></html>",
    "<html><body>a &lt;b&gt; 1/2</body></html>",
    "<html><body>&#47;etc&#47;x</body></html>",
    "<html><body>&sol;etc</body></html>",
    "<html><head><style>a{x:1/2}</style></head><body>ok</body></html>",
    "<html><head><style>/etc/x</style></head></html>",
    "<html><body><SCRIPT>1</SCRIPT></body></html>",
    "<html><body><img alt=/x/y></body></html>",
    "<html><body><img alt=x data-p=\"D:/x\"/></body></html>",
    "<html><body></p>/x</body></html>",
    "<html><body><p>/<b>x</b></p></body></html>",
    "<html><body>x < /y</body></html>",
]


def records_for_model_cases():
    records = {
        "fast": [
            {"model_path": r"C:\Models\Qwen\qwen3.gguf", "model_size": 10, "model_name": "qwen3", "id": 1},
            {"model_path": "c:/models/QWEN/Qwen3.gguf", "model_size": 0, "id": 2},
            {"model_path": r"D:\Other\qwen3.gguf", "model_size": 10, "id": 3},
            {"model_path": r"D:\Other\qwen3.gguf", "model_size": "10", "id": 4},
            {"model_path": r"D:\Other\QWEN3.GGUF", "model_size": 11, "id": 5},
            {"model_path": "", "model_size": 10, "model_name": "QWEN3", "id": 6},
            {"model_path": "  ", "model_size": 10, "model_name": " qwen3 ", "id": 7},
            {"model_size": "x", "model_name": "qwen3", "id": 8},
            {"model_size": 10.9, "model_name": "qwen3", "id": 9},
            {"model_path": None, "model_size": 10, "model_name": "qwen3", "id": 10},
            "bad",
        ],
        "quick": {"not": "a list"},
        "custom": [{"model_path": r"C:\Models\Qwen\.\qwen3.gguf", "id": 11},
                   {"model_path": r"C:\Models\Qwen\sub\..\qwen3.gguf", "id": 12}],
        "other": [{"model_path": r"C:\Models\Qwen\qwen3.gguf", "id": 13}],
    }
    entries = [
        {"path": r"C:\Models\Qwen\qwen3.gguf", "size_bytes": 10, "name": "qwen3"},
        {"path": r"C:\Models\Qwen\qwen3.gguf", "size_bytes": 0, "name": "Qwen3"},
        {"path": r"X:\nowhere\qwen3.gguf", "size_bytes": 10, "name": "qwen3"},
        {"path": r"X:\nowhere\other.gguf", "size_bytes": 11, "name": "other"},
    ]
    cases = []
    for entry in entries:
        ns = SimpleNamespace(path=Path(entry["path"]), size_bytes=entry["size_bytes"], name=entry["name"])
        out = ql._performance_records_for_model(copy.deepcopy(records), ns)
        cases.append({"entry": entry, "out": out})
    return {"records": records, "cases": cases}


def main():
    reports = []
    for name, data, public in report_cases():
        row = {"name": name, "public": public, "records": data}
        try:
            row["html"] = pr.build_performance_report_html(copy.deepcopy(data), generated_at=GENERATED,
                                                           public=public)
        except ValueError as exc:
            row["error"] = str(exc)
        reports.append(row)
        print(f"{name:<22} {'error: ' + row['error'] if 'error' in row else len(row['html'])}")
    other_zone = pr.build_performance_report_html(
        {"quick": [base_record()]}, generated_at=datetime(2026, 1, 2, 5, 4, 5, 999999,
                                                          tzinfo=timezone(timedelta(hours=2))))
    out = {
        "app_version": VERSION,
        "generated_at": GENERATED.isoformat(),
        "reports": reports,
        "other_zone": {"generated_at": "2026-01-02T05:04:05.999999+02:00", "records": {"quick": [base_record()]},
                       "html": other_zone},
        "redact": [{"in": text, "out": pr._redact_local_paths(text)} for text in REDACT],
        "validate": [],
        "records_for_model": records_for_model_cases(),
    }
    for html in VALIDATE:
        try:
            pr.validate_public_report_html(html)
            out["validate"].append({"html": html, "error": None})
        except ValueError as exc:
            out["validate"].append({"html": html, "error": str(exc)})
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
