"""Golden trace of the unmodified app_settings.py.

Runs a scripted sequence of public calls against an isolated data directory
(AUTOTUNER_DATA_DIR + fake HOME with a legacy settings file) and records every
return value plus the complete settings file after each step. test_settings
replays the same script against the C++ port. Paths are written as {ROOT}.

Usage (repository root): python tests/parity/generate_settings_golden.py
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from python_repo import python_repo  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = python_repo()
OUT = HERE.parent / "fixtures" / "golden" / "settings.json"

SETUP = [
    {"dir": "models/a"},
    {"dir": "models/b"},
    {"dir": "fork/llama-b1"},
    {"dir": "containers"},
    {"file": "models/a/Model-Q4_K_M.gguf", "bytes": 1234},
    {"file": "models/b/Other-F16.gguf", "bytes": 77},
    {"json": "data/autotuner_settings.json", "mtime": 1600000000,
     "content": {"mode": "chat", "font_size": 12, "expert_overrides": {"Old": {"mode": "auto", "values": {"x": 1}}},
                 "splitter_states": {"top": "QUJD"}}},
    {"json": "home/autotuner_settings.json", "mtime": 1700000000,
     "content": {"mode": "coding", "base_port": 4321,
                 "expert_overrides": {"Legacy": {"mode": "manual", "values": {"ctx": 4096}}},
                 "gpu_overrides": {"AMD Radeon RX 9070 XT": {"enabled": True, "priority": "3"}}}},
    {"json": "bundles/good.json", "mtime": 1700000100, "content": {
        "format": "autotuner-performance-profiles", "schema": 2, "profile_count": 99,
        "models": [
            {"filename": "Model-Q4_K_M.gguf", "model_size": 1234, "preferred_target": "Throughput",
             "preferred_targets_by_backend": {"ROCm": "safe", "x": "balanced", "cuda": "nope"},
             "modes": {
                 "Balanced": {"snapshot": {"mode": "manual", "values": {"ctx": 2048}, "source": "measured-quick"},
                              "result": {"tokens_per_second": 12.5, "benchmark_type": "standard"}},
                 "throughput": {"profile_bank": {"selected": "custom1", "names": {"custom1": "Fast"},
                                                 "snapshots": {"custom1": {"": {"mode": "auto", "values": {"x": 1}}}}},
                                "result": {"tokens_per_second": 40},
                                "runs": {"Fast": {"tps": 41}, "bogus": {"tps": 1}, "quick": "not-a-dict"},
                                "runs_by_drafter": {"custom": {"": {"tps": 2}, "d.gguf": {"tps": 3}, "bad": 4}}},
                 "bogus": {"snapshot": {"mode": "auto", "values": {}}},
                 "safe": {"result": {"tokens_per_second": 1}},
                 "low_vram": "not-a-dict"}},
            {"filename": "Missing.gguf", "model_size": 999, "model_name": "Missing Model",
             "modes": {"safe": {"snapshot": {"mode": "auto", "values": {"ctx": 1024}}}}},
            {"filename": "Other-F16.gguf", "model_size": 0,
             "modes": {"low_vram": {"snapshot": {"mode": "auto", "values": {"ngl": 10}, "source": "measured-fast"},
                                    "result": {"benchmark_type": "Normal", "tokens_per_second": 3.25}}}},
            {"filename": "../evil.gguf", "model_size": 1, "modes": {"safe": {"snapshot": {"mode": "a", "values": {}}}}},
            {"filename": "X.gguf", "model_size": "abc", "modes": {"safe": {"snapshot": {"mode": "a", "values": {}}}}},
            {"filename": "Model-Q4_K_M.gguf", "model_size": 5,
             "modes": {"safe": {"snapshot": {"mode": "auto", "values": {"ctx": 512}}}}},
            {"filename": "  ", "modes": {}},
            7,
        ]}},
    {"json": "bundles/list.json", "mtime": 1700000100, "content": [1, 2]},
    {"json": "bundles/wrong-format.json", "mtime": 1700000100, "content": {"format": "something-else"}},
    {"json": "bundles/schema.json", "mtime": 1700000100,
     "content": {"format": "autotuner-performance-profiles", "schema": "3"}},
    {"json": "bundles/models.json", "mtime": 1700000100,
     "content": {"format": "autotuner-performance-profiles", "schema": 3, "models": {"a": 1}}},
    {"json": "bundles/empty.json", "mtime": 1700000100,
     "content": {"format": "autotuner-performance-profiles", "schema": True,
                 "models": [{"filename": "Model-Q4_K_M.gguf", "modes": {"safe": {"result": {}}}}]}},
    {"file": "bundles/broken.json", "bytes": 3},
]

M = "{ROOT}/models/a/Model-Q4_K_M.gguf"
M2 = "{ROOT}/models/b/Other-F16.gguf"
SNAP = {"mode": "manual", "values": {"ctx": 8192, "cache_k": "q8_0"}, "source": "user"}
SNAP_M = {"mode": "auto", "values": {"ctx": 4096}, "source": "measured-fast"}
SNAP_PROV = {"mode": "auto", "values": {"ctx": 2048}, "source": "measured-fast", "confidence": "provisional"}
R_QUICK = {"performance_target": "balanced", "benchmark_type": "quick", "model_size": 1234, "tokens_per_second": 20.5,
           "workload_signature": {"runtime_key": "rt-b"}, "winner_settings": {"threads": 8}}
R_FAST = {"benchmark_type": "fast", "model_size": 1234, "tokens_per_second": 9.0, "runtime_key": "rt-a"}
R_DRAFT = {"model_size": 1234, "drafter_key": "ignored.gguf", "tokens_per_second": 33.0, "benchmark_backend": "hip"}
R_BADSIZE = {"model_size": "abc", "tokens_per_second": 1.0}

SCRIPT = [
    ["load_settings"],
    ["get_mode"], ["get_font_size"], ["get_base_port"], ["get_gpu_priorities"], ["get_gpu_priority", "AMD Radeon RX 9070 XT"],
    ["set_models_path", "{ROOT}/models/a"], ["get_models_path"],
    ["set_model_paths", [["{ROOT}/models/a", False], ["{ROOT}/models/b", True], ["{ROOT}/models/a/", True],
                         ["{ROOT}/missing/dir", True]]],
    ["get_model_paths"], ["get_models_path"],
    ["set_fork_path", "{ROOT}/fork/llama-b1"], ["get_fork_path"],
    ["set_fork_container_path", "{ROOT}/containers"], ["get_fork_container_path"], ["clear_fork_container_path"],
    ["get_fork_container_path"], ["clear_fork_container_path"],
    ["set_llama_build_paths", [["{ROOT}/fork", True], ["{ROOT}/fork/../fork", False]]], ["get_llama_build_paths"],
    ["set_model_override", "Model", "vision", True], ["set_model_override", "Model", "bogus", True],
    ["set_model_override", "Model", "draft", False], ["get_model_overrides", "Model"], ["clear_model_overrides", "Model"],
    ["get_model_overrides", "Model"], ["clear_model_overrides", ""],
    ["set_model_favorite", M, True], ["set_model_favorite", M2, True], ["get_favorite_models"],
    ["set_model_favorite", M2, False], ["get_favorite_models"],
    ["favorite_model_key", M], ["portable_model_key", M], ["portable_model_key", "{ROOT}/nope/X.GGUF"],
    ["normalise_performance_backend", "ROCm"], ["normalise_performance_backend", "cuda12"],
    ["normalise_performance_backend", "nonsense"], ["performance_backend_label", "vk"],
    ["performance_profile_slot", "nvidia"], ["performance_profile_slot", ""], ["performance_profile_backend", "Perform:HIP"],
    ["is_perform_profile_slot", "perform"], ["is_perform_profile_slot", "custom1"],
    ["setting_profile_label", "perform:cuda"], ["setting_profile_label", "perform"], ["setting_profile_label", "custom2"],
    ["_backend_drafter_profile_key", "", "cuda", "rt-1"], ["_backend_drafter_profile_key", "x.gguf", "", ""],
    ["_split_backend_drafter_profile_key", "<backend:cuda;runtime:abc>|draft.gguf"],
    ["_split_backend_drafter_profile_key", "<backend:zzz>|d"], ["_benchmark_storage_runtime_key", "<backend:cuda;runtime:abc>|d"],
    ["_normalise_benchmark_type", "Standard"], ["_benchmark_storage_keys", "normal"],
    ["get_expert_override", "Legacy"], ["get_expert_override", "Old"],
    ["set_expert_override", "Model", SNAP], ["set_expert_override", "Model", SNAP, M],
    ["set_expert_override", "Model", SNAP, M, "balanced"], ["set_expert_override", "Named", SNAP, None, "safe"],
    ["set_expert_override", "Model", {"values": {}}, M],
    ["get_expert_override", "Model"], ["get_expert_override", "Model", M], ["get_expert_override", "Model", M, "balanced"],
    ["get_expert_override", "Model", M, "throughput"], ["get_expert_override", "Named", None, "safe"],
    ["clear_expert_override", "Model", M, "balanced"], ["get_expert_override", "Model", M, "balanced"],
    ["clear_expert_override", "Model", M], ["get_expert_override", "Model", M],
    ["set_expert_override", "Model", SNAP_M, M2, "throughput"],
    ["get_setting_profile_bank", "Model", M2, "throughput"],
    ["get_setting_profile_bank", "Model", M, "safe"],
    ["get_selected_setting_profile", "Model", M2, "throughput"],
    ["set_setting_profile_snapshot", "Model", M, "safe", "custom2", SNAP, "<none>", True, ""],
    ["get_selected_setting_profile", "Model", M, "safe"],
    ["set_setting_profile_snapshot", "Model", M, "safe", "perform:cuda", SNAP_M, "<embedded-mtp>", True, ""],
    ["get_selected_setting_profile", "Model", M, "safe", "<embedded-mtp>", "cuda"],
    ["get_selected_setting_profile", "Model", M, "safe", "<embedded-mtp>", "vulkan"],
    ["has_setting_profile_snapshot", "Model", M, "safe", "custom2"],
    ["get_setting_profile_snapshot", "Model", M, "safe", "perform:cuda", "<embedded-mtp>"],
    ["set_selected_setting_profile", "Model", M, "safe", "perform:vulkan"],
    ["set_selected_setting_profile", "Model", M, "safe", "custom2", "<none>", "cuda"],
    ["set_selected_setting_profile", "Model", M, "safe", "custom2"],
    ["rename_custom_setting_profile", "Model", M, "safe", "custom2", "  My   fast\tprofile  "],
    ["rename_custom_setting_profile", "Model", M, "safe", "custom2", "   "],
    ["clear_custom_setting_profile", "Model", M, "safe", "custom2"],
    ["get_setting_profile_bank", "Model", M, "safe"],
    ["get_setting_profile_bank", "Model", M, "bogus"],
    ["set_model_performance_target", M, "balanced"], ["get_model_performance_target", M],
    ["set_model_performance_target", M, "throughput", "CUDA"], ["get_model_performance_target", M, "cuda"],
    ["get_model_performance_target", M, "vulkan"], ["set_model_performance_target", M, "safe"],
    ["get_model_performance_target", M, "cuda"], ["set_model_performance_target", M, "bogus"],
    ["set_performance_target", "Throughput"], ["get_performance_target"], ["set_performance_target", "nope"],
    ["set_mode", "CODING"], ["get_mode"], ["set_mode", ""], ["get_mode"],
    ["set_model_view_mode", "tree"], ["get_model_view_mode"], ["set_model_view_mode", "grid"],
    ["set_model_tree_collapsed_paths", ["folder:b", "favorites", "Folder:A", "folder:", "x"]],
    ["get_model_tree_collapsed_paths"],
    ["set_window_geometry", "AAAA"], ["get_window_geometry"], ["set_window_state", "not base64!"], ["get_window_state"],
    ["set_splitter_state", "main", "QUJDRA=="], ["get_splitter_state", "main"], ["get_splitter_state", "top"],
    ["get_splitter_state", "missing"],
    ["set_mmproj_selection", "Model", "mmproj-f32.gguf"], ["get_mmproj_selection", "Model"],
    ["set_mmproj_selection", "Model", ""], ["get_mmproj_selection", "Model"],
    ["set_draft_selection", "Model", "<embedded-mtp>"], ["get_draft_selection", "Model"],
    ["get_ple_selection", "Model"], ["set_ple_selection", "Model", "x-engram-Q8_0.gguf"],
    ["get_ple_selection", "Model"], ["set_ple_selection", "Model", "<builtin>"], ["get_ple_selection", "Model"],
    ["get_lora_selection", "Model"],
    ["set_lora_selection", "Model", [{"path": "/l/a.gguf", "scale": 0.123456}, "/l/b.gguf",
                                     {"path": "/l/a.gguf", "scale": 2}, {"path": "  "}, 5,
                                     {"path": "/l/c.gguf", "scale": 99, "enabled": False},
                                     {"path": "/l/d.gguf", "scale": "x"}], True],
    ["get_lora_selection", "Model"], ["set_lora_selection", "Other", [], True], ["get_lora_selection", "Other"],
    ["set_lora_selection", "Other", [], False], ["get_lora_selection", "Other"],
    ["set_reasoning_effort", "Model", "HIGH"], ["get_reasoning_effort", "Model"],
    ["set_reasoning_effort", "Model", "xhigh"], ["get_reasoning_effort", "Model"],
    ["set_reasoning_effort", "Model", "MAX"], ["get_reasoning_effort", "Model"],
    ["set_reasoning_effort", "Model", "ultra"], ["set_reasoning_effort", "Model", ""], ["get_reasoning_effort", "Model"],
    ["set_base_port", 99999], ["get_base_port"], ["set_port_offset", -5], ["get_port_offset"],
    ["set_prompt_cache_ram_mib", -7], ["get_prompt_cache_ram_mib"],
    ["set_turbo_kv_warning_suppressed", True], ["get_turbo_kv_warning_suppressed"],
    ["set_font_size", 30], ["get_font_size"],
    ["get_theme_id"], ["set_theme_id", "user:mine"], ["get_theme_id"],
    ["get_language_id"], ["set_language_id", "builtin:de-DE"], ["get_language_id"],
    ["get_minimize_on_close"], ["get_start_minimized_at_login"], ["start_minimized_at_login_is_explicit"],
    ["set_minimize_on_close", True], ["get_start_minimized_at_login"], ["set_start_minimized_at_login", False],
    ["get_start_minimized_at_login"], ["set_debug_mode", True], ["get_debug_mode"],
    ["get_control_api_enabled"], ["set_control_api_enabled", True], ["get_control_api_enabled"],
    ["get_control_api_port"], ["set_control_api_port", 80], ["set_control_api_port", 2345], ["get_control_api_port"],
    ["set_control_api_config", False, 5000, "short"], ["set_control_api_config", True, 5001, "0123456789abcdef"],
    ["get_control_api_token"], ["set_control_api_token", "tiny"], ["control_api_token_is_overridden"],
    ["regenerate_control_api_token"], ["ensure_control_api_token"],
    ["set_gpu_priority", "AMD Radeon RX 9070 XT", 0], ["set_gpu_priority", "New GPU", 5], ["get_gpu_priorities"],
    ["set_forced_gpu", "  R9700 "], ["get_forced_gpu"], ["set_forced_gpu", ""], ["get_forced_gpu"],
    ["export_performance_profiles", "{ROOT}/out/sub/first.json"],
    ["import_performance_profiles", "{ROOT}/bundles/none.json", []],
    ["import_performance_profiles", "{ROOT}/bundles/broken.json", []],
    ["import_performance_profiles", "{ROOT}/bundles/list.json", []],
    ["import_performance_profiles", "{ROOT}/bundles/wrong-format.json", []],
    ["import_performance_profiles", "{ROOT}/bundles/schema.json", []],
    ["import_performance_profiles", "{ROOT}/bundles/models.json", []],
    ["import_performance_profiles", "{ROOT}/bundles/empty.json", [M]],
    ["import_performance_profiles", "{ROOT}/bundles/good.json", [M, M2]],
    ["get_expert_override", "Model", M, "balanced"],
    ["get_setting_profile_bank", "Model", M, "throughput"],
    ["export_performance_profiles", "{ROOT}/out/second"],
    ["save_performance_tuning_result", "Model", M, R_QUICK, SNAP_M, None, None, None, "CUDA"],
    ["save_performance_tuning_result", "Model", M, R_FAST, SNAP, "balanced", "fast", None, "cuda"],
    ["save_performance_tuning_result", "Model", M, R_FAST, SNAP_PROV, "low_vram", "fast", None, None],
    ["save_performance_tuning_result", "Model", M, R_DRAFT, SNAP_M, "throughput", "custom", "<embedded-mtp>", "vulkan"],
    ["save_performance_tuning_result", "Model", M, {"tokens_per_second": 1}, SNAP, None, None, None, None],
    ["save_performance_tuning_result", "Model", M, R_QUICK, {"values": {}}, "safe", None, None, None],
    ["save_performance_tuning_result", "", M, R_QUICK, SNAP, "safe", None, None, None],
    ["save_performance_tuning_result", "Model", M, R_BADSIZE, SNAP, "safe", None, None, None],
    ["save_performance_failure_result", M2, {"model_size": 77, "error": "boom", "runtime_key": "rt-x"}, "Safe", "standard", "<none>", "rocm"],
    ["save_performance_failure_result", M2, {"error": "x"}, "bogus", "custom", "<none>", None],
    ["get_performance_tuning_result", M, "balanced"],
    ["get_performance_tuning_result", M, "balanced", "quick"],
    ["get_performance_tuning_result", M, "balanced", "standard"],
    ["get_performance_tuning_result", M, "balanced", "fast"],
    ["get_performance_tuning_result", M, "balanced", "quick", "<none>", "cuda"],
    ["get_performance_tuning_result", M, "balanced", "quick", "<none>", "vulkan"],
    ["get_performance_tuning_result", M, "balanced", "quick", "<default>", None],
    ["get_performance_tuning_result", M, "throughput", "custom", "<embedded-mtp>", None],
    ["get_performance_tuning_result", M, "throughput", "custom", "<embedded-mtp>", "vk"],
    ["get_performance_tuning_result", M, "throughput", "custom", "other.gguf", None],
    ["get_performance_tuning_result", M2, "safe", "custom", "<none>", "hip"],
    ["get_performance_tuning_result", M, None],
    ["get_performance_tuning_result", M, "low_vram", "fast"],
    ["get_selected_setting_profile", "Model", M, "balanced", "<none>", "cuda"],
    ["list_performance_run_results"],
    ["export_performance_profiles", "{ROOT}/out/third.json"],
    ["clear_performance_campaign_data", [[M, 1234, "Model"]], ["balanced", "Throughput", "bogus"]],
    ["clear_performance_campaign_data", [], ["balanced"]],
    ["clear_performance_campaign_data", [[M, 1234, "Model"]], ["nope"]],
    ["list_performance_run_results"],
    ["get_performance_tuning_result", M, "balanced"],
    ["get_setting_profile_bank", "Model", M, "balanced"],
    ["load_settings"],
]

TOKEN_FUNCS = {"regenerate_control_api_token", "ensure_control_api_token"}


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        for step in SETUP:
            if "dir" in step:
                (root / step["dir"]).mkdir(parents=True, exist_ok=True)
            elif "file" in step:
                (root / step["file"]).parent.mkdir(parents=True, exist_ok=True)
                (root / step["file"]).write_bytes(b"\0" * step["bytes"])
            else:
                p = root / step["json"]
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps(step["content"], indent=2), encoding="utf-8")
                os.utime(p, (step["mtime"], step["mtime"]))
        os.environ["AUTOTUNER_DATA_DIR"] = str(root / "data")
        os.environ["AUTOTUNER_MIGRATE_LEGACY"] = "1"
        os.environ["USERPROFILE"] = str(root / "home")
        os.environ["HOME"] = str(root / "home")
        for k in ("AUTOTUNER_CONTROL_API_ENABLED", "AUTOTUNER_CONTROL_API_PORT", "AUTOTUNER_CONTROL_API_KEY"):
            os.environ.pop(k, None)
        sys.path.insert(0, str(REPO))
        import app_settings  # noqa: E402  (after env setup)

        variants = {str(root), str(root).lower(), str(root).replace("\\", "/"), str(root).replace("\\", "/").lower()}

        def norm(value):
            if isinstance(value, str):
                for v in sorted(variants, key=len, reverse=True):
                    if v in value:
                        value = value.replace(v, "{ROOT}")
                return value.replace("{ROOT}\\", "{ROOT}/").replace("\\", "/") if "{ROOT}" in value else value
            if isinstance(value, dict):
                return {norm(k): norm(v) for k, v in value.items()}
            if isinstance(value, (list, tuple)):
                return [norm(v) for v in value]
            if isinstance(value, set):
                return sorted(norm(v) for v in value)
            if isinstance(value, Path):
                return norm(str(value))
            return value

        def arg(value):
            if isinstance(value, str):
                return value.replace("{ROOT}", str(root))
            if isinstance(value, list):
                return [arg(v) for v in value]
            if isinstance(value, dict):
                return {k: arg(v) for k, v in value.items()}
            return value

        def profile_result(result):
            # (ok, message, count); OS/JSON exception texts are platform
            # specific, so only their fixed prefix is compared.
            ok, message, count = result
            for prefix in ("Could not read profile bundle:", "Could not export profiles:"):
                if message.startswith(prefix):
                    message = prefix
            return [ok, message, count]

        def canonical(value):
            # Python fills export "modes" from sets, so key order is not
            # stable between runs; compare bundles with sorted keys.
            return json.loads(json.dumps(value, sort_keys=True))

        settings_path = root / "data" / "autotuner_settings.json"
        trace = []
        for step in SCRIPT:
            fn, *raw_args = step
            args = [arg(a) for a in raw_args]
            if fn in ("set_model_paths", "set_llama_build_paths"):
                args = [[(Path(p), e) for p, e in args[0]]]
            if fn == "set_model_tree_collapsed_paths":
                args = [set(args[0])]
            if fn in ("set_models_path", "set_fork_path", "set_fork_container_path",
                      "set_model_favorite", "favorite_model_key", "portable_model_key", "get_model_performance_target",
                      "set_model_performance_target"):
                args[0] = Path(args[0])
            if fn.endswith("_expert_override") and len(args) >= 2:
                idx = 2 if fn == "set_expert_override" else 1
                if len(args) > idx and args[idx] is not None:
                    args[idx] = Path(args[idx])
            if fn in ("get_performance_tuning_result", "save_performance_failure_result"):
                args[0] = Path(args[0])
            if fn == "save_performance_tuning_result":
                args[1] = Path(args[1])
            if fn == "clear_performance_campaign_data":
                args = [[(Path(p), size, name) for p, size, name in args[0]], args[1]]
            if fn == "export_performance_profiles":
                args[0] = Path(args[0])
            if fn == "import_performance_profiles":
                args = [Path(args[0]), [Path(p) for p in args[1]]]
            if "setting_profile" in fn and len(args) >= 2:
                args[1] = Path(args[1])
            kwargs = {}
            if fn == "set_setting_profile_snapshot":
                kwargs = {"select": args[6], "selection_backend": args[7] or None}
                args = args[:6]
            try:
                if fn == "set_lora_selection":
                    args, kwargs = args[:2], {"init_without_apply": args[2]}
                result = getattr(app_settings, fn)(*args, **kwargs)
                if fn in TOKEN_FUNCS:
                    result = {"len": len(result)}
                if fn.endswith("_performance_profiles"):
                    result = profile_result(result)
                entry = {"result": norm(result)}
                if fn == "export_performance_profiles" and result[0]:
                    exported = Path(args[0])
                    if not exported.suffix:
                        exported = exported.with_suffix(".json")
                    if not exported.exists():
                        exported = Path(args[0])
                    entry["bundle"] = canonical(norm(json.loads(exported.read_text(encoding="utf-8"))))
                if isinstance(entry["result"], dict) and len(str(entry["result"].get("control_api_token", ""))) == 43:
                    entry["result"]["control_api_token"] = "<random:43>"
            except Exception as exc:  # noqa: BLE001 - recorded for parity
                entry = {"raises": type(exc).__name__}
            content = None
            if settings_path.exists():
                content = norm(json.loads(settings_path.read_text(encoding="utf-8")))
                if isinstance(content.get("control_api_token"), str) and len(content["control_api_token"]) == 43:
                    content["control_api_token"] = "<random:43>"
            entry["file"] = content
            entry["call"] = step
            trace.append(entry)
        migrations = sorted(p.name.split("-")[0] for p in (root / "data" / "migrations").glob("*.json"))
        state = json.loads((root / "data" / ".migration-state.json").read_text(encoding="utf-8"))
        state["sources"] = {norm(k): "<sha256>" for k in state.get("sources", {})}
    OUT.write_text(json.dumps({"setup": SETUP, "trace": trace, "migration_backups": migrations,
                               "migration_state": state,
                               "layout_sample": json.dumps(trace[-1]["file"], indent=2, ensure_ascii=False)},
                              ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT}: {len(trace)} steps")


if __name__ == "__main__":
    main()
