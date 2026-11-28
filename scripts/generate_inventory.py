"""Generate the machine-checked parts of the port inventory.

Development-time tool (the native product never runs Python). It parses every
Python module of the original project with ``ast`` and writes:

* docs/inventory/FUNCTIONS.md - every top-level function/class/method with its
  source line and the native port status from PORTED below.
* docs/inventory/UI_STRINGS.md - every user-visible widget/action label found in
  qt_launcher.py and the other Qt modules (QPushButton, QAction, QCheckBox,
  QLabel, setWindowTitle, addTab, QMenu, QGroupBox, setToolTip...).

Usage: python scripts/generate_inventory.py [PYTHON_REPO]
  PYTHON_REPO: checkout of the Python project (default: ../Auto-Tuner,
  or the environment variable AUTOTUNER_PYTHON_REPO).
"""

from __future__ import annotations

import ast
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

NATIVE = Path(__file__).resolve().parent.parent
REPO = Path(sys.argv[1] if len(sys.argv) > 1 else
            os.environ.get("AUTOTUNER_PYTHON_REPO") or NATIVE.parent / "Auto-Tuner").resolve()
OUT = NATIVE / "docs" / "inventory"

# Python symbol -> native implementation. Only entries that are implemented
# AND covered by a test may be listed here.
UNTESTED = "UNTESTED: "

PORTED = {
    "scanner": {
        "_read_value": "gguf/GgufReader.cpp readValue",
        "_read_lazy_tensor_span_bytes": "gguf::readLazyTensorSpanBytes",
        "_moe_expert_spans": "gguf::moeExpertSpans",
        "_read_gguf_metadata_uncached": "gguf::readGgufMetadataUncached",
        "_metadata_cache_path": "MetadataCache::cachePath",
        "_metadata_cache_key": "MetadataCache::cacheKey",
        "_load_metadata_cache": "MetadataCache::load",
        "read_gguf_metadata": "MetadataCache::read",
        "_metadata_worker_count": "MetadataCache::workerCount",
        "_read_metadata_many": "MetadataCache::readMany",
        "read_gguf_metadata_many": "MetadataCache::readMany",
        "flush_gguf_metadata_cache": "MetadataCache::flush",
        "metadata_cache_stats": "MetadataCache::stats",
        "_reset_metadata_cache_for_tests": "MetadataCache::resetForTests",
        "metadata_is_standalone_drafter": "gguf::isStandaloneDrafter",
        "metadata_is_mtp_only_head": "gguf::isMtpOnlyHead",
        "metadata_is_drafter_file": "gguf::isDrafterFile",
        "metadata_has_embedded_mtp": "gguf::hasEmbeddedMtp",
        "metadata_layer_count": "gguf::layerCount",
        "metadata_native_context": "gguf::nativeContext",
        "metadata_sampling": "gguf::sampling",
        "metadata_supports_rope_scale": "gguf::supportsRopeScale",
        "metadata_is_hybrid_architecture": "gguf::isHybridArchitecture",
        "metadata_is_diffusion_architecture": "gguf::isDiffusionArchitecture",
        "metadata_attention_layer_count": "gguf::attentionLayerCount",
        "metadata_supports_thinking": "gguf::supportsThinking",
        "metadata_supports_tool_use": "gguf::supportsToolUse",
        "_coerce_positive_int": "ModelScanner.cpp (inline)",
        "_split_gguf_key": "naming::splitGgufKey",
        "ModelEntry": "gguf::ModelEntry (all properties)",
        "_strip_quant": "naming::stripQuant",
        "_canonical_sep": "naming::canonicalSep",
        "_normalize_model": "naming::normalizeModel",
        "_is_mmproj_filename": "naming::isMmprojFilename",
        "_normalize_mmproj": "naming::normalizeMmproj",
        "_find_mmproj": "naming::findMmproj",
        "_mmproj_precision_score": "naming::mmprojPrecisionScore",
        "_find_mmproj_candidates": "naming::findMmprojCandidates",
        "_strip_quant_keep_variant": "naming::stripQuantKeepVariant",
        "_draft_match_base": "naming::draftMatchBase",
        "_size_labels": "naming::sizeLabels",
        "_size_labels_conflict": "naming::sizeLabelsConflict",
        "_common_prefix_len": "ModelScanner.cpp commonPrefixLen",
        "_is_draft_filename": "naming::isDraftFilename",
        "_find_draft": "naming::findDraft",
        "is_mmproj_compatible": "naming::isMmprojCompatible",
        "is_draft_compatible": "naming::isDraftCompatible",
        "scan_models": "gguf::scanModels",
        "group_entries": "gguf::groupEntries",
    },
    "settings_loader": {
        "ModelProfile": "profiles::ModelProfile",
        "_validate_ngram_method": "ModelProfile.cpp validateNgramMethod",
        "load_profiles": "profiles::loadProfiles",
        "match_profile": "profiles::matchProfile",
    },
    "localization": {
        "setting_tooltip_html": "l10n::settingTooltipHtml",
        "_tooltip_html_to_text": "LanguagePack.cpp tooltipHtmlToText",
        "LanguagePackError": "l10n::LanguagePackError",
        "LanguagePack": "l10n::LanguagePack",
        "_read_language_pack": "l10n::readLanguagePack",
        "LanguageManager.reload": "LanguageCatalog::reload",
        "LanguageManager.available": "LanguageCatalog::available",
        "LanguageManager.current": "LanguageCatalog::current",
        "LanguageManager.select": "LanguageCatalog::select",
        "LanguageManager.translate": "LanguageCatalog::translate",
        "LanguageManager.translate_text": "LanguageCatalog::translateText",
        "LanguageManager._translate_line": "LanguageCatalog::translateLine",
        "LanguageManager.translate_tooltip": "LanguageCatalog::translateTooltip",
        "LanguageManager.profile_notes": "LanguageCatalog::profileNotes",
        "LanguageManager.import_pack": "LanguageCatalog::importPack",
        "LanguageManager.ensure_custom_template": "LanguageCatalog::ensureCustomTemplate",
    },
    "theme_manager": {
        "ThemeLoadError": "themes::ThemeLoadError",
        "ThemeDefinition": "themes::ThemeDefinition",
        "emergency_system_theme": "themes::emergencySystemTheme",
        "_json_object": "Theme.cpp parseStrict",
        "parse_theme": "themes::parseTheme",
        "theme_to_json": "themes::themeToJson",
        "ThemeManager._discover": "ThemeCatalog::discover",
        "ThemeManager.reload": "ThemeCatalog::reload",
        "ThemeManager.available": "ThemeCatalog::available",
        "ThemeManager.get": "ThemeCatalog::get",
        "ThemeManager.is_valid_builtin_set": "ThemeCatalog::isValidBuiltinSet",
        "ThemeManager.stylesheet": "themes::themeStylesheet",
        "ThemeManager.save_user_theme": "ThemeCatalog::saveUserTheme",
    },
    "server_process": {
        "ServerProcess": "llama::ServerProcess",
        "ServerProcess._reader": "ServerProcess::readOutput",
        "ServerProcess.start": "ServerProcess::start",
        "ServerProcess.stop": "ServerProcess::stop / stopAndWait",
        "ServerProcess.wait": "QProcess::finished signal",
        "ServerProcess.get_logs": "ServerProcess::takeLogs",
    },
    "launcher": {
        "_spawn": "ServerProcess::start",
        "_terminate": "ServerProcess::sendGracefulSignal",
        "_force_kill": "ServerProcess::forceKill",
        "_quote": "ServerProcess::displayCommand",
    },
    "tuner": {
        # stage 4a: CLI-compat helpers + launch preflight (test_preflight)
        "_qwen4exp_ubatch_for_target": "tuning::qwen4expUbatchForTarget",
        "qwen4exp_compute_buffers_gb": "tuning::qwen4expComputeBuffersGb",
        "_expand_supported_flag_aliases": "tuning::expandSupportedFlagAliases",
        "_flag_name": "tuning::flagName",
        "_filter_command_for_supported_flags": "tuning::filterCommandForSupportedFlags",
        "_resolve_probe_binary": "tuning::probeSupportedFlags (binary resolution)",
        "_probe_supported_flags_cached": "tuning::probeSupportedFlags (cache)",
        "_probe_supported_flags": "tuning::probeSupportedFlags",
        "_runtime_markers_present_cached": "tuning::runtimeHasRequiredMarkers (cache)",
        "_runtime_has_required_markers": "tuning::runtimeHasRequiredMarkers",
        "check_profile_build": "tuning::checkProfileBuild",
        "_model_runtime_block_reason": "tuning::modelRuntimeBlockReason",
        "_nemotron_latent_mtp_block_reason": "Preflight.cpp nemotronLatentMtpBlockReason",
        "qwen4exp_mtp_draft_unusable": "tuning::qwen4expMtpDraftUnusable",
        "_qwen4exp_mtp_block_reason": "Preflight.cpp qwen4expMtpBlockReason",
        "_prism_fork_tensor_types": "Preflight.cpp prismForkTensorTypes",
        "_prism_hadamard_block_reason": "Preflight.cpp prismHadamardBlockReason",
        "_rocmfpx_fork_types": "Preflight.cpp rocmfpxBlockReason (type table)",
        "_rocmfpx_block_reason": "Preflight.cpp rocmfpxBlockReason",
        "_escha_codec_version": "Preflight.cpp eschaCodecVersion",
        "is_escha_model": "tuning::isEschaModel",
        "runtime_has_escha_loader": "RuntimeProbe::hasMarkers(kEschaMarker)",
        "_escha_block_reason": "Preflight.cpp eschaBlockReason",
        "_escha_runtime_missing_root_tensors": "Preflight.cpp eschaRuntimeMissingRootTensors",
        "kolibri_mainline_overrides": "tuning::kolibriMainlineOverrides",
        "_mmproj_projector_type": "Preflight.cpp mmprojProjectorType",
        "_metadata_build_floor_reason": "Preflight.cpp metadataBuildFloorReason",
        "_clef_image_note": "Preflight.cpp clefImageNote",
        "_ling3_vl_mrope_block_reason": "Preflight.cpp ling3VlMropeBlockReason",
        "check_model_build": "tuning::checkModelBuild",
        "_profile_draft_p_min": "tuning::profileDraftPMin",
        "resolve_draft_n_max": "tuning::resolveDraftNMax",
        "_entry_root_tensors": "Preflight.cpp entryRootTensors",
        "_is_mtp_style_sidecar": "Preflight.cpp isMtpStyleSidecar",
        "mtp_sidecar_missing_root_tensors": "tuning::mtpSidecarMissingRootTensors",
        "is_gemma_backbone_dflash": "tuning::isGemmaBackboneDflash",
        "is_mimo2_mtp_sidecar": "tuning::isMimo2MtpSidecar",
        "is_qwen4exp_mtp_sidecar": "tuning::isQwen4expMtpSidecar",
        "check_draft_model_build": "tuning::checkDraftModelBuild",
        "_metadata_arch_value": "tuning::metadataArchValue",
        "_metadata_arch_int": "tuning::metadataArchInt",
        # stage 4b: per-binary command adaptation (test_adapt)
        "_memlock_limit_gb": "tuning::memlockLimitGb",
        "_normalize_legacy_load_flags": "tuning::normalizeLegacyLoadFlags",
        "_adapt_load_mode_for_binary": "tuning::adaptLoadModeForBinary",
        "_adapt_lazy_mode_for_binary": "tuning::adaptLazyModeForBinary",
        "_adapt_spec_types_for_binary": "tuning::adaptSpecTypesForBinary",
        "_adapt_nextn_regression_for_binary": "tuning::adaptNextnRegressionForBinary",
        "prepare_command_for_binary": "tuning::prepareCommandForBinary",
        "gemma_draft_needs_ik_fork": "tuning::gemmaDraftNeedsIkFork",
        "match_gpu_by_token": "tuning::matchGpuByToken",
        "extract_params_billion": "tuning::extractParamsBillion",
        "kv_per_token_mb_f16": "tuning::kvPerTokenMbF16",
        # stage 4c: KV / recurrent / MoE sizing (test_kv)
        "_kv_per_token_for_interleaved_attention": "tuning::kvPerTokenForInterleavedAttention",
        "_kv_per_token_total_mb_from_metadata": "tuning::kvPerTokenTotalMbFromMetadata",
        "_metadata_is_mla": "tuning::metadataIsMla",
        "kv_per_token_parts_mb_from_metadata": "tuning::kvPerTokenPartsMbFromMetadata",
        "kv_per_token_mb_from_metadata": "tuning::kvPerTokenMbFromMetadata",
        "recurrent_state_gb_from_metadata": "tuning::recurrentStateGbFromMetadata",
        "_resolve_kv_per_token_mb": "tuning::resolveKvPerTokenMb",
        "_resolve_kv_per_token_parts_mb": "tuning::resolveKvPerTokenPartsMb",
        "kv_quant_factor": "tuning::kvQuantFactor",
        "_moe_expert_count": "tuning::moeExpertCount",
        # stage 4d: placement layer (test_placement)
        "TunedConfig": "tuning::TunedConfig",
        "_decide_offload": "tuning::decideOffload",
        "_decide_moe_offload": "tuning::decideMoeOffload",
        "_gpu_usable_cap_gb": "tuning::gpuUsableCapGb",
        "_visibility_env_for_gpus": "tuning::visibilityEnvForGpus",
        "_split_layers_by_bytes": "tuning::splitLayersByBytes",
        "_turbo_quant_for": "tuning::turboQuantFor",
        "_auto_kv_requires_f16": "tuning::autoKvRequiresF16",
        "_pick_kv_quant": "tuning::pickKvQuant",
        "_kv_headroom_reserve": "tuning::kvHeadroomReserve",
        "_usable_kv_budget_after_headroom": "tuning::usableKvBudgetAfterHeadroom",
        "effective_load_mode": "tuning::effectiveLoadMode",
        "_mlock_unsafe_with_gpu": "tuning::mlockUnsafeWithGpu",
        "veto_unsafe_mlock": "tuning::vetoUnsafeMlock",
        # stage 4e: the tuning engine core (test_compute, 1609 cases + real data)
        "_compute_config": "tuning::computeConfigCore",
        "_noncausal_vision_token_budget_cached": "tuning::noncausalVisionTokenBudget",
        "noncausal_vision_token_budget": "tuning::noncausalVisionTokenBudget",
        # stage 4f: compute_config wrapper, compute buffers (test_compute "full" cases)
        "compute_config": "tuning::computeConfig",
        "compute_buffer_estimate_gb": "tuning::computeBufferEstimateGb",
        "_split_device_count": "tuning::splitDeviceCount",
        "_finalize_runtime_buffers": "tuning::finalizeRuntimeBuffers",
        # stage 4g: command builders (test_command)
        "build_command": "tuning::buildCommand",
        "build_diffusion_command": "tuning::buildDiffusionCommand",
        "build_diffusion_server_command": "tuning::buildDiffusionServerCommand",
        "_diffusion_algorithm_value": "tuning::diffusionAlgorithmValue",
        "_has_integrated_mtp": "gguf::ModelEntry::hasEmbeddedMtp",
        "decision_model_type": "tuning::decisionModelType",
        "single_batch_prompt_tokens": "tuning::singleBatchPromptTokens",
        "_parse_llama_build_number": "llama::parseBuildNumber",
        "_parse_llama_commit": "llama::parseCommit",
        "_probe_version_output_cached": "llama::probeVersionOutput",
        "_probe_build_number_cached": "llama::probeBuildNumber",
        "_probe_binary_version_output": "llama::probeVersionOutput",
        "_probe_binary_build_number": "llama::probeBuildNumber",
        "probe_binary_build_number": "llama::probeBuildNumber",
        "probe_binary_build_info": "llama::probeBuildInfo",
    },
    "hardware": {
        "_run": "llama::runProbe",
        "_LlamaDeviceRecord": "llama::DeviceRecord",
        "_probe_llama_devices": "llama::probeDevices / parseDeviceList",
        "_get_vram_from_registry": "hardware::windowsRegistryVram",
        "_get_gpu_vram_used_via_wmi": "hardware::windowsWmiUsedMap (D-HW-1)",
        "_get_gpu_vram_free_via_wmi": "hardware::windowsWmiFreeMap (D-HW-1)",
        "_get_gpu_vram_via_dxgi_powershell": "hardware::windowsDxgiUsedMap (native WMI, no PowerShell)",
        "GPUInfo": "hardware::GpuInfo (all properties)",
        "SystemInfo": "hardware::SystemInfo (all properties)",
        "_read_int_file": UNTESTED + "HostProbes.cpp readIntFile",
        "_clean_lspci_label": "hardware::cleanLspciLabel",
        "_shorten_gpu_display_name": "hardware::shortenGpuDisplayName",
        "_parse_lspci_mm_line": "hardware::parseLspciMmLine",
        "_linux_lspci_gpu_map": "hardware::parseLspciGpuMap (+ HostProbes linuxLspciMap)",
        "_detect_linux_drm_gpus": UNTESTED + "HostProbes.cpp detectLinuxDrm",
        "_detect_nvidia": "hardware::parseNvidiaSmi (+ NVML fallback)",
        "_get_nvidia_gpu_utilization": "hardware::parseNvidiaSmiUtilization",
        "_detect_amd_rocm": "hardware::parseRocmSmiJson / parseRocmSmiText",
        "_vendor_from_name": "hardware::vendorFromName",
        "_infer_integrated_gpu": "hardware::inferIntegratedGpu",
        "_detect_windows_gpus": "HostProbes.cpp detectWindowsGpus",
        "_detect_linux_other_gpus": UNTESTED + "HostProbes.cpp detectLinuxOther",
        "_detect_apple": UNTESTED + "HostProbes.cpp nativeHostProbes().apple",
        "_detect_cpu_name": "hardware::cpuName (Windows real-tested; Linux/macOS untested)",
        "_filter_inference_gpus": "hardware::filterInferenceGpus",
        "_map_gpus_to_llama_devices": "hardware::mapGpusToLlamaDevices",
        "_detect_vulkan_device_order": "hardware::parseVulkanJsonOrder / parseVulkanTextOrder",
        "_gpu_match_tokens": "hardware::gpuMatchTokens",
        "_best_gpu_name_match": "hardware::bestGpuNameMatch",
        "_match_gpu_to_vulkan": "hardware::bestGpuNameMatch",
        "_get_pci_device_ids": "hardware::pciDeviceIds (D-HW-1)",
        "_detect_vulkan_summary": "hardware::parseVulkanSummary",
        "_assign_hip_indices": "hardware::assignHipIndices",
        "detect_system": "hardware::detectSystem",
        "_detect_system_locked": "hardware::detectSystemWith",
        "format_system": "hardware::formatSystem",
    },
    "qt_log_viewer": {
        # Stage 6l: test_log_viewer (window, streaming, stop/quit/close, runLogViewer end to end).
        "LogViewerWindow": "gui::LogViewerWindow",
        "LogViewerWindow.__init__": "LogViewerWindow::LogViewerWindow",
        "LogViewerWindow._poll_logs": "LogViewerWindow::pollLogs",
        "LogViewerWindow._stop_server": "LogViewerWindow::stopServer",
        "LogViewerWindow._quit": "LogViewerWindow::quit",
        "LogViewerWindow._on_tray_activated": "LogViewerWindow() tray activated handler",
        "LogViewerWindow.closeEvent": "LogViewerWindow::closeEvent",
    },
    "auto_tuner": {
        "_ocr_options_for_selection": "AutoTunerApp.cpp ocrOptionsForSelection",
        "_run_ocr_terminal_job": "AutoTunerApp.cpp runOcrTerminalJob",
        # stage 5a: binary / fork discovery (test_resolver + real forks)
        "_native_binary_suffixes": "launcher::nativeBinarySuffixes",
        "_binary_subpaths": "launcher::binarySubpaths",
        "_is_runnable_binary": "launcher::isRunnableBinary",
        "_diffusion_binary_for_arch": "launcher::diffusionBinaryForArch",
        "_diffusion_subpaths_for": "launcher::binarySubpaths",
        "_candidate_search_roots": "launcher::candidateSearchRoots",
        "_fork_backend": "launcher::forkBackend",
        "_fork_family": "launcher::forkFamily",
        "_fork_name_sort_key": "launcher::forkNameSortKey",
        "_fork_newest_first_key": "launcher::forkNewestFirstKey",
        "_default_fork_index": "launcher::defaultForkIndex",
        "_resolve_server_binary": "launcher::resolveServerBinary",
        "_server_binary_in_fork": "launcher::serverBinaryInFork",
        "_find_compatible_draft_server": "launcher::findCompatibleDraftServer",
        "_resolve_diffusion_binary": "launcher::resolveDiffusionBinary",
        "_discover_llama_forks": "launcher::discoverLlamaForks",
        "_required_fork_name": "launcher::requiredForkName",
        "_server_was_explicit": "launcher::serverWasExplicit",
        # stage 5b: terminal launcher (test_launcher transcripts + real models)
        "_ascii_safe": "launcher::asciiSafe",
        "_tui_print": "launcher::tuiPrint",
        "_windows_vt_enabled": "Terminal.cpp windowsVtEnabled",
        "_TerminalRenderer": "launcher::Renderer",
        "_TerminalRenderer.__init__": "launcher::Renderer::Renderer",
        "_TerminalRenderer.style": "launcher::Renderer::style",
        "_TerminalRenderer._lines": "launcher::Renderer::lines",
        "_TerminalRenderer.heading": "launcher::Renderer::heading",
        "_TerminalRenderer.section": "launcher::Renderer::section",
        "_TerminalRenderer.truncate": "launcher::Renderer::truncate",
        "_configure_renderer": "launcher::configureRenderer",
        "_effective_mode": "AutoTunerApp.cpp effectiveMode",
        "_effective_prompt_cache_mib": "AutoTunerApp.cpp effectivePromptCacheMib",
        "_emit_debug": "AutoTunerApp.cpp emitDebug",
        "_debug_print": "AutoTunerApp.cpp debugPrint",
        "enable_debug_category": "AutoTunerApp.cpp (debug categories)",
        "debug_cat": "AutoTunerApp.cpp debugCat",
        "_print_banner": "AutoTunerApp.cpp printBanner",
        "_print_system": "hardware::formatSystem",
        "_capability_markers": "AutoTunerApp.cpp capabilityMarkers",
        "_print_menu": "AutoTunerApp.cpp printMenu",
        "_print_config": "AutoTunerApp.cpp printConfig",
        "_confirm": "AutoTunerApp.cpp confirm",
        "_ask_interactive_features": "AutoTunerApp.cpp askInteractiveFeatures",
        "_pick_model": "AutoTunerApp.cpp pickModel",
        "_pick_fork": UNTESTED + "AutoTunerApp.cpp pickFork (menu with >1 fork not exercised)",
        "_print_client_settings": "AutoTunerApp.cpp printClientSettings",
        "_parse_args": "launcher::ArgParser + AutoTunerApp.cpp parseArgs (without OCR/--gui, stage 5c)",
        "main": "launcher::runAutoTuner (without OCR/--gui, stage 5c)",
    },
    "launcher": {
        "_is_windows": "TerminalLaunch.cpp (Q_OS_WIN)",
        "_spawn": "launcher::launch (QProcess, own process group, inherited stdio)",
        "_terminate": "TerminalLaunch.cpp terminateGroup",
        "_force_kill": "TerminalLaunch.cpp forceKill",
        "_quote": "launcher::quoteArg",
        "_poll_wait": "TerminalLaunch.cpp pollWait",
        "_install_terminal_signal_handlers": "Console::installInterruptHandler",
        "_restore_signal_handlers": "Console::installInterruptHandler (process-wide, kept)",
        "launch": UNTESTED + "launcher::launch (start-failure path tested; Ctrl+C stop path not automated)",
    },
    "diagnostics": {
        "DiagnosticWarning": "diagnostics::DiagnosticWarning",
        "DiagnosticWarning.__str__": "diagnostics::DiagnosticWarning::toString",
        "_md_int": "Diagnostics.cpp mdInt",
        "audit_model_metadata": "diagnostics::auditModelMetadata",
        "format_diagnostic_report": "diagnostics::formatDiagnosticReport",
        "find_model_by_substring": "diagnostics::findModelBySubstring",
        # Stage 6k: test_support (golden support).
        "_tail_text": "diagnostics::supportTailText",
        "_redact_support_text": "diagnostics::redactSupportText",
        "_format_system_support": "diagnostics::formatSystemSupport",
        "format_support_report": "diagnostics::formatSupportReport",
        "write_support_report": "diagnostics::writeSupportReport",
    },
    "get_metadata": {
        "discover_gguf_files": "diagnostics::discoverGgufFiles",
        "_relative_label": "diagnostics::metadataRelativeLabel",
        "_render_value": "diagnostics::renderMetadataValue",
        "_escape_table": "diagnostics::escapeMetadataTable",
        "format_metadata_markdown": "diagnostics::formatMetadataMarkdown",
        "write_metadata_report": "diagnostics::writeMetadataReport",
        "scan_models": "autotuner-inspect metadata-report",
    },
    "ocr_workflow": {
        "OcrModelPreset": "ocr::OcrModelPreset",
        "_model_search_text": "OcrModels.cpp searchText",
        "ocr_model_family": "ocr::ocrModelFamily",
        "is_ocr_model": "ocr::isOcrModel",
        "ocr_model_preset": "ocr::ocrModelPreset",
        "ocr_projector_warning": "ocr::ocrProjectorWarning",
        # Stage 6j: test_ocr (19 complete jobs against the shared fake server,
        # pure helpers, cancellation), test_launcher OCR transcripts.
        "OcrJobOptions": "ocr::OcrJobOptions",
        "OcrJobOptions.normalized": "ocr::OcrJobOptions::normalized",
        "OcrPageResult": "ocr::OcrPageResult",
        "OcrJobResult": "ocr::OcrJobResult",
        "_DocumentSource": "OcrJobRunner::Source",
        "OcrWorkflowError": "ocr::OcrWorkflowError",
        "OcrCancelled": "ocr::OcrCancelled",
        "parse_page_range": "ocr::parsePageRange",
        "discover_input_files": "ocr::discoverInputFiles",
        "_safe_stem": "ocr::safeStem",
        "_atomic_write": "OcrWorkflow.cpp atomicWrite",
        "_redact_command": "ocr::redactCommand",
        "_sha256": "OcrWorkflow.cpp sha256File",
        "strip_grounding_markup": "ocr::stripGroundingMarkup",
        "_candidate_soffice_paths": "ocr::findLibreOffice (candidates)",
        "sys_platform": "ocr::findLibreOffice (Q_OS_MACOS)",
        "find_libreoffice": "ocr::findLibreOffice",
        "_process_group_kwargs": "OcrJobRunner::convertOffice (QProcess)",
        "_close_quietly": "OcrJobRunner::cancel (abort flag)",
        "_abort_connection": "OcrJobRunner::cancel (abort flag)",
        "_terminate_process": "OcrWorkflow.cpp terminateProcessTree",
        "client_base_url": "ocr::clientBaseUrl",
        "tcp_port_in_use": "ocr::tcpPortInUse",
        "server_model_ids": "ocr::serverModelIds",
        "wait_for_server": "ocr::waitForServer",
        "OcrJobRunner": "ocr::OcrJobRunner",
        **{f"OcrJobRunner.{name}": f"OcrJobRunner::{native}" for name, native in {
            "__init__": "OcrJobRunner", "configure_server": "configureServer", "cancel": "cancel",
            "_check_cancelled": "checkCancelled", "_emit": "emitProgress", "_new_job_dir": "newJobDir",
            "_convert_office": "convertOffice", "_image_frame_count": "imageFrameCount",
            "_pdf_page_count": "pdfPageCount", "_prepare_sources": "prepareSources",
            "_render_pdf_page": "renderPdfPage", "_normalize_image": "normalizeImage",
            "_request_page": "requestPage", "_source_sha256": "sourceSha256",
            "_assert_source_unchanged": "assertSourceUnchanged", "_write_manifest": "writeManifest",
            "prepare": "prepare", "finalize_prepared": "finalizePrepared", "run": "run",
        }.items()},
    },
    "adaptive_memory": {
        "eligible": "tuning::adaptive::eligible",
        "fits": "tuning::adaptive::fits",
        "plan": "tuning::adaptive::plan",
    },
    "performance_target": {
        "PerformanceTarget": "tuning::PerformanceTarget",
        "list_target_names": "tuning::listTargetNames",
        "get_target": "tuning::getTarget",
        "resolve_performance_target": "tuning::resolvePerformanceTarget",
        "describe_targets": "tuning::describeTargets",
    },
    "app_settings": {
        "app_data_dir": "autotuner::appDataDir",
    },
    # Stage 6i: test_report (10 reports byte-identical, redaction, validator,
    # record filter) and test_benchmark_gui (dialog, button). _svg_text is
    # dead code in Python (never called) and stays open.
    "performance_report": {
        **{name: f"PerformanceReport.cpp {native}" for name, native in {
            "_float": "pyFloat", "_integer": "pyInteger", "_text": "text", "_path_name": "pathName",
            "_model_name": "modelName", "_public_text": "publicText", "_display_text": "displayText",
            "_model_display": "modelDisplay", "_backend_display": "backendDisplay", "_winner": "winnerOf",
            "_acceptance": "acceptanceOf", "_candidate_settings": "candidateSettings",
            "_candidate_rows": "candidateRows", "_format_tps": "formatTps", "_format_seconds": "formatTps",
            "_settings_caption": "settingsCaption", "_winner_settings_text": "winnerSettingsText",
            "_throughput_chart": "throughputChart", "_acceptance_chart": "acceptanceChart",
            "_samples_summary": "samplesSummary", "_candidate_table": "candidateTable",
            "_backend_text": "backendText", "_quality_text": "qualityText", "_record_detail": "recordDetail",
            "_summary_table": "summaryTable", "_best_settings_section": "bestSettingsSection",
            "_representative_winners": "representativeWinners", "_winner_overview": "winnerOverview",
            "_winner_acceptance_overview": "winnerAcceptanceOverview", "_leader_cards": "leaderCards",
            "_hardware_overview": "hardwareOverview", "_has_chart_data": "hasChartData",
            "_run_chart_card": "runChartCard", "_run_chart_groups": "runChartGroups",
            "_flatten_records": "flattenRecords",
            "_PublicReportPathScanner": "htmlHasLocalPath",
            "_PublicReportPathScanner.__init__": "htmlHasLocalPath",
            "_PublicReportPathScanner._scan": "containsLocalPath",
            "_PublicReportPathScanner.handle_data": "htmlHasLocalPath (text)",
            "_PublicReportPathScanner.handle_comment": "htmlHasLocalPath (comments)",
            "_PublicReportPathScanner.handle_starttag": "htmlHasLocalPath (attributes)",
            "_PublicReportPathScanner.handle_startendtag": "htmlHasLocalPath (attributes)",
        }.items()},
        "_redact_local_paths": "report::redactLocalPaths",
        "build_performance_report_html": "report::buildPerformanceReportHtml",
        "validate_public_report_html": "report::validatePublicReportHtml",
        "write_public_performance_report": "report::writePublicPerformanceReport",
        "write_performance_report": "report::writePerformanceReport",
    },
    "qt_launcher": {
        "_performance_records_for_model": "report::performanceRecordsForModel",
        "_PerformanceAnalysisDialog": "gui::PerformanceAnalysisDialog",
        **{f"_PerformanceAnalysisDialog.{name}": f"PerformanceAnalysisDialog.cpp {native}" for name, native in {
            "__init__": "PerformanceAnalysisDialog()", "_positive_float": "positiveFloat",
            "_nonnegative_int": "nonnegativeInt", "_winner_metrics": "winnerMetrics",
            "_winner_workload": "winnerWorkload", "_model_identity": "modelIdentity", "_model_name": "modelName",
            "_metric_bar": "metricBar", "_winner_settings_text": "winnerSettingsText",
            "_candidate_settings_text": "candidateSettingsText", "_candidate_table": "candidateTable",
            "_build_test_tile": "buildTestTile",
        }.items()},
        "MainWindow._show_performance_analysis": "MainWindow::showPerformanceAnalysis",
        # Stage 6j: test_benchmark_gui (dialogs, button, prepare path).
        **{f"_OcrSetupDialog.{name}": f"OcrSetupDialog::{native}" for name, native in {
            "__init__": "OcrSetupDialog", "_default_output_dir": "defaultOutputDir", "_add_path": "addPath",
            "_add_files": "addFiles", "_add_folder": "addFolder", "_remove_selected": "removeSelected",
            "_browse_output": "browseOutput", "_validate_and_accept": "validateAndAccept", "options": "options",
        }.items()},
        "_OcrSetupDialog": "gui::OcrSetupDialog",
        **{f"_OcrProgressDialog.{name}": f"OcrProgressDialog::{native}" for name, native in {
            "__init__": "OcrProgressDialog", "_request_cancel": "requestCancel", "update_progress": "updateProgress",
            "mark_finished": "markFinished", "closeEvent": "closeEvent",
        }.items()},
        "_OcrProgressDialog": "gui::OcrProgressDialog",
        "_OcrPrepareWorker": "MainWindowOcr.cpp prepare thread (QThread::create)",
        "_OcrPrepareWorker.__init__": "MainWindowOcr.cpp prepare thread",
        "_OcrPrepareWorker.run": "MainWindowOcr.cpp prepare thread",
        "_OcrPrepareWorker.cancel": "MainWindow::cancelOcrJob",
        "_OcrWorker": "MainWindowOcr.cpp run thread (QThread::create)",
        "_OcrWorker.__init__": "MainWindowOcr.cpp run thread",
        "_OcrWorker.run": "MainWindowOcr.cpp run thread",
        "_OcrWorker.cancel": "MainWindow::cancelOcrJob",
        **{f"MainWindow.{name}": f"MainWindow::{native}" for name, native in {
            "_set_ocr_controls_locked": "setOcrControlsLocked", "_enable_launch_when_ocr_idle": "enableLaunchWhenIdle",
            "_open_ocr_workflow": "openOcrWorkflow", "_on_ocr_prepared": "onOcrPrepared",
            "_on_ocr_prepare_failed": "openOcrWorkflow (m_ocrPrepareError)",
            "_on_ocr_prepare_thread_finished": "onOcrPrepareThreadFinished", "_start_pending_ocr": "startPendingOcr",
            "_on_ocr_progress": "onOcrProgress", "_cancel_ocr_job": "cancelOcrJob", "_on_ocr_finished": "onOcrFinished",
            "_on_ocr_failed": "onOcrFailed", "_on_ocr_thread_finished": "onOcrThreadFinished",
            "_finish_ocr_ui": "finishOcrUi", "_fail_pending_ocr": "failPendingOcr",
            "_on_model_activated": "onModelActivated",
        }.items()},
        # Stage 6k: test_benchmark_gui (Diagnose dialog actions, close guard).
        "_MetadataDiagnosticWorker": "MainWindowModels.cpp metadata thread (QThread::create)",
        "_MetadataDiagnosticWorker.__init__": "MainWindowModels.cpp metadata thread",
        "_MetadataDiagnosticWorker.run": "MainWindowModels.cpp metadata thread",
        **{f"MainWindow.{name}": f"MainWindow::{native}" for name, native in {
            "_show_diagnostic_report": "showDiagnosticReport", "_save_support_report": "saveSupportReport",
            "_start_metadata_diagnostic_export": "startMetadataDiagnosticExport",
            "_on_metadata_diagnostic_progress": "onMetadataDiagnosticProgress",
            "_on_metadata_diagnostic_finished": "onMetadataDiagnosticFinished",
            "_on_metadata_diagnostic_error": "onMetadataDiagnosticError",
            "_clear_metadata_diagnostic_references": "startMetadataDiagnosticExport (finished handler)",
        }.items()},
    },
}

# app_settings.py: everything outside the performance-result / profile
# export-import block is ported (settings/AppSettings.*, test_settings replays
# a 175-step trace of the Python module). That block moves with the benchmarks.
APP_SETTINGS_OPEN_RANGE = (1665, 3169)
APP_SETTINGS_OPEN_NAMES = {
    "_set_benchmark_result_value", "_set_drafter_benchmark_result_value",
    "_get_drafter_benchmark_result_value", "_get_benchmark_result_value",
}

PRODUCT_MODULES = [
    "qt_launcher", "tuner", "auto_tuner", "app_settings", "scanner", "hardware", "model_benchmark",
    "performance_report", "performance_target", "control_api", "ocr_workflow", "diagnostics", "localization",
    "theme_manager", "theme_dialog", "settings_loader", "server_process", "launcher", "adaptive_memory",
    "single_instance", "startup_manager", "qt_log_viewer", "autotuner_version", "get_metadata",
    "inspect_context_capacity", "merge_mtp_head", "fix_gemma_assistant_arch", "diag_kv_v2", "verify_auto_matrix",
    "publish_benchmarks", "build_exe",
]

UI_CALLS = {"QPushButton", "QAction", "QCheckBox", "QRadioButton", "QLabel", "QGroupBox", "QMenu", "QToolButton",
            "setWindowTitle", "addTab", "addMenu", "addAction", "setText", "setToolTip", "setPlaceholderText",
            "addItem", "setTitle", "question", "warning", "information", "critical", "setStatusTip"}


def symbols(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield node.name, node.lineno, "function"
        elif isinstance(node, ast.ClassDef):
            yield node.name, node.lineno, "class"
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    yield f"{node.name}.{sub.name}", sub.lineno, "method"


def ui_strings(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        name = fn.attr if isinstance(fn, ast.Attribute) else fn.id if isinstance(fn, ast.Name) else ""
        if name not in UI_CALLS:
            continue
        for arg in node.args[:3]:
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.strip():
                text = re.sub(r"\s+", " ", arg.value.strip())
                if len(text) > 1 and not text.startswith(("<", "Q")):
                    found.append((node.lineno, name, text[:120]))
                break
    return found


def main():
    if not (REPO / "qt_launcher.py").is_file():
        raise SystemExit(f"error: {REPO} is not a checkout of the Python project")
    OUT.mkdir(parents=True, exist_ok=True)
    lines = ["# Function inventory (generated)", "",
             "Generated by `scripts/generate_inventory.py` from the Python sources with `ast`.",
             "Status `ported` means: implemented natively **and** covered by a unit or parity test.",
             "Status `untested` means: implemented, but only runnable on an OS that has not been tested yet.",
             "Everything else is `open` - not yet available in the native build.", ""]
    totals = defaultdict(lambda: [0, 0])
    body = []
    for mod in PRODUCT_MODULES:
        path = REPO / f"{mod}.py"
        if not path.exists():
            continue
        rows = []
        ported_map = PORTED.get(mod, {})
        for name, line, kind in symbols(path):
            target = ported_map.get(name)
            if mod == "app_settings" and target is None:
                lo, hi = APP_SETTINGS_OPEN_RANGE
                if not (lo <= line <= hi) and name not in APP_SETTINGS_OPEN_NAMES:
                    target = "settings::AppSettings.cpp"
            if target is None and "." in name and name.split(".")[0] in ported_map:
                cls_target = ported_map[name.split(".")[0]]
                if "all properties" in cls_target:
                    target = cls_target
            status = "open"
            if target:
                status = "untested" if target.startswith(UNTESTED) else "ported"
                target = target[len(UNTESTED):] if target.startswith(UNTESTED) else target
            totals[mod][0] += 1
            totals[mod][1] += status in ("ported", "untested")
            rows.append(f"| `{name}` | {kind} | `{mod}.py:{line}` | {status} | {target or ''} |")
        body += [f"## {mod}.py", "", "| Symbol | Kind | Source | Status | Native |", "|---|---|---|---|---|", *rows, ""]
    lines += ["## Summary", "", "| Module | Symbols | Ported | Open |", "|---|---:|---:|---:|"]
    all_n = all_p = 0
    for mod in PRODUCT_MODULES:
        if mod in totals:
            n, p = totals[mod]
            all_n += n
            all_p += p
            lines.append(f"| `{mod}.py` | {n} | {p} | {n - p} |")
    lines += [f"| **total** | **{all_n}** | **{all_p}** | **{all_n - all_p}** |", ""]
    (OUT / "FUNCTIONS.md").write_text("\n".join(lines + body) + "\n", encoding="utf-8")

    ui = ["# UI string inventory (generated)", "",
          "Every literal label/tooltip/title passed to a Qt widget call in the Python GUI modules.",
          "Status column: `open` until the native GUI implements the element (none do yet).", ""]
    count = 0
    for mod in ("qt_launcher", "theme_dialog", "qt_log_viewer", "localization"):
        path = REPO / f"{mod}.py"
        items = ui_strings(path)
        count += len(items)
        ui += [f"## {mod}.py ({len(items)} elements)", "", "| Line | Call | Text | Status |", "|---:|---|---|---|"]
        for line, call, text in items:
            ui.append(f"| {line} | `{call}` | {text.replace('|', '\\|')} | open |")
        ui.append("")
    ui.insert(4, f"Total: **{count}** UI elements.\n")
    (OUT / "UI_STRINGS.md").write_text("\n".join(ui) + "\n", encoding="utf-8")
    print(f"functions: {all_p}/{all_n} ported; ui elements: {count}")


if __name__ == "__main__":
    main()
