# UI parity

**Status at stage 6b:** `AutoTuner.exe` (WIN32 subsystem, icon, Qt DLLs deployed) starts the native main window. The core flow has been checked with real data (42 models, RTX 5060 Ti, fork `b16_cuda_tritq_vllm_llama.cpp`): start, scan, hardware detection, model selection, configuration preview, launch of a real llama-server, `/health` → ready (✓ in the server switcher), stop, quit with a confirmation prompt while a server is running. Afterwards no process was left behind. The log lines of the launch path match the format of the Python original.

**Not** yet ported (the corresponding buttons are absent from the window instead of sitting there without function): update buttons (the native **ℹ About** window has a manual update check against this repository's releases; see FEATURE_MATRIX). OCR (📄 next to Launch, double-click on an OCR model) is ported. The Diagnose dialog has Python's hint and both actions ("Save support report", "Scan all model metadata…"). The performance test (🚀) and the performance report (📊, in-app analysis plus the global HTML report in `<data>/reports`) are ported. Tray icon/hide-on-close, the control API and the settings dialog (incl. theme selection/editor, profile export/import, Windows system menu "About AutoTuner"/"Settings…") are ported. Measured benchmark profiles (`source: measured-*`) apply when their environment fingerprint (binary, build, backend, hardware, quality axes, baseline) matches the active environment, exactly as in Python.

The complete, automatically generated list of all literally labelled UI elements (buttons, actions, labels, titles, tooltips, menus) is in [`inventory/UI_STRINGS.md`](inventory/UI_STRINGS.md): 249 elements. This is a **lower bound**, because labels assembled via helper functions or f-strings do not appear there.

## Windows and dialogs (from `qt_launcher.py`)

| Python class | Source | Purpose | Native |
|---|---|---|---|
| `MainWindow` | `qt_launcher.py:6047` | Main window: model list/tree, filters, favourites, profiles, launch options, system bar | 🟡 `src/gui/MainWindow*.cpp`: core (toolbar, forks, scan, list/tree, favourites, setting profiles, preview, diagnostics, multi-server, ports, GPU balance, probes); Expert/Benchmark/OCR/Update/Settings/Tray missing |
| `ExpertPanel` | `qt_launcher.py:4540` | Expert settings per model (pins, KV, offload, …) | ✅ `gui/ExpertPanel` + `MainWindowExpert.cpp` (Auto/Manual, cascade, autosave into custom slots, reset, copy/paste); `test_expert_panel`, golden `reasoning_extras` |
| `_ResponsiveSystemBar` | `qt_launcher.py:5908` | System bar (CPU/RAM/GPU/VRAM) | ✅ `gui/Widgets` |
| `_ApplicationSettingsDialog` | `qt_launcher.py:1040` | Application settings | ✅ `gui/SettingsDialog` + `MainWindowAppearance.cpp` (`_open_application_settings`: live preview with rollback, start at login, start minimised mirroring hide on close, debug mode, control API with port/key/Pi setup, profile export/import, save only on OK); Windows system menu and HWND icons (`_finish_native_window_setup`); `test_settings_dialog` |
| `_PathListDialog` | `qt_launcher.py:859` | Path lists (model folders, builds) | ✅ `gui/PathListDialog` |
| `_OcrSetupDialog`, `_OcrProgressDialog` | `qt_launcher.py:1419`, `:1609` | OCR workflow | ✅ `gui/OcrDialogs` (`test_benchmark_gui`: defaults, duplicates, validation, close cancels) |
| `_PerformanceTuneSetupDialog`, `_PerformanceTuneDialog` | `qt_launcher.py:1696`, `:2537` | Performance test | ✅ `gui/PerformanceDialogs` + `MainWindowBenchmark.cpp` (planning per model/build/mode/drafter, rerun reset, confirmation, progress, stop after mode/model, cancel, checkpoint per job, results dialog, fastest mode); `test_benchmark_gui` |
| `_PerformanceAnalysisDialog` | `qt_launcher.py:2058` | Performance report | ✅ `gui/PerformanceAnalysisDialog` (tiles, bars, candidate trees, "Open detailed HTML report"; `test_benchmark_gui`) |
| `_LongMessageDialog` | `qt_launcher.py:4142` | Long messages and diagnostics | ✅ `gui/PerformanceDialogs` (`LongMessageDialog`) |
| `_FavoriteStarDelegate` | `qt_launcher.py:3837` | Favourite star in the list | ✅ `gui/GuiCommon` |
| Theme editor | `theme_dialog.py` | Edit user themes | ✅ `gui/ThemeEditorDialog`, opened via "Customise…" in the settings dialog; golden `theme` |
| Log viewer | `qt_log_viewer.py` | Server log | ⛔ |

## Background workers (must not block the GUI thread)

| Python | Purpose | Native basis |
|---|---|---|
| `_ScanWorker` | Model scan | ✅ QtConcurrent worker in `MainWindow::startScan` |
| `_HwDetectWorker` | Hardware detection | ✅ QtConcurrent (`startHardwareDetection`, `sysinfoAsync`, 6 s interval) |
| `_MetadataDiagnosticWorker` | Metadata diagnostics | ✅ `MainWindowModels.cpp` (`QThread::create`, progress in the status bar, completion question, close guard "Metadata scan in progress"; `test_benchmark_gui`) |
| `_ServerProbeWorker` | Server probe | ✅ `gui/ServerProbe` (asynchronous, same timeouts) |
| `_UpdateWorker`, `_BinaryUpdateWorker` | App and llama.cpp updates | ⛔ |
| `_PerformanceTuneWorker` | Benchmark | ✅ `QThread::create` + `BenchmarkSuiteRunner`; each llama-server runs via `ServerProcess` on its own event-loop thread |
| `_OcrPrepareWorker`, `_OcrWorker` | OCR | ✅ `MainWindowOcr.cpp` (two `QThread` workers, results queued to the GUI thread; prepare-failure path tested, server path checked by `test_ocr`/`test_launcher`) |
| `_TerminalProcess` | Terminal launch | ✅ `gui/TerminalProcess` (own console, CTRL_BREAK, kill after 10 s) |

## Cross-cutting concerns (still to be checked once the GUI exists)
Keyboard shortcuts, focus order, accessibility names, high DPI, dark mode, native file dialogs (Windows/Linux/macOS), live language switching, font size, all themes including high contrast.
