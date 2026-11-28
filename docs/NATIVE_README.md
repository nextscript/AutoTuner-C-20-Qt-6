# AutoTuner – native C++20 / Qt 6 port

> **Status: stage 5 of 6 (5b), not usable as a replacement for the Python version.**
> Ported and tested are the GGUF scanner, the model profiles, language packs, themes, the llama.cpp runtime probes, basic process control, hardware detection (verified on real Windows hardware, Linux/macOS untested) and the app settings (`autotuner_settings.json`, can be shared with the Python version). `tuner.py` is fully ported (preflight, command adaptation, KV calculation, placement, `compute_config` with Adaptive Memory, `build_command`) and compared against Python. The terminal launcher `autotuner-cli` replaces `python auto_tuner.py` (same options and output) – still without the OCR workflow, `--diagnose` and `--gui`. Also still missing: GUI, benchmarks, control API and OCR.
> The Python version remains unchanged and is still the release version.

Assignment and rules: `AUTO_TUNER_CPP20_QT6_PORTIERUNG.md` in the checkout of the Python project (`../Auto-Tuner`).

## Documentation
| Document | Contents |
|---|---|
| [docs/FEATURE_MATRIX.md](docs/FEATURE_MATRIX.md) | What is ported, what is missing, intentional deviations |
| [docs/inventory/FUNCTIONS.md](docs/inventory/FUNCTIONS.md) | generated: all 1283 Python symbols with source line and status |
| [docs/inventory/UI_STRINGS.md](docs/inventory/UI_STRINGS.md) | generated: all literally labelled UI elements |
| [docs/UI_PARITY.md](docs/UI_PARITY.md) | Windows, dialogs, workers |
| [docs/DATA_COMPATIBILITY.md](docs/DATA_COMPATIBILITY.md) | Paths, formats, cache keys, write rules |
| [docs/DEPENDENCY_AUDIT.md](docs/DEPENDENCY_AUDIT.md) | Python dependencies → native replacements, licences |
| [docs/TEST_REPORT.md](docs/TEST_REPORT.md) | Test results incl. real-data parity |
| [docs/PERFORMANCE.md](docs/PERFORMANCE.md) | Measured Python vs. C++ values |

## Building

Requirements: CMake ≥ 3.24, Ninja, a C++20 compiler (MSVC 2022+, GCC 12+, Clang 15+), Qt ≥ 6.5 (tested 6.10.3) with Core, Concurrent, Network, Test. During configuration, FetchContent downloads nlohmann/json and yaml-cpp at pinned versions.

Windows (MSVC, without a developer prompt):
```bat
set QT_ROOT=C:\Qt\6.10.3\msvc2022_64
scripts\build-windows.cmd release
```

Linux / macOS:
```sh
cmake --preset release -DCMAKE_PREFIX_PATH=/path/to/Qt/6.10.3/gcc_64   # or macos
cmake --build --preset release
ctest --preset release
```

Presets: `debug`, `release`, `ci` (warnings as errors), `asan` (GCC/Clang).

The repository is self-contained: the data files shared with the Python project (model-family profiles `settings/*.yaml`, themes, language packs, icons) are mirrored in `resources/`. The port has its own version (`project(VERSION)` in `CMakeLists.txt`), independent of the Python project. A build needs neither Python nor the Python repository.

## Building packages (Windows)

`scripts\package-windows.cmd` builds the release preset, runs all tests and uses CPack to produce:

- `build\release\AutoTuner-<version>-win64-Portable.zip`: flat folder, start `AutoTuner.exe` directly
- `build\release\AutoTuner-<version>-win64-Setup.exe`: NSIS installer (requires NSIS), Start menu shortcut, desktop shortcut via checkbox (on by default)

Both contain the Qt and MSVC runtimes, `settings/`, `assets/` and licence texts (`LICENSE.txt`, `THIRD_PARTY_NOTICES.md`, `licenses/`), but no Python. The installer uses its own folder (`AutoTuner Native`) and its own registry key. It touches neither the Python version nor `~/.autotuner`; uninstalling also removes only the installed files.

## Usage (inspection tool)
```
autotuner-cli --models-path <folder> [--model NAME] [--dry-run] [...]   # like python auto_tuner.py
autotuner-inspect scan <model-folder> [--json] [--full] [--no-metadata]
autotuner-inspect metadata <file.gguf> [--full]
autotuner-inspect profiles [--json] [--settings DIR]
autotuner-inspect match <filename> [--arch ARCH] [--json]
autotuner-inspect languages | themes [--json]
autotuner-inspect llama-info <llama-server> [--json]
autotuner-inspect system [--llama <llama-server>] [--json]   # AUTOTUNER_NATIVE_WMI=1: see D-HW-1
autotuner-inspect settings                                    # effective settings, read-only
autotuner-inspect kv <model-folder>                           # KV/recurrent state per model (JSON)
autotuner-inspect config <model-folder> [--system-json F] [--target T] [--ctx N]
                                                          # tuner.compute_config per model (JSON)
autotuner-inspect config-core <model-folder> [...]
autotuner-inspect forks [query...] [--llama-cpp-dir D] [--script-dir D]  # fork search, --server resolution
autotuner-inspect command <model-folder> [--llama BIN] [...]  # compute_config + build_command, argv as JSON list
                                                          # tuner._compute_config per model (JSON), without the Adaptive Memory post-pass
```
On Windows the build copies the required Qt DLLs (`windeployqt`) next to `autotuner-cli.exe` and `autotuner-inspect.exe`; both therefore start without Qt in the PATH and carry the icon from `resources/assets/AutoTuner.ico` and the product version from `project(VERSION)` in `CMakeLists.txt`.

Exit codes: 0 = OK, 1 = runtime error, 2 = usage error. The tuning and launch flags of `auto_tuner.py` are **not yet** available.

## Architecture
```
AutoTuner-C-20-Qt-6/
├── src/core/          Python coercions (PyCompat), data paths, atomic writes
├── src/gguf/          GGUF reader, metadata cache, classification, scanner + pairing
├── src/profiles/      YAML (PyYAML 1.1 compatible), ModelProfile, match_profile
├── src/localization/  language packs (widget-independent)
├── src/themes/        themes + stylesheet generator (widget-independent)
├── src/llama/         runtime probes (--version/--list-devices/--help), ServerProcess
├── src/hardware/      GPU/CPU/RAM: logic (HardwareLogic) + system queries (HostProbes)
├── src/settings/      autotuner_settings.json (app_settings.py)
├── src/cli/           autotuner-inspect
├── tests/unit/        QtTest unit tests
├── tests/parity/      comparison with the Python reference + generate_golden.py
├── tests/fixtures/    synthetic GGUF fixtures + golden JSON
├── resources/         settings/*.yaml, assets/ (themes, languages, icons) - mirrored from the Python project
└── scripts/           build/package scripts, inventory generator, resource sync
```
`autotuner_core` depends only on Qt Core and Concurrent. This keeps the tuning and parsing logic free of widgets; the GUI is added later as a separate target.

Metadata and YAML values are `nlohmann::ordered_json`, because Python dicts preserve insertion order and some detection rules use the *first* matching key.

## Updating the parity tests
When the Python logic changes, fixtures and reference values are regenerated. Python is only needed for this as a test oracle at development time, never at run time. The scripts look for the Python project in `../Auto-Tuner`; another checkout is set with `AUTOTUNER_PYTHON_REPO`.
```sh
python scripts/sync_upstream_resources.py          # resources/ <- settings/, assets/ (--check: only compare)
python tests/parity/generate_golden.py              # likewise generate_*_golden.py
python scripts/generate_inventory.py
```

## Next stages
See [`NEXT_SESSION.md`](NEXT_SESSION.md): status, open items with Python source locations, pitfalls.
