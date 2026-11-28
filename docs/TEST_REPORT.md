# Test report

Date: 2026-11-22 · Windows 10 IoT Enterprise LTSC 2021 (19044) · MSVC 14.51 (VS 18) · Qt 6.10.3 msvc2022_64 · CMake 4.4.3 · Ninja · Release

Command: `scripts\build-windows.cmd release` (configure, build, `ctest`)

Compiler: `/W4 /permissive-`, **0 warnings** in our own code (only one CMake deprecation message from yaml-cpp 0.8.0).

| Suite | Contents | Result |
|---|---|---|
| `test_pycompat` | Python coercions `int()`, `float()`, `bool()`, `str()` | PASS |
| `test_gguf` | Bounds checks (2^60 string, 2^61 array, unknown type), read-lazy and MoE spans, attention layers, cache round trip, scan cancellation | PASS |
| `test_profiles` | PyYAML 1.1 scalars, broken and foreign profiles, string patterns | PASS |
| `test_localization` | built-in packs, validation, import with staging, tooltip translation, template | PASS |
| `test_themes` | built-in set, strict parser (duplicates, bool as schema), save and replace | PASS |
| `test_parity` | Comparison with the Python reference: metadata (33 files incl. broken ones), naming rules (45 names × 13 functions), full scan (18 entries × 25 fields incl. metadata order), all 116 profiles + 1254 match cases, 9 languages × 183 translation cases, 6 themes (stylesheets byte-identical) | PASS |
| `test_llama` | build/commit parser, `--list-devices` parser, `--help` flags, log capture (UTF-8), stop with kill escalation, missing binary (127), quoting | PASS |
| `test_hardware` | `hardware.py` logic against Python: 120 classification cases, 130 name matches, 6 filter and 24 mapping cases, nvidia-smi/rocm-smi/lspci/vulkaninfo parsers, 9 complete `detect_system` scenarios incl. `format_system` text (Windows dual AMD + iGPU, NVIDIA + duplicate, Linux rocm/DRM, Apple Metal, OpenVINO synthesis, CPU-only runtime, Vulkan PCI fallback, similar names, no psutil) | PASS |
| `test_settings` | Concurrent readers on four threads while settings are saved 60 times (snapshot cache; a regression guard only: the old reference-returning cache did not fail it reproducibly either); replay of a 187-step trace of the unchanged `app_settings.py` (since 6g with export/import of performance profiles: valid bundle with normalisation of targets/test types/drafter keys, mapping by filename + size, name fallback, 7 error paths, exported bundle contents) (temporary `AUTOTUNER_DATA_DIR`, fake HOME with a legacy file, fixed mtimes): every return value, every raised exception (ValueError/OSError) and the complete file contents after each step, plus migration backups, `.migration-state.json` and the JSON layout | PASS |
| `test_preflight` | Launch preflight against Python: 135 model, 180 draft and 20 profile checks (block reasons for fork formats, MTP sidecars, decision models, build minimums) with injected runtime probes, 135 helper cases, `resolve_draft_n_max`, `draft_p_min` | PASS |
| `test_adapt` | Command adaptation per binary: 64 `prepare_command_for_binary` cases (8 runtimes × 8 commands), legacy load flags incl. error path, GPU token matching, parameter count from names, F16 KV, Gemma ik fork | PASS |
| `test_kv` | KV per token (GQA, SWA/interleaved, MLA, gpt-oss, qwen4exp), recurrent state (Mamba2, RWKV7, LFM2, Kimi-KDA, Qwen3.5 hybrid), MoE expert count: 48 cases, 14 quant factors | PASS |
| `test_placement` | 1296 dense and 1944 MoE offload decisions incl. `MemoryError` path, GPU caps, visibility variables for 10 backend combinations, byte-based layer split, 384 KV quant choices, headroom, Python `round()`, load mode, mlock veto, performance targets, `TunedConfig` defaults | PASS |
| `test_compute` | `tuner._compute_config` and `tuner.compute_config`: 2733 cases, of which 756 via `compute_config` with Adaptive Memory (54 plans, error path "No safe Auto placement"), `_finalize_runtime_buffers` (ubatch reduction, Windows load mode, host footprint) and context reduction (86 cases), plus 192 compute buffer estimates and 9 tensor split counts. Core: 1977 cases (17 synthetic models × 12 systems × 4 targets plus 32 option variants on 6 models × 6 systems; dense/MoE/exact expert placement/hybrid/MTP/vision/qwen4exp/grok/read-lazy/decision, CPU-only, single/dual GPU with and without device index, CUDA/Vulkan, Apple unified memory, insufficient memory). The complete `asdict(TunedConfig)` is compared (62 fields incl. warning texts, tensor split, visibility variables, sampling), as well as 429 `MemoryError` messages verbatim | PASS |
| `test_command` | `build_command` against Python: 7535 cases (8 models incl. vision/MTP/qwen4exp/read-lazy/Kolibri/blocked × 4 runtimes with injected build number and `--help` flags × 10 drafter types (sibling, Gemma assistant, EAGLE-3, DFlash, DFlash2, DSpark, LiLiCorr, MTP head, blocked) × 13 TunedConfigs × options/profiles with all ngram methods), of which 2605 `ValueError`/`KeyError` verbatim; 80 diffusion CLI/server commands; 15 `_diffusion_algorithm_value` cases | PASS |
| `test_resolver` | Binary/fork resolution from `auto_tuner.py`: real temporary directory tree (23 fake builds incl. ELF without `.exe`, `.bat`, release ZIP folders, model folders with "llama" in the name), 7 `LLAMA_CPP_DIR` variants (none, fork, HIP, container, ternary, missing, relative): search roots, discovered forks, 20 `--server` queries, 6 diffusion queries, default fork with 5 saved selections, DFlash2 sibling search; 18 fork names (family, backend, sort key) | PASS (Windows only; skipped on Linux/macOS because the reference encodes Windows rules) |
| `test_settings_dialog` | `ApplicationSettingsDialog`: initial values from the settings file, endpoint display, key regeneration only in the dialog, lock with `AUTOTUNER_CONTROL_API_KEY`, "Start minimized" mirrors "Hide on close" until the first click, dependency on start at login, theme list, 800 px limit; integration with the real `MainWindow` (without background jobs): Cancel discards preview and changes, OK saves debug mode (incl. `AUTOTUNER_DEBUG`), hide on close, mirrored start minimised, port and new key | PASS |
| `test_benchmark` | `model_benchmark.py` against Python: candidate generators (threads, batch, hill climb, draft depth, shortlist incl. error cases), timing parser, calibrated prompt (SHA-256), prompt targets, draft limits (DFlash/DFlash2), statistics (median, spread, paired ratios); 14 complete staged searches with scripted measurements and a fake clock (call order, progress texts, complete record, budget end, baseline errors, shortlist plan); 10 candidate measurements with a fake process and fake HTTP (command line, health polling, alias, tokenizer calibration and fallback, warm-up, noise, error paths) | PASS |
| `test_benchmark_runtime` | Suite (order, bounded failures, checkpoint errors, stop after mode/model, infrastructure errors), cancellation before start, real process + loopback HTTP against `fake_llama_server` (search, exit during start-up, slow health, cancellation of a blocked request, connect to a server that listens 300 ms late, closed port), graceful stop with and without own console | PASS |
| `test_benchmark_gui` | Setup and progress dialog, checkpoint of a bounded failure (persistent, non-promoting) and of a winner (Perform slot, fingerprint, "already done" detection), benchmark eligibility, lock of Launch/Settings; performance analysis dialog (assertions of `test_smoke.py`: counts per test, model names, normalised bars, candidate trees, status/error/settings columns, log tail tooltip, empty tiles) and the "📊 Performance report" button (hint without a model, global HTML report plus filtered dialog with a model, benchmark lock) | PASS |
| `test_report` | `performance_report.py` against Python (golden `report`): 10 complete reports byte-identical (test fixture of `test_performance_report.py`, public redaction fixture local and public, legacy record, empty, four lanes of one model, a mixed set with wrong field types, NaN/inf/underscore numbers, Unicode case folding (Straße/STRASSE, Ärger), more than 12 candidates, failed runs, non-dict entries, public variant), time zone conversion, 29 path redaction cases, 23 validator cases (all absolute path forms, comments, attributes, character references, `<style>`, `<script>`), `_performance_records_for_model` (4 entries × 15 records), writer into `<data>/reports` with `-latest` copy, public writer | PASS |
| `test_launcher` | Transcripts of the native `autotuner-cli` against the unchanged `auto_tuner.py` (both as separate processes, same arguments, stdin, environment, fixed SystemInfo, data folder): 44 cases – argparse (help, version, abbreviations, 9 error kinds), guard paths (missing model folder, ambiguous/missing models, `--non-interactive` without a model), 15 dry runs across all fixture model types and options (targets, context, cache, metrics, slots, GPU, host/port, debug category, passthrough, CPU-only, dual GPU), launch with missing binary (127), 6 interactive flows (menu, invalid inputs, EOF, feature prompts, skip launch → menu, launch → "Pick another model?") and fork search without `--server`, 4× `--diagnose` (all, filter, no match, without `--server`); plus 19 OCR model detection cases | PASS; the 3 help cases are marked as an expected deviation (`XFAIL`, OCR/diagnose/GUI options only in 5c) |

**Result: 26/26 suites passed** (as of stage 6i, preset `ci`, `/WX`; the GUI suites `test_gui_helpers`, `test_expert_panel`, `test_control_api` and `test_settings_dialog` were added in stage 6). Counter-check for every suite: with deliberately corrupted reference data, the tests fail. For `test_compute`, the following were corrupted individually: `ctx`, a warning text, `top_k`, `estimated_kv_gb` (×1.0001), `env_overrides`, `tensor_split`, a `MemoryError` message, a reduction note, the Adaptive Memory warning text, `compute_ram_gb` (+0.001), `load_mode`, `ubatch`, the "No safe Auto placement" message and a buffer estimate; every mutation was detected. For `test_command`: spec type list, token order, `--spec-draft-p-min` value, an additional duplicate `-ot`, an error message, a missing `KeyError`, a diffusion command and an algorithm value – all detected. For `test_resolver`: fork name, resolution result, missing search root, default index, family name, diffusion result, required fork – all detected. For `test_launcher`: command line, exit code, prompt text, stderr message, argparse error text – all detected. For `test_benchmark` (6h): winner score, candidate call in the draft sweep, progress text, timeout of a health call, exit message, command line, shortlist ubatch, prompt SHA, draft counter, paired ratio (1e-12), draft limit, candidate error – 12 of 12 detected. For `test_report` (6i): one character in the middle of a report, one throughput value, a redaction result, a validator verdict, a filter result, the public flag of a report – 6 of 6 detected. For `test_settings` (export/import, 6g): model size in the exported bundle, import message ("mapped 3" instead of "mapped 2"), an imported snapshot value in the settings file, the schema error text – all detected.

## Real performance test (6h): native vs. Python

Qwen2.5-Coder-0.5B-Instruct-Q8_0, llama-server b12588 (`b12345_cuda_unsloth`), RTX 5060 Ti, Ryzen 7 5800X3D, mode balanced, quick-pass limits (7 candidates + 1 confirmation). Native via `autotuner-inspect benchmark`, Python via the unchanged `model_benchmark.BenchmarkRunner` with the same limits. Neither writes any settings.

| | Python | native before the stop fix | native |
|---|---|---|---|
| Total duration | 20.7 s | 112.6 s | 32.5 s |
| Candidates (order) | baseline, threads 4/4, 16/16, 8/16, 6/6, batch 512/256 ×2 | identical | identical |
| Decision | baseline stays | baseline stays | baseline stays |
| Baseline PP / n_decode / end-to-end | 28,615 / 371 / 3,012 tok/s | 30,822 / 381 / 3,106 | 29,701 / 377 / 3,070 |

The throughput values vary by a few percent from run to run (Python discarded two candidates as too noisy). The differences lie within this noise. The stop fix eliminated the run-time difference; approx. 1.5 s per candidate remained.

### Connect fix (2026-11-28)

Phase timestamps per candidate (same model and build, quick pass, 3 candidates + confirmation, both sides traced at the same points) showed the gap in one place: from process start to "ready" Python needed 0.52–0.57 s, the native version 2.29–2.34 s. The first `/health` probe reaches the port before llama-server listens. On Windows the TCP stack answers the refused SYN by retrying it about 0.5 s later. Python's `socket.create_connection` completes on that retry; `QTcpSocket::connectToHost` never noticed it and waited for the full 2 s request timeout (an isolated experiment against a port that listens after 300 ms: Python connected after 511–514 ms, QTcpSocket not within 5 s, not even with a refusal on a closed port). `httpRequest` now connects like Python (non-blocking `connect()`, `select()`/`poll()` in 50 ms slices for cancellation, `SO_ERROR`) and hands the descriptor to `QTcpSocket`.

| | Python | native before | native after |
|---|---:|---:|---:|
| Start → ready per candidate | 0.52–0.57 s | 2.29–2.34 s | not traced in the real run; 513 ms against `fake_llama_server` listening after 300 ms |
| Whole run (3 candidates + confirmation) | 58.1 s | 67.0 s | 58.8 s |
| Decision | baseline | baseline | baseline |

Regression tests in `test_benchmark_runtime`: `connectCompletesWhenServerListensLate` (connected after 513 ms) and `connectToClosedPortFailsWithOsError`; with the old connect code both fail ("timed out").

## Counter-check (mutation test)
The reference data were deliberately corrupted: a draft path, an attention layer count and a metadata value. `test_parity` then failed as expected in `metadata()` and `scan()` (2 failed). Afterwards the reference data were regenerated.

## Real data (read-only, metadata cache off)
| Check | Result |
|---|---|
| `scan_models` (Python) against `autotuner-inspect scan --json --full` on the real model folder: 42 models, all fields plus complete metadata incl. key order | **0 differences** |
| `probe_binary_build_info` against `llama-info` (llama-server b12623, CUDA) | identical: `b12623-e6d624b9a` |
| `_probe_llama_devices` against `llama-info` | identical: `CUDA0 nvidia geforce rtx 5060 ti 16283/15172 MiB` |
| `hardware.detect_system` against `autotuner-inspect system --json` (b12623, RTX 5060 Ti, Ryzen 7 5800X3D, 64 GB) | **0 differences** in OS, CPU, cores, total RAM, GPU name/vendor/total VRAM/backend/device/index (free VRAM and utilisation are momentary values and were compared with a tolerance) |
| `app_settings` getters against `autotuner-inspect settings` on a **copy** of the real `autotuner_settings.json` | **0 differences** in 27 values (incl. 26 favourites, model folder, ports, theme, language); the copy remained byte-identical while being read |
| KV and recurrent state values (`autotuner-inspect kv`) of the 42 real models against Python | **0 differences** |
| `_compute_config` against `autotuner-inspect config-core` on the real models and the real hardware (same `SystemInfo` JSON for both sides), each with default target, safe, throughput, low_vram and `--ctx 65536` | **185 comparisons, 0 differences** (all 62 fields or the error message). 42 files, 37 unique names; the script compares per name |
| `compute_config` against `autotuner-inspect config`, same five configurations: (a) real hardware, (b) real models on a simulated Windows system with an 8 GB Vulkan GPU and 32 GB RAM (7 models run there via Adaptive Memory) | **185 comparisons, 0 differences** each |
| `compute_config` + `build_command` against `autotuner-inspect command --llama <b12623>` on all 42 real models (5 with drafter, 10 with vision), five configurations, real build and `--help` probes | **210 comparisons, 0 differences** (complete argv list) |
| Fork search and `--server` resolution against `autotuner-inspect forks --script-dir <repo>` with the 7 real builds under `M:\kilocal`, without and with three `LLAMA_CPP_DIR` values, 10 queries | **52 comparisons, 0 differences** |
| Terminal launcher: `auto_tuner.py` against `autotuner-cli.exe` with `--dry-run` for each of the 37 model names of the 42 real models, real binary b12623, real SystemInfo, three option sets (default; `--performance-target throughput --ctx 65536`; `--no-ngram --nodraft`) | **111 transcripts, 0 differences** (stdout, stderr, exit code) |
| Performance report (6i): `build_performance_report_html(list_performance_run_results())` against `autotuner-inspect report` on a **copy** of the real `autotuner_settings.json` (23 saved runs: 14 quick pass, 1 standard, 8 custom), fixed timestamp, local and public | **byte-identical** (426,061 and 423,302 bytes, version number mapped); the copy remained byte-identical |
| Cache cross-compatibility: Python writes the cache, then the native version scans | File SHA-1 unchanged, i.e. 100 % cache hits |

## Bugs in the native code found by parity tests (fixed)
* `py::get(loadSettings(), …)` pointed into a temporary object (dangling pointer). Fixed; `py::get` is now blocked for temporaries at compile time.
* `QDir::homePath()` ignored `USERPROFILE`, Python does not. Fixed via `pyHome()`.
* Test side: `golden()` returned a copy (dangling reference in the test).
* `py::repr(float)` chose the shorter notation of `std::to_chars` (`1e-04`), whereas Python writes `0.0001` (fixed-point for exponents −4…15, otherwise `e±XX`). Found by `test_command`, fixed, new unit test with 22 CPython reference values.
* At 35 s for the test tree, the fork search was more than twice as slow as Python (15 s), because every non-existent candidate was resolved. A path without `..` that does not exist lexically is now discarded without `resolve`: 6 s, result unchanged.
* Combined short flags (`-yx`): natively the message was "ignored explicit argument", whereas CPython 3.13 reports the remainder `-x` as an unrecognised argument. Found by `test_launcher`, fixed.
* One test case selected model 25 with only 18 menu entries and therefore only tested the error path; the counter-check revealed this, and the case now selects the vision model.
* `test_resolver` started a fake `llama-server.exe` (a text file) via a probe that had not been replaced; Windows showed the modal dialog "Unsupported 16-bit application", and the test hung until the watchdog (300 s). All probes in the test are now fakes; nothing is executed any more (5 s).
* Paths in the command line used `/` instead of `\` as in Python's `str(Path)`. Found by the real-data comparison, fixed.

## Not tested / open
* Hardware probes on Linux/macOS (sysfs, lspci, sysctl) and AMD/Intel on Windows: no such hardware is available here. The logic behind them is checked via scenario parity, but not the system calls themselves.
* Linux and macOS builds: the CI workflow is set up but has **not run yet**.
* Sanitizer runs (preset `asan` only for GCC/Clang, not executed here).
* Interactive stop of the server via Ctrl+C in the native `autotuner-cli` (CTRL_BREAK to the process group, kill after 10 s): implemented like `launcher.py`, but not tested automatically.
* Graceful stop via CTRL_BREAK on Windows: in the test without a shared console, the kill escalation after 10 s applies as expected. A real llama-server start/stop with a model was not performed.
* Everything marked ⛔ in FEATURE_MATRIX.md.
