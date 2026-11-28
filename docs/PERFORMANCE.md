# Python vs. C++: measurements

Machine: the development machine of this stage (Windows 10 19044, models on drive M:, RTX 5060 Ti). Both variants ran on the same machine, alternately, each after one warm-up run (warm OS file cache), each **as a new process**. The times therefore include interpreter or program start-up. Scripts: `bench_scan.py` (see below).

## GGUF scan, real model folder (42 models)

| Scenario | Python (median ± σ, n=5) | Native (median ± σ, n=5) |
|---|---:|---:|
| Metadata cache **off** (all headers and tensor infos are read) | 5.345 s ± 0.087 | 0.104 s ± 0.002 |
| Metadata cache **warm** (normal everyday case, shared cache file) | 0.135 s ± 0.003 | 0.067 s ± 0.002 |

Interpretation:
* The large difference without a cache comes from the tensor-name scan, which Python runs per tensor in Python code. In everyday use, however, the warm cache usually applies. There the native variant is about twice as fast, which in absolute terms is ≈ 70 ms.
* Both results are identical in content (0 differences, see TEST_REPORT.md).

## Hardware detection (`detect_system` incl. `--list-devices` of llama-server b12623)

| | Python (new process, median ± σ, n=5) | Native (new process, median ± σ, n=5) |
|---|---:|---:|
| full detection | 2.794 s ± 0.014 | 0.520 s ± 0.006 |

Interpretation: according to a source comment, the Python GUI calls `detect_system` every 6 s from a timer. Measured in-process, the Python detection itself takes 2.9–3.2 s (individual runs), so interpreter start-up is not the main share. A large part of the native time is the `--list-devices` start of llama-server, which is the same in both variants.

## Not yet measurable
| Metric | Reason |
|---|---|
| Cold start until GUI ready, idle RSS, idle CPU, GUI responsiveness | The native GUI exists since stage 6b; the comparative measurement series is still pending (see `NEXT_SESSION.md`) |
| Start/stop of llama-server with a model | Depends on llama-server itself; not measured |
| Prompt/eval tokens/s | Depend solely on the identical `llama-server`. **No** speed-up from C++ is claimed here |

## Artefact sizes (Windows x64, Release, 2026-11-22)

| Artefact | Size |
|---|---:|
| Python: `dist/AutoTuner.exe` (PyInstaller, onefile) | 83.6 MB |
| Native: `AutoTuner-5.6.4-win64-Portable.zip` (unpacked 187 files, 50.1 MB) | 22.7 MB |
| Native: `AutoTuner-5.6.4-win64-Setup.exe` (NSIS) | 18.3 MB |

The feature set is not yet the same (benchmarks, OCR, updates and the settings dialog are missing natively). The comparison only shows package size, not a judgement.

## Terminal launcher: dry run until the finished command line

Measured on 2026-11-22: `auto_tuner.py` against native `autotuner-cli.exe` (preset `ci`), 3 runs each as a fresh process, metadata cache active (default), real hardware detection.
Invocation: `--models-path <42 real models> --server <b12623> --model gemma4-opus48-Q8_0 --dry-run`.

| Run | Python | native |
|---|---:|---:|
| 1 | 6,683 ms | 1,293 ms |
| 2 | 6,271 ms | 1,313 ms |
| 3 | 6,182 ms | 1,382 ms |

Both sides print identical transcripts (see TEST_REPORT, 111 real-data transcripts without differences). What is measured is the time until the command line; the run time of llama-server itself is unchanged.

## Performance report (6i)

Measured on 2026-11-28, preset `ci` (Release), as a new process each, 5 runs after one warm-up, on a copy of the real `autotuner_settings.json` (6.1 MB, 23 saved runs, 426 KB of HTML):

| | Python (median ± σ) | Native (median ± σ) |
|---|---:|---:|
| Load the settings + build the report + write it | 0.231 s ± 0.011 | 0.349 s ± 0.013 |
| For comparison: only load the settings (`list_performance_run_results` / `autotuner-inspect settings`) | 0.236 s | 0.35–0.38 s |

Interpretation: building the report itself is negligible on both sides. The native time is dominated by loading the 6 MB settings file (nlohmann `ordered_json`), which is slower than Python's C JSON parser. This affects every native settings read with a large file and is an open point (see `NEXT_SESSION.md`).

## Measurement script (short version)
```python
# Alternating, 5 runs each after one warm-up, both as a fresh process:
py_cmd  = [python, "-c", "import scanner; scanner.scan_models(Path(root))"]
cpp_cmd = ["autotuner-inspect.exe", "scan", root, "--json"]
# Environment: AUTOTUNER_METADATA_CACHE=off  or  =<shared scratch cache file>
```
