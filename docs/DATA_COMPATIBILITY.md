# Data compatibility

Principle: the native version uses the **same** user data folder as the Python version and reads its formats directly. Migrations are only allowed if they are lossless, create a backup and are tested (none has been needed so far).

## Paths

| Purpose | Path | Priority | Native |
|---|---|---|---|
| User data base | `~/.autotuner` (Windows: `C:\Users\<name>\.autotuner`) | `AUTOTUNER_DATA_DIR` overrides | ✅ `appDataDir()` |
| Metadata cache | `<data>/cache/model-metadata-v3.json` | `AUTOTUNER_METADATA_CACHE` (path or `0/off/false/none`) | ✅ read and write |
| Scan threads | – | `AUTOTUNER_SCAN_WORKERS` (default min(8, max(2, CPUs)), at most 32) | ✅ |
| Built-in language packs | `assets/languages/*.json` | – | ✅ read |
| User language packs | `<data>/languages/*.json` | – | ✅ read, import, template |
| Built-in themes | `assets/themes/*.json` | – | ✅ read |
| User themes | `<data>/autotuner_themes/*.json` | – | ✅ read and save |
| Model family profiles | `settings/*.yaml`, `*.yml` | alphabetical, case-insensitive on Windows | ✅ read |
| Resource lookup (native) | `AUTOTUNER_RESOURCE_DIR`, next to the EXE, 1–3 levels above it, `../Resources` (macOS), `resources/` of the source tree at build time | in this order | ✅ |
| App settings | `<data>/autotuner_settings.json` | `AUTOTUNER_DATA_DIR` | ✅ read and write, same keys and same layout |
| Legacy migration | `~/autotuner_settings.json`, EXE folder (+ `dist` parent folder) → `<data>/migrations/<folder>-<sha12>.json` + `.migration-state.json` | off when `AUTOTUNER_DATA_DIR` is set and `AUTOTUNER_MIGRATE_LEGACY` is not | ✅ |
| Control API | `<data>/control_api.json` | – | ⛔ |
| Support reports | `<data>/reports/AutoTuner-support-YYYYmmdd-HHMMSS-ffffff.txt` (UTF-8, CRLF on Windows) | – | ✅ same name and text; header lines name the native runtime |
| Metadata inventories | `<data>/reports/AutoTuner-model-metadata-YYYYmmdd-HHMMSS-ffffff.md` | – | ✅ byte-identical (also on real data) |
| OCR jobs | `<output>/AutoTuner-OCR-YYYYmmdd-HHMMSS[-n]/` with `manifest.json` (version 1), `OCR-result.md`/`.txt`, `pages/`, optional `rendered/`, `converted/` | – | ✅ same layout, names and manifest keys (compared in `test_ocr`) |
| Performance reports | `<data>/reports/performance-report-YYYYmmdd-HHMMSS.html` (UTC) + `performance-report-latest.html` | `AUTOTUNER_DATA_DIR` | ✅ written atomically, byte-identical HTML except the version number |
| Logs | `<data>/logs/`, `autotuner_console.log*` | – | ⛔ |

## Formats

### `cache/model-metadata-v3.json`
```json
{"schema": 9, "entries": {"<sha256>": {"metadata": {...}, "cached_at": 1763770000}}}
```
* Key: `sha256(normcase(resolve(path)) + "\0" + st_size + "\0" + st_mtime_ns + "\0parser-9")`. On Windows, `st_mtime_ns` is computed from FILETIME the same way CPython does: `(ft − 116444736000000000) × 100`.
* Limits: 2048 entries, 64 MiB. When writing, the newest entries are kept; if a limit is exceeded, the set is halved repeatedly.
* The order of the metadata keys is preserved (`ordered_json`). This is required because some rules take the first matching key.
* **Verified:** a cache written by Python is read by the native version with a 100 % hit rate (the file hash stays unchanged after the native scan). Synthetic keys start with `__` (`__mtp_scan__`, `__tensor_scan_complete__`, `__max_block_index__`, `__min_block_index__`, `__root_tensors__`, `__ggml_types__`, `__dspark_scan__`, `__read_lazy_tensor_bytes__`, `__moe_expert_bytes_by_layer__`, `__input_embedding_bytes__`, `__tied_output_embedding__`).

### `settings/*.yaml`
Fields and defaults as in `settings_loader.ModelProfile`. YAML 1.1 resolution like the PyYAML SafeLoader: `yes/no/on/off/true/false` are booleans, `~`, `null` and empty values are None, integers may also be written as `0x…`, `0b…`, `0…` (octal) and `a:b` (base 60), floats only with a dot (`1e5` stays a string). An error in a single profile skips only that profile.

### Language pack (`schema_version: 1`)
`id` (`^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$`), `name` (≤ 80), `locale` (≤ 40, default = id), `strings` (≤ 2000, non-empty, ≤ 10,000 characters), `profile_notes` (≤ 500, keys `*.yaml`/`*.yml`, ≤ 20,000 characters), file ≤ 2 MiB. Qualified ID `builtin:<id>` or `user:<id>`, fallback `builtin:en-GB`.

### Theme (`schema_version: 1`)
Exactly the keys `schema_version, id, name, description, colors, font`. Duplicate JSON keys are forbidden, as are NaN/Infinity. All 21 colour roles must be present as `#RRGGBB`. `font.ui_family` and `font.mono_family` have at most 120 characters, file ≤ 64 KiB, at most 128 themes. The stylesheet is generated internally (byte-identical to Python, proven by a test).

### `autotuner_settings.json`
* Path values are stored per operating system (`models_path.windows`, `…linux`, `…macos`) and additionally mirrored under the old key so that older AutoTuner versions keep working.
* Path identities (favourites, expert overrides, profile banks) are `normcase(resolve(path))`; portable identities are `filename-casefold|size`.
* Since 5.8.2: `ple_selection` (model name → table file name, `<builtin>` or `<none>`) and `lora_selection` (model name → `{"adapters": [{"path", "scale", "enabled"}], "init_without_apply"}`), shared with Python 5.7.8 / 5.7.9. The native bucket `engram_selection` also keeps folder and size; it is used first and mirrored to `ple_selection`.
* Since 5.8.3 (native-only): a profile snapshot saved from the advanced optimization has `source: "optimizer-confirmed"` and a block `optimizer` (`run_id`, `candidate`, `binary`, `build`, `build_label`, `effective`, `memory`, `config`, `identity`). `values` holds the same settings in the normal Expert format, so versions that do not know the block still use the profile. Editing the profile in the Expert panel drops the block.
* Since 5.8.4: Expert snapshots carry `noncascading_edits` (sorted list of value keys edited by hand that do not cascade) and may hold `kv_unified` (`auto`/`on`/`off`) both in `values` and as a pin, shared with Python 5.8.0 / 5.8.1. Older versions ignore both.
* Since 5.8.6: the Expert pin `moe_cache_mode` (`manual` or `off`) is written when the MoE cache is not automatic. Older versions ignore it.
* Since 5.8.7: `moe_cache_mode` may also be `native`, with the list `moe_fit_overrides` next to it (written only in native mode or when not empty). Saved optimizer results may contain `moe_fit_target_mib` and the reported values `moe_fit`. Settings without these keys load unchanged; unknown modes are read as `auto`, unknown override keys are dropped. Versions before 5.8.7 read `native` as `auto`.
* Since 5.8.8: an Expert snapshot in native mode may carry `moe_fit_binary` (`path`, `size`, `mtime_ns`, optional `build`) next to `noncascading_edits`. It only produces a notice when another or a replaced build is selected; snapshots without it load unchanged and older versions ignore it.
* Since 5.8.9: `noncascading_edits` of a saved Expert snapshot also decides at launch, in the performance test and in the Control API which of `threads`, `batch_threads`, `batch`, `ubatch` and `load_mode` are replayed in Auto mode, as in Python 5.8.7. Snapshots without the key (older, measured, written by the Control API) apply all values as before. The file format is unchanged.
* Writing: the whole file atomically with `indent=2`, UTF-8 and the same key order as Python, so both versions can use the same file alternately. Reading: process cache with a signature (size, mtime_ns), so manual edits become visible immediately.

### Advanced optimization runs (native-only, since 5.8.3)
One JSON file per run in its own folder, `schema: 1`, written atomically after every server start. The records of the performance test (schema 4 / search schema 6) are not touched. Credentials are stored as `<redacted>`, prompts are not stored. Files with a newer schema are left alone. `optimizer_defaults.json` in the data folder may override single search defaults; unknown or invalid keys are ignored.

## Write rules (native)
* Atomic writes via `QSaveFile` (`writeFileAtomically`). Optionally a `.bak` is created first.
* Before a user theme is replaced, a backup is made. If the saved theme cannot be loaded again, the change is rolled back.
* The native version writes the metadata cache, user themes, imported language packs and `autotuner_settings.json` (+ migration backups), each in the format of the Python version.
