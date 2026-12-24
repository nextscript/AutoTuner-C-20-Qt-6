# AutoTuner — C++20 / Qt 6 Edition

[![release](https://github.com/nextscript/AutoTuner-C-20-Qt-6/actions/workflows/release.yml/badge.svg)](https://github.com/nextscript/AutoTuner-C-20-Qt-6/actions/workflows/release.yml)
[![ci](https://github.com/nextscript/AutoTuner-C-20-Qt-6/actions/workflows/ci.yml/badge.svg)](https://github.com/nextscript/AutoTuner-C-20-Qt-6/actions/workflows/ci.yml)
[![latest release](https://img.shields.io/github/v/release/nextscript/AutoTuner-C-20-Qt-6)](https://github.com/nextscript/AutoTuner-C-20-Qt-6/releases/latest)

**A native C++20 and Qt 6 port of [DaWasteh's Auto-Tuner](https://github.com/DaWasteh/Auto-Tuner) for finding, sizing and launching local GGUF models with `llama.cpp`.**

AutoTuner finds your GGUF models, reads your hardware (CPU, RAM, GPUs and their llama.cpp backends) and computes a working `llama-server` command line — context length, KV-cache quantisation, GPU offload and split, threads, batch sizes, speculative decoding, vision projectors — so you do not have to calculate memory budgets by hand. This edition is a complete rewrite in C++20 / Qt 6: one native application, no Python runtime.

> [!IMPORTANT]
> **Credits and original project:** this is an independent C++20 / Qt 6 port of **[Auto-Tuner by DaWasteh](https://github.com/DaWasteh/Auto-Tuner)**. The original design, tuning logic, model profiles and upstream development belong to their authors. This port is not an official upstream release.

## Download

Get the newest version from the **[Releases page](https://github.com/nextscript/AutoTuner-C-20-Qt-6/releases/latest)**. Every release has an installer ("Setup") and a portable package for each platform:

| Platform | Setup | Portable |
| --- | --- | --- |
| Windows 10/11 (x64) | `AutoTuner-<version>-win64-Setup.exe` | `AutoTuner-<version>-win64-Portable.zip` |
| Linux x86_64 (glibc ≥ 2.35, e.g. Ubuntu 22.04+, Debian 12+) | `AutoTuner-<version>-linux-x86_64-Setup.deb` | `AutoTuner-<version>-linux-x86_64-Portable.tar.gz` |
| macOS 12+ (Apple Silicon and Intel, universal) | `AutoTuner-<version>-macos-universal-Setup.dmg` | `AutoTuner-<version>-macos-universal-Portable.zip` |

`SHA256SUMS.txt` in each release lists the checksums. Qt 6 is bundled in every package; you only need a `llama-server` build from [llama.cpp](https://github.com/ggml-org/llama.cpp) (or a fork such as ik_llama.cpp).

### Installing

- **Windows Setup:** run the installer (installs to `Program Files\AutoTuner Native`, optional desktop shortcut, uninstaller in *Apps & features*). **Portable:** unzip anywhere and start `AutoTuner.exe`; `autotuner-cli.exe` and `autotuner-inspect.exe` are in the same folder.
- **Linux Setup:** `sudo apt install ./AutoTuner-<version>-linux-x86_64-Setup.deb` — installs to `/opt/autotuner`, adds a menu entry and the commands `autotuner`, `autotuner-cli`, `autotuner-inspect`. **Portable:** `tar xzf AutoTuner-<version>-linux-x86_64-Portable.tar.gz`, then `./AutoTuner` or `./autotuner-cli` inside the folder.
- **macOS Setup:** open the `.dmg` and drag `AutoTuner.app` to *Applications*. **Portable:** unzip and start `AutoTuner.app`. The terminal tools are inside the bundle: `AutoTuner.app/Contents/MacOS/autotuner-cli`. The app is not notarised: on first start right-click → *Open*, or run `xattr -dr com.apple.quarantine /Applications/AutoTuner.app`.

User data lives in `~/.autotuner` (Windows: `%USERPROFILE%\.autotuner`) on every platform — settings, favourites, themes, language packs, benchmark results and reports. Uninstalling never removes it.

## Quick start

1. Install or build `llama-server` from [llama.cpp](https://github.com/ggml-org/llama.cpp).
2. Start **AutoTuner**, click **📂 Models folder** and add the folder(s) with your GGUF files.
3. Pick a llama.cpp build (AutoTuner searches the usual locations; `LLAMA_CPP_DIR` or `--server` point it elsewhere).
4. Select a model, check the preview (memory estimate, command line) and click **Launch**.

Terminal launcher (same logic as the GUI):

```bash
autotuner-cli                                   # interactive model menu
autotuner-cli --model "Qwen3" --dry-run         # show the tuned command, do not start
autotuner-cli --model "Llama-3-8B" --yes --gui  # start and stream the log into a window
autotuner-cli --diagnose qwen                   # metadata diagnostics for matching models
autotuner-cli --model "GLM-OCR" --ocr-input scan.pdf --ocr-output out/   # OCR a document
autotuner-cli --help
```

## What is included

- **Model discovery:** recursive GGUF scan with split files, vision projectors (mmproj), speculative-decoding drafters (incl. MTP heads), LoRA adapters, shared engram tables, metadata cache shared with the Python build; list and tree views, favourites.
- **Hardware-aware tuning:** CPU/RAM/GPU detection (NVIDIA, AMD, Intel, Apple), llama.cpp device mapping, multi-GPU balance, performance targets (`safe`, `balanced`, `throughput`, `low_vram`), model-family profiles (YAML), expert panel with manual overrides and setting profiles.
- **Launching:** several `llama-server` instances side by side, health and slot monitoring, graceful stop.
- **Performance test and report:** measures real prompt/generation throughput for candidate settings, stores the winner as a measured profile, HTML report (also as a path-redacted public version).
- **Advanced optimization:** searches step by step for the best tested and confirmed configuration of one model within your limits (context, VRAM, RAM, KV types, locked settings, time) and can compare several `llama-server` builds.
- **OCR workflow:** images, multi-page TIFF, PDF and (with LibreOffice) Office documents page by page through an OCR model; Markdown/text output with a job manifest.
- **Control API:** local HTTP API and OpenAI-compatible proxy that switches models on demand.
- **Diagnostics:** per-model metadata report, redacted support report, full GGUF metadata inventory.
- **Desktop integration:** themes with editor, 8+ UI languages, tray icon, start at login, single instance.
- **Terminal tools:** `autotuner-cli` (the complete `auto_tuner.py` launcher incl. OCR, `--diagnose` and the `--gui` log viewer) and `autotuner-inspect` (scanner, profiles, configuration and benchmark inspection).

Updates: the **ℹ About** window checks for new releases and installs the right package for your system (setup or portable, Windows, Linux or macOS) after verifying its checksum. The detailed status, every known difference to the Python reference and how each part is tested are documented in [docs/FEATURE_MATRIX.md](docs/FEATURE_MATRIX.md), [docs/UI_PARITY.md](docs/UI_PARITY.md) and [docs/TEST_REPORT.md](docs/TEST_REPORT.md). Windows is the most thoroughly tested platform; the Linux and macOS packages are built and tested by CI, but the hardware probes on those systems have seen less real-world use — reports are welcome.

## Building from source

Requirements: CMake ≥ 3.24, Ninja, a C++20 compiler (MSVC 2022, GCC 12+, Clang 15+), Qt 6.10 with the modules **Qt PDF** and **Qt Image Formats**. nlohmann/json and yaml-cpp are fetched by CMake.

```bash
cmake --preset release -DCMAKE_PREFIX_PATH=/path/to/Qt/6.10.3/<platform>
cmake --build --preset release
ctest --preset release
```

Packages: `scripts\package-windows.cmd` (ZIP + NSIS setup), `scripts/package-linux.sh` (portable tar.gz + .deb, uses linuxdeploy), `scripts/package-macos.sh` (portable zip + dmg, uses macdeployqt). The [release workflow](.github/workflows/release.yml) runs exactly these on every push to `main`; pushing a tag `v<version>` publishes the release.

Parity with the Python reference is checked by golden traces: the generators in `tests/parity/` run the unmodified Python code and record its results, the native test suites compare against them (`AUTOTUNER_PYTHON_REPO` points the generators at a checkout of the Python project).

## Upstream project and attribution

Based on **[DaWasteh / Auto-Tuner](https://github.com/DaWasteh/Auto-Tuner)** — original author **DaWasteh**. For the original Python implementation, its documentation and development history, visit that repository. The model profiles, themes and language packs in `resources/` are taken from it (see `resources/LICENSE-upstream.txt`).

## License

MIT, see [LICENSE](LICENSE). The upstream Auto-Tuner project is MIT-licensed as well (`resources/LICENSE-upstream.txt`). Qt is used under the LGPL-3.0 (dynamically linked); third-party notices ship with every package (`THIRD_PARTY_NOTICES.md`, `licenses/`).

## Acknowledgments

Thanks to **DaWasteh** and the contributors of the original Auto-Tuner, and to the developers of **llama.cpp** and **Qt**.

## Changelog

New entries go on top, one `### <version> - <date>` heading per release. The release workflow publishes the entry of the tagged version as the release description (`scripts/release_notes.py`).

### 5.8.9 - 2026-12-24

- **Automatic context stops at the validated window:** some models declare a much larger context in the GGUF than their makers have validated. Profiles can now set `cap_auto_context: true`; *Auto* then stays at the profile's `max_context`, and a context set by hand still reaches the limit of the GGUF. Active for Edama Petit (65,536), Mage-VL (32,768), Nemotron 3 Nano Omni (262,144), dots.ocr (32,768) and GLM-OCR (16,384).
- **Saved Expert settings no longer bring back old automatic values:** a setup saved in *Auto* replays threads, batch sizes and load mode only if you changed them yourself. Before, values computed for another GPU placement (for example batch 4096 from a partly offloaded run) replaced the fresh ones at launch, in the performance test and in the Control API. Older and measured profiles apply as saved; values kept with *Keep my values* in the native MoE automatic stay as well.
- **Fewer llama-server warnings at startup:** `--no-cache-idle-slots` goes along with a disabled prompt cache. `--cache-reuse` is left out where llama-server switches it off anyway: vision, M-RoPE, partial sliding-window caches, Step-3.5, DeepSeek-V4.1, Raon-1 Nano, decision and embedding models. Decision and embedding models start without speculation options, embedding models without prompt cache, and Kev and MiniCPM-OCR-JEV use one batch size.
- **More drafts are paired automatically:** files with `dflash2` in the name (Qwen4, Nanbeige 4.3) and the official MiniCPM5-2.6B DSpark draft for MiniCPM5-2B.
- **Edama Petit 0.1 31B-A3B:** new model profile (Third Intelligence, b11814 or newer), 172 in total. LLM-jp-4.1 is recognised by more file names.
- **llama.cpp b13604:** the open upstream problems (Qwen4 HIP graphs, legacy Qwen3.8 MTP, multi-stream DFlash) were checked again by upstream through b13604; the server options are unchanged since b13581.
- Port of upstream 5.8.6 and 5.8.7; 1 new profile note in all 9 languages.

### 5.8.8 - 2026-12-22

- **Refresh also reloads the llama.cpp builds:** the 🔄 Refresh button now reloads the model profiles, forgets every cached answer of the builds (version, options, devices), searches the build paths again and reads the hardware anew in the background. New and removed builds are named in the log; running servers, the server switcher and the Control API are updated as well. Builds whose libraries or drivers changed next to an unchanged `llama-server` are read again as well, without restarting AutoTuner.
- **Target speed from the MoE settings:** the MoE section of the Expert panel has a button *Optimize for a target speed…*. It opens the advanced optimization with the target speed switched on; it measures your settings and llama.cpp's native automatic first and then changes only values you did not lock. Model, quantization, KV cache types and context stay as they are.
- **Native setups remember their build:** a setup saved in *Native automatic* stores path, size, date and build number of the llama.cpp build. If another or a replaced build is selected later, the panel says so, because llama.cpp then picks the MoE values anew. Nothing is started differently.
- **NemoChonk needs less memory for MTP:** from llama.cpp b13518 (PR #35206) NemoChonk keeps one recurrent state per slot instead of one per draft token: 162.6 MiB less at one slot and draft depth 3, 650.3 MiB less at four slots. Because AutoTuner now passes the build number to the planner, the same budgeting also applies on b12977 or newer to the other architectures with this replay (Qwen3.5/3.6, Qwen4, Kimi K3, GLM-5 Next, Raon-1 and others), as in the Python version.
- **Quark and Relic-Y2K:** two new model profiles (Empero Quark 150M from b13559, General Reasoning Relic-Y2K 20B Chat on the aion loader), 171 in total. The architecture `quark` is checked against b13559 and its short-convolution layers are counted in the memory plan. The Aion profile no longer claims every aion GGUF by its architecture, so Relic-Y2K files find their own profile.
- **llama.cpp b13525 and b13581:** `--kv-offload-dir` (b13576) is known as an option with a value; the open upstream problems (Qwen4 HIP graphs, legacy Qwen3.8 MTP, multi-stream DFlash) were checked again through b13581.
- **Theme changes no longer move the splitters:** their sizes are restored right away and once more after the window has settled.
- Port of upstream 5.8.4 and 5.8.5; 6 new texts and 2 profile notes in all 9 languages.

### 5.8.7 - 2026-12-20

- **Native MoE automatic:** new MoE cache mode *Native automatic (llama.cpp)* in the Expert panel. AutoTuner passes `--moe-cache-fit` (llama.cpp PR #34318, b13435 or newer), and the server chooses expert placement, GPU cache size, load mode, threads and batch sizes itself at every start. The chosen values appear in the log and in the panel. *Auto*, *Manual* and *Off* work as before.
- **Keep your own values:** check single values under *Keep my values*, or just edit them in native mode; they are passed unchanged and llama.cpp chooses the rest. Values survive a change of the mode.
- **No silent fallback:** if the selected build does not offer the option, the mode is greyed out with the reason. A saved native setup is then refused at the start instead of being started differently, as is the combination with `--split-mode tensor`.
- **Advanced optimization:** it now measures the native automatic as well and refines it value by value. Locked settings, model, quantization, KV cache types and context are not touched.
- **`--moe-cache-fit` in the extra arguments:** with the MoE cache on *Auto*, the argument selects *Native automatic*. Passing it next to AutoTuner's own threads, batch sizes, load mode and expert placement would leave llama.cpp nothing to choose.
- **Experts stay in the RAM in native mode:** if llama.cpp finds no room for a cache it changes nothing, which must not put all experts on the GPU. The vision projector, which llama.cpp does not count, is added to the VRAM margin unless you set `--fit-target` yourself.
- **No overbooked GPU with the MoE cache on *Auto*:** if the plan needs more VRAM than is free, all expert layers move to the RAM (qwen4exp models such as Qwen4-35B-A3B), also over an *n-cpu-moe* value that only comes from a saved profile. If no room for a cache is left by estimate, the start is handed to `--moe-cache-fit` on builds that offer it; llama.cpp then also chooses threads, batch sizes and load mode. The log names the planned and the free VRAM.
- **Control API:** `moe_cache_mode` accepts `native`, `moe_fit_overrides` lists the values to keep, and the capabilities report `moe_cache_fit_supported`.
- **The window no longer waits for llama.cpp:** version and options of a build are read in the background when the app starts or the build is changed.
- **Kimi K3.1, Bienenelfe Mini, Matilda Quokka, Muse Glimmer 1.5 and Nemochonk:** one updated and four new model profiles, 169 in total, with build checks up to b13505 and KV cache sizes for the new architectures.
- 30 new texts and 5 profile notes in all 9 languages.

### 5.8.6 - 2026-12-18

- **Huge MoE models stream from the SSD:** when the experts of a MoE model exceed 1.2 times the free RAM, *Auto* now keeps all expert layers on the host and gives the remaining VRAM to the GPU MoE cache, instead of pinning a few expert layers on the GPU and letting the operating system page the rest. Needs llama.cpp b13022 or newer with `--moe-cache-mib` and a local SSD or NVMe drive. The cache is sized for every GPU separately, so the smaller card of a mixed pair no longer runs out of memory. Preview and log show the plan as a runtime note. *Manual* and *Off* in the MoE cache setting, a fixed number of CPU expert layers, hard disks, network drives and older builds keep the previous behaviour.
- **Context and batch sizes for this mode:** the automatic context stays at 131,072 tokens per slot; a context you set yourself may go up to the model limit. Above 131,072 tokens the physical batch is halved step by step so that the compute buffers still fit. On Vulkan it is limited to 2048. On Windows with AMD cards under Vulkan the cache per card is capped because the driver allows only 2 GiB per buffer; a note points to ROCm/HIP.
- **DeepSeek V4.1 (`deepseek41`):** the KV cache is calculated exactly (K-only cache on the source layers plus the small sliding-window cache). The old estimate was far too high, so much larger contexts now fit.
- **Split GGUF files with an empty first part:** tensor types and the number of blocks are read from the other parts, so quant detection and build checks work for these models too.
- **DSpark drafters** start with `--spec-draft-n-ubatch 64`, which saves VRAM.
- **New model profile:** Aion 1.0 Instruct (Microsoft), needs llama.cpp b13433 or newer; updated DeepSeek-V4.1-Flash profile. 165 profiles in total, profile notes in all 9 languages.
- Known llama.cpp problems (Qwen4 MTP head, multi-stream DFlash drafters) were checked again up to b13435 and stay blocked.

### 5.8.5 - 2026-12-18

- **llama.cpp v1.2.0 compatibility:** the legacy browser-tools setting still passes `--ui-agent` to older builds, but AutoTuner omits it for v1.2.0 and newer because llama.cpp now ignores it and logs a deprecation warning. The Expert panel explains that browser tools are available by default in v1.2.0; `--agent` still enables the server's own tools.

### 5.8.4 - 2026-12-18

- **Parallel slots share the context correctly:** with `--parallel N`, `-c` is now the total KV pool, as llama.cpp counts it. Without Unified KV every slot gets `-c / N` tokens, so AutoTuner sets `-c` to N times the context per slot; the VRAM plan no longer multiplies the KV cache by N a second time. Auto contexts with several slots therefore become larger.
- **Unified KV:** new setting *Unified KV* (Auto / On / Off) in the Expert panel, passed as `--kv-unified` or `--no-kv-unified`. *Auto* turns it on for parallel sparse K-pool models (qwen4exp, GLM-5 Next, indexer models) and for hy_v4_flash, and keeps one pool per slot for all other models.
- **One slot where several do not work:** Kolibri-1.1 / Bienenelfe 1.1 and encoder-decoder models (T5, Cohere ASR v2) always run with one slot. The preview marks a reduced slot count as *clamped*, and the Expert panel locks the parallel switch for these models.
- **Preview and Expert panel:** with several slots the context line and the context card show the context per slot, for example *98,304 tokens (32,768/slot × 3)*, or *unified across 3 slots*. New rows *Parallel slots*, *PLE / n-gram* and *Runtime notes*. Below the context slider the Expert panel shows *Split pool: 32,768 / slot × 3 = 98,304 total* and the current PLE mode. The context slider allows N times the maximum for split pools. The terminal launcher prints the runtime notes as well.
- **PLE table switches to lazy loading by itself:** if a resident per-layer embedding table would leave less than 6 GB of free RAM at the chosen context, the launch loads it on demand instead, with a note in the log.
- **Manual servers in the Control API:** a server you start in the GUI now appears in `GET /api/v1/status` with `"managed_by": "manual"` (API servers: `"api"`). `POST /api/v1/stop` refuses to stop it with `409 manual_server_protected` unless `{"force": true}` is sent. Settings changes with `restart` are saved but do not restart it (`"restart_skipped_reason": "manual_server_protected"`). A plain switch to the model that is already running by hand reuses that server.
- **Control API settings:** reading and resetting settings accept `runtime_id`, an update keeps `profile_slot`, `kv_unified` is saved as a pin, and the launch snapshot reports `kv_unified_effective` and `effective_ctx_per_slot`. The context maximum in the capabilities grows with the slot count.
- **New model checks:** PTQ1_0 models (1.75 bpw) need mainline llama.cpp b13279 or newer and are no longer treated as a fork format; Hadamard-folded qwen4exp checkpoints need b13323. Spark 2.5 DSpark drafters with `fc_norm` need b13178, Qwen4 DFlash drafters with an attention-input tap need b13382; Qwen4 drafters without the tap get a hint. New build minimums for Nemotron decision models, Bienenelfe 1.1, Cohere ASR v2, Clef 2, the Reverb and Fish realtime projectors and the Bilge tokenizer. PTQ1_0 and `TQ*` quants are recognised in file names.
- **22 new profiles** for speech, audio and music models (among them Beam, Chatterbox, Clef 2, Cohere Transcribe 2, Fish Audio, Higgs Audio, Kokoro, Moshi/Hibiki, Qwen3-TTS, VibeVoice ASR, YuE 2 and Zonos 3) plus Maincoder and Metis 16; updated Bienenelfe, Decision SystemOne and Spark 2.5 profiles. 164 profiles in total.
- 17 new texts and 22 new profile notes in all 9 languages.

### 5.8.3 - 2026-12-13

- **Advanced optimization:** *Advanced optimization…* in the performance test dialog searches for the best tested configuration of the selected model. Modes: *Quick*, *Balanced*, *Maximum Performance* and *Deep*. The search starts from the current profile and tries build, GPU offload, MoE cache, threads, batch sizes, KV cache types and speculation step by step; load modes and process priority only on request. The performance test itself works as before.
- **Your limits are fixed:** minimum context per slot, free VRAM on every graphics card, maximum RAM use, allowed KV cache types and time budget. The context is never reduced, and another KV cache type is only tried if you allow it. Settings you entered yourself are locked in advance, with their origin shown.
- **Own loads and target:** prompt length, output length and weight of every test load can be edited; a target speed is optional. A missed target stays visible in the result. The test texts are generated, chats are never read.
- **Preview before the start:** planned tests, skipped options with the reason, number of server starts and estimated runtime.
- **Build comparison:** several installed `llama-server` builds can be measured in one run, first with the same settings and then with their best ones.
- **Confirmed results only:** the best candidates and the current profile are measured again alternately. Scattered results, violated limits and memory that could not be measured are reported and not recommended.
- **Result window and report:** comparison with the current profile, values per load, changed settings, all candidates with the reason for rejection, and charts. The result can be saved as a new profile, launched once, copied as a command, exported as an HTML report or discarded. Credentials, prompts and local paths are left out of the report.
- **Saved results are checked at every launch:** if the model files, the build, the hardware or the driver changed, or if the needed VRAM is in use, AutoTuner asks before it starts.
- An interrupted run keeps its measurements and can be continued.
- Optional file `optimizer_defaults.json` in the data folder overrides single search defaults.
- 270 new texts in all 9 languages.

### 5.8.2 - 2026-12-13

- **LoRA adapters:** a new row *LoRA* under *Launch options* loads one or more LoRA GGUF files with the model. *Configure…* lists the compatible adapters next to the model, in a `lora/`, `loras/`, `adapter/` or `adapters/` subfolder or in the parent model folder, with rank, type, base model and size; each one has its own scale and can be switched off. Other files can be added by hand. The selection is saved per model, the terminal launcher uses it too, and performance tests run without adapters.
- **LoRA changes without a restart:** *⚡ LoRAs…* on a running server changes the scales of the loaded adapters at once. *Preload all compatible* starts the model with all adapters at 0.0 so that they can be switched on later.
- **LoRA memory:** the adapters count towards the VRAM plan with 10 % reserve and have their own line in the memory card. If a selected adapter was deleted or moved, the start stops with a message.
- **LoRA in the Control API:** `GET /api/v1/lora-adapters` shows the adapters of the running model, `POST`, `PUT` or `PATCH` change them by `id`, `name`, `filename` or `path`. Adapters that are not listed are set to 0.0 unless `"merge": true` is sent; `"disable_all": true` switches all off. The model list reports `available_loras` and `lora_count`, the status reports `lora_adapters`.
- **One engram table for all quants:** a single table file, for example `Qwen4-35B-A3B-engram-Q8_0.gguf`, is now used by every quant of the same model. It is found next to the model, in an `engram/`, `ngram/` or `ple/` subfolder and in the parent model folder. A lone second shard (`*-00002-of-00002.gguf`) that only holds the table counts as well. The best precision is chosen first (BF16, F16, then Q8_0), and tables with a different shape are not offered.
- **Engram selector:** it lists these shared tables too, marks the automatic choice with *(auto)*, and can replace a lower-precision table inside the model. *None* now also switches the automatic pairing off. The terminal launcher follows the saved choice.
- **Single-file models named like a shard** (`*-00001-of-00002.gguf`) that already contain the table no longer count a table file next to them twice.
- LoRA files and engram tables are no longer listed as models of their own.
- 6 new texts in all 9 languages and updated Qwen4 profile notes from upstream 5.7.8 and 5.7.9.

### 5.8.1 - 2026-12-11

- **Separate n-gram / PLE tables are paired automatically:** split checkpoints that ship the shared per-layer embedding table as its own file (for example `Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf` together with `Qwen4-35B-A3B-ngram-Q8_0.gguf` or `-ngram-BF16.gguf`) are recognised. The table file lies next to the model or in an `ngram/` or `ple/` subfolder; it is no longer listed as a model of its own, and BF16 is preferred over Q8_0 when both lie in the same folder. Its size counts towards the memory plan, the launch passes it with `--ple` (llama.cpp b12233 or newer), and the preview shows a *PLE (--ple)* chip. An Engram file chosen in the Engram selector replaces it. A split model whose table file is missing is refused with the file names to look for.
- **Qwen4 on ROCm/HIP:** official Qwen4 models start with `GGML_CUDA_DISABLE_GRAPHS=1` on HIP builds, because HIP graphs crash at random in `amdhip64_7.dll` (verified up to b13145). Vulkan, CUDA, Metal and CPU are not affected. The preview shows *HIP Graphs: Off*, the terminal preview lists the variable under *Env overrides*.
- **Kolibri-1.1 / Bienenelfe 1.1:** these models need the Kolibri-1.1 build of llama.cpp (PR #32891, `k11_b*` builds) and are refused with that reason on other builds; they always run with one parallel slot. Kolibri-1 v1.0 keeps running on mainline llama.cpp.
- **Nanbeige 4.3:** the KV cache counts every loop pass (`nanbeige.num_loops`), so a 524k context is no longer estimated at half its size.
- **Projector names with a space** after `mmproj-` (for example `mmproj- Llama-4-Scout-17B-16E-Instruct-BF16.gguf`) are paired with their model.
- **Checks before a start:** if a model file, a split shard or the paired table file was deleted or moved since the last scan, the start stops with a message instead of a llama-server that exits at once. A missing projector or draft file is left out with a log line.
- **Control API:** a model switch waits up to 45 s for the previous llama-server to exit, and the preview is built again after the new memory reading. `GET /runtimes?probe=1` probes up to eight builds at the same time. Stopping a server on Windows ends the whole process tree with `taskkill /T /F` when it does not react.
- **Preview:** after switching the llama.cpp build the preview and the setting profiles follow the new backend once the hardware probe is done. Cards replaced during a theme change no longer flash up as separate windows.
- **13 new model profiles:** Ling 3.1 / 3.2 Flash and Air, ERNIE 5.5 Flash, MedGemma 2 and CellGemma, Bienenelfe 1 / 1.1, Granite Vision 5.0, Mage-VL, Unlimited-SVG, GigaChat 4, GigaChat 3.5, Step 5 Preview, Granite Docling v2, GroveMoE and Nanbeige 4.3. Updated: Spark-X2.6, Flint v1.1, Trinity-Large-Thinking, Nemotron-3.5-Decision-8B and MiniCPM5-15B (524k context, DSpark with 7 draft tokens and p-min 0). ERNIE 5.5, GigaChat 4 / 3.5 and Step 5 count as MoE.
- **Verified llama.cpp build** for the launch checks: b13145.

### 5.8.0 - 2026-12-08

- **Config preview as cards:** the text box with the Auto settings is replaced by cards. The first card shows the model name with badges for the settings profile, performance target, mode and YAML profile, and chips for vision, draft model, Engram, n-gram and prompt cache. Four tiles show context, placement, KV cache and batch/threads. Long profile notes are collapsed and can be opened. *Runtime & Tuning* lists the launch values and the sampling values; *Memory Estimate* lists every memory part with a colour dot, the totals and a badge that turns yellow or red when the VRAM gets tight. Warnings and hints are coloured boxes. *Copy* puts the summary on the clipboard as text.
- **Sliders in the Expert panel:** every number field has a slider. Context, batch and ubatch, think budget, sparse-attention top-k, the MoE cache sizes, draft ubatch and idle sleep move in fixed steps. Fields with a special value have a button for it (All, GPU, Auto, Off, ∞); a second click returns to the last number. In Auto mode the plan is recalculated while a slider is dragged.
- **Terminal launcher uses the GUI settings:** without `--models-path` it scans the model folders saved in the GUI (several folders together, each model once), then `AUTOTUNER_MODELS`, then `./models`. Without `--llama-cpp-dir` it also searches the saved llama.cpp build folders and preselects the saved build. Without `--performance-target` it uses the target saved for the model.
- **New launcher options:** `--reasoning {auto,off,minimal,low,medium,high,xhigh,max,extra_high}`, `--reasoning-budget-min N` (only passed when the selected `llama-server` lists the flag) and `--parallel N` / `-np N`. The terminal preview shows the parallel slots, the KV strategy and the draft model's VRAM.
- **Compatible build for the model:** when the selected llama.cpp build cannot run a model (build too old, format only supported by a fork), the GUI and the terminal launcher use a compatible build from the known build folders for this launch and log it. Diffusion models prefer the binary of the selected build.
- **Qwen4 embedding table in RAM:** for `qwen4exp` models the per-layer embedding table is loaded into RAM instead of being read from the drive on demand when the free RAM holds the table, all host weights, the caches and a reserve. The launch then uses `--lazy-mode off --load-mode none -ot per_layer_token_embd=CPU`; the first request and prompt processing get faster, at the cost of more RAM and a longer load. It needs llama.cpp b12977 or newer and load mode *auto*, and is not used on ROCm/HIP, with mlock or with a disk-backed MoE host cache. A selected Engram file is still passed with `--ple`. The launch log states the decision.
- **Launch checks:** embedded NextN/MTP heads that llama.cpp skips (GLM-4, EXAONE 4, EXAONE-MoE, BailingMoE2, Dots3-Note) are no longer offered as draft. SenseNova v1 files with `mhc.*` tensors and RAON-1-nano files with MTP tensors are refused with the reason on builds that cannot load them. DFlash drafts are refused when their decoder architecture differs from the target or their target layers lie outside the model. Multi-stream DFlash is allowed on builds that support it.
- **Verified llama.cpp build** for the launch checks: b13044.
- **MoE cache log:** from llama.cpp b13042 on Windows CUDA a note says that the host experts are pinned in memory and how to switch that off.
- **Diagnostics report:** the capacity table is calculated for a q8_0 KV cache. The diffusion server is started without `-a`.
- 24 new texts in all 9 languages from upstream 5.7.4 and 5.7.5.

### 5.7.9 - 2026-12-06

- **Active MoE experts:** the Expert panel, `--expert-used-count N` and the control API can lower or raise the number of experts a MoE model uses per token. It is passed as `--override-kv <arch>.expert_used_count=int:N`. The control is only enabled when the model stores this value as a single number and the selected `llama-server` supports `--override-kv`.
- **Sparse-attention top-k:** models with an attention indexer get an *Indexer top-k* control (`--indexer-top-k N`). The value is aligned to the model's pooling factor and passed as `--override-kv <arch>.attention.indexer.top_k=int:N`. On Windows HIP the extra compute memory of the indexer is reserved.
- **YaRN attention factor:** new control and `--yarn-attn-factor F`, emitted as `--yarn-attn-factor`.
- **Reasoning budget:** the thinking budget accepts -1 for unlimited. A budget message (`--reasoning-budget-message`) can be set, and forks that advertise `--reasoning-budget-min` get a minimum budget. New command line options `--reasoning-budget` and `--reasoning-budget-message`.
- **Runtime checks:** the new controls are switched off with a reason when the selected `llama-server --help` does not list the flag.
- **Preview:** active experts, indexer top-k, YaRN attention factor and the reasoning budget appear in the config preview and in `--print-config`.
- **Memory card:** a card above the preview shows the planned VRAM and RAM use (or unified memory) as stacked bars for weights, KV cache, MoE cache, vision/draft, lazy mmap, prompt cache and compute, with the share of the free memory and a marker when the plan does not fit.
- **Switches:** the launch options, the on/off options of the Expert panel and the options of the Settings dialog are drawn as pill switches. Themes gain styles for cards, badges, sliders, rounded group boxes and slimmer scroll bars.
- **Control API settings:** `GET /api/v1/models/<id>/settings` (or `/api/v1/settings`) returns the stored values, launch options, limits, a memory breakdown and a command preview. `POST`, `PUT` or `PATCH` on the same path changes them with validation and stores them in a Custom profile. `POST .../settings/reset` or `{"reset": true}` returns to Auto. `"restart": true` restarts the model if it is running.
- **Control API switch:** `/api/v1/switch` accepts `settings` (or `overrides`) and `force_restart`. The status has a `memory` object and more launch fields. The model list reports `is_moe`, `expert_count`, `expert_used_count_default`, `expert_used_count_overridable`, `indexer_top_k_default` and `indexer_kpool`.
- **MoE cache log:** from llama.cpp b13022 a note says when the MoE device cache is uploaded with pipelined Direct I/O.
- **Verified llama.cpp build** for the launch checks: b13030.
- 62 new texts in all 9 languages from upstream 5.7.3.

### 5.7.8 - 2026-12-06

- **Inkling 2 loop models:** `inkling2_loop` arrays are expanded to the full number of slots (for example 24 physical layers become 48 slots). This applies to the layer count, the KV and recurrent estimates, the output-device check and the tensor split. The tensor split now weighs layers by the bytes each slot really needs.
- **KV estimates:** models whose layers all use sliding-window attention count 0 full-context KV. Interleaved MLA layers no longer count a V cache. SWA layers get their own KV cache size. Inkling 2 shortconv state and all-layer recurrent architectures (`inkling2`, `falcon_h1`, `zaya1`) are counted correctly. KV factor `f32` = 2.0 and `q8_1` = 0.5625. An embedded MTP head adds its F16 KV.
- **DSpark:** heads without a confidence head get `--spec-draft-p-min 0`, and their draft limit is capped to the block size. `-devd` is no longer emitted for a single GPU. A DSpark drafter is detected by its filename only when the tensor scan is incomplete.
- **Windows HIP with several GPUs:** the GPUs are reordered by `--device` (for example `ROCm1,ROCm0`), so the tensor split and the main GPU match.
- **Metadata scan:** `deepseek41` and `hy_v4_flash` are read lazily, as are `.ple.` / `.engram.` keys.
- **Verified llama.cpp build** for the Qwen4 MTP head and DFlash target hidden size: b13007.
- **Extra CLI flags as chips:** active flags appear as chips under the field. A click on a chip opens it in the flag browser, and × removes it. Quick pills toggle common flags (`--no-reasoning-preserve`, `--reasoning off`, `--spec-draft-p-min 0`, `--webui-mcp-proxy`, `--no-webui`, `--image-min-tokens 1024`). A *Clear* button and a count on *Browse flags… (N)* are added.
- **Flag browser with multi-select:** checkboxes, category pills, an *Active (N)* filter, clickable value pills for enum flags, an *Enable flag* switch, a chip bar of the selection and *Apply flags (N)*. Unknown or repeated flags are kept as they are.
- Inkling 2 profile and 27 new texts in all 9 languages from upstream 5.7.2.

### 5.7.7 - 2026-12-06

- **Flag browser: examples for `--override-tensor`:** the browser lists every flag from `llama-server --help`, but values such as `per_layer_token_embd=CPU` do not appear in the help, so a search for them found nothing. Pattern flags (`-ot` / `--override-tensor`, `--override-tensor-draft` / `--spec-draft-override-tensor`) now show ready-made values in an *Examples* list next to the value field: `per_layer_token_embd=CPU` (per-layer embeddings / Engram in RAM), `exps=CPU` (all MoE experts in RAM) and `token_embd=CPU`. The search also matches these values: typing `per_layer` finds `--override-tensor` and fills in the value, and *Insert flag* adds `--override-tensor per_layer_token_embd=CPU` to the extra CLI flags.

### 5.7.6 - 2026-12-05

- **A profile with all experts in RAM now gets its MoE cache:** when a profile or Expert values set `n-cpu-moe` (for example 41 for Qwen4-35B-A3B), the VRAM estimate still counted the experts at the layer count Auto had chosen (for example 24) as GPU-resident. The GPU therefore looked full, and the manual 6144 MiB device cache was dropped ("no safe VRAM headroom"). That gave about 11 tokens/s decoding instead of the 30-38 tokens/s possible with the cache. Before the cache decision, the expert bytes per layer are now moved between the VRAM and RAM estimates to match the `n-cpu-moe` that is actually used.

### 5.7.5 - 2026-12-05

- **A manual MoE cache now also wins over an `n-cpu-moe` value stored in a profile:** settings copied from another model, or saved while Auto was active, carry a fixed `n-cpu-moe` (for example 24). Together with *MoE cache: Manual* 6144 MiB both values cannot fit on a 16 GB GPU, and so far the cache was dropped. That left Qwen4-35B-A3B at about 12 tokens/s decoding (experts split, no cache). For Qwen4 the manual cache request now takes precedence: all experts go to the host, and the cache gets the VRAM. The `[MoE Cache]` log line says "overrides the pinned n-cpu-moe". Without a manual cache request, a set `n-cpu-moe` stays unchanged.

### 5.7.4 - 2026-12-05

- **A manual MoE device cache no longer makes Qwen4 slower:** with *MoE cache: Manual* and a device cache size such as 6144 MiB, Auto placement kept part of the experts on the GPU (for example `--n-cpu-moe 24`). The requested cache then no longer fitted and was dropped ("no safe VRAM headroom"), which left the slowest layout: experts split, no cache (about 12-13 tokens/s decoding with Qwen4-35B-A3B on a 16 GB GPU). A manual device cache request that does not fit now moves the experts to the host instead, as Auto cache mode already did, so the requested cache gets its VRAM (36-38 tokens/s measured). A request that already fits, and a hand-set `n-cpu-moe`, stay unchanged. The decision is logged as a `[MoE Cache]` line with "manual request".

### 5.7.3 - 2026-12-05

- **Split MoE models now get the same Auto placement as single-file models:** for split GGUFs (for example Unsloth `...-00001-of-00002.gguf`) AutoTuner did not know how many bytes the experts take per layer, because that is only read for single files. Split Qwen4 models therefore stayed on a static `--n-cpu-moe 24` without a GPU MoE cache. The scanner now reads the tensor tables of all parts (headers only) and adds up the expert bytes per layer. Qwen4-35B-A3B UD-IQ4_XS (2 parts) now starts with all experts in RAM and a 5.75 GiB MoE cache. Measured on an RTX 5060 Ti 16 GB, llama.cpp b13011, 4 runs each: decoding went from 17-20 to 36-38 tokens/s, and prompt processing went from 310-465 to 220-386 tokens/s. The metadata cache shared with the Python version is unchanged.

### 5.7.2 - 2026-12-05

Auto mode for Qwen4 (`qwen4exp`) now picks settings that match hand-tuned launches. Measured on an RTX 5060 Ti 16 GB with Qwen4-35B-A3B IQ4_XS, llama.cpp b13011 CUDA: at the same 250k context, prompt processing went from 40-70 to 200-310 tokens/s and decoding from 4-17 to 27-36 tokens/s. That is on par with a hand-tuned `-cmoe --moe-cache-mib 6144` launch, which measured 210-310 and 24-43 tokens/s (4 runs each, 2.6k-token prompt).

- **Correct compute-buffer estimate for Qwen4:** the old estimate assumed about 9 GB VRAM and 27 GB RAM for the QSA graph at 256k context and ubatch 512. llama.cpp actually needs about 1.7 GB VRAM and under 0.2 GB RAM (main and MTP context, measured). Because of the old figure, Auto fell back to ubatch 64, which made prompt processing several times slower when the experts are in RAM. Qwen4 now uses `-b 2048 -ub 512` (Low VRAM: ubatch 256). The context still fits the memory, with about 35 % headroom over the measured buffers.
- **All Qwen4 experts in RAM plus a large GPU MoE cache:** when the selected llama.cpp supports `--moe-cache-mib` and the MoE cache is on *Auto*, the VRAM of the GPU-resident expert layers goes to the MoE cache instead. AutoTuner then keeps all experts on the host, like `-cmoe`. A static split such as `--n-cpu-moe 26` without a cache measured 260-330 t/s prompt but only 12-13 t/s decode; all experts in RAM with a 6 GiB cache measured 200-310 and 27-36 t/s. AutoTuner only switches when the cache receives most of the freed VRAM. A *Manual* `n-cpu-moe`, a manual or disabled MoE cache, and every other architecture stay unchanged. The decision is logged as a `[MoE Cache]` line.
- **Engram / per-layer embedding selector:** a new row *Engram / Per-Layer Embeddings* under *Launch options* lists the `.gguf_file` and `.gguf` files in an `engram` folder (any capitalisation) next to the selected model, as "<quant> – <size>". The quant comes from the tensor type, or from the file name when the header has none. The chosen file is passed as `--ple <file>` (two separate arguments, so paths with spaces work); *None* passes nothing, and nothing is chosen automatically. Every file's `per_layer_token_embd.weight` is checked against the model's per-layer embedding width: files proven incompatible or damaged are shown but cannot be selected, and unverifiable files carry a ⚠ warning. The row is hidden when there is no candidate, and disabled when the selected llama-server does not list `--ple` (b13011 lists it as an alias of `--shard`). The choice is remembered per model and is also used by the benchmark and the CLI launcher. A saved file that is gone or has changed, a second different `--ple` in *Extra CLI flags* or the profile, or a runtime without `--ple` stop the launch with a clear message instead of substituting another file. Memory planning counts the selected table instead of the table embedded in the model (llama.cpp overrides it), so nothing is counted twice. The table is read lazily, so its effect on RAM use is an estimate and is marked as such in the preview. Files in an `engram` folder are no longer offered as models.

### 5.7.1 - 2026-12-05

Brings the changes of the original Auto-Tuner **5.6.9**, **5.7.0** and **5.7.1** (llama.cpp b12900, b12942 and v1.1.1 / b12977 audits) to the native edition.

- **New model profile Qwen4 (Alibaba):** official profile for Qwen4 checkpoints, starting with Qwen4-35B-A3B (1M native context, Q8_0 KV, Safe target with ubatch 64, official thinking sampling, `--jinja` and `--reasoning-preserve`, embedded MTP with draft max 2 / p-min 0.75 and `ngram-map-k4v`). Needs llama.cpp b12969+ (stable v1.1.1 / b12977). The Qwen3.8 Flash Next profile keeps the opaque `qwen4exp` preview GGUFs; `qwen4moe` names now go to Qwen4.
- **Qwen4 launch checks:** GGUFs with the `qwen4` pre-tokenizer (`tokenizer.ggml.pre`) and dense Qwen4 models (`qwen4exp` with `n_expert = 0`) are refused before launch on builds older than b12969, also when the file was renamed. Dense Qwen4 models are no longer treated as MoE.
- **Embedded MTP for official Qwen4:** `draft-mtp` is enabled for Qwen4 GGUFs (`tokenizer.ggml.pre = qwen4`). The older Qwen3.8 Flash Next MTP head and its `mtp-*.gguf` sidecar stay disabled (still crashing on b12977); the multi-stream DFlash refusal was re-checked on b12977 as well.
- **Vision projectors with generic names:** unrenamed Hugging Face / Unsloth projectors such as `mmproj-F32.gguf`, `mmproj-BF16.gguf` or `mmproj-F16.gguf` are paired automatically through their GGUF `general.name` (a different size such as 9B vs. 35B-A3B never pairs). Projectors named after the model keep priority; the mmproj list no longer marks a matching generic projector as incompatible.
- **New model profiles:** Amazon Ergo (1.1T-A55B MoE, 1M context, b12938+), Cloudflare Clef-Omni (30B-A3B multimodal decision model, b12920+, single-batch prompts for `/v1/systemone`), OVHaiLLM Olala v1.0 mini (Mamba-3 + differential TPA MoE; mainline llama.cpp cannot load it yet, so only a build that contains PR #33432 is accepted), OpenBMB MiniCPM5 MoE (b12847+) and Swiss AI Apertus / Apertus v1.5 (Apertus v1.5 output vocabulary needs b12898+). The Mellum profile now covers Mellum 2 / 2.1; Mellum 2.1 MTP (embedded or as a separate `-md` head) needs b11695+.
- **GLM-5.3-Flash unblocked:** the old gate that refused mainline llama.cpp is gone. `glm5-next` needs b11279+ (also for the `glm5v` vision projector), embedded MTP b11474+. GGUFs from the never-merged `glm5next` pull request (no hyphen) are refused with a clear message.
- **LFM3 with PrismML Hadamard weights** (`prism.hadamard.*`) needs b12884+.
- **Expert panel – new controls:** Llama Chat agent mode (`--ui-agent` / `--agent`), unified KV cache (`--kv-unified` / `--no-kv-unified`), backend sampling, full SWA cache, skip warmup, P2P tunnel (`--connect`), idle sleep (`--sleep-idle-seconds`), draft sampling and draft ubatch for speculative decoding, reasoning format (`--reasoning-format`) and the effort levels `xhigh` and `max`. Saved Extra CLI flags that set one of these options now show up in the matching control.
- **Browse flags…:** a new button next to *Extra CLI flags* lists every option the selected `llama-server` reports in its `--help`, with search, section filter and description, and inserts the chosen flag with its value.
- **Extra CLI flags keep quoted values together** (for example paths with spaces or JSON); all 158 remaining value-taking flags of llama.cpp b12900 and two-value flags such as `--control-vector-layer-range START END` are recognized, so merging and pruning for older builds never separates a flag from its values. Repeated `-r`, `-l` and `--dry-sequence-breaker` options are all kept.
- Support reports now also hide short `-hft` Hugging Face tokens.
- Updated translations for all languages (new profile notes and texts).
- Verified against the Python reference 5.6.6 with the 5.6.9, 5.7.0 and 5.7.1 changes applied: golden traces regenerated, plus new cases for every change above.

### 5.6.8 - 2026-11-29

- **MoE cache section (Expert panel):** `--moe-cache-mib` (VRAM device cache) and llama.cpp's new disk-backed `--moe-cache-host-mib` (RAM host cache that reads experts from the GGUF on demand, llama.cpp PR #33248) are planned together under one **MoE cache** section with *Auto*, *Manual* and *Off*. Auto sizes the device cache from the VRAM left after the normal placement and adds the host cache only when the experts kept in RAM put real pressure on memory, the GGUF is on local NVMe/SSD storage (never HDD, network or removable drives) and enough safe RAM remains (the OS keeps max(4 GiB, 10 %), automatic host cache at most 16 GiB / 25 % of RAM). Manual values are checked against the same VRAM/RAM limits and reduced with a log entry instead of failing. The existing GPU layers, `--n-cpu-moe`, tensor overrides and load mode stay unchanged.
- **Detected, not assumed:** support for both options comes from the selected llama.cpp binary's `--help`, never from a build number. A build without the host cache keeps the device cache; a build without either launches exactly as before. Free RAM, the model's storage and the binary are re-checked right before every launch, so a saved profile never forces an outdated size; the decision is logged as `[MoE Cache]` lines.
- **Q2_0 and Q2_1 KV cache (Q2_1 drafted as Q2_0M, llama.cpp PR #33243):** always selectable and listed first in the K/V-quant selectors (smallest types on top); Auto never chooses them. Q2_0 uses 18-byte, Q2_1 20-byte blocks of 64 elements (2.25 / 2.5 bpw). At launch a 2-bit type falls back only when the selected build does not list it for `--cache-type-k`/`-v` (Q4_0 → IQ4_NL → Q8_0 → F16, logged as a memory adjustment, before the MoE caches are sized); on backends other than CPU and Vulkan, which upstream implements, the choice is kept and a warning is logged. The same fallback applies to any saved KV type the current build cannot take. KV memory accounts for its 20-byte/64-element blocks (2.5 bpw).
- **Performance test included:** every measured candidate gets the same launch-time preparation as a normal start (KV type check, MoE device/host cache plan for its own placement), so the benchmark measures the command that is actually launched; the decisions are stored with each candidate and shown as a tooltip in the performance analysis.
- Storage detection for the model path: Windows via volume/IOCTL queries without administrator rights, Linux via sysfs (`rotational`, NVMe, removable), macOS best effort; network file systems are recognised on all three.

### 5.6.7 - 2026-11-28

- **Automatic update installation:** in **ℹ About**, *Install update* downloads the package that matches how AutoTuner is installed (Windows setup or portable ZIP, Linux .deb or portable archive, macOS app), checks it against the release's `SHA256SUMS.txt`, closes AutoTuner through the normal quit (running servers are asked about first), installs it and starts the new version. The Windows setup asks for administrator rights itself; the Linux .deb is installed with `pkexec apt-get`. A copy that was not installed from a release package (e.g. a build folder) only offers the release page. The last run is logged in `~/.autotuner/updates/install-update.log`.
- **Updates only when the release is ready:** a new version is reported only when its release contains the package for this system and that package can be downloaded; a tag whose release is still being built is no longer shown.
- CI: tests adjusted to the hosted runners (macOS message boxes have no title, the Windows runner is elevated).

### 5.6.6 - 2026-11-28

Brings the native edition to the state of the original Auto-Tuner **5.6.6** (upstream 5.6.5 and 5.6.6: llama.cpp b12608 and b12811 audits).

- **New model profiles:** Bonsai 2.5, Domyn Edge, Inkling 2 / Inkling 2 Mini, KRAFTON Raon-1 Mini and Raon-1 Nano, SenseNova-Loop, Zaya1; updated HY4, Kimi K3.1 and MiniMax M3 profiles.
- **New architectures:** Inkling 2 (`inkling2`, `inkling2_loop`), Raon-1 (`raon1`, `raon1nano`), SenseNova-Loop, Zaya1, Zonos3, HY4 Flash, Domyn Edge, Kokoro, Tiny-Voca and Moshi are recognised as MoE/hybrid models where they are, with the first llama.cpp build that loads them.
- **New projector types** (audio/TTS and vision, e.g. MageVL, Kimi K3.1, Inkling 2 V, Zonos3, Higgs Audio, VibeVoice ASR, Fish S2, YuE 2, MiniMax Music 3, VoxCPM2, Moshi, HY4 Flash) with their minimum llama.cpp build.
- **Launch checks:** early Inkling 2 Mini GGUFs (`inkling2.num_loops` layout) are refused with a clear message; Inkling 2 DSpark and DFlash2 drafters need b12720 / b12785; multi-stream DFlash drafters (e.g. Raon-1 Mini) are refused on mainline llama.cpp, which cannot load them yet; the Qwen3.8 Flash Next MTP head stays disabled (re-verified on b12811).
- **KV cache:** `f8_e4m3` (FP8) KV quantisation is sized and offered in the Expert panel.
- **Command line:** `--shard`/`--ple` (external GGUF shards), `--tts-voice`, `--tts-lang` and `--moe-cache-cpu-share` are recognised in extra arguments (repeatable `--shard` values are kept).
- Updated translations for all languages.
- Verified against the unchanged Python 5.6.6: all golden traces regenerated, plus new cases for every change above.

### 5.6.5 - 2026-11-28

- **About window:** new **ℹ About** button right after **⚙ Settings** in the toolbar (also behind Settings → "About AutoTuner" and the Windows title-bar menu). Shows name and version, the project and the original Auto-Tuner by DaWasteh, and links to the GitHub repository and the releases.
- **Update check:** *Check for updates* asks GitHub for the releases of this repository, without blocking the window. It reports "up to date", a new version with its release notes from this changelog, a release that is still being prepared, or the connection error. It reads the public Git tags and release files instead of the rate-limited GitHub API, sends nothing else and installs nothing.
- The window follows the selected AutoTuner theme (colours, fonts, icons), also when the theme is changed while it is open.
- Release builds: Linux and macOS test fixes for the hosted runners (Windows Server version string, temp folder symlinks on macOS, stable floating-point rounding on Apple Silicon).

### 5.6.4 - 2026-11-28

First release of the native C++20 / Qt 6 edition.

- **Packages for Windows, Linux and macOS:** setup and portable version for each platform (`.exe`/`.zip`, `.deb`/`.tar.gz`, `.dmg`/`.zip`), built and published by the new release workflow with SHA-256 checksums.
- **GUI (`AutoTuner`):** model scan with list/tree view and favourites, hardware detection, tuned preview, multi-server launch and stop, expert panel with setting profiles, GPU balance, tray icon, start at login, settings dialog with theme editor, profile export/import, control API with OpenAI-compatible proxy.
- **Performance test and report:** measured settings per model and hardware, HTML report and in-app analysis.
- **OCR workflow:** images, TIFF, PDF and Office documents through OCR models, in the GUI and with `autotuner-cli --ocr-*`.
- **Diagnostics:** metadata report, redacted support report, full GGUF metadata inventory (`autotuner-inspect metadata-report`).
- **Terminal launcher (`autotuner-cli`):** the complete `auto_tuner.py` workflow incl. `--diagnose` and the `--gui` log viewer; help and messages identical to the Python version.
- **Compatibility:** shares `~/.autotuner` (settings, favourites, metadata cache, benchmark results) with the Python build.
- Not yet included: the self-update functions.
