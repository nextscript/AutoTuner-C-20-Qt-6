# AutoTuner — C++20 / Qt 6 Edition

**A native C++20 and Qt 6 port of [DaWasteh's Auto-Tuner](https://github.com/DaWasteh/Auto-Tuner) for managing and optimizing local GGUF models with `llama.cpp`.**

AutoTuner helps you find local GGUF models, inspect your hardware, and configure `llama-server` without manually calculating every memory and performance parameter. This edition brings the original project's concept to a C++20 / Qt 6 application with a native desktop interface.

> [!IMPORTANT]
> **Credits and original project:** This project is an independent C++20 / Qt 6 port based on **[Auto-Tuner by DaWasteh](https://github.com/DaWasteh/Auto-Tuner)**. The original design, concepts, and upstream development belong to their respective authors. This port is not an official upstream release.

## Highlights

- **Native C++20 / Qt 6 application** — desktop interface built with Qt 6 instead of the original Python-based UI.
- **GGUF model discovery** — browse and select locally stored model files.
- **Hardware-aware configuration** — use information about available CPU, RAM, and GPU resources when preparing a model launch.
- **`llama.cpp` integration** — configure and launch local models through `llama-server`.
- **Performance-oriented tuning** — manage settings such as context length, KV cache, GPU offload, thread counts, and batch sizes.
- **Original Auto-Tuner workflow** — retains the purpose and core approach of the upstream project in a different application stack.

> **Feature availability:** The original Python project includes additional features and integrations. Support in this port depends on what has been implemented; do not assume complete feature parity with upstream.

## Technology

| Component | Technology |
| --- | --- |
| Language | C++20 |
| Desktop UI | Qt 6 |
| Model format | GGUF |
| Inference backend | [llama.cpp](https://github.com/ggml-org/llama.cpp) / `llama-server` |
| Project origin | [DaWasteh/Auto-Tuner](https://github.com/DaWasteh/Auto-Tuner) |

## Getting started

1. Obtain a build of this C++20 / Qt 6 edition from this repository's **Releases** page, if one is available, or build it from source using the instructions provided with this port.
2. Install or build a compatible `llama-server` from [llama.cpp](https://github.com/ggml-org/llama.cpp).
3. Open AutoTuner and configure the location of `llama-server` and your GGUF model directory.
4. Select a model, review its configuration, and launch it.

*Exact build instructions, system requirements, and supported operating systems should be documented according to this port's actual implementation.*

## Why a C++20 / Qt 6 port?

This edition focuses on a native desktop implementation, with the goal of reducing UI startup overhead and Python runtime dependencies. Actual startup speed, memory usage, and inference performance depend on the build and system configuration; the port itself does not inherently make model inference faster.

## Upstream project and attribution

This edition is based on the original open-source project:

**[DaWasteh / Auto-Tuner](https://github.com/DaWasteh/Auto-Tuner)**  
Original author: **DaWasteh**  
Original repository: https://github.com/DaWasteh/Auto-Tuner

For the original Python implementation, full upstream documentation, features, and development history, please visit the repository above.

## License

The original Auto-Tuner repository is distributed under the **MIT License**. If this port includes or adapts upstream source code, retain its applicable copyright and license notices and include the original license text alongside this port's license information. Check the `LICENSE` file in this repository for the exact terms governing this edition.

## Acknowledgments

Thanks to **DaWasteh** and the contributors to the original Auto-Tuner project, and to the developers of **llama.cpp** and **Qt**.
