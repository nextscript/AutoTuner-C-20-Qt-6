# Dependency audit

## Python dependencies (requirements.txt) and their native replacements

| Python package | Use in the original | Native replacement | Status |
|---|---|---|---|
| PyQt6 | entire GUI, QProcess, threads | Qt 6 (Core, Gui, Widgets, Network, Concurrent) | 🟡 Core/Concurrent in use, Widgets planned |
| PyYAML | `settings/*.yaml` | yaml-cpp 0.8.0 + custom PyYAML 1.1 scalar resolver (`profiles/YamlJson.cpp`) | ✅ |
| psutil | RAM, CPU, processes | `GlobalMemoryStatusEx`, `GetLogicalProcessorInformationEx`, `/proc/meminfo`, sysfs topology, `sysctl`/`host_statistics64` | ✅ RAM/cores (verified on real Windows hardware); process functions open |
| pywin32 (`win32com`, `pythoncom`) | Windows shortcuts/autostart, WMI | WMI via COM (`IWbemLocator`, `wbemuuid`) ✅, `IShellLink` planned | 🟡 |
| Pillow | image preprocessing in OCR | QImage / QImageReader (+ Qt Image Formats for TIFF/WebP; multi-page TIFF via an own IFD walker) | ✅ |
| PyMuPDF | PDF rendering in OCR | Qt PDF (`QPdfDocument`, PDFium, BSD-3) | ✅ |

## Python standard library → Qt / C++

| stdlib | Replacement |
|---|---|
| `json` | nlohmann::json 3.11.3 (`ordered_json`, keeps insertion order like Python) |
| `struct`, file access | custom bounded reader (`GgufReader.cpp`), QFile |
| `re` | QRegularExpression (PCRE2) |
| `hashlib` | QCryptographicHash |
| `subprocess`, `signal` | QProcess, `GenerateConsoleCtrlEvent` / `kill(-pgid)` |
| `threading`, `concurrent.futures` | QtConcurrent / QThreadPool |
| `http.server`, `http.client`, `urllib` | Qt HttpServer, QNetworkAccessManager (planned) |
| `socket`, `ipaddress`, `hmac`, `secrets` | QTcpServer/QHostAddress, QMessageAuthenticationCode, QRandomGenerator::system (planned) |
| `tempfile`, `shutil`, `os.replace` | QSaveFile, QTemporaryFile |
| `winreg`, `ctypes` | Win32 registry API ✅, NVML via `QLibrary` ✅ |
| `zipfile`, `plistlib` | planned (Qt-internal or QSettings format / minimal parser) |

## Native libraries

| Library | Version | Licence | Source | Purpose |
|---|---|---|---|---|
| Qt | 6.10.3 (tested; ≥ 6.5 required) | LGPLv3 / GPL / commercial | qt.io, installed via aqtinstall | Framework |
| Qt PDF | 6.10.3 | LGPLv3 (PDFium: BSD-3) | Qt add-on | OCR PDF rendering |
| Qt HttpServer | 6.10.3 | GPLv3 / commercial (**not LGPL**) | Qt add-on | Control API (planned). Clarify the licence before use; alternative: custom server on QTcpServer |
| nlohmann/json | 3.11.3 | MIT | GitHub tag `v3.11.3` (FetchContent) | JSON with ordering |
| yaml-cpp | 0.8.0 | MIT | GitHub tag `0.8.0` (FetchContent) | YAML |

Licence note: with dynamically linked Qt (LGPL), the Qt licence texts must be included and it must remain possible to replace the Qt DLLs. The project itself is licensed under MIT (`LICENSE`).

## Optional external programs (planned, detected transparently)

| Program | Purpose | Behaviour if missing |
|---|---|---|
| `llama-server` (+ `llama-diffusion-cli`) | inference, never reimplemented | cannot start, clear message (exit code 127/126 as in the Python launcher) |
| LibreOffice (`soffice`) | Office/OpenDocument → PDF in OCR | optional external program, found like Python (`soffice.com`/`soffice`/`libreoffice` on PATH, then `Program Files`); without it Office inputs fail with Python's message |
| `nvidia-smi`, `rocm-smi`, `vulkaninfo` | fallbacks for hardware detection (as in the original) | falls back to other sources, note in the diagnostics |
