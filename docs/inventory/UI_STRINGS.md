# UI string inventory (generated)

Every literal label/tooltip/title passed to a Qt widget call in the Python GUI modules.
Status column: `open` until the native GUI implements the element (none do yet).
Total: **249** UI elements.


## qt_launcher.py (243 elements)

| Line | Call | Text | Status |
|---:|---|---|---|
| 4521 | `setWindowTitle` | TurboQuant fork required | open |
| 4523 | `setText` | Turbo KV-cache formats are not available in mainline llama.cpp yet. | open |
| 876 | `QCheckBox` | Enable all | open |
| 902 | `QPushButton` | Add… | open |
| 903 | `QPushButton` | Edit… | open |
| 904 | `QPushButton` | Remove | open |
| 1045 | `setWindowTitle` | Settings | open |
| 1050 | `QLabel` | Appearance and application behaviour for this installation. Startup and notification-area options are disabled by defaul | open |
| 1058 | `QGroupBox` | Appearance | open |
| 1061 | `QLabel` | Theme: | open |
| 1095 | `QPushButton` | Reload | open |
| 1096 | `QPushButton` | Customise… | open |
| 1097 | `QPushButton` | Open folder | open |
| 1098 | `QPushButton` | About AutoTuner | open |
| 1132 | `QCheckBox` | Start after login | open |
| 1147 | `QCheckBox` | Start minimized after login | open |
| 1180 | `QCheckBox` | Hide on close | open |
| 1212 | `QCheckBox` | Debug mode (verbose AutoTuner log) | open |
| 1224 | `QGroupBox` | External control API | open |
| 1227 | `QLabel` | Use this loopback API to list AutoTuner models, switch the active model with saved settings, and proxy OpenAI-compatible | open |
| 1234 | `QCheckBox` | Enable local OpenAI-compatible control API | open |
| 1249 | `QLabel` | Port: | open |
| 1270 | `QLabel` | API key: | open |
| 1291 | `QPushButton` | Copy | open |
| 1292 | `QPushButton` | Regenerate | open |
| 1293 | `QPushButton` | Copy Pi setup | open |
| 1332 | `QGroupBox` | Performance profiles | open |
| 1335 | `QLabel` | Export or import measured per-model/performance-mode profiles. The portable bundle matches moved models by GGUF filename | open |
| 1343 | `QPushButton` | Export profiles… | open |
| 1344 | `QPushButton` | Import profiles… | open |
| 1445 | `QGroupBox` | Input files and folders | open |
| 1454 | `QPushButton` | Add files… | open |
| 1455 | `QPushButton` | Add folder… | open |
| 1456 | `QPushButton` | Remove selected | open |
| 1457 | `QPushButton` | Clear | open |
| 1468 | `QGroupBox` | Output and OCR options | open |
| 1472 | `QPushButton` | Browse… | open |
| 1486 | `setPlaceholderText` | all pages, or e.g. 1-3,5 | open |
| 1496 | `addItem` | Markdown (.md) | open |
| 1497 | `addItem` | Plain text (.txt) | open |
| 1507 | `QCheckBox` | Keep rendered/normalized page PNG files | open |
| 1508 | `QCheckBox` | Keep model grounding tags and bounding-box coordinates | open |
| 1512 | `QCheckBox` | Stop the OCR server when the job finishes | open |
| 1523 | `setText` | Start OCR | open |
| 1614 | `setWindowTitle` | AutoTuner OCR | open |
| 1619 | `QLabel` | Starting llama-server and loading the OCR model… | open |
| 1625 | `QPushButton` | Cancel OCR | open |
| 1631 | `setText` | Cancelling OCR and releasing resources… | open |
| 1710 | `setWindowTitle` | Performance test options | open |
| 1729 | `QGroupBox` | Context and validation | open |
| 1733 | `addItem` | Safe maximum for each model / build / mode (recommended) | open |
| 1736 | `addItem` | One fixed context (advanced) | open |
| 1755 | `setToolTip` | Used only in fixed-context mode. Each model is still clamped to its native or explicitly enabled YaRN limit. | open |
| 1765 | `addItem` | Standard test — 12.5% context | open |
| 1766 | `addItem` | Custom context percentage | open |
| 1786 | `setToolTip` | Custom prompt fraction. Its prompt is limited only by the selected context minus the 256-token decode window and safety  | open |
| 1797 | `QCheckBox` | Try the exact fixed context in the isolated test server | open |
| 1801 | `setToolTip` | Fixed mode normally clamps the request to the static safe estimate. This advanced option lets the private benchmark serv | open |
| 1808 | `QCheckBox` | Enable YaRN when context exceeds native context | open |
| 1813 | `QGroupBox` | llama builds (backend-specific profiles) | open |
| 1816 | `addItem` | Test only the active selected build | open |
| 1819 | `addItem` | Choose one or more installed builds | open |
| 1851 | `QLabel` | HIP, Vulkan, CPU, and other execution backends are measured independently. Results are saved as separate Perform profile | open |
| 1860 | `QGroupBox` | Performance modes (independent saved profiles) | open |
| 1871 | `QGroupBox` | Optional extended search | open |
| 1873 | `QCheckBox` | Tune MTP/draft n-max (adds draft-depth runs) | open |
| 1876 | `QCheckBox` | Test every compatible external drafter (Q4/Q8/BF16 etc.) | open |
| 1883 | `QCheckBox` | Try only best Settings from a stable Quick pass | open |
| 1888 | `setToolTip` | Opt-in conservative shortlist: baseline, top finalists, and thread/batch representatives are remeasured at the full work | open |
| 1899 | `QCheckBox` | Reset old measured data, then rerun all | open |
| 1902 | `setToolTip` | After final confirmation, atomically deletes all old Quick, Standard, and Custom evidence plus measured Perform backend  | open |
| 1910 | `QLabel` | All modes or all models can require many model reloads. Runs are strictly sequential; every completed model/mode/drafter | open |
| 2097 | `setWindowTitle` | Performance analysis | open |
| 2553 | `setWindowTitle` | AutoTuner performance test | open |
| 2564 | `QLabel` | Preparing deterministic candidates… | open |
| 2571 | `QPushButton` | Stop after Model | open |
| 2573 | `setToolTip` | Finish all remaining performance modes for the model currently being tested, save each one, then stop before the next mo | open |
| 2579 | `QPushButton` | Stop after Performance Mode | open |
| 2580 | `setToolTip` | Finish and save the active model/performance-mode run, then stop. | open |
| 2586 | `QPushButton` | Cancel performance test | open |
| 2595 | `setText` | Stop requested: finishing and saving all modes for the current model… | open |
| 2605 | `setText` | Stop requested: finishing and saving the active performance mode… | open |
| 2614 | `setText` | Cancelling and stopping the active benchmark server… | open |
| 4655 | `QPushButton` | ⚙ Auto | open |
| 4671 | `QPushButton` | ✎ Manual | open |
| 4689 | `QPushButton` | ⟲ Reset | open |
| 4706 | `QLabel` | ✓ saved | open |
| 4950 | `QCheckBox` | Parallel slots (--parallel / -np) | open |
| 4981 | `QCheckBox` | flash attention (-fa) | open |
| 4995 | `addItem` | auto (runtime/device default) | open |
| 4996 | `addItem` | none (normal reads) | open |
| 4997 | `addItem` | mmap | open |
| 4998 | `addItem` | mlock (without mmap, b10151+) | open |
| 4999 | `addItem` | mmap + mlock | open |
| 5000 | `addItem` | direct I/O | open |
| 5016 | `QCheckBox` | --jinja | open |
| 5030 | `QCheckBox` | --verbose | open |
| 5043 | `QCheckBox` | --metrics (/metrics) | open |
| 5057 | `QCheckBox` | --slots (/slots API) | open |
| 5086 | `QCheckBox` | RoPE scaling (YaRN) | open |
| 5285 | `QCheckBox` | Preserve reasoning history (--reasoning-preserve) | open |
| 5307 | `setPlaceholderText` | e.g. --chat-template-kwargs '{"reasoning_effort":"high"}' | open |
| 6321 | `QPushButton` | llama Builds | open |
| 6403 | `addItem` | Auto | open |
| 6448 | `QPushButton` | Open language folder | open |
| 6483 | `QPushButton` | ⬆ Update | open |
| 6497 | `QPushButton` | ⚙ Settings | open |
| 6511 | `QLabel` | CPU: — | open |
| 6512 | `QLabel` | VRAM: — | open |
| 6513 | `QLabel` | RAM: — | open |
| 6514 | `QLabel` | GPU: — | open |
| 6532 | `setPlaceholderText` | type to filter… | open |
| 6545 | `QPushButton` | ☷ List | open |
| 6559 | `QPushButton` | 🌳 Folders | open |
| 6623 | `setPlaceholderText` | Select a model to see its config… | open |
| 6650 | `addItem` | Auto | open |
| 6676 | `QPushButton` | Rename | open |
| 6678 | `setToolTip` | Rename the selected Custom profile for this model and performance mode. | open |
| 6692 | `QPushButton` | 🔧 Expert settings | open |
| 6704 | `QPushButton` | 🔍 Diagnose | open |
| 6716 | `QPushButton` | 🚀 Performance test | open |
| 6734 | `QPushButton` | 📊 Performance report | open |
| 6756 | `QGroupBox` | Launch options | open |
| 6816 | `QCheckBox` | Keep mmproj in RAM (--no-mmproj-offload) | open |
| 6831 | `QCheckBox` | n-gram speculative (ngram-mod) | open |
| 6846 | `QCheckBox` | Prompt caching (host RAM, -cram) | open |
| 6873 | `QCheckBox` | Thinking / Reasoning | open |
| 6930 | `setPlaceholderText` | AutoTuner status messages appear here. Server output is shown in the separate terminal window. | open |
| 7051 | `QPushButton` | ▾ Log | open |
| 7066 | `QPushButton` | 📄 OCR… | open |
| 7082 | `QPushButton` | ▶ Launch | open |
| 7098 | `QPushButton` | ■ Stop | open |
| 7112 | `QPushButton` | ■ Stop all | open |
| 8207 | `setWindowTitle` | About AutoTuner | open |
| 8236 | `setToolTip` | AutoTuner | open |
| 8238 | `QAction` | Show AutoTuner | open |
| 9185 | `addItem` | Auto | open |
| 10375 | `setText` | Prompt caching (host RAM, -cram) | open |
| 11433 | `QLabel` | Support report creates a redacted, shareable system/model summary. Full metadata scans every GGUF header (including draf | open |
| 11442 | `QPushButton` | Save support report | open |
| 11443 | `QPushButton` | Scan all model metadata… | open |
| 11484 | `question` | Support report saved | open |
| 11516 | `question` | Scan every GGUF header? | open |
| 11565 | `question` | Metadata report complete | open |
| 11578 | `warning` | Metadata scan failed | open |
| 12736 | `question` | Start real performance test? | open |
| 13551 | `warning` | Performance test failed | open |
| 14325 | `setWindowTitle` | OCR complete | open |
| 14355 | `critical` | OCR failed | open |
| 14386 | `critical` | OCR could not start | open |
| 1198 | `setText` | Hide on close (unavailable) | open |
| 1474 | `QLabel` | Output folder: | open |
| 1482 | `QLabel` | Prompt: | open |
| 1498 | `QLabel` | PDF pages: | open |
| 1500 | `QLabel` | Render: | open |
| 1502 | `QLabel` | Max tokens/page: | open |
| 1504 | `QLabel` | Format: | open |
| 1574 | `warning` | OCR | open |
| 1577 | `warning` | OCR | open |
| 1580 | `question` | Empty OCR prompt | open |
| 1731 | `QLabel` | Context policy: | open |
| 1747 | `QLabel` | Fixed context: | open |
| 1760 | `QLabel` | Test workload: | open |
| 1778 | `QLabel` | Custom context: | open |
| 1928 | `setText` | Prepare performance test | open |
| 1996 | `information` | Select a mode | open |
| 2001 | `information` | Select a llama build | open |
| 2151 | `QPushButton` | Open detailed HTML report | open |
| 2393 | `QLabel` | No saved results for this test yet. Run this test type from Performance test; results for the other tile remain untouche | open |
| 6311 | `QLabel` | Fork: | open |
| 6335 | `QLabel` | Performance: | open |
| 6366 | `QLabel` | Mode: | open |
| 6389 | `QLabel` | GPU: | open |
| 6433 | `QLabel` | Language: | open |
| 6461 | `QLabel` | Font: | open |
| 6530 | `QLabel` | Filter: | open |
| 6647 | `QLabel` | Settings profile: | open |
| 6772 | `QLabel` | mmproj: | open |
| 6799 | `QLabel` | draft: | open |
| 6968 | `QLabel` | Host: | open |
| 6983 | `QLabel` | Base port: | open |
| 7001 | `QLabel` | Offset: | open |
| 7037 | `QLabel` | Server: | open |
| 8152 | `warning` | External control API | open |
| 8697 | `addItem` | not found | open |
| 9365 | `warning` | Rename profile | open |
| 9729 | `warning` | AutoTuner update failed | open |
| 9750 | `information` | AutoTuner update | open |
| 9757 | `information` | AutoTuner update | open |
| 9761 | `warning` | AutoTuner update failed | open |
| 10126 | `warning` | Expert Settings einfügen | open |
| 11214 | `information` | No model selected | open |
| 11399 | `information` | No model selected | open |
| 11512 | `information` | Metadata scan | open |
| 11591 | `information` | Select a model | open |
| 12241 | `information` | Performance test | open |
| 12248 | `information` | Performance test | open |
| 12253 | `warning` | Stop running servers first | open |
| 12269 | `information` | Hardware refresh in progress | open |
| 12282 | `information` | Model is not benchmarkable | open |
| 12293 | `warning` | Performance test | open |
| 12321 | `warning` | No llama build found | open |
| 13641 | `setText` | RAM/VRAM: shared physical pool | open |
| 13687 | `setText` | GPU: none | open |
| 14064 | `information` | OCR | open |
| 14067 | `information` | OCR | open |
| 14072 | `warning` | OCR projector required | open |
| 14082 | `warning` | Legacy Unlimited-OCR projector | open |
| 14107 | `critical` | llama.cpp build too old | open |
| 14116 | `warning` | Could not verify llama.cpp build | open |
| 14196 | `critical` | OCR preparation failed | open |
| 14972 | `warning` | llama-diffusion-cli not found | open |
| 14996 | `information` | Empty prompt | open |
| 15200 | `setText` | ▾ Log | open |
| 15205 | `setText` | ▸ Log | open |
| 15545 | `information` | Update in progress | open |
| 15565 | `information` | Metadata scan in progress | open |
| 15588 | `warning` | Notification area unavailable | open |
| 15612 | `question` | Performance test still running | open |
| 15657 | `question` | OCR still running | open |
| 15729 | `question` | Servers still running | open |
| 8021 | `warning` | Theme files ignored | open |
| 8087 | `information` | Profiles exported | open |
| 8090 | `warning` | Profile export failed | open |
| 8106 | `information` | Profiles imported | open |
| 8109 | `warning` | Profile import failed | open |
| 8123 | `critical` | Autostart | open |
| 8159 | `warning` | External control API | open |
| 11413 | `warning` | Diagnostics module missing | open |
| 11451 | `setText` | Metadata scan running… | open |
| 11478 | `warning` | Support report failed | open |
| 11502 | `information` | Metadata scan | open |
| 12681 | `information` | Performance results are up to date | open |
| 12689 | `warning` | No performance tests prepared | open |
| 12761 | `critical` | Rerun reset failed | open |
| 13650 | `setText` | VRAM: no GPU | open |
| 14953 | `warning` | Diffusion unavailable | open |
| 15629 | `warning` | Performance test is still stopping | open |
| 15676 | `warning` | OCR is still stopping | open |
| 8041 | `warning` | Theme exists | open |
| 8049 | `warning` | Could not save theme | open |
| 8063 | `warning` | Theme folder | open |
| 9001 | `addItem` | not found | open |

## theme_dialog.py (4 elements)

| Line | Call | Text | Status |
|---:|---|---|---|
| 84 | `setWindowTitle` | Customize theme | open |
| 96 | `QCheckBox` | Use system font | open |
| 97 | `QCheckBox` | Use fixed-width font | open |
| 220 | `warning` | Invalid theme | open |

## qt_log_viewer.py (2 elements)

| Line | Call | Text | Status |
|---:|---|---|---|
| 27 | `setWindowTitle` | AutoTuner — llama-server log | open |
| 46 | `QAction` | Stop Server | open |

## localization.py (0 elements)

| Line | Call | Text | Status |
|---:|---|---|---|

