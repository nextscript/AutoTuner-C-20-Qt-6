# Übergabe: nächste Sitzung der C++20/Qt-6-Portierung

Stand: 2026-11-28. Das Projekt ist in ein eigenes Repo umgezogen (siehe unten), danach wurde Etappe 6i (Performance-Bericht) abgeschlossen.
Grundlage bleibt `../Auto-Tuner/AUTO_TUNER_CPP20_QT6_PORTIERUNG.md` (Regeln: keine Python-Dateien ändern, kein Python zur Laufzeit, Parität inkl. Fehlerpfade, keine Stubs, Benutzerdaten in `~/.autotuner` kompatibel, ehrliche Messungen).

## 0. Eigenständiges Repo (seit 2026-11-28)

- Das Projekt liegt in `C:\GithubRepo\AutoTuner-C-20-Qt-6` (Remote `nextscript/AutoTuner-C-20-Qt-6`, Branch `main`). Die Historie bis 6h steckt in `../Auto-Tuner`, Branch `native-cpp-port`, Ordner `native-cpp/`.
- Die Python-Referenz liegt in `../Auto-Tuner`. Alle Python-Zeilennummern unten beziehen sich auf dieses Repo.
- `resources/` spiegelt `settings/*.yaml`, `assets/` (Themes, Sprachen, Icons), und `LICENSE` (als `LICENSE-upstream.txt`) aus dem Python-Repo. Die Version ist eigenständig: `project(VERSION 5.6.4)` in `CMakeLists.txt` (Startwert laut Nutzer 5.6.4, wird nicht mehr aus `autotuner_version.py` übernommen). `test_launcher` setzt in den Aufzeichnungen die aufgezeichnete Python-Version (`app_version`, Standard 5.6.4) auf die eigene um. Abgleich mit `python scripts/sync_upstream_resources.py` (`--check` vergleicht nur). CMake-Variable `AUTOTUNER_RESOURCE_ROOT`, Define `AUTOTUNER_RESOURCE_ROOT_DIR`.
- Golden-Generatoren `tests/parity/generate_*_golden.py` und `scripts/generate_inventory.py` finden das Python-Repo über `tests/parity/python_repo.py` (Umgebungsvariable `AUTOTUNER_PYTHON_REPO`, sonst `../Auto-Tuner`).
- `test_launcher` kopiert die GGUF-Fixtures in einen Ordner, dessen Pfad genau so lang ist wie der aufgezeichnete. Die Vorschau bricht bei 100 Spalten um, deshalb hängt das Ergebnis von der Pfadlänge ab. Neue Aufzeichnungen speichern dafür `models_path`.
- CI: `.github/workflows/ci.yml` (Windows/Linux/macOS, aus `native-cpp.yml` übernommen). Ob die Pipeline auf GitHub grün läuft, ist noch nicht geprüft.

## 1. Was fertig ist

| Etappe | Commit | Inhalt |
|---|---|---|
| 1–5 | bis `0e96c54` | GGUF, Profile, Settings, Hardware, `tuner.py` komplett (`compute_config`, `build_command`, Diffusion), Terminal-Launcher `autotuner-cli` inkl. `--diagnose`, Inspektionswerkzeug `autotuner-inspect` |
| 6a | `fd0a804` | GUI-Fundament: Sprache, Themes, TerminalProcess, ServerProbe, SingleInstance, Autostart |
| 6b | `22cacab` | `AutoTuner.exe`: Hauptfenster-Kern (Forks, Scan, Liste/Baum, Favoriten, Setting-Profile, Vorschau, Diagnose, Multi-Server-Launch/Stop, GPU-Balance, Health/Slots) |
| 6c | `4effe67` | Expert-Panel (Auto/Manual, Cascade, Autosave in Custom-Slots, Reset), Kopieren/Einfügen von Experteneinstellungen |
| 6d | `814e73e` | Tray-Icon (Hide-on-close, Login-Start im Tray) und Control-API (`control_api.py` komplett inkl. OpenAI-Proxy mit SSE, Discovery-Datei) |
| 6e | `88831e4` | Theme-Editor (`theme_dialog.py`) |
| 6f | `472a62f` | Windows-Packaging: `AutoTuner-<v>-win64-Portable.zip` und `-Setup.exe` (NSIS) |
| 6g | siehe `git log` | Einstellungsdialog `gui/SettingsDialog` (Appearance mit Theme-Editor, Login-Start, Start minimiert, Hide on close, Debug-Modus, Control-API, Profil-Export/-Import, About) über „··· → ⚙ Settings“; Windows-Systemmenü (About/Settings über „Schließen“) und HWND-Icons; Export/Import von Performance-Profilen in `AppSettings` (Golden-Trace) |
| 6j | siehe `git log` | OCR: `src/ocr/OcrWorkflow.*` (Bibliothek `autotuner_ocr`, Qt PDF + QImage, TIFF-Seitenkette selbst, LibreOffice optional), `--ocr-*` in `autotuner-cli`, `gui/OcrDialogs`, `MainWindowOcr.cpp`; `test_ocr` (19 Jobs identisch zu Python gegen `fake_llama_server`, 8/8 Mutationen erkannt), 10 OCR-Transkripte in `test_launcher`, GUI-Tests in `test_benchmark_gui`. Doku aktualisiert (Abweichungen in FEATURE_MATRIX). **Offen:** CI-Module `qtpdf qtimageformats` ungeprüft; echter Lauf mit OCR-Modell und GUI-OCR mit Server vom Nutzer zu prüfen |
| 6k | siehe `git log` | Support-Bericht `diagnostics/SupportReport.*` (Schwärzung, Log-Ende, Hardware-Block) und Metadaten-Inventar `diagnostics/MetadataInventory.*` (`get_metadata.py`, `autotuner-inspect metadata-report`); Diagnose-Dialog mit Hinweis, "Save support report" und "Scan all model metadata…" (Hintergrund-Thread, Statuszeile, Schließsperre); `py::decodeUtf8Replace` (Python-genaue U+FFFD-Ersetzung); `test_support` (10/10 Mutationen erkannt), GUI-Test in `test_benchmark_gui`; echtes Inventar über 70 Modelle byte-identisch (Python 5,6 s, nativ 0,18 s) |
| 6l | siehe `git log` | Log-Viewer `gui/LogViewerWindow` (Bibliothek `autotuner_logviewer`) und `autotuner-cli --gui` (QApplication nur bei `--gui`, sonst Terminal-Rückfall); `--help` jetzt identisch zu Python (3.13-Metavar-Format behoben); `test_log_viewer`, 5 `--gui`-Transkripte (4/4 Mutationen erkannt); echter Lauf mit `fake_llama_server` |
| 6i | siehe `git log` | Performance-Bericht: `src/report/PerformanceReport.*` (HTML byte-identisch zu `performance_report.py`, öffentliche Variante mit Pfad-Schwärzung und Validator, Schreiben nach `<data>/reports`), Filter `performanceRecordsForModel`, Dialog `gui/PerformanceAnalysisDialog`, Button „📊 Performance report“ (`MainWindow::showPerformanceAnalysis`), `autotuner-inspect report`; in `PyCompat`: `casefold` (volle Unicode-Faltung, Tabelle aus Python), `repr`/`strFull` für Listen und Dicts, `less` (Codepunkt-Vergleich), `htmlEscape` |
| 6h | siehe `git log` | Performance-Test: Engine `src/tuning/Benchmark.*` (Bibliothek `autotuner_bench`), Ergebnis-Speicherung in `AppSettings`, Planung `gui/BenchmarkPlan`, Dialoge `gui/PerformanceDialogs`, Ablauf `MainWindowBenchmark.cpp`, `measuredSnapshotMatchesEnvironment` echt, `autotuner-inspect benchmark`; Graceful Stop von llama-server ohne eigene Konsole repariert |

Tests: 29 CTest-Suites, alle grün (`scripts\build-windows.cmd ci`).
Echt geprüft: Launch/Stop eines llama-server aus der GUI; Control-API Ende-zu-Ende (Switch → llama-server → Chat-Antwort über den Proxy → Stop); Portable.zip entpackt mit PATH ohne Qt/Python.

## 2. Offene Punkte (in empfohlener Reihenfolge)

Zeilennummern beziehen sich auf den aktuellen Python-Stand in `../Auto-Tuner`.

1. **Messpunkte** (erledigt am 2026-11-28, Zahlen in `docs/PERFORMANCE.md` und `docs/TEST_REPORT.md`):
   - Einstellungen: Die Migrationsprüfung liest die Datei nur noch bei echten Altdateien. Lesende Getter nutzen unveränderliche Snapshots (`shared_ptr<const Json>`) statt Kopien. Bericht als Prozess 0,178 s statt 0,349 s (Python 0,225 s). Rest: `ordered_json` parst 6 MB in ≈ 99 ms, CPython in 21 ms. Nur bei Bedarf weiter optimieren (SAX-Parser direkt in `ordered_json`).
   - Benchmark: Der Abstand von ≈ 1,5 s pro Kandidat lag am Verbindungsaufbau. `QTcpSocket::connectToHost` bekommt unter Windows die TCP-Wiederholung nach einem abgelehnten SYN nicht mit und lief jedes Mal in den 2-s-Timeout. `httpRequest` verbindet sich jetzt wie `socket.create_connection`. Echter Lauf: 58,8 s nativ gegen 58,1 s Python (vorher 67,0 s).
   - Prüfen, ob andere Stellen `QTcpSocket::connectToHost` gegen einen gerade startenden Server nutzen. Der Control-API-Proxy verbindet sich nur zu laufenden Servern. `ServerProbe` nutzt 300 ms Timeout wie Python (dort greift die Wiederholung ebenfalls nicht), also kein Unterschied.
5. **Update-Funktionen** (auf Wunsch des Nutzers ganz ans Ende gestellt; er möchte dort etwas ändern, also vor dem Portieren nachfragen): `_UpdateWorker` (`qt_launcher.py:2811`), `_BinaryUpdateWorker` (`:3371`), `_start_update` (`:9630`).
   - Netzwerk nur mit Timeouts, keine Telemetrie, atomarer Austausch.
   - Für das native Paket muss das Update-Ziel neu definiert werden (Portable.zip/Setup.exe statt PyInstaller-EXE). Das gehört in DATA_COMPATIBILITY.
   - Der Update-Button gehört in „···“ vor „⚙ Settings“ (Python-Reihenfolge).
6. **Abschluss**:
   - Inventar aktualisieren (`scripts/generate_inventory.py`, PORTED-Mapping). Bisher sind nur `performance_report` und die Bericht-Symbole von `qt_launcher` eingetragen (529/1283). Die GUI-Ports aus 6a–6h (Hauptfenster, Expert-Panel, Tray, Control-API, Einstellungen, Benchmark) fehlen dort noch.
   - Messreihe Python vs. nativ nach Abschnitt 8 der Anleitung (Kaltstart, Idle-RSS, CPU-Leerlauf, GUI-Reaktionszeit) in `docs/PERFORMANCE.md`.
   - Screenshot-Vergleich Alt/Neu in `docs/UI_PARITY.md`. Achtung: Die eigenen Testscreenshots zeigen die Modellliste und Hardware des Nutzers, also nicht unbearbeitet ins Repo.
   - Linux (AppImage/deb) und macOS (.app/.dmg) packen, CI-Matrix (GitHub Actions).

## 3. Noch vom Nutzer zu prüfen (nicht automatisch getestet)

- **Setup.exe** einmal installieren/deinstallieren. Es fordert Adminrechte an und wurde deshalb nicht automatisch ausgeführt. Prüfen: Startmenü-Verknüpfung, Checkbox „Create a desktop shortcut“ auf der Seite „Install Options“ (an/aus), Icon, Start ohne Qt im PATH, Deinstallation lässt `~/.autotuner` unberührt.
- **Einstellungsdialog** („··· → ⚙ Settings“ und Rechtsklick auf die Titelleiste → „Settings…“/„About AutoTuner“): Theme wechseln (Vorschau), Cancel stellt es zurück; Customise… → Farben ändern, speichern; Hide on close an → Fenster schließen → Tray-Icon, Doppelklick stellt wieder her, Tray-Menü „Quit“ beendet; Control-API an → „Copy Pi setup“ einfügen und prüfen; Export profiles… → Datei ansehen, Import profiles… derselben Datei.
- **Fenster-Icon** in Taskleiste und Alt-Tab (scharf in 16/32 px).
- **OCR mit echtem Modell** (auf dem Rechner liegt keins, z. B. GLM-OCR mit mmproj): in der GUI Modell wählen → „📄 OCR…“ → Bild/PDF hinzufügen → Start OCR; Fortschritt, Ergebnisdialog, „Open output folder“; einmal „Cancel OCR“ während einer Seite (kein llama-server darf übrig bleiben). Im Terminal: `autotuner-cli --model GLM-OCR --ocr-input <datei> --non-interactive`.
- **Performance-Bericht in der GUI**: Modell mit gespeicherten Läufen wählen → „📊 Performance report“ → drei Kacheln (Quick pass, Standard, Custom), Balken, Kandidaten-Tabellen; „Open detailed HTML report“ öffnet den Browser. Der Bericht liegt in `~/.autotuner/reports/` (plus `performance-report-latest.html`).
- **Performance-Test in der GUI**: Modell wählen → „🚀 Performance test“ → Quick pass, ein Modus → Fortschritt, Ergebnisdialog, danach zeigt „Settings profile“ den Perform-Slot. Einmal „Cancel performance test“ und einmal „Stop after Performance Mode“ ausprobieren; danach darf kein llama-server übrig sein (Task-Manager). Es darf kein Konsolenfenster aufpoppen.

## 4. Arbeitsweise und Fallstricke (aus dieser Sitzung)

- Bauen und testen: `scripts\build-windows.cmd ci`. Einzeltest: `PATH="/c/Qt/6.10.3/msvc2022_64/bin:$PATH" build/ci/<test>.exe -o "$TEMP/t.txt,txt"`.
- Pakete: `scripts\package-windows.cmd` (Release-Preset, Tests, CPack).
- **Kein blinder Mausklick auf dem Desktop** des Nutzers. Der Klick landete einmal in seinem Terminal. GUI-Verhalten stattdessen mit QtTest prüfen (Muster: `tests/unit/test_expert_panel.cpp`) oder über die Control-API per HTTP.
- GUI-Tests unter Windows **nicht** auf `QT_QPA_PLATFORM=offscreen` zwingen. Im Build-Ordner liegt nur `platforms/qwindows.dll`, sonst erscheint der Dialog „no Qt platform plugin could be initialized“.
- Tests, die abstürzen könnten, mit `std::set_terminate`-Handler versehen (siehe `test_expert_panel.cpp`). Sonst blockiert der Windows-Fehlerdialog.
- **Bash-Heredocs** verfälschen `\n`, `\r` und `\u…` in C++-Strings (Zeilenumbrüche, CR in `build\release`). Für Codeänderungen das Edit-Tool nehmen oder ein Python-Skript per Write in den Scratchpad legen und ausführen.
- MSVC `/W4 /WX`: keine Variablen namens `data` in QWidget-Methoden (C4458), keine Makro-Namen `small`/`slots`.
- In MainWindow-Methoden `gui::tr(QString)` statt `tr(...)` verwenden: `QObject::tr` verdeckt die globale Funktion.
- `resourceDir()` findet nur **Ordner**. Dateien als `QDir(resourceDir("assets")).filePath(...)` auflösen.
- `ControlApiServer` immer per `std::make_shared` anlegen: Verbindungs-Threads halten ihn am Leben.
- Commit-Autor: `git -c user.name=Stavr -c user.email=<Nutzer-Mail> commit`, Trailer `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Die Mail ist privat und darf nicht an externe Dienste gehen.
- Der Nutzer möchte Ergebnisse pro Etappe, keine Zwischenschritte.
- `autotuner-inspect benchmark <model.gguf> --llama BIN [--target T] [--type fast|quick|custom] [--max-candidates N]` führt einen echten Lauf ohne GUI und ohne Schreibzugriff auf die Einstellungen aus. Der Python-Gegenlauf geht über `model_benchmark.BenchmarkRunner` mit denselben Limits.
- Qt startet Kindprozesse von Programmen ohne Konsole mit `CREATE_NO_WINDOW`. `GetConsoleWindow()` ist auch bei fensterlosen Konsolen (mintty) leer; ob eine Konsole existiert, prüft `GetConsoleCP() != 0`.
- Golden-Generatoren mit Python-Repo-Import (`generate_report_golden.py`, `generate_gui_golden.py`) setzen `QT_QPA_PLATFORM=offscreen` selbst. Für JSON mit Umlauten `python -X utf8` verwenden (Konsolen-Codepage).
- `scripts/generate_report_css.py` kopiert das CSS aus `performance_report.py` nach `src/report/PerformanceReportCss.inc` (MSVC: höchstens 16 KB pro String-Literal). `scripts/generate_casefold_table.py` erzeugt `src/core/CaseFoldTable.inc`. Beide `.inc` sind per `.gitattributes` auf LF festgelegt.
- Unter Windows meldet `QTcpSocket` weder eine Ablehnung (geschlossener Port) noch eine spät erfolgreiche Verbindung. Für Verbindungen zu gerade startenden Servern `connectLoopback` in `Benchmark.cpp` nehmen.
- `QString out(QChar(x));` ist eine Funktionsdeklaration (Most Vexing Parse). Geschweifte Klammern nehmen.
- GUI-Abläufe mit modalen Dialogen lassen sich ohne Maus testen: `MainWindow(..., startBackground=false)`, Button per `click()`, den Dialog per Timer über `QApplication::activeModalWidget()` steuern (Muster: `tests/unit/test_settings_dialog.cpp`).

## 5. Bekannte, dokumentierte Abweichungen (Auswahl)

- Control-API: Request-Header und -Body werden mit 60-s-Timeout gelesen (Python wartet unbegrenzt). HTML-Fehlerseiten gibt es nur für 400/414/431/501.
- Profil-Export: Reihenfolge der `modes` je Modell stabil statt (wie in Python) zufällig; Fehlertexte nach „Could not read profile bundle:“ stammen von Qt/nlohmann.
- Weitere Abweichungen: `docs/FEATURE_MATRIX.md` (Abschnitt Abweichungen) und `docs/TEST_REPORT.md`; gefundene Python-Bugs D-HW-1 und D-RES-1 sind bewusst beibehalten.
