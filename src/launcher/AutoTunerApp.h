#pragma once
// Port of auto_tuner.main(): the interactive / scripted terminal launcher.
//
// --gui: the Qt log viewer (qt_log_viewer.py) lives in the Widgets part of
// the build; autotuner-cli registers it with setLogViewerRunner() when a
// QApplication could be created. Without it --gui falls back to terminal
// mode like Python without PyQt6.
//
// Test/diagnostic hooks (environment):
//   AUTOTUNER_SYSTEM_JSON=<file>   use this SystemInfo JSON instead of detection
//   AUTOTUNER_TEST_STDIN_TTY=1     treat stdin as an interactive terminal

#include <QStringList>

#include <functional>

namespace autotuner::llama {
class ServerProcess;
}

namespace autotuner::launcher {

int runAutoTuner(const QStringList &argv);

// Runs the log-viewer event loop for a started server and returns the exit code.
using LogViewerRunner = std::function<int(llama::ServerProcess &)>;
void setLogViewerRunner(LogViewerRunner runner, const QString &unavailableReason = {});
const LogViewerRunner &logViewerRunner();
QString logViewerUnavailableReason();
// True when argv selects --gui (also as a unique prefix such as "--gu").
bool guiRequested(const QStringList &argv);

} // namespace autotuner::launcher
