// autotuner-cli: native replacement for `python auto_tuner.py` (terminal launcher).
//
// --gui (qt_log_viewer.py) needs a QApplication. Python creates it only when
// the server starts; Qt allows a single application object per process, so
// the choice is made here from argv: with --gui and a usable desktop session
// a QApplication is created and the log viewer registered, otherwise the
// launcher runs on a QCoreApplication and --gui falls back to terminal mode.

#include "launcher/AutoTunerApp.h"

#include <QCoreApplication>
#include <QStringList>

#include <memory>

#ifdef AUTOTUNER_HAVE_LOG_VIEWER
#include "gui/LogViewerWindow.h"

#include <QApplication>
#endif

namespace {

#ifdef AUTOTUNER_HAVE_LOG_VIEWER
// A QApplication aborts the process when it cannot reach a display.
bool desktopAvailable(QString *reason)
{
#if defined(Q_OS_WIN) || defined(Q_OS_MACOS)
    Q_UNUSED(reason);
    return true;
#else
    if (!qEnvironmentVariableIsEmpty("QT_QPA_PLATFORM") || !qEnvironmentVariableIsEmpty("DISPLAY")
        || !qEnvironmentVariableIsEmpty("WAYLAND_DISPLAY"))
        return true;
    *reason = QStringLiteral("no desktop session (DISPLAY and WAYLAND_DISPLAY are not set)");
    return false;
#endif
}
#endif

} // namespace

int main(int argc, char *argv[])
{
    QStringList raw;
    for (int i = 1; i < argc; ++i)
        raw << QString::fromLocal8Bit(argv[i]);
    std::unique_ptr<QCoreApplication> app;
#ifdef AUTOTUNER_HAVE_LOG_VIEWER
    QString reason;
    if (autotuner::launcher::guiRequested(raw) && desktopAvailable(&reason)) {
        app = std::make_unique<QApplication>(argc, argv);
        autotuner::launcher::setLogViewerRunner(&autotuner::gui::runLogViewer);
    } else {
        app = std::make_unique<QCoreApplication>(argc, argv);
        if (!reason.isEmpty())
            autotuner::launcher::setLogViewerRunner({}, reason);
    }
#else
    app = std::make_unique<QCoreApplication>(argc, argv);
#endif
    QCoreApplication::setApplicationName(QStringLiteral("autotuner-cli"));
    return autotuner::launcher::runAutoTuner(QCoreApplication::arguments().mid(1));
}
