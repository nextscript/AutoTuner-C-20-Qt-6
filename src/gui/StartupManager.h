#pragma once
// Port of startup_manager.py: per-user login autostart (Windows Run key,
// freedesktop autostart entry, macOS LaunchAgent) with the --autostart marker.

#include <QString>
#include <QStringList>

#include <stdexcept>

namespace autotuner::gui::startup {

inline const QString kAppName = QStringLiteral("AutoTuner");
inline const QString kAutostartArgument = QStringLiteral("--autostart");

struct AutostartError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

QString platformName();
QStringList launchArguments();
QStringList registrationArguments();
bool isAutostartEnabled();
void setAutostartEnabled(bool enabled); // throws AutostartError
bool refreshAutostartRegistration();

// subprocess.list2cmdline
QString list2cmdline(const QStringList &args);
// _desktop_exec_quote / _linux_exec_line
QString desktopExecQuote(const QString &value);
QString linuxExecLine(const QStringList &arguments);

} // namespace autotuner::gui::startup
