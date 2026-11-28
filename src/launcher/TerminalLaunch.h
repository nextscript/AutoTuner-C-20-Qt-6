#pragma once
// Port of launcher.launch(): run llama-server attached to this terminal
// (inherited stdin/stdout/stderr) in its own process group, and turn Ctrl+C,
// SIGTERM, SIGHUP / console close into an orderly stop: CTRL_BREAK / SIGTERM
// to the group, kill after 10 s, a second Ctrl+C kills immediately (130).
// The child is never left running when this function returns.

#include <QList>
#include <QString>
#include <QStringList>

#include <utility>

namespace autotuner::launcher {

inline constexpr int kGracefulTimeoutSeconds = 10;

// launcher._quote (display only)
QString quoteArg(const QString &arg);

int launch(const QStringList &cmd, const QList<std::pair<QString, QString>> &envOverrides);

} // namespace autotuner::launcher
