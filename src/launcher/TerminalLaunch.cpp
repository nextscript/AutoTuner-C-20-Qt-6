// Port of launcher.py. Messages are printed with plain print() in Python
// (not the ASCII-normalised TUI print), so they are written unchanged here.

#include "launcher/TerminalLaunch.h"

#include "launcher/Terminal.h"

#include <QDeadlineTimer>
#include <QFileInfo>
#include <QProcess>
#include <QProcessEnvironment>
#include <QStandardPaths>

#ifdef Q_OS_WIN
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <csignal>
#  include <sys/types.h>
#  include <unistd.h>
#endif

namespace autotuner::launcher {

namespace {

void out(const QString &line)
{
    Console::instance().write(line + QLatin1Char('\n'));
    Console::instance().flush();
}

void terminateGroup(QProcess &proc)
{
    if (proc.state() == QProcess::NotRunning)
        return;
#ifdef Q_OS_WIN
    GenerateConsoleCtrlEvent(CTRL_BREAK_EVENT, DWORD(proc.processId()));
#else
    ::kill(-pid_t(proc.processId()), SIGTERM);
#endif
}

void forceKill(QProcess &proc)
{
    if (proc.state() == QProcess::NotRunning)
        return;
#ifdef Q_OS_WIN
    proc.kill();
#else
    ::kill(-pid_t(proc.processId()), SIGKILL);
#endif
}

// _poll_wait: true when the child exited before the deadline. Ctrl+C during
// the wait is reported through `interrupted`.
bool pollWait(QProcess &proc, int milliseconds, bool *interrupted)
{
    QDeadlineTimer deadline(milliseconds);
    while (!deadline.hasExpired()) {
        if (proc.waitForFinished(int(std::min<qint64>(250, std::max<qint64>(10, deadline.remainingTime())))))
            return true;
        if (proc.state() == QProcess::NotRunning)
            return true;
        if (interrupted && Console::instance().takeInterrupt()) {
            *interrupted = true;
            return false;
        }
    }
    return proc.state() == QProcess::NotRunning;
}

int exitCodeOf(const QProcess &proc)
{
    // Python's returncode: the raw process exit status (on Windows e.g.
    // 0xC000013A after CTRL_BREAK, on POSIX -signal for a signalled child).
#ifdef Q_OS_WIN
    return proc.exitCode();
#else
    if (proc.exitStatus() == QProcess::CrashExit)
        return -SIGTERM;
    return proc.exitCode();
#endif
}

} // namespace

QString quoteArg(const QString &arg)
{
    if (arg.isEmpty())
        return QStringLiteral("\"\"");
    if (arg.contains(QLatin1Char(' ')) || arg.contains(QLatin1Char('\t')) || arg.contains(QLatin1Char('"'))
        || arg.contains(QLatin1Char('\''))) {
        QString escaped = arg;
        escaped.replace(QLatin1Char('"'), QStringLiteral("\\\""));
        return QLatin1Char('"') + escaped + QLatin1Char('"');
    }
    return arg;
}

int launch(const QStringList &cmd, const QList<std::pair<QString, QString>> &envOverrides)
{
    QStringList shown;
    for (const QString &c : cmd)
        shown << quoteArg(c);
    out(QStringLiteral("\n[AutoTuner] Starting:\n  %1\n").arg(shown.join(QLatin1Char(' '))));
    for (const auto &[k, v] : envOverrides)
        out(QStringLiteral("[AutoTuner] Env: %1=%2").arg(k, v));

    Console &console = Console::instance();
    console.installInterruptHandler();
    (void)console.takeInterrupt();

    QProcess proc;
    QProcessEnvironment env = QProcessEnvironment::systemEnvironment();
    for (const auto &[k, v] : envOverrides)
        env.insert(k, v);
    proc.setProcessEnvironment(env);
    proc.setProcessChannelMode(QProcess::ForwardedChannels);
    proc.setInputChannelMode(QProcess::ForwardedInputChannel);
#ifdef Q_OS_WIN
    proc.setCreateProcessArgumentsModifier(
        [](QProcess::CreateProcessArguments *a) { a->flags |= CREATE_NEW_PROCESS_GROUP; });
#else
    proc.setChildProcessModifier([] { ::setsid(); });
#endif
    const QString program = cmd.isEmpty() ? QString() : cmd.first();
    proc.setProgram(program);
    proc.setArguments(cmd.mid(1));
    proc.start();
    if (!proc.waitForStarted(-1)) {
        // Popen raises FileNotFoundError when the executable is missing.
        const QFileInfo fi(program);
        const bool missing = proc.error() == QProcess::FailedToStart
                             && (fi.isAbsolute() || program.contains(QLatin1Char('/'))
                                         || program.contains(QLatin1Char('\\'))
                                     ? !fi.exists()
                                     : QStandardPaths::findExecutable(program).isEmpty());
        if (missing) {
            console.writeErr(QStringLiteral("[AutoTuner] ERROR: server binary '%1' not found in PATH.\n"
                                            "  Install llama.cpp or pass --server /path/to/llama-server\n")
                                 .arg(program));
            return 127;
        }
        console.writeErr(QStringLiteral("[AutoTuner] ERROR: server binary '%1' could not be started: %2\n"
                                        "  Check that the selected llama.cpp build matches this OS/CPU and is "
                                        "executable.\n")
                             .arg(program, proc.errorString()));
        return 126;
    }

    out(QStringLiteral("[AutoTuner] llama-server PID: %1").arg(proc.processId()));
    out(QStringLiteral("[AutoTuner] Press Ctrl+C to stop the server (twice to force-kill).\n"));

    struct Guard {
        QProcess &p;
        ~Guard()
        {
            if (p.state() != QProcess::NotRunning) {
                terminateGroup(p);
                if (!pollWait(p, 3000, nullptr))
                    forceKill(p);
                p.waitForFinished(3000);
            }
        }
    } guard{proc};

    for (;;) {
        if (proc.waitForFinished(250) || proc.state() == QProcess::NotRunning)
            return exitCodeOf(proc);
        if (console.takeInterrupt())
            break;
    }

    out(QStringLiteral("\n[AutoTuner] Stopping llama-server..."));
    terminateGroup(proc);
    bool interrupted = false;
    if (pollWait(proc, kGracefulTimeoutSeconds * 1000, &interrupted)) {
        out(QStringLiteral("[AutoTuner] Stopped cleanly."));
        return exitCodeOf(proc);
    }
    if (interrupted) {
        out(QStringLiteral("[AutoTuner] Second Ctrl+C — forcing kill."));
        forceKill(proc);
        proc.waitForFinished(3000);
        return 130;
    }
    out(QStringLiteral("[AutoTuner] Did not exit within %1s — forcing kill.").arg(kGracefulTimeoutSeconds));
    forceKill(proc);
    proc.waitForFinished(3000);
    return 130;
}

} // namespace autotuner::launcher
