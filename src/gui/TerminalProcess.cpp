#include "gui/TerminalProcess.h"

#include "core/AppPaths.h"

#include <QCoreApplication>
#include <QDateTime>
#include <QDeadlineTimer>
#include <QDir>
#include <QFile>
#include <QProcess>
#include <QProcessEnvironment>
#include <QSet>
#include <QTimer>

#include <cstdio>
#include <stdexcept>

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

namespace autotuner::gui {

namespace {
QSet<TerminalProcess *> &pendingStops()
{
    static QSet<TerminalProcess *> s;
    return s;
}
} // namespace

TerminalProcess::TerminalProcess(QStringList cmd, QList<std::pair<QString, QString>> envOverrides, QObject *parent)
    : QObject(parent), m_cmd(std::move(cmd)), m_env(std::move(envOverrides))
{
}

TerminalProcess::~TerminalProcess()
{
    pendingStops().remove(this);
    if (m_log)
        m_log->close();
}

void TerminalProcess::sendCtrlBreakToNewConsole(qint64 pid)
{
#ifdef Q_OS_WIN
    // GenerateConsoleCtrlEvent only reaches groups attached to our console;
    // a console-less GUI can attach to the child's console for the call.
    if (GetConsoleWindow())
        return;
    if (!AttachConsole(DWORD(pid)))
        return;
    SetConsoleCtrlHandler(nullptr, TRUE);
    GenerateConsoleCtrlEvent(CTRL_BREAK_EVENT, DWORD(pid));
    FreeConsole();
    SetConsoleCtrlHandler(nullptr, FALSE);
#else
    Q_UNUSED(pid);
#endif
}

void TerminalProcess::start()
{
    m_stopped = false;
    m_lastCode.reset();
    m_proc = new QProcess(this);
    QProcessEnvironment env = QProcessEnvironment::systemEnvironment();
    for (const auto &[k, v] : m_env)
        env.insert(k, v);
    m_proc->setProcessEnvironment(env);
    m_proc->setProgram(m_cmd.value(0));
    m_proc->setArguments(m_cmd.mid(1));
#ifdef Q_OS_WIN
    m_proc->setProcessChannelMode(QProcess::ForwardedChannels);
    m_proc->setInputChannelMode(QProcess::ForwardedInputChannel);
    m_proc->setCreateProcessArgumentsModifier([](QProcess::CreateProcessArguments *a) {
        a->flags |= CREATE_NEW_CONSOLE | CREATE_NEW_PROCESS_GROUP;
        // Let the new console provide stdin/stdout/stderr (a windowed GUI
        // has no standard handles to pass down).
        a->startupInfo->dwFlags &= ~STARTF_USESTDHANDLES;
    });
#else
    const QString dir = appDataDir() + QStringLiteral("/logs");
    QDir().mkpath(dir);
    m_logPath = dir + QStringLiteral("/llama-server-%1.log")
                          .arg(QDateTime::currentDateTime().toString(QStringLiteral("yyyyMMdd-HHmmss-zzz000")));
    m_log = new QFile(*m_logPath, this);
    (void)m_log->open(QIODevice::Append | QIODevice::Text);
    m_proc->setProcessChannelMode(QProcess::MergedChannels);
    m_proc->setChildProcessModifier([] { ::setsid(); });
    connect(m_proc, &QProcess::readyReadStandardOutput, this, &TerminalProcess::readOutput);
#endif
    QProcess *proc = m_proc;
    connect(proc, &QProcess::finished, this, [this, proc](int code, QProcess::ExitStatus) {
        if (m_proc == proc || m_proc == nullptr) {
            m_stopped = true;
            m_lastCode = code;
        }
        pendingStops().remove(this);
        emit exited(code);
    });
    proc->start();
    if (!proc->waitForStarted(-1)) {
        m_stopped = true;
        const QString err = proc->errorString();
        m_proc = nullptr;
        proc->deleteLater();
        throw std::runtime_error(err.toStdString());
    }
}

void TerminalProcess::readOutput()
{
    if (!m_proc)
        return;
    m_partial += m_proc->readAllStandardOutput();
    qsizetype nl;
    while ((nl = m_partial.indexOf('\n')) >= 0) {
        const QByteArray raw = m_partial.left(nl + 1);
        m_partial.remove(0, nl + 1);
        if (m_log && m_log->isOpen()) {
            m_log->write(raw);
            m_log->flush();
        }
        std::fwrite(raw.constData(), 1, size_t(raw.size()), stdout);
        std::fflush(stdout);
        QString line = QString::fromUtf8(raw);
        while (line.endsWith(QLatin1Char('\n')))
            line.chop(1);
        emit outputLine(line);
    }
}

bool TerminalProcess::isRunning() const
{
    return m_proc != nullptr && m_proc->state() != QProcess::NotRunning;
}

std::optional<int> TerminalProcess::returnCode() const
{
    if (m_proc && m_proc->state() == QProcess::NotRunning)
        return m_proc->exitCode();
    return m_lastCode;
}

qint64 TerminalProcess::pid() const
{
    return m_proc ? m_proc->processId() : 0;
}

void TerminalProcess::stop()
{
    if (!m_proc) {
        m_stopped = true;
        return;
    }
    QProcess *proc = m_proc;
    m_proc = nullptr;
    if (proc->state() != QProcess::NotRunning) {
#ifdef Q_OS_WIN
        GenerateConsoleCtrlEvent(CTRL_BREAK_EVENT, DWORD(proc->processId()));
        sendCtrlBreakToNewConsole(proc->processId());
#else
        ::kill(-pid_t(proc->processId()), SIGTERM);
#endif
    }
    pendingStops().insert(this);
    // Kill escalation (5.7.7): 5 s grace on Windows (10 s elsewhere) -> kill ->
    // 5 s -> on Windows taskkill /T /F of the whole tree -> 15 s. Non-blocking:
    // every step is a timer, the GUI keeps running while large models unload.
    auto finish = [this, proc] {
        if (proc->state() == QProcess::NotRunning)
            m_stopped = true;
        pendingStops().remove(this);
    };
#ifdef Q_OS_WIN
    constexpr int graceMs = 5000;
#else
    constexpr int graceMs = 10000;
#endif
    QTimer::singleShot(graceMs, this, [this, proc, finish] {
        if (proc->state() == QProcess::NotRunning) {
            finish();
            return;
        }
        const qint64 pid = proc->processId();
#ifdef Q_OS_WIN
        proc->kill();
#else
        ::kill(-pid_t(pid), SIGKILL);
#endif
        QTimer::singleShot(5000, this, [this, proc, finish, pid] {
            if (proc->state() == QProcess::NotRunning) {
                finish();
                return;
            }
#ifdef Q_OS_WIN
            if (pid > 0) {
                QProcess taskkill;
                taskkill.setProgram(QStringLiteral("taskkill"));
                taskkill.setArguments({QStringLiteral("/PID"), QString::number(pid), QStringLiteral("/T"),
                                       QStringLiteral("/F")});
                taskkill.setCreateProcessArgumentsModifier(
                    [](QProcess::CreateProcessArguments *a) { a->flags |= CREATE_NO_WINDOW; });
                taskkill.startDetached();
            }
#else
            Q_UNUSED(pid);
#endif
            QTimer::singleShot(15000, this, finish);
        });
    });
    if (proc->state() == QProcess::NotRunning) {
        m_stopped = true;
        pendingStops().remove(this);
    }
}

QList<TerminalProcess *> TerminalProcess::waitPendingStops(int timeoutMs)
{
    QDeadlineTimer deadline(timeoutMs);
    while (!pendingStops().isEmpty() && !deadline.hasExpired())
        QCoreApplication::processEvents(QEventLoop::AllEvents, 100);
    return pendingStops().values();
}

} // namespace autotuner::gui
