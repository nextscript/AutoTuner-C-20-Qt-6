#include "llama/ServerProcess.h"

#include "core/PyCompat.h"

#include <QElapsedTimer>
#include <QFileInfo>

#include <mutex>

#ifdef Q_OS_WIN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <csignal>
#include <unistd.h>
#endif

namespace autotuner::llama {

ServerProcess::ServerProcess(QStringList command, QObject *parent) : QObject(parent), m_command(std::move(command))
{
    m_killTimer.setSingleShot(true);
    connect(&m_killTimer, &QTimer::timeout, this, &ServerProcess::forceKill);
}

ServerProcess::~ServerProcess()
{
    // Never leave an orphaned llama-server holding VRAM (launcher.launch guarantee).
    if (isRunning())
        stopAndWait(3000);
}

QString ServerProcess::displayCommand(const QStringList &command)
{
    QStringList quoted;
    for (const QString &arg : command) {
        if (arg.isEmpty()) {
            quoted << QStringLiteral("\"\"");
        } else if (arg.contains(QLatin1Char(' ')) || arg.contains(QLatin1Char('\t')) || arg.contains(QLatin1Char('"'))
                   || arg.contains(QLatin1Char('\''))) {
            QString a = arg;
            a.replace(QLatin1Char('"'), QStringLiteral("\\\""));
            quoted << QLatin1Char('"') + a + QLatin1Char('"');
        } else {
            quoted << arg;
        }
    }
    return quoted.join(QLatin1Char(' '));
}

bool ServerProcess::start()
{
    if (m_process != nullptr)
        return true; // already running
    if (m_command.isEmpty()) {
        m_errorString = QStringLiteral("empty command");
        emit startFailed(m_errorString, 127);
        return false;
    }
    m_process = new QProcess(this);
    m_process->setProcessChannelMode(QProcess::MergedChannels);
    QProcessEnvironment env = QProcessEnvironment::systemEnvironment();
    for (auto it = m_envOverrides.cbegin(); it != m_envOverrides.cend(); ++it)
        env.insert(it.key(), it.value());
    m_process->setProcessEnvironment(env);
    if (!m_workingDir.isEmpty())
        m_process->setWorkingDirectory(m_workingDir);
#ifdef Q_OS_WIN
    m_process->setCreateProcessArgumentsModifier([](QProcess::CreateProcessArguments *a) {
        a->flags |= CREATE_NEW_PROCESS_GROUP;
        // With a console of our own (even a window-less one, e.g. under
        // mintty) the child shares it like Python's Popen, so CTRL_BREAK can
        // reach it. Without one (the GUI) Qt's CREATE_NO_WINDOW stays and no
        // console window pops up.
        if (GetConsoleCP() != 0)
            a->flags &= ~DWORD(CREATE_NO_WINDOW);
    });
#else
    m_process->setChildProcessModifier([] { ::setsid(); });
#endif
    connect(m_process, &QProcess::readyRead, this, &ServerProcess::readOutput);
    connect(m_process, &QProcess::finished, this, [this](int code, QProcess::ExitStatus status) {
        readOutput();
        if (!m_partial.isEmpty()) {
            const QString line = QString::fromUtf8(m_partial);
            m_partial.clear();
            m_pending.push_back(line);
            m_recent.push_back(line);
            emit logLine(line);
        }
        m_killTimer.stop();
        m_exitCode = code;
        const bool crashed = status == QProcess::CrashExit;
        m_process->deleteLater();
        m_process = nullptr;
        emit finished(code, crashed);
    });

    const QString program = m_command.first();
    m_process->start(program, m_command.mid(1));
    if (!m_process->waitForStarted(15000)) {
        const bool missing = m_process->error() == QProcess::FailedToStart && !QFileInfo::exists(program);
        m_startErrorDetail = missing ? py::pyMissingProgramError(program) : m_process->errorString();
        m_errorString = missing ? QStringLiteral("server binary '%1' not found in PATH.\n  Install llama.cpp or pass "
                                                 "--server /path/to/llama-server")
                                      .arg(program)
                                : QStringLiteral("server binary '%1' could not be started: %2\n  Check that the "
                                                 "selected llama.cpp build matches this OS/CPU and is executable.")
                                      .arg(program, m_process->errorString());
        m_exitCode = missing ? 127 : 126;
        m_process->deleteLater();
        m_process = nullptr;
        emit startFailed(m_errorString, m_exitCode);
        return false;
    }
    emit started(m_process->processId());
    return true;
}

void ServerProcess::readOutput()
{
    if (m_process == nullptr)
        return;
    m_partial += m_process->readAll();
    qsizetype nl;
    while ((nl = m_partial.indexOf('\n')) >= 0) {
        QByteArray raw = m_partial.left(nl);
        m_partial.remove(0, nl + 1);
        if (raw.endsWith('\r'))
            raw.chop(1);
        // errors="replace": invalid UTF-8 becomes U+FFFD instead of killing
        // the reader and letting the pipe block the server.
        const QString line = QString::fromUtf8(raw);
        m_pending.push_back(line);
        m_recent.push_back(line);
        while (m_pending.size() > size_t(kMaxLogLines))
            m_pending.pop_front();
        while (m_recent.size() > size_t(kMaxLogLines))
            m_recent.pop_front();
        emit logLine(line);
    }
}

void ServerProcess::sendGracefulSignal()
{
    if (m_process == nullptr)
        return;
#ifdef Q_OS_WIN
    // CTRL_BREAK reaches only the child's process group and requires a shared
    // console. A process with a console of its own shares it with the child
    // (see start()), exactly like Python's Popen. Without one (the GUI) Qt
    // starts the child with CREATE_NO_WINDOW in a hidden console of its own;
    // attach to that console just long enough to deliver the event. Console attachment is process-wide, hence the lock.
    // If the event cannot be delivered the kill timer escalates as before.
    const DWORD pid = DWORD(m_process->processId());
    bool sent = false;
    if (GetConsoleCP() != 0) {
        sent = GenerateConsoleCtrlEvent(CTRL_BREAK_EVENT, pid) != 0;
    } else {
        static std::mutex consoleLock;
        std::lock_guard lock(consoleLock);
        if (AttachConsole(pid)) {
            // Never deliver the break to this process itself.
            SetConsoleCtrlHandler(nullptr, TRUE);
            sent = GenerateConsoleCtrlEvent(CTRL_BREAK_EVENT, pid) != 0;
            FreeConsole();
            SetConsoleCtrlHandler(nullptr, FALSE);
        }
    }
    if (!sent)
        m_process->terminate();
#else
    ::kill(-pid_t(m_process->processId()), SIGTERM);
#endif
}

void ServerProcess::forceKill()
{
    if (m_process == nullptr)
        return;
#ifdef Q_OS_WIN
    m_process->kill();
#else
    ::kill(-pid_t(m_process->processId()), SIGKILL);
#endif
}

void ServerProcess::stop()
{
    if (m_process == nullptr)
        return;
    sendGracefulSignal();
    m_killTimer.start(kGracefulTimeoutMs);
}

bool ServerProcess::stopAndWait(int timeoutMs)
{
    if (m_process == nullptr)
        return true;
    QProcess *p = m_process;
    sendGracefulSignal();
    if (!p->waitForFinished(std::min(timeoutMs, kGracefulTimeoutMs))) {
        forceKill();
        p->waitForFinished(3000);
    }
    return m_process == nullptr || m_process->state() == QProcess::NotRunning;
}

bool ServerProcess::isRunning() const
{
    return m_process != nullptr && m_process->state() != QProcess::NotRunning;
}

qint64 ServerProcess::pid() const
{
    return m_process ? m_process->processId() : 0;
}

QStringList ServerProcess::takeLogs()
{
    QStringList out;
    out.reserve(qsizetype(m_pending.size()));
    for (auto &l : m_pending)
        out << l;
    m_pending.clear();
    return out;
}

QStringList ServerProcess::recentLogs() const
{
    QStringList out;
    for (const auto &l : m_recent)
        out << l;
    return out;
}

} // namespace autotuner::llama
