#pragma once
// Port of qt_launcher._TerminalProcess: llama-server in an independent
// process group. Windows: its own console window shows the native server
// output. Linux/macOS: merged output goes to a per-launch log file, to our
// stdout and to the outputLine signal (GUI log panel).
// stop() is non-blocking: graceful signal, kill after 10 s; every in-flight
// stop is tracked so the application can wait before exiting.

#include <QList>
#include <QObject>
#include <QPointer>
#include <QStringList>

#include <optional>
#include <utility>

class QFile;
class QProcess;

namespace autotuner::gui {

class TerminalProcess : public QObject {
    Q_OBJECT
public:
    TerminalProcess(QStringList cmd, QList<std::pair<QString, QString>> envOverrides, QObject *parent = nullptr);
    ~TerminalProcess() override;

    const QStringList &command() const { return m_cmd; }
    const QList<std::pair<QString, QString>> &envOverrides() const { return m_env; }
    std::optional<QString> logPath() const { return m_logPath; }

    // Throws std::runtime_error with the OS error text when the start fails;
    // errorIsMissing() tells "not found" (Python FileNotFoundError) apart.
    void start();
    bool isRunning() const;
    std::optional<int> returnCode() const;
    bool hasStopped() const { return m_stopped; }
    qint64 pid() const;
    void stop();

    // _TerminalProcess.wait_pending_stops: processes events while waiting.
    static QList<TerminalProcess *> waitPendingStops(int timeoutMs);

signals:
    void outputLine(const QString &line);
    void exited(int code);

private:
    void readOutput();
    static void sendCtrlBreakToNewConsole(qint64 pid);

    QStringList m_cmd;
    QList<std::pair<QString, QString>> m_env;
    QProcess *m_proc = nullptr;
    QFile *m_log = nullptr;
    std::optional<QString> m_logPath;
    QByteArray m_partial;
    bool m_stopped = true;
    std::optional<int> m_lastCode;
};

} // namespace autotuner::gui
