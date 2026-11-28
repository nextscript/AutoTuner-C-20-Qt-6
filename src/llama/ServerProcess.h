#pragma once
// Port of server_process.ServerProcess and launcher.launch() semantics on
// top of QProcess: separate argument list, own process group, merged
// stdout/stderr decoded as UTF-8 with replacement, graceful stop
// (CTRL_BREAK / SIGTERM to the group) escalating to a kill after a grace
// period, and no GUI-thread blocking (everything is signal driven).

#include <QMap>
#include <QObject>
#include <QProcess>
#include <QProcessEnvironment>
#include <QStringList>
#include <QTimer>

#include <deque>

namespace autotuner::llama {

class ServerProcess : public QObject {
    Q_OBJECT
public:
    static constexpr int kGracefulTimeoutMs = 10000; // _GRACEFUL_TIMEOUT_SECONDS
    static constexpr int kMaxLogLines = 20000;

    explicit ServerProcess(QStringList command, QObject *parent = nullptr);
    ~ServerProcess() override;

    void setEnvironmentOverrides(const QMap<QString, QString> &overrides) { m_envOverrides = overrides; }
    void setWorkingDirectory(const QString &dir) { m_workingDir = dir; }

    // Display-only echo of the command, quoted like launcher._quote().
    static QString displayCommand(const QStringList &command);

    bool start();             // returns false if the binary could not be started
    void stop();              // asynchronous graceful stop with kill escalation
    bool stopAndWait(int timeoutMs = kGracefulTimeoutMs + 3000); // blocking (CLI use)
    bool isRunning() const;
    qint64 pid() const;
    QStringList takeLogs();   // get_logs(): drain queued lines
    QStringList recentLogs() const;
    int exitCode() const { return m_exitCode; }
    QString errorString() const { return m_errorString; }
    // The OS/Qt reason of the last failed start() (Python: str(OSError)).
    QString startErrorDetail() const { return m_startErrorDetail; }

signals:
    void started(qint64 pid);
    void logLine(const QString &line);
    void finished(int exitCode, bool crashed);
    void startFailed(const QString &message, int exitCode); // 127 not found / 126 not startable

private:
    void readOutput();
    void sendGracefulSignal();
    void forceKill();

    QStringList m_command;
    QMap<QString, QString> m_envOverrides;
    QString m_workingDir;
    QProcess *m_process = nullptr;
    QTimer m_killTimer;
    QByteArray m_partial;
    std::deque<QString> m_pending;
    std::deque<QString> m_recent;
    int m_exitCode = 0;
    QString m_errorString;
    QString m_startErrorDetail;
};

} // namespace autotuner::llama
