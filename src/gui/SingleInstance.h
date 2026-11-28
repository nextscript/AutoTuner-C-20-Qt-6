#pragma once
// Port of single_instance.py: one AutoTuner per user and data folder. The
// key is computed exactly like Python's instance_key(), so the Python and the
// native GUI recognise each other as the same application.

#include <QList>
#include <QObject>
#include <QPointer>
#include <QString>

class QLocalServer;
class QLocalSocket;

namespace autotuner::gui {

inline const QString kAllowMultipleEnv = QStringLiteral("AUTOTUNER_ALLOW_MULTIPLE_INSTANCES");

bool multipleInstancesAllowed();
QString instanceKey(const QString &dataDir);

class SingleInstanceGuard : public QObject {
    Q_OBJECT
public:
    explicit SingleInstanceGuard(QString name, QObject *parent = nullptr);
    QString name() const { return m_name; }
    bool isPrimary() const;
    bool tryAcquire();
    void release();
    bool notifyRunningInstance();

signals:
    void activateRequested();

private:
    void onNewConnection();
    void consume(QLocalSocket *client);
    void forget(QLocalSocket *client);
    bool connectSocket(QLocalSocket &socket);
    bool peerAnswers();

    QString m_name;
    QPointer<QLocalServer> m_server;
    QList<QLocalSocket *> m_clients;
};

} // namespace autotuner::gui
