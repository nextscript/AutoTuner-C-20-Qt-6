#include "gui/SingleInstance.h"

#include "settings/AppSettings.h"

#include <QCoreApplication>
#include <QCryptographicHash>
#include <QDeadlineTimer>
#include <QLocalServer>
#include <QLocalSocket>
#include <QThread>

#ifdef Q_OS_WIN
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <pwd.h>
#  include <unistd.h>
#endif

namespace autotuner::gui {

namespace {
constexpr int kConnectTimeoutMs = 1500;
constexpr int kConnectAttemptMs = 200;
constexpr int kWriteTimeoutMs = 1500;
constexpr int kDisconnectTimeoutMs = 500;
const QByteArray kActivateCommand = "activate";

// getpass.getuser(): LOGNAME, USER, LNAME, USERNAME, then the account database.
QString pyGetUser()
{
    for (const char *var : {"LOGNAME", "USER", "LNAME", "USERNAME"}) {
        const QString v = qEnvironmentVariable(var);
        if (!v.isEmpty())
            return v;
    }
#ifndef Q_OS_WIN
    if (const passwd *pw = getpwuid(getuid()))
        return QString::fromLocal8Bit(pw->pw_name);
    return QString::number(getuid());
#else
    return QStringLiteral("user");
#endif
}
} // namespace

bool multipleInstancesAllowed()
{
    const QString value = qEnvironmentVariable("AUTOTUNER_ALLOW_MULTIPLE_INSTANCES").trimmed().toLower();
    return !(value.isEmpty() || value == QLatin1String("0") || value == QLatin1String("false")
             || value == QLatin1String("no") || value == QLatin1String("off"));
}

QString instanceKey(const QString &dataDir)
{
    QString folder = settings::pyResolve(dataDir);
#ifdef Q_OS_WIN
    folder = settings::normcase(folder);
#endif
    const QByteArray payload = (pyGetUser() + QChar(0) + folder).toUtf8();
    const QByteArray digest = QCryptographicHash::hash(payload, QCryptographicHash::Sha256).toHex();
    return QStringLiteral("AutoTuner-") + QString::fromLatin1(digest.left(20));
}

SingleInstanceGuard::SingleInstanceGuard(QString name, QObject *parent) : QObject(parent), m_name(std::move(name)) {}

bool SingleInstanceGuard::isPrimary() const
{
    return m_server && m_server->isListening();
}

bool SingleInstanceGuard::tryAcquire()
{
    if (isPrimary())
        return true;
    if (peerAnswers())
        return false;
    QLocalServer::removeServer(m_name);
    auto *server = new QLocalServer(this);
    server->setSocketOptions(QLocalServer::UserAccessOption);
    connect(server, &QLocalServer::newConnection, this, &SingleInstanceGuard::onNewConnection);
    if (!server->listen(m_name)) {
        server->deleteLater();
        return false;
    }
    m_server = server;
    return true;
}

void SingleInstanceGuard::release()
{
    QLocalServer *server = m_server;
    m_server = nullptr;
    for (QLocalSocket *client : m_clients) {
        client->abort();
        client->deleteLater();
    }
    m_clients.clear();
    if (server) {
        server->close();
        server->deleteLater();
    }
    QLocalServer::removeServer(m_name);
}

void SingleInstanceGuard::onNewConnection()
{
    if (!m_server)
        return;
    while (m_server->hasPendingConnections()) {
        QLocalSocket *client = m_server->nextPendingConnection();
        if (!client)
            break;
        m_clients << client;
        connect(client, &QLocalSocket::readyRead, this, [this, client] { consume(client); });
        connect(client, &QLocalSocket::disconnected, this, [this, client] { forget(client); });
        consume(client);
    }
}

void SingleInstanceGuard::consume(QLocalSocket *client)
{
    const QByteArray payload = client->readAll();
    if (payload.isEmpty())
        return;
    for (const QByteArray &line : payload.split('\n'))
        if (line.trimmed().toLower() == kActivateCommand) {
            emit activateRequested();
            break;
        }
}

void SingleInstanceGuard::forget(QLocalSocket *client)
{
    consume(client);
    m_clients.removeAll(client);
    client->deleteLater();
}

bool SingleInstanceGuard::connectSocket(QLocalSocket &socket)
{
    QDeadlineTimer deadline(kConnectTimeoutMs);
    for (;;) {
        socket.connectToServer(m_name);
        if (socket.waitForConnected(kConnectAttemptMs))
            return true;
        socket.abort();
        if (deadline.hasExpired())
            return false;
        QCoreApplication::processEvents();
        QThread::msleep(50);
    }
}

bool SingleInstanceGuard::peerAnswers()
{
    QLocalSocket socket;
    const bool answered = connectSocket(socket);
    if (answered) {
        socket.disconnectFromServer();
        if (socket.state() != QLocalSocket::UnconnectedState)
            socket.waitForDisconnected(kDisconnectTimeoutMs);
    }
    socket.abort();
    return answered;
}

bool SingleInstanceGuard::notifyRunningInstance()
{
#ifdef Q_OS_WIN
    AllowSetForegroundWindow(ASFW_ANY);
#endif
    QLocalSocket socket;
    if (!connectSocket(socket)) {
        socket.abort();
        return false;
    }
    socket.write(kActivateCommand + '\n');
    QDeadlineTimer deadline(kWriteTimeoutMs);
    while (socket.bytesToWrite() > 0 && !deadline.hasExpired()) {
        if (socket.waitForBytesWritten(kConnectAttemptMs))
            break;
        QCoreApplication::processEvents();
    }
    const bool delivered = socket.bytesToWrite() == 0;
    socket.disconnectFromServer();
    if (socket.state() != QLocalSocket::UnconnectedState)
        socket.waitForDisconnected(kDisconnectTimeoutMs);
    socket.abort();
    return delivered;
}

} // namespace autotuner::gui
