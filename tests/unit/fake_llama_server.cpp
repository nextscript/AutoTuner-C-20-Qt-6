// Minimal stand-in for llama-server used by test_benchmark_runtime: serves
// /health, /v1/models, /tokenize and /completion on --port with the alias from
// -a, ignores every other argument. Environment switches:
//   FAKE_EXIT=1        print a line and exit(3) right after start
//   FAKE_DELAY_MS=n    delay every measured /completion by n ms
//   FAKE_HEALTH_503=n  answer the first n /health probes with 503
//   FAKE_LISTEN_DELAY_MS=n  open the port only after n ms (model loading)

#include <QCoreApplication>
#include <QHostAddress>
#include <QThread>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QTcpServer>
#include <QTcpSocket>
#include <QTimer>

#include <cstdio>
#include <memory>

namespace {

void say(const char *line)
{
    std::fprintf(stdout, "%s\n", line);
    std::fflush(stdout);
}

void reply(QTcpSocket *socket, int status, const QJsonObject &body)
{
    const QByteArray payload = QJsonDocument(body).toJson(QJsonDocument::Compact);
    QByteArray head = "HTTP/1.1 " + QByteArray::number(status) + (status == 200 ? " OK" : " Service Unavailable")
                      + "\r\nContent-Type: application/json\r\nContent-Length: " + QByteArray::number(payload.size())
                      + "\r\nConnection: close\r\n\r\n";
    socket->write(head + payload);
    socket->flush();
    socket->disconnectFromHost();
}

} // namespace

int main(int argc, char **argv)
{
    QCoreApplication app(argc, argv);
    const QStringList args = app.arguments();
    const int port = args.value(args.indexOf(QStringLiteral("--port")) + 1).toInt();
    const QString alias = args.value(args.indexOf(QStringLiteral("-a")) + 1);
    say("fake llama-server: loading model");
    if (qEnvironmentVariableIntValue("FAKE_EXIT") == 1) {
        say("fake llama-server: error: out of memory");
        return 3;
    }
    const int delayMs = qEnvironmentVariableIntValue("FAKE_DELAY_MS");
    int unhealthy = qEnvironmentVariableIntValue("FAKE_HEALTH_503");
    if (const int listenDelay = qEnvironmentVariableIntValue("FAKE_LISTEN_DELAY_MS"); listenDelay > 0)
        QThread::msleep(ulong(listenDelay));
    QTcpServer server;
    if (!server.listen(QHostAddress::LocalHost, quint16(port))) {
        say("fake llama-server: cannot listen");
        return 4;
    }
    say("fake llama-server: listening");
    QObject::connect(&server, &QTcpServer::newConnection, [&] {
        while (QTcpSocket *socket = server.nextPendingConnection()) {
            auto buffer = std::make_shared<QByteArray>();
            QObject::connect(socket, &QTcpSocket::disconnected, socket, &QObject::deleteLater);
            QObject::connect(socket, &QTcpSocket::readyRead, socket, [&, socket, buffer] {
                *buffer += socket->readAll();
                const qsizetype headerEnd = buffer->indexOf("\r\n\r\n");
                if (headerEnd < 0)
                    return;
                const QByteArray head = buffer->left(headerEnd);
                qsizetype length = 0;
                for (const QByteArray &line : head.split('\n'))
                    if (line.toLower().startsWith("content-length:"))
                        length = line.mid(15).trimmed().toLongLong();
                if (buffer->size() < headerEnd + 4 + length)
                    return;
                const QList<QByteArray> requestLine = head.split('\n').value(0).trimmed().split(' ');
                const QByteArray path = requestLine.value(1);
                const QJsonObject body = QJsonDocument::fromJson(buffer->mid(headerEnd + 4, length)).object();
                buffer->clear();
                if (path == "/health") {
                    if (unhealthy > 0) {
                        --unhealthy;
                        reply(socket, 503, QJsonObject{{QStringLiteral("status"), QStringLiteral("loading")}});
                    } else {
                        reply(socket, 200, QJsonObject{{QStringLiteral("status"), QStringLiteral("ok")}});
                    }
                } else if (path == "/v1/models") {
                    reply(socket, 200,
                          QJsonObject{{QStringLiteral("data"), QJsonArray{QJsonObject{{QStringLiteral("id"), alias}}}}});
                } else if (path == "/tokenize") {
                    QJsonArray tokens;
                    const qsizetype count = std::max<qsizetype>(1, body.value(QStringLiteral("content")).toString().size() / 4);
                    for (qsizetype i = 0; i < count; ++i)
                        tokens.append(int(i));
                    reply(socket, 200, QJsonObject{{QStringLiteral("tokens"), tokens}});
                } else if (path == "/completion") {
                    const int nPredict = body.value(QStringLiteral("n_predict")).toInt();
                    const qsizetype promptTokens =
                        std::max<qsizetype>(1, body.value(QStringLiteral("prompt")).toString().size() / 4);
                    const QJsonObject timings{{QStringLiteral("prompt_n"), double(promptTokens)},
                                              {QStringLiteral("predicted_n"), nPredict},
                                              {QStringLiteral("prompt_per_second"), 2000.0},
                                              {QStringLiteral("predicted_per_second"), 80.0}};
                    say("fake llama-server: completion");
                    const int wait = nPredict == 8 ? 0 : delayMs;
                    QTimer::singleShot(wait, socket, [socket, timings] {
                        reply(socket, 200, QJsonObject{{QStringLiteral("timings"), timings}});
                    });
                } else {
                    reply(socket, 404, QJsonObject{});
                }
            });
        }
    });
    return app.exec();
}
