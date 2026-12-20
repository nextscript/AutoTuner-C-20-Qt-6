// Minimal stand-in for llama-server used by test_benchmark_runtime: serves
// /health, /v1/models, /tokenize and /completion on --port with the alias from
// -a, ignores every other argument. Environment switches:
//   FAKE_EXIT=1        print a line and exit(3) right after start
//   FAKE_DELAY_MS=n    delay every measured /completion by n ms
//   FAKE_HEALTH_503=n  answer the first n /health probes with 503
//   FAKE_LISTEN_DELAY_MS=n  open the port only after n ms (model loading)
// Advanced optimization (test_optimizer):
//   /completion with "stream": true answers as server-sent events,
//   /props tells the context per slot, --api-key is enforced.
//   FAKE_TPS_PER_THREAD=n  generation rate = n * value of -t
//   FAKE_OOM_THREADS=n     "out of memory" and exit when started with -t n
//   FAKE_HELP_TEXT=text, FAKE_HELP_EXIT=n, FAKE_HELP_DELAY_MS=n  answer to --help
//   FAKE_FIT_LOG=text      printed at the start when --moe-cache-fit is passed
//   FAKE_FIT_TPS=n         generation rate with --moe-cache-fit
//   FAKE_STREAM_MS=n       time between two streamed tokens

#include <QCoreApplication>
#include <QHostAddress>
#include <QImage>
#include <QThread>
#include <QJsonArray>
#include <QJsonValue>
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
    // Runtime probes of the launcher (build number, flag list).
    if (args.contains(QStringLiteral("--version"))) {
        say("version: 9999 (fakeocr)");
        say("built with fake for test");
        return 0;
    }
    if (args.contains(QStringLiteral("--help"))) {
        if (const int wait = qEnvironmentVariableIntValue("FAKE_HELP_DELAY_MS"); wait > 0)
            QThread::msleep(ulong(wait));
        if (const QByteArray text = qgetenv("FAKE_HELP_TEXT"); !text.isEmpty())
            say(text.constData());
        return qEnvironmentVariableIntValue("FAKE_HELP_EXIT");
    }
    const bool nativeFit = args.contains(QStringLiteral("--moe-cache-fit"));
    if (nativeFit)
        if (const QByteArray text = qgetenv("FAKE_FIT_LOG"); !text.isEmpty())
            say(text.constData());
    if (args.contains(QStringLiteral("--list-devices")))
        return 0;
    const int port = args.value(args.indexOf(QStringLiteral("--port")) + 1).toInt();
    const QString alias = args.value(args.indexOf(QStringLiteral("-a")) + 1);
    say("fake llama-server: loading model");
    // Raw extra output (log viewer tests: "\r" progress lines, UTF-8, HTML-like text).
    if (const QByteArray text = qgetenv("FAKE_LOG_TEXT"); !text.isEmpty()) {
        std::fwrite(text.constData(), 1, size_t(text.size()), stdout);
        std::fflush(stdout);
    }
    if (qEnvironmentVariableIntValue("FAKE_EXIT") == 1) {
        say("fake llama-server: error: out of memory");
        return 3;
    }
    const int threads = args.value(args.indexOf(QStringLiteral("-t")) + 1).toInt();
    if (threads > 0 && qEnvironmentVariableIntValue("FAKE_OOM_THREADS") == threads) {
        say("ggml_vulkan: Device memory allocation failed: ErrorOutOfDeviceMemory");
        return 1;
    }
    const double tps = nativeFit && qEnvironmentVariableIntValue("FAKE_FIT_TPS") > 0
                           ? double(qEnvironmentVariableIntValue("FAKE_FIT_TPS"))
                       : qEnvironmentVariableIntValue("FAKE_TPS_PER_THREAD") > 0
                           ? double(qEnvironmentVariableIntValue("FAKE_TPS_PER_THREAD") * threads)
                           : 80.0;
    const QByteArray apiKey =
        args.contains(QStringLiteral("--api-key")) ? args.value(args.indexOf(QStringLiteral("--api-key")) + 1).toUtf8() : QByteArray();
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
                if (!apiKey.isEmpty() && path != "/health" && path != "/v1/models"
                    && !head.contains("Authorization: Bearer " + apiKey)) {
                    reply(socket, 401, QJsonObject{{QStringLiteral("error"), QStringLiteral("invalid key")}});
                    return;
                }
                if (path == "/props") {
                    const int ctx = args.value(args.indexOf(QStringLiteral("-c")) + 1).toInt();
                    const qsizetype np = args.indexOf(QStringLiteral("--parallel"));
                    const int slotCount = np > 0 ? std::max(1, args.value(np + 1).toInt()) : 1;
                    reply(socket, 200,
                          QJsonObject{{QStringLiteral("default_generation_settings"),
                                       QJsonObject{{QStringLiteral("n_ctx"), ctx / slotCount}}}});
                } else if (path == "/health") {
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
                                              {QStringLiteral("predicted_per_second"), tps}};
                    say("fake llama-server: completion");
                    const int wait = nPredict == 8 ? 0 : delayMs;
                    if (body.value(QStringLiteral("stream")).toBool()) {
                        // Server-sent events without a length, closed at the end.
                        QTimer::singleShot(wait, socket, [socket, timings, nPredict] {
                            socket->write("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n");
                            auto left = std::make_shared<int>(std::min(nPredict, 4));
                            auto *tick = new QTimer(socket);
                            QObject::connect(tick, &QTimer::timeout, socket, [socket, tick, left, timings] {
                                if (*left > 0) {
                                    --*left;
                                    socket->write("data: {\"content\":\"tok \",\"stop\":false}\n\n");
                                    return;
                                }
                                tick->stop();
                                const QJsonObject last{{QStringLiteral("content"), QString()},
                                                       {QStringLiteral("stop"), true},
                                                       {QStringLiteral("truncated"), false},
                                                       {QStringLiteral("timings"), timings}};
                                socket->write("data: " + QJsonDocument(last).toJson(QJsonDocument::Compact) + "\n\n");
                                socket->disconnectFromHost();
                            });
                            tick->start(qEnvironmentVariableIntValue("FAKE_STREAM_MS"));
                        });
                        return;
                    }
                    QTimer::singleShot(wait, socket, [socket, timings] {
                        reply(socket, 200, QJsonObject{{QStringLiteral("timings"), timings}});
                    });
                } else if (path == "/v1/chat/completions") {
                    // OCR stand-in: the answer describes the received PNG, so
                    // native and Python pipelines can be compared exactly.
                    //   width 37 -> HTTP 500, width 38 -> empty content,
                    //   prompt with GROUND -> grounding markup,
                    //   prompt with LIST -> content as a list of parts.
                    const QJsonObject message = body.value(QStringLiteral("messages")).toArray().at(0).toObject();
                    const QJsonArray content = message.value(QStringLiteral("content")).toArray();
                    const QString url = content.at(0).toObject().value(QStringLiteral("image_url")).toObject()
                                            .value(QStringLiteral("url")).toString();
                    const QString prompt = content.at(1).toObject().value(QStringLiteral("text")).toString();
                    const QByteArray png = QByteArray::fromBase64(url.section(QLatin1Char(','), 1).toLatin1());
                    const QImage image = QImage::fromData(png, "PNG");
                    const QString mode = image.isGrayscale() && image.format() == QImage::Format_Grayscale8
                        ? QStringLiteral("gray")
                        : QStringLiteral("rgb");
                    const QString described = QStringLiteral("Page %1x%2 %3\nprompt: %4\nmax_tokens: %5\nmodel: %6")
                                                  .arg(image.width())
                                                  .arg(image.height())
                                                  .arg(mode, prompt)
                                                  .arg(body.value(QStringLiteral("max_tokens")).toInt())
                                                  .arg(body.value(QStringLiteral("model")).toString());
                    QJsonValue answer = described;
                    if (prompt.contains(QLatin1String("GROUND")))
                        answer = QStringLiteral("<|ref|>title<|/ref|><|det|>[[1, 2, 3, 4]]<|/det|>\n") + described
                            + QStringLiteral("\ntext [10, 20, 30, 40] body line\n<|endoftext|>");
                    else if (prompt.contains(QLatin1String("LIST")))
                        answer = QJsonArray{QJsonObject{{QStringLiteral("type"), QStringLiteral("text")},
                                                        {QStringLiteral("text"), QStringLiteral("part one ")}},
                                            QStringLiteral("ignored"),
                                            QJsonObject{{QStringLiteral("text"), described}}};
                    const int ocrDelay = qEnvironmentVariableIntValue("FAKE_OCR_DELAY_MS");
                    QTimer::singleShot(ocrDelay, socket, [socket, image, answer] {
                        if (image.width() == 37) {
                            reply(socket, 500, QJsonObject{{QStringLiteral("error"), QStringLiteral("simulated failure")}});
                            return;
                        }
                        const QJsonValue text = image.width() == 38 ? QJsonValue(QString()) : answer;
                        const QJsonObject choice{{QStringLiteral("message"),
                                                  QJsonObject{{QStringLiteral("role"), QStringLiteral("assistant")},
                                                              {QStringLiteral("content"), text}}}};
                        reply(socket, 200, QJsonObject{{QStringLiteral("choices"), QJsonArray{choice}}});
                    });
                } else {
                    reply(socket, 404, QJsonObject{});
                }
            });
        }
    });
    return app.exec();
}
