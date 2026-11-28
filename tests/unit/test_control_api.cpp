// Loopback HTTP test of control::ControlApiServer (port of control_api.py)
// plus golden parity of the catalogue helpers (golden/gui.json).

#include "control/ControlApi.h"
#include "control/ControlCatalogue.h"

#include <QCoreApplication>
#include <QFile>
#include <QTcpServer>
#include <QTcpSocket>
#include <QTemporaryDir>
#include <QTest>

#include <atomic>
#include <future>
#include <thread>

using namespace autotuner;
using namespace autotuner::control;

namespace {

const QString kToken = QStringLiteral("0123456789abcdef-test-token");

struct Response {
    int status = 0;
    QMap<QString, QString> headers; // lower-case keys
    QByteArray body;
    Json json() const { return Json::parse(body.toStdString(), nullptr, false); }
};

// Blocking client, run off the GUI thread (the listener needs the event loop).
Response request(int port, const QByteArray &raw)
{
    auto fut = std::async(std::launch::async, [port, raw] {
        Response r;
        QTcpSocket s;
        s.connectToHost(QStringLiteral("127.0.0.1"), quint16(port));
        if (!s.waitForConnected(5000))
            return r;
        s.write(raw);
        s.waitForBytesWritten(5000);
        QByteArray all;
        while (s.waitForReadyRead(10000) || s.bytesAvailable())
            all += s.readAll();
        all += s.readAll();
        const qsizetype split = all.indexOf("\r\n\r\n");
        if (split < 0)
            return r;
        const QList<QByteArray> lines = all.left(split).split('\n');
        r.status = lines.value(0).split(' ').value(1).toInt();
        for (qsizetype i = 1; i < lines.size(); ++i) {
            const QByteArray l = lines[i].trimmed();
            const qsizetype c = l.indexOf(':');
            if (c > 0)
                r.headers.insert(QString::fromLatin1(l.left(c)).toLower(), QString::fromLatin1(l.mid(c + 1)).trimmed());
        }
        r.body = all.mid(split + 4);
        return r;
    });
    while (fut.wait_for(std::chrono::milliseconds(5)) != std::future_status::ready)
        QCoreApplication::processEvents();
    return fut.get();
}

QByteArray get(const QString &path, bool auth = true)
{
    QByteArray r = "GET " + path.toUtf8() + " HTTP/1.1\r\nHost: x\r\n";
    if (auth)
        r += "Authorization: Bearer " + kToken.toUtf8() + "\r\n";
    return r + "\r\n";
}

QByteArray post(const QString &path, const QByteArray &body, const QByteArray &extra = {})
{
    return "POST " + path.toUtf8() + " HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer " + kToken.toUtf8()
           + "\r\nContent-Type: application/json\r\nContent-Length: " + QByteArray::number(body.size()) + "\r\n" + extra
           + "\r\n" + body;
}

// Minimal upstream "llama-server": answers one request with a chunked SSE body
// and records what it received.
struct FakeUpstream {
    int port = 0;
    std::thread thread;
    std::promise<QByteArray> received;
    explicit FakeUpstream(int connections = 1)
    {
        std::promise<int> ready;
        auto portFuture = ready.get_future();
        thread = std::thread([this, connections, ready = std::move(ready)]() mutable {
            QTcpServer srv;
            srv.listen(QHostAddress::LocalHost, 0);
            ready.set_value(srv.serverPort());
            for (int n = 0; n < connections; ++n) {
                if (!srv.waitForNewConnection(15000))
                    return;
                QTcpSocket *s = srv.nextPendingConnection();
                QByteArray req;
                while (!req.contains("\r\n\r\n") && s->waitForReadyRead(5000))
                    req += s->readAll();
                const qsizetype split = req.indexOf("\r\n\r\n");
                const QByteArray head = req.left(split);
                qsizetype len = 0;
                for (const QByteArray &l : head.split('\n'))
                    if (l.toLower().startsWith("content-length:"))
                        len = l.mid(15).trimmed().toLongLong();
                while (req.size() - split - 4 < len && s->waitForReadyRead(5000))
                    req += s->readAll();
                if (n == 0)
                    received.set_value(req);
                const QByteArray reply = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n"
                                         "X-Upstream: yes\r\nServer: llama\r\n\r\n"
                                         "9\r\ndata: a\n\n\r\n"
                                         "9\r\ndata: b\n\n\r\n"
                                         "0\r\n\r\n";
                s->write(reply);
                s->waitForBytesWritten(5000);
                s->disconnectFromHost();
                if (s->state() != QAbstractSocket::UnconnectedState)
                    s->waitForDisconnected(2000);
                delete s;
            }
        });
        port = portFuture.get();
    }
    ~FakeUpstream()
    {
        if (thread.joinable())
            thread.join();
    }
};

ApiModel model(const QString &id, bool runnable = true)
{
    ApiModel m;
    m.id = id;
    m.name = id.toUpper();
    m.path = QStringLiteral("C:/m/") + id + QStringLiteral(".gguf");
    m.contextWindow = 8192;
    m.runnable = runnable;
    if (!runnable)
        m.unavailableReason = QStringLiteral("not a server");
    return m;
}

const Json &golden()
{
    static Json data = [] {
        QFile f(QStringLiteral(AUTOTUNER_TEST_FIXTURES "/golden/gui.json"));
        if (!f.open(QIODevice::ReadOnly))
            qFatal("missing gui.json");
        const QByteArray b = f.readAll();
        return Json::parse(b.constData(), b.constData() + b.size());
    }();
    return data;
}

QString q(const Json &v)
{
    return QString::fromStdString(v.get<std::string>());
}

QStringList list(const Json &v)
{
    QStringList out;
    for (const auto &s : v)
        out << q(s);
    return out;
}

} // namespace

class ControlApiTest : public QObject {
    Q_OBJECT
private slots:
    void rejectsInvalidConfiguration()
    {
        ControlApiServer::Options o;
        o.token = QStringLiteral("short");
        QVERIFY_THROWS_EXCEPTION(std::invalid_argument, ControlApiServer{o});
        o.token = kToken;
        o.host = QStringLiteral("0.0.0.0");
        QVERIFY_THROWS_EXCEPTION(std::invalid_argument, ControlApiServer{o});
        QCOMPARE(ControlApiServer::validatedLoopbackHost(QStringLiteral("localhost")), QStringLiteral("127.0.0.1"));
        QCOMPARE(ControlApiServer::validatedLoopbackHost(QStringLiteral("::1")), QStringLiteral("::1"));
        QCOMPARE(ControlApiServer::validatedBackendUrl(QStringLiteral("http://127.0.0.1:8080/")),
                 QStringLiteral("http://127.0.0.1:8080"));
        QVERIFY_THROWS_EXCEPTION(ControlApiError, ControlApiServer::validatedBackendUrl(QStringLiteral("http://10.0.0.2:80")));
        QVERIFY_THROWS_EXCEPTION(ControlApiError, ControlApiServer::validatedBackendUrl(QStringLiteral("http://127.0.0.1")));
        QVERIFY_THROWS_EXCEPTION(ControlApiError, ControlApiServer::validatedBackendUrl(QStringLiteral("https://127.0.0.1:1")));
    }

    void endToEnd()
    {
        FakeUpstream upstream;
        std::atomic<int> switches{0};
        ControlApiServer::Options o;
        o.port = 0;
        o.token = kToken;
        o.switchCallback = [&](const QString &id, double, const Json &options) -> Json {
            ++switches;
            if (id == QLatin1String("busy"))
                throw ControlApiError(QStringLiteral("busy"), 409, QStringLiteral("autotuner_busy"), true);
            return Json{{"backend_url", QStringLiteral("http://127.0.0.1:%1").arg(upstream.port).toStdString()},
                        {"alias", "Alias-" + id.toStdString()},
                        {"detail", {{"pid", 42}, {"runtime", {{"id", options["runtime_id"]}}}}}};
        };
        o.stopCallback = [](double) { return Json{{"status", "stopped"}}; };
        auto api = std::make_shared<ControlApiServer>(o);
        api->updateModels({model(QStringLiteral("alpha")), model(QStringLiteral("busy")), model(QStringLiteral("draft"), false)});
        ApiRuntime rt;
        rt.id = QStringLiteral("rt1");
        rt.label = QStringLiteral("RT 1");
        rt.isDefault = true;
        api->updateRuntimes({rt});
        api->start();
        const int port = api->port();
        QVERIFY(port > 0);

        Response r = request(port, get(QStringLiteral("/health"), false));
        QCOMPARE(r.status, 200);
        QCOMPARE(r.json()["service"].get<std::string>(), std::string("autotuner-control-api"));
        QCOMPARE(r.headers.value(QStringLiteral("connection")), QStringLiteral("close"));

        r = request(port, get(QStringLiteral("/v1/models"), false));
        QCOMPARE(r.status, 401);
        QCOMPARE(r.headers.value(QStringLiteral("www-authenticate")), QStringLiteral("Bearer realm=\"AutoTuner\""));
        QCOMPARE(r.json()["error"]["code"].get<std::string>(), std::string("unauthorised"));

        r = request(port, get(QStringLiteral("/v1/models")));
        QCOMPARE(r.status, 200);
        QCOMPARE(r.json()["data"].size(), size_t(2)); // unrunnable hidden
        QCOMPARE(r.json()["data"][0]["id"].get<std::string>(), std::string("alpha"));

        r = request(port, get(QStringLiteral("/api/v1/models?x=1")));
        QCOMPARE(r.status, 200);
        QCOMPARE(r.json()["models"].size(), size_t(3));
        QCOMPARE(r.json()["status"].get<std::string>(), std::string("idle"));

        r = request(port, get(QStringLiteral("/api/v1/runtimes")));
        QCOMPARE(r.status, 200);
        QCOMPARE(r.json()["default_runtime_id"].get<std::string>(), std::string("rt1"));

        r = request(port, post(QStringLiteral("/api/v1/switch"), "{not json"));
        QCOMPARE(r.status, 400);
        QCOMPARE(r.json()["error"]["code"].get<std::string>(), std::string("invalid_json"));

        r = request(port, post(QStringLiteral("/api/v1/switch"), R"({"model_id":"alpha","runtime_id":"nope"})"));
        QCOMPARE(r.status, 409);
        QCOMPARE(r.json()["error"]["code"].get<std::string>(), std::string("runtime_unavailable"));

        r = request(port, post(QStringLiteral("/api/v1/switch"), R"({"model_id":"draft"})"));
        QCOMPARE(r.status, 409);
        QCOMPARE(r.json()["error"]["code"].get<std::string>(), std::string("model_not_runnable"));

        r = request(port, post(QStringLiteral("/api/v1/switch"), R"({"model_id":"alpha","runtime_id":"rt1","timeout_s":5})"));
        QCOMPARE(r.status, 200);
        Json st = r.json();
        QCOMPARE(st["status"].get<std::string>(), std::string("ready"));
        QCOMPARE(st["active_model"].get<std::string>(), std::string("alpha"));
        QCOMPARE(st["active_runtime"].get<std::string>(), std::string("rt1"));
        QCOMPARE(st["pid"].get<int>(), 42);

        // A rejected switch that never touched the backend keeps alpha active.
        r = request(port, post(QStringLiteral("/api/v1/switch"), R"({"model_id":"busy"})"));
        QCOMPARE(r.status, 409);
        QCOMPARE(api->status()["active_model"].get<std::string>(), std::string("alpha"));

        // Proxy: catalogue ID -> launch alias, client credentials stripped, chunked SSE decoded.
        const int before = switches.load();
        r = request(port, post(QStringLiteral("/v1/chat/completions"), R"({"model":"alpha","stream":true})",
                               "X-API-Key: should-not-leak\r\n"));
        QCOMPARE(switches.load(), before); // already active: no new switch
        QCOMPARE(r.status, 200);
        QCOMPARE(r.body, QByteArray("data: a\n\ndata: b\n\n"));
        QCOMPARE(r.headers.value(QStringLiteral("x-upstream")), QStringLiteral("yes"));
        QVERIFY(!r.headers.contains(QStringLiteral("transfer-encoding")));
        QVERIFY(r.headers.value(QStringLiteral("server")).startsWith(QLatin1String("AutoTuner/")));
        const QByteArray seen = upstream.received.get_future().get();
        QVERIFY(seen.startsWith("POST /v1/chat/completions HTTP/1.1"));
        QVERIFY(seen.contains("\"model\":\"Alias-alpha\""));
        QVERIFY(!seen.toLower().contains("authorization"));
        QVERIFY(!seen.toLower().contains("x-api-key"));
        QCOMPARE(api->status()["inflight_requests"].get<int>(), 0);

        r = request(port, post(QStringLiteral("/api/v1/stop"), "{}"));
        QCOMPARE(r.status, 200);
        QCOMPARE(api->status()["status"].get<std::string>(), std::string("idle"));

        r = request(port, post(QStringLiteral("/v1/chat/completions"), R"({"messages":[]})"));
        QCOMPARE(r.status, 409);
        QCOMPARE(r.json()["error"]["code"].get<std::string>(), std::string("no_active_model"));

        r = request(port, get(QStringLiteral("/nope")));
        QCOMPARE(r.status, 404);
        r = request(port, "PUT /api/v1/status HTTP/1.1\r\nHost: x\r\n\r\n");
        QCOMPARE(r.status, 501);
        r = request(port, "OPTIONS / HTTP/1.1\r\nHost: x\r\n\r\n");
        QCOMPARE(r.status, 204);
        QCOMPARE(r.headers.value(QStringLiteral("allow")), QStringLiteral("GET, POST, OPTIONS"));
        api->stop();
    }

    void discoveryFile()
    {
        QTemporaryDir dir;
        const QString path = dir.filePath(QStringLiteral("control_api.json"));
        Json p = discoveryPayload(true, 1233, kToken, QStringLiteral("5.6.4"), 99, QStringLiteral("2026-01-01T00:00:00Z"));
        QVERIFY(writeDiscoveryFile(path, p));
        const Json back = readDiscoveryFile(path);
        QCOMPARE(back["token"].get<std::string>(), kToken.toStdString());
        QCOMPARE(back["base_url"].get<std::string>(), std::string("http://127.0.0.1:1233"));
        p = discoveryPayload(false, 1233, kToken);
        QVERIFY(!p.contains("token"));
        QVERIFY(readDiscoveryFile(dir.filePath(QStringLiteral("missing.json"))).empty());
    }

    void catalogueHelpersParity()
    {
        const Json &g = golden()["control"];
        QVERIFY(g.size() > 3);
        for (const auto &c : g["model_ids"]) {
#ifndef Q_OS_WIN
            QSKIP("golden IDs use Windows path normalisation");
#endif
            QCOMPARE(controlModelId(q(c["name"]), q(c["path"])), q(c["out"]));
        }
        for (const auto &c : g["quant"])
            QCOMPARE(controlQuantLabel(q(c["name"])), q(c["out"]));
        for (const auto &c : g["runtime_ids"])
            QCOMPARE(controlRuntimeId(q(c["label"])), q(c["out"]));
        for (const auto &c : g["backends"])
            QCOMPARE(controlRuntimeBackend(q(c["label"]), q(c["binary"])), q(c["out"]));
        for (const auto &c : g["command_values"]) {
            const auto v = commandValue(list(c["command"]), list(c["flags"]));
            QCOMPARE(v.has_value(), !c["out"].is_null());
            if (v)
                QCOMPARE(*v, q(c["out"]));
        }
        for (const auto &c : g["redacted"])
            QCOMPARE(redactedCommandList(list(c["command"])), list(c["out"]));
        for (const auto &c : g["api_keys"]) {
            const auto v = extractServerApiKey(list(c["command"]));
            QCOMPARE(v.has_value(), !c["out"].is_null());
            if (v)
                QCOMPARE(*v, q(c["out"]));
        }
    }
};

QTEST_GUILESS_MAIN(ControlApiTest)
#include "test_control_api.moc"
