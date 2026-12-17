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
#include <mutex>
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

QByteArray send(const QByteArray &method, const QString &path, const QByteArray &body, const QByteArray &extra = {})
{
    return method + " " + path.toUtf8() + " HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer " + kToken.toUtf8()
           + "\r\nContent-Type: application/json\r\nContent-Length: " + QByteArray::number(body.size()) + "\r\n" + extra
           + "\r\n" + body;
}

QByteArray post(const QString &path, const QByteArray &body, const QByteArray &extra = {})
{
    return send("POST", path, body, extra);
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
        // 5.7.3: PUT / PATCH are dispatched (and authenticated) like GET / POST.
        r = request(port, "PUT /api/v1/status HTTP/1.1\r\nHost: x\r\n\r\n");
        QCOMPARE(r.status, 401);
        r = request(port, send("PUT", QStringLiteral("/api/v1/status"), "{}"));
        QCOMPARE(r.status, 404);
        r = request(port, "DELETE /api/v1/status HTTP/1.1\r\nHost: x\r\n\r\n");
        QCOMPARE(r.status, 501);
        r = request(port, "OPTIONS / HTTP/1.1\r\nHost: x\r\n\r\n");
        QCOMPARE(r.status, 204);
        QCOMPARE(r.headers.value(QStringLiteral("allow")), QStringLiteral("GET, POST, PUT, PATCH, OPTIONS"));
        // No settings callbacks configured: the endpoints say so.
        r = request(port, get(QStringLiteral("/api/v1/models/alpha/settings")));
        QCOMPARE(r.status, 501);
        QCOMPARE(r.json()["error"]["code"].get<std::string>(), std::string("settings_unavailable"));
        r = request(port, send("PATCH", QStringLiteral("/api/v1/settings"), R"({"ctx":8192})"));
        QCOMPARE(r.status, 501);
        r = request(port, post(QStringLiteral("/api/v1/settings/reset"), ""));
        QCOMPARE(r.status, 501);
        api->stop();
    }

    // 5.7.3: settings endpoints, switch with settings / force_restart, model capability fields.
    void settingsEndpoints()
    {
        std::mutex mutex;
        QStringList calls; // "<action>:<model id>"
        Json lastPayload;
        Json lastSwitchOptions;
        std::atomic<int> switches{0};
        auto record = [&](const char *action) {
            return [&, action](const QString &id, const Json &payload) -> Json {
                std::lock_guard lock(mutex);
                calls << QStringLiteral("%1:%2").arg(QString::fromLatin1(action), id);
                lastPayload = payload;
                return Json{{"model_id", id.isEmpty() ? std::string("alpha") : id.toStdString()}, {"action", action}};
            };
        };
        ControlApiServer::Options o;
        o.port = 0;
        o.token = kToken;
        o.switchCallback = [&](const QString &id, double, const Json &options) -> Json {
            ++switches;
            std::lock_guard lock(mutex);
            lastSwitchOptions = options;
            return Json{{"backend_url", "http://127.0.0.1:9"}, {"alias", id.toStdString()}, {"detail", Json::object()}};
        };
        o.stopCallback = [](double) { return Json{{"status", "stopped"}}; };
        o.getSettingsCallback = record("get");
        o.updateSettingsCallback = record("update");
        o.resetSettingsCallback = record("reset");
        auto api = std::make_shared<ControlApiServer>(o);
        ApiModel moe = model(QStringLiteral("alpha"));
        moe.isMoe = true;
        moe.expertCount = 128;
        moe.expertUsedCountDefault = 8;
        moe.expertUsedCountOverridable = true;
        moe.indexerTopKDefault = 2048;
        moe.indexerKpool = 4;
        api->updateModels({moe, model(QStringLiteral("org/m"))});
        ApiRuntime rt;
        rt.id = QStringLiteral("rt1");
        rt.isDefault = true;
        api->updateRuntimes({rt});
        api->start();
        const int port = api->port();
        auto lastCall = [&] {
            std::lock_guard lock(mutex);
            return calls.isEmpty() ? QString() : calls.last();
        };
        auto payload = [&] {
            std::lock_guard lock(mutex);
            return lastPayload;
        };

        Response r = request(port, get(QStringLiteral("/api/v1/models")));
        QCOMPARE(r.status, 200);
        const Json first = r.json()["models"][0];
        QCOMPARE(first["is_moe"].get<bool>(), true);
        QCOMPARE(first["expert_count"].get<int>(), 128);
        QCOMPARE(first["expert_used_count_default"].get<int>(), 8);
        QCOMPARE(first["expert_used_count_overridable"].get<bool>(), true);
        QCOMPARE(first["indexer_top_k_default"].get<int>(), 2048);
        QCOMPARE(first["indexer_kpool"].get<int>(), 4);
        const Json second = r.json()["models"][1];
        QCOMPARE(second["is_moe"].get<bool>(), false);
        QVERIFY(second["expert_count"].is_null() && second["indexer_top_k_default"].is_null()
                && second["indexer_kpool"].is_null());

        // Read: per model (query options forwarded), global, unknown ID.
        r = request(port, get(QStringLiteral("/api/v1/models/alpha/settings?performance_target=safe&profile_slot=custom1&x=")));
        QCOMPARE(r.status, 200);
        QCOMPARE(lastCall(), QStringLiteral("get:alpha"));
        QCOMPARE(payload(), (Json{{"performance_target", "safe"}, {"profile_slot", "custom1"}}));
        r = request(port, get(QStringLiteral("/api/v1/models/org%2Fm/settings")));
        QCOMPARE(r.status, 200);
        QCOMPARE(lastCall(), QStringLiteral("get:org/m")); // an encoded slash stays part of the ID
        r = request(port, get(QStringLiteral("/api/v1/settings?model_id=alpha&runtime_id=rt1")));
        QCOMPARE(r.status, 200);
        QCOMPARE(payload()["runtime_id"].get<std::string>(), std::string("rt1"));
        r = request(port, get(QStringLiteral("/api/v1/settings")));
        QCOMPARE(r.status, 200);
        QCOMPARE(lastCall(), QStringLiteral("get:")); // the GUI resolves the active / selected model
        r = request(port, get(QStringLiteral("/api/v1/models/nope/settings")));
        QCOMPARE(r.status, 404);
        QCOMPARE(r.json()["error"]["code"].get<std::string>(), std::string("model_not_found"));
        r = request(port, get(QStringLiteral("/api/v1/settings?model_id=alpha&runtime_id=nope")));
        QCOMPARE(r.status, 409);

        // Update: POST / PUT / PATCH; restart and timeout_s stay with the server.
        for (const QByteArray &method : {QByteArray("POST"), QByteArray("PUT"), QByteArray("PATCH")}) {
            r = request(port, send(method, QStringLiteral("/api/v1/models/alpha/settings"),
                                   R"({"ctx":8192,"restart":true,"timeout_s":5,"runtime":"rt1"})"));
            QCOMPARE(r.status, 200);
            QCOMPARE(lastCall(), QStringLiteral("update:alpha"));
            const Json p = payload();
            QVERIFY(!p.contains("restart") && !p.contains("timeout_s"));
            QCOMPARE(p["ctx"].get<int>(), 8192);
            QCOMPARE(p["runtime_id"].get<std::string>(), std::string("rt1"));
            QCOMPARE(r.json()["restarted"].get<bool>(), false); // alpha is not running
        }
        QCOMPARE(switches.load(), 0);
        r = request(port, send("PATCH", QStringLiteral("/api/v1/settings"), R"({"model":"alpha","apply_if_active":"yes"})"));
        QCOMPARE(r.status, 400);
        r = request(port, send("PATCH", QStringLiteral("/api/v1/settings"), R"([1])"));
        QCOMPARE(r.status, 400);
        r = request(port, send("PATCH", QStringLiteral("/api/v1/settings"), R"({"model_id":"nope","ctx":1})"));
        QCOMPARE(r.status, 404);

        // switch with settings: forwarded, and it always (re)starts.
        r = request(port, post(QStringLiteral("/api/v1/switch"), R"({"model_id":"alpha","settings":[1]})"));
        QCOMPARE(r.status, 400);
        r = request(port, post(QStringLiteral("/api/v1/switch"), R"({"model_id":"alpha","force_restart":"yes"})"));
        QCOMPARE(r.status, 400);
        r = request(port, post(QStringLiteral("/api/v1/switch"), R"({"model_id":"alpha"})"));
        QCOMPARE(r.status, 200);
        QCOMPARE(switches.load(), 1);
        QVERIFY(!lastSwitchOptions.contains("settings") && !lastSwitchOptions.contains("force_restart"));
        r = request(port, post(QStringLiteral("/api/v1/switch"), R"({"model_id":"alpha"})"));
        QCOMPARE(switches.load(), 1); // already active
        r = request(port, post(QStringLiteral("/api/v1/switch"), R"({"model_id":"alpha","overrides":{"expert_used_count":6}})"));
        QCOMPARE(r.status, 200);
        QCOMPARE(switches.load(), 2);
        QCOMPARE(lastSwitchOptions["settings"]["expert_used_count"].get<int>(), 6);
        QCOMPARE(lastSwitchOptions["force_restart"].get<bool>(), true);
        r = request(port, post(QStringLiteral("/api/v1/switch"), R"({"model_id":"alpha","force_restart":true})"));
        QCOMPARE(switches.load(), 3);
        QVERIFY(!lastSwitchOptions.contains("settings"));

        // restart=true on the active model restarts it and returns the new status.
        r = request(port, send("PATCH", QStringLiteral("/api/v1/models/alpha/settings"), R"({"ctx":4096,"restart":true})"));
        QCOMPARE(r.status, 200);
        QCOMPARE(r.json()["restarted"].get<bool>(), true);
        QCOMPARE(r.json()["status"]["active_model"].get<std::string>(), std::string("alpha"));
        QCOMPARE(switches.load(), 4);
        QCOMPARE(lastSwitchOptions["force_restart"].get<bool>(), true);
        r = request(port, send("PATCH", QStringLiteral("/api/v1/models/alpha/settings"), R"({"ctx":4096})"));
        QVERIFY(!r.json().contains("restarted"));
        QCOMPARE(switches.load(), 4);

        // Reset: {"reset": true} on the settings route, or the reset route (body optional).
        r = request(port, send("PUT", QStringLiteral("/api/v1/models/alpha/settings"), R"({"reset":true})"));
        QCOMPARE(r.status, 200);
        QCOMPARE(lastCall(), QStringLiteral("reset:alpha"));
        r = request(port, post(QStringLiteral("/api/v1/models/alpha/settings/reset"), ""));
        QCOMPARE(r.status, 200);
        QCOMPARE(lastCall(), QStringLiteral("reset:alpha"));
        r = request(port, post(QStringLiteral("/api/v1/settings/reset"), R"({"model_id":"alpha","restart":true})"));
        QCOMPARE(r.status, 200);
        QCOMPARE(r.json()["restarted"].get<bool>(), true);
        QCOMPARE(switches.load(), 5);
        r = request(port, send("PUT", QStringLiteral("/api/v1/models/alpha/settings/reset"), "{}"));
        QCOMPARE(r.status, 404); // reset is POST only
        QVERIFY(api->status().contains("memory"));
        api->stop();
    }

    // 5.8.0: a server the GUI launched by hand shows up as managed_by "manual";
    // stop needs force=true and settings changes never restart it.
    void manualServerProtection()
    {
        std::atomic<int> switches{0};
        std::atomic<int> stops{0};
        ControlApiServer::Options o;
        o.port = 0;
        o.token = kToken;
        o.switchCallback = [&](const QString &id, double, const Json &) -> Json {
            ++switches;
            return Json{{"backend_url", "http://127.0.0.1:9"}, {"alias", id.toStdString()}, {"detail", Json::object()}};
        };
        o.stopCallback = [&](double) {
            ++stops;
            return Json{{"status", "stopped"}};
        };
        o.updateSettingsCallback = [](const QString &id, const Json &) { return Json{{"model_id", id.toStdString()}}; };
        o.resetSettingsCallback = [](const QString &id, const Json &) { return Json{{"model_id", id.toStdString()}}; };
        auto api = std::make_shared<ControlApiServer>(o);
        api->updateModels({model(QStringLiteral("alpha")), model(QStringLiteral("beta"))});
        ApiRuntime rt;
        rt.id = QStringLiteral("rt1");
        rt.isDefault = true;
        api->updateRuntimes({rt});
        api->start();
        const int port = api->port();

        QVERIFY(api->status()["managed_by"].is_null());
        // Loading, then ready.
        api->syncExternalServer(QStringLiteral("alpha"), QStringLiteral("Alpha"), QStringLiteral("http://127.0.0.1:8080"),
                                std::nullopt, {}, Json::object(), false);
        Json st = api->status();
        QCOMPARE(st["status"].get<std::string>(), std::string("loading"));
        QCOMPARE(st["managed_by"].get<std::string>(), std::string("manual"));
        api->syncExternalServer(QStringLiteral("alpha"), QStringLiteral("Alpha"), QStringLiteral("http://127.0.0.1:8080"),
                                QStringLiteral("k"), {}, Json{{"pid", 42}}, true);
        Response r = request(port, get(QStringLiteral("/api/v1/status")));
        QCOMPARE(r.status, 200);
        QCOMPARE(r.json()["status"].get<std::string>(), std::string("ready"));
        QCOMPARE(r.json()["managed_by"].get<std::string>(), std::string("manual"));
        QCOMPARE(r.json()["active_model"].get<std::string>(), std::string("alpha"));
        QCOMPARE(r.json()["active_runtime"].get<std::string>(), std::string("rt1"));
        QCOMPARE(r.json()["pid"].get<int>(), 42);

        // Stop without force is refused, the manual server keeps running.
        r = request(port, post(QStringLiteral("/api/v1/stop"), ""));
        QCOMPARE(r.status, 409);
        QCOMPARE(r.json()["error"]["code"].get<std::string>(), std::string("manual_server_protected"));
        r = request(port, post(QStringLiteral("/api/v1/stop"), R"({"force":false})"));
        QCOMPARE(r.status, 409);
        QCOMPARE(stops.load(), 0);
        QCOMPARE(api->status()["managed_by"].get<std::string>(), std::string("manual"));

        // Settings changes with restart=true are saved but do not restart it.
        r = request(port, send("PATCH", QStringLiteral("/api/v1/models/alpha/settings"), R"({"ctx":4096,"restart":true})"));
        QCOMPARE(r.status, 200);
        QCOMPARE(r.json()["restarted"].get<bool>(), false);
        QCOMPARE(r.json()["restart_skipped_reason"].get<std::string>(), std::string("manual_server_protected"));
        r = request(port, post(QStringLiteral("/api/v1/settings/reset"), R"({"model_id":"alpha","restart":true})"));
        QCOMPARE(r.json()["restart_skipped_reason"].get<std::string>(), std::string("manual_server_protected"));
        QCOMPARE(switches.load(), 0);

        // clearExternal ignores a different backend; clearActive(onlyOrigin) only matches its origin.
        api->clearExternal(QStringLiteral("http://127.0.0.1:9999"));
        QCOMPARE(api->status()["status"].get<std::string>(), std::string("ready"));
        api->clearActive({}, QStringLiteral("api"));
        QCOMPARE(api->status()["status"].get<std::string>(), std::string("ready"));

        // A forced stop works and clears the status.
        r = request(port, post(QStringLiteral("/api/v1/stop"), R"({"force":true})"));
        QCOMPARE(r.status, 200);
        QCOMPARE(stops.load(), 1);
        QCOMPARE(api->status()["status"].get<std::string>(), std::string("idle"));

        // An API-managed server wins over a background sync and stops without force.
        r = request(port, post(QStringLiteral("/api/v1/switch"), R"({"model_id":"beta"})"));
        QCOMPARE(r.status, 200);
        QCOMPARE(r.json()["managed_by"].get<std::string>(), std::string("api"));
        api->syncExternalServer(QStringLiteral("alpha"), {}, QStringLiteral("http://127.0.0.1:8080"));
        QCOMPARE(api->status()["active_model"].get<std::string>(), std::string("beta"));
        api->clearExternal();
        QCOMPARE(api->status()["active_model"].get<std::string>(), std::string("beta"));
        r = request(port, post(QStringLiteral("/api/v1/stop"), ""));
        QCOMPARE(r.status, 200);
        QCOMPARE(stops.load(), 2);
        QVERIFY(api->status()["managed_by"].is_null());
        api->stop();
    }

    // 5.7.9: /api/v1/lora-adapters against a fake llama-server.
    void loraAdapters()
    {
        Json live = Json::parse(R"([{"id":0,"path":"/l/Cyber-LoRA.gguf","scale":1.0},{"id":1,"path":"/l/story-a.gguf","scale":0.5},
                                    {"id":2,"path":"/l/story-b.gguf","scale":0.0}])");
        std::atomic<bool> quit{false};
        std::atomic<int> getStatus{200}, postStatus{200};
        std::atomic<bool> chunked{false};
        std::promise<int> ready;
        auto backendPort = ready.get_future();
        std::mutex mutex;
        QByteArray lastRequest;
        std::thread backend([&] {
            QTcpServer srv;
            srv.listen(QHostAddress::LocalHost, 0);
            ready.set_value(srv.serverPort());
            while (!quit) {
                if (!srv.waitForNewConnection(50))
                    continue;
                std::unique_ptr<QTcpSocket> s(srv.nextPendingConnection());
                QByteArray req;
                while (!req.contains("\r\n\r\n") && s->waitForReadyRead(5000))
                    req += s->readAll();
                const qsizetype split = req.indexOf("\r\n\r\n");
                qsizetype len = 0;
                for (const QByteArray &l : req.left(split).split('\n'))
                    if (l.toLower().startsWith("content-length:"))
                        len = l.mid(15).trimmed().toLongLong();
                while (req.size() - split - 4 < len && s->waitForReadyRead(5000))
                    req += s->readAll();
                std::lock_guard lock(mutex);
                lastRequest = req;
                const bool isPost = req.startsWith("POST");
                const int status = isPost ? postStatus : getStatus;
                QByteArray body = "{\"success\":true}";
                if (isPost && status == 200) {
                    for (const Json &c : Json::parse(req.mid(split + 4).toStdString()))
                        live[c["id"].get<size_t>()]["scale"] = c["scale"];
                } else if (!isPost) {
                    body = QByteArray::fromStdString(live.dump());
                }
                QByteArray head = "HTTP/1.1 " + QByteArray::number(status) + " X\r\n";
                if (chunked)
                    s->write(head + "Transfer-Encoding: chunked\r\n\r\n" + QByteArray::number(body.size(), 16) + "\r\n" + body
                             + "\r\n0\r\n\r\n");
                else
                    s->write(head + "Content-Length: " + QByteArray::number(body.size()) + "\r\n\r\n" + body);
                s->waitForBytesWritten(5000);
                s->disconnectFromHost();
                if (s->state() != QAbstractSocket::UnconnectedState)
                    s->waitForDisconnected(2000);
            }
        });
        const int upstream = backendPort.get();
        std::atomic<int> updates{0};
        ControlApiServer::Options o;
        o.port = 0;
        o.token = kToken;
        o.switchCallback = [&](const QString &, double, const Json &) -> Json {
            return Json{{"backend_url", "http://127.0.0.1:" + std::to_string(upstream)},
                        {"backend_api_key", "secret"},
                        {"alias", "a"},
                        {"detail", {{"model", Json::object()}, {"launch", Json::object()}}}};
        };
        o.stopCallback = [](double) { return Json::object(); };
        o.loraUpdatedCallback = [&](const Json &) { ++updates; };
        auto api = std::make_shared<ControlApiServer>(o);
        ApiModel alpha = model(QStringLiteral("alpha"));
        alpha.availableLoras = Json::array({Json{{"filename", "x.gguf"}}});
        api->updateModels({alpha});
        api->start();
        const int port = api->port();
        const QString route = QStringLiteral("/api/v1/lora-adapters");
        auto code = [](const Response &r) { return QString::fromStdString(r.json()["error"]["code"].get<std::string>()); };

        Response r = request(port, get(QStringLiteral("/api/v1/models")));
        QCOMPARE(r.json()["models"][0]["lora_count"].get<int>(), 1);
        r = request(port, get(route, false));
        QCOMPARE(r.status, 401);
        r = request(port, get(route));
        QCOMPARE(r.status, 409);
        QCOMPARE(code(r), QStringLiteral("no_active_model"));
        r = request(port, post(QStringLiteral("/api/v1/switch"), R"({"model_id":"alpha"})"));
        QCOMPARE(r.status, 200);

        r = request(port, get(route));
        QCOMPARE(r.status, 200);
        QCOMPARE(r.json()["count"].get<int>(), 3);
        QCOMPARE(r.json()["active_count"].get<int>(), 2);
        QCOMPARE(r.json()["adapters"][0]["name"].get<std::string>(), std::string("Cyber-LoRA"));
        QCOMPARE(updates.load(), 1);
        {
            std::lock_guard lock(mutex);
            QVERIFY(lastRequest.contains("Authorization: Bearer secret"));
        }

        auto scales = [&](const Response &x) {
            QList<double> out;
            const Json body = x.json();
            for (const Json &a : body["adapters"])
                out << a["scale"].get<double>();
            return out;
        };
        // merge keeps the others, without it they are switched off.
        r = request(port, send("PATCH", route, R"({"adapters":[{"name":"cyber","scale":0.8}],"merge":true})"));
        QCOMPARE(r.status, 200);
        QCOMPARE(scales(r), (QList<double>{0.8, 0.5, 0.0}));
        chunked = true;
        r = request(port, post(route, R"([{"id":2,"scale":1.5},{"filename":"STORY-A.gguf","enabled":false}])"));
        QCOMPARE(r.status, 200);
        QCOMPARE(scales(r), (QList<double>{0.0, 0.0, 1.5}));
        QCOMPARE(api->status()["model"]["lora_adapters"][2]["scale"].get<double>(), 1.5);
        QCOMPARE(api->status()["launch"]["lora_adapters"][2]["scale"].get<double>(), 1.5);
        r = request(port, send("PUT", route, R"({"disable_all":true})"));
        QCOMPARE(r.json()["active_count"].get<int>(), 0);
        chunked = false;

        const QList<std::tuple<QByteArray, int, QString>> bad{
            {R"([{"name":"story"}])", 400, QStringLiteral("ambiguous_lora")},
            {R"([{"name":"nope"}])", 404, QStringLiteral("lora_not_found")},
            {R"([{"id":9}])", 404, QStringLiteral("lora_not_found")},
            {R"([{"id":true}])", 400, QStringLiteral("invalid_request")},
            {R"([{"scale":1}])", 400, QStringLiteral("invalid_request")},
            {R"([{"id":0,"scale":11}])", 400, QStringLiteral("invalid_request")},
            {R"([{"id":0,"scale":true}])", 400, QStringLiteral("invalid_request")},
            {R"([7])", 400, QStringLiteral("invalid_request")},
            {R"({"x":1})", 400, QStringLiteral("invalid_request")},
            {R"(5)", 400, QStringLiteral("invalid_request")},
            {R"({)", 400, QStringLiteral("invalid_json")}};
        for (const auto &[body, status, want] : bad) {
            r = request(port, post(route, body));
            QVERIFY2(r.status == status && code(r) == want, (body + " -> " + r.body).constData());
        }
        postStatus = 500;
        r = request(port, post(route, R"([{"id":0}])"));
        QCOMPARE(r.status, 502);
        QCOMPARE(code(r), QStringLiteral("lora_apply_failed"));
        getStatus = 404;
        r = request(port, get(route));
        QCOMPARE(r.status, 501);
        QCOMPARE(code(r), QStringLiteral("lora_unsupported"));
        getStatus = 200;
        {
            std::lock_guard lock(mutex);
            live = Json::array();
        }
        r = request(port, post(route, R"({"disable_all":true})"));
        QCOMPARE(r.status, 409);
        QCOMPARE(code(r), QStringLiteral("no_loras_loaded"));
        quit = true;
        backend.join();
        r = request(port, get(route));
        QCOMPARE(r.status, 502);
        QCOMPARE(code(r), QStringLiteral("backend_unreachable"));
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
