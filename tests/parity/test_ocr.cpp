// Parity of the native OCR workflow (ocr/OcrWorkflow) with the unmodified
// ocr_workflow.py (golden/ocr.json): pure helpers and complete OCR jobs. Both
// sides run against the same native fake_llama_server, whose chat-completions
// answer describes the received PNG (size and gray/rgb), so rendering,
// normalization, request schema, outputs and manifest are compared exactly.

#include "ocr/OcrWorkflow.h"

#include "core/PyCompat.h"
#include "settings/AppSettings.h"
#include "tuning/Benchmark.h"

#include <QCoreApplication>
#include <QDir>
#include <QDirIterator>
#include <QElapsedTimer>
#include <QFile>

#include <QImage>
#include <QProcess>
#include <QRegularExpression>
#include <QTcpServer>
#include <QTemporaryDir>
#include <QTest>
#include <QThread>

#include <cstdio>
#include <exception>
#include <thread>

using namespace autotuner;
using namespace autotuner::ocr;

namespace {

const Json &golden()
{
    static Json data = [] {
        QFile f(QStringLiteral(AUTOTUNER_TEST_FIXTURES "/golden/ocr.json"));
        if (!f.open(QIODevice::ReadOnly))
            qFatal("missing ocr.json");
        const QByteArray b = f.readAll();
        return Json::parse(b.constData(), b.constData() + b.size());
    }();
    return data;
}

QString q(const Json &v)
{
    return QString::fromStdString(v.get<std::string>());
}

Json js(const QString &s)
{
    return Json(s.toStdString());
}

QString fixRoot()
{
    return QDir::toNativeSeparators(QFileInfo(QStringLiteral(AUTOTUNER_TEST_FIXTURES "/ocr")).canonicalFilePath());
}

int freePort()
{
    QTcpServer s;
    s.listen(QHostAddress::LocalHost, 0);
    return s.serverPort();
}

struct Normaliser {
    QString outRoot;
    int port = 0;

    QString text(QString value) const
    {
        for (const auto &[root, token] : {std::pair{outRoot, QStringLiteral("<OUT>")}, std::pair{fixRoot(), QStringLiteral("<FIX>")}}) {
            if (root.isEmpty())
                continue;
            value.replace(QString(root).replace(QLatin1String("\\"), QLatin1String("\\\\")), token);
            value.replace(root, token);
        }
        value.replace(QStringLiteral("127.0.0.1:%1").arg(port), QStringLiteral("127.0.0.1:<PORT>"));
        static const QRegularExpression stamp(QStringLiteral(R"(AutoTuner-OCR-\d{8}-\d{6}(-\d+)?)"));
        value.replace(stamp, QStringLiteral("AutoTuner-OCR-<STAMP>"));
        return value;
    }

    Json json(const Json &v) const
    {
        if (v.is_object()) {
            Json out = Json::object();
            for (auto it = v.begin(); it != v.end(); ++it) {
                if (it.key() == "created_utc")
                    out[it.key()] = "<TS>";
                else if (it.key() == "elapsed_seconds")
                    out[it.key()] = 0;
                else
                    out[it.key()] = json(it.value());
            }
            return out;
        }
        if (v.is_array()) {
            Json out = Json::array();
            for (const Json &item : v)
                out.push_back(json(item));
            return out;
        }
        if (v.is_string())
            return js(text(q(v)));
        return v;
    }
};

Json snapshot(const QString &outRoot, const Normaliser &n)
{
    QStringList files;
    QDirIterator it(outRoot, QDir::Files | QDir::Hidden, QDirIterator::Subdirectories);
    while (it.hasNext())
        files << it.next();
    QMap<QString, Json> sorted;
    for (const QString &path : files) {
        const QString rel = n.text(QDir(outRoot).relativeFilePath(path));
        QFile f(path);
        if (!f.open(QIODevice::ReadOnly))
            continue;
        const QByteArray bytes = f.readAll();
        Json entry = Json::object();
        if (path.endsWith(QLatin1String(".png"))) {
            const QImage image(path);
            entry["png"] = Json::array({image.width(), image.height(),
                                        image.format() == QImage::Format_Grayscale8 ? "gray" : "rgb"});
        } else if (path.endsWith(QLatin1String(".pdf"), Qt::CaseInsensitive)) {
            entry["pdf"] = true;
        } else if (QFileInfo(path).fileName() == QLatin1String("manifest.json")) {
            entry["json"] = n.json(Json::parse(bytes.toStdString()));
        } else {
            entry["text"] = js(n.text(QString::fromUtf8(bytes)));
        }
        sorted.insert(rel, entry);
    }
    // Python sorted(rglob) on full paths == relative order here.
    Json out = Json::object();
    QStringList keys = sorted.keys();
    std::sort(keys.begin(), keys.end(), [](const QString &a, const QString &b) { return py::less(a, b); });
    for (const QString &k : keys)
        out[k.toStdString()] = sorted.value(k);
    return out;
}

class FakeServer {
public:
    FakeServer() : port(freePort())
    {
        proc.start(QStringLiteral(AUTOTUNER_FAKE_SERVER),
                   {QStringLiteral("--port"), QString::number(port), QStringLiteral("-a"), QStringLiteral("ocr-alias")});
        proc.waitForStarted();
        for (int i = 0; i < 300 && !tuning::bench::tcpConnectable(QStringLiteral("127.0.0.1"), port, 0.2); ++i)
            QThread::msleep(20);
    }
    ~FakeServer()
    {
        proc.kill();
        proc.waitForFinished(5000);
    }
    int port;
    QProcess proc;
};

QString typeName(const std::exception &exc)
{
    if (dynamic_cast<const OcrCancelled *>(&exc))
        return QStringLiteral("OcrCancelled");
    if (dynamic_cast<const OcrWorkflowError *>(&exc))
        return QStringLiteral("OcrWorkflowError");
    if (dynamic_cast<const std::invalid_argument *>(&exc))
        return QStringLiteral("ValueError");
    return QStringLiteral("OSError");
}

} // namespace

class OcrParityTest : public QObject {
    Q_OBJECT

private slots:
    void initTestCase()
    {
#ifndef Q_OS_WIN
        QSKIP("OCR golden jobs were recorded on Windows (paths, separators)");
#endif
    }

    void pageRanges()
    {
        for (const auto &c : golden()["page_ranges"]) {
            Json got = Json::object();
            got["spec"] = c["spec"];
            got["count"] = c["count"];
            try {
                Json pages = Json::array();
                for (int p : parsePageRange(q(c["spec"]), c["count"].get<int>()))
                    pages.push_back(p);
                got["out"] = pages;
            } catch (const std::invalid_argument &exc) {
                got["error"] = exc.what();
            }
            QVERIFY2(got == c, (got.dump() + " != " + c.dump()).c_str());
        }
    }

    void helpers()
    {
        for (const auto &c : golden()["grounding"])
            QCOMPARE(stripGroundingMarkup(q(c["in"])), q(c["out"]));
        for (const auto &c : golden()["redact"]) {
            QStringList in;
            for (const auto &t : c["in"])
                in << q(t);
            Json got = Json::array();
            for (const QString &t : redactCommand(in))
                got.push_back(js(t));
            QVERIFY2(got == c["out"], got.dump().c_str());
        }
        for (const auto &c : golden()["stems"])
            QCOMPARE(safeStem(q(c["in"])), q(c["out"]));
        for (const auto &c : golden()["urls"])
            QCOMPARE(clientBaseUrl(q(c["host"]), c["port"].get<int>()), q(c["out"]));
        for (const auto &c : golden()["splitlines"]) {
            Json got = Json::array();
            for (const QString &l : pySplitlines(q(c["in"])))
                got.push_back(js(l));
            QVERIFY2(got == c["out"], (c["in"].dump() + " -> " + got.dump()).c_str());
        }
        for (const auto &c : golden()["options"]) {
            const Json &in = c["in"];
            OcrJobOptions o;
            for (const auto &p : in["inputs"])
                o.inputs << q(p);
            o.outputDir = q(in["out"]);
            o.prompt = QStringLiteral(" p ");
            o.maxTokens = in["tokens"].get<long long>();
            o.dpi = in["dpi"].get<long long>();
            o.outputFormat = q(in["fmt"]);
            o.requestTimeoutSeconds = in["timeout"].get<long long>();
            o.pageRange = QStringLiteral("  1-2 ");
            const OcrJobOptions n = o.normalized();
            Json inputs = Json::array();
            for (const QString &p : n.inputs)
                inputs.push_back(js(p));
            const Json got{{"inputs", inputs},
                           {"output_dir", js(n.outputDir)},
                           {"prompt", js(n.prompt)},
                           {"max_tokens", n.maxTokens},
                           {"dpi", n.dpi},
                           {"page_range", js(n.pageRange)},
                           {"output_format", js(n.outputFormat)},
                           {"request_timeout_seconds", n.requestTimeoutSeconds}};
            QVERIFY2(got == c["out"], (got.dump() + " != " + c["out"].dump()).c_str());
        }
    }

    void discovery()
    {
        const QString fix = fixRoot();
        const QStringList found = discoverInputFiles({fix + QStringLiteral("\\tree"), fix + QStringLiteral("\\inputs\\gray.png"),
                                                      fix + QStringLiteral("\\tree\\b.jpeg")});
        Json got = Json::array();
        Normaliser n;
        for (const QString &p : found)
            got.push_back(js(n.text(p)));
        QVERIFY2(got == golden()["discover"], got.dump().c_str());
    }

    void serverProbes()
    {
        FakeServer server;
        const auto ids = serverModelIds(QStringLiteral("http://127.0.0.1:%1").arg(server.port));
        QVERIFY(ids.has_value());
        Json got = Json::array();
        for (const QString &id : *ids)
            got.push_back(js(id));
        QCOMPARE(got, golden()["models"]);
        QCOMPARE(tcpPortInUse(QStringLiteral("0.0.0.0"), server.port), golden()["port_in_use"].get<bool>());
        QCOMPARE(tcpPortInUse(QStringLiteral("127.0.0.1"), freePort()), golden()["port_free"].get<bool>());
    }

    void jobs_data()
    {
        QTest::addColumn<int>("index");
        const Json &jobs = golden()["jobs"];
        for (int i = 0; i < int(jobs.size()); ++i)
            QTest::newRow(jobs[size_t(i)]["name"].get<std::string>().c_str()) << i;
    }

    void jobs()
    {
        QFETCH(int, index);
        const Json &want = golden()["jobs"][size_t(index)];
        const Json &c = want["case"];
        if (c.value("needs_libreoffice", false) && !findLibreOffice())
            QSKIP("LibreOffice is not installed");
        QTemporaryDir tmp;
        QVERIFY(tmp.isValid());
        const QString outRoot = QDir::toNativeSeparators(QFileInfo(tmp.path()).canonicalFilePath());
        FakeServer server;
        Normaliser n{outRoot, server.port};
        OcrJobOptions o;
        for (const auto &p : c["inputs"])
            o.inputs << fixRoot() + QLatin1Char('\\') + QDir::toNativeSeparators(q(p));
        o.outputDir = outRoot + QStringLiteral("\\out");
        o.prompt = q(c["prompt"]);
        o.maxTokens = c.value("max_tokens", 4096);
        o.dpi = c.value("dpi", 220);
        o.pageRange = QString::fromStdString(c.value("page_range", std::string()));
        o.outputFormat = QString::fromStdString(c.value("output_format", std::string("markdown")));
        o.keepRendered = c.value("keep_rendered", false);
        o.stripGrounding = c.value("strip_grounding", false);
        o.continueOnError = c.value("continue_on_error", true);
        Json events = Json::array();
        OcrJobRunner runner(QStringLiteral("http://127.0.0.1:%1").arg(server.port), QStringLiteral("ocr-alias"), o,
                            QStringLiteral("Fake OCR"), 12345,
                            {QStringLiteral("llama-server"), QStringLiteral("--api-key"), QStringLiteral("secret"),
                             QStringLiteral("-m"), QStringLiteral("x.gguf")},
                            [&](const QString &stage, int current, int total, const QString &message) {
                                events.push_back(Json::array({js(stage), current, total, js(n.text(message))}));
                            });
        const QByteArray savedPath = qgetenv("PATH");
        const QByteArray savedPf = qgetenv("PROGRAMFILES");
        const QByteArray savedPf86 = qgetenv("PROGRAMFILES(X86)");
        if (c.value("hide_libreoffice", false)) {
            QStringList kept;
            for (const QString &p : QString::fromLocal8Bit(savedPath).split(QLatin1Char(';')))
                if (!p.contains(QLatin1String("libreoffice"), Qt::CaseInsensitive))
                    kept << p;
            qputenv("PATH", kept.join(QLatin1Char(';')).toLocal8Bit());
            qputenv("PROGRAMFILES", (outRoot + QStringLiteral("\\no-program-files")).toLocal8Bit());
            qputenv("PROGRAMFILES(X86)", (outRoot + QStringLiteral("\\no-program-files")).toLocal8Bit());
            QVERIFY(!findLibreOffice());
        }
        Json got = Json::object();
        got["name"] = want["name"];
        got["case"] = c;
        try {
            const OcrJobResult r = runner.run();
            got["result"] = Json{{"total_pages", r.totalPages},
                                 {"completed_pages", r.completedPages},
                                 {"failed_pages", r.failedPages},
                                 {"cancelled", r.cancelled},
                                 {"combined_output", js(n.text(r.combinedOutput))}};
        } catch (const std::exception &exc) {
            got["exception"] = Json{{"type", js(typeName(exc))}, {"message", js(n.text(exceptionText(exc)))}};
        }
        qputenv("PATH", savedPath);
        qputenv("PROGRAMFILES", savedPf);
        qputenv("PROGRAMFILES(X86)", savedPf86);
        got["events"] = events;
        got["files"] = snapshot(outRoot, n);
        for (auto it = got["files"].begin(); it != got["files"].end(); ++it)
            if (it.value().contains("json"))
                for (const auto &page : it.value()["json"].value("pages", Json::array()))
                    if (!page["error"].get<std::string>().empty())
                        qInfo("page error: %s", page.dump().c_str());
        // Compared as unordered JSON: Python sorts Windows paths case-insensitively.
        for (const char *key : {"name", "result", "exception", "events"}) {
            const nlohmann::json g = nlohmann::json::parse((got.contains(key) ? got[key] : Json()).dump());
            const nlohmann::json w = nlohmann::json::parse((want.contains(key) ? want[key] : Json()).dump());
            QVERIFY2(g == w, (std::string(key) + "\n  got  " + g.dump() + "\n  want " + w.dump()).c_str());
        }
        const nlohmann::json gf = nlohmann::json::parse(got["files"].dump());
        const nlohmann::json wf = nlohmann::json::parse(want["files"].dump());
        for (auto it = wf.begin(); it != wf.end(); ++it)
            QVERIFY2(gf.contains(it.key()) && gf[it.key()] == it.value(),
                     (it.key() + "\n  got  " + (gf.contains(it.key()) ? gf[it.key()].dump() : std::string("<missing>"))
                      + "\n  want " + it.value().dump())
                         .c_str());
        for (auto it = gf.begin(); it != gf.end(); ++it)
            QVERIFY2(wf.contains(it.key()), ("unexpected file " + it.key()).c_str());
    }

    void cancelStopsBlockedPageRequest()
    {
        QTemporaryDir tmp;
        QVERIFY(tmp.isValid());
        qputenv("FAKE_OCR_DELAY_MS", "60000");
        FakeServer server;
        qunsetenv("FAKE_OCR_DELAY_MS");
        OcrJobOptions o;
        o.inputs << fixRoot() + QStringLiteral("\\inputs\\gray.png") << fixRoot() + QStringLiteral("\\inputs\\rgba.png");
        o.outputDir = tmp.path();
        o.prompt = QStringLiteral("x");
        OcrJobRunner runner(QStringLiteral("http://127.0.0.1:%1").arg(server.port), QStringLiteral("ocr-alias"), o);
        std::atomic<bool> requesting{false};
        runner.setProgress([&](const QString &stage, int, int, const QString &) {
            if (stage == QLatin1String("ocr"))
                requesting = true;
        });
        OcrJobResult result;
        std::thread worker([&] { result = runner.run(); });
        QElapsedTimer wait;
        wait.start();
        while (!requesting && wait.elapsed() < 10000)
            QThread::msleep(10);
        QThread::msleep(200);
        QElapsedTimer t;
        t.start();
        runner.cancel();
        worker.join();
        qInfo("cancel took %lld ms", t.elapsed());
        QVERIFY(t.elapsed() < 2000);
        QVERIFY(result.cancelled);
        QFile manifest(result.manifestPath);
        QVERIFY(manifest.open(QIODevice::ReadOnly));
        const Json m = Json::parse(manifest.readAll().toStdString());
        QCOMPARE(m["status"].get<std::string>(), std::string("cancelled"));
        QCOMPARE(m["error"].get<std::string>(), std::string("OCR request cancelled"));
        QVERIFY(!QFileInfo::exists(QDir(result.jobDir).filePath(QStringLiteral("rendered"))));
    }
};

int main(int argc, char **argv)
{
    std::set_terminate([] {
        try {
            if (auto e = std::current_exception())
                std::rethrow_exception(e);
        } catch (const std::exception &exc) {
            std::fprintf(stderr, "FATAL: uncaught exception: %s\n", exc.what());
        } catch (...) {
            std::fprintf(stderr, "FATAL: uncaught non-std exception\n");
        }
        std::fflush(stderr);
        std::_Exit(3);
    });
    QCoreApplication app(argc, argv);
    OcrParityTest t;
    return QTest::qExec(&t, argc, argv);
}

#include "test_ocr.moc"
