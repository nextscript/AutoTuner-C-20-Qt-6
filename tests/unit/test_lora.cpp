// LoRA adapters (5.7.9): launch plan, command line, memory accounting, saved
// selection, live adapter lists, configuration dialog and the readiness probe
// against a small /lora-adapters server.

#include "GgufWriter.h"

#include "gguf/LoraAdapters.h"
#include "gui/LoraDialogs.h"
#include "gui/ServerProbe.h"
#include "gui/Widgets.h"
#include "tuning/CommandBuilder.h"
#include "tuning/ComputeConfig.h"
#include "tuning/ModelOverrides.h"

#include <QDoubleSpinBox>
#include <QPushButton>
#include <QSignalSpy>
#include <QTcpServer>
#include <QTcpSocket>
#include <QTemporaryDir>
#include <QtTest>

using namespace autotuner;
using autotuner::testing::GgufWriter;

namespace {

gguf::LoraAdapterSpec spec(const QString &path, double scale = 1.0, bool enabled = true)
{
    gguf::LoraAdapterSpec s;
    s.path = path;
    s.scale = scale;
    s.enabled = enabled;
    return s;
}

// GET/POST /lora-adapters in the caller's event loop.
struct LoraServer : QTcpServer {
    Json adapters = Json::parse(R"([{"id":0,"path":"/l/a.gguf","scale":1.0},{"id":1,"path":"/l/b.gguf","scale":1.0}])");
    int posts = 0;
    QByteArray authorization;
    bool supported = true;
    LoraServer()
    {
        listen(QHostAddress::LocalHost, 0);
        connect(this, &QTcpServer::newConnection, this, [this] {
            while (QTcpSocket *s = nextPendingConnection()) {
                auto buffer = std::make_shared<QByteArray>();
                connect(s, &QTcpSocket::disconnected, s, &QObject::deleteLater);
                connect(s, &QTcpSocket::readyRead, s, [this, s, buffer] {
                    *buffer += s->readAll();
                    const qsizetype split = buffer->indexOf("\r\n\r\n");
                    if (split < 0)
                        return;
                    qsizetype length = 0;
                    for (const QByteArray &line : buffer->left(split).split('\n')) {
                        if (line.toLower().startsWith("content-length:"))
                            length = line.mid(15).trimmed().toLongLong();
                        if (line.toLower().startsWith("authorization:"))
                            authorization = line.mid(14).trimmed();
                    }
                    if (buffer->size() < split + 4 + length)
                        return;
                    answer(s, buffer->left(buffer->indexOf('\r')), buffer->mid(split + 4, length));
                    buffer->clear();
                });
            }
        });
    }
    QString url() const { return QStringLiteral("http://127.0.0.1:%1").arg(serverPort()); }
    void answer(QTcpSocket *s, const QByteArray &line, const QByteArray &body)
    {
        QByteArray out = "{\"status\":\"ok\"}";
        int status = 200;
        if (line.contains("/lora-adapters")) {
            if (!supported) {
                status = 404;
            } else if (line.startsWith("POST")) {
                ++posts;
                for (const Json &change : Json::parse(body.toStdString()))
                    adapters[change["id"].get<size_t>()]["scale"] = change["scale"];
                out = "{\"success\":true}";
            } else {
                out = QByteArray::fromStdString(adapters.dump());
            }
        }
        s->write("HTTP/1.1 " + QByteArray::number(status) + " X\r\nContent-Type: application/json\r\nContent-Length: "
                 + QByteArray::number(out.size()) + "\r\nConnection: close\r\n\r\n" + out);
        s->disconnectFromHost();
    }
};

} // namespace

class LoraTest : public QObject {
    Q_OBJECT
private slots:
    void launchPlan()
    {
        QVERIFY(tuning::resolveLoraLaunchPlan({}, true).flags.isEmpty());
        const QString a = QStringLiteral("/l/a.gguf"), b = QStringLiteral("/l/b.gguf");
        const QString na = QDir::toNativeSeparators(a), nb = QDir::toNativeSeparators(b);

        auto plan = tuning::resolveLoraLaunchPlan({spec(a), spec(b), spec(a)});
        QCOMPARE(plan.flags, (QStringList{QStringLiteral("--lora"), na, QStringLiteral("--lora"), nb}));
        QVERIFY(plan.startupScales.empty());
        QVERIFY(!plan.initWithoutApply);

        plan = tuning::resolveLoraLaunchPlan({spec(a, 0.5), spec(b, 1.0, false)});
        QCOMPARE(plan.flags.last(), QStringLiteral("--lora-init-without-apply"));
        QVERIFY(plan.initWithoutApply);
        QCOMPARE(plan.startupScales.size(), size_t(2));
        QCOMPARE(plan.startupScales[0]["scale"].get<double>(), 0.5);
        QCOMPARE(plan.startupScales[1]["scale"].get<double>(), 0.0);

        // Preloading posts the zeros as well.
        plan = tuning::resolveLoraLaunchPlan({spec(a, 0.5)}, true);
        QCOMPARE(plan.startupScales[0]["scale"].get<double>(), 0.0);

        plan = tuning::resolveLoraLaunchPlan({spec(a, 0.5), spec(b)}, false, false);
        QCOMPARE(plan.flags, (QStringList{QStringLiteral("--lora-scaled"), na + QStringLiteral(":0.5"),
                                          QStringLiteral("--lora"), nb}));
        // A ':' in the path cannot be told from the scale separator.
        plan = tuning::resolveLoraLaunchPlan({spec(QStringLiteral("C:/l/a.gguf"), 0.5)}, false, false);
        QVERIFY(!plan.flags.contains(QStringLiteral("--lora-scaled")));
        QVERIFY(plan.initWithoutApply);
    }

    void commandDoesNotRepeatAdapters()
    {
        QTemporaryDir tmp;
        gguf::ModelEntry model;
        model.path = tmp.filePath(QStringLiteral("m.gguf"));
        model.name = QStringLiteral("m");
        model.loraAdapters = {spec(tmp.filePath(QStringLiteral("a.gguf")))};
        const QString a = QDir::toNativeSeparators(model.loraAdapters[0].path);
        tuning::BuildCommandOptions o;
        o.serverBinary = QStringLiteral("no-such-llama-server");
        o.extraArgs = {QStringLiteral("--lora"), a, QStringLiteral("--lora"), QStringLiteral("other.gguf")};
        tuning::RuntimeProbe probe = tuning::RuntimeProbe::native();
        probe.buildNumber = [](const QString &) -> std::optional<int> { return std::nullopt; };
        probe.versionOutput = [](const QString &) { return QString(); };
        probe.hasMarkers = [](const QString &, const QStringList &) { return true; };
        probe.readMetadata = [](const QString &) { return Json::object(); };
        probe.supportedFlags = [](const QString &) -> std::optional<QSet<QString>> { return std::nullopt; };
        tuning::TunedConfig cfg;
        cfg.sampling = Json{{"temperature", 0.7}, {"top_k", 20},          {"top_p", 0.8},
                            {"min_p", 0.0},       {"repeat_penalty", 1.0}, {"presence_penalty", 0.0}};
        QStringList cmd;
        try {
            cmd = tuning::buildCommand(model, cfg, profiles::ModelProfile{}, o, probe);
        } catch (const std::exception &ex) {
            QFAIL(ex.what());
        }
        QCOMPARE(cmd.count(a), qsizetype(1));
        QVERIFY(cmd.contains(QStringLiteral("other.gguf")));
        QCOMPARE(cmd.count(QStringLiteral("--lora")), qsizetype(2));
        QVERIFY(!cmd.contains(QStringLiteral("--lora-init-without-apply")));
    }

    void adaptersReserveVram()
    {
        QTemporaryDir tmp;
        const QString lora = tmp.filePath(QStringLiteral("a.gguf"));
        QFile f(lora);
        QVERIFY(f.open(QIODevice::WriteOnly));
        QVERIFY(f.resize(512LL * 1024 * 1024));
        f.close();
        tuning::ComputeArgs args;
        args.model.path = tmp.filePath(QStringLiteral("m.gguf"));
        args.model.name = QStringLiteral("Llama-3-8B-Q4_K_M");
        args.model.sizeBytes = 4LL * 1024 * 1024 * 1024;
        args.model.metadata = Json{{"general.architecture", "llama"}, {"llama.block_count", 32},
                                   {"llama.context_length", 8192}, {"llama.embedding_length", 4096},
                                   {"llama.attention.head_count", 32}};
        args.system.cpuCoresPhysical = 8;
        args.system.cpuCoresLogical = 16;
        args.system.totalRamGb = 64;
        args.system.freeRamGb = 48;
        hardware::GpuInfo gpu;
        gpu.name = QStringLiteral("Test GPU");
        gpu.vendor = QStringLiteral("nvidia");
        gpu.totalVramMb = 24576;
        gpu.freeVramMb = 23000;
        args.system.gpus = {gpu};
        const auto plain = tuning::computeConfig(args);
        QCOMPARE(plain.loraVramGb, 0.0);
        QVERIFY(!plain.toJson().contains("lora_vram_gb"));
        args.model.loraAdapters = {spec(lora)};
        const auto with = tuning::computeConfig(args);
        QVERIFY(qAbs(with.loraVramGb - 0.55) < 1e-6);
        QCOMPARE(with.draftVramGb, plain.draftVramGb);
        const Json memory = tuning::memoryBreakdown(with, &args.system);
        QCOMPARE(memory["vram"]["lora_gb"].get<double>(), 0.55);
    }

    void savedSelection()
    {
        gguf::ModelEntry e;
        e.path = QStringLiteral("/models/m.gguf");
        e.folderLoras = {QStringLiteral("/models/loras/Style.gguf")};
        gguf::applyLoraSelection(e, Json::parse(R"({"adapters":[{"path":"style.gguf","scale":0.8,"enabled":true},
            {"path":"gone.gguf","scale":1.0,"enabled":false},{"path":""},7],"init_without_apply":false})"));
        QCOMPARE(e.loraAdapters.size(), qsizetype(2));
        QCOMPARE(e.loraAdapters[0].path, e.folderLoras[0]);
        QCOMPARE(e.loraAdapters[1].path, QStringLiteral("/models/gone.gguf"));
        QCOMPARE(gguf::missingLoraFiles(e).size(), qsizetype(2));
        QCOMPARE(gguf::loraSummaryText(e), QString::fromUtf8("2 loaded · 1 active (Style@0.8)"));
        const Json configured = gguf::configuredLoras(e);
        QCOMPARE(configured[0]["scale"].get<double>(), 0.8);
        QCOMPARE(configured[0]["name"].get<std::string>(), std::string("Style"));
        QVERIFY(!configured[1]["active"].get<bool>());
        gguf::applyLoraSelection(e, Json());
        QVERIFY(e.loraAdapters.isEmpty());
        QCOMPARE(gguf::loraSummaryText(e), QStringLiteral("None"));
        e.loraCandidates = e.folderLoras;
        QCOMPARE(gguf::loraSummaryText(e), QStringLiteral("None (1 compatible)"));
    }

    void liveListIsNormalised()
    {
        const Json live = gguf::normaliseLiveLoras(
            Json::parse(R"([{"id":3,"path":"C:\\l\\a.b.gguf","scale":0.12345},{"scale":"x"},5])"));
        QCOMPARE(live.size(), size_t(2));
        QCOMPARE(live[0]["filename"].get<std::string>(), std::string("a.b.gguf"));
        QCOMPARE(live[0]["name"].get<std::string>(), std::string("a.b"));
        QCOMPARE(live[0]["scale"].get<double>(), 0.1235);
        QCOMPARE(live[1]["filename"].get<std::string>(), std::string("adapter-1"));
        QCOMPARE(gguf::activeLoraCount(live), 1);
        QVERIFY(gguf::normaliseLiveLoras(Json::object()).empty());
    }

    void configDialog()
    {
        QTemporaryDir tmp;
        gguf::ModelEntry e;
        e.name = QStringLiteral("Model");
        e.path = tmp.filePath(QStringLiteral("m.gguf"));
        const QString a = tmp.filePath(QStringLiteral("loras/a.gguf")), b = tmp.filePath(QStringLiteral("loras/b.gguf"));
        for (const QString &p : {a, b})
            QVERIFY(GgufWriter().str("general.type", "adapter").str("adapter.type", "lora").tensor("x.lora_a", 64).writeTo(p));
        e.loraCandidates = {a};
        e.folderLoras = {a, b};
        // Outside the slider range, saved through the control API.
        e.loraAdapters = {spec(b, 5.0)};
        gui::LoraConfigDialog dialog(e);
        QCOMPARE(dialog.rows().size(), qsizetype(2));
        QVERIFY(!dialog.rows()[0].load->isChecked());
        QVERIFY(!dialog.rows()[0].scale->isEnabled());
        QCOMPARE(dialog.adapters().size(), qsizetype(1));
        QCOMPARE(dialog.adapters()[0].scale, 5.0);
        dialog.addAdapter(a, true, true, 1.0); // known file: only switched on
        QCOMPARE(dialog.rows().size(), qsizetype(2));
        dialog.rows()[0].scale->setValue(0.35);
        dialog.rows()[1].active->setChecked(false);
        QCOMPARE(dialog.adapters().size(), qsizetype(2));
        QCOMPARE(dialog.adapters()[0].scale, 0.35);
        QVERIFY(!dialog.adapters()[1].enabled);
        QVERIFY(!dialog.rows()[1].scale->isEnabled());
        dialog.preloadAllCompatible();
        QVERIFY(dialog.initWithoutApply());
        QVERIFY(!dialog.rows()[0].active->isEnabled());
        dialog.clearAll();
        QVERIFY(dialog.adapters().isEmpty());
        QVERIFY(!dialog.initWithoutApply());
    }

    void probeSetsStartupScalesBeforeReady()
    {
        LoraServer server;
        gui::ServerProbe probe;
        QSignalSpy spy(&probe, &gui::ServerProbe::result);
        gui::ProbeJob job;
        job.token = 1;
        job.url = server.url();
        job.hasLoras = true;
        job.apiKey = QStringLiteral("k");
        job.startupLoraScales = Json::parse(R"([{"id":0,"scale":0.0,"path":"a"},{"id":1,"scale":0.4,"path":"b"}])");
        QVERIFY(probe.submit(job));
        QVERIFY(!probe.submit(job)); // in flight until the scales are set
        QVERIFY(spy.wait(5000));
        auto r = spy.takeFirst().first().value<gui::ProbeResult>();
        QVERIFY(r.ready);
        QCOMPARE(server.posts, 1);
        QCOMPARE(server.authorization, QByteArray("Bearer k"));
        QVERIFY(r.liveLoras.has_value());
        QCOMPARE(gguf::activeLoraCount(*r.liveLoras), 1);
        QCOMPARE((*r.liveLoras)[1]["scale"].get<double>(), 0.4);

        // A build without the endpoint still becomes ready, with a note.
        server.supported = false;
        QVERIFY(probe.submit(job));
        QVERIFY(spy.wait(5000));
        r = spy.takeFirst().first().value<gui::ProbeResult>();
        QVERIFY(r.ready);
        QVERIFY(!r.liveLoras.has_value());
        QVERIFY(!r.loraError.isEmpty());
    }

    void liveDialog()
    {
        LoraServer server;
        Json last;
        auto *dialog = new gui::LiveLoraDialog(QStringLiteral("#1"), server.url(), QString(),
                                               [&](const Json &adapters) { last = adapters; });
        QTRY_COMPARE(last.size(), size_t(2));
        const auto boxes = dialog->findChildren<QDoubleSpinBox *>();
        QCOMPARE(boxes.size(), qsizetype(2));
        boxes[1]->setValue(0.25);
        QPushButton *apply = nullptr, *disable = nullptr;
        for (auto *b : dialog->findChildren<QPushButton *>()) {
            if (b->text().contains(QStringLiteral("Apply live")))
                apply = b;
            if (b->text().startsWith(QStringLiteral("Disable all")))
                disable = b;
        }
        QVERIFY(apply && disable);
        apply->click();
        QTRY_COMPARE(last[1]["scale"].get<double>(), 0.25);
        QCOMPARE(last[0]["scale"].get<double>(), 1.0);
        QTRY_VERIFY(disable->isEnabled());
        disable->click();
        QTRY_COMPARE(gguf::activeLoraCount(last), 0);
        delete dialog;
    }
};

QTEST_MAIN(LoraTest)
#include "test_lora.moc"
