// Offscreen behaviour test of gui::ExpertPanel (port of qt_launcher.ExpertPanel):
// population, Auto-mode pins + cascade, debounced snapshot, Manual mode,
// snapshot restore and Reset.

#include "gui/ExpertPanel.h"

#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QLineEdit>
#include <QPushButton>
#include <QSignalSpy>
#include <QSpinBox>
#include <QTest>

#include <cstdio>
#include <cstdlib>
#include <exception>

using namespace autotuner;
using namespace autotuner::gui;

namespace {

tuning::TunedConfig baseCfg()
{
    tuning::TunedConfig c;
    c.ctx = 32768;
    c.cacheK = QStringLiteral("q8_0");
    c.cacheV = QStringLiteral("q8_0");
    c.ngl = 999;
    c.threads = 8;
    c.batchThreads = 8;
    c.batch = 1024;
    c.ubatch = 512;
    c.nParallel = 1;
    c.flashAttn = true;
    c.sampling = Json{{"temperature", 0.6}, {"top_k", 20}, {"top_p", 0.95}, {"min_p", 0.0}, {"repeat_penalty", 1.0}};
    c.extraCliFlags = {QStringLiteral("--jinja"), QStringLiteral("--reasoning-budget"), QStringLiteral("2048"),
                       QStringLiteral("--foo")};
    return c;
}

hardware::SystemInfo system16()
{
    hardware::SystemInfo s;
    hardware::GpuInfo g;
    g.name = QStringLiteral("Test GPU");
    g.totalVramMb = 16384;
    g.freeVramMb = 15000;
    s.gpus << g;
    return s;
}

QSpinBox *spin(ExpertPanel &p, int index)
{
    return p.findChildren<QSpinBox *>().at(index); // creation order: ctx, ngl, n_cpu_moe, moe device, moe host, threads, ...
}

} // namespace

class ExpertPanelTest : public QObject {
    Q_OBJECT
private slots:
    void populatesAndSnapshots()
    {
        ExpertPanel p;
        p.configureForModel(baseCfg(), system16(), 262144, 131072, [](const Json &) { return baseCfg(); });
        const Json snap = p.makeSnapshot();
        QCOMPARE(QString::fromStdString(snap["mode"].get<std::string>()), QStringLiteral("auto"));
        const Json &v = snap["values"];
        QCOMPARE(v["ctx"].get<int>(), 32768);
        QCOMPARE(v["cache_k"].get<std::string>(), std::string("q8_0"));
        QCOMPARE(v["moe_cache_mode"].get<std::string>(), std::string("auto"));
        QCOMPARE(v["moe_host_cache_mib"].get<int>(), 0);
        QCOMPARE(v["ubatch"].get<int>(), 512);
        QCOMPARE(v["jinja"].get<bool>(), true);
        QCOMPARE(v["think_budget"].get<int>(), 2048);
        QCOMPARE(v["extras"].get<std::string>(), std::string("--foo")); // modeled flags removed
        QCOMPARE(v["parallel_enabled"].get<bool>(), false);
        QCOMPARE(v["parallel_count"].get<int>(), 2); // suggestion: < 24 GB free
        QCOMPARE(v["top_k"].get<int>(), 20);
        QVERIFY(snap["pins"].empty());
    }

    void autoModePinsAndCascades()
    {
        ExpertPanel p;
        QList<Json> calls;
        p.configureForModel(baseCfg(), system16(), 262144, 131072, [&calls](const Json &o) {
            calls << o;
            tuning::TunedConfig c = baseCfg();
            if (o.contains("user_ctx"))
                c.ctx = o["user_ctx"].get<long long>();
            c.cacheK = QStringLiteral("q4_0"); // cascade effect
            return std::optional<tuning::TunedConfig>(c);
        });
        QSignalSpy cfgSpy(&p, &ExpertPanel::configChanged);
        QSignalSpy saveSpy(&p, &ExpertPanel::stateChanged);
        spin(p, 0)->setValue(65536);
        QCOMPARE(calls.size(), 1);
        QCOMPARE(calls.first()["user_ctx"].get<int>(), 65536);
        QCOMPARE(cfgSpy.size(), 1);
        const auto cur = p.currentConfig();
        QVERIFY(cur.has_value());
        QCOMPARE(cur->ctx, 65536LL);
        QCOMPARE(cur->cacheK, QStringLiteral("q4_0"));
        QVERIFY(saveSpy.wait(1000));
        QCOMPARE(saveSpy.size(), 1);
        const Json snap = Json::parse(saveSpy.first().first().toString().toStdString());
        QCOMPARE(snap["pins"]["user_ctx"].get<int>(), 65536);
        QCOMPARE(snap["values"]["cache_k"].get<std::string>(), std::string("q4_0"));
        QVERIFY(snap.contains("saved_at"));
    }

    void releasedPinIsNull()
    {
        ExpertPanel p;
        Json last;
        p.configureForModel(baseCfg(), system16(), 0, 8192, [&last](const Json &o) {
            last = o;
            tuning::TunedConfig c = baseCfg();
            if (o.contains("force_n_cpu_moe") && o["force_n_cpu_moe"].is_number())
                c.nCpuMoe = o["force_n_cpu_moe"].get<long long>();
            return std::optional<tuning::TunedConfig>(c);
        });
        spin(p, 2)->setValue(4); // n_cpu_moe
        QCOMPARE(last["force_n_cpu_moe"].get<int>(), 4);
        spin(p, 2)->setValue(0);
        QVERIFY(last.contains("force_n_cpu_moe"));
        QVERIFY(last["force_n_cpu_moe"].is_null());
    }

    void manualModeDoesNotRecompute()
    {
        ExpertPanel p;
        int calls = 0;
        p.configureForModel(baseCfg(), system16(), 0, 8192, [&calls](const Json &) {
            ++calls;
            return std::optional<tuning::TunedConfig>(baseCfg());
        });
        QPushButton *manual = nullptr;
        for (QPushButton *b : p.findChildren<QPushButton *>())
            if (b->text().contains(QStringLiteral("Manual")))
                manual = b;
        QVERIFY(manual);
        manual->click();
        QCOMPARE(p.mode(), QStringLiteral("manual"));
        spin(p, 5)->setValue(12); // threads
        QCOMPARE(calls, 0);
        const auto cur = p.currentConfig();
        QVERIFY(cur.has_value());
        QCOMPARE(cur->threads, 12LL);
    }

    void restoreManualSnapshotAndReset()
    {
        ExpertPanel p;
        Json lastOverrides = Json::object();
        p.configureForModel(baseCfg(), system16(), 0, 8192, [&lastOverrides](const Json &o) {
            lastOverrides = o;
            return std::optional<tuning::TunedConfig>(baseCfg());
        });
        Json snap = p.makeSnapshot();
        snap["mode"] = "manual";
        snap["values"]["batch"] = 256;
        snap["values"]["extras"] = "--bar 1";
        QSignalSpy saveSpy(&p, &ExpertPanel::stateChanged);
        p.restoreFromSnapshot(snap);
        QCOMPARE(p.mode(), QStringLiteral("manual"));
        auto cur = p.currentConfig();
        QVERIFY(cur.has_value());
        QCOMPARE(cur->batch, 256LL);
        QVERIFY(cur->extraCliFlags.contains(QStringLiteral("--bar")));
        QTest::qWait(400);
        QCOMPARE(saveSpy.size(), 0); // restore never re-records a save

        p.resetToAuto();
        QCOMPARE(p.mode(), QStringLiteral("auto"));
        QVERIFY(lastOverrides.empty());
        cur = p.currentConfig();
        QCOMPARE(cur->batch, 1024LL); // non-cascading edits dropped by Reset
        QTest::qWait(400);
        QCOMPARE(saveSpy.size(), 0);
    }
};

int main(int argc, char **argv)
{
    // Report an escaped exception as a test failure instead of letting
    // std::terminate raise the Windows crash dialog.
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
#ifndef Q_OS_WIN
    // Headless CI; on Windows the deployed native plugin is used (no window is shown).
    if (qEnvironmentVariableIsEmpty("QT_QPA_PLATFORM"))
        qputenv("QT_QPA_PLATFORM", "offscreen");
#endif
    QApplication app(argc, argv);
    ExpertPanelTest t;
    return QTest::qExec(&t, argc, argv);
}

#include "test_expert_panel.moc"
