// Offscreen behaviour test of gui::ExpertPanel (port of qt_launcher.ExpertPanel):
// population, Auto-mode pins + cascade, debounced snapshot, Manual mode,
// snapshot restore and Reset.

#include "gui/ExpertPanel.h"
#include "gui/FlagsBrowserDialog.h"
#include "tuning/CommandFlags.h"
#include "tuning/ExpertValues.h"

#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QLineEdit>
#include <QListWidget>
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

    void modeledExtrasRoundTrip()
    {
        tuning::TunedConfig cfg = baseCfg();
        cfg.extraCliFlags = {QStringLiteral("--agent"),
                             QStringLiteral("-kvu"),
                             QStringLiteral("--swa-full"),
                             QStringLiteral("--sleep-idle-seconds"),
                             QStringLiteral("300"),
                             QStringLiteral("--reasoning-format"),
                             QStringLiteral("deepseek"),
                             QStringLiteral("--spec-draft-n-ubatch"),
                             QStringLiteral("128"),
                             QStringLiteral("--reasoning-effort"),
                             QStringLiteral("xhigh"),
                             QStringLiteral("--model-path"),
                             QStringLiteral("C:\\a b\\m.gguf")};
        ExpertPanel p;
        p.configureForModel(cfg, system16(), 262144, 131072, [cfg](const Json &) { return cfg; });
        const Json v = p.makeSnapshot()["values"];
        QCOMPARE(v["chat_agent"].get<std::string>(), std::string("agent"));
        QCOMPARE(v["kv_unified"].get<std::string>(), std::string("on"));
        QCOMPARE(v["swa_full"].get<bool>(), true);
        QCOMPARE(v["no_warmup"].get<bool>(), false);
        QCOMPARE(v["sleep_idle_seconds"].get<int>(), 300);
        QCOMPARE(v["reasoning_format"].get<std::string>(), std::string("deepseek"));
        QCOMPARE(v["spec_draft_n_ubatch"].get<int>(), 128);
        QCOMPARE(v["spec_draft_sampling"].get<std::string>(), std::string("auto"));
        QCOMPARE(v["reasoning"].get<std::string>(), std::string("xhigh"));
        // Only the free flag is left, with the quoted path kept as one token.
        QCOMPARE(tuning::splitExtraCliFlags(QString::fromStdString(v["extras"].get<std::string>())),
                 QStringList({QStringLiteral("--model-path"), QStringLiteral("C:\\a b\\m.gguf")}));
        const QStringList out = tuning::expertExtrasFromValues(v);
        for (const char *flag : {"--agent", "--kv-unified", "--swa-full", "--sleep-idle-seconds", "--spec-draft-n-ubatch",
                                 "--reasoning-format", "--model-path"})
            QVERIFY2(out.contains(QString::fromLatin1(flag)), flag);
        QVERIFY(out.contains(QStringLiteral("C:\\a b\\m.gguf")));
    }

    void flagsBrowserInsertsFlag()
    {
        const QString help = QStringLiteral("----- common params -----\n\n"
                                            "-t,    --threads N        number of threads\n"
                                            "--mlock                   the argument has been removed; use --load-mode\n"
                                            "--no-warmup               skip warmup\n"
                                            "----- server params -----\n"
                                            "--control-vector-layer-range START END   layer range\n");
        const auto options = tuning::parseServerHelpOptions(help);
        QCOMPARE(options.size(), 4);
        FlagsBrowserDialog dlg(options, QStringLiteral("test"));
        auto *list = dlg.findChild<QListWidget *>();
        QVERIFY(list);
        QCOMPARE(list->count(), 3); // removed --mlock hidden by default
        const auto edits = dlg.findChildren<QLineEdit *>();
        QCOMPARE(edits.size(), 2); // search, value
        edits[0]->setText(QStringLiteral("layer range"));
        QCOMPARE(list->count(), 1);
        edits[1]->setText(QStringLiteral(" 2   7 9"));
        QPushButton *insert = nullptr;
        for (QPushButton *b : dlg.findChildren<QPushButton *>())
            if (b->text() == QLatin1String("Insert flag"))
                insert = b;
        QVERIFY(insert && insert->isEnabled());
        insert->click();
        QCOMPARE(dlg.result(), int(QDialog::Accepted));
        QCOMPARE(dlg.selectedTokens(), QStringList({QStringLiteral("--control-vector-layer-range"), QStringLiteral("2"),
                                                    QStringLiteral("7")}));
    }

    // Searching for a value example (not a flag name) finds --override-tensor
    // and fills in per_layer_token_embd=CPU.
    void flagsBrowserValuePresets()
    {
        const QString help =
            QStringLiteral("-ot,   --override-tensor <tensor name pattern>=<buffer type>,...\n"
                           "                                        override tensor buffer type\n"
                           "-cmoe, --cpu-moe                        keep all MoE weights in the CPU\n");
        FlagsBrowserDialog dlg(tuning::parseServerHelpOptions(help), QStringLiteral("test"));
        auto *list = dlg.findChild<QListWidget *>();
        const auto edits = dlg.findChildren<QLineEdit *>();
        QCOMPARE(edits.size(), 2);
        edits[0]->setText(QStringLiteral("per_layer_token"));
        QCOMPARE(list->count(), 1);
        QCOMPARE(edits[1]->text(), QStringLiteral("per_layer_token_embd=CPU"));
        QPushButton *insert = nullptr;
        for (QPushButton *b : dlg.findChildren<QPushButton *>())
            if (b->text() == QLatin1String("Insert flag"))
                insert = b;
        QVERIFY(insert);
        insert->click();
        QCOMPARE(dlg.selectedTokens(),
                 QStringList({QStringLiteral("--override-tensor"), QStringLiteral("per_layer_token_embd=CPU")}));
        QVERIFY(tuning::flagValuePresets(QStringLiteral("--cpu-moe")).isEmpty());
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

    // 5.7.2 helpers: grouping/flattening Extra CLI tokens and enum choices.
    void extraFlagEntryHelpers()
    {
        const QStringList toks{QStringLiteral("--reasoning"), QStringLiteral("off"), QStringLiteral("--no-webui"),
                               QStringLiteral("--ctx-size=4096"), QStringLiteral("--control-vector-layer-range"),
                               QStringLiteral("2"), QStringLiteral("7"), QStringLiteral("stray")};
        const auto entries = groupExtraCliFlagEntries(toks);
        QCOMPARE(entries.size(), 5);
        QCOMPARE(entries[0], FlagEntry(QStringLiteral("--reasoning"), {QStringLiteral("off")}));
        QCOMPARE(entries[1], FlagEntry(QStringLiteral("--no-webui"), {}));
        QCOMPARE(entries[2], FlagEntry(QStringLiteral("--ctx-size"), {QStringLiteral("4096")}));
        QCOMPARE(entries[3].second, QStringList({QStringLiteral("2"), QStringLiteral("7")}));
        QCOMPARE(entries[4], FlagEntry(QString(), {QStringLiteral("stray")}));
        QCOMPARE(flattenExtraCliFlagEntries(entries).size(), toks.size() + 1); // --ctx-size=4096 -> 2 tokens

        tuning::ServerHelpOption opt;
        opt.flags = {QStringLiteral("--reasoning")};
        opt.valueHint = QStringLiteral("[on|off|auto]");
        QCOMPARE(extractOptionChoices(opt),
                 QStringList({QStringLiteral("on"), QStringLiteral("off"), QStringLiteral("auto")}));
        opt.valueHint = QStringLiteral("N");
        opt.description = QStringLiteral("number of threads");
        QVERIFY(extractOptionChoices(opt).isEmpty());
        opt.valueHint = QStringLiteral("TYPE");
        opt.description = QStringLiteral("KV cache type (allowed values: f16, q8_0, q4_0)");
        QCOMPARE(extractOptionChoices(opt).size(), 3);
    }

    // Multi-select browser: seeded from current tokens, checkbox toggles,
    // enum pills, unknown flags preserved, "Apply flags" returns the full list.
    void flagsBrowserMultiSelect()
    {
        const QString help = QStringLiteral("----- common params -----\n\n"
                                            "-t,    --threads N        number of threads\n"
                                            "--no-warmup               skip warmup\n"
                                            "----- server params -----\n"
                                            "--reasoning [on|off|auto] reasoning mode\n");
        const auto options = tuning::parseServerHelpOptions(help);
        FlagsBrowserDialog dlg(options, QStringLiteral("test"), nullptr,
                               QStringList{QStringLiteral("-t"), QStringLiteral("8"), QStringLiteral("--my-custom"),
                                           QStringLiteral("x")},
                               QStringLiteral("--reasoning"));
        auto *list = dlg.findChild<QListWidget *>();
        QVERIFY(list);
        QCOMPARE(list->count(), 3);
        QCOMPARE(list->item(0)->checkState(), Qt::Checked); // --threads from "-t 8"
        QCOMPARE(list->currentRow(), 2);                     // focus_flag
        QPushButton *offPill = nullptr;
        QPushButton *apply = nullptr;
        for (QPushButton *b : dlg.findChildren<QPushButton *>()) {
            if (b->text() == QLatin1String("off"))
                offPill = b;
            if (b->text().startsWith(QLatin1String("Apply flags")))
                apply = b;
        }
        QVERIFY(offPill && apply);
        offPill->click();
        QCOMPARE(list->item(2)->checkState(), Qt::Checked);
        list->item(1)->setCheckState(Qt::Checked); // --no-warmup
        list->item(0)->setCheckState(Qt::Unchecked);
        QCOMPARE(apply->text(), QStringLiteral("Apply flags (3)"));
        apply->click();
        QCOMPARE(dlg.result(), int(QDialog::Accepted));
        QCOMPARE(dlg.selectedTokens(),
                 QStringList({QStringLiteral("--my-custom"), QStringLiteral("x"), QStringLiteral("--reasoning"),
                              QStringLiteral("off"), QStringLiteral("--no-warmup")}));
    }

    // Expert panel chips: quick pills toggle tokens, × removes, badge counts.
    void extraFlagChipsAndPills()
    {
        ExpertPanel p;
        QPushButton *pill = nullptr;
        QPushButton *browse = nullptr;
        QPushButton *clear = nullptr;
        for (QPushButton *b : p.findChildren<QPushButton *>()) {
            if (b->objectName() == QLatin1String("extraFlagPreset") && b->text() == QLatin1String("--reasoning off"))
                pill = b;
            if (b->text().startsWith(QString::fromUtf8("Browse flags…")))
                browse = b;
            if (b->text() == QLatin1String("Clear"))
                clear = b;
        }
        QVERIFY(pill && browse && clear);
        QVERIFY(!clear->isEnabled());
        QLineEdit *extra = nullptr;
        for (QLineEdit *le : p.findChildren<QLineEdit *>())
            if (le->placeholderText().contains(QLatin1String("chat-template-kwargs")))
                extra = le;
        QVERIFY(extra);
        extra->setText(QStringLiteral("--no-webui"));
        pill->click();
        QCOMPARE(extra->text(), QStringLiteral("--no-webui --reasoning off"));
        QCOMPARE(browse->text(), QString::fromUtf8("Browse flags… (2)"));
        QVERIFY(clear->isEnabled());
        QPushButton *removeFirst = nullptr;
        for (QPushButton *b : p.findChildren<QPushButton *>())
            if (b->objectName() == QLatin1String("flagChipRemove") && !removeFirst)
                removeFirst = b;
        QVERIFY(removeFirst);
        removeFirst->click();
        QCOMPARE(extra->text(), QStringLiteral("--reasoning off"));
        QVERIFY(pill->isChecked());
        pill->click();
        QCOMPARE(extra->text(), QString());
        QVERIFY(!clear->isEnabled());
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
