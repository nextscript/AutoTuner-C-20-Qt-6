// Offscreen behaviour test of gui::ExpertPanel (port of qt_launcher.ExpertPanel):
// population, Auto-mode pins + cascade, debounced snapshot, Manual mode,
// snapshot restore and Reset.

#include "gui/ConfigPreview.h"
#include "gui/ExpertPanel.h"
#include "gui/FlagsBrowserDialog.h"
#include "gui/Widgets.h"
#include "tuning/CommandFlags.h"
#include "tuning/ExpertValues.h"

#include <QApplication>
#include <QCheckBox>
#include <QClipboard>
#include <QComboBox>
#include <QDir>
#include <QDoubleSpinBox>
#include <QFile>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QPushButton>
#include <QSignalSpy>
#include <QSlider>
#include <QSpinBox>
#include <QTemporaryDir>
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
    // creation order: ctx, ngl, n_cpu_moe, active experts, sparse attn top-k, moe device, moe host, threads, ...
    return p.findChildren<QSpinBox *>().at(index);
}

} // namespace

class ExpertPanelTest : public QObject {
    Q_OBJECT
private slots:
    // Upstream _SliderSpinRow: the slider follows the spin box and drives it.
    void sliderRowLinear()
    {
        auto *spinPtr = new QSpinBox; // owned by the row
        QSpinBox &spin = *spinPtr;
        spin.setRange(0, 64);
        spin.setValue(3);
        SliderSpinRow::Options o;
        o.specialValue = 0.0;
        o.specialLabel = QStringLiteral("Auto");
        o.defaultRestore = 3.0;
        SliderSpinRow row(&spin, o);
        QCOMPARE(row.slider()->minimum(), 0);
        QCOMPARE(row.slider()->maximum(), 64);
        QCOMPARE(row.slider()->value(), 3);
        QVERIFY(row.specialButton() != nullptr);
        QVERIFY(!row.specialButton()->isChecked());
        spin.setValue(10);
        QCOMPARE(row.slider()->value(), 10);
        row.slider()->setValue(20);
        QCOMPARE(spin.value(), 20);
        row.specialButton()->click(); // -> Auto (0)
        QCOMPARE(spin.value(), 0);
        QVERIFY(row.specialButton()->isChecked());
        row.specialButton()->click(); // back to the last finite value
        QCOMPARE(spin.value(), 20);
        spin.setEnabled(false);
        QVERIFY(!row.slider()->isEnabled());
        QVERIFY(!row.specialButton()->isEnabled());
        spin.setEnabled(true);
        QVERIFY(row.slider()->isEnabled());
    }

    void sliderRowSteps()
    {
        auto *spinPtr = new QSpinBox; // owned by the row
        QSpinBox &spin = *spinPtr;
        spin.setRange(-1, 1048576);
        spin.setValue(-1);
        SliderSpinRow::Options o;
        o.steps = {0, 128, 256, 512, 1024, 4096, 1048576};
        o.specialValue = -1.0;
        o.specialLabel = QString::fromUtf8("\u221e");
        o.specialAtEnd = true;
        o.defaultRestore = 4096.0;
        SliderSpinRow row(&spin, o);
        QCOMPARE(row.slider()->maximum(), 7); // seven ticks + the special value at the end
        QCOMPARE(row.slider()->value(), 7);
        QVERIFY(row.specialButton()->isChecked());
        row.slider()->setValue(3);
        QCOMPARE(spin.value(), 512);
        QVERIFY(!row.specialButton()->isChecked());
        spin.setValue(300); // nearest tick, the typed value stays
        QCOMPARE(row.slider()->value(), 2);
        QCOMPARE(spin.value(), 300);
        row.specialButton()->click();
        QCOMPARE(spin.value(), -1);
        row.specialButton()->click();
        QCOMPARE(spin.value(), 300);
        // A smaller range drops the ticks above it and ends at the aligned maximum.
        spin.setRange(-1, 2000);
        row.refreshRange();
        row.syncFromSpin();
        QCOMPARE(row.slider()->maximum(), 6); // 0,128,256,512,1024,2000,-1
        row.slider()->setValue(5);
        QCOMPARE(spin.value(), 2000);
    }

    void sliderRowDouble()
    {
        auto *spinPtr = new QDoubleSpinBox; // owned by the row
        QDoubleSpinBox &spin = *spinPtr;
        spin.setRange(0.0, 2.0);
        spin.setSingleStep(0.05);
        spin.setDecimals(2);
        spin.setValue(1.0);
        SliderSpinRow row(&spin, 92);
        QCOMPARE(row.slider()->maximum(), 40);
        QCOMPARE(row.slider()->value(), 20);
        row.slider()->setValue(30);
        QCOMPARE(spin.value(), 1.5);
        QVERIFY(row.specialButton() == nullptr);
    }

    void panelHasSliders()
    {
        ExpertPanel p;
        p.configureForModel(baseCfg(), system16(), 262144, 131072, [](const Json &) { return baseCfg(); });
        const auto rows = p.findChildren<SliderSpinRow *>();
        QCOMPARE(rows.size(), 25);
        // Context: stepped ticks limited to the model's maximum, following the configured value.
        SliderSpinRow *ctxRow = rows.first();
        auto *ctxSpin = qobject_cast<QSpinBox *>(ctxRow->spinBox());
        QVERIFY(ctxSpin != nullptr);
        QCOMPARE(ctxSpin->value(), 32768);
        QCOMPARE(ctxRow->slider()->value(), 7); // 1024,2048,4096,8192,12288,16384,24576,32768
        // The slider pins the context; the (fixed) recompute callback of this test then repopulates.
        ctxRow->slider()->setValue(9);
        QCOMPARE(p.makeSnapshot()["pins"]["user_ctx"].get<int>(), 65536);
    }

    // Upstream 5.7.4 card preview: text-box contract and rendered cards.
    void configPreview()
    {
        ConfigPreviewWidget w;
        w.setPlaceholderText(QStringLiteral("Select a model"));
        QCOMPARE(w.toPlainText(), QString());
        QCOMPARE(w.findChildren<QFrame *>(QStringLiteral("statusCard")).size(), 1);
        w.setPlainText(QStringLiteral("Model: X\nNo safe automatic configuration."));
        QCOMPARE(w.toPlainText(), QStringLiteral("Model: X\nNo safe automatic configuration."));
        QVERIFY(!w.summary().has_value());

        ConfigSummary s;
        s.modelName = QStringLiteral("Qwen4-35B-A3B");
        s.perfTarget = QStringLiteral("balanced");
        s.mode = QStringLiteral("Coding");
        s.profileName = QStringLiteral("Qwen4");
        s.profileNotes = QString(300, QLatin1Char('n')).replace(150, 1, QLatin1Char(' '));
        s.featureChips = {{true, QStringLiteral("Engram"), QStringLiteral("tip")}};
        s.heroMetrics = {{QStringLiteral("Context"), QStringLiteral("262,144"), QStringLiteral("tokens")},
                         {QStringLiteral("Placement"), QStringLiteral("MoE Hybrid"), QString()}};
        s.runtimeRows = {{QStringLiteral("Threads"), QStringLiteral("8  (batch: 8)"), QString()}};
        s.samplingPills = {{QStringLiteral("temp"), QStringLiteral("1.0")}};
        s.memoryRows = {{QStringLiteral("model"), QStringLiteral("Model GPU"), QStringLiteral("~9.9 GB"), QString()}};
        s.memoryTotals = {{QStringLiteral("Total GPU"), QStringLiteral("~14.1 GB"), QStringLiteral("of 15.0 GB free")}};
        s.memorySummaryBadge = QStringLiteral("GPU ~14.1 / 15.0 GB");
        s.memorySummaryTone = QStringLiteral("warning");
        s.callouts = {{QStringLiteral("warning"), QStringLiteral("careful")}};
        w.setConfigSummary(s, QStringLiteral("plain summary"));
        QCOMPARE(w.toPlainText(), QStringLiteral("plain summary"));
        QVERIFY(w.summary().has_value());
        QCOMPARE(w.findChild<QLabel *>(QStringLiteral("previewModelName"))->text(), QStringLiteral("Qwen4-35B-A3B"));
        QCOMPARE(w.findChildren<QFrame *>(QStringLiteral("heroTile")).size(), 2);
        QCOMPARE(w.findChildren<QFrame *>(QStringLiteral("calloutCard")).size(), 1);
        QCOMPARE(w.findChild<QLabel *>(QStringLiteral("previewMemoryBadge"))->text(), QStringLiteral("GPU ~14.1 / 15.0 GB"));
        // Long notes are collapsed until expanded.
        auto notesLabel = [&] { return w.findChild<QFrame *>(QStringLiteral("notesCard"))->findChild<QLabel *>(); };
        QVERIFY(notesLabel()->text().size() < 220);
        w.findChild<QPushButton *>(QStringLiteral("previewNotesToggle"))->click();
        QCoreApplication::processEvents();
        QCoreApplication::sendPostedEvents(nullptr, QEvent::DeferredDelete);
        QCOMPARE(notesLabel()->text().size(), 300);
        w.findChild<QPushButton *>(QStringLiteral("previewCopy"))->click();
        QCOMPARE(QApplication::clipboard()->text(), QStringLiteral("plain summary"));
        w.refreshTheme();
        // Replaced cards stay parented (hidden) until their deferred delete runs.
        QCoreApplication::sendPostedEvents(nullptr, QEvent::DeferredDelete);
        QCOMPARE(w.findChildren<QFrame *>(QStringLiteral("heroTile")).size(), 2);
        QCOMPARE(blendHex(QStringLiteral("#ffffff"), QStringLiteral("#000000"), 0.5), QStringLiteral("#808080"));
    }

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

    void nativeMoeAutomatic()
    {
        ExpertPanel p;
        tuning::TunedConfig cfg = baseCfg();
        cfg.isMoe = true;
        p.configureForModel(cfg, system16(), 262144, 131072, [cfg](const Json &) { return cfg; });
        auto *mode = [&]() -> QComboBox * {
            for (auto *c : p.findChildren<QComboBox *>())
                if (c->findData(QStringLiteral("native")) >= 0)
                    return c;
            return nullptr;
        }();
        QVERIFY(mode != nullptr);
        const int native = mode->findData(QStringLiteral("native"));
        auto *keepThreads = p.findChild<QCheckBox *>(QStringLiteral("moeKeep_threads"));
        auto *keepUbatch = p.findChild<QCheckBox *>(QStringLiteral("moeKeep_ubatch"));
        QVERIFY(keepThreads && keepUbatch);

        // Not offered by the build: visible, not selectable.
        llama::MoeCacheCapabilities caps;
        caps.deviceCache = true;
        p.setRuntimeCapabilities(true, caps, {}, {});
        QVERIFY(!(mode->model()->flags(mode->model()->index(native, 0)) & Qt::ItemIsEnabled));
        caps.cacheFit = true;
        p.setRuntimeCapabilities(true, caps, {}, {});
        QVERIFY(mode->model()->flags(mode->model()->index(native, 0)) & Qt::ItemIsEnabled);

        // An edit outside native mode is no override.
        spin(p, 7)->setValue(10);
        QVERIFY(!keepThreads->isChecked());
        mode->setCurrentIndex(native);
        Json v = p.makeSnapshot()["values"];
        QCOMPARE(v["moe_cache_mode"].get<std::string>(), std::string("native"));
        QVERIFY(v["moe_fit_overrides"].is_array() && v["moe_fit_overrides"].empty());
        // In native mode it is, and the value survives a change of the mode.
        spin(p, 7)->setValue(12);
        QVERIFY(keepThreads->isChecked() && !keepUbatch->isChecked());
        v = p.makeSnapshot()["values"];
        QCOMPARE(v["moe_fit_overrides"].dump(), std::string("[\"threads\"]"));
        mode->setCurrentIndex(mode->findData(QStringLiteral("manual")));
        QCOMPARE(spin(p, 7)->value(), 12);
        mode->setCurrentIndex(native);
        QCOMPARE(spin(p, 7)->value(), 12);
        QVERIFY(keepThreads->isChecked());

        const Json snap = p.makeSnapshot();
        ExpertPanel q;
        q.configureForModel(cfg, system16(), 262144, 131072, [cfg](const Json &) { return cfg; });
        q.restoreFromSnapshot(snap);
        QVERIFY(q.findChild<QCheckBox *>(QStringLiteral("moeKeep_threads"))->isChecked());
    }

    // 5.8.8: the build a native setup was saved with, and the way to a target speed.
    void nativeMoeBuildAndTargetSpeed()
    {
        QTemporaryDir dir;
        auto binary = [&](const QString &name, const QByteArray &bytes) {
            QFile f(dir.filePath(name));
            if (!f.open(QIODevice::WriteOnly))
                return QString();
            f.write(bytes);
            return f.fileName();
        };
        QVERIFY(QDir().mkpath(dir.filePath(QStringLiteral("a"))));
        const QString a = binary(QStringLiteral("a/llama-server.exe"), "abc");
        const QString b = binary(QStringLiteral("b-llama-server.exe"), "abcd");
        QVERIFY(!a.isEmpty() && !b.isEmpty());

        tuning::TunedConfig cfg = baseCfg();
        cfg.isMoe = true;
        ExpertPanel p;
        p.configureForModel(cfg, system16(), 262144, 131072, [cfg](const Json &) { return cfg; });
        p.setServerBinary(a, 13505);
        auto *mode = [&]() -> QComboBox * {
            for (auto *c : p.findChildren<QComboBox *>())
                if (c->findData(QStringLiteral("native")) >= 0)
                    return c;
            return nullptr;
        }();
        QVERIFY(mode != nullptr);
        // Only native setups carry the build.
        QVERIFY(!p.makeSnapshot().contains("moe_fit_binary"));
        mode->setCurrentIndex(mode->findData(QStringLiteral("native")));
        const Json snap = p.makeSnapshot();
        QVERIFY(snap.contains("moe_fit_binary"));
        QCOMPARE(snap["moe_fit_binary"].value("build", 0), 13505);

        auto status = [](ExpertPanel &panel) {
            QStringList texts;
            for (auto *l : panel.findChildren<QLabel *>())
                texts << l->text();
            return texts.join(QLatin1Char('\n'));
        };
        // Same build: no note. Another build: the note names both numbers.
        ExpertPanel same;
        same.configureForModel(cfg, system16(), 262144, 131072, [cfg](const Json &) { return cfg; });
        same.setServerBinary(a, 13505);
        same.restoreFromSnapshot(snap);
        QVERIFY(!status(same).contains(QLatin1String("Saved setup:")));
        ExpertPanel other;
        other.configureForModel(cfg, system16(), 262144, 131072, [cfg](const Json &) { return cfg; });
        other.setServerBinary(b, 13581);
        other.restoreFromSnapshot(snap);
        const QString text = status(other);
        QVERIFY2(text.contains(QLatin1String("Saved setup: saved with another llama.cpp build (b13505")), qPrintable(text));
        QVERIFY(text.contains(QLatin1String("b13581)")));
        // A new model clears the note.
        other.configureForModel(cfg, system16(), 262144, 131072, [cfg](const Json &) { return cfg; });
        QVERIFY(!status(other).contains(QLatin1String("Saved setup:")));

        // The target speed button asks the window; dense models have nothing to tune here.
        auto *target = p.findChild<QPushButton *>(QStringLiteral("moeTargetSpeed"));
        QVERIFY(target != nullptr);
        QVERIFY(target->isEnabled());
        QSignalSpy asked(&p, &ExpertPanel::targetSpeedRequested);
        target->click();
        QCOMPARE(asked.count(), 1);
        tuning::TunedConfig dense = baseCfg();
        dense.isMoe = false;
        p.configureForModel(dense, system16(), 262144, 131072, [dense](const Json &) { return dense; });
        QVERIFY(!target->isEnabled());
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
        spin(p, 7)->setValue(12); // threads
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

    // 5.7.3: active experts, sparse-attention top-k and the YaRN attention
    // factor pin their value in Auto mode and land in the snapshot.
    void overrideControlsPinAndSnapshot()
    {
        ExpertPanel p;
        Json last = Json::object();
        auto moeCfg = [] {
            tuning::TunedConfig c = baseCfg();
            c.isMoe = true;
            c.expertCount = 128;
            c.expertUsedCountDefault = 8;
            c.indexerTopKDefault = 2048;
            c.indexerKpool = 4;
            return c;
        };
        p.configureForModel(moeCfg(), system16(), 262144, 262144, [&](const Json &o) {
            last = o;
            tuning::TunedConfig c = moeCfg();
            if (o.contains("force_expert_used_count") && !o["force_expert_used_count"].is_null())
                c.expertUsedCount = o["force_expert_used_count"].get<long long>();
            if (o.contains("force_indexer_top_k") && !o["force_indexer_top_k"].is_null())
                c.indexerTopK = o["force_indexer_top_k"].get<long long>();
            if (o.contains("force_yarn_attn_factor") && !o["force_yarn_attn_factor"].is_null())
                c.yarnAttnFactor = o["force_yarn_attn_factor"].get<double>();
            return std::optional<tuning::TunedConfig>(c);
        });
        tuning::ExpertOverrideInfo exp;
        exp.arch = QStringLiteral("qwen4exp");
        exp.kvKey = QStringLiteral("qwen4exp.expert_used_count");
        exp.expertCount = 128;
        exp.defaultUsed = 8;
        exp.min = 1;
        exp.max = 128;
        exp.overridable = true;
        tuning::IndexerTopKInfo idx;
        idx.arch = QStringLiteral("qwen4exp");
        idx.kvKey = QStringLiteral("qwen4exp.attention.indexer.top_k");
        idx.supported = true;
        idx.defaultTopK = 2048;
        idx.kpool = 4;
        idx.step = 4;
        idx.min = 4;
        idx.max = 262144;
        p.setModelOverrideInfo(exp, idx);

        auto *spExp = p.findChild<QSpinBox *>(QStringLiteral("expertUsedCount"));
        auto *spIdx = p.findChild<QSpinBox *>(QStringLiteral("indexerTopK"));
        auto *spYarn = p.findChild<QDoubleSpinBox *>(QStringLiteral("yarnAttnFactor"));
        QVERIFY(spExp && spIdx && spYarn);
        QVERIFY(spExp->isEnabled() && spIdx->isEnabled() && spYarn->isEnabled());
        QCOMPARE(spExp->maximum(), 128);
        QCOMPARE(spIdx->singleStep(), 4);

        spExp->setValue(6);
        QCOMPARE(last["force_expert_used_count"].get<int>(), 6);
        spIdx->setValue(4098); // snapped to the kpool block size
        QCOMPARE(spIdx->value(), 4096);
        QCOMPARE(last["force_indexer_top_k"].get<int>(), 4096);
        spYarn->setValue(1.25);
        QCOMPARE(last["force_yarn_attn_factor"].get<double>(), 1.25);

        const Json snap = p.makeSnapshot();
        QCOMPARE(snap["values"]["expert_used_count"].get<int>(), 6);
        QCOMPARE(snap["values"]["indexer_top_k"].get<int>(), 4096);
        QCOMPARE(snap["values"]["yarn_attn_factor"].get<double>(), 1.25);
        const auto cur = p.currentConfig();
        QVERIFY(cur.has_value());
        QCOMPARE(cur->expertUsedCount.value_or(0), 6LL);
        QCOMPARE(cur->indexerTopK.value_or(0), 4096LL);

        spExp->setValue(0); // back to the GGUF default: the pin is released
        QVERIFY(last["force_expert_used_count"].is_null());
        spYarn->setValue(0.0);
        QVERIFY(last["force_yarn_attn_factor"].is_null());
        QCOMPARE(p.makeSnapshot()["values"]["yarn_attn_factor"].get<double>(), -1.0);
    }

    // 5.7.3: the override controls follow the GGUF and the probed binary.
    void overrideControlsAreGated()
    {
        ExpertPanel p;
        p.configureForModel(baseCfg(), system16(), 0, 8192,
                            [](const Json &) { return std::optional<tuning::TunedConfig>(baseCfg()); });
        auto *spExp = p.findChild<QSpinBox *>(QStringLiteral("expertUsedCount"));
        auto *spIdx = p.findChild<QSpinBox *>(QStringLiteral("indexerTopK"));
        auto *spYarn = p.findChild<QDoubleSpinBox *>(QStringLiteral("yarnAttnFactor"));
        auto *spMin = p.findChild<QSpinBox *>(QStringLiteral("thinkBudgetMin"));
        auto *status = p.findChild<QLabel *>(QStringLiteral("expertUsedStatus"));
        QVERIFY(spExp && spIdx && spYarn && spMin && status);
        // Dense model without an indexer: nothing to override.
        QVERIFY(!spExp->isEnabled());
        QVERIFY(!spIdx->isEnabled());
        QVERIFY(spYarn->isEnabled()); // unprobed binary: the launch filters the flag
        QVERIFY(!spMin->isEnabled()); // fork-only, never assumed

        // Per-layer array key: disabled with the reason shown.
        tuning::ExpertOverrideInfo arr;
        arr.expertCount = 64;
        arr.isArray = true;
        arr.reason = QStringLiteral("x.expert_used_count is a per-layer GGUF array; llama.cpp ignores scalar "
                                    "--override-kv on array keys.");
        p.setModelOverrideInfo(arr, tuning::IndexerTopKInfo{});
        QVERIFY(!spExp->isEnabled());
        QVERIFY(!status->isHidden());
        QCOMPARE(status->text(), arr.reason);

        // Overridable model, but the binary has no --override-kv / --yarn-attn-factor.
        tuning::ExpertOverrideInfo ok;
        ok.expertCount = 32;
        ok.defaultUsed = 4;
        ok.min = 1;
        ok.max = 32;
        ok.overridable = true;
        tuning::IndexerTopKInfo idx;
        idx.supported = true;
        idx.defaultTopK = 512;
        idx.kpool = 1;
        idx.min = 1;
        idx.max = 8192;
        p.setModelOverrideInfo(ok, idx);
        QVERIFY(spExp->isEnabled() && spIdx->isEnabled());
        llama::OverrideCapabilities caps;
        caps.known = true;
        p.setOverrideCapabilities(caps);
        QVERIFY(!spExp->isEnabled());
        QVERIFY(!spIdx->isEnabled());
        QVERIFY(!spYarn->isEnabled());
        QVERIFY(!spMin->isEnabled());
        caps.overrideKv = caps.yarnAttnFactor = caps.reasoningBudgetMin = true;
        p.setOverrideCapabilities(caps);
        QVERIFY(spExp->isEnabled() && spIdx->isEnabled() && spYarn->isEnabled() && spMin->isEnabled());
    }

    // 5.7.3: wrap-up message and the fork-only minimum budget.
    void reasoningBudgetMessageAndMinimum()
    {
        const ParsedReasoningBudget parsed = parseReasoningBudgetExtras(
            {QStringLiteral("--foo"), QStringLiteral("--reasoning-budget-message"), QStringLiteral("wrap up"),
             QStringLiteral("--reasoning-budget-min"), QStringLiteral("256"), QStringLiteral("--reasoning-budget-min"),
             QStringLiteral("x"), QStringLiteral("--reasoning-budget-message")});
        QCOMPARE(parsed.message, QStringLiteral("wrap up"));
        QCOMPARE(parsed.budgetMin, 256);
        QCOMPARE(parsed.leftover, QStringList({QStringLiteral("--foo"), QStringLiteral("--reasoning-budget-min"),
                                               QStringLiteral("x"), QStringLiteral("--reasoning-budget-message")}));

        ExpertPanel p;
        tuning::TunedConfig base = baseCfg();
        base.extraCliFlags << QStringLiteral("--reasoning-budget-message") << QStringLiteral("finish now");
        p.configureForModel(base, system16(), 0, 8192,
                            [base](const Json &) { return std::optional<tuning::TunedConfig>(base); });
        auto *msg = p.findChild<QLineEdit *>(QStringLiteral("thinkBudgetMessage"));
        auto *spMin = p.findChild<QSpinBox *>(QStringLiteral("thinkBudgetMin"));
        QVERIFY(msg && spMin);
        QCOMPARE(msg->text(), QStringLiteral("finish now")); // modeled, not left in the free-form field
        for (QLineEdit *le : p.findChildren<QLineEdit *>())
            if (le->placeholderText().contains(QLatin1String("chat-template-kwargs")))
                QVERIFY(!le->text().contains(QLatin1String("reasoning-budget-message")));

        for (QPushButton *b : p.findChildren<QPushButton *>())
            if (b->text().contains(QStringLiteral("Manual")))
                b->click();
        QCOMPARE(p.mode(), QStringLiteral("manual"));
        msg->setText(QStringLiteral("  conclude  "));
        spMin->setValue(512); // ignored: this binary does not list --reasoning-budget-min
        auto cur = p.currentConfig();
        QVERIFY(cur.has_value());
        const qsizetype at = cur->extraCliFlags.indexOf(QStringLiteral("--reasoning-budget-message"));
        QVERIFY(at >= 0);
        QCOMPARE(cur->extraCliFlags.value(at + 1), QStringLiteral("conclude"));
        QVERIFY(!cur->extraCliFlags.contains(QStringLiteral("--reasoning-budget-min")));

        llama::OverrideCapabilities caps;
        caps.known = true;
        caps.reasoningBudgetMin = true;
        p.setOverrideCapabilities(caps);
        cur = p.currentConfig();
        const qsizetype minAt = cur->extraCliFlags.indexOf(QStringLiteral("--reasoning-budget-min"));
        QVERIFY(minAt >= 0);
        QCOMPARE(cur->extraCliFlags.value(minAt + 1), QStringLiteral("512"));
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

    // 5.7.3 widgets: pill switch and the VRAM / RAM usage card.
    void toggleSwitchBehavesLikeCheckBox()
    {
        ToggleSwitch sw(QStringLiteral("Thinking / Reasoning"));
        sw.resize(sw.sizeHint());
        QVERIFY(sw.sizeHint().width() > 34 && sw.minimumSizeHint().width() <= sw.sizeHint().width());
        QSignalSpy spy(&sw, &QCheckBox::toggled);
        QVERIFY(!sw.isChecked());
        // The whole widget is the hit area, including the label.
        QTest::mouseClick(&sw, Qt::LeftButton, Qt::NoModifier, QPoint(sw.width() - 3, sw.height() / 2));
        QVERIFY(sw.isChecked());
        QCOMPARE(spy.count(), 1);
        QVERIFY(!sw.grab().isNull());
        sw.setEnabled(false);
        QVERIFY(!sw.grab().isNull());
    }

    void memoryBreakdownCard()
    {
        MemoryBreakdownWidget card;
        card.resize(420, 90);
        card.updateMemory(std::nullopt, std::nullopt);
        QVERIFY(card.isHidden());

        tuning::TunedConfig cfg;
        cfg.estimatedModelVramGb = 10.0;
        cfg.estimatedModelRamGb = 4.0;
        cfg.kvVramGb = 2.0;
        hardware::SystemInfo sys;
        sys.totalRamGb = 64.0;
        sys.freeRamGb = 48.0;
        hardware::GpuInfo gpu;
        gpu.totalVramMb = 16384;
        gpu.freeVramMb = 15360;
        sys.gpus << gpu;
        card.updateMemory(cfg, sys);
        QVERIFY(!card.isHidden());
        QCOMPARE(card.vramBar()->capacityGb(), 15.0);
        QVERIFY(card.vramBar()->segments().size() >= 2);
        QCOMPARE(card.vramBar()->segments().first().gb, 10.0);
        QVERIFY(!card.ramBar()->segments().isEmpty());
        QCOMPARE(card.ramBar()->capacityGb(), 48.0);
        QVERIFY(!card.grab().isNull());

        // Over the free VRAM: still renders (capacity marker path).
        cfg.estimatedModelVramGb = 20.0;
        card.updateMemory(cfg, sys);
        QVERIFY(!card.grab().isNull());
        card.clearDisplay();
        QVERIFY(card.isHidden());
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
