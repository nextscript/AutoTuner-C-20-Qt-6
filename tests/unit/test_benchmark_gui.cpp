// GUI side of the performance test (port of qt_launcher's benchmark
// workflow): setup-dialog options, progress-dialog requests, the durable
// checkpoint (_save_performance_job_outcome) for a bounded failure and for a
// measured winner, measured-snapshot environment matching, and the Launch /
// benchmark button lock. No llama-server is started.

#include "gui/BenchmarkPlan.h"
#include "gui/LanguageUi.h"
#include "gui/MainWindow.h"
#include "gui/OptimizerDialogs.h"
#include "gui/PerformanceAnalysisDialog.h"
#include "gui/OcrDialogs.h"
#include "gui/PerformanceDialogs.h"
#include "gui/ThemeUi.h"
#include "core/AppPaths.h"
#include "gguf/ModelScanner.h"
#include "settings/AppSettings.h"

#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QCloseEvent>
#include <QDialogButtonBox>
#include <QDir>
#include <QDoubleSpinBox>
#include <QFile>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QMessageBox>
#include <QProgressBar>
#include <QPushButton>
#include <QSemaphore>
#include <QSignalSpy>
#include <QSpinBox>
#include <QStatusBar>
#include <QTemporaryDir>
#include <QTextEdit>
#include <QThread>
#include <QTableWidget>
#include <QInputDialog>
#include <QRegularExpression>
#include <QScopeGuard>
#include <QTest>
#include <QTimer>
#include <QTreeWidget>

#include <cstdio>
#include <exception>

using namespace autotuner;
using namespace autotuner::gui;
using namespace autotuner::tuning::bench;

// The open message box. activeModalWidget() misses QMessageBox on macOS
// (offscreen); a visible top-level QMessageBox is the same box.
static QMessageBox *openMessageBox(QWidget *modal = QApplication::activeModalWidget())
{
    if (auto *box = qobject_cast<QMessageBox *>(modal))
        return box;
    for (QWidget *w : QApplication::topLevelWidgets())
        if (auto *box = qobject_cast<QMessageBox *>(w); box && box->isVisible())
            return box;
    return nullptr;
}

// QMessageBox::setWindowTitle() is a no-op on macOS (message boxes have no
// title there), so the expected title of a box is empty on that platform.
static QString boxTitle(const QString &title)
{
#ifdef Q_OS_MACOS
    Q_UNUSED(title);
    return {};
#else
    return title;
#endif
}

class BenchmarkGuiTest : public QObject {
    Q_OBJECT
    QTemporaryDir m_dir;

    static PerformanceRuntimeOption option(const QString &name, bool active, const QString &hint = {})
    {
        PerformanceRuntimeOption o;
        o.displayName = name;
        o.binary = QStringLiteral("C:/llama/%1/llama-server.exe").arg(name);
        o.root = QStringLiteral("C:/llama/%1").arg(name);
        o.backendHint = hint;
        o.active = active;
        return o;
    }

    QString modelFile(const QString &name, const QByteArray &bytes)
    {
        const QString path = QDir(m_dir.path()).filePath(name);
        QFile f(path);
        if (!f.open(QIODevice::WriteOnly))
            qFatal("cannot write model fixture");
        f.write(bytes);
        f.close();
        return path;
    }

    std::shared_ptr<BenchmarkRunner> runner(const QString &modelPath, const QString &name)
    {
        BenchmarkRunnerOptions o;
        o.model.name = name;
        o.model.path = modelPath;
        o.model.group = QStringLiteral(".");
        o.baseConfig.ctx = 16384;
        o.baseConfig.threads = 8;
        o.baseConfig.batchThreads = 16;
        o.baseConfig.batch = 2048;
        o.baseConfig.ubatch = 512;
        o.baseConfig.ngl = 999;
        o.baseConfig.cacheK = QStringLiteral("q8_0");
        o.baseConfig.cacheV = QStringLiteral("q8_0");
        o.baseConfig.flashAttn = true;
        o.baseConfig.sampling = Json{{"temperature", 0.6}, {"top_k", 20}, {"top_p", 0.95}, {"min_p", 0.0}};
        o.runtimeBinary = QStringLiteral("C:/missing/llama-server.exe");
        o.limits = benchmarkLimitsForWorkload(QStringLiteral("quick"), 0.125);
        return std::make_shared<BenchmarkRunner>(o);
    }

private slots:
    void initTestCase()
    {
        QVERIFY(m_dir.isValid());
        qputenv("AUTOTUNER_DATA_DIR", QDir::toNativeSeparators(m_dir.path()).toUtf8());
        settings::resetForTests();
    }

    void setupDialogOptions()
    {
        const QList<PerformanceRuntimeOption> runtimes{option(QStringLiteral("b1_hip"), true, QStringLiteral("hip")),
                                                       option(QStringLiteral("b2_vulkan"), false, QStringLiteral("vulkan"))};
        PerformanceTuneSetupDialog d(QStringLiteral("Model <b>"), 32768, 131072, 5, nullptr, runtimes);
        QCOMPARE(d.benchmarkType(), QStringLiteral("fast"));
        QCOMPARE(d.promptContextFraction(), 0.03125);
        QCOMPARE(d.desiredContext(), 0LL);
        QCOMPARE(d.selectedTargets(), tuning::listTargetNames());
        QVERIFY(!d.tryBestSettings->isEnabled());
        QVERIFY(!d.customPercentSpin->isEnabled());
        d.testLengthCombo->setCurrentIndex(2); // custom
        QVERIFY(d.customPercentSpin->isEnabled());
        QVERIFY(d.tryBestSettings->isEnabled());
        d.customPercentSpin->setValue(50.0);
        QCOMPARE(d.promptContextFraction(), 0.5);
        d.testLengthCombo->setCurrentIndex(1); // standard
        QCOMPARE(d.promptContextFraction(), 0.125);
        d.tryBestSettings->setChecked(true);
        d.testLengthCombo->setCurrentIndex(0);
        QVERIFY(!d.tryBestSettings->isChecked()); // Quick pass clears it
        d.contextModeCombo->setCurrentIndex(1);
        QVERIFY(d.contextSpin->isEnabled() && d.realValidation->isEnabled());
        QCOMPARE(d.desiredContext(), 32768LL);
        QVERIFY(!d.rerunAllModels->isEnabled());
        d.allModels->setChecked(true);
        QVERIFY(d.rerunAllModels->isEnabled());
        d.rerunAllModels->setChecked(true);
        d.allModels->setChecked(false);
        QVERIFY(!d.rerunAllModels->isChecked());
        QVERIFY(!d.testExternalDrafters->isEnabled());
        d.tuneMtp->setChecked(true);
        QVERIFY(d.testExternalDrafters->isEnabled());
        // Active build only, unless "multiple" is chosen.
        QCOMPARE(d.selectedRuntimeOptions().size(), 1);
        QCOMPARE(d.selectedRuntimeOptions().first().displayName, QStringLiteral("b1_hip"));
        QVERIFY(d.runtimeScopeCombo->isEnabled());
        QVERIFY(!d.runtimeList->isEnabled());
        d.runtimeScopeCombo->setCurrentIndex(1);
        QVERIFY(d.runtimeList->isEnabled());
        d.runtimeList->item(1)->setCheckState(Qt::Checked);
        QCOMPARE(d.selectedRuntimeOptions().size(), 2);
        QVERIFY(d.runtimeList->item(0)->text().contains(QStringLiteral("HIP")));
        QVERIFY(d.runtimeList->item(0)->text().endsWith(QString::fromUtf8(" · active")));
        // No inactive build -> the first one is pre-checked.
        PerformanceTuneSetupDialog d2(QStringLiteral("M"), 4096, 4096, 1, nullptr,
                                      {option(QStringLiteral("x"), false), option(QStringLiteral("y"), false)});
        QCOMPARE(d2.runtimeList->item(0)->checkState(), Qt::Checked);
        QCOMPARE(d2.selectedRuntimeOptions().first().displayName, QStringLiteral("x"));
        QCOMPARE(d2.contextSpin->maximum(), 4096);
    }

    void progressDialogRequests()
    {
        PerformanceTuneDialog d(QStringLiteral("Summary"), 3, nullptr, true);
        QSignalSpy cancel(&d, &PerformanceTuneDialog::cancelRequested);
        QSignalSpy model(&d, &PerformanceTuneDialog::stopAfterModelRequested);
        QSignalSpy mode(&d, &PerformanceTuneDialog::stopAfterModeRequested);
        d.updateProgress(2, 10, QStringLiteral("Testing: x"));
        QCOMPARE(d.progressBar->maximum(), 10);
        QCOMPARE(d.progressBar->value(), 2);
        d.updateProgress(0, 0, QStringLiteral("busy"));
        QCOMPARE(d.progressBar->maximum(), 0);
        d.stopAfterModelButton->click();
        QCOMPARE(model.count(), 1);
        QVERIFY(!d.stopAfterModelButton->isEnabled());
        d.stopAfterModeButton->click();
        QCOMPARE(mode.count(), 1);
        QCloseEvent close;
        QApplication::sendEvent(&d, &close);
        QVERIFY(!close.isAccepted()); // running: close means cancel
        QCOMPARE(cancel.count(), 1);
        d.cancelButton->click(); // already requested -> ignored
        QCOMPARE(cancel.count(), 1);
        d.markFinished();
        QVERIFY(!d.cancelButton->isEnabled());
    }

    void boundedFailureCheckpointIsDurableAndNonPromoting()
    {
        const QString model = modelFile(QStringLiteral("failed.gguf"), "failed-model");
        BenchmarkSuiteJobResult outcome;
        outcome.job.key = QStringLiteral("failed-key");
        outcome.job.label = QStringLiteral("Failed [safe]");
        outcome.job.performanceTarget = QStringLiteral("safe");
        outcome.job.runner = runner(model, QStringLiteral("failed"));
        outcome.job.metadata = Json{{"benchmark_type", "quick"}, {"benchmark_backend", "hip"},
                                    {"runtime_key", "hip-build-a"}, {"runtime_label", "HIP build A"},
                                    {"drafter_key", settings::kNoDrafterKey.toStdString()}};
        outcome.error = QStringLiteral("bounded OOM");
        const auto payload = MainWindow::saveJobOutcome(outcome);
        QVERIFY(payload.saved);
        QVERIFY(payload.failed);
        QCOMPARE(payload.error, QStringLiteral("bounded OOM"));
        const Json records = settings::listPerformanceRunResults()["quick"];
        QCOMPARE(records.size(), size_t(1));
        QCOMPARE(records[0]["status"].get<std::string>(), std::string("failed"));
        QCOMPARE(records[0]["error"].get<std::string>(), std::string("bounded OOM"));
        QCOMPARE(records[0]["candidates"][0]["id"].get<std::string>(), std::string("job-failure"));
        QVERIFY(!settings::getSettingProfileSnapshot(QStringLiteral("failed"), model, QStringLiteral("safe"),
                                                     settings::performanceProfileSlot(QStringLiteral("hip"))));
    }

    void measuredWinnerCheckpointPromotesPerformProfile()
    {
        const QString model = modelFile(QStringLiteral("winner.gguf"), QByteArray(4096, 'w'));
        auto jobRunner = runner(model, QStringLiteral("winner"));
        BenchmarkResult result;
        result.desiredContext = 16384;
        result.baselineId = QStringLiteral("baseline");
        result.winnerId = QStringLiteral("threads-12-12");
        result.runtimeBinary = jobRunner->options().runtimeBinary;
        result.reason = QStringLiteral("measured winner");
        CandidateResult base;
        base.candidate = baselineCandidate(jobRunner->options().baseConfig);
        CandidateResult fast;
        fast.candidate = base.candidate;
        fast.candidate.id = QStringLiteral("threads-12-12");
        fast.candidate.label = QStringLiteral("Threads 12 / batch threads 12");
        fast.candidate.threads = 12;
        fast.candidate.batchThreads = 12;
        for (int i = 0; i < 2; ++i) {
            base.samples.append(BenchmarkSample{1000.0, 50.0, 2000 + i, 256, 3.0, 0, 0});
            fast.samples.append(BenchmarkSample{1200.0, 55.0, 2000 + i, 256, 2.5, 0, 0});
        }
        result.candidates = {base, fast};

        BenchmarkSuiteJobResult outcome;
        outcome.job.key = QStringLiteral("winner-key");
        outcome.job.performanceTarget = QStringLiteral("balanced");
        outcome.job.runner = jobRunner;
        hardware::SystemInfo system;
        system.osName = QStringLiteral("Windows");
        system.cpuName = QStringLiteral("CPU");
        system.cpuCoresPhysical = 8;
        system.cpuCoresLogical = 16;
        outcome.job.context = std::make_shared<hardware::SystemInfo>(system);
        outcome.job.metadata = Json{{"benchmark_type", "quick"}, {"benchmark_backend", "cuda"}, {"runtime_key", "rt-1"},
                                    {"runtime_label", "CUDA build"}, {"drafter_key", "<none>"}, {"drafter_label", "No drafter"},
                                    {"safe_context", 16384}, {"exact_trial", false}, {"prompt_context_fraction", 0.125},
                                    {"try_best_only", false}};
        outcome.result = result;
        const auto payload = MainWindow::saveJobOutcome(outcome);
        QVERIFY2(payload.saved, qPrintable(payload.error));
        QVERIFY(!payload.failed);
        QVERIFY(payload.improvement > 10.0);
        QCOMPARE(payload.promptTps, 1200.0);
        const auto record =
            settings::getPerformanceTuningResult(model, QStringLiteral("balanced"), QStringLiteral("quick"),
                                                 QStringLiteral("<none>"), QStringLiteral("cuda"));
        QVERIFY(record.has_value());
        QCOMPARE((*record)["winner_id"].get<std::string>(), std::string("threads-12-12"));
        QCOMPARE((*record)["search_strategy"].get<std::string>(), std::string("full-staged-search"));
        QCOMPARE((*record)["profile_confidence"].get<std::string>(), std::string("validated"));
        QCOMPARE((*record)["workload_signature"]["prompt_tokens"], Json::array({2000, 2001}));
        QCOMPARE((*record)["prompt_token_cap"].get<long long>(), 65536LL);
        // The Perform slot now holds the measured winner and is selected.
        QCOMPARE(settings::getSelectedSettingProfile(QStringLiteral("winner"), model, QStringLiteral("balanced"),
                                                     QStringLiteral("<none>"), QStringLiteral("cuda")),
                 settings::performanceProfileSlot(QStringLiteral("cuda")));
        const auto snapshot = settings::getSettingProfileSnapshot(QStringLiteral("winner"), model, QStringLiteral("balanced"),
                                                                  settings::performanceProfileSlot(QStringLiteral("cuda")),
                                                                  QStringLiteral("<none>"));
        QVERIFY(snapshot.has_value());
        QCOMPARE((*snapshot)["values"]["threads"].get<long long>(), 12LL);
        QCOMPARE((*snapshot)["confidence"].get<std::string>(), std::string("validated"));
        QCOMPARE((*snapshot)["source"].get<std::string>(), std::string("measured-performance-test"));
        // The stored fingerprint equals a freshly computed one for the same
        // runtime/system/baseline - the check _effective_config relies on.
        const Json expected = benchmarkEnvironmentFingerprint(result.runtimeBinary, std::nullopt, system,
                                                              jobRunner->options().baseConfig);
        QVERIFY(jsonEqualUnordered((*snapshot)["benchmark_environment"], expected));
        QVERIFY(MainWindow::completedBenchmarkMatches(record, jobRunner->options().model, jobRunner->options().baseConfig,
                                                      QStringLiteral("quick"), 0.125, result.runtimeBinary, system));
        QVERIFY(!MainWindow::completedBenchmarkMatches(record, jobRunner->options().model, jobRunner->options().baseConfig,
                                                       QStringLiteral("fast"), 0.125, result.runtimeBinary, system));
        QVERIFY(!MainWindow::completedBenchmarkMatches(record, jobRunner->options().model, jobRunner->options().baseConfig,
                                                       QStringLiteral("quick"), 0.5, result.runtimeBinary, system));
    }

    void benchmarkableEntries()
    {
        gguf::ModelEntry e;
        e.name = QStringLiteral("Llama-3-8B-Instruct-Q4_K_M");
        e.path = e.name + QStringLiteral(".gguf");
        e.metadata = Json{{"general.architecture", "llama"}};
        profiles::ModelProfile p;
        QVERIFY(MainWindow::isBenchmarkableEntry(e, p));
        p.extraArgs = {QStringLiteral(" --Embedding ")};
        QVERIFY(!MainWindow::isBenchmarkableEntry(e, p));
        p.extraArgs.clear();
        p.runner = QStringLiteral("llama-diffusion-cli");
        QVERIFY(!MainWindow::isBenchmarkableEntry(e, p));
    }

    void mainWindowButtonAndLaunchLock()
    {
        ThemeManager theme(resourceDir(QStringLiteral("assets/themes")),
                           QStringLiteral(AUTOTUNER_TEST_FIXTURES "/empty-user-themes"));
        ThemeManager::setInstance(&theme);
        LanguageManager language(resourceDir(QStringLiteral("assets/languages")),
                                 QStringLiteral(AUTOTUNER_TEST_FIXTURES "/empty-user-languages"));
        MainWindow window(m_dir.path(), m_dir.path(), &language, &theme, false);
        QVERIFY(window.m_btnBenchmark);
        QVERIFY(!window.m_btnBenchmark->isEnabled()); // no model, no hardware yet
        window.setBenchmarkControlsLocked(true);
        QVERIFY(!window.m_btnLaunch->isEnabled());
        QVERIFY(!window.m_btnSettings->isEnabled());
        window.setBenchmarkControlsLocked(false);
        QVERIFY(window.m_btnLaunch->isEnabled());
        QVERIFY(window.m_btnSettings->isEnabled());
        ThemeManager::setInstance(nullptr);
    }

    // test_smoke.py: per-test tiles, counts, normalized bars, candidate trees.
    void performanceAnalysisDialog()
    {
        const auto record = [](const QString &name, const QString &testType, double value) {
            const std::string winnerId = py::s(name + QLatin1Char('-') + testType);
            return Json{
                {"model_name", py::s(name)},
                {"model_path", py::s(QStringLiteral("C:/%1.gguf").arg(name))},
                {"benchmark_type", py::s(testType)},
                {"performance_target", "balanced"},
                {"desired_context", 32768},
                {"winner_id", winnerId},
                {"winner_settings", {{"threads", 8}, {"batch", 512}, {"ubatch", 256}}},
                {"candidates",
                 {{{"id", winnerId},
                   {"label", py::s(QStringLiteral("Winner ") + name)},
                   {"settings", {{"threads", 8}, {"batch_threads", 8}, {"batch", 512}, {"ubatch", 256}, {"draft_n_max", 2}}},
                   {"prompt_tps", value * 4},
                   {"generation_tps", value},
                   {"overall_tps", value * 2},
                   {"samples", {{{"prompt_tokens", 1024}, {"generated_tokens", 128}}}}},
                  {{"id", "failed-" + winnerId},
                   {"label", "Oversized batch"},
                   {"settings", {{"threads", 16}, {"batch_threads", 16}, {"batch", 4096}, {"ubatch", 2048}}},
                   {"error", "backend allocation failed"},
                   {"log_tail", "out of device memory"}}}},
            };
        };
        const Json records{{"fast", {record(QStringLiteral("QuickModel"), QStringLiteral("fast"), 8.0)}},
                           {"quick", {record(QStringLiteral("StandardModel"), QStringLiteral("quick"), 10.0)}},
                           {"custom", {record(QStringLiteral("CustomModel"), QStringLiteral("custom"), 50.0)}}};
        PerformanceAnalysisDialog dialog(records, nullptr, QDir(m_dir.path()).filePath(QStringLiteral("report.html")));
        const QMap<QString, int> one{{QStringLiteral("fast"), 1}, {QStringLiteral("quick"), 1}, {QStringLiteral("custom"), 1}};
        const QMap<QString, int> two{{QStringLiteral("fast"), 2}, {QStringLiteral("quick"), 2}, {QStringLiteral("custom"), 2}};
        QCOMPARE(dialog.recordCountByTest, one);
        QCOMPARE(dialog.candidateCountByTest, two);
        QCOMPARE(dialog.failedCandidateCountByTest, one);
        QCOMPARE(dialog.modelNamesByTest.value(QStringLiteral("fast")), QStringList{QStringLiteral("QuickModel")});
        QCOMPARE(dialog.modelNamesByTest.value(QStringLiteral("quick")), QStringList{QStringLiteral("StandardModel")});
        QCOMPARE(dialog.modelNamesByTest.value(QStringLiteral("custom")), QStringList{QStringLiteral("CustomModel")});
        for (const QString &type : {QStringLiteral("fast"), QStringLiteral("quick"), QStringLiteral("custom")})
            QCOMPARE(dialog.testTiles.value(type)->property("benchmarkType").toString(), type);
        QVERIFY(dialog.findChild<QPushButton *>(QStringLiteral("openPerformanceHtmlReport")) != nullptr);
        for (QFrame *tile : dialog.testTiles) {
            const auto bars = tile->findChildren<QProgressBar *>();
            QCOMPARE(bars.size(), 3);
            for (const QProgressBar *bar : bars)
                QCOMPARE(bar->value(), 1000);
        }
        QStringList texts;
        for (const QLabel *label : dialog.findChildren<QLabel *>())
            texts << label->text();
        const QString text = texts.join(QLatin1Char(' '));
        QVERIFY(text.contains(QLatin1String("Prompt processing (PP)")));
        QVERIFY(text.contains(QLatin1String("n_decode")));
        QVERIFY(text.contains(QLatin1String("End-to-end")));
        const auto trees = dialog.findChildren<QTreeWidget *>();
        QCOMPARE(trees.size(), 3);
        QSet<QString> statuses;
        bool errorShown = false;
        bool batchShown = false;
        for (const QTreeWidget *tree : trees) {
            QCOMPARE(tree->topLevelItemCount(), 2);
            for (int row = 0; row < tree->topLevelItemCount(); ++row)
                statuses.insert(tree->topLevelItem(row)->text(0));
            errorShown |= tree->topLevelItem(1)->text(7) == QLatin1String("backend allocation failed");
            batchShown |= tree->topLevelItem(1)->text(2).contains(QLatin1String("batch=4096"));
            QCOMPARE(tree->topLevelItem(1)->toolTip(7), QStringLiteral("out of device memory"));
        }
        QCOMPARE(statuses, (QSet<QString>{QStringLiteral("Winner"), QStringLiteral("Failed")}));
        QVERIFY(errorShown);
        QVERIFY(batchShown);

        PerformanceAnalysisDialog empty(Json::object());
        QVERIFY(empty.findChild<QPushButton *>(QStringLiteral("openPerformanceHtmlReport")) == nullptr);
        QCOMPARE(empty.findChildren<QLabel *>(QStringLiteral("performanceAnalysisEmpty")).size(), 3);
    }

    // _show_performance_analysis: without a model a hint, with a model the
    // global HTML report in <data>/reports and the filtered dialog.
    void performanceReportButton()
    {
        ThemeManager theme(resourceDir(QStringLiteral("assets/themes")),
                           QStringLiteral(AUTOTUNER_TEST_FIXTURES "/empty-user-themes"));
        ThemeManager::setInstance(&theme);
        LanguageManager language(resourceDir(QStringLiteral("assets/languages")),
                                 QStringLiteral(AUTOTUNER_TEST_FIXTURES "/empty-user-languages"));
        MainWindow window(m_dir.path(), m_dir.path(), &language, &theme, false);
        QVERIFY(window.m_btnPerformanceAnalysis);
        QCOMPARE(window.m_btnPerformanceAnalysis->text(), QString::fromUcs4(U"\U0001F4CA Performance report"));
        QCOMPARE(window.m_btnPerformanceAnalysis->parentWidget(), window.m_btnExpertRow);
        window.setBenchmarkControlsLocked(true);
        QVERIFY(!window.m_btnPerformanceAnalysis->isEnabled());
        window.setBenchmarkControlsLocked(false);
        QVERIFY(window.m_btnPerformanceAnalysis->isEnabled());

        QString seenTitle;
        bool seenBox = false;
        QTimer selectBox; // retries: the box may appear after the first event-loop pass
        connect(&selectBox, &QTimer::timeout, this, [&] {
            if (auto *box = openMessageBox()) {
                seenTitle = box->windowTitle();
                seenBox = true;
                box->accept();
            }
        });
        selectBox.start(20);
        window.m_btnPerformanceAnalysis->click();
        selectBox.stop();
        QVERIFY(seenBox);
        QCOMPARE(seenTitle, boxTitle(QStringLiteral("Select a model")));

        gguf::ModelEntry entry;
        entry.name = QStringLiteral("Selected");
        entry.path = QDir(m_dir.path()).filePath(QStringLiteral("Selected.gguf"));
        entry.sizeBytes = 42;
        window.m_currentEntry = entry;
        QString dialogTitle;
        int tiles = 0;
        QTimer::singleShot(0, this, [&] {
            if (auto *dialog = qobject_cast<PerformanceAnalysisDialog *>(QApplication::activeModalWidget())) {
                dialogTitle = dialog->windowTitle();
                tiles = int(dialog->testTiles.size());
                QVERIFY(dialog->findChild<QPushButton *>(QStringLiteral("openPerformanceHtmlReport")) != nullptr);
                dialog->accept();
            }
        });
        window.m_btnPerformanceAnalysis->click();
        QCOMPARE(dialogTitle, QStringLiteral("Performance analysis"));
        QCOMPARE(tiles, 3);
        QVERIFY(QFile::exists(QDir(m_dir.path()).filePath(QStringLiteral("reports/performance-report-latest.html"))));
        ThemeManager::setInstance(nullptr);
    }

    static std::optional<gguf::ModelEntry> ocrFixtureModel(const QString &needle)
    {
        for (const auto &e : gguf::scanModels(QStringLiteral(AUTOTUNER_TEST_FIXTURES "/gguf-ocr")))
            if (e.name.contains(needle))
                return e;
        return std::nullopt;
    }

    // _OcrSetupDialog: preset defaults, de-duplicated inputs, validation, options().
    void ocrSetupDialog()
    {
        const auto glm = ocrFixtureModel(QStringLiteral("GLM-OCR"));
        QVERIFY(glm);
        OcrSetupDialog dialog(*glm);
        QCOMPARE(dialog.windowTitle(), QString::fromUtf8("OCR – GLM-OCR"));
        QCOMPARE(dialog.promptEdit->toPlainText(), QStringLiteral("Text Recognition:"));
        QCOMPARE(dialog.tokensSpin->value(), 4096);
        QCOMPARE(dialog.dpiSpin->value(), 220);
        QVERIFY(dialog.keepGrounding->isChecked()); // GLM-OCR does not strip grounding
        QVERIFY(dialog.stopServer->isChecked());
        QVERIFY(dialog.outputEdit->text().endsWith(QLatin1String("AutoTuner-OCR")));
        dialog.addPath(QStringLiteral("C:/Docs/a.pdf"));
        dialog.addPath(QStringLiteral("c:\\docs\\A.PDF"));
        dialog.addPath(QStringLiteral("C:/Docs/b.png"));
#ifdef Q_OS_WIN
        QCOMPARE(dialog.inputList->count(), 2); // duplicates by os.path.normcase (case-insensitive)
#else
        QCOMPARE(dialog.inputList->count(), 3); // POSIX paths are case-sensitive
#endif
        dialog.pagesEdit->setText(QStringLiteral(" 1-2 "));
        dialog.formatCombo->setCurrentIndex(1);
        dialog.keepGrounding->setChecked(false);
        dialog.dpiSpin->setValue(150);
        const ocr::OcrJobOptions o = dialog.options();
#ifdef Q_OS_WIN
        QCOMPARE(o.inputs, (QStringList{QStringLiteral("C:\\Docs\\a.pdf"), QStringLiteral("C:\\Docs\\b.png")}));
#else
        QCOMPARE(o.inputs.size(), 3);
        QCOMPARE(o.inputs.front(), QStringLiteral("C:/Docs/a.pdf"));
        QCOMPARE(o.inputs.back(), QStringLiteral("C:/Docs/b.png"));
#endif
        QCOMPARE(o.pageRange, QStringLiteral("1-2"));
        QCOMPARE(o.outputFormat, QStringLiteral("text"));
        QVERIFY(o.stripGrounding);
        QCOMPARE(o.dpi, 150LL);

        // Validation: empty list, then empty prompt question (No keeps the dialog open).
        dialog.inputList->clear();
        QStringList seen;
        QTimer answer;
        connect(&answer, &QTimer::timeout, this, [&] {
            if (auto *box = openMessageBox()) {
                seen << box->text();
                if (QAbstractButton *no = box->button(QMessageBox::No))
                    no->click();
                else
                    box->accept();
            }
        });
        answer.start(20);
        dialog.buttons->button(QDialogButtonBox::Ok)->click();
        dialog.addPath(QStringLiteral("C:/Docs/a.pdf"));
        dialog.promptEdit->clear();
        dialog.buttons->button(QDialogButtonBox::Ok)->click();
        answer.stop();
        QCOMPARE(seen, (QStringList{QStringLiteral("Add at least one input file or folder."),
                                    QStringLiteral("The prompt is empty. Continue anyway?")}));
        QCOMPARE(dialog.result(), int(QDialog::Rejected));
    }

    void ocrProgressDialog()
    {
        OcrProgressDialog dialog;
        QSignalSpy cancel(&dialog, &OcrProgressDialog::cancelRequested);
        dialog.updateProgress(QStringLiteral("ocr"), 2, 5, QStringLiteral("OCR x, page 2"));
        QCOMPARE(dialog.progressBar->maximum(), 5);
        QCOMPARE(dialog.progressBar->value(), 2);
        QCOMPARE(dialog.statusLabel->text(), QStringLiteral("OCR x, page 2"));
        dialog.updateProgress(QStringLiteral("server"), 0, 0, QStringLiteral("waiting"));
        QCOMPARE(dialog.progressBar->maximum(), 0); // busy indicator
        dialog.show();
        QVERIFY(!dialog.close()); // closing an active job requests a cancel instead
        QCOMPARE(cancel.count(), 1);
        QVERIFY(!dialog.cancelButton->isEnabled());
        QCOMPARE(dialog.statusLabel->text(), QString::fromUtf8("Cancelling OCR and releasing resources…"));
        dialog.markFinished();
        QVERIFY(dialog.close());
    }

    // Button visibility, guards, and the prepare-failure path of _open_ocr_workflow.
    void ocrWorkflowInMainWindow()
    {
        ThemeManager theme(resourceDir(QStringLiteral("assets/themes")),
                           QStringLiteral(AUTOTUNER_TEST_FIXTURES "/empty-user-themes"));
        ThemeManager::setInstance(&theme);
        LanguageManager language(resourceDir(QStringLiteral("assets/languages")),
                                 QStringLiteral(AUTOTUNER_TEST_FIXTURES "/empty-user-languages"));
        MainWindow window(m_dir.path(), m_dir.path(), &language, &theme, false);
        QVERIFY(window.m_btnOcr);
        QCOMPARE(window.m_btnOcr->text(), QString::fromUcs4(U"\U0001F4C4 OCR\u2026"));
        QVERIFY(window.m_btnOcr->isHidden());

        QString seen;
        QTimer info;
        connect(&info, &QTimer::timeout, this, [&] {
            if (auto *box = openMessageBox()) {
                seen = box->text();
                box->accept();
            }
        });
        info.start(20);
        window.openOcrWorkflow();
        QCOMPARE(seen, QStringLiteral("Select an OCR/document model first."));

        auto glm = ocrFixtureModel(QStringLiteral("GLM-OCR"));
        QVERIFY(glm && glm->mmproj);
        window.m_currentEntry = *glm;
        window.updateCheckboxes(*window.m_currentEntry);
        QVERIFY(!window.m_btnOcr->isHidden());
        QCOMPARE(window.m_btnOcr->isEnabled(), window.visionEnabled());
        QVERIFY(window.visionEnabled());

        // The setup dialog gets a missing input: preparation fails on the
        // worker, the error is shown, and every control is unlocked again.
        const QString out = QDir(m_dir.path()).filePath(QStringLiteral("ocr-out"));
        seen.clear();
        info.stop();
        QTimer drive;
        connect(&drive, &QTimer::timeout, this, [&] {
            QWidget *modal = QApplication::activeModalWidget();
            if (auto *setup = qobject_cast<OcrSetupDialog *>(modal)) {
                setup->addPath(QDir(m_dir.path()).filePath(QStringLiteral("missing.png")));
                setup->outputEdit->setText(out);
                setup->buttons->button(QDialogButtonBox::Ok)->click();
            } else if (auto *box = openMessageBox(modal)) {
                seen = box->windowTitle() + QStringLiteral(": ") + box->text();
                box->accept();
            }
        });
        drive.start(20);
        window.m_btnOcr->click();
        QVERIFY(window.m_ocrThread != nullptr);
        QVERIFY(!window.m_btnLaunch->isEnabled());
        QVERIFY(!window.m_modelList->isEnabled());
        QTRY_VERIFY_WITH_TIMEOUT(!seen.isEmpty(), 10000);
        drive.stop();
        QVERIFY2(seen.startsWith(boxTitle(QStringLiteral("OCR preparation failed"))
                                 + QLatin1String(": Input does not exist: ")),
                 qPrintable(seen));
        QTRY_VERIFY(window.m_ocrThread == nullptr);
        QVERIFY(window.m_ocrLockedStates.isEmpty());
        QVERIFY(window.m_modelList->isEnabled());
        QVERIFY(window.m_btnOcr->isEnabled());
        QVERIFY(!window.m_ocrProgressDialog);
        // prepare() wrote the failure manifest into the job folder.
        const QStringList jobs = QDir(out).entryList({QStringLiteral("AutoTuner-OCR-*")}, QDir::Dirs);
        QCOMPARE(jobs.size(), 1);
        QFile manifest(QDir(QDir(out).filePath(jobs.front())).filePath(QStringLiteral("manifest.json")));
        QVERIFY(manifest.open(QIODevice::ReadOnly));
        const Json m = Json::parse(manifest.readAll().toStdString());
        QCOMPARE(m["status"].get<std::string>(), std::string("failed"));

        ThemeManager::setInstance(nullptr);
    }

    // --- advanced optimization ---------------------------------------------------

    static OptimizerSetupContext optimizerContext()
    {
        OptimizerSetupContext c;
        c.modelName = QStringLiteral("Model");
        c.ctx = 65536;
        c.parallel = 2;
        c.cacheK = c.cacheV = QStringLiteral("q8_0");
        c.kvTypesK = c.kvTypesV = {QStringLiteral("f16"), QStringLiteral("q8_0"), QStringLiteral("q4_0")};
        PerformanceRuntimeOption a;
        a.binary = QStringLiteral("a/llama-server.exe");
        a.displayName = QStringLiteral("Build A");
        a.active = true;
        PerformanceRuntimeOption b = a;
        b.binary = QStringLiteral("b/llama-server.exe");
        b.displayName = QStringLiteral("Build B");
        b.active = false;
        c.builds = {a, b};
        c.locks = {{QStringLiteral("threads"), QStringLiteral("8"), QStringLiteral("Expert settings")},
                   {QStringLiteral("batch"), QStringLiteral("2048"), QStringLiteral("Automatic")}};
        c.presetLocks = {QStringLiteral("threads")};
        c.windows = true;
        return c;
    }

    void optimizerSetupDialog()
    {
        std::atomic<int> calls{0};
        std::atomic<bool> onGui{false};
        auto planner = [&](const OptimizerSetup &s) {
            ++calls;
            if (QThread::currentThread() == qApp->thread())
                onGui = true;
            OptimizerPreview p;
            p.plan.sessions = 7;
            p.plan.estimateS = 600;
            p.plan.steps = {{QStringLiteral("baseline"), QStringLiteral("a"), QStringLiteral("Current profile"), 1}};
            p.plan.skipped = {{QStringLiteral("MTP / draft"), QStringLiteral("not tested")}};
            if (s.minCtxPerSlot > 32768)
                p.plan.conflicts << QStringLiteral("No llama-server build selected.");
            return p;
        };
        OptimizerSetupDialog dialog(optimizerContext(), planner);
        QSignalSpy ready(&dialog, &OptimizerSetupDialog::previewReady);
        dialog.show();
        QTRY_VERIFY_WITH_TIMEOUT(dialog.startButton->isEnabled(), 10000);
        QVERIFY(!onGui.load()); // the preview never blocks the window
        QVERIFY(dialog.planTree->topLevelItemCount() >= 2);
        QVERIFY(dialog.summaryLabel->text().contains(QLatin1Char('7')));

        // All four modes with their own budget and at least one load each.
        QCOMPARE(dialog.modeCombo->count(), 4);
        QSet<int> budgets;
        QSet<QString> modes;
        for (int i = 0; i < 4; ++i) {
            dialog.modeCombo->setCurrentIndex(i);
            const OptimizerSetup s = dialog.setup();
            modes << tuning::opt::searchModeName(s.mode);
            budgets << int(s.budgetMinutes);
            QVERIFY(!s.loads.isEmpty());
            for (const auto &l : s.loads)
                QVERIFY(l.promptTokens + l.outputTokens <= 32768);
        }
        QCOMPARE(modes, (QSet<QString>{QStringLiteral("quick"), QStringLiteral("balanced"), QStringLiteral("max"), QStringLiteral("deep")}));
        QCOMPARE(budgets.size(), 4);

        // Defaults protect the user's choices.
        OptimizerSetup s = dialog.setup();
        QCOMPARE(s.builds.size(), 1);
        QCOMPARE(s.builds.front().displayName, QStringLiteral("Build A"));
        QCOMPARE(s.locks.size(), 1);
        QCOMPARE(s.locks.front().key, QStringLiteral("threads"));
        QCOMPARE(s.locks.front().origin, QStringLiteral("Expert settings"));
        QVERIFY(!s.targetTps);
        QCOMPARE(s.allowedCacheK, QStringList{QStringLiteral("q8_0")}); // no other quantisation on its own
        QVERIFY(!s.testPriority && !s.testLoadModes);
        QCOMPARE(s.minCtxPerSlot, 32768LL); // never below the current context

        dialog.targetCheck->setChecked(true);
        dialog.targetSpin->setValue(42.5);
        dialog.buildList->item(1)->setCheckState(Qt::Checked);
        dialog.lockList->item(1)->setCheckState(Qt::Checked);
        dialog.reserveSpin->setValue(2048);
        s = dialog.setup();
        QCOMPARE(s.targetTps.value_or(0), 42.5);
        QCOMPARE(s.builds.size(), 2);
        QCOMPARE(s.locks.size(), 2);
        QCOMPARE(s.vramReserveMib, 2048.0);

        // A conflict keeps the start blocked and says why.
        dialog.minContextSpin->setMaximum(1000000);
        dialog.minContextSpin->setValue(40000);
        QVERIFY(!dialog.startButton->isEnabled());
        QTRY_VERIFY_WITH_TIMEOUT(dialog.problemLabel->text().contains(QLatin1String("No llama-server build selected.")), 10000);
        QVERIFY(!dialog.startButton->isEnabled());
        dialog.minContextSpin->setValue(16384);
        QTRY_VERIFY_WITH_TIMEOUT(dialog.startButton->isEnabled(), 10000);
        QVERIFY(ready.count() >= 3 && calls >= 3);
        dialog.startButton->click();
        QCOMPARE(dialog.result(), int(QDialog::Accepted));
    }

    void optimizerProgressDialog()
    {
        OptimizerProgressDialog dialog(QStringLiteral("Model"));
        QSignalSpy cancel(&dialog, &OptimizerProgressDialog::cancelRequested);
        tuning::opt::OptimizerProgress p;
        p.phase = QStringLiteral("threads");
        p.message = QStringLiteral("Threads 8 / batch threads 8");
        p.done = 2;
        p.planned = 9;
        dialog.updateProgress(p);
        QCOMPARE(dialog.progressBar->value(), 2);
        QCOMPARE(dialog.progressBar->maximum(), 9);
        QVERIFY(!dialog.isModal());
        dialog.show();
        QVERIFY(!dialog.close()); // cancels first, the result is kept
        QCOMPARE(cancel.count(), 1);
        dialog.markFinished();
        QVERIFY(dialog.close());
    }

    // New texts exist in every language pack, placeholders included.
    void optimizerTranslations()
    {
        const QDir dir(resourceDir(QStringLiteral("assets/languages")));
        std::optional<QSet<QString>> keys;
        static const QRegularExpression place(QStringLiteral("%[1-9]"));
        auto places = [](const QString &s) {
            QStringList out;
            for (auto it = place.globalMatch(s); it.hasNext();)
                out << it.next().captured();
            out.removeDuplicates();
            out.sort();
            return out;
        };
        const QStringList packs = dir.entryList({QStringLiteral("*.json")}, QDir::Files);
        QCOMPARE(packs.size(), 9);
        for (const QString &name : packs) {
            QFile f(dir.filePath(name));
            QVERIFY(f.open(QIODevice::ReadOnly));
            const Json pack = Json::parse(f.readAll().toStdString());
            QSet<QString> mine;
            for (const auto &[k, v] : pack["strings"].items()) {
                const QString key = QString::fromStdString(k);
                mine << key;
                QCOMPARE(places(QString::fromStdString(v.get<std::string>())), places(key));
            }
            if (!keys)
                keys = mine;
            QVERIFY2(*keys == mine, qPrintable(name));
            QVERIFY(mine.contains(QStringLiteral("Advanced optimization")));
        }
    }

    void formattedMessagesAreTranslated()
    {
        LanguageManager language(resourceDir(QStringLiteral("assets/languages")),
                                 QStringLiteral(AUTOTUNER_TEST_FIXTURES "/empty-user-languages"));
        language.install(qApp);
        language.select(QStringLiteral("builtin:de-DE"));
        const auto reset = qScopeGuard([&] { language.uninstall(); });
        QCOMPARE(gui::trFormatted(QStringLiteral("Layers with CPU experts: 12 of 40")),
                 QStringLiteral("Schichten mit CPU-Experten: 12 von 40"));
        QCOMPARE(gui::trFormatted(QStringLiteral("RAM use reached 95%, 90% allowed")),
                 QStringLiteral("RAM-Auslastung erreichte 95 %, 90 % erlaubt"));
        QCOMPARE(gui::trFormatted(QStringLiteral("something unknown 12")), QStringLiteral("something unknown 12"));
    }

    // Result -> save as profile -> the same configuration, until the build changes.
    void optimizerResultBecomesAProfile()
    {
        ThemeManager theme(resourceDir(QStringLiteral("assets/themes")),
                           QStringLiteral(AUTOTUNER_TEST_FIXTURES "/empty-user-themes"));
        ThemeManager::setInstance(&theme);
        LanguageManager language(resourceDir(QStringLiteral("assets/languages")),
                                 QStringLiteral(AUTOTUNER_TEST_FIXTURES "/empty-user-languages"));
        MainWindow window(m_dir.path(), m_dir.path(), &language, &theme, false);
        auto write = [this](const QString &name, const QByteArray &data) {
            const QString path = QDir(m_dir.path()).filePath(name);
            QFile f(path);
            if (f.open(QIODevice::WriteOnly))
                f.write(data);
            return path;
        };
        hardware::SystemInfo system;
        system.totalRamGb = 64;
        system.freeRamGb = 50;
        system.cpuCoresLogical = system.cpuCoresPhysical = 8;
        window.m_system = system;
        gguf::ModelEntry entry;
        entry.name = QStringLiteral("Optimized-Model-Q4_K_M");
        entry.path = write(QStringLiteral("Optimized-Model-Q4_K_M.gguf"), QByteArray(64, 'x'));
        entry.sizeBytes = 64;
        entry.metadata = Json{{"general.architecture", "llama"}, {"llama.block_count", 32}};
        window.m_currentEntry = entry;
        const QString binary = write(QStringLiteral("llama-server-opt.exe"), "binary");
        std::string version = "1";
        window.m_optimizerHooks.buildFingerprint = [&version](const QString &) { return Json{{"version", version}}; };
        window.m_optimizerHooks.driver = [] { return QStringLiteral("1.0"); };

        tuning::TunedConfig cfg;
        cfg.ctx = 8192;
        cfg.ngl = 0;
        cfg.threads = 6;
        cfg.batchThreads = 7;
        cfg.batch = 1024;
        cfg.ubatch = 256;
        cfg.cacheK = cfg.cacheV = QStringLiteral("q8_0");
        cfg.sampling = Json{{"temperature", 0.7}, {"top_k", 40}, {"top_p", 0.9}, {"min_p", 0.05}, {"repeat_penalty", 1.05}};
        cfg.draftPMin = 0.5;
        const auto options = window.optimizerLaunchOptions(entry, window.profileFor(entry), cfg);
        Json record{{"schema", 1}, {"run_id", "run-1"}, {"status", "complete"}};
        record["model_name"] = py::s(entry.name);
        record["model_path"] = py::s(entry.path);
        record["recommended_id"] = "c1";
        record["request"] = Json{{"builds", {{{"id", "b1"}, {"label", "Build"}, {"binary", py::s(binary)}}}}};
        record["identity"] = Json{{"model", tuning::opt::modelIdentity(options)},
                                  {"builds", {{"b1", {{"version", "1"}}}}},
                                  {"hardware", tuning::opt::hardwareIdentity(system, QStringLiteral("1.0"))}};
        record["comparison"] = Json::object();
        record["candidates"] = Json::array({Json{{"id", "c1"}, {"build", "b1"}, {"state", "confirmed"}, {"label", "Best"},
                                                 {"effective", {{"threads", "6"}}}, {"memory", Json::object()},
                                                 {"config", cfg.toJson()}}});

        QStringList boxes;
        QTimer answer;
        connect(&answer, &QTimer::timeout, this, [&] {
            QWidget *modal = QApplication::activeModalWidget();
            if (auto *input = qobject_cast<QInputDialog *>(modal)) {
                input->setTextValue(QStringLiteral("My optimum"));
                input->accept();
            } else if (auto *box = openMessageBox(modal)) {
                boxes << box->text();
                box->accept();
            }
        });
        answer.start(20);
        QVERIFY(window.saveOptimizedProfile(record, cfg, &window));
        QVERIFY2(boxes.isEmpty(), qPrintable(boxes.join(QLatin1Char('|'))));

        const auto meta = window.optimizedProfile(entry);
        QVERIFY(meta);
        QVERIFY(window.optimizedChanges(*meta, entry, binary).isEmpty());
        const auto again = window.effectiveConfig(entry, window.profileFor(entry));
        QVERIFY(again);
        QCOMPARE(again->toJson(), tuning::opt::relaunchConfig(cfg).toJson());

        // Another build under the same path: needs a new confirmation.
        version = "2";
        QCOMPARE(window.optimizedChanges(*meta, entry, binary), QStringList{QStringLiteral("llama-server build")});
        QVERIFY(!window.optimizedLaunchData(record, cfg, &window));
        QCOMPARE(boxes.size(), 1);
        QVERIFY(boxes.front().contains(QLatin1String("llama-server build")));
        version = "1";
        QVERIFY(window.optimizedLaunchData(record, cfg, &window));
        // Another file under the model's path as well.
        write(QStringLiteral("Optimized-Model-Q4_K_M.gguf"), QByteArray(128, 'y'));
        QVERIFY(window.optimizedChanges(*meta, entry, binary).contains(QStringLiteral("model or additional files")));
        answer.stop();

        // The card that was measured is occupied now.
        hardware::GpuInfo card;
        card.name = QStringLiteral("GPU");
        card.totalVramMb = 16000;
        card.freeVramMb = 3000;
        window.m_system->gpus = {card};
        Json busy = *meta;
        busy["memory"] = Json{{"devices", {{{"name", "GPU"}, {"start_free_mb", 15000}, {"min_free_mb", 5000}}}}};
        QVERIFY(window.optimizedMemoryProblem(busy).contains(QLatin1String("10000")));
        window.m_system->gpus[0].freeVramMb = 12000;
        QVERIFY(window.optimizedMemoryProblem(busy).isEmpty());

        // Result window: actions only with a usable result.
        OptimizerResultDialog result(record);
        QVERIFY(result.saveButton->isEnabled() && result.launchButton->isEnabled());
        OptimizerResultDialog blocked(record, QStringLiteral("reason"));
        QVERIFY(!blocked.saveButton->isEnabled() && !blocked.launchButton->isEnabled());
        record["recommended_id"] = nullptr;
        OptimizerResultDialog none(record);
        QVERIFY(!none.saveButton->isEnabled() && !none.launchButton->isEnabled() && none.exportButton->isEnabled());
        ThemeManager::setInstance(nullptr);
    }

    // Diagnose dialog: hint, "Save support report", "Scan all model metadata…"
    // (confirmation, background scan, completion question), close guard.
    void diagnoseSupportAndMetadataActions()
    {
        ThemeManager theme(resourceDir(QStringLiteral("assets/themes")),
                           QStringLiteral(AUTOTUNER_TEST_FIXTURES "/empty-user-themes"));
        ThemeManager::setInstance(&theme);
        LanguageManager language(resourceDir(QStringLiteral("assets/languages")),
                                 QStringLiteral(AUTOTUNER_TEST_FIXTURES "/empty-user-languages"));
        MainWindow window(m_dir.path(), m_dir.path(), &language, &theme, false);
        const QString models = QStringLiteral(AUTOTUNER_TEST_FIXTURES "/gguf-ocr");
        window.m_modelPaths = {settings::PathEnabled{models, true}};
        window.m_allEntries = gguf::scanModels(models);
        QVERIFY(!window.m_allEntries.isEmpty());
        window.m_currentEntry = window.m_allEntries.front();

        // Nothing configured: the scan is refused before any question.
        {
            const auto saved = window.m_modelPaths;
            window.m_modelPaths.clear();
            QString seen;
            QTimer t;
            connect(&t, &QTimer::timeout, this, [&] {
                if (auto *box = openMessageBox()) {
                    seen = box->text();
                    box->accept();
                }
            });
            t.start(20);
            QVERIFY(!window.startMetadataDiagnosticExport());
            QCOMPARE(seen, QStringLiteral("No active model folders are configured."));
            window.m_modelPaths = saved;
        }

        QStringList boxes;
        QString hint, metadataText;
        int step = 0;
        QTimer drive;
        connect(&drive, &QTimer::timeout, this, [&] {
            QWidget *modal = QApplication::activeModalWidget();
            if (auto *box = openMessageBox(modal)) {
                boxes << box->windowTitle() + QStringLiteral(" | ") + box->text();
                if (box->button(QMessageBox::Yes) != nullptr) // only the scan question asks Yes/No
                    box->button(QMessageBox::Yes)->click();
                else if (auto *close = box->button(QMessageBox::Close))
                    close->click(); // never open an editor on the desktop
                else
                    box->reject();
                return;
            }
            auto *dialog = qobject_cast<QDialog *>(modal);
            if (dialog == nullptr || !dialog->windowTitle().startsWith(QString::fromUtf8("Diagnose — ")))
                return;
            QPushButton *support = nullptr, *metadata = nullptr;
            for (auto *b : dialog->findChildren<QPushButton *>()) {
                if (b->text() == QLatin1String("Save support report"))
                    support = b;
                else if (b->text().startsWith(QLatin1String("Scan all model metadata"))
                         || b->text().startsWith(QLatin1String("Metadata scan running")))
                    metadata = b;
            }
            if (!support || !metadata)
                return;
            if (const auto labels = dialog->findChildren<QLabel *>(); !labels.isEmpty())
                hint = labels.back()->text();
            if (step == 0) {
                step = 1;
                // Clicks open nested modal loops: run them outside this timer slot.
                QTimer::singleShot(0, support, &QPushButton::click);
            } else if (step == 1 && boxes.size() == 1) {
                step = 2;
                QTimer::singleShot(0, metadata, [&, metadata] {
                    metadata->click();
                    metadataText = metadata->text();
                });
            } else if (step == 2 && boxes.size() == 3) {
                step = 3;
                dialog->reject();
            }
        });
        drive.start(20);
        window.showDiagnosticReport();
        QTRY_COMPARE_WITH_TIMEOUT(step, 3, 15000);
        drive.stop();
        QTRY_VERIFY(window.m_diagnosticThread == nullptr);

        QVERIFY(hint.startsWith(QStringLiteral("Support report creates a redacted, shareable system/model summary.")));
        QCOMPARE(metadataText, QString::fromUtf8("Metadata scan running…"));
        QCOMPARE(boxes.size(), 3);
        QVERIFY2(boxes[0].startsWith((boxTitle(QStringLiteral("Support report saved")) + QStringLiteral(" | Saved a redacted report with %1 model(s):\n"))
                                         .arg(window.m_allEntries.size())),
                 qPrintable(boxes[0]));
        QVERIFY2(boxes[1].startsWith(boxTitle(QStringLiteral("Scan every GGUF header?"))
                                     + QStringLiteral(" | Scan all GGUF files below 1 active model folder(s)")),
                 qPrintable(boxes[1]));
        QVERIFY2(boxes[2].startsWith(boxTitle(QStringLiteral("Metadata report complete")) + QStringLiteral(" | Scanned ")),
                 qPrintable(boxes[2]));

        const QDir reports(QDir(m_dir.path()).filePath(QStringLiteral("reports")));
        const QStringList support = reports.entryList({QStringLiteral("AutoTuner-support-*.txt")}, QDir::Files);
        const QStringList inventory = reports.entryList({QStringLiteral("AutoTuner-model-metadata-*.md")}, QDir::Files);
        QCOMPARE(support.size(), 1);
        QCOMPARE(inventory.size(), 1);
        QFile report(reports.filePath(support.front()));
        QVERIFY(report.open(QIODevice::ReadOnly));
        const QByteArray text = report.readAll();
        QVERIFY(text.contains(QStringLiteral("Models: %1").arg(window.m_allEntries.size()).toUtf8()));
        QVERIFY(text.contains("Configured active roots: 1"));
        QVERIFY(!text.contains(models.toUtf8()) && !text.contains(QDir::toNativeSeparators(models).toUtf8()));
        QFile md(reports.filePath(inventory.front()));
        QVERIFY(md.open(QIODevice::ReadOnly));
        QVERIFY(md.readAll().startsWith("# GGUF model metadata inventory"));
        QVERIFY(window.m_status->currentMessage().startsWith(QString::fromUtf8("Metadata report complete — ")));

        // While a scan runs, closing is refused with Python's message.
        QSemaphore release;
        window.m_diagnosticThread = QThread::create([&release] { release.acquire(); });
        window.m_diagnosticThread->start();
        QString refused;
        bool refusedBox = false;
        QTimer info;
        connect(&info, &QTimer::timeout, this, [&] {
            if (auto *box = openMessageBox()) {
                refused = box->windowTitle();
                refusedBox = true;
                box->accept();
            }
        });
        info.start(20);
        QCloseEvent close;
        window.closeEvent(&close);
        QVERIFY(!close.isAccepted());
        QVERIFY(refusedBox);
        QCOMPARE(refused, boxTitle(QStringLiteral("Metadata scan in progress")));
        info.stop();
        release.release();
        // The destructor waits for and deletes the thread.
        ThemeManager::setInstance(nullptr);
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
#ifndef Q_OS_WIN
    if (qEnvironmentVariableIsEmpty("QT_QPA_PLATFORM"))
        qputenv("QT_QPA_PLATFORM", "offscreen");
#endif
    // macOS: QMessageBox would be a native NSAlert the test cannot drive.
    QCoreApplication::setAttribute(Qt::AA_DontUseNativeDialogs);
    QApplication app(argc, argv);
    BenchmarkGuiTest t;
    return QTest::qExec(&t, argc, argv);
}

#include "test_benchmark_gui.moc"
