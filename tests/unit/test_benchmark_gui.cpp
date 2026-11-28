// GUI side of the performance test (port of qt_launcher's benchmark
// workflow): setup-dialog options, progress-dialog requests, the durable
// checkpoint (_save_performance_job_outcome) for a bounded failure and for a
// measured winner, measured-snapshot environment matching, and the Launch /
// benchmark button lock. No llama-server is started.

#include "gui/BenchmarkPlan.h"
#include "gui/LanguageUi.h"
#include "gui/MainWindow.h"
#include "gui/PerformanceDialogs.h"
#include "gui/ThemeUi.h"
#include "core/AppPaths.h"
#include "settings/AppSettings.h"

#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QCloseEvent>
#include <QDir>
#include <QDoubleSpinBox>
#include <QFile>
#include <QListWidget>
#include <QProgressBar>
#include <QPushButton>
#include <QSignalSpy>
#include <QSpinBox>
#include <QTemporaryDir>
#include <QTest>

#include <cstdio>
#include <exception>

using namespace autotuner;
using namespace autotuner::gui;
using namespace autotuner::tuning::bench;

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
    QApplication app(argc, argv);
    BenchmarkGuiTest t;
    return QTest::qExec(&t, argc, argv);
}

#include "test_benchmark_gui.moc"
