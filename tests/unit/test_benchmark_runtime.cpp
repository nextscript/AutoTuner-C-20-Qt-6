// Behaviour tests of the benchmark engine that need real infrastructure or
// mirror test_model_benchmark.py's suite tests:
//  * BenchmarkSuiteRunner: sequential order, bounded failures, checkpoint
//    failure, stop after mode / after model, infrastructure errors surface;
//  * cancel before start;
//  * the real path end to end against fake_llama_server (a separate process
//    started through llama::ServerProcess on its own thread, loopback HTTP):
//    a complete staged search, startup exit, slow health, and cancellation of
//    a blocked /completion request.

#include "tuning/Benchmark.h"

#include <QCoreApplication>
#include <QElapsedTimer>
#include <QHostAddress>
#include <QTcpServer>
#include <QTest>
#include <QThread>

#include <atomic>
#ifdef Q_OS_WIN
#include <windows.h>
#endif
#include <cstdio>
#include <exception>
#include <thread>

using namespace autotuner;
using namespace autotuner::tuning;
using namespace autotuner::tuning::bench;

namespace {

RuntimeProbe fakeProbe()
{
    RuntimeProbe p = RuntimeProbe::native();
    p.buildNumber = [](const QString &) { return std::optional<int>(11700); };
    p.supportedFlags = [](const QString &) {
        return std::optional<QSet<QString>>(QSet<QString>{QStringLiteral("--cache-ram"), QStringLiteral("--fit")});
    };
    p.versionOutput = [](const QString &) { return QString(); };
    p.hasMarkers = [](const QString &, const QStringList &) { return false; };
    p.readMetadata = [](const QString &) { return Json::object(); };
    return p;
}

BenchmarkRunnerOptions options(const QList<std::pair<QString, QString>> &env = {})
{
    BenchmarkRunnerOptions o;
    o.model.name = QStringLiteral("Llama-3.1-8B-Instruct-Q4_K_M");
    o.model.path = o.model.name + QStringLiteral(".gguf");
    o.model.group = QStringLiteral(".");
    o.model.sizeBytes = 1024LL * 1024 * 1024;
    o.model.metadata = Json{{"general.architecture", "llama"}, {"llama.block_count", 32}};
    o.profile.displayName = QStringLiteral("P");
    o.profile.patterns = {QStringLiteral("x")};
    o.baseConfig.ctx = 8192;
    o.baseConfig.ngl = 999;
    o.baseConfig.threads = 4;
    o.baseConfig.batchThreads = 4;
    o.baseConfig.batch = 512;
    o.baseConfig.ubatch = 256;
    o.baseConfig.cacheK = QStringLiteral("f16");
    o.baseConfig.cacheV = QStringLiteral("f16");
    o.baseConfig.flashAttn = true;
    o.baseConfig.sampling = Json{{"temperature", 0.7}, {"top_k", 40}, {"top_p", 0.9}, {"min_p", 0.05},
                                 {"repeat_penalty", 1.05}};
    o.baseConfig.envOverrides = env;
    o.runtimeBinary = QStringLiteral(AUTOTUNER_FAKE_SERVER);
    o.physicalCores = 4;
    o.logicalCores = 4;
    o.limits.maxCandidates = 2;
    o.limits.confirmationRuns = 1;
    o.limits.samplesPerCandidate = 2;
    o.limits.startupTimeoutS = 30.0;
    o.limits.requestTimeoutS = 60.0;
    o.limits.generatedTokens = 32;
    o.limits.minPromptTokens = 64;
    o.limits.promptContextFraction = 0.02;
    return o;
}

BenchmarkRunner::Hooks realHooks()
{
    BenchmarkRunner::Hooks h;
    h.runtimeProbe = fakeProbe();
    h.buildNumber = [](const QString &) { return std::optional<int>(11700); };
    return h;
}

std::shared_ptr<BenchmarkRunner> dummyRunner()
{
    BenchmarkRunner::Hooks h;
    h.benchmarkCandidate = [](const BenchmarkCandidate &) -> CandidateResult { throw BenchmarkFailure("not used"); };
    return std::make_shared<BenchmarkRunner>(options(), h);
}

BenchmarkSuiteJob job(const QString &key, const QString &label, const QString &target, const Json &metadata = Json::object())
{
    BenchmarkSuiteJob j;
    j.key = key;
    j.label = label;
    j.performanceTarget = target;
    j.runner = dummyRunner();
    j.metadata = metadata;
    return j;
}

BenchmarkResult okResult()
{
    BenchmarkResult r;
    r.baselineId = r.winnerId = QStringLiteral("baseline");
    return r;
}

} // namespace

// A loopback port that is free right now. Fixed ports can fall into the
// ranges Windows reserves for Hyper-V/WSL ("cannot listen"), on CI runners too.
static int freeLoopbackPort()
{
    QTcpServer probe;
    if (!probe.listen(QHostAddress::LocalHost, 0))
        return 0;
    return int(probe.serverPort());
}

class BenchmarkRuntimeTest : public QObject {
    Q_OBJECT
private slots:
    void suiteRunsSequentiallyAndSurfacesInfrastructureErrors()
    {
        BenchmarkSuiteRunner suite({job("first", "Model [safe]", "safe"), job("second", "Model [balanced]", "balanced")});
        QStringList order;
        suite.setJobRunHook([&](BenchmarkSuiteJob &j) -> BenchmarkResult {
            order << j.key;
            if (j.key == QLatin1String("second"))
                throw std::runtime_error("unexpected"); // not a BenchmarkFailure: must surface
            return okResult();
        });
        bool raised = false;
        try {
            suite.run();
        } catch (const std::runtime_error &e) {
            raised = QString::fromUtf8(e.what()) == QLatin1String("unexpected");
        }
        QVERIFY(raised);
        QCOMPARE(order, (QStringList{"first", "second"}));
    }

    void suiteIgnoresLegacySharedModelBudget()
    {
        const Json meta{{"model_key", "same-model"}, {"model_time_budget_s", 1e-9}};
        BenchmarkSuiteRunner suite({job("same-model::safe", "Model [safe]", "safe", meta),
                                    job("same-model::throughput", "Model [throughput]", "throughput", meta)});
        QStringList order;
        suite.setJobRunHook([&](BenchmarkSuiteJob &j) {
            order << j.key;
            return okResult();
        });
        const auto result = suite.run();
        QCOMPARE(order.size(), 2);
        QCOMPARE(result.jobs.size(), 2);
        QVERIFY(result.jobs[0].valid() && result.jobs[1].valid());
        QVERIFY(!result.stoppedEarly());
    }

    void suiteContinuesAfterBoundedFailure()
    {
        QList<BenchmarkSuiteJobResult> checkpoints;
        BenchmarkSuiteRunner suite({job("first", "A [safe]", "safe"), job("second", "B [safe]", "safe")}, {},
                                   [&](const BenchmarkSuiteJobResult &o) { checkpoints.append(o); });
        suite.setJobRunHook([](BenchmarkSuiteJob &j) -> BenchmarkResult {
            if (j.key == QLatin1String("first"))
                throw BenchmarkFailure("OOM");
            return okResult();
        });
        const auto result = suite.run();
        QCOMPARE(checkpoints.size(), 2);
        QCOMPARE(checkpoints[0].error, QStringLiteral("OOM"));
        QVERIFY(checkpoints[1].valid());
        QVERIFY(!result.jobs[0].valid());
        QVERIFY(result.jobs[1].valid());
    }

    void suiteStopsWhenCheckpointFails()
    {
        QStringList order;
        BenchmarkSuiteRunner suite({job("first", "A [safe]", "safe"), job("second", "B [safe]", "safe")}, {},
                                   [](const BenchmarkSuiteJobResult &) { throw BenchmarkFailure("settings save failed"); });
        suite.setJobRunHook([&](BenchmarkSuiteJob &j) {
            order << j.key;
            return okResult();
        });
        QVERIFY_THROWS_EXCEPTION(BenchmarkFailure, suite.run());
        QCOMPARE(order, QStringList{"first"});
    }

    void suiteStopAfterModeCheckpointsCurrentJob()
    {
        QStringList checkpointed;
        BenchmarkSuiteRunner suite({job("model-a::safe", "A [safe]", "safe", Json{{"model_key", "model-a"}}),
                                    job("model-a::balanced", "A [balanced]", "balanced", Json{{"model_key", "model-a"}})},
                                   {}, [&](const BenchmarkSuiteJobResult &o) { checkpointed << o.job.key; });
        suite.setJobRunHook([&](BenchmarkSuiteJob &) {
            suite.stopAfterPerformanceMode();
            return okResult();
        });
        const auto result = suite.run();
        QCOMPARE(result.jobs.size(), 1);
        QCOMPARE(checkpointed, QStringList{"model-a::safe"});
        QVERIFY(result.stoppedEarly());
        QVERIFY(result.stopReason.contains(QStringLiteral("performance mode")));
    }

    void suiteStopAfterModelFinishesRemainingModes()
    {
        QStringList checkpointed;
        BenchmarkSuiteRunner suite(
            {job("model-a::safe", "A [safe]", "safe", Json{{"model_key", "model-a"}}),
             job("model-a::throughput", "A [throughput]", "throughput", Json{{"model_key", "model-a"}}),
             job("model-b::safe", "B [safe]", "safe", Json{{"model_key", "model-b"}})},
            {}, [&](const BenchmarkSuiteJobResult &o) { checkpointed << o.job.key; });
        suite.setJobRunHook([&](BenchmarkSuiteJob &j) {
            if (j.key == QLatin1String("model-a::safe"))
                suite.stopAfterModel();
            return okResult();
        });
        const auto result = suite.run();
        QCOMPARE(checkpointed, (QStringList{"model-a::safe", "model-a::throughput"}));
        QVERIFY(result.stopReason.contains(QStringLiteral("completed model")));
        QCOMPARE(BenchmarkSuiteRunner::jobModelKey(job("x::y::safe", "l", "safe")), QStringLiteral("x::y"));
    }

    void cancelBeforeStartNeverLaunchesBaseline()
    {
        int launched = 0;
        BenchmarkRunner::Hooks h;
        h.processFactory = [&](const QStringList &, const QList<std::pair<QString, QString>> &)
            -> std::unique_ptr<BenchmarkProcess> {
            ++launched;
            return nullptr;
        };
        BenchmarkRunner runner(options(), h);
        runner.cancel();
        QVERIFY_THROWS_EXCEPTION(BenchmarkCancelled, runner.run());
        QCOMPARE(launched, 0);
    }

    void realServerStagedSearch()
    {
        QStringList messages;
        BenchmarkRunner runner(options(), realHooks());
        runner.setProgress([&](int, int, const QString &m) { messages << m; });
        QElapsedTimer t;
        t.start();
        const BenchmarkResult result = runner.run();
        QCOMPARE(result.candidates.size(), 2); // max_candidates
        QCOMPARE(result.baseline().samples.size(), 4);
        QVERIFY(result.baseline().valid());
        QCOMPARE(result.baseline().generationTps(), 80.0);
        QCOMPARE(result.baseline().promptTps(), 2000.0);
        QVERIFY(result.baseline().samples[0].promptTokens >= 80); // calibrated to 2% of 8192
        QVERIFY(!result.baseline().logTail.isEmpty());
        QVERIFY(result.baseline().logTail.join(QLatin1Char('\n')).contains(QStringLiteral("fake llama-server")));
        QCOMPARE(result.runtimeBuild, std::optional<int>(11700));
        QVERIFY(messages.contains(QStringLiteral("Performance tuning complete")));
        const Json record = result.toRecord(QStringLiteral("m.gguf"), 1, 2);
        QCOMPARE(record["candidates"].size(), size_t(2));
        QVERIFY(record["saved_at"].get<std::string>().size() == 25);
        qInfo("staged search against fake_llama_server: %lld ms", t.elapsed());
    }

    void realServerExitDuringStartup()
    {
        BenchmarkRunner runner(options({{QStringLiteral("FAKE_EXIT"), QStringLiteral("1")}}), realHooks());
        QString message;
        try {
            runner.run();
        } catch (const BenchmarkFailure &e) {
            message = QString::fromUtf8(e.what());
        }
        QVERIFY2(message.startsWith(QStringLiteral("baseline failed: llama-server exited during startup (3): ")),
                 qPrintable(message));
        QVERIFY2(message.contains(QStringLiteral("error: out of memory")), qPrintable(message));
    }

    void realServerSlowHealth()
    {
        BenchmarkRunnerOptions o = options({{QStringLiteral("FAKE_HEALTH_503"), QStringLiteral("3")}});
        o.limits.maxCandidates = 1;
        o.limits.confirmationRuns = 0;
        BenchmarkRunner runner(o, realHooks());
        const BenchmarkResult result = runner.run();
        QVERIFY(result.baseline().valid());
    }

    // The first /health probe usually reaches the port before llama-server
    // listens. Like Python's socket.create_connection, the connect must
    // complete as soon as the server listens (on Windows the TCP stack retries
    // the refused SYN after ~0.5 s); QTcpSocket never noticed that retry and
    // spent the whole 2 s request timeout, on every benchmark candidate.
    void connectCompletesWhenServerListensLate()
    {
#ifndef Q_OS_WIN
        QSKIP("only the Windows TCP stack retries a refused SYN; elsewhere the refusal is immediate, as in Python");
#endif
        const int port = freeLoopbackPort();
        auto process = makeServerProcess({QStringLiteral(AUTOTUNER_FAKE_SERVER), QStringLiteral("--port"),
                                          QString::number(port), QStringLiteral("-a"), QStringLiteral("late")},
                                         {{QStringLiteral("FAKE_LISTEN_DELAY_MS"), QStringLiteral("300")}});
        process->start();
        QElapsedTimer t;
        t.start();
        HttpReply reply;
        try {
            reply = httpRequest(port, QStringLiteral("GET"), QStringLiteral("/health"), nullptr, 2.0, {});
        } catch (const std::exception &exc) {
            process->stop();
            QFAIL(exc.what());
        }
        const qint64 elapsed = t.elapsed();
        process->stop();
        qInfo("connected after %lld ms", elapsed);
        QCOMPARE(reply.status, 200);
        QVERIFY2(elapsed < 1500, qPrintable(QString::number(elapsed)));
    }

    void connectToClosedPortFailsWithOsError()
    {
        QElapsedTimer t;
        t.start();
        try {
            httpRequest(freeLoopbackPort(), QStringLiteral("GET"), QStringLiteral("/health"), nullptr, 5.0, {});
            QFAIL("expected an error");
        } catch (const std::exception &exc) {
            const QString text = QString::fromLocal8Bit(exc.what());
#ifdef Q_OS_WIN
            QVERIFY2(text.startsWith(QLatin1String("[WinError 10061]")), qPrintable(text));
#else
            QVERIFY2(text.startsWith(QLatin1String("[Errno ")), qPrintable(text));
#endif
        }
        QVERIFY(t.elapsed() < 5000);
    }

    void gracefulStopIsFast()
    {
        // A private benchmark server must stop on the graceful signal, not via
        // the 10 s kill escalation (Python stops it in well under a second).
        auto process = makeServerProcess({QStringLiteral(AUTOTUNER_FAKE_SERVER), QStringLiteral("--port"),
                                          QString::number(freeLoopbackPort()), QStringLiteral("-a"), QStringLiteral("x")},
                                         {});
        process->start();
        QElapsedTimer wait;
        wait.start();
        while (process->takeLogs().join(QLatin1Char('\n')).indexOf(QStringLiteral("listening")) < 0 && wait.elapsed() < 10000)
            QThread::msleep(20);
        QElapsedTimer t;
        t.start();
        process->stop();
        qInfo("stop took %lld ms", t.elapsed());
        QVERIFY2(t.elapsed() < 5000, qPrintable(QString::number(t.elapsed())));
    }

#ifdef Q_OS_WIN
    // Detaches this test process from its console to take the GUI path
    // (AutoTuner.exe has none; the child gets a hidden one). The following
    // cancellation test then also runs on that path.
    void gracefulStopWithoutOwnConsoleIsFast()
    {
        FreeConsole();
        QVERIFY(GetConsoleCP() == 0);
        gracefulStopIsFast();
    }
#endif

    void cancelWakesBlockedRequest()
    {
        BenchmarkRunner runner(options({{QStringLiteral("FAKE_DELAY_MS"), QStringLiteral("120000")}}), realHooks());
        std::atomic<bool> measuring{false};
        runner.setProgress([&](int, int, const QString &m) {
            if (m.startsWith(QStringLiteral("Testing:")))
                measuring = true;
        });
        std::atomic<int> outcome{0}; // 1 cancelled, 2 other
        std::thread worker([&] {
            try {
                runner.run();
                outcome = 2;
            } catch (const BenchmarkCancelled &) {
                outcome = 1;
            } catch (...) {
                outcome = 2;
            }
        });
        QElapsedTimer wait;
        wait.start();
        while (!measuring && wait.elapsed() < 20000)
            QThread::msleep(20);
        QThread::msleep(3000); // the first measured /completion is now blocked for 120 s
        QElapsedTimer t;
        t.start();
        runner.cancel();
        worker.join();
        QCOMPARE(outcome.load(), 1);
        // cancel -> socket abort + graceful stop (kill escalation) + 0.75 s settle
        QVERIFY2(t.elapsed() < 15000, qPrintable(QString::number(t.elapsed())));
        qInfo("cancel returned after %lld ms", t.elapsed());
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
    BenchmarkRuntimeTest t;
    return QTest::qExec(&t, argc, argv);
}

#include "test_benchmark_runtime.moc"
