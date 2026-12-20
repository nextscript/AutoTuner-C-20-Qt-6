// Advanced optimization. Most tests replace a whole server session and the
// clock, so the search, the limits and the selection are checked without a GPU;
// the rest runs against fake_llama_server as a real process.

#include "core/AppPaths.h"
#include "report/OptimizerReport.h"
#include "tuning/Optimizer.h"

#include <QCoreApplication>
#include <QElapsedTimer>
#include <QFile>
#include <QProcess>
#include <QTemporaryDir>
#include <QTest>

#include <cmath>
#include <thread>

using namespace autotuner;
using namespace autotuner::tuning;
using namespace autotuner::tuning::opt;

namespace {

RuntimeProbe fakeProbe(const QSet<QString> &more = {})
{
    RuntimeProbe p = RuntimeProbe::native();
    p.buildNumber = [](const QString &) { return std::optional<int>(11700); };
    p.supportedFlags = [more](const QString &) {
        return std::optional<QSet<QString>>(QSet<QString>{QStringLiteral("--cache-ram"), QStringLiteral("--fit"),
                                                          QStringLiteral("--spec-draft-p-min")}
                                            + more);
    };
    p.versionOutput = [](const QString &) { return QString(); };
    p.hasMarkers = [](const QString &, const QStringList &) { return false; };
    p.readMetadata = [](const QString &) { return Json::object(); };
    return p;
}

bench::BenchmarkRunnerOptions denseOptions()
{
    bench::BenchmarkRunnerOptions o;
    o.model.name = QStringLiteral("Dense-8B-Q4_K_M");
    o.model.path = QStringLiteral("dense.gguf");
    o.model.group = QStringLiteral(".");
    o.model.sizeBytes = 1024LL * 1024 * 1024;
    o.model.metadata = Json{{"general.architecture", "llama"}, {"llama.block_count", 32}};
    o.profile.displayName = QStringLiteral("P");
    o.profile.patterns = {QStringLiteral("x")};
    o.baseConfig.ctx = 8192;
    o.baseConfig.ngl = 999;
    o.baseConfig.fullOffload = true;
    o.baseConfig.threads = 4;
    o.baseConfig.batchThreads = 4;
    o.baseConfig.batch = 512;
    o.baseConfig.ubatch = 256;
    o.baseConfig.cacheK = QStringLiteral("f16");
    o.baseConfig.cacheV = QStringLiteral("f16");
    o.baseConfig.flashAttn = true;
    o.baseConfig.sampling =
        Json{{"temperature", 0.7}, {"top_k", 40}, {"top_p", 0.9}, {"min_p", 0.05}, {"repeat_penalty", 1.05}};
    o.runtimeBinary = QStringLiteral(AUTOTUNER_FAKE_SERVER);
    o.physicalCores = 8;
    o.logicalCores = 8;
    return o;
}

hardware::GpuInfo gpu(long long totalMb = 16384, long long freeMb = 15000)
{
    hardware::GpuInfo g;
    g.name = QStringLiteral("Test GPU");
    g.totalVramMb = totalMb;
    g.freeVramMb = freeMb;
    return g;
}

hardware::SystemInfo systemWith(const QList<hardware::GpuInfo> &gpus)
{
    hardware::SystemInfo s;
    s.gpus = gpus;
    s.totalRamGb = 64;
    s.freeRamGb = 40;
    s.cpuCoresLogical = s.cpuCoresPhysical = 8;
    return s;
}

LoadProfile load(const QString &id, long long prompt, long long output = 128, double weight = 1.0)
{
    LoadProfile l;
    l.id = l.label = id;
    l.promptTokens = prompt;
    l.outputTokens = output;
    l.weight = weight;
    return l;
}

OptimizerRequest request(SearchMode mode = SearchMode::Balanced)
{
    OptimizerRequest r;
    r.mode = mode;
    r.budgetS = 100000;
    r.minCtxPerSlot = 4096;
    r.loads = {load(QStringLiteral("short"), 1000), load(QStringLiteral("long"), 6000)};
    BuildSpec b;
    b.id = QStringLiteral("a");
    b.label = QStringLiteral("Build A");
    b.current = true;
    b.options = denseOptions();
    r.builds = {b};
    r.defaults.memoryIntervalS = 0.1;
    return r;
}

// Stand-in for a server session.
struct Bench {
    double clock = 1000.0;
    double sessionS = 10.0;
    int sessions = 0;
    int counter = 0;
    QList<QString> order; // candidate ids
    QList<QMap<QString, QString>> seen;
    std::function<double(const OptCandidate &, const LoadProfile &, int n)> tps;
    std::function<void(const OptCandidate &, SessionResult &)> touch;
    std::function<void()> onSession;
    bool ramKnown = true;
    QList<DeviceMemory> devices; // before the start
    long long vramUse = 4000;

    static double n(const OptCandidate &c, const char *key) { return c.effective.value(QString::fromLatin1(key)).toDouble(); }

    OptimizerRunner::Hooks hooks(const QSet<QString> &flags = {})
    {
        OptimizerRunner::Hooks h;
        h.runtimeProbe = fakeProbe(flags);
        h.monotonic = [this] { return clock; };
        h.memory = [this](const hardware::SystemInfo &) {
            MemoryReading r;
            if (ramKnown) {
                r.ramTotalGb = 64;
                r.ramFreeGb = 40;
                r.ramSource = QStringLiteral("test");
            }
            r.devices = devices;
            return r;
        };
        h.buildFingerprint = [](const QString &b) { return Json{{"path", b.toStdString()}, {"version", "1"}}; };
        h.driver = [] { return QStringLiteral("1.0"); };
        h.coreClasses = [] { return QList<int>{}; };
        h.usableCores = [] { return 8; };
        h.setPriority = [](qint64, const QString &p) { return p; };
        h.priorities = [] { return QStringList{}; };
        h.session = [this](const SessionRequest &rq) {
            ++sessions;
            order << rq.candidateId;
            seen << rq.candidate->effective;
            if (onSession)
                onSession();
            clock += sessionS;
            SessionResult s;
            s.startupS = 1.0;
            s.firstRequestS = 0.5;
            for (int i = 0; i < rq.samples; ++i)
                for (const LoadProfile &l : rq.loads) {
                    OptSample x;
                    x.loadId = l.id;
                    x.measurementId = rq.measurementId;
                    x.phase = rq.phase;
                    x.generationTps = tps ? tps(*rq.candidate, l, counter++) : 50.0;
                    x.promptTps = 1000;
                    x.promptTokens = l.promptTokens;
                    x.generatedTokens = l.outputTokens;
                    x.responseS = double(l.promptTokens) / x.promptTps + double(l.outputTokens) / x.generationTps;
                    s.samples << x;
                }
            if (ramKnown) {
                MemoryReading r;
                r.ramTotalGb = 64;
                r.ramFreeGb = 30;
                r.devices = devices;
                for (DeviceMemory &d : r.devices) {
                    d.startFreeMb = d.freeMb;
                    d.freeMb -= vramUse;
                }
                s.memory.add(r);
            }
            if (touch)
                touch(*rq.candidate, s);
            return s;
        };
        return h;
    }
};

Json candidate(const Json &record, const QString &id)
{
    for (const auto &c : record["candidates"])
        if (c["id"] == id.toStdString())
            return c;
    return Json(nullptr);
}

Json recommended(const Json &record)
{
    return record["recommended_id"].is_string() ? candidate(record, QString::fromStdString(record["recommended_id"])) : Json(nullptr);
}

std::string eff(const Json &c, const char *key)
{
    return c["effective"].contains(key) ? c["effective"][key].get<std::string>() : std::string();
}

bool hasSkip(const Json &record, const QString &option, const QString &part)
{
    for (const auto &s : record["skipped"])
        if (QString::fromStdString(s["option"]).contains(option) && QString::fromStdString(s["reason"]).contains(part))
            return true;
    return false;
}

// A launch whose MoE cache never exceeds `maxCacheMib`, as the safety check of
// the real path does.
bench::BenchmarkLaunch moeLaunch(const BuildSpec &b, const TunedConfig &cfg, int port, const QString &alias, long long maxCacheMib)
{
    bench::BenchmarkLaunch l;
    l.config = cfg;
    TunedConfig &c = l.config;
    const bool native = isNativeMoeMode(c.moeCacheMode);
    if (native)
        c.moeDeviceCacheMib = moeFitPicks(c, QStringLiteral("moe_device_cache")) ? 0 : *c.requestedMoeDeviceCacheMib;
    else if (c.moeCacheMode == QLatin1String("off"))
        c.moeDeviceCacheMib = 0;
    else
        c.moeDeviceCacheMib = std::min(maxCacheMib, c.requestedMoeDeviceCacheMib.value_or(maxCacheMib));
    auto num = [](long long v) { return QString::number(v); };
    l.command = {b.options.runtimeBinary, "-c", num(c.ctx), "-ngl", num(c.ngl), "-ctk", c.cacheK, "-ctv", c.cacheV,
                 "--host", "127.0.0.1", "--port", num(port), "-a", alias};
    for (const auto &[key, flag, value] : {std::tuple{"threads", "-t", c.threads}, std::tuple{"batch_threads", "-tb", c.batchThreads},
                                           std::tuple{"batch", "-b", c.batch}, std::tuple{"ubatch", "-ub", c.ubatch}})
        if (!moeFitPicks(c, QString::fromLatin1(key)))
            l.command << QString::fromLatin1(flag) << num(value);
    if (native)
        l.command << "--moe-cache-fit";
    if (native && c.moeFitTargetMib)
        l.command << "--fit-target" << num(*c.moeFitTargetMib);
    if (c.nCpuMoe && !moeFitPicks(c, QStringLiteral("n_cpu_moe")))
        l.command << "--n-cpu-moe" << num(*c.nCpuMoe);
    if (c.moeDeviceCacheMib > 0)
        l.command << "--moe-cache-mib" << num(c.moeDeviceCacheMib);
    if (b.options.enableSpeculative && !c.speculationDisabled)
        l.command << "--spec-type" << "draft-mtp" << "--spec-draft-n-max" << num(c.draftNMax) << "--spec-draft-p-min"
                  << QString::number(c.draftPMin.value_or(0.0));
    return l;
}

OptimizerRequest moeRequest(SearchMode mode)
{
    OptimizerRequest r = request(mode);
    auto &o = r.builds[0].options;
    o.model.metadata = Json{{"general.architecture", "qwen3moe"}, {"qwen3moe.block_count", 32}, {"qwen3moe.expert_count", 64}};
    o.system = systemWith({gpu()});
    o.baseConfig.isMoe = true;
    o.baseConfig.expertCount = 64;
    o.baseConfig.nCpuMoe = 20;
    o.baseConfig.moeCacheMode = QStringLiteral("manual");
    o.baseConfig.requestedMoeDeviceCacheMib = 2048;
    o.baseConfig.draftNMax = 2;
    o.enableSpeculative = true;
    r.vramReserveMib = 512;
    return r;
}

const QSet<QString> kMoeFlags{QStringLiteral("--moe-cache-mib")};

} // namespace

class OptimizerTest : public QObject {
    Q_OBJECT
    QTemporaryDir m_data;

private slots:
    void initTestCase()
    {
        QVERIFY(m_data.isValid());
        qputenv("AUTOTUNER_DATA_DIR", m_data.path().toUtf8());
    }

    void everyModeConfirmsTheFasterCandidate_data()
    {
        QTest::addColumn<QString>("mode");
        for (const char *m : {"quick", "balanced", "max", "deep"})
            QTest::newRow(m) << QString::fromLatin1(m);
    }
    void everyModeConfirmsTheFasterCandidate()
    {
        QFETCH(QString, mode);
        Bench b;
        b.tps = [](const OptCandidate &c, const LoadProfile &, int i) { return 30.0 + 5.0 * Bench::n(c, "threads") + (i % 3) * 0.1; };
        OptimizerRunner run(request(searchModeFromName(mode)), b.hooks());
        const Json r = run.run();
        QCOMPARE(r["status"].get<std::string>(), std::string("complete"));
        const Json best = recommended(r);
        QVERIFY(best.is_object());
        QVERIFY(std::stoi(eff(best, "threads")) > 4);
        QCOMPARE(best["state"].get<std::string>(), std::string("confirmed"));
        QVERIFY(r["baseline_valid"].get<bool>());
        QVERIFY(r["comparison"]["generation_tps"]["change_percent"].get<double>() > 0.0);
        // At least three valid confirmation samples per load, own ids per session.
        for (const char *id : {"short", "long"}) {
            const LoadStats s = [&] {
                QList<OptSample> list;
                for (const auto &x : best["samples"])
                    list << OptSample::fromJson(x);
                return loadStats(list, QString::fromLatin1(id), QStringLiteral("confirm"));
            }();
            QVERIFY(s.valid >= 3);
        }
        // Confirmation alternates with the baseline instead of running in blocks.
        const QList<QString> tail = b.order.mid(b.order.size() - 4);
        QVERIFY(tail.contains(QStringLiteral("baseline")));
        QVERIFY(tail.count(QStringLiteral("baseline")) < tail.size());
        QVERIFY(run.configOf(QString::fromStdString(best["id"])).has_value());
    }

    void theBaselineWinsWhenNothingIsBetter()
    {
        Bench b;
        const Json r = OptimizerRunner(request(), b.hooks()).run();
        QCOMPARE(r["recommended_id"].get<std::string>(), std::string("baseline"));
        QCOMPARE(r["comparison"]["generation_tps"]["change_percent"].get<double>(), 0.0);
        QVERIFY(r["comparison"]["settings"].empty());
    }

    void medianAndOutliers()
    {
        auto samples = [](std::initializer_list<double> v) {
            QList<OptSample> out;
            for (const double g : v) {
                OptSample s;
                s.loadId = QStringLiteral("x");
                s.phase = QStringLiteral("confirm");
                s.generationTps = g;
                s.responseS = 1;
                s.generatedTokens = 10;
                out << s;
            }
            return out;
        };
        const SearchDefaults d;
        LoadStats s = loadStats(samples({40, 41, 240}), QStringLiteral("x"));
        QCOMPARE(s.generationTps, 41.0); // not the mean, not the maximum
        QCOMPARE(s.outliers, 1);
        QString why;
        QVERIFY(!statsStable(s, d, &why));
        QVERIFY(why.contains(QLatin1String("outlier")));
        QVERIFY(statsStable(loadStats(samples({40, 41, 40.5, 41, 240}), QStringLiteral("x")), d));
        QVERIFY(!statsStable(loadStats(samples({40, 41}), QStringLiteral("x")), d));
        QVERIFY(!statsStable(loadStats(samples({20, 40, 60, 30, 50}), QStringLiteral("x")), d));
        auto discarded = samples({40, 41, 42});
        discarded[0].discarded = QStringLiteral("cache hit");
        s = loadStats(discarded, QStringLiteral("x"));
        QCOMPARE(s.valid, 2);
        QCOMPARE(s.discarded, 1);
        QVERIFY(!s.draftAcceptance); // no proposals: no ratio
        QVERIFY(!s.ttftS);
    }

    void weightedRates()
    {
        LoadStats a, b;
        a.generationTps = 60;
        b.generationTps = 30;
        a.generatedTokens = b.generatedTokens = 100;
        // Equal output: weighted harmonic mean, never the arithmetic one.
        QCOMPARE(weightedGenerationTps({{a, 0.5}, {b, 0.5}}), 1.0 / (0.5 / 60 + 0.5 / 30));
        b.generatedTokens = 300;
        QCOMPARE(weightedGenerationTps({{a, 0.5}, {b, 0.5}}), 200.0 / (50.0 / 60 + 150.0 / 30));
        b.generationTps = 0;
        QCOMPARE(weightedGenerationTps({{a, 0.5}, {b, 0.5}}), 0.0);
    }

    void speculationControlBeatsHighAcceptance()
    {
        Bench b;
        b.tps = [](const OptCandidate &c, const LoadProfile &, int) { return c.config.speculationDisabled ? 60.0 : 50.0; };
        b.touch = [](const OptCandidate &c, SessionResult &s) {
            if (!c.config.speculationDisabled)
                for (OptSample &x : s.samples) {
                    x.draftTokens = 100;
                    x.draftAccepted = 95;
                }
        };
        auto h = b.hooks(kMoeFlags);
        h.prepare = [](const BuildSpec &s, const TunedConfig &c, int p, const QString &a) { return moeLaunch(s, c, p, a, 8192); };
        b.devices = {{QStringLiteral("Test GPU"), 16384, 15000, 0}};
        const Json r = OptimizerRunner(moeRequest(SearchMode::Balanced), h).run();
        const Json best = recommended(r);
        QVERIFY(best.is_object());
        QCOMPARE(eff(best, "spec_type"), std::string());
        const Json base = candidate(r, QStringLiteral("baseline"));
        QCOMPARE(base["stats"][0]["draft_acceptance"].get<double>(), 0.95);
        QVERIFY(best["stats"][0]["draft_acceptance"].is_null());
        // n-max and p-min are varied together.
        QSet<QString> pairs;
        for (const auto &e : b.seen)
            if (e.contains(QStringLiteral("draft_n_max")))
                pairs.insert(e.value(QStringLiteral("draft_n_max")) + QLatin1Char('/') + e.value(QStringLiteral("draft_p_min")));
        QVERIFY(pairs.size() >= 4);
    }

    void reducedCacheIsReportedAndMeasuredOnce()
    {
        Bench b;
        b.devices = {{QStringLiteral("Test GPU"), 16384, 15000, 0}};
        auto h = b.hooks(kMoeFlags);
        h.prepare = [](const BuildSpec &s, const TunedConfig &c, int p, const QString &a) { return moeLaunch(s, c, p, a, 2304); };
        const Json r = OptimizerRunner(moeRequest(SearchMode::Balanced), h).run();
        int reduced = 0;
        QSet<QString> prints;
        for (const auto &c : r["candidates"]) {
            QVERIFY(!prints.contains(QString::fromStdString(c["fingerprint"])) || c["fingerprint"] == "");
            prints.insert(QString::fromStdString(c["fingerprint"]));
            const std::string size = eff(c, "moe_device_cache");
            QVERIFY(size.empty() || std::stoi(size) <= 2304); // never the requested value
            if (size == "2304") {
                ++reduced;
                bool said = false;
                for (const auto &n : c["notes"])
                    said = said || QString::fromStdString(n).contains(QLatin1String("2304 MiB used"));
                QVERIFY(said || c["tuning"]["moe_cache_mode"] == "auto");
                QVERIFY(!c["also_requested"].empty()); // the larger ones are the same command
            }
        }
        QCOMPARE(reduced, 1);
    }

    void memoryFailureIsNotRepeated()
    {
        Bench b;
        b.touch = [](const OptCandidate &c, SessionResult &s) {
            if (Bench::n(c, "threads") == 8) {
                s.samples.clear();
                s.error = QStringLiteral("ErrorOutOfDeviceMemory");
                s.errorKind = QStringLiteral("memory");
            }
        };
        b.tps = [](const OptCandidate &c, const LoadProfile &, int) { return 40 + Bench::n(c, "threads"); };
        OptimizerRequest rq = request(SearchMode::Deep); // visits the thread stage twice
        OptimizerRunner run(rq, b.hooks());
        const Json r = run.run();
        QMap<QString, int> starts;
        for (const QString &id : b.order)
            ++starts[id];
        int failures = 0;
        for (const auto &c : r["candidates"])
            if (c["error_kind"] == "memory") {
                ++failures;
                QCOMPARE(starts.value(QString::fromStdString(c["id"])), 1);
            }
        QVERIFY(failures >= 1);
        QVERIFY(recommended(r).is_object()); // the good results stay
        QVERIFY(eff(recommended(r), "threads") != "8");

        // Resume: exploratory samples are reused, the memory failure is not retried.
        Json interrupted = r;
        interrupted["status"] = "cancelled";
        Bench again;
        again.tps = b.tps;
        again.touch = b.touch;
        OptimizerRunner second(rq, again.hooks());
        QVERIFY(second.resumeFrom(interrupted));
        const Json r2 = second.run();
        QVERIFY(again.sessions < b.sessions);
        for (const auto &e : again.seen)
            QVERIFY(e.value(QStringLiteral("threads")) != QLatin1String("8"));
        QCOMPARE(eff(recommended(r2), "threads"), eff(recommended(r), "threads"));

        // Any other request or identity has no right to these samples.
        OptimizerRequest other = rq;
        other.vramReserveMib = 2048;
        QVERIFY(!OptimizerRunner(other, again.hooks()).resumeFrom(interrupted));
        auto h = again.hooks();
        h.buildFingerprint = [](const QString &x) { return Json{{"path", x.toStdString()}, {"version", "2"}}; };
        QVERIFY(!OptimizerRunner(rq, h).resumeFrom(interrupted));
    }

    void limitsExcludeCandidates()
    {
        // The fastest one violates the VRAM reserve, the next one the RAM limit.
        Bench b;
        b.devices = {{QStringLiteral("Test GPU"), 16384, 15000, 0}};
        OptimizerRequest rq = request(SearchMode::Balanced);
        rq.builds[0].options.system = systemWith({gpu()});
        b.tps = [](const OptCandidate &c, const LoadProfile &, int) { return 40 + Bench::n(c, "threads"); };
        b.touch = [](const OptCandidate &c, SessionResult &s) {
            MemoryReading r;
            r.ramTotalGb = 64;
            r.ramFreeGb = Bench::n(c, "threads") == 6 ? 3 : 30;
            r.devices = {{QStringLiteral("Test GPU"), 16384, Bench::n(c, "threads") == 8 ? 500 : 5000, 15000}};
            s.memory.add(r);
        };
        const Json r = OptimizerRunner(rq, b.hooks()).run();
        bool vram = false, ram = false;
        for (const auto &c : r["candidates"])
            if (c["error_kind"] == "limit") {
                vram = vram || QString::fromStdString(c["reason"]).contains(QLatin1String("VRAM"));
                ram = ram || QString::fromStdString(c["reason"]).contains(QLatin1String("RAM use"));
            }
        QVERIFY(vram);
        const std::string t = eff(recommended(r), "threads");
        QVERIFY(t != "8" && t != "6");
        Q_UNUSED(ram) // depends on whether the generator offers 6 threads
    }

    void unmeasurableReservePreventsARecommendation()
    {
        Bench b; // GPU present, but no tool reports its memory
        OptimizerRequest rq = request();
        rq.builds[0].options.system = systemWith({gpu()});
        OptimizerRunner run(rq, b.hooks());
        QVERIFY(!run.plan().warnings.isEmpty());
        const Json r = run.run();
        QVERIFY(r["recommended_id"].is_null());
        QCOMPARE(candidate(r, QStringLiteral("baseline"))["state"].get<std::string>(), std::string("confirmed"));
        QVERIFY(QString::fromStdString(r["recommended_reason"]).contains(QLatin1String("could not be measured")));
        // Without the requirement the same measurements are enough.
        rq.vramReserveMib = 0;
        QVERIFY(OptimizerRunner(rq, b.hooks()).run()["recommended_id"].is_string());
    }

    void cpuOnlyDenseModel()
    {
        Bench b; // no GPU, so no GPU telemetry either
        OptimizerRequest rq = request(SearchMode::Deep);
        rq.builds[0].options.system = systemWith({});
        rq.builds[0].options.baseConfig.ngl = 0;
        rq.builds[0].options.baseConfig.fullOffload = false;
        const Json r = OptimizerRunner(rq, b.hooks()).run();
        QVERIFY(r["recommended_id"].is_string());
        for (const auto &e : b.seen) {
            QVERIFY(!e.contains(QStringLiteral("n_cpu_moe")));
            QVERIFY(!e.contains(QStringLiteral("moe_device_cache")));
            QCOMPARE(e.value(QStringLiteral("ngl"), QStringLiteral("0")), QStringLiteral("0"));
        }
        QVERIFY(hasSkip(r, QStringLiteral("MoE"), QStringLiteral("no expert layers")));
        QVERIFY(hasSkip(r, QStringLiteral("offload"), QStringLiteral("no GPU")));
    }

    void targetNeedsEveryRequiredLoad()
    {
        Bench b;
        b.tps = [](const OptCandidate &, const LoadProfile &l, int) { return l.id == QLatin1String("short") ? 70.0 : 50.0; };
        OptimizerRequest rq = request(SearchMode::Quick);
        rq.targetTps = 60;
        const Json r = OptimizerRunner(rq, b.hooks()).run();
        QCOMPARE(r["target"]["status"].get<std::string>(), std::string("missed"));
        QVERIFY(r["target"]["loads"][0]["met"].get<bool>());
        QVERIFY(!r["target"]["loads"][1]["met"].get<bool>());
        QCOMPARE(r["target"]["loads"][1]["difference_tps"].get<double>(), -10.0);
        rq.targetTps = 45;
        QCOMPARE(OptimizerRunner(rq, b.hooks()).run()["target"]["status"].get<std::string>(), std::string("met"));
    }

    void balancedPrefersResponseTimeMaxPrefersThroughput()
    {
        // 8 threads: faster answers; other values: more tokens per second, slower prompt.
        Bench b;
        b.touch = [](const OptCandidate &c, SessionResult &s) {
            for (OptSample &x : s.samples) {
                const bool quickAnswer = Bench::n(c, "threads") == 8;
                x.generationTps = quickAnswer ? 60 : Bench::n(c, "threads") == 4 ? 50 : 80;
                x.responseS = quickAnswer ? 5 : Bench::n(c, "threads") == 4 ? 10 : 9;
            }
        };
        OptimizerRequest rq = request(SearchMode::Balanced);
        rq.targetTps = 55;
        QCOMPARE(eff(recommended(OptimizerRunner(rq, b.hooks()).run()), "threads"), std::string("8"));
        rq.mode = SearchMode::MaxPerformance;
        rq.goal = SearchGoal::Throughput;
        const Json best = recommended(OptimizerRunner(rq, b.hooks()).run());
        QVERIFY(eff(best, "threads") != "8" && eff(best, "threads") != "4");
    }

    void equalResultsPreferMoreFreeMemory()
    {
        Bench b;
        b.devices = {{QStringLiteral("Test GPU"), 16384, 15000, 0}};
        auto h = b.hooks(kMoeFlags);
        h.prepare = [](const BuildSpec &s, const TunedConfig &c, int p, const QString &a) { return moeLaunch(s, c, p, a, 8192); };
        b.touch = [](const OptCandidate &c, SessionResult &s) {
            MemoryReading r;
            r.ramTotalGb = 64;
            r.ramFreeGb = 30;
            r.devices = {{QStringLiteral("Test GPU"), 16384, 9000 - c.config.moeDeviceCacheMib, 15000}};
            s.memory = {};
            s.memory.add(r);
        };
        OptimizerRequest rq = moeRequest(SearchMode::Balanced);
        rq.builds[0].options.enableSpeculative = false;
        const Json r = OptimizerRunner(rq, h).run();
        const Json best = recommended(r);
        QVERIFY(best.is_object());
        QVERIFY(best["id"] != "baseline");
        QVERIFY(eff(best, "moe_device_cache").empty() || std::stoi(eff(best, "moe_device_cache")) < 2048);
        QVERIFY(QString::fromStdString(r["recommended_reason"]).contains(QLatin1String("free memory")));
    }

    void contextIsNeverReduced()
    {
        Bench b;
        OptimizerRequest rq = request();
        rq.loads = {load(QStringLiteral("full"), 8192, 256)}; // no room left for the answer
        OptimizerPlan p = OptimizerRunner(rq, b.hooks()).plan();
        QVERIFY(p.conflicts.join(QLatin1Char(' ')).contains(QLatin1String("do not fit into 8192")));
        QVERIFY_THROWS_EXCEPTION(bench::BenchmarkFailure, OptimizerRunner(rq, b.hooks()).run());
        QCOMPARE(b.sessions, 0);
        rq = request();
        rq.minCtxPerSlot = 32768;
        p = OptimizerRunner(rq, b.hooks()).plan();
        QVERIFY(p.conflicts.join(QLatin1Char(' ')).contains(QLatin1String("32768")));
        // Slots share the context: 8192 over two slots are 4096 each.
        rq = request();
        rq.minCtxPerSlot = 8192;
        rq.builds[0].options.baseConfig.nParallel = 2;
        QVERIFY(!OptimizerRunner(rq, b.hooks()).plan().conflicts.isEmpty());
    }

    void defaultLoadsFitTheContext()
    {
        const SearchDefaults d;
        for (const char *profile : {"chat", "code", "document", "mixed"})
            for (const SearchMode mode : {SearchMode::Quick, SearchMode::Balanced, SearchMode::MaxPerformance, SearchMode::Deep})
                for (const long long ctx : {2048LL, 4096LL, 40000LL, 262144LL}) {
                    const auto loads = defaultLoads(QString::fromLatin1(profile), mode, ctx, d);
                    QVERIFY(!loads.isEmpty());
                    for (const auto &l : resolveLoads(loads, ctx, d.templateReserveTokens))
                        QVERIFY2(l.valid, qPrintable(l.reason));
                }
        // Near capacity only in the deep mode.
        QVERIFY(defaultLoads(QStringLiteral("document"), SearchMode::Deep, 262144, d).last().promptTokens > 200000);
    }

    void locksAreKeptAndConflictsNamed()
    {
        Bench b;
        b.tps = [](const OptCandidate &c, const LoadProfile &, int) { return 30 + 5 * Bench::n(c, "threads"); };
        OptimizerRequest rq = request(SearchMode::Deep);
        rq.locks = {{QStringLiteral("threads"), QStringLiteral("4"), QStringLiteral("Expert settings")}};
        const Json r = OptimizerRunner(rq, b.hooks()).run();
        for (const auto &e : b.seen)
            QCOMPARE(e.value(QStringLiteral("threads")), QStringLiteral("4"));
        QVERIFY(hasSkip(r, QStringLiteral("Threads"), QStringLiteral("Expert settings")));

        rq.locks = {{QStringLiteral("cache_k"), QStringLiteral("f16"), QStringLiteral("Extra CLI flags")}};
        rq.allowedCacheK = {QStringLiteral("q8_0")};
        const QString text = OptimizerRunner(rq, b.hooks()).plan().conflicts.join(QLatin1Char(' '));
        QVERIFY(text.contains(QLatin1String("KV cache type K")) && text.contains(QLatin1String("Extra CLI flags")));

        QCOMPARE(parametersInArguments({QStringLiteral("--threads"), QStringLiteral("8"), QStringLiteral("-ctk=q8_0"),
                                        QStringLiteral("--jinja")}),
                 (QStringList{QStringLiteral("threads"), QStringLiteral("cache_k")}));
    }

    void kvTypesStayInTheAllowedSet()
    {
        Bench b;
        OptimizerRequest rq = request(SearchMode::Deep);
        rq.allowedCacheK = {QStringLiteral("f16"), QStringLiteral("q8_0")};
        rq.allowedCacheV = {QStringLiteral("f16"), QStringLiteral("q8_0")};
        b.tps = [](const OptCandidate &c, const LoadProfile &, int) { return c.config.cacheK == QLatin1String("q8_0") ? 60.0 : 50.0; };
        const Json r = OptimizerRunner(rq, b.hooks()).run();
        QSet<QString> pairs;
        for (const auto &e : b.seen)
            pairs.insert(e.value(QStringLiteral("cache_k")) + QLatin1Char('/') + e.value(QStringLiteral("cache_v")));
        QVERIFY(pairs.contains(QStringLiteral("q8_0/f16"))); // K and V separately
        for (const QString &p : pairs)
            QVERIFY(!p.contains(QLatin1String("q4")));
        QVERIFY(r["comparison"]["kv_changed"].get<bool>());

        Bench fixed;
        OptimizerRunner(request(SearchMode::Deep), fixed.hooks()).run(); // nothing allowed: nothing tried
        for (const auto &e : fixed.seen)
            QCOMPARE(e.value(QStringLiteral("cache_k"), QStringLiteral("f16")), QStringLiteral("f16"));
    }

    void buildsAreComparedWithEqualSettingsFirst()
    {
        Bench b;
        OptimizerRequest rq = request(SearchMode::MaxPerformance);
        rq.goal = SearchGoal::Throughput;
        BuildSpec second = rq.builds[0];
        second.id = QStringLiteral("b");
        second.label = QStringLiteral("Build B");
        second.current = false;
        BuildSpec broken = second;
        broken.id = QStringLiteral("c");
        broken.label = QStringLiteral("Build C");
        BuildSpec known = second;
        known.id = QStringLiteral("d");
        known.label = QStringLiteral("Build D");
        known.incompatible = QStringLiteral("too old");
        rq.builds << second << broken << known;
        auto h = b.hooks();
        const RuntimeProbe probe = fakeProbe();
        h.prepare = [probe](const BuildSpec &s, const TunedConfig &c, int p, const QString &a) {
            auto l = bench::prepareBenchmarkLaunch(s.options, c, p, a, probe);
            if (s.id != QLatin1String("c")) // Build C does not know the option
                l.command << QStringLiteral("--override-kv") << QStringLiteral("x=int:1");
            return l;
        };
        b.tps = [](const OptCandidate &c, const LoadProfile &, int) {
            return (c.buildId == QLatin1String("b") ? 60.0 : 50.0) + Bench::n(c, "threads");
        };
        const Json r = OptimizerRunner(rq, h).run();
        const Json &same = r["build_comparison"]["identical"];
        QCOMPARE(same.size(), size_t(4));
        QCOMPARE(same[1]["generation_tps"].get<double>() - same[0]["generation_tps"].get<double>(), 10.0);
        QVERIFY(same[1]["differences"].empty());
        QVERIFY(QString::fromStdString(same[2]["problem"]).contains(QLatin1String("--override-kv")));
        QCOMPARE(same[3]["problem"].get<std::string>(), std::string("too old"));
        QCOMPARE(recommended(r)["build"].get<std::string>(), std::string("b"));
        QVERIFY(r["comparison"]["build_changed"].get<bool>());
        for (const auto &c : r["candidates"])
            if (c["build"] == "c")
                QVERIFY(c["samples"].empty());
    }

    void changedIdentityNeedsANewConfirmation()
    {
        QFile f(m_data.filePath(QStringLiteral("server.bin")));
        QVERIFY(f.open(QIODevice::WriteOnly));
        f.write("one");
        f.close();
        const Json before{{"model", fileIdentity(f.fileName())}, {"hardware", "x"}, {"builds", {{"a", fileIdentity(f.fileName())}}}};
        QVERIFY(identityDifferences(before, before, QStringLiteral("a")).isEmpty());
        QVERIFY(f.open(QIODevice::WriteOnly));
        f.write("exchanged");
        f.close();
        Json after = before;
        after["builds"]["a"] = fileIdentity(f.fileName());
        QCOMPARE(identityDifferences(before, after, QStringLiteral("a")), QStringList{QStringLiteral("llama-server build")});
        after["hardware"] = "y";
        QCOMPARE(identityDifferences(before, after, QStringLiteral("a")).size(), 2);
    }

    void failedBaselineStatesNoGain()
    {
        Bench b;
        b.touch = [](const OptCandidate &c, SessionResult &s) {
            if (c.id == QLatin1String("baseline")) {
                s.samples.clear();
                s.error = QStringLiteral("exited");
                s.errorKind = QStringLiteral("start");
                s.logTail = {QStringLiteral("model not found")};
            }
        };
        const Json r = OptimizerRunner(request(), b.hooks()).run();
        QCOMPARE(r["status"].get<std::string>(), std::string("failed"));
        QVERIFY(!r["baseline_valid"].get<bool>());
        QVERIFY(r["recommended_id"].is_null());
        QCOMPARE(candidate(r, QStringLiteral("baseline"))["log_tail"][0].get<std::string>(), std::string("model not found"));
        QVERIFY(!r.contains("comparison"));
    }

    void tightBudgetConfirmsNothingByAccident()
    {
        Bench b;
        b.tps = [](const OptCandidate &c, const LoadProfile &, int) { return 30 + 5 * Bench::n(c, "threads"); };
        OptimizerRequest rq = request();
        rq.budgetS = 45; // four sessions
        const Json r = OptimizerRunner(rq, b.hooks()).run();
        QVERIFY(b.clock <= 1000 + 45 + b.sessionS);
        QVERIFY(r["recommended_id"].is_null() || recommended(r)["state"] == "confirmed");
        QVERIFY(!r["skipped"].empty());
        QVERIFY(OptimizerStore::save(r));
        QVERIFY(OptimizerStore::load(QString::fromStdString(r["run_id"])).has_value());
    }

    void cancelKeepsTheLastConsistentState()
    {
        Bench b;
        OptimizerRunner *active = nullptr;
        b.onSession = [&] {
            if (b.sessions == 4)
                active->cancel();
        };
        OptimizerRunner run(request(), b.hooks());
        active = &run;
        Json checkpoint;
        run.setCheckpoint([&](const Json &j) { checkpoint = j; });
        const Json r = run.run();
        QCOMPARE(b.sessions, 4);
        QCOMPARE(r["status"].get<std::string>(), std::string("cancelled"));
        QVERIFY(r["recommended_id"].is_null()); // nothing unconfirmed is offered
        QVERIFY(!candidate(r, QStringLiteral("baseline"))["samples"].empty());
        QCOMPARE(checkpoint["status"].get<std::string>(), std::string("cancelled"));
    }

    void storeKeepsAndPrunes()
    {
        for (int i = 0; i < 5; ++i)
            QVERIFY(OptimizerStore::save(Json{{"schema", 1}, {"run_id", "20990101-00000" + std::to_string(i)},
                                              {"identity_key", "k"}, {"status", i == 4 ? "cancelled" : "complete"},
                                              {"model_path", "m.gguf"}}));
        QCOMPARE(OptimizerStore::list(QStringLiteral("m.gguf")).size(), 5);
        QVERIFY(OptimizerStore::resumable(QStringLiteral("k")).has_value());
        QVERIFY(!OptimizerStore::resumable(QStringLiteral("other")).has_value());
        QFile broken(OptimizerStore::directory() + QStringLiteral("/99999999.json"));
        QVERIFY(broken.open(QIODevice::WriteOnly));
        broken.write("{\"schema\":");
        broken.close();
        QCOMPARE(OptimizerStore::list(QStringLiteral("m.gguf")).size(), 5);
        QVERIFY(broken.remove());
        OptimizerStore::prune(2);
        QCOMPARE(OptimizerStore::list().size(), 2);
    }

    void secretsStayOutOfTheRecord()
    {
        Bench b;
        OptimizerRequest rq = request(SearchMode::Quick);
        rq.builds[0].options.baseConfig.extraCliFlags = {QStringLiteral("--api-key"), QStringLiteral("sk-very-secret")};
        OptimizerRunner run(rq, b.hooks());
        const Json r = run.run();
        const QString text = QString::fromStdString(r.dump());
        QVERIFY(!text.contains(QLatin1String("sk-very-secret")));
        QVERIFY(text.contains(QLatin1String("<redacted>")));
        QVERIFY(run.configOf(QStringLiteral("baseline"))->extraCliFlags.contains(QStringLiteral("sk-very-secret")));
        QCOMPARE(redactedArguments({QStringLiteral("--hf-token=abc")}), QStringList{QStringLiteral("--hf-token=<redacted>")});
    }

    void defaultsFileOverridesSingleKeys()
    {
        SearchDefaults d;
        d.apply(Json{{"tolerance", 0.05}, {"max_spread", 99}, {"draft_depths", {1, 4, -3}}, {"quick", {{"finalists", 2}}}});
        QCOMPARE(d.tolerance, 0.05);
        QCOMPARE(d.maxSpread, SearchDefaults{}.maxSpread); // out of range: ignored
        QCOMPARE(d.draftDepths, (QList<long long>{1, 4}));
        QCOMPARE(d.quick.finalists, 2);
    }

    // --- report and reuse -----------------------------------------------------

    void reportIsSafeToShare()
    {
        Bench b;
        b.tps = [](const OptCandidate &c, const LoadProfile &, int) { return 30.0 + 2.0 * Bench::n(c, "threads"); };
        OptimizerRequest rq = request(SearchMode::Quick);
        rq.targetTps = 500.0;
        rq.builds[0].label = QStringLiteral("<b>Build & A");
        auto &o = rq.builds[0].options;
        o.model.name = QStringLiteral("M<script>alert(1)<b>&\"x\"");
        o.model.path = QStringLiteral("C:/Users/someone/private-models/m.gguf");
        o.baseConfig.extraCliFlags = {QStringLiteral("--api-key"), QStringLiteral("sk-very-secret")};
        const Json r = OptimizerRunner(rq, b.hooks()).run();

        const report::OptimizerReport view = report::buildOptimizerReport(r);
        QVERIFY(view.targetMissed); // a missed target stays visible
        QVERIFY(!view.targetLine.isEmpty());
        QVERIFY(!view.overview.rows.isEmpty());
        QCOMPARE(view.charts.isEmpty(), false);

        const QString html = report::optimizerReportHtml(r);
        QVERIFY(html.contains(QLatin1String("M&lt;script&gt;alert(1)&lt;b&gt;&amp;")));
        QVERIFY(html.contains(QLatin1String("&lt;b&gt;Build &amp; A")));
        QVERIFY(!html.contains(QLatin1String("<script"), Qt::CaseInsensitive));
        for (const char *hidden : {"sk-very-secret", "private-models", "someone", "before the next step begins"})
            QVERIFY2(!html.contains(QLatin1String(hidden)), hidden);

        QTemporaryDir out;
        const QString path = out.filePath(QStringLiteral("report.html"));
        QString error;
        QCOMPARE(report::writeOptimizerReport(r, path, {}, &error), path);
        QVERIFY2(error.isEmpty(), qPrintable(error));
        QFile f(path);
        QVERIFY(f.open(QIODevice::ReadOnly));
        QCOMPARE(QString::fromUtf8(f.readAll()), html);
        if (const QString keep = qEnvironmentVariable("AUTOTUNER_KEEP_REPORT"); !keep.isEmpty())
            QFile::copy(path, keep); // to look at the page
    }

    void reportOfAnUnfinishedRun()
    {
        // A cancelled run without any sample must still be shown.
        OptimizerRunner *running = nullptr;
        Bench b;
        b.onSession = [&] { running->cancel(); };
        OptimizerRunner run(request(SearchMode::Quick), b.hooks());
        running = &run;
        const Json r = run.run();
        QCOMPARE(r["status"].get<std::string>(), std::string("cancelled"));
        QCOMPARE(report::optimizerRecommendedId(r), QString());
        const report::OptimizerReport view = report::buildOptimizerReport(r);
        QVERIFY(!view.headline.isEmpty());
        QVERIFY(!report::optimizerReportHtml(r).isEmpty());
        QVERIFY(!report::optimizerReportHtml(Json::object()).isEmpty());
    }

    void relaunchKeepsTheMeasuredCommand()
    {
        Bench b;
        b.devices = {DeviceMemory{QStringLiteral("Test GPU"), 16384, 15000, 0}};
        OptimizerRequest rq = moeRequest(SearchMode::Balanced);
        auto h = b.hooks(kMoeFlags);
        h.prepare = [](const BuildSpec &spec, const TunedConfig &cfg, int port, const QString &alias) {
            return moeLaunch(spec, cfg, port, alias, 1500); // the launch check allows less than requested
        };
        OptimizerRunner run(rq, h);
        const Json r = run.run();
        const QString id = report::optimizerRecommendedId(r);
        QVERIFY(!id.isEmpty());
        const auto config = run.configOf(id);
        QVERIFY(config);

        const TunedConfig fixed = relaunchConfig(*config);
        const TunedConfig restored = relaunchConfigFromJson(Json::parse(fixed.toJson().dump()));
        // Later there may be more room; the confirmed cache size still holds.
        const auto again = moeLaunch(rq.builds[0], restored, 1234, QStringLiteral("x"), 9000);
        const auto measured = effectiveSettings(moeLaunch(rq.builds[0], *config, 1234, QStringLiteral("x"), 1500).command);
        QCOMPARE(effectiveDifferences(measured, effectiveSettings(again.command)), QStringList{});
        QCOMPARE(restored.nCpuMoe, config->nCpuMoe);

        auto changed = measured;
        changed[QStringLiteral("threads")] = QStringLiteral("99");
        const QStringList diff = effectiveDifferences(measured, changed);
        QCOMPARE(diff.size(), 1);
        QVERIFY(diff.front().startsWith(QLatin1String("Threads: ")) && diff.front().endsWith(QLatin1String("99")));
    }

    // --- llama.cpp's own MoE automatic ----------------------------------------

    static MoeFitReport picked(long long cacheMib = 3000)
    {
        MoeFitReport r;
        r.status = MoeFitReport::Status::Applied;
        r.expertsInCpu = true;
        r.cacheMib = cacheMib;
        r.loadMode = QStringLiteral("none");
        r.threads = r.batchThreads = 6;
        r.ubatch = 2048;
        r.coveragePercent = 19;
        return r;
    }

    static OptimizerRunner::Hooks nativeHooks(Bench &b, const QSet<QString> &flags)
    {
        b.devices = {DeviceMemory{QStringLiteral("Test GPU"), 16384, 15000, 0}};
        auto h = b.hooks(flags);
        h.prepare = [](const BuildSpec &spec, const TunedConfig &cfg, int port, const QString &alias) {
            return moeLaunch(spec, cfg, port, alias, 9000);
        };
        return h;
    }

    void nativeAutomaticIsTestedAndRefined()
    {
        Bench b;
        auto h = nativeHooks(b, kMoeFlags + QSet<QString>{QStringLiteral("--moe-cache-fit")});
        // Native is ahead, and other threads than it picked are ahead again.
        b.tps = [](const OptCandidate &c, const LoadProfile &, int) {
            if (!c.effective.contains(QStringLiteral("moe_fit")))
                return 20.0;
            return c.effective.value(QStringLiteral("threads")) == QLatin1String("8") ? 40.0 : 30.0;
        };
        b.touch = [](const OptCandidate &c, SessionResult &s) {
            if (c.effective.contains(QStringLiteral("moe_fit")))
                s.moeFit = picked();
        };
        OptimizerRequest rq = moeRequest(SearchMode::Balanced);
        rq.targetTps = 100.0;
        OptimizerRunner run(rq, h);
        const Json r = run.run();
        QCOMPARE(r["status"].get<std::string>(), std::string("complete"));
        Json native;
        for (const auto &c : r["candidates"])
            if (c["stage"] == "native")
                native = c;
        QVERIFY(native.is_object());
        // Nothing that llama.cpp picks is passed along; model limits are.
        for (const char *key : {"threads", "batch_threads", "batch", "ubatch", "n_cpu_moe", "moe_device_cache", "load_mode"})
            QVERIFY2(eff(native, key).empty(), key);
        QCOMPARE(native["moe_fit"]["moe_device_cache"].get<long long>(), 3000LL);
        QCOMPARE(eff(native, "ctx"), eff(candidate(r, QStringLiteral("baseline")), "ctx"));
        QCOMPARE(eff(native, "cache_k"), eff(candidate(r, QStringLiteral("baseline")), "cache_k"));

        const Json best = recommended(r);
        QCOMPARE(eff(best, "moe_fit"), std::string("on"));
        QCOMPARE(eff(best, "threads"), std::string("8"));
        QVERIFY(eff(best, "ubatch").empty()); // still open
        // The target is missed: the best result stays, with what was observed.
        QCOMPARE(r["target"]["status"].get<std::string>(), std::string("missed"));
        QVERIFY(QString::fromStdString(r["target"]["observed"].dump()).contains(QLatin1String("19% of the experts")));
        const auto report = report::buildOptimizerReport(r, {});
        QVERIFY(std::any_of(report.tables.begin(), report.tables.end(),
                            [](const auto &t) { return t.title == QLatin1String("Chosen by llama.cpp"); }));

        // Saved and started again: the same arguments, still native.
        const TunedConfig again = relaunchConfigFromJson(
            Json::parse(relaunchConfig(*run.configOf(QString::fromStdString(best["id"]))).toJson().dump()));
        QVERIFY(isNativeMoeMode(again.moeCacheMode));
        QMap<QString, QString> confirmed;
        for (auto it = best["effective"].begin(); it != best["effective"].end(); ++it)
            confirmed.insert(QString::fromStdString(it.key()), QString::fromStdString(it.value()));
        QCOMPARE(effectiveDifferences(confirmed, effectiveSettings(moeLaunch(rq.builds[0], again, 1, QStringLiteral("x"), 1).command)),
                 QStringList{});
    }

    void nativeAutomaticNeedsTheOption()
    {
        Bench b;
        const Json r = OptimizerRunner(moeRequest(SearchMode::Quick), nativeHooks(b, kMoeFlags)).run();
        QVERIFY(QString::fromStdString(r.dump()).contains(QLatin1String("does not offer --moe-cache-fit")));
        for (const auto &c : r["candidates"])
            QVERIFY(!c["effective"].contains("moe_fit"));
    }

    void nativeAutomaticKeepsLocks()
    {
        Bench b;
        b.tps = [](const OptCandidate &c, const LoadProfile &, int) {
            return c.effective.contains(QStringLiteral("moe_fit")) ? 60.0 : 20.0;
        };
        OptimizerRequest rq = moeRequest(SearchMode::Balanced);
        rq.locks = {{QStringLiteral("threads"), QStringLiteral("4"), QStringLiteral("Expert settings")},
                    {QStringLiteral("moe_device_cache"), QStringLiteral("2048"), QStringLiteral("Expert settings")}};
        const Json r =
            OptimizerRunner(rq, nativeHooks(b, kMoeFlags + QSet<QString>{QStringLiteral("--moe-cache-fit")})).run();
        const Json best = recommended(r);
        QCOMPARE(eff(best, "moe_fit"), std::string("on"));
        QCOMPARE(eff(best, "threads"), std::string("4"));
        QCOMPARE(eff(best, "moe_device_cache"), std::string("2048"));
    }

    void nativeAutomaticFailureKeepsTheProfile_data()
    {
        QTest::addColumn<QString>("kind");
        QTest::newRow("out of memory") << QStringLiteral("memory");
        QTest::newRow("timeout") << QStringLiteral("timeout");
        QTest::newRow("crash") << QStringLiteral("start");
    }
    void nativeAutomaticFailureKeepsTheProfile()
    {
        QFETCH(QString, kind);
        Bench b;
        b.touch = [kind](const OptCandidate &c, SessionResult &s) {
            if (c.effective.contains(QStringLiteral("moe_fit"))) {
                s.samples.clear();
                s.error = QStringLiteral("failed");
                s.errorKind = kind;
            }
        };
        const Json r = OptimizerRunner(moeRequest(SearchMode::Quick),
                                       nativeHooks(b, kMoeFlags + QSet<QString>{QStringLiteral("--moe-cache-fit")}))
                           .run();
        QCOMPARE(r["status"].get<std::string>(), std::string("complete"));
        const Json best = recommended(r);
        QVERIFY(best.is_object() && !best["effective"].contains("moe_fit"));
    }

    void nativeAutomaticReadsTheServerLog_data()
    {
        QTest::addColumn<QByteArray>("log");
        QTest::addColumn<QString>("status");
        QTest::newRow("values") << QByteArray("0.06.337.390 I common_moe_cache_fit: same as: -cmoe --moe-cache-mib 2910 "
                                              "--moe-cache-cpu-share 0.00 -lm none -t 8 -tb 8 -ub 2048")
                                << QStringLiteral("applied");
        QTest::newRow("damaged") << QByteArray("I common_moe_cache_fit: same as: -cmoe --moe-cache-mib $(calc)")
                                 << QStringLiteral("invalid");
        QTest::newRow("silent") << QByteArray() << QStringLiteral("missing");
    }
    void nativeAutomaticReadsTheServerLog()
    {
        QFETCH(QByteArray, log);
        QFETCH(QString, status);
        qputenv("FAKE_FIT_LOG", log);
        qputenv("FAKE_FIT_TPS", "90");
        OptimizerRequest rq = moeRequest(SearchMode::Quick);
        rq.loads = {load(QStringLiteral("short"), 400, 32)};
        rq.vramReserveMib = 0;
        auto h = processHooks();
        h.runtimeProbe = fakeProbe(kMoeFlags + QSet<QString>{QStringLiteral("--moe-cache-fit")});
        h.prepare = [](const BuildSpec &spec, const TunedConfig &cfg, int port, const QString &alias) {
            return moeLaunch(spec, cfg, port, alias, 9000);
        };
        const Json r = OptimizerRunner(rq, h).run();
        qunsetenv("FAKE_FIT_LOG");
        qunsetenv("FAKE_FIT_TPS");
        bool seen = false;
        for (const auto &c : r["candidates"])
            if (c["stage"] == "native") {
                seen = true;
                QVERIFY2(c.contains("moe_fit"), c.dump().c_str());
                QCOMPARE(QString::fromStdString(c["moe_fit"]["status"]), status);
                QVERIFY(c["state"] != "failed"); // a missing report is no failure
            }
        QVERIFY(seen);
    }

    // --- real processes -------------------------------------------------------

    OptimizerRunner::Hooks processHooks(std::atomic<qint64> *lastPid = nullptr)
    {
        OptimizerRunner::Hooks h;
        h.runtimeProbe = fakeProbe();
        h.buildFingerprint = [](const QString &) { return Json::object(); };
        h.driver = [] { return QString(); };
        h.coreClasses = [] { return QList<int>{}; };
        h.usableCores = [] { return 8; };
        h.memory = [](const hardware::SystemInfo &) {
            MemoryReading r;
            r.ramTotalGb = 64;
            r.ramFreeGb = 40;
            return r;
        };
        h.setPriority = [lastPid](qint64 pid, const QString &p) {
            if (lastPid)
                *lastPid = pid;
            return p;
        };
        return h;
    }

    void realServerRun()
    {
        qputenv("FAKE_TPS_PER_THREAD", "10");
        qputenv("FAKE_OOM_THREADS", "8");
        qputenv("FAKE_DELAY_MS", "20");
        OptimizerRequest rq = request(SearchMode::Quick);
        rq.loads = {load(QStringLiteral("short"), 400, 32)};
        rq.builds[0].options.baseConfig.nParallel = 2;
        rq.builds[0].options.baseConfig.extraCliFlags = {QStringLiteral("--api-key"), QStringLiteral("sk-very-secret")};
        const Json r = OptimizerRunner(rq, processHooks()).run();
        qunsetenv("FAKE_TPS_PER_THREAD");
        qunsetenv("FAKE_OOM_THREADS");
        qunsetenv("FAKE_DELAY_MS");
        QCOMPARE(r["status"].get<std::string>(), std::string("complete"));
        const Json base = candidate(r, QStringLiteral("baseline"));
        QCOMPARE(base["state"].get<std::string>(), std::string("confirmed"));
        QCOMPARE(base["ctx_per_slot"].get<int>(), 4096); // 8192 over two slots, from /props
        QVERIFY(base["ctx_from_server"].get<bool>());
        const Json s = base["stats"][0];
        QCOMPARE(s["generation_tps"].get<double>(), 40.0);
        QVERIFY(s["ttft_s"].is_number());
        QVERIFY(s["ttft_s"].get<double>() >= 0.02 && s["ttft_s"].get<double>() <= s["response_s"].get<double>());
        QVERIFY(s["prompt_tokens"].get<double>() >= 0.97 * 400 && s["prompt_tokens"].get<double>() <= 400);
        bool memory = false;
        for (const auto &c : r["candidates"])
            if (eff(c, "threads") == "8") {
                QCOMPARE(c["error_kind"].get<std::string>(), std::string("memory"));
                memory = true;
            }
        QVERIFY(memory);
        QVERIFY(!QString::fromStdString(r.dump()).contains(QLatin1String("sk-very-secret")));
    }

    void cancelStopsTheServer()
    {
        qputenv("FAKE_DELAY_MS", "60000");
        std::atomic<qint64> pid{0};
        OptimizerRequest rq = request(SearchMode::Quick);
        rq.loads = {load(QStringLiteral("short"), 400, 32)};
        rq.builds[0].options.baseConfig.processPriority = QStringLiteral("normal"); // tells the pid
        OptimizerRunner run(rq, processHooks(&pid));
        std::thread stopper([&] {
            QElapsedTimer t;
            t.start();
            while (pid == 0 && t.elapsed() < 20000)
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            std::this_thread::sleep_for(std::chrono::milliseconds(700));
            run.cancel();
        });
        QElapsedTimer t;
        t.start();
        const Json r = run.run();
        stopper.join();
        qunsetenv("FAKE_DELAY_MS");
        QCOMPARE(r["status"].get<std::string>(), std::string("cancelled"));
        QVERIFY(t.elapsed() < 30000);
        QVERIFY(pid != 0);
#ifdef Q_OS_WIN
        const QString probe = QStringLiteral("tasklist");
        QProcess p;
        p.start(probe, {QStringLiteral("/FI"), QStringLiteral("PID eq %1").arg(pid.load()), QStringLiteral("/NH")});
        QVERIFY(p.waitForFinished(20000));
        QVERIFY(!QString::fromLocal8Bit(p.readAllStandardOutput()).contains(QLatin1String("fake_llama")));
#else
        QVERIFY(!QFile::exists(QStringLiteral("/proc/%1/exe").arg(pid.load())));
#endif
    }

    void refusedPriorityIsAnError()
    {
        auto h = processHooks();
        h.priorities = [] { return QStringList{QStringLiteral("normal"), QStringLiteral("high"), QStringLiteral("realtime")}; };
        h.setPriority = [](qint64, const QString &) { return QStringLiteral("normal"); };
        OptimizerRequest rq = request(SearchMode::Quick);
        rq.loads = {load(QStringLiteral("short"), 200, 16)};
        rq.locks = {{QStringLiteral("threads"), QStringLiteral("4"), QStringLiteral("x")},
                    {QStringLiteral("batch_threads"), QStringLiteral("4"), QStringLiteral("x")},
                    {QStringLiteral("batch"), QStringLiteral("512"), QStringLiteral("x")},
                    {QStringLiteral("ubatch"), QStringLiteral("256"), QStringLiteral("x")}};
        rq.testPriority = true;
        const Json r = OptimizerRunner(rq, h).run();
        int tried = 0;
        for (const auto &c : r["candidates"])
            if (c["stage"] == "priority") {
                ++tried;
                QCOMPARE(eff(c, "priority"), std::string("high")); // never realtime
                QCOMPARE(c["state"].get<std::string>(), std::string("failed"));
                QVERIFY(QString::fromStdString(c["reason"]).contains(QLatin1String("not granted")));
            }
        QCOMPARE(tried, 1);
        QCOMPARE(r["recommended_id"].get<std::string>(), std::string("baseline"));
    }
};

QTEST_GUILESS_MAIN(OptimizerTest)
#include "test_optimizer.moc"
