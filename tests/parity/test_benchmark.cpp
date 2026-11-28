// Parity of tuning::bench (port of model_benchmark.py) against
// golden/benchmark.json: pure functions, complete staged searches with a
// scripted candidate table and a fake clock, and _benchmark_candidate with a
// fake process and a fake _request_json. No binary or socket is used.

#include "tuning/Benchmark.h"

#include <QCoreApplication>
#include <QCryptographicHash>
#include <QFile>
#include <QTest>

#include <cmath>
#include <cstdio>
#include <deque>
#include <limits>

using namespace autotuner;
using namespace autotuner::tuning;
using namespace autotuner::tuning::bench;

namespace {

// {"__float__": "inf"} <-> non-finite doubles (nlohmann cannot read NaN/Infinity)
Json decode(const Json &v)
{
    if (v.is_object()) {
        if (v.size() == 1 && v.contains("__float__")) {
            const std::string s = v["__float__"].get<std::string>();
            if (s == "nan")
                return std::numeric_limits<double>::quiet_NaN();
            return s == "inf" ? std::numeric_limits<double>::infinity() : -std::numeric_limits<double>::infinity();
        }
        Json o = Json::object();
        for (auto it = v.begin(); it != v.end(); ++it)
            o[it.key()] = decode(it.value());
        return o;
    }
    if (v.is_array()) {
        Json a = Json::array();
        for (const auto &x : v)
            a.push_back(decode(x));
        return a;
    }
    return v;
}

Json encode(const Json &v)
{
    if (v.is_number_float() && !std::isfinite(v.get<double>())) {
        const double d = v.get<double>();
        return Json{{"__float__", std::isnan(d) ? "nan" : (d > 0 ? "inf" : "-inf")}};
    }
    if (v.is_object()) {
        Json o = Json::object();
        for (auto it = v.begin(); it != v.end(); ++it)
            o[it.key()] = encode(it.value());
        return o;
    }
    if (v.is_array()) {
        Json a = Json::array();
        for (const auto &x : v)
            a.push_back(encode(x));
        return a;
    }
    return v;
}

const Json &golden()
{
    static Json data = [] {
        QFile f(QStringLiteral(AUTOTUNER_TEST_FIXTURES "/golden/benchmark.json"));
        if (!f.open(QIODevice::ReadOnly))
            qFatal("missing benchmark.json");
        const QByteArray b = f.readAll();
        return Json::parse(b.constData(), b.constData() + b.size());
    }();
    return data;
}

QString qs(const Json &v)
{
    return QString::fromStdString(v.get<std::string>());
}

QStringList strList(const Json &v)
{
    QStringList out;
    if (v.is_array())
        for (const auto &s : v)
            out << QString::fromStdString(py::str(s));
    return out;
}

std::optional<gguf::ModelEntry> entry(const Json &spec)
{
    if (spec.is_null())
        return std::nullopt;
    gguf::ModelEntry m;
    m.name = qs(spec["name"]);
    m.path = m.name + QStringLiteral(".gguf");
    m.group = QStringLiteral(".");
    m.sizeBytes = 1024LL * 1024 * 1024;
    m.metadata = spec["md"];
    return m;
}

profiles::ModelProfile profileOf(const Json &spec)
{
    profiles::ModelProfile p;
    p.displayName = qs(spec["display_name"]);
    p.patterns = strList(spec.value("patterns", Json::array()));
    p.sampling = spec.value("sampling", Json::object());
    p.extraArgs = strList(spec.value("extra_args", Json::array()));
    return p;
}

BenchmarkLimits limitsOf(const Json &j)
{
    BenchmarkLimits l;
    l.maxCandidates = j["max_candidates"].get<int>();
    l.confirmationRuns = j["confirmation_runs"].get<int>();
    l.samplesPerCandidate = j["samples_per_candidate"].get<int>();
    l.startupTimeoutS = j["startup_timeout_s"].get<double>();
    l.requestTimeoutS = j["request_timeout_s"].get<double>();
    l.totalTimeoutS = j["total_timeout_s"].get<double>();
    l.generatedTokens = j["generated_tokens"].get<int>();
    l.minPromptTokens = j["min_prompt_tokens"].get<int>();
    l.maxPromptTokens = j["max_prompt_tokens"].is_null() ? std::nullopt
                                                          : std::optional<long long>(j["max_prompt_tokens"].get<long long>());
    l.promptContextFraction = j["prompt_context_fraction"].get<double>();
    l.maxDraftTokens = j["max_draft_tokens"].get<int>();
    l.minImprovement = j["min_improvement"].get<double>();
    l.maxSampleSpread = j["max_sample_spread"].get<double>();
    l.draftRegressionThreshold = j["draft_regression_threshold"].get<double>();
    l.draftRegressionPatience = j["draft_regression_patience"].get<int>();
    return l;
}

BenchmarkCandidate candOf(const Json &j)
{
    BenchmarkCandidate c;
    c.id = qs(j["id"]);
    c.label = qs(j["label"]);
    c.threads = j["threads"].get<long long>();
    c.batchThreads = j["batch_threads"].get<long long>();
    c.batch = j["batch"].get<long long>();
    c.ubatch = j["ubatch"].get<long long>();
    c.draftNMax = j.value("draft_n_max", 0LL);
    return c;
}

Json candJson(const BenchmarkCandidate &c)
{
    return Json{{"id", c.id.toStdString()},   {"label", c.label.toStdString()}, {"threads", c.threads},
                {"batch_threads", c.batchThreads}, {"batch", c.batch},           {"ubatch", c.ubatch},
                {"draft_n_max", c.draftNMax}};
}

Json candList(const QList<BenchmarkCandidate> &l)
{
    Json a = Json::array();
    for (const auto &c : l)
        a.push_back(candJson(c));
    return a;
}

QList<BenchmarkCandidate> candsOf(const Json &a)
{
    QList<BenchmarkCandidate> out;
    for (const auto &c : a)
        out.append(candOf(c));
    return out;
}

BenchmarkSample sampleOf(const Json &j)
{
    BenchmarkSample s;
    s.promptTps = j["prompt_tps"].get<double>();
    s.generationTps = j["generation_tps"].get<double>();
    s.promptTokens = j["prompt_tokens"].get<long long>();
    s.generatedTokens = j["generated_tokens"].get<long long>();
    s.elapsedS = j["elapsed_s"].get<double>();
    s.draftTokens = j["draft_tokens"].get<long long>();
    s.draftTokensAccepted = j["draft_tokens_accepted"].get<long long>();
    return s;
}

RuntimeProbe fixedProbe()
{
    RuntimeProbe p = RuntimeProbe::native();
    p.buildNumber = [](const QString &b) -> std::optional<int> {
        const Json &rt = golden()["runtimes"];
        if (!rt.contains(b.toStdString()))
            return std::nullopt;
        return rt[b.toStdString()]["build"].get<int>();
    };
    p.supportedFlags = [](const QString &b) -> std::optional<QSet<QString>> {
        const Json &rt = golden()["runtimes"];
        if (!rt.contains(b.toStdString()))
            return std::nullopt;
        QSet<QString> out;
        for (const auto &f : rt[b.toStdString()]["flags"])
            out.insert(qs(f));
        return out;
    };
    p.versionOutput = [](const QString &) { return QString(); };
    p.hasMarkers = [](const QString &, const QStringList &) { return false; };
    p.readMetadata = [](const QString &) { return Json::object(); };
    return p;
}

BenchmarkRunnerOptions runnerOptions(const Json &limits, const Json &cfg, long long physical = 8, long long logical = 16,
                                     const Json &draft = Json(), bool speculative = false, bool tune = false,
                                     const Json &plan = Json::array())
{
    BenchmarkRunnerOptions o;
    o.model = *entry(golden()["model"]);
    o.profile = profileOf(golden()["profile"]);
    o.baseConfig = TunedConfig::fromJson(cfg);
    o.runtimeBinary = QStringLiteral("srv-new");
    o.physicalCores = physical;
    o.logicalCores = logical;
    o.draftModel = entry(draft);
    o.enableSpeculative = speculative;
    o.tuneDraftNMax = tune;
    o.limits = limitsOf(limits);
    o.candidatePlan = candsOf(plan);
    return o;
}

Json baseConfigJson()
{
    // dataclasses.asdict(TunedConfig(**BASE_CFG)) is not stored for pure();
    // every runner there uses the default limits' context only.
    return golden()["searches"][0]["config"];
}

template <typename Fn>
Json capture(Fn fn)
{
    Json r = Json::object();
    try {
        r["out"] = fn();
    } catch (const BenchmarkFailure &e) {
        r["raises"] = Json::array({"BenchmarkFailure", e.what()});
    } catch (const std::invalid_argument &) {
        r["raises"] = Json::array({"ValueError", ""});
    }
    return r;
}

#define EXPECT_JSON(got, want, where)                                                                                   \
    QVERIFY2(encode(got) == (want), (std::string(where) + "\n  expected " + (want).dump() + "\n  got      "             \
                                     + encode(got).dump())                                                              \
                                        .c_str())

// Fake llama-server process mirroring the generator's factory.
class FakeProcess final : public BenchmarkProcess {
public:
    FakeProcess(Json &events, const Json &scenario) : m_events(events)
    {
        for (const auto &l : scenario.value("logs", Json::array({"server ready"})))
            m_logs << qs(l);
        for (const auto &p : scenario.value("polls", Json::array()))
            m_polls.push_back(p);
    }
    void start() override
    {
        m_events.push_back("start");
        m_started = true;
    }
    std::optional<int> exitCode() override
    {
        if (!m_started || m_polls.empty())
            return std::nullopt;
        const Json p = m_polls.front();
        m_polls.pop_front();
        return p.is_null() ? std::nullopt : std::optional<int>(3); // FakeProc.returncode
    }
    QStringList takeLogs() override
    {
        QStringList out = m_logs;
        m_logs.clear();
        return out;
    }
    void stop() override { m_events.push_back("stop"); }

private:
    Json &m_events;
    QStringList m_logs;
    std::deque<Json> m_polls;
    bool m_started = false;
};

QString sha(const std::string &text)
{
    return QString::fromLatin1(
        QCryptographicHash::hash(QByteArray::fromStdString(text), QCryptographicHash::Sha256).toHex());
}

} // namespace

class BenchmarkParityTest : public QObject {
    Q_OBJECT
private slots:
    void initTestCase() { qunsetenv("AUTOTUNER_BENCHMARK_DEADLINE_S"); }
    void candidateGenerators()
    {
        try {
            candidateGeneratorsImpl();
        } catch (const std::exception &e) {
            QFAIL(e.what());
        }
    }
    void timingsPromptsStatistics()
    {
        try {
            timingsPromptsStatisticsImpl();
        } catch (const std::exception &e) {
            QFAIL(e.what());
        }
    }
    void stagedSearches()
    {
        try {
            stagedSearchesImpl();
        } catch (const std::exception &e) {
            QFAIL(e.what());
        }
    }
    void candidateMeasurement()
    {
        try {
            candidateMeasurementImpl();
        } catch (const std::exception &e) {
            QFAIL(e.what());
        }
    }

private:

    void candidateGeneratorsImpl()
    {
        const Json p = decode(golden()["pure"]);
        const auto seeds = candsOf(p["seeds"]);
        for (const auto &c : p["thread_candidates"])
            EXPECT_JSON(candList(threadCandidates(seeds[c["seed"].get<int>()], c["physical"].get<long long>(),
                                                  c["logical"].get<long long>(), c["full_offload"].get<bool>())),
                        c["out"], c.dump());
        for (const auto &c : p["batch_candidates"])
            EXPECT_JSON(candList(batchCandidates(seeds[c["seed"].get<int>()])), c["out"], c.dump());
        for (const auto &c : p["batch_pair"]) {
            const auto [b, u] = batchPair(c["in"][0].get<long long>(), c["in"][1].get<long long>());
            EXPECT_JSON(Json::array({b, u}), c["out"], c.dump());
        }
        for (const auto &c : p["refine"])
            EXPECT_JSON(candList(refineBatchCandidates(seeds[c["best"].get<int>()],
                                                       candsOf(p["tried_sets"][c["tried"].get<int>()]))),
                        c["out"], c.dump());
        for (const auto &c : p["draft_candidates"])
            EXPECT_JSON(candList(draftCandidates(seeds[c["seed"].get<int>()], c["max"].get<long long>(),
                                                 c["min"].get<long long>())),
                        c["out"], c.dump());
        int n = 0;
        for (const auto &c : p["shortlist"]) {
            const Json &record = p["shortlist_records"][c["record"].get<std::string>()];
            const Json got = capture([&] {
                return candList(shortlistCandidatesFromRecord(record, seeds[0], c["maximum"].get<int>(),
                                                              c["max_spread"].get<double>()));
            });
            EXPECT_JSON(got, golden()["pure"]["shortlist"][n]["result"], c["record"].dump() + " " + c["maximum"].dump());
            ++n;
        }
    }

    void timingsPromptsStatisticsImpl()
    {
        const Json p = decode(golden()["pure"]);
        const Json &raw = golden()["pure"];
        for (size_t i = 0; i < p["timings"].size(); ++i) {
            const Json &c = p["timings"][i];
            const Json got = capture([&] {
                return parseTimingPayload(c["payload"], c["elapsed"].get<double>(), c["min_prompt"].get<long long>(),
                                          c["min_gen"].get<long long>())
                    .toJson();
            });
            EXPECT_JSON(got, raw["timings"][i]["result"], c["payload"].dump());
        }
        for (const auto &c : p["fixed_prompt"]) {
            const QString text = fixedPrompt(c["target"].get<long long>(), c["variant"].get<long long>());
            QCOMPARE(sha(text.toStdString()), qs(c["sha256"]));
            QCOMPARE(text.size(), c["len"].get<qsizetype>());
            QCOMPARE(text.left(300), qs(c["head"]));
        }
        for (const auto &c : p["target_prompt_tokens"]) {
            const BenchmarkRunner runner(runnerOptions(p["limit_sets"][c["limits"].get<std::string>()], baseConfigJson()));
            QVERIFY2(runner.targetPromptTokens(c["context"].get<long long>()) == c["out"].get<long long>(), c.dump().c_str());
        }
        for (const auto &c : p["draft_bounds"]) {
            Json limits = p["limit_sets"]["standard"];
            limits["max_draft_tokens"] = c["max_draft_tokens"];
            const Json &draftSpec = p["drafts"][c["draft"].get<std::string>()];
            const BenchmarkRunner runner(
                runnerOptions(limits, baseConfigJson(), 8, 16, draftSpec, c["speculative"].get<bool>(), true));
            const auto [lo, hi] = runner.draftDepthBounds();
            EXPECT_JSON(Json::array({lo, hi}), c["bounds"], c.dump());
            QVERIFY2(runner.sampleSpreadLimit() == c["spread_limit"].get<double>(), c.dump().c_str());
            QVERIFY2(runner.totalRuns() == c["total_runs"].get<int>(), c.dump().c_str());
            if (!draftSpec.is_null()) {
                const auto spec = entry(draftSpec)->drafterSpecType();
                EXPECT_JSON(spec ? Json(spec->toStdString()) : Json(nullptr), c["spec_type"], c.dump());
            }
        }
        for (const auto &c : p["total_runs"]) {
            const BenchmarkRunner runner(runnerOptions(p["limit_sets"][c["limits"].get<std::string>()], baseConfigJson(), 8,
                                                       16, Json(), false, false, c["plan"]));
            QVERIFY2(runner.totalRuns() == c["out"].get<int>(), c.dump().c_str());
        }
        for (const auto &row : p["stats"]) {
            CandidateResult r;
            for (const auto &s : p["sample_sets"][row["set"].get<std::string>()])
                r.samples.append(sampleOf(s));
            const std::string where = row["set"].get<std::string>();
            QVERIFY2(r.valid() == row["valid"].get<bool>(), where.c_str());
            EXPECT_JSON(Json(r.sampleSpread()), encode(row["spread"]), where + " spread");
            QVERIFY(r.draftTokens() == row["draft_tokens"].get<long long>());
            QVERIFY(r.draftTokensAccepted() == row["draft_tokens_accepted"].get<long long>());
            QVERIFY(r.draftAcceptance() == row["draft_acceptance"].get<double>());
            for (qsizetype i = 0; i < r.samples.size(); ++i) {
                const Json &w = row["samples"][size_t(i)];
                EXPECT_JSON(Json(r.samples[i].inferenceS()), encode(w["inference_s"]), where);
                EXPECT_JSON(Json(r.samples[i].overallTps()), encode(w["overall_tps"]), where);
                QVERIFY(r.samples[i].draftAcceptance() == w["draft_acceptance"].get<double>());
            }
            if (!r.samples.isEmpty()) {
                QVERIFY2(r.promptTps() == row["prompt_tps"].get<double>(), where.c_str());
                QVERIFY2(r.generationTps() == row["generation_tps"].get<double>(), where.c_str());
                QVERIFY2(r.overallTps() == row["overall_tps"].get<double>(), where.c_str());
                QVERIFY2(r.inferenceS() == row["inference_s"].get<double>(), where.c_str());
            }
            for (auto it = row["paired"].begin(); it != row["paired"].end(); ++it) {
                const QString key = QString::fromStdString(it.key());
                CandidateResult other;
                for (const auto &s : p["sample_sets"][key.section(QLatin1Char(':'), 0, 0).toStdString()])
                    other.samples.append(sampleOf(s));
                const auto [lo, hi] = r.pairedRatioBounds(other, key.section(QLatin1Char(':'), 1));
                EXPECT_JSON(Json::array({lo, hi}), encode(it.value()), where + " " + it.key());
            }
        }
        // BenchmarkCandidate.apply and baseline_candidate on TunedConfig
        const Json cfg = baseConfigJson();
        TunedConfig four = TunedConfig::fromJson(cfg);
        four.nParallel = 4;
        BenchmarkCandidate odd;
        odd.threads = 0;
        odd.batchThreads = -2;
        odd.batch = 0;
        odd.ubatch = 900;
        odd.draftNMax = -1;
        BenchmarkCandidate wide;
        wide.threads = 12;
        wide.batchThreads = 24;
        wide.batch = 1024;
        wide.ubatch = 4096;
        wide.draftNMax = 5;
        int i = 0;
        for (const auto &[c, base] : {std::pair{odd, four}, std::pair{wide, TunedConfig::fromJson(cfg)}}) {
            const TunedConfig a = c.apply(base);
            const Json &w = p["apply"][size_t(i++)];
            const Json got{{"threads", a.threads},         {"batch_threads", a.batchThreads}, {"batch", a.batch},
                           {"ubatch", a.ubatch},           {"draft_n_max", a.draftNMax},      {"n_parallel", a.nParallel},
                           {"n_parallel_forced", a.nParallelForced}, {"ctx", a.ctx}};
            EXPECT_JSON(got, w, "apply");
        }
        auto with = [&cfg](std::initializer_list<std::pair<const char *, Json>> kv) {
            Json j = cfg;
            for (const auto &[k, v] : kv)
                j[k] = v;
            return TunedConfig::fromJson(j);
        };
        EXPECT_JSON(candJson(baselineCandidate(with({{"threads", 0}, {"batch", 0}, {"ubatch", 0}, {"draft_n_max", nullptr}}))),
                    p["baseline_candidate"][0], "baseline 0");
        EXPECT_JSON(candJson(baselineCandidate(with({{"ubatch", 9000}, {"draft_n_max", 4}}))), p["baseline_candidate"][1],
                    "baseline 1");
        EXPECT_JSON(candJson(baselineCandidate(with({{"draft_n_max", 4}}), -3)), p["baseline_candidate"][2], "baseline 2");
        EXPECT_JSON(candJson(baselineCandidate(with({}), 7)), p["baseline_candidate"][3], "baseline 3");
    }

    void stagedSearchesImpl()
    {
        for (const auto &rowEnc : golden()["searches"]) {
            const Json row = decode(rowEnc);
            const Json &sc = row["scenario"];
            const std::string name = row["name"].get<std::string>();
            double clock = 1000.0;
            Json calls = Json::array();
            QHash<QString, int> counts;
            BenchmarkRunner::Hooks hooks;
            hooks.monotonic = [&clock] { return clock; };
            hooks.buildNumber = [](const QString &) { return std::optional<int>(11700); };
            hooks.benchmarkCandidate = [&](const BenchmarkCandidate &c) {
                const int n = ++counts[c.id];
                calls.push_back(c.id.toStdString());
                clock += 100.0;
                const std::string key = c.id.toStdString() + "#" + std::to_string(n);
                if (!row["table"].contains(key))
                    throw std::runtime_error("unexpected candidate " + key);
                const Json &t = row["table"][key];
                if (t.contains("error"))
                    throw BenchmarkFailure(t["error"].get<std::string>());
                CandidateResult r;
                r.candidate = c;
                for (const auto &s : t["samples"])
                    r.samples.append(sampleOf(s));
                r.logTail = strList(t["log_tail"]);
                return r;
            };
            BenchmarkRunner runner(runnerOptions(row["limits"], row["config"], sc["physical"].get<long long>(),
                                                 sc["logical"].get<long long>(), Json(), sc.value("speculative", false),
                                                 sc.value("tune", false), row["plan"]),
                                   hooks);
            QVERIFY2(runner.totalRuns() == row["total_runs"].get<int>(), name.c_str());
            Json progress = Json::array();
            runner.setProgress([&progress](int done, int total, const QString &m) {
                progress.push_back(Json::array({done, total, m.toStdString()}));
            });
            Json got = Json::object();
            try {
                const BenchmarkResult result = runner.run();
                Json record = result.toRecord(QStringLiteral("M.gguf"), 1, 2);
                record.erase("saved_at");
                got["record"] = record;
                got["budget_exhausted"] = result.budgetExhausted;
            } catch (const BenchmarkFailure &e) {
                got["raises"] = e.what();
            }
            EXPECT_JSON(calls, rowEnc["calls"], name + " calls");
            if (rowEnc.contains("record")) {
                QVERIFY2(got.contains("record"), (name + " raised " + got.dump()).c_str());
                EXPECT_JSON(got["record"], rowEnc["record"], name + " record");
                QVERIFY(got["budget_exhausted"] == rowEnc["budget_exhausted"]);
            } else {
                EXPECT_JSON(got.value("raises", Json()), rowEnc["raises"], name + " raises");
            }
            EXPECT_JSON(progress, rowEnc["progress"], name + " progress");
        }
    }

    void candidateMeasurementImpl()
    {
        for (const auto &rowEnc : golden()["candidates"]) {
            const Json row = decode(rowEnc);
            const Json &sc = row["scenario"];
            const std::string name = row["name"].get<std::string>();
            double clock = 50.0;
            int nextPort = 40001;
            Json events = Json::array();
            Json calls = Json::array();
            Json health = sc["health"];
            int served = 0;
            BenchmarkRunner::Hooks hooks;
            hooks.monotonic = [&clock] {
                clock += 0.5;
                return clock;
            };
            hooks.freePort = [&nextPort] { return nextPort++; };
            hooks.pid = [] { return qint64(4242); };
            hooks.buildNumber = [](const QString &) { return std::optional<int>(11700); };
            hooks.runtimeProbe = fixedProbe();
            hooks.processFactory = [&](const QStringList &cmd, const QList<std::pair<QString, QString>> &env) {
                Json e = Json::object();
                Json c = Json::array();
                for (const QString &a : cmd)
                    c.push_back(a.toStdString());
                e["cmd"] = c;
                Json envJson = Json::object();
                for (const auto &[k, v] : env)
                    envJson[k.toStdString()] = v.toStdString();
                e["env"] = envJson;
                events.push_back(e);
                return std::unique_ptr<BenchmarkProcess>(new FakeProcess(events, sc));
            };
            hooks.request = [&](int port, const QString &method, const QString &path, const Json *payload, double timeout,
                                const QList<int> &accept) -> std::pair<int, Json> {
                Json call = Json::object();
                call["port"] = port;
                call["method"] = method.toStdString();
                call["path"] = path.toStdString();
                call["timeout"] = timeout > 0 ? Json(timeout) : Json(nullptr);
                Json acc = Json::array();
                for (int a : accept)
                    acc.push_back(a);
                call["accept"] = acc;
                if (payload != nullptr) {
                    Json shown = *payload;
                    for (const char *key : {"prompt", "content"})
                        if (shown.contains(key)) {
                            const std::string text = shown[key].get<std::string>();
                            shown[key] = Json{{"sha256", sha(text).toStdString()}, {"len", text.size()}};
                        }
                    call["payload"] = shown;
                }
                calls.push_back(call);
                if (path == QLatin1String("/health")) {
                    const int status = health[0].get<int>();
                    if (health.size() > 1)
                        health.erase(health.begin());
                    return {status, Json::object()};
                }
                if (path == QLatin1String("/v1/models")) {
                    const std::string alias = sc.contains("alias") ? sc["alias"].get<std::string>()
                                                                   : "autotuner-bench-4242-" + std::to_string(port);
                    return {200, Json{{"data", Json::array({Json{{"id", alias}}, Json{{"id", ""}}, "x"})}}};
                }
                if (path == QLatin1String("/tokenize")) {
                    if (sc.value("tokenize_fails", false))
                        throw BenchmarkFailure("HTTP 404 from /tokenize: not found");
                    const size_t count = std::max<size_t>(1, (*payload)["content"].get<std::string>().size() / 4);
                    Json tokens = Json::array();
                    for (size_t i = 0; i < count; ++i)
                        tokens.push_back(i);
                    return {200, Json{{"tokens", tokens}}};
                }
                if ((*payload)["n_predict"] == 8)
                    return {200, Json{{"content", "warm"}}};
                if (sc.contains("completion_error"))
                    throw BenchmarkFailure(sc["completion_error"].get<std::string>());
                const Json rate = sc["rates"][size_t(std::min<int>(served, int(sc["rates"].size()) - 1))];
                ++served;
                if (rate.is_null())
                    return {200, Json{{"content", "x"}}};
                Json timings = Json::object();
                timings["prompt_n"] = std::max<size_t>(1, (*payload)["prompt"].get<std::string>().size() / 4);
                timings["predicted_n"] = (*payload)["n_predict"];
                timings["prompt_per_second"] = rate[0];
                timings["predicted_per_second"] = rate[1];
                if (rate.size() > 2) {
                    timings["draft_n"] = rate[2];
                    timings["draft_n_accepted"] = rate[3];
                }
                return {200, Json{{"timings", timings}}};
            };
            Json cfg = row["config"];
            BenchmarkRunner runner(runnerOptions(row["limits"], cfg, 8, 16, Json(), sc.value("speculative", false)),
                                   hooks);
            Json progress = Json::array();
            runner.setProgress([&progress](int done, int total, const QString &m) {
                progress.push_back(Json::array({done, total, m.toStdString()}));
            });
            Json got = Json::object();
            try {
                const CandidateResult r = runner.runCandidate(candOf(row["candidate"]));
                Json samples = Json::array();
                for (const auto &s : r.samples)
                    samples.push_back(s.toJson());
                got["result"] = Json{{"samples", samples}, {"error", r.error.toStdString()}, {"log_tail", Json::array()}};
                for (const QString &l : r.logTail)
                    got["result"]["log_tail"].push_back(l.toStdString());
            } catch (const BenchmarkFailure &e) {
                got["raises"] = e.what();
            }
            if (rowEnc.contains("result"))
                EXPECT_JSON(got.value("result", Json()), rowEnc["result"], name + " result");
            else
                EXPECT_JSON(got.value("raises", Json()), rowEnc["raises"], name + " raises");
            EXPECT_JSON(events, rowEnc["events"], name + " events");
            EXPECT_JSON(calls, rowEnc["calls"], name + " calls");
            EXPECT_JSON(progress, rowEnc["progress"], name + " progress");
        }
    }
};

QTEST_GUILESS_MAIN(BenchmarkParityTest)
#include "test_benchmark.moc"
