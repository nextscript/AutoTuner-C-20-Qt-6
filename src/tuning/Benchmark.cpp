#include "tuning/Benchmark.h"

#include "llama/LlamaRuntime.h"
#include "tuning/KvCacheTypes.h"
#include "tuning/MoeDiskCache.h"

#include "llama/ServerProcess.h"
#include "tuning/CommandAdapt.h"
#include "tuning/CommandBuilder.h"
#include "tuning/Placement.h" // pyRound, pyFixed

#include <QCoreApplication>
#include <QDateTime>
#include <QElapsedTimer>
#include <QHostAddress>
#include <QMetaObject>
#include <QTcpServer>
#include <QTcpSocket>
#include <QThread>

#ifdef Q_OS_WIN
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <winsock2.h>
#  include <ws2tcpip.h>
#else
#  include <arpa/inet.h>
#  include <cerrno>
#  include <fcntl.h>
#  include <netdb.h>
#  include <netinet/in.h>
#  include <poll.h>
#  include <sys/socket.h>
#  include <unistd.h>
#endif

#include <system_error>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <limits>
#include <thread>

namespace autotuner::tuning::bench {

namespace {

constexpr long long kMinBatch = 128;
constexpr long long kMaxBatch = 8192;

QString q(const std::string &s)
{
    return QString::fromStdString(s);
}

double median(std::vector<double> values)
{
    // statistics.median: mean of the two middle values for an even count.
    std::sort(values.begin(), values.end());
    const size_t n = values.size();
    if (n == 0)
        throw std::runtime_error("no median for empty data");
    if (n % 2 == 1)
        return values[n / 2];
    return (values[n / 2 - 1] + values[n / 2]) / 2.0;
}

std::optional<double> pyFloat(const Json &v)
{
    return py::toFloat(v);
}

// str.rstrip()
QString rstrip(const QString &s)
{
    qsizetype end = s.size();
    while (end > 0 && s.at(end - 1).isSpace())
        --end;
    return s.left(end);
}

double steadySeconds()
{
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

} // namespace

// =============================================================================
// Data types

TunedConfig BenchmarkCandidate::apply(const TunedConfig &base) const
{
    TunedConfig cfg = base;
    cfg.threads = std::max<long long>(1, threads);
    cfg.batchThreads = std::max<long long>(1, batchThreads);
    cfg.batch = std::max<long long>(1, batch);
    cfg.ubatch = std::max<long long>(1, std::min(ubatch, cfg.batch));
    cfg.draftNMax = std::max<long long>(0, draftNMax);
    // One slot keeps every candidate a single-user comparison; all memory and
    // quality choices from compute_config stay fixed.
    cfg.nParallel = 1;
    cfg.nParallelForced = true;
    return cfg;
}

Json BenchmarkCandidate::settings() const
{
    Json s = Json::object();
    s["threads"] = threads;
    s["batch_threads"] = batchThreads;
    s["batch"] = batch;
    s["ubatch"] = ubatch;
    s["draft_n_max"] = draftNMax;
    return s;
}

double BenchmarkSample::inferenceS() const
{
    return (double(promptTokens) / promptTps) + (double(generatedTokens) / generationTps);
}

double BenchmarkSample::overallTps() const
{
    const double elapsed = inferenceS();
    if (elapsed <= 0)
        return 0.0;
    return double(promptTokens + generatedTokens) / elapsed;
}

double BenchmarkSample::draftAcceptance() const
{
    if (draftTokens <= 0)
        return 0.0;
    return std::max(0.0, std::min(1.0, double(draftTokensAccepted) / double(draftTokens)));
}

Json BenchmarkSample::toJson() const
{
    Json j = Json::object();
    j["prompt_tps"] = promptTps;
    j["generation_tps"] = generationTps;
    j["prompt_tokens"] = promptTokens;
    j["generated_tokens"] = generatedTokens;
    j["elapsed_s"] = elapsedS;
    j["draft_tokens"] = draftTokens;
    j["draft_tokens_accepted"] = draftTokensAccepted;
    return j;
}

double CandidateResult::promptTps() const
{
    std::vector<double> v;
    for (const auto &s : samples)
        v.push_back(s.promptTps);
    return median(v);
}

double CandidateResult::generationTps() const
{
    std::vector<double> v;
    for (const auto &s : samples)
        v.push_back(s.generationTps);
    return median(v);
}

double CandidateResult::overallTps() const
{
    std::vector<double> v;
    for (const auto &s : samples)
        v.push_back(s.overallTps());
    return median(v);
}

double CandidateResult::inferenceS() const
{
    std::vector<double> v;
    for (const auto &s : samples)
        v.push_back(s.inferenceS());
    return median(v);
}

long long CandidateResult::draftTokens() const
{
    long long t = 0;
    for (const auto &s : samples)
        t += std::max<long long>(0, s.draftTokens);
    return t;
}

long long CandidateResult::draftTokensAccepted() const
{
    long long t = 0;
    for (const auto &s : samples)
        t += std::max<long long>(0, s.draftTokensAccepted);
    return t;
}

double CandidateResult::draftAcceptance() const
{
    const long long drafted = draftTokens();
    if (drafted <= 0)
        return 0.0;
    return std::max(0.0, std::min(1.0, double(draftTokensAccepted()) / double(drafted)));
}

double CandidateResult::sampleSpread() const
{
    const double inf = std::numeric_limits<double>::infinity();
    double worst = -inf;
    for (int metric = 0; metric < 2; ++metric) {
        std::vector<double> values;
        for (const auto &s : samples)
            values.push_back(metric == 0 ? s.promptTps : s.generationTps);
        if (values.empty())
            return inf;
        const double mx = *std::max_element(values.begin(), values.end());
        const double mn = *std::min_element(values.begin(), values.end());
        if (mx <= 0)
            return inf;
        worst = std::max(worst, (mx - mn) / mx);
    }
    return worst;
}

std::pair<double, double> CandidateResult::pairedRatioBounds(const CandidateResult &baseline, const QString &metric) const
{
    const double inf = std::numeric_limits<double>::infinity();
    const qsizetype count = std::min(samples.size(), baseline.samples.size());
    if (count <= 0)
        return {0.0, inf};
    auto value = [&metric](const BenchmarkSample &s) {
        if (metric == QLatin1String("generation"))
            return s.generationTps;
        if (metric == QLatin1String("prompt"))
            return s.promptTps;
        return s.overallTps();
    };
    std::vector<double> ratios;
    for (qsizetype i = 0; i < count; ++i) {
        const double b = value(baseline.samples[i]);
        const double v = value(samples[i]);
        if (b <= 0 || v <= 0)
            continue;
        ratios.push_back(v / b);
    }
    if (ratios.empty())
        return {0.0, inf};
    return {*std::min_element(ratios.begin(), ratios.end()), *std::max_element(ratios.begin(), ratios.end())};
}

const CandidateResult &BenchmarkResult::byId(const QString &candidateId) const
{
    for (const auto &r : candidates)
        if (r.candidate.id == candidateId)
            return r;
    throw std::out_of_range(candidateId.toStdString());
}

double BenchmarkResult::score(const CandidateResult &result) const
{
    const CandidateResult &base = baseline();
    if (!result.valid() || !base.valid() || base.overallTps() <= 0)
        return 0.0;
    return result.overallTps() / base.overallTps();
}

double BenchmarkResult::conservativeScore(const CandidateResult &result) const
{
    if (!result.valid() || !baseline().valid())
        return 0.0;
    return result.pairedRatioBounds(baseline(), QStringLiteral("overall")).first;
}

Json BenchmarkResult::toRecord(const QString &modelPath, long long modelSize, long long modelMtimeNs,
                               const QString &savedAt) const
{
    auto opt = [](bool valid, const Json &v) { return valid ? v : Json(nullptr); };
    Json r = Json::object();
    r["schema"] = kBenchmarkRecordSchema;
    r["search_schema"] = kBenchmarkSearchSchema;
    r["saved_at"] = (savedAt.isEmpty()
                         ? QDateTime::currentDateTimeUtc().toString(QStringLiteral("yyyy-MM-ddTHH:mm:ss")) + QStringLiteral("+00:00")
                         : savedAt)
                        .toStdString();
    r["model_path"] = modelPath.toStdString();
    r["model_size"] = modelSize;
    r["model_mtime_ns"] = modelMtimeNs;
    r["desired_context"] = desiredContext;
    r["runtime_binary"] = runtimeBinary.toStdString();
    r["runtime_build"] = runtimeBuild ? Json(*runtimeBuild) : Json(nullptr);
    r["elapsed_s"] = pyRound(elapsedS, 3);
    r["winner_id"] = winnerId.toStdString();
    r["reason"] = reason.toStdString();
    r["winner_score"] = pyRound(score(winner()), 6);
    r["winner_conservative_score"] = pyRound(conservativeScore(winner()), 6);
    r["winner_settings"] = winner().candidate.settings();
    r["baseline_settings"] = baseline().candidate.settings();
    Json list = Json::array();
    for (const auto &item : candidates) {
        const bool v = item.valid();
        Json c = Json::object();
        c["id"] = item.candidate.id.toStdString();
        c["label"] = item.candidate.label.toStdString();
        c["settings"] = item.candidate.settings();
        c["prompt_tps"] = opt(v, v ? Json(pyRound(item.promptTps(), 4)) : Json());
        c["generation_tps"] = opt(v, v ? Json(pyRound(item.generationTps(), 4)) : Json());
        c["overall_tps"] = opt(v, v ? Json(pyRound(item.overallTps(), 4)) : Json());
        c["inference_s"] = opt(v, v ? Json(pyRound(item.inferenceS(), 4)) : Json());
        c["draft_tokens"] = opt(v, Json(item.draftTokens()));
        c["draft_tokens_accepted"] = opt(v, Json(item.draftTokensAccepted()));
        c["draft_acceptance"] = opt(v, v ? Json(pyRound(item.draftAcceptance(), 6)) : Json());
        c["score"] = opt(v, v ? Json(pyRound(score(item), 6)) : Json());
        Json samplesJson = Json::array();
        for (const auto &s : item.samples)
            samplesJson.push_back(s.toJson());
        c["samples"] = samplesJson;
        c["confirmations"] = item.confirmations;
        c["error"] = item.error.toStdString();
        c["confirmation_error"] = item.confirmationError.toStdString();
        Json tail = Json::array();
        for (const QString &line : item.logTail.mid(std::max<qsizetype>(0, item.logTail.size() - 20)))
            tail.push_back(line.toStdString());
        c["log_tail"] = tail;
        if (!item.runtimeNotes.isEmpty()) { // native-only, absent from the Python record
            Json notes = Json::array();
            for (const QString &line : item.runtimeNotes)
                notes.push_back(line.toStdString());
            c["runtime_notes"] = notes;
        }
        list.push_back(c);
    }
    r["candidates"] = list;
    return r;
}

// =============================================================================
// Candidate generation

BenchmarkCandidate baselineCandidate(const TunedConfig &cfg, std::optional<long long> effectiveDraftNMax)
{
    BenchmarkCandidate c;
    c.id = QStringLiteral("baseline");
    c.label = QStringLiteral("Auto baseline");
    c.threads = std::max<long long>(1, cfg.threads);
    c.batchThreads = std::max<long long>(1, cfg.batchThreads);
    c.batch = std::max<long long>(1, cfg.batch);
    c.ubatch = std::max<long long>(1, std::min(cfg.ubatch, cfg.batch));
    c.draftNMax = effectiveDraftNMax ? std::max<long long>(0, *effectiveDraftNMax) : std::max<long long>(0, cfg.draftNMax);
    return c;
}

QList<BenchmarkCandidate> threadCandidates(const BenchmarkCandidate &seed, long long physicalCores, long long logicalCores,
                                           bool fullOffload)
{
    const long long physical = std::max<long long>(1, physicalCores ? physicalCores : seed.threads);
    const long long logical = std::max(physical, logicalCores ? logicalCores : physical);
    QList<std::pair<long long, long long>> probes{
        {physical, std::min(logical, physical)},
        {std::max<long long>(1, physical / 2), std::max<long long>(1, physical / 2)},
        {logical, logical},
    };
    if (logical > physical)
        probes.append({physical, logical});
    if (fullOffload && physical > 6) {
        const long long low = std::max<long long>(2, std::min<long long>(physical, 6));
        probes.append({low, low});
    }
    QList<BenchmarkCandidate> out;
    std::set<CandidateKey> seen{seed.key()};
    for (const auto &[threads, batchThreads] : probes) {
        BenchmarkCandidate item;
        item.id = QStringLiteral("threads-%1-%2").arg(threads).arg(batchThreads);
        item.label = QStringLiteral("Threads %1 / batch threads %2").arg(threads).arg(batchThreads);
        item.threads = threads;
        item.batchThreads = batchThreads;
        item.batch = seed.batch;
        item.ubatch = seed.ubatch;
        item.draftNMax = seed.draftNMax;
        if (seen.insert(item.key()).second)
            out.append(item);
    }
    return out;
}

std::pair<long long, long long> batchPair(long long batch, long long ubatch)
{
    batch = std::max(kMinBatch, std::min(kMaxBatch, batch));
    ubatch = std::max(kMinBatch / 2, std::min(batch, ubatch));
    return {batch, ubatch};
}

namespace {

// Python floor division for the (non-negative here) halvings.
long long floorDiv(long long a, long long b)
{
    long long q = a / b;
    if ((a % b != 0) && ((a < 0) != (b < 0)))
        --q;
    return q;
}

BenchmarkCandidate makeBatchCandidate(const BenchmarkCandidate &seed, long long batchIn, long long ubatchIn)
{
    const auto [batch, ubatch] = batchPair(batchIn, ubatchIn);
    BenchmarkCandidate c;
    c.id = QStringLiteral("batch-%1-%2-t%3").arg(batch).arg(ubatch).arg(seed.threads);
    c.label = QStringLiteral("Batch %1 / ubatch %2").arg(batch).arg(ubatch);
    c.threads = seed.threads;
    c.batchThreads = seed.batchThreads;
    c.batch = batch;
    c.ubatch = ubatch;
    c.draftNMax = seed.draftNMax;
    return c;
}

} // namespace

QList<BenchmarkCandidate> batchCandidates(const BenchmarkCandidate &seed)
{
    const QList<std::pair<long long, long long>> anchors{{512, 256}, {1024, 512}, {1024, 1024}, {2048, 512}, {2048, 1024}};
    const QList<std::pair<long long, long long>> neighbourhood{
        batchPair(floorDiv(seed.batch, 2), floorDiv(seed.ubatch, 2)),
        batchPair(seed.batch, floorDiv(seed.ubatch, 2)),
        batchPair(seed.batch, seed.ubatch * 2),
        batchPair(seed.batch * 2, seed.ubatch),
        batchPair(seed.batch * 2, seed.ubatch * 2),
        batchPair(2048, 2048),
        batchPair(4096, 1024),
        batchPair(4096, 2048),
    };
    QList<BenchmarkCandidate> out;
    std::set<CandidateKey> seen{seed.key()};
    for (const auto &list : {anchors, neighbourhood})
        for (const auto &[batch, ubatch] : list) {
            const BenchmarkCandidate item = makeBatchCandidate(seed, batch, ubatch);
            if (seen.insert(item.key()).second)
                out.append(item);
        }
    return out;
}

QList<BenchmarkCandidate> refineBatchCandidates(const BenchmarkCandidate &best, const QList<BenchmarkCandidate> &tried)
{
    std::set<std::pair<long long, long long>> seen;
    for (const auto &item : tried)
        seen.insert({item.batch, item.ubatch});
    seen.insert({best.batch, best.ubatch});
    const QList<std::pair<long long, long long>> proposals{
        batchPair(best.batch, best.ubatch * 2),
        batchPair(best.batch * 2, best.ubatch * 2),
        batchPair(best.batch * 2, best.ubatch),
        batchPair(best.batch, floorDiv(best.ubatch, 2)),
    };
    QList<BenchmarkCandidate> out;
    for (const auto &p : proposals) {
        if (!seen.insert(p).second)
            continue;
        out.append(makeBatchCandidate(best, p.first, p.second));
    }
    return out;
}

QList<BenchmarkCandidate> draftCandidates(const BenchmarkCandidate &seed, long long maximum, long long minimum)
{
    const long long lower = std::max<long long>(1, minimum);
    const long long upper = std::max(lower, maximum);
    QList<BenchmarkCandidate> out;
    std::set<CandidateKey> seen{seed.key()};
    for (long long n = lower; n <= upper; ++n) {
        BenchmarkCandidate item;
        item.id = QStringLiteral("draft-%1-t%2-b%3-%4").arg(n).arg(seed.threads).arg(seed.batch).arg(seed.ubatch);
        item.label = QStringLiteral("MTP/draft n-max %1").arg(n);
        item.threads = seed.threads;
        item.batchThreads = seed.batchThreads;
        item.batch = seed.batch;
        item.ubatch = seed.ubatch;
        item.draftNMax = n;
        if (seen.insert(item.key()).second)
            out.append(item);
    }
    return out;
}

QList<BenchmarkCandidate> shortlistCandidatesFromRecord(const Json &record, const BenchmarkCandidate &seed, int maximum,
                                                        double maxSpread)
{
    const double inf = std::numeric_limits<double>::infinity();
    const Json *rawCandidates = record.is_object() ? py::get(record, "candidates") : nullptr;
    if (rawCandidates == nullptr || !rawCandidates->is_array())
        return {};
    std::vector<std::pair<double, const Json *>> stable;
    for (const auto &raw : *rawCandidates) {
        if (!raw.is_object())
            continue;
        if (const Json *err = py::get(raw, "error"); err != nullptr && py::truthy(*err))
            continue;
        const Json *settings = py::get(raw, "settings");
        const Json *samples = py::get(raw, "samples");
        if (settings == nullptr || !settings->is_object() || samples == nullptr || !samples->is_array())
            continue;
        std::vector<const Json *> validSamples;
        for (const auto &s : *samples)
            if (s.is_object())
                validSamples.push_back(&s);
        if (validSamples.size() < 2)
            continue;
        double worst = -inf;
        bool any = false;
        for (const char *field : {"prompt_tps", "generation_tps"}) {
            std::vector<double> values;
            for (const Json *s : validSamples) {
                const Json *v = py::get(*s, field);
                double value = 0.0;
                if (v != nullptr && py::truthy(*v))
                    value = pyFloat(*v).value_or(0.0);
                if (value > 0.0 && std::isfinite(value))
                    values.push_back(value);
            }
            double spread = inf;
            if (values.size() >= 2) {
                const double mx = *std::max_element(values.begin(), values.end());
                const double mn = *std::min_element(values.begin(), values.end());
                spread = mx <= 0.0 ? inf : (mx - mn) / mx;
            }
            worst = any ? std::max(worst, spread) : spread;
            any = true;
        }
        if (worst > maxSpread)
            continue;
        const Json *o = py::get(raw, "overall_tps");
        const double score = (o != nullptr && py::truthy(*o)) ? pyFloat(*o).value_or(0.0) : 0.0;
        if (score > 0.0 && std::isfinite(score))
            stable.push_back({score, &raw});
    }
    if (stable.size() < 3)
        return {};
    auto idOf = [](const Json &raw) { return q(py::str(raw.value("id", Json("")))); };
    std::stable_sort(stable.begin(), stable.end(), [&](const auto &a, const auto &b) {
        if (a.first != b.first)
            return a.first > b.first;
        return idOf(*a.second) < idOf(*b.second);
    });

    std::vector<const Json *> chosen;
    for (const auto &[score, raw] : stable)
        if (idOf(*raw) == QLatin1String("baseline")) {
            chosen.push_back(raw);
            break;
        }
    for (size_t i = 0; i < std::min<size_t>(3, stable.size()); ++i)
        chosen.push_back(stable[i].second);

    // int(x.get(k, d) or d) with Python's int() -> nullopt where it raises.
    auto intOr = [](const Json &obj, const char *key, long long dflt) -> std::optional<long long> {
        const Json *v = obj.is_object() ? py::get(obj, key) : nullptr;
        if (v == nullptr || !py::truthy(*v))
            return dflt;
        return py::toInt(*v);
    };
    auto settingsOf = [](const Json &raw) {
        const Json *s = py::get(raw, "settings");
        return (s != nullptr && py::truthy(*s)) ? *s : Json::object();
    };
    const Json best = settingsOf(*stable[0].second);
    // These conversions raise in Python on garbage; the caller treats a raise
    // like an unusable record.
    const auto bestThreads = intOr(best, "threads", seed.threads);
    const auto bestBatch = intOr(best, "batch", seed.batch);
    const auto bestUbatch = intOr(best, "ubatch", seed.ubatch);
    if (!bestThreads || !bestBatch || !bestUbatch)
        throw std::invalid_argument("invalid shortlist settings");
    // int(settings.get(k, default)) - no "or" here.
    auto plainInt = [](const Json &obj, const char *key, long long dflt) -> long long {
        const Json *v = py::get(obj, key);
        if (v == nullptr)
            return dflt;
        const auto i = py::toInt(*v);
        if (!i)
            throw std::invalid_argument("invalid shortlist settings");
        return *i;
    };
    const Json *differentThread = nullptr;
    for (const auto &[score, raw] : stable)
        if (plainInt(settingsOf(*raw), "threads", *bestThreads) != *bestThreads) {
            differentThread = raw;
            break;
        }
    const Json *differentBatch = nullptr;
    for (const auto &[score, raw] : stable) {
        const Json s = settingsOf(*raw);
        if (std::pair{plainInt(s, "batch", *bestBatch), plainInt(s, "ubatch", *bestUbatch)}
            != std::pair{*bestBatch, *bestUbatch}) {
            differentBatch = raw;
            break;
        }
    }
    if (differentThread)
        chosen.push_back(differentThread);
    if (differentBatch)
        chosen.push_back(differentBatch);

    QList<BenchmarkCandidate> out;
    std::set<CandidateKey> seen;
    for (const Json *raw : chosen) {
        const Json settings = settingsOf(*raw);
        auto field = [&settings](const char *key, long long dflt) -> std::optional<long long> {
            const Json *v = py::get(settings, key);
            if (v == nullptr)
                return dflt;
            return py::toInt(*v);
        };
        const auto threads = field("threads", seed.threads);
        const auto batchThreads = field("batch_threads", seed.batchThreads);
        const auto batch = field("batch", seed.batch);
        const auto ubatch = field("ubatch", seed.ubatch);
        const auto draft = field("draft_n_max", seed.draftNMax);
        if (!threads || !batchThreads || !batch || !ubatch || !draft)
            continue; // (TypeError, ValueError) -> continue
        const QString rawId = q(py::str(raw->value("id", Json("candidate"))));
        const Json *label = py::get(*raw, "label");
        const QString labelText = label != nullptr ? q(py::str(*label)) : q(py::str(raw->value("id", Json("candidate"))));
        BenchmarkCandidate c;
        c.id = QStringLiteral("shortlist-") + rawId;
        c.label = QStringLiteral("Short-pass finalist: ") + labelText;
        c.threads = std::max<long long>(1, *threads);
        c.batchThreads = std::max<long long>(1, *batchThreads);
        c.batch = std::max<long long>(1, *batch);
        c.ubatch = std::min(std::max<long long>(1, *ubatch), c.batch);
        c.draftNMax = std::max<long long>(0, *draft);
        const CandidateKey key = c.key();
        if (seen.count(key) || key == seed.key())
            continue;
        seen.insert(key);
        out.append(c);
        if (out.size() >= std::max(1, maximum))
            break;
    }
    return out;
}

BenchmarkLimits limitsForWorkload(const QString &benchmarkType, double promptContextFraction)
{
    BenchmarkLimits l;
    if (benchmarkType == QLatin1String("fast")) {
        l.maxCandidates = 7;
        l.confirmationRuns = 1;
        l.samplesPerCandidate = 2;
        // Many slow models: keep startup/request safeguards, never abandon
        // remaining candidates because of wall time.
        l.totalTimeoutS = 0.0;
        l.generatedTokens = 128;
        l.minPromptTokens = 1024;
        l.maxPromptTokens = 16384;
        l.promptContextFraction = promptContextFraction;
        l.maxDraftTokens = 8;
        return l;
    }
    const bool custom = benchmarkType == QLatin1String("custom");
    l.promptContextFraction = promptContextFraction;
    l.minPromptTokens = custom ? 1 : 4096;
    l.maxPromptTokens = custom ? std::nullopt : std::optional<long long>(65536);
    return l;
}

BenchmarkSample parseTimingPayload(const Json &payload, double elapsedS, long long minPromptTokens,
                                   long long minGeneratedTokens)
{
    const Json *timings = payload.is_object() ? py::get(payload, "timings") : nullptr;
    if (timings == nullptr || !timings->is_object())
        throw BenchmarkFailure("llama-server response has no timings object");
    auto integer = [&](std::initializer_list<const char *> names) -> long long {
        for (const char *name : names) {
            const Json *v = py::get(*timings, name);
            if (v == nullptr)
                v = py::get(payload, name);
            if (v == nullptr || v->is_null())
                continue;
            const auto parsed = py::toInt(*v);
            if (!parsed)
                continue;
            if (*parsed >= 0)
                return *parsed;
        }
        return 0;
    };
    auto positive = [&](std::initializer_list<const char *> names) -> double {
        for (const char *name : names) {
            const Json *v = py::get(*timings, name);
            if (v == nullptr || v->is_null())
                continue;
            const auto parsed = pyFloat(*v);
            if (!parsed)
                continue;
            if (std::isfinite(*parsed) && *parsed > 0)
                return *parsed;
        }
        return 0.0;
    };
    const long long promptN = integer({"prompt_n", "tokens_evaluated"});
    const long long predictedN = integer({"predicted_n", "tokens_predicted"});
    double promptTps = positive({"prompt_per_second"});
    double generationTps = positive({"predicted_per_second"});
    const long long draftN = integer({"draft_n", "tokens_drafted"});
    const long long draftAccepted = std::min(draftN, integer({"draft_n_accepted", "tokens_drafted_accepted"}));
    const double promptMs = positive({"prompt_ms"});
    const double predictedMs = positive({"predicted_ms"});
    if (promptTps <= 0 && promptN > 0 && promptMs > 0)
        promptTps = double(promptN) / (promptMs / 1000.0);
    if (generationTps <= 0 && predictedN > 0 && predictedMs > 0)
        generationTps = double(predictedN) / (predictedMs / 1000.0);
    if (promptN < minPromptTokens)
        throw BenchmarkFailure(QStringLiteral("measurement prompt was too short (%1 tokens)").arg(promptN));
    if (predictedN < minGeneratedTokens)
        throw BenchmarkFailure(QStringLiteral("generation ended too early (%1 tokens)").arg(predictedN));
    if (promptTps <= 0 || generationTps <= 0)
        throw BenchmarkFailure("llama-server returned invalid throughput timings");
    BenchmarkSample s;
    s.promptTps = promptTps;
    s.generationTps = generationTps;
    s.promptTokens = promptN;
    s.generatedTokens = predictedN;
    s.elapsedS = std::max(0.0, elapsedS);
    s.draftTokens = draftN;
    s.draftTokensAccepted = draftAccepted;
    return s;
}

QString fixedPrompt(long long targetTokens, long long variant)
{
    static const char *const operations[] = {"validate", "classify", "normalize", "audit",
                                             "refactor", "compare",  "summarize", "prioritize"};
    const long long variantId = std::max<long long>(0, variant);
    const long long offset = variantId * 100003;
    const QString operation = QString::fromLatin1(operations[variantId % 8]);
    QStringList lines;
    long long estimated = 0;
    long long index = 0;
    const long long target = std::max<long long>(1, targetTokens);
    while (estimated < target) {
        const long long itemIndex = index + offset;
        const unsigned long long checksum = (static_cast<unsigned long long>(itemIndex + 1) * 2654435761ULL) & 0xFFFFFFFFULL;
        lines << QStringLiteral("Variant %1 record %2: %3 worker_%4(input_%5) against policy_%6; checksum=0x%7. If the %3 "
                                "step succeeds, preserve ordering, identify boundary conditions, and return a concise "
                                "normalized result.")
                     .arg(variantId, 2, 10, QLatin1Char('0'))
                     .arg(itemIndex, 7, 10, QLatin1Char('0'))
                     .arg(operation)
                     .arg(itemIndex % 97)
                     .arg(itemIndex % 53)
                     .arg(itemIndex % 31)
                     .arg(checksum, 8, 16, QLatin1Char('0'));
        estimated += 32;
        ++index;
    }
    return lines.join(QLatin1Char('\n'));
}

// =============================================================================
// Real process: llama::ServerProcess hosted on its own event-loop thread so the
// pipe keeps draining while the benchmark thread blocks on HTTP.

namespace {

class ThreadedServerProcess final : public BenchmarkProcess {
public:
    ThreadedServerProcess(const QStringList &cmd, const QList<std::pair<QString, QString>> &env)
    {
        m_thread.setObjectName(QStringLiteral("benchmark-server"));
        m_thread.start();
        m_context = new QObject;
        m_context->moveToThread(&m_thread);
        QMetaObject::invokeMethod(
            m_context,
            [this, cmd, env] {
                m_process = new llama::ServerProcess(cmd);
                QMap<QString, QString> overrides;
                for (const auto &[k, v] : env)
                    overrides.insert(k, v);
                m_process->setEnvironmentOverrides(overrides);
                QObject::connect(m_process, &llama::ServerProcess::logLine, m_process,
                                 [this](const QString &line) {
                                     std::lock_guard lock(m_mutex);
                                     m_logs.push_back(line);
                                     while (m_logs.size() > 20000)
                                         m_logs.pop_front();
                                 },
                                 Qt::DirectConnection);
                QObject::connect(m_process, &llama::ServerProcess::finished, m_process,
                                 [this](int code, bool) {
                                     std::lock_guard lock(m_mutex);
                                     m_exit = code;
                                 },
                                 Qt::DirectConnection);
            },
            Qt::BlockingQueuedConnection);
    }

    ~ThreadedServerProcess() override
    {
        stop();
        QMetaObject::invokeMethod(
            m_context,
            [this] {
                delete m_process;
                m_process = nullptr;
                m_context->deleteLater();
            },
            Qt::BlockingQueuedConnection);
        m_thread.quit();
        m_thread.wait();
    }

    void start() override
    {
        bool ok = false;
        QString error;
        QMetaObject::invokeMethod(
            m_context,
            [&] {
                ok = m_process->start();
                error = m_process->errorString();
            },
            Qt::BlockingQueuedConnection);
        if (!ok)
            throw BenchmarkFailure(error.isEmpty() ? QStringLiteral("llama-server could not be started") : error);
        m_started = true;
    }

    qint64 pid() override
    {
        qint64 value = 0;
        if (m_started)
            QMetaObject::invokeMethod(
                m_context, [&] { value = m_process->pid(); }, Qt::BlockingQueuedConnection);
        return value;
    }

    std::optional<int> exitCode() override
    {
        std::lock_guard lock(m_mutex);
        return m_exit;
    }

    QStringList takeLogs() override
    {
        std::lock_guard lock(m_mutex);
        QStringList out;
        for (const auto &l : m_logs)
            out << l;
        m_logs.clear();
        return out;
    }

    void stop() override
    {
        if (!m_started)
            return;
        m_started = false;
        QMetaObject::invokeMethod(
            m_context, [this] { m_process->stopAndWait(llama::ServerProcess::kGracefulTimeoutMs); },
            Qt::BlockingQueuedConnection);
    }

private:
    QThread m_thread;
    QObject *m_context = nullptr;
    llama::ServerProcess *m_process = nullptr;
    std::mutex m_mutex;
    std::deque<QString> m_logs;
    std::optional<int> m_exit;
    bool m_started = false;
};

} // namespace

std::unique_ptr<BenchmarkProcess> makeServerProcess(const QStringList &cmd, const QList<std::pair<QString, QString>> &env)
{
    return std::make_unique<ThreadedServerProcess>(cmd, env);
}

// =============================================================================
// Blocking HTTP/1.1 client (http.client semantics: the timeout applies to every
// single blocking socket operation, not to the whole exchange).

namespace {

#ifdef Q_OS_WIN
using NativeSocket = SOCKET;
constexpr NativeSocket kInvalidSocket = INVALID_SOCKET;
int lastSocketError() { return WSAGetLastError(); }
void closeNative(NativeSocket s) { closesocket(s); }
QString osErrorText(int code)
{
    return QStringLiteral("[WinError %1] %2").arg(code).arg(QString::fromLocal8Bit(std::system_category().message(code)).trimmed());
}
#else
using NativeSocket = int;
constexpr NativeSocket kInvalidSocket = -1;
int lastSocketError() { return errno; }
void closeNative(NativeSocket s) { ::close(s); }
QString osErrorText(int code)
{
    return QStringLiteral("[Errno %1] %2").arg(code).arg(QString::fromLocal8Bit(std::generic_category().message(code)));
}
#endif

// One address of socket.create_connection(): a non-blocking connect()
// whose completion is awaited with select()/poll(). QTcpSocket is not used
// for this step: on Windows a SYN that is answered with RST is retried by the
// TCP stack (~0.5 s later); a plain socket completes on that retry once
// llama-server listens, QTcpSocket never noticed it and ran into the full
// request timeout (+2 s on every benchmark candidate).
NativeSocket connectAddress(const addrinfo &ai, qint64 timeoutMs, int sliceMs, const std::function<bool()> &aborted)
{
    const NativeSocket s = ::socket(ai.ai_family, ai.ai_socktype, ai.ai_protocol);
    if (s == kInvalidSocket)
        throw std::runtime_error(osErrorText(lastSocketError()).toStdString());
    const auto fail = [&](const QString &message) {
        closeNative(s);
        throw std::runtime_error(message.toStdString());
    };
#ifdef Q_OS_WIN
    u_long nonBlocking = 1;
    if (ioctlsocket(s, FIONBIO, &nonBlocking) != 0)
        fail(osErrorText(lastSocketError()));
#else
    if (::fcntl(s, F_SETFL, ::fcntl(s, F_GETFL, 0) | O_NONBLOCK) != 0)
        fail(osErrorText(lastSocketError()));
#endif
    if (::connect(s, ai.ai_addr, int(ai.ai_addrlen)) == 0)
        return s;
    const int pending = lastSocketError();
#ifdef Q_OS_WIN
    if (pending != WSAEWOULDBLOCK)
#else
    if (pending != EINPROGRESS)
#endif
        fail(osErrorText(pending));
    QElapsedTimer idle;
    idle.start();
    while (true) {
        if (aborted())
            fail(QStringLiteral("request aborted"));
        const qint64 left = timeoutMs - idle.elapsed();
        if (left <= 0)
            fail(QStringLiteral("timed out"));
        const int waitMs = int(std::min<qint64>(sliceMs, left));
#ifdef Q_OS_WIN
        fd_set writable, failed;
        FD_ZERO(&writable);
        FD_ZERO(&failed);
        FD_SET(s, &writable);
        FD_SET(s, &failed);
        timeval tv{waitMs / 1000, (waitMs % 1000) * 1000};
        const int ready = ::select(0, nullptr, &writable, &failed, &tv);
        if (ready == SOCKET_ERROR)
            fail(osErrorText(lastSocketError()));
        if (ready == 0)
            continue;
#else
        pollfd pfd{s, POLLOUT, 0};
        const int ready = ::poll(&pfd, 1, waitMs);
        if (ready < 0 && errno != EINTR)
            fail(osErrorText(lastSocketError()));
        if (ready <= 0)
            continue;
#endif
        int error = 0;
#ifdef Q_OS_WIN
        int len = sizeof error;
        ::getsockopt(s, SOL_SOCKET, SO_ERROR, reinterpret_cast<char *>(&error), &len);
#else
        socklen_t len = sizeof error;
        ::getsockopt(s, SOL_SOCKET, SO_ERROR, &error, &len);
#endif
        if (error != 0)
            fail(osErrorText(error));
        return s;
    }
}

// socket.create_connection((host, port), timeout): try every resolved address
// in turn, raise the last error.
NativeSocket connectHost(const QString &host, int port, qint64 timeoutMs, int sliceMs,
                         const std::function<bool()> &aborted)
{
#ifdef Q_OS_WIN
    static const bool wsaReady = [] {
        WSADATA data;
        return WSAStartup(MAKEWORD(2, 2), &data) == 0;
    }();
    if (!wsaReady)
        throw std::runtime_error("WSAStartup failed");
#endif
    QString name = host;
    if (name.startsWith(QLatin1Char('[')) && name.endsWith(QLatin1Char(']')))
        name = name.mid(1, name.size() - 2);
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo *list = nullptr;
    const QByteArray node = name.toUtf8();
    const QByteArray service = QByteArray::number(port);
    if (const int rc = ::getaddrinfo(node.constData(), service.constData(), &hints, &list); rc != 0) {
#ifdef Q_OS_WIN
        throw std::runtime_error(osErrorText(rc).toStdString());
#else
        throw std::runtime_error(QStringLiteral("[Errno %1] %2").arg(rc).arg(QString::fromLocal8Bit(::gai_strerror(rc)))
                                     .toStdString());
#endif
    }
    std::string lastError = "getaddrinfo returns an empty list";
    for (const addrinfo *ai = list; ai != nullptr; ai = ai->ai_next) {
        try {
            const NativeSocket s = connectAddress(*ai, timeoutMs, sliceMs, aborted);
            ::freeaddrinfo(list);
            return s;
        } catch (const std::runtime_error &exc) {
            lastError = exc.what();
            if (aborted())
                break;
        }
    }
    ::freeaddrinfo(list);
    throw std::runtime_error(lastError);
}

} // namespace

bool tcpConnectable(const QString &host, int port, double timeoutS)
{
    try {
        const NativeSocket s = connectHost(host, port, std::max<qint64>(1, qint64(timeoutS * 1000.0)), 50, [] { return false; });
        closeNative(s);
        return true;
    } catch (const std::runtime_error &) {
        return false;
    }
}

HttpReply httpRequest(int port, const QString &method, const QString &path, const QByteArray *body, double timeoutS,
                      const std::function<bool()> &abort)
{
    return httpRequest(QStringLiteral("127.0.0.1"), port, method, path, body, timeoutS, abort);
}

HttpReply httpRequest(const QString &host, int port, const QString &method, const QString &path,
                      const QByteArray *body, double timeoutS, const std::function<bool()> &abort,
                      const QList<std::pair<QByteArray, QByteArray>> &extraHeaders,
                      const std::function<void(const QByteArray &)> &onBody)
{
    QTcpSocket socket;
    const int sliceMs = 50;
    const qint64 timeoutMs = std::max<qint64>(1, qint64(timeoutS * 1000.0));
    auto aborted = [&] { return abort && abort(); };
    auto waitFor = [&](const std::function<bool(int)> &op) {
        QElapsedTimer idle;
        idle.start();
        while (!op(sliceMs)) {
            if (aborted())
                throw std::runtime_error("request aborted");
            if (socket.state() == QAbstractSocket::UnconnectedState && socket.error() != QAbstractSocket::SocketTimeoutError)
                return false;
            if (idle.elapsed() >= timeoutMs)
                throw std::runtime_error("timed out");
        }
        return true;
    };
    const NativeSocket native = connectHost(host, port, timeoutMs, sliceMs, aborted);
    if (!socket.setSocketDescriptor(qintptr(native), QAbstractSocket::ConnectedState)) {
        closeNative(native);
        throw std::runtime_error(socket.errorString().toStdString());
    }
    // http.client: "Host: host:port", IPv6 literals in brackets.
    const QByteArray hostHeader = host.contains(QLatin1Char(':')) && !host.startsWith(QLatin1Char('['))
        ? '[' + host.toUtf8() + ']'
        : host.toUtf8();
    QByteArray request = method.toLatin1() + ' ' + path.toUtf8() + " HTTP/1.1\r\nHost: " + hostHeader + ':'
                         + QByteArray::number(port) + "\r\nAccept-Encoding: identity\r\n";
    if (body != nullptr)
        request += "Content-Length: " + QByteArray::number(body->size()) + "\r\nContent-Type: application/json\r\n";
    for (const auto &[name, value] : extraHeaders)
        request += name + ": " + value + "\r\n";
    request += "\r\n";
    if (body != nullptr)
        request += *body;
    socket.write(request);
    while (socket.bytesToWrite() > 0)
        if (!waitFor([&](int ms) { return socket.waitForBytesWritten(ms); }))
            throw std::runtime_error(socket.errorString().toStdString());

    QByteArray buffer;
    auto readMore = [&]() -> bool {
        if (socket.bytesAvailable() == 0
            && !waitFor([&](int ms) { return socket.bytesAvailable() > 0 || socket.waitForReadyRead(ms); }))
            return false; // closed
        buffer += socket.readAll();
        return true;
    };
    qsizetype headerEnd;
    while ((headerEnd = buffer.indexOf("\r\n\r\n")) < 0)
        if (!readMore())
            throw std::runtime_error("Remote end closed connection without response");
    const QList<QByteArray> headerLines = buffer.left(headerEnd).split('\n');
    buffer.remove(0, headerEnd + 4);
    const QList<QByteArray> statusParts = headerLines.value(0).trimmed().split(' ');
    bool ok = false;
    const int status = statusParts.value(1).toInt(&ok);
    if (!ok)
        throw std::runtime_error("BadStatusLine");
    std::optional<qsizetype> contentLength;
    bool chunked = false;
    for (qsizetype i = 1; i < headerLines.size(); ++i) {
        const QByteArray line = headerLines[i].trimmed();
        const qsizetype colon = line.indexOf(':');
        if (colon < 0)
            continue;
        const QByteArray name = line.left(colon).trimmed().toLower();
        const QByteArray value = line.mid(colon + 1).trimmed();
        if (name == "content-length")
            contentLength = value.toLongLong();
        else if (name == "transfer-encoding" && value.toLower().contains("chunked"))
            chunked = true;
    }
    HttpReply reply;
    reply.status = status;
    if (method.compare(QLatin1String("HEAD"), Qt::CaseInsensitive) == 0 || status == 204 || status == 304
        || (status >= 100 && status < 200))
        return reply;
    if (chunked) {
        QByteArray out;
        while (true) {
            qsizetype eol;
            while ((eol = buffer.indexOf("\r\n")) < 0)
                if (!readMore())
                    throw std::runtime_error("IncompleteRead");
            const qsizetype size = buffer.left(eol).split(';').value(0).trimmed().toLongLong(&ok, 16);
            if (!ok)
                throw std::runtime_error("IncompleteRead");
            buffer.remove(0, eol + 2);
            if (size == 0)
                break;
            while (buffer.size() < size + 2)
                if (!readMore())
                    throw std::runtime_error("IncompleteRead");
            if (onBody)
                onBody(buffer.left(size));
            out += buffer.left(size);
            buffer.remove(0, size + 2);
        }
        reply.body = out;
    } else if (contentLength) {
        while (buffer.size() < *contentLength)
            if (!readMore())
                throw std::runtime_error("IncompleteRead");
        reply.body = buffer.left(*contentLength);
        if (onBody)
            onBody(reply.body);
    } else {
        qsizetype reported = 0;
        do {
            if (onBody && buffer.size() > reported)
                onBody(buffer.mid(reported));
            reported = buffer.size();
        } while (readMore());
        reply.body = buffer;
    }
    return reply;
}

// =============================================================================
// Runner

BenchmarkRunner::BenchmarkRunner(BenchmarkRunnerOptions options, Hooks hooks) : m_o(std::move(options)), m_hooks(std::move(hooks))
{
    m_o.physicalCores = std::max<long long>(1, m_o.physicalCores ? m_o.physicalCores : 1);
    m_o.logicalCores = std::max(m_o.physicalCores, m_o.logicalCores ? m_o.logicalCores : 1);
    m_o.tuneDraftNMax = m_o.tuneDraftNMax && m_o.enableSpeculative;
    if (!m_hooks.processFactory)
        m_hooks.processFactory = makeServerProcess;
    if (!m_hooks.buildNumber)
        m_hooks.buildNumber = [](const QString &b) { return RuntimeProbe::native().buildNumber(b); };
    if (!m_hooks.monotonic)
        m_hooks.monotonic = steadySeconds;
    if (!m_hooks.freePort)
        m_hooks.freePort = [] {
            QTcpServer server;
            server.listen(QHostAddress::LocalHost, 0);
            return int(server.serverPort());
        };
    if (!m_hooks.pid)
        m_hooks.pid = [] { return QCoreApplication::applicationPid(); };
    m_progress = [](int, int, const QString &) {};
    std::tie(m_draftDepthMin, m_draftDepthMax) = computeDraftDepthBounds();
    const long long draftRuns = m_o.tuneDraftNMax ? m_draftDepthMax - m_draftDepthMin + 1 : 0;
    long long candidateRuns = m_o.limits.maxCandidates;
    if (!m_o.candidatePlan.isEmpty()) {
        std::set<CandidateKey> keys;
        for (const auto &c : m_o.candidatePlan)
            keys.insert(c.key());
        candidateRuns = std::min<long long>(m_o.limits.maxCandidates, 1 + static_cast<long long>(keys.size()));
    }
    m_totalRuns = int(candidateRuns + m_o.limits.confirmationRuns + std::max<long long>(0, draftRuns));
}

double BenchmarkRunner::sampleSpreadLimit() const
{
    // Speculative acceptance legitimately varies across the different sample
    // corpora; non-speculative runs keep the stricter generic threshold.
    return std::max(m_o.limits.maxSampleSpread, m_o.enableSpeculative ? 0.65 : 0.0);
}

std::pair<long long, long long> BenchmarkRunner::computeDraftDepthBounds() const
{
    long long lower = 1;
    long long upper = std::max<long long>(1, m_o.limits.maxDraftTokens);
    if (m_o.draftModel && m_o.draftModel->drafterSpecType() == QStringLiteral("dflash")) {
        long long blockSize = 0;
        if (const Json *v = py::get(m_o.draftModel->metadata, "dflash.block_size"); v != nullptr && py::truthy(*v))
            blockSize = py::toInt(*v).value_or(0);
        if (blockSize > 1)
            upper = std::min(upper, blockSize - 1); // the anchor occupies one position
        if (m_o.draftModel->isDflash2Drafter())
            lower = std::min<long long>(upper, 5);
    }
    return {lower, std::max(lower, upper)};
}

void BenchmarkRunner::cancel()
{
    m_cancel = true;
    m_requestAbort = true; // wakes a blocked HTTP read (Python: shutdown + close)
}

double BenchmarkRunner::now() const
{
    return m_hooks.monotonic();
}

void BenchmarkRunner::checkCancelled() const
{
    if (m_cancel.load())
        throw BenchmarkCancelled("Performance tuning cancelled");
    if (m_deadline > 0.0 && now() >= m_deadline)
        throw BenchmarkBudgetExhausted("Performance tuning reached its total time limit");
}

bool BenchmarkRunner::waitCancel(double seconds) const
{
    const auto until = std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds);
    while (std::chrono::steady_clock::now() < until) {
        if (m_cancel.load())
            return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return m_cancel.load();
}

void BenchmarkRunner::emitProgress(const QString &message)
{
    m_progress(m_completedRuns, m_totalRuns, message);
}

std::pair<int, Json> BenchmarkRunner::requestJson(int port, const QString &method, const QString &path, const Json *payload,
                                                  double timeout, const QList<int> &acceptStatus)
{
    if (m_hooks.request)
        return m_hooks.request(port, method, path, payload, timeout, acceptStatus);
    checkCancelled();
    double requestTimeout = timeout > 0.0 ? timeout : m_o.limits.requestTimeoutS;
    if (m_deadline > 0.0)
        requestTimeout = std::min(requestTimeout, std::max(0.1, m_deadline - now()));
    HttpReply reply;
    try {
        const QByteArray body = payload != nullptr ? QByteArray::fromStdString(payload->dump()) : QByteArray();
        reply = httpRequest(port, method, path, payload != nullptr ? &body : nullptr, requestTimeout,
                            [this] { return m_requestAbort.load(); });
    } catch (const std::exception &exc) {
        if (m_cancel.load())
            throw BenchmarkCancelled("Performance tuning cancelled");
        throw BenchmarkFailure(QStringLiteral("HTTP request to %1 failed: %2").arg(path, QString::fromUtf8(exc.what())));
    }
    if (!acceptStatus.contains(reply.status)) {
        const QString detail = QString::fromUtf8(reply.body).right(500);
        throw BenchmarkFailure(QStringLiteral("HTTP %1 from %2: %3").arg(reply.status).arg(path, detail));
    }
    if (reply.body.isEmpty())
        return {reply.status, Json::object()};
    Json parsed;
    try {
        parsed = Json::parse(reply.body.constData(), reply.body.constData() + reply.body.size());
    } catch (const Json::exception &exc) {
        if (m_cancel.load())
            throw BenchmarkCancelled("Performance tuning cancelled");
        throw BenchmarkFailure(QStringLiteral("HTTP request to %1 failed: %2").arg(path, QString::fromUtf8(exc.what())));
    }
    if (!parsed.is_object())
        throw BenchmarkFailure(QStringLiteral("non-object JSON from %1").arg(path));
    return {reply.status, parsed};
}

void BenchmarkRunner::waitReady(BenchmarkProcess &process, int port, const QString &alias)
{
    const double startupDeadline = now() + m_o.limits.startupTimeoutS;
    const double timeoutAt = m_deadline > 0.0 ? std::min(m_deadline, startupDeadline) : startupDeadline;
    QString lastError = QStringLiteral("server still loading");
    while (now() < timeoutAt) {
        checkCancelled();
        if (const auto code = process.exitCode()) {
            QString logs;
            for (const QString &line : process.takeLogs())
                logs += line + QLatin1Char('\n');
            throw BenchmarkFailure(
                QStringLiteral("llama-server exited during startup (%1): %2").arg(*code).arg(logs.right(2000)));
        }
        try {
            const auto [status, body] = requestJson(port, QStringLiteral("GET"), QStringLiteral("/health"), nullptr, 2.0,
                                                    {200, 503});
            if (status == 200) {
                const auto [modelsStatus, models] =
                    requestJson(port, QStringLiteral("GET"), QStringLiteral("/v1/models"), nullptr, 5.0);
                QSet<QString> ids;
                if (const Json *data = py::get(models, "data"); data != nullptr && data->is_array())
                    for (const auto &item : *data)
                        if (item.is_object())
                            if (const Json *id = py::get(item, "id"); id != nullptr && py::truthy(*id))
                                ids.insert(q(py::str(*id)));
                if (!ids.contains(alias))
                    throw BenchmarkFailure("the selected port answered, but not with this benchmark model");
                return;
            }
        } catch (const BenchmarkFailure &exc) {
            lastError = QString::fromUtf8(exc.what());
        }
        waitCancel(0.25);
    }
    throw BenchmarkFailure(QStringLiteral("llama-server did not become ready within %1s (%2)")
                               .arg(pyFixed(m_o.limits.startupTimeoutS, 0), lastError));
}

long long BenchmarkRunner::targetPromptTokens(long long context) const
{
    const long long generated = std::max<long long>(1, m_o.limits.generatedTokens);
    const long long available = std::max<long long>(1, context - generated - 128);
    const long long proportional =
        std::max<long long>(1, (long long)(double(std::max<long long>(0, context)) * m_o.limits.promptContextFraction));
    long long requested = std::max({1LL, (long long)m_o.limits.minPromptTokens, proportional});
    if (m_o.limits.maxPromptTokens && *m_o.limits.maxPromptTokens > 0)
        requested = std::min(requested, *m_o.limits.maxPromptTokens);
    return std::max<long long>(1, std::min(requested, available));
}

QString BenchmarkRunner::promptForServer(int port, long long targetTokens, long long variant)
{
    const long long target = std::max<long long>(1, targetTokens);
    const long long variantId = std::max<long long>(0, variant);
    if (m_calibratedPromptTargets.value(variantId, -1) == target && m_calibratedPrompts.contains(variantId))
        return m_calibratedPrompts.value(variantId);
    long long estimate = target;
    std::optional<QString> bestPrompt;
    long long bestCount = 0;
    QString lastPrompt = fixedPrompt(estimate, variantId);
    try {
        for (int attempt = 0; attempt < 5; ++attempt) {
            lastPrompt = fixedPrompt(estimate, variantId);
            Json payload = Json::object();
            payload["content"] = lastPrompt.toStdString();
            payload["add_special"] = false;
            payload["parse_special"] = true;
            payload["with_pieces"] = false;
            const auto [status, tokenized] = requestJson(port, QStringLiteral("POST"), QStringLiteral("/tokenize"), &payload);
            const Json *tokens = py::get(tokenized, "tokens");
            if (tokens == nullptr || !tokens->is_array() || tokens->empty())
                throw BenchmarkFailure("llama-server /tokenize returned no tokens");
            const long long count = (long long)tokens->size();
            if (count <= target && count > bestCount) {
                bestPrompt = lastPrompt;
                bestCount = count;
            }
            if (count <= target && count >= std::max<long long>(1, (long long)(double(target) * 0.98))) {
                bestPrompt = lastPrompt;
                bestCount = count;
                break;
            }
            long long scaled = std::max<long long>(
                1, (long long)(double(estimate * target) / double(std::max<long long>(1, count)) * 0.99));
            if (scaled == estimate)
                scaled = std::max<long long>(1, count > target ? estimate - 1 : estimate + 1);
            estimate = scaled;
        }
    } catch (const BenchmarkFailure &exc) {
        // Very old/forked servers may not expose /tokenize: conservative fallback.
        emitProgress(QStringLiteral("Prompt tokenizer calibration unavailable (%1); using fallback")
                         .arg(QString::fromUtf8(exc.what())));
        bestPrompt = fixedPrompt(std::max<long long>(1, (long long)(double(target) * 0.55)), variantId);
        bestCount = 0;
    }
    if (!bestPrompt)
        bestPrompt = lastPrompt; // tiny percentages: one practical record minimum
    m_calibratedPrompts.insert(variantId, *bestPrompt);
    m_calibratedPromptTargets.insert(variantId, target);
    m_calibratedPromptTokens.insert(variantId, bestCount);
    return *bestPrompt;
}

Json BenchmarkRunner::measurementPayload(long long context, std::optional<int> port, long long variant)
{
    const long long targetPrompt = targetPromptTokens(context);
    const QString prompt = port ? promptForServer(*port, targetPrompt, variant) : fixedPrompt(targetPrompt, variant);
    Json p = Json::object();
    p["prompt"] = prompt.toStdString();
    p["n_predict"] = m_o.limits.generatedTokens;
    p["temperature"] = 0.0;
    p["top_k"] = 1;
    p["top_p"] = 1.0;
    p["min_p"] = 0.0;
    p["repeat_penalty"] = 1.0;
    p["seed"] = 424242;
    p["ignore_eos"] = true;
    p["cache_prompt"] = false;
    p["stream"] = false;
    return p;
}

BenchmarkLaunch prepareBenchmarkLaunch(const BenchmarkRunnerOptions &o, const TunedConfig &config, int port,
                                       const QString &alias, const RuntimeProbe &probe)
{
    BenchmarkLaunch out;
    out.config = config;
    TunedConfig &cfg = out.config;
    if (o.system) {
        // Same order as the launch: KV types first, then the MoE caches.
        const auto help = llama::probeHelpText(o.runtimeBinary);
        const auto kvCaps = help ? llama::parseKvCacheCapabilities(*help) : llama::KvCacheCapabilities{};
        for (const QString &note : resolveKvCacheTypesForLaunch(cfg, kvCaps, o.system->runtimeBackends()))
            out.notes << QStringLiteral("[KV cache] %1").arg(note);
        out.notes << consolidateExpertsForDeviceCache(cfg, *o.system, o.model, o.runtimeBinary);
        out.notes << resolveMoeCacheForLaunch(cfg, *o.system, o.model.path, o.runtimeBinary);
    }
    QStringList &cmd = out.command;
    try {
        BuildCommandOptions opts;
        if (o.enableSpeculative && o.draftModel)
            opts.draftModel = o.draftModel;
        opts.serverBinary = o.runtimeBinary;
        opts.host = QStringLiteral("127.0.0.1");
        opts.port = port;
        opts.extraArgs = QStringList{QStringLiteral("-a"), alias};
        opts.useThinking = o.useThinking;
        opts.enableSpeculative = o.enableSpeculative;
        opts.enableNgram = o.enableNgram;
        opts.enablePromptCache = o.enablePromptCache;
        opts.promptCacheRamMib = o.promptCacheRamMib;
        opts.enableMetrics = false;
        opts.enableSlotsApi = false;
        cmd = buildCommand(o.model, cfg, o.profile, opts, probe);
    } catch (const std::invalid_argument &exc) {
        throw BenchmarkFailure(QStringLiteral("Incompatible memory-plan settings: %1").arg(QString::fromUtf8(exc.what())));
    }
    if (const auto r = checkProfileBuild(o.profile, cmd.first(), probe); !r.allowed)
        throw BenchmarkFailure(r.message.isEmpty() ? QStringLiteral("selected llama.cpp build is too old") : r.message);
    if (const auto r = checkModelBuild(o.model, cmd.first(), probe); !r.allowed)
        throw BenchmarkFailure(r.message.isEmpty() ? QStringLiteral("selected llama.cpp build is incompatible") : r.message);
    std::tie(cmd, out.adjustments) = prepareCommandForBinary(cmd, probe);
    for (const QString &adj : out.adjustments)
        if (adj.startsWith(QLatin1String("draft-mtp disabled")))
            throw BenchmarkFailure(QStringLiteral("Cannot benchmark the requested MTP variant because ") + adj);
    return out;
}

CandidateResult BenchmarkRunner::benchmarkCandidate(const BenchmarkCandidate &candidate)
{
    if (m_hooks.benchmarkCandidate)
        return m_hooks.benchmarkCandidate(candidate);
    checkCancelled();
    const int port = m_hooks.freePort();
    const QString alias = QStringLiteral("autotuner-bench-%1-%2").arg(m_hooks.pid()).arg(port);
    const RuntimeProbe probe = m_hooks.runtimeProbe ? *m_hooks.runtimeProbe : RuntimeProbe::native();
    const BenchmarkLaunch launch = prepareBenchmarkLaunch(m_o, candidate.apply(m_o.baseConfig), port, alias, probe);
    const TunedConfig &cfg = launch.config;

    std::unique_ptr<BenchmarkProcess> process = m_hooks.processFactory(launch.command, cfg.envOverrides);
    CandidateResult result;
    result.candidate = candidate;
    result.runtimeNotes = launch.notes;
    auto finish = [&] {
        try {
            const QStringList logs = process->takeLogs();
            QStringList tail;
            for (const QString &line : logs.mid(std::max<qsizetype>(0, logs.size() - 20)))
                if (!line.trimmed().isEmpty())
                    tail << rstrip(line);
            result.logTail = tail;
        } catch (...) {
        }
        process->stop();
        // Give drivers a short bounded moment to release model/KV memory.
        waitCancel(0.75);
    };
    try {
        process->start();
        waitReady(*process, port, alias);
        // Excluded warm-up: initializes kernels/JIT without favouring later
        // candidates through server-side prompt caching.
        Json warmup = Json::object();
        warmup["prompt"] = "Warm-up: answer with a short deterministic sequence.";
        warmup["n_predict"] = 8;
        warmup["temperature"] = 0.0;
        warmup["top_k"] = 1;
        warmup["seed"] = 424242;
        warmup["ignore_eos"] = true;
        warmup["cache_prompt"] = false;
        warmup["stream"] = false;
        requestJson(port, QStringLiteral("POST"), QStringLiteral("/completion"), &warmup);
        const long long targetPrompt = targetPromptTokens(cfg.ctx);
        for (int sampleIndex = 0; sampleIndex < m_o.limits.samplesPerCandidate; ++sampleIndex) {
            checkCancelled();
            const Json payload = measurementPayload(cfg.ctx, port, sampleIndex);
            const double started = now();
            const auto [status, response] = requestJson(port, QStringLiteral("POST"), QStringLiteral("/completion"), &payload);
            const double elapsed = now() - started;
            result.samples.append(parseTimingPayload(
                response, elapsed, std::max<long long>(1, (long long)(double(targetPrompt) * 0.50)),
                std::max<long long>(32, (long long)(double(m_o.limits.generatedTokens) * 0.80))));
        }
        if (result.sampleSpread() > sampleSpreadLimit())
            throw BenchmarkFailure("measurements were too noisy for a deterministic decision");
    } catch (...) {
        finish();
        throw;
    }
    finish();
    return result;
}

CandidateResult BenchmarkRunner::runCandidate(const BenchmarkCandidate &candidate, bool confirmation)
{
    emitProgress(QStringLiteral("%1: %2").arg(confirmation ? QStringLiteral("Confirming") : QStringLiteral("Testing"),
                                              candidate.label));
    CandidateResult result;
    try {
        result = benchmarkCandidate(candidate);
    } catch (const BenchmarkCancelled &) {
        ++m_completedRuns;
        throw;
    } catch (const BenchmarkBudgetExhausted &) {
        ++m_completedRuns;
        throw;
    } catch (const BenchmarkFailure &) {
        ++m_completedRuns;
        throw;
    } catch (const std::exception &exc) {
        ++m_completedRuns;
        throw BenchmarkFailure(QString::fromUtf8(exc.what()));
    }
    ++m_completedRuns;
    emitProgress(QStringLiteral("Measured: %1").arg(candidate.label));
    return result;
}

double BenchmarkRunner::riskDistance(const BenchmarkCandidate &candidate, const BenchmarkCandidate &baseline)
{
    const auto a = candidate.key();
    const auto b = baseline.key();
    auto term = [](long long x, long long y) { return double(std::llabs(x - y)) / double(std::max<long long>(1, y)); };
    double total = 0.0;
    total += term(std::get<0>(a), std::get<0>(b));
    total += term(std::get<1>(a), std::get<1>(b));
    total += term(std::get<2>(a), std::get<2>(b));
    total += term(std::get<3>(a), std::get<3>(b));
    total += term(std::get<4>(a), std::get<4>(b));
    return total;
}

double BenchmarkRunner::score(const CandidateResult &item, const CandidateResult &baseline)
{
    if (!item.valid() || !baseline.valid() || baseline.overallTps() <= 0)
        return 0.0;
    return item.overallTps() / baseline.overallTps();
}

BenchmarkRunner::Results BenchmarkRunner::rank(const Results &results, const CandidateResult &baseline)
{
    Results valid;
    for (const auto &r : results)
        if (r->valid())
            valid.push_back(r);
    struct Keyed {
        double negScore;
        double risk;
        QString id;
        ResultPtr item;
    };
    std::vector<Keyed> keyed;
    for (const auto &r : valid)
        keyed.push_back({-score(*r, baseline), riskDistance(r->candidate, baseline.candidate), r->candidate.id, r});
    std::stable_sort(keyed.begin(), keyed.end(), [](const Keyed &a, const Keyed &b) {
        if (a.negScore != b.negScore)
            return a.negScore < b.negScore;
        if (a.risk != b.risk)
            return a.risk < b.risk;
        return a.id < b.id;
    });
    Results out;
    for (auto &k : keyed)
        out.push_back(k.item);
    return out;
}

BenchmarkResult BenchmarkRunner::run()
{
    const double started = now();
    double totalTimeout = m_o.limits.totalTimeoutS;
    // Diagnostic override for live checks of the budget path (seconds).
    const QString overrideText = qEnvironmentVariable("AUTOTUNER_BENCHMARK_DEADLINE_S").trimmed();
    if (!overrideText.isEmpty()) {
        bool ok = false;
        const double v = overrideText.toDouble(&ok);
        if (ok)
            totalTimeout = v;
    }
    m_deadline = totalTimeout > 0.0 ? started + totalTimeout : 0.0;
    if (m_o.baseConfig.ctx <= 0)
        throw BenchmarkFailure("desired context must be positive");
    if (m_o.limits.maxCandidates < 1)
        throw BenchmarkFailure("at least one benchmark candidate is required");

    std::optional<long long> effectiveDraftNMax;
    if (m_o.enableSpeculative) {
        const gguf::ModelEntry *draft = m_o.draftModel ? &*m_o.draftModel : nullptr;
        effectiveDraftNMax = resolveDraftNMax(
            m_o.profile, draft, m_o.baseConfig.draftNMax ? std::optional<long long>(m_o.baseConfig.draftNMax) : std::nullopt);
    }
    const BenchmarkCandidate baselineSpec = baselineCandidate(m_o.baseConfig, effectiveDraftNMax);
    Results results;
    std::set<CandidateKey> seen{baselineSpec.key()};

    ResultPtr baseline;
    try {
        baseline = std::make_shared<CandidateResult>(runCandidate(baselineSpec));
    } catch (const BenchmarkCancelled &) {
        throw;
    } catch (const BenchmarkBudgetExhausted &) {
        throw BenchmarkFailure("Performance tuning reached its total time limit before the baseline finished");
    } catch (const BenchmarkFailure &exc) {
        throw BenchmarkFailure(QStringLiteral("baseline failed: %1").arg(QString::fromUtf8(exc.what())));
    }
    results.push_back(baseline);

    std::set<QString> confirmedIds;
    bool budgetExhausted = false;
    try {
        exploreAndConfirm(baselineSpec, baseline, results, seen, confirmedIds);
    } catch (const BenchmarkBudgetExhausted &) {
        budgetExhausted = true;
        emitProgress(QStringLiteral("Total time limit reached; deciding with the %1 measured candidate(s)").arg(results.size()));
    }

    const Results finalRanked = rank(results, *baseline);
    if (finalRanked.empty())
        throw BenchmarkFailure("all benchmark candidates failed");
    ResultPtr winner = finalRanked.front();
    const double winnerScore = score(*winner, *baseline);
    const double conservative = winner->pairedRatioBounds(*baseline, QStringLiteral("overall")).first;
    QString reason = QStringLiteral("measured winner");
    const double threshold = 1.0 + m_o.limits.minImprovement;
    if (winner->candidate.id != baselineSpec.id
        && (winnerScore < threshold || conservative < threshold
            || (!confirmedIds.empty() && !confirmedIds.count(winner->candidate.id) && confirmedIds.count(baselineSpec.id)))) {
        winner = baseline;
        reason = QStringLiteral("Auto baseline kept because no uncertainty-safe candidate improved every paired workload "
                                "sample by %1%")
                     .arg(pyFixed(m_o.limits.minImprovement * 100, 0));
    } else if (winner->candidate.id == baselineSpec.id) {
        reason = QStringLiteral("Auto baseline remained fastest within the noise threshold");
    }
    if (budgetExhausted)
        reason += QStringLiteral(" (total time limit reached after %1 of up to %2 candidates; remaining candidates and "
                                 "unconfirmed finalists were skipped)")
                      .arg(results.size())
                      .arg(m_o.limits.maxCandidates);

    m_completedRuns = m_totalRuns;
    emitProgress(QStringLiteral("Performance tuning complete"));
    BenchmarkResult out;
    out.desiredContext = m_o.baseConfig.ctx;
    out.baselineId = baselineSpec.id;
    out.winnerId = winner->candidate.id;
    for (const auto &r : results)
        out.candidates.append(*r);
    out.elapsedS = now() - started;
    out.runtimeBinary = m_o.runtimeBinary;
    out.runtimeBuild = m_hooks.buildNumber(m_o.runtimeBinary);
    out.reason = reason;
    out.budgetExhausted = budgetExhausted;
    return out;
}

void BenchmarkRunner::exploreAndConfirm(const BenchmarkCandidate &baselineSpec, const ResultPtr &baseline, Results &results,
                                        std::set<CandidateKey> &seen, std::set<QString> &confirmedIds)
{
    const auto maxCandidates = size_t(m_o.limits.maxCandidates);
    // Measure one candidate; a BenchmarkFailure stays visible as evidence.
    auto measure = [&](const BenchmarkCandidate &candidate) -> ResultPtr {
        ResultPtr measured;
        try {
            measured = std::make_shared<CandidateResult>(runCandidate(candidate));
        } catch (const BenchmarkFailure &exc) {
            measured = std::make_shared<CandidateResult>();
            measured->candidate = candidate;
            measured->error = QString::fromUtf8(exc.what());
        }
        results.push_back(measured);
        seen.insert(candidate.key());
        return measured;
    };

    if (!m_o.candidatePlan.isEmpty()) {
        // Opt-in validation of stable short-pass finalists.
        for (const auto &candidate : m_o.candidatePlan) {
            if (results.size() >= maxCandidates)
                break;
            if (seen.count(candidate.key()))
                continue;
            checkCancelled();
            measure(candidate);
        }
    } else {
        // Stage 1: CPU thread count while every other axis stays identical.
        for (const auto &candidate :
             threadCandidates(baselineSpec, m_o.physicalCores, m_o.logicalCores, m_o.baseConfig.fullOffload)) {
            if (results.size() >= maxCandidates)
                break;
            checkCancelled();
            measure(candidate);
        }

        // Stage 2: batch families for the top two distinct thread finalists.
        QList<BenchmarkCandidate> threadFinalists;
        QSet<long long> seenThreads;
        for (const auto &item : rank(results, *baseline)) {
            if (seenThreads.contains(item->candidate.threads))
                continue;
            seenThreads.insert(item->candidate.threads);
            threadFinalists.append(item->candidate);
            if (threadFinalists.size() >= 2)
                break;
        }
        const long long remaining = std::max<long long>(0, (long long)maxCandidates - (long long)results.size());
        QList<long long> quotas;
        if (!threadFinalists.isEmpty()) {
            const long long firstQuota = (remaining + 1) / 2;
            quotas.append(firstQuota);
            if (threadFinalists.size() > 1)
                quotas.append(std::min<long long>(5, remaining - firstQuota));
        }
        for (qsizetype f = 0; f < std::min(threadFinalists.size(), quotas.size()); ++f) {
            long long launched = 0;
            for (const auto &candidate : batchCandidates(threadFinalists[f])) {
                if (results.size() >= maxCandidates || launched >= quotas[f])
                    break;
                if (seen.count(candidate.key()))
                    continue;
                ++launched;
                checkCancelled();
                measure(candidate);
            }
            if (results.size() >= maxCandidates)
                break;
        }

        // Stage 2b: hill-climb beyond the measured batch family.
        int refineRounds = 0;
        while (results.size() < maxCandidates && refineRounds < 4) {
            const ResultPtr incumbent = rank(results, *baseline).front();
            QList<BenchmarkCandidate> tried;
            for (const auto &r : results)
                tried.append(r->candidate);
            QList<BenchmarkCandidate> proposals;
            for (const auto &p : refineBatchCandidates(incumbent->candidate, tried))
                if (!seen.count(p.key()))
                    proposals.append(p);
            if (proposals.isEmpty())
                break;
            ++refineRounds;
            bool improved = false;
            for (const auto &candidate : proposals) {
                if (results.size() >= maxCandidates)
                    break;
                checkCancelled();
                const ResultPtr measured = measure(candidate);
                if (measured->valid()
                    && score(*measured, *baseline) > score(*incumbent, *baseline) * (1.0 + m_o.limits.minImprovement)) {
                    emitProgress(QStringLiteral("Batch refinement improved the incumbent: %1 (%2 tok/s vs %3 tok/s)")
                                     .arg(candidate.label, pyFixed(measured->overallTps(), 2),
                                          pyFixed(incumbent->overallTps(), 2)));
                    improved = true;
                    break;
                }
            }
            if (!improved)
                break;
        }
    }

    // Stage 3 (optional): increase draft depth one token at a time until two
    // meaningful decode regressions are confirmed.
    if (m_o.tuneDraftNMax) {
        const ResultPtr bestRuntimeResult = rank(results, *baseline).front();
        const BenchmarkCandidate bestRuntime = bestRuntimeResult->candidate;
        QHash<long long, BenchmarkCandidate> depthCandidates;
        for (const auto &item : draftCandidates(bestRuntime, m_draftDepthMax, m_draftDepthMin))
            depthCandidates.insert(item.draftNMax, item);
        ResultPtr bestDepth;
        int consecutive = 0;
        const double regressionThreshold = std::max(0.0, m_o.limits.draftRegressionThreshold);
        const int patience = std::max(1, m_o.limits.draftRegressionPatience);
        for (long long depth = m_draftDepthMin; depth <= m_draftDepthMax; ++depth) {
            checkCancelled();
            ResultPtr measured;
            if (depth == bestRuntime.draftNMax) {
                measured = bestRuntimeResult;
            } else {
                const BenchmarkCandidate candidate = depthCandidates.value(depth);
                if (seen.count(candidate.key())) {
                    for (const auto &r : results)
                        if (r->candidate.key() == candidate.key()) {
                            measured = r;
                            break;
                        }
                } else {
                    measured = measure(candidate);
                }
            }
            if (!measured->valid())
                break; // an unsupported depth is a hard boundary
            if (!bestDepth || measured->generationTps() > bestDepth->generationTps()) {
                bestDepth = measured;
                consecutive = 0;
                continue;
            }
            const double upperRatio = measured->pairedRatioBounds(*bestDepth, QStringLiteral("generation")).second;
            if (upperRatio < 1.0 - regressionThreshold) {
                ++consecutive;
                emitProgress(QStringLiteral("Draft-depth regression evidence: n-max %1 (%2 tok/s) vs best n-max %3 (%4 "
                                            "tok/s), %5/%6")
                                 .arg(depth)
                                 .arg(pyFixed(measured->generationTps(), 2))
                                 .arg(bestDepth->candidate.draftNMax)
                                 .arg(pyFixed(bestDepth->generationTps(), 2))
                                 .arg(consecutive)
                                 .arg(patience));
                if (consecutive >= patience) {
                    emitProgress(QStringLiteral("Draft-depth regression confirmed; stopping the one-token sweep"));
                    break;
                }
            } else {
                consecutive = 0; // a sub-threshold dip may recover
            }
        }
    }

    const Results ranked = rank(results, *baseline);
    const size_t finalistCount = std::min({size_t(2), size_t(std::max(0, m_o.limits.confirmationRuns)), ranked.size()});
    // Reverse order avoids always giving the exploratory winner the same
    // thermal/order advantage during confirmation.
    for (size_t i = finalistCount; i-- > 0;) {
        const ResultPtr &finalist = ranked[i];
        checkCancelled();
        CandidateResult confirmation;
        try {
            confirmation = runCandidate(finalist->candidate, true);
        } catch (const BenchmarkFailure &exc) {
            finalist->confirmationError = QStringLiteral("confirmation failed: %1").arg(QString::fromUtf8(exc.what()));
            continue;
        }
        finalist->samples.append(confirmation.samples);
        finalist->confirmations += 1;
        finalist->logTail = confirmation.logTail;
        if (finalist->sampleSpread() <= sampleSpreadLimit())
            confirmedIds.insert(finalist->candidate.id);
        else
            finalist->confirmationError = QStringLiteral("confirmation measurements were too noisy");
    }
}

// =============================================================================
// Suite

BenchmarkSuiteRunner::BenchmarkSuiteRunner(QList<BenchmarkSuiteJob> jobs, ProgressCallback progress, Checkpoint checkpoint)
    : m_jobs(std::move(jobs)), m_progress(std::move(progress)), m_checkpoint(std::move(checkpoint))
{
    if (!m_progress)
        m_progress = [](int, int, const QString &) {};
}

void BenchmarkSuiteRunner::cancel()
{
    m_cancel = true;
    std::lock_guard lock(m_activeLock);
    if (m_active)
        m_active->cancel();
}

QString BenchmarkSuiteRunner::jobModelKey(const BenchmarkSuiteJob &job)
{
    for (const char *k : {"model_key", "model_path"})
        if (const Json *v = py::get(job.metadata, k); v != nullptr && py::truthy(*v))
            return q(py::str(*v));
    // Backward-compatible fallback for callers without model metadata.
    const qsizetype sep = job.key.lastIndexOf(QStringLiteral("::"));
    return sep >= 0 ? job.key.left(sep) : job.key;
}

BenchmarkSuiteResult BenchmarkSuiteRunner::run()
{
    if (m_jobs.isEmpty())
        throw BenchmarkFailure("no benchmark jobs were prepared");
    const double started = steadySeconds();
    int total = 0;
    for (const auto &job : m_jobs)
        total += std::max(1, job.runner ? job.runner->totalRuns() : 1);
    int completed = 0;
    QList<BenchmarkSuiteJobResult> outcomes;
    QString stopReason;
    for (qsizetype index = 0; index < m_jobs.size(); ++index) {
        BenchmarkSuiteJob &job = m_jobs[index];
        if (m_cancel)
            throw BenchmarkCancelled("Performance tuning cancelled");
        if (!outcomes.isEmpty() && m_stopAfterMode) {
            stopReason = QStringLiteral("Stopped after the completed performance mode.");
            break;
        }
        if (!outcomes.isEmpty() && m_stopAfterModel && jobModelKey(job) != jobModelKey(outcomes.last().job)) {
            stopReason = QStringLiteral("Stopped after all modes for the completed model.");
            break;
        }
        const int allocation = std::max(1, job.runner ? job.runner->totalRuns() : 1);
        const QString prefix = QStringLiteral("[%1/%2] %3").arg(index + 1).arg(m_jobs.size()).arg(job.label);
        if (job.runner)
            job.runner->setProgress([this, total, &completed, prefix](int done, int, const QString &message) {
                m_progress(std::min(total, completed + std::max(0, done)), total, prefix + QStringLiteral(": ") + message);
            });
        m_progress(completed, total, prefix + QStringLiteral(": preparing"));
        {
            std::lock_guard lock(m_activeLock);
            m_active = job.runner;
            // Close the cancellation hand-off window before the runner can
            // launch a private server.
            if (m_cancel) {
                if (m_active)
                    m_active->cancel();
                m_active.reset();
                throw BenchmarkCancelled("Performance tuning cancelled");
            }
        }
        std::optional<BenchmarkSuiteJobResult> outcome;
        auto finishJob = [&] {
            {
                std::lock_guard lock(m_activeLock);
                m_active.reset();
            }
            completed += allocation;
            m_progress(std::min(total, completed), total, prefix + QStringLiteral(": complete"));
        };
        try {
            BenchmarkResult result = m_runHook ? m_runHook(job) : job.runner->run();
            outcome = BenchmarkSuiteJobResult{job, std::move(result), {}};
            outcomes.append(*outcome);
        } catch (const BenchmarkCancelled &) {
            finishJob();
            throw;
        } catch (const BenchmarkFailure &exc) {
            outcome = BenchmarkSuiteJobResult{job, std::nullopt, QString::fromUtf8(exc.what())};
            outcomes.append(*outcome);
        } catch (...) {
            finishJob();
            throw;
        }
        finishJob();
        // Persist synchronously before another model/mode can start: the
        // crash/power-loss boundary promised by the GUI.
        if (outcome && m_checkpoint)
            m_checkpoint(*outcome);
    }
    BenchmarkSuiteResult r;
    r.jobs = outcomes;
    r.elapsedS = steadySeconds() - started;
    r.plannedJobs = int(m_jobs.size());
    r.stopReason = stopReason;
    return r;
}

} // namespace autotuner::tuning::bench
