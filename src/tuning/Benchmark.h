#pragma once
// Port of model_benchmark.py: real llama-server performance tuning.
//
// Every candidate starts a private loopback llama-server, waits for the exact
// server identity, runs a long deterministic prompt + decode workload and
// records llama.cpp's native prompt-processing and n_decode timings. Winner
// ranking uses the measured end-to-end inference time. Context, KV precision,
// GPU placement, Flash Attention and sampling stay fixed; CPU threads, batch
// threads, batch and ubatch are searched, and an optional final stage sweeps
// MTP/draft depths.
//
// The engine is UI-independent and blocking; it runs on a worker thread.
// All side effects (HTTP transport, process, clock, build probe, candidate
// execution) can be replaced for tests, mirroring the Python tests'
// monkeypatching of _request_json / _benchmark_candidate / time.

#include "gguf/ModelEntry.h"
#include "profiles/ModelProfile.h"
#include "tuning/Preflight.h"
#include "hardware/HardwareTypes.h"
#include "tuning/TunedConfig.h"

#include <QHash>
#include <QList>
#include <QString>
#include <QStringList>

#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace autotuner::tuning::bench {

struct BenchmarkCancelled : std::runtime_error {
    using std::runtime_error::runtime_error;
};
// The total sweep deadline passed; decide with the measurements so far.
// Deliberately not a BenchmarkFailure so per-candidate error handling cannot
// swallow it.
struct BenchmarkBudgetExhausted : std::runtime_error {
    using std::runtime_error::runtime_error;
};
struct BenchmarkFailure : std::runtime_error {
    using std::runtime_error::runtime_error;
    explicit BenchmarkFailure(const QString &message) : std::runtime_error(message.toStdString()) {}
};

inline constexpr int kBenchmarkRecordSchema = 4;
inline constexpr int kBenchmarkSearchSchema = 6;

struct BenchmarkLimits {
    int maxCandidates = 18;
    int confirmationRuns = 2;
    int samplesPerCandidate = 2;
    double startupTimeoutS = 300.0;
    double requestTimeoutS = 900.0;
    double totalTimeoutS = 7200.0; // <= 0 disables only the overall deadline
    int generatedTokens = 256;
    int minPromptTokens = 4096;
    std::optional<long long> maxPromptTokens = 65536; // nullopt = uncapped
    double promptContextFraction = 0.125;
    int maxDraftTokens = 64;
    double minImprovement = 0.03;
    double maxSampleSpread = 0.35;
    double draftRegressionThreshold = 0.03;
    int draftRegressionPatience = 2;
};

using CandidateKey = std::tuple<long long, long long, long long, long long, long long>;

struct BenchmarkCandidate {
    QString id;
    QString label;
    long long threads = 1;
    long long batchThreads = 1;
    long long batch = 1;
    long long ubatch = 1;
    long long draftNMax = 0;

    TunedConfig apply(const TunedConfig &base) const;
    Json settings() const;
    CandidateKey key() const { return {threads, batchThreads, batch, ubatch, draftNMax}; }
};

struct BenchmarkSample {
    double promptTps = 0.0;
    double generationTps = 0.0;
    long long promptTokens = 0;
    long long generatedTokens = 0;
    double elapsedS = 0.0;
    long long draftTokens = 0;
    long long draftTokensAccepted = 0;

    double inferenceS() const;
    double overallTps() const;
    double draftAcceptance() const;
    Json toJson() const; // dataclasses.asdict
};

struct CandidateResult {
    BenchmarkCandidate candidate;
    QList<BenchmarkSample> samples;
    QString error;
    QStringList logTail;
    // Launch-time KV type checks and the MoE cache plan of this candidate
    // ("[KV cache] ...", "[MoE Cache] ..."), as the normal launch logs them.
    QStringList runtimeNotes;
    int confirmations = 0;
    QString confirmationError;

    bool valid() const { return !samples.isEmpty() && error.isEmpty(); }
    double promptTps() const;
    double generationTps() const;
    double overallTps() const;
    double inferenceS() const;
    long long draftTokens() const;
    long long draftTokensAccepted() const;
    double draftAcceptance() const;
    double sampleSpread() const;
    // metric: "overall", "generation" or "prompt"
    std::pair<double, double> pairedRatioBounds(const CandidateResult &baseline,
                                                const QString &metric = QStringLiteral("overall")) const;
};

struct BenchmarkResult {
    long long desiredContext = 0;
    QString baselineId;
    QString winnerId;
    QList<CandidateResult> candidates;
    double elapsedS = 0.0;
    QString runtimeBinary;
    std::optional<int> runtimeBuild;
    QString reason;
    bool budgetExhausted = false;

    const CandidateResult &byId(const QString &candidateId) const; // throws std::out_of_range
    const CandidateResult &baseline() const { return byId(baselineId); }
    const CandidateResult &winner() const { return byId(winnerId); }
    double score(const CandidateResult &result) const;
    double conservativeScore(const CandidateResult &result) const;
    TunedConfig winningConfig(const TunedConfig &base) const { return winner().candidate.apply(base); }
    // savedAt empty = now (UTC, isoformat(timespec="seconds"))
    Json toRecord(const QString &modelPath, long long modelSize, long long modelMtimeNs,
                  const QString &savedAt = {}) const;
};

using ProgressCallback = std::function<void(int done, int total, const QString &message)>;

// --- candidate generation -------------------------------------------------------
BenchmarkCandidate baselineCandidate(const TunedConfig &cfg, std::optional<long long> effectiveDraftNMax = std::nullopt);
QList<BenchmarkCandidate> threadCandidates(const BenchmarkCandidate &seed, long long physicalCores,
                                           long long logicalCores, bool fullOffload = false);
std::pair<long long, long long> batchPair(long long batch, long long ubatch);
QList<BenchmarkCandidate> batchCandidates(const BenchmarkCandidate &seed);
QList<BenchmarkCandidate> refineBatchCandidates(const BenchmarkCandidate &best, const QList<BenchmarkCandidate> &tried);
QList<BenchmarkCandidate> draftCandidates(const BenchmarkCandidate &seed, long long maximum, long long minimum = 1);
QList<BenchmarkCandidate> shortlistCandidatesFromRecord(const Json &record, const BenchmarkCandidate &seed,
                                                        int maximum = 6, double maxSpread = 0.20);

// qt_launcher._benchmark_limits_for_workload ("fast" | "quick" | "custom")
BenchmarkLimits limitsForWorkload(const QString &benchmarkType, double promptContextFraction);

// parse_timing_payload (throws BenchmarkFailure)
BenchmarkSample parseTimingPayload(const Json &payload, double elapsedS, long long minPromptTokens = 64,
                                   long long minGeneratedTokens = 16);
// _fixed_prompt
QString fixedPrompt(long long targetTokens, long long variant = 0);

// --- process / transport seams ---------------------------------------------------
class BenchmarkProcess {
public:
    virtual ~BenchmarkProcess() = default;
    virtual void start() = 0;                         // throws BenchmarkFailure when spawning fails
    virtual std::optional<int> exitCode() = 0;        // proc.poll(); nullopt while running or never started
    virtual QStringList takeLogs() = 0;               // get_logs(): drains the queued lines
    virtual void stop() = 0;                          // graceful stop with kill escalation (blocking)
    virtual qint64 pid() { return 0; }                // 0 = unknown / not running
};
using ProcessFactory =
    std::function<std::unique_ptr<BenchmarkProcess>(const QStringList &cmd, const QList<std::pair<QString, QString>> &env)>;
// Real llama-server process (llama::ServerProcess on its own event-loop thread).
std::unique_ptr<BenchmarkProcess> makeServerProcess(const QStringList &cmd,
                                                    const QList<std::pair<QString, QString>> &env);

struct HttpReply {
    int status = 0;
    QByteArray body;
};
// Blocking HTTP/1.1 request (http.client semantics: the timeout applies to
// every single blocking socket operation). `abort` is polled while waiting;
// throws std::runtime_error (OSError/HTTPException text) on failures.
// The connect follows socket.create_connection: every resolved address in
// turn, non-blocking connect awaited with select()/poll().
HttpReply httpRequest(const QString &host, int port, const QString &method, const QString &path,
                      const QByteArray *body, double timeoutS, const std::function<bool()> &abort,
                      const QList<std::pair<QByteArray, QByteArray>> &extraHeaders = {},
                      const std::function<void(const QByteArray &)> &onBody = {}); // body bytes as they arrive
// socket.create_connection((host, port), timeout) succeeded (connection closed again).
bool tcpConnectable(const QString &host, int port, double timeoutS);
// Same against 127.0.0.1:port (private benchmark servers).
HttpReply httpRequest(int port, const QString &method, const QString &path, const QByteArray *body, double timeoutS,
                      const std::function<bool()> &abort);

// --- runner -------------------------------------------------------------------------
struct BenchmarkRunnerOptions {
    gguf::ModelEntry model;
    profiles::ModelProfile profile;
    TunedConfig baseConfig;
    QString runtimeBinary;
    long long physicalCores = 1;
    long long logicalCores = 1;
    std::optional<gguf::ModelEntry> draftModel;
    bool useThinking = false;
    bool enableSpeculative = false;
    bool enableNgram = false;
    bool tuneDraftNMax = false;
    bool enablePromptCache = false;
    long long promptCacheRamMib = 0;
    BenchmarkLimits limits;
    QList<BenchmarkCandidate> candidatePlan;
    // Set by the app: every candidate then gets the same launch-time
    // preparation as a normal start (KV type revalidation, joint MoE device/
    // host cache plan), so the measured command matches the real one.
    // Unset (golden traces): commands exactly as before.
    std::optional<hardware::SystemInfo> system;
};

// The launch path shared by the performance test and the advanced
// optimization: KV type check, expert / MoE cache plan, command build, build
// compatibility and argument adaptation for the selected binary.
struct BenchmarkLaunch {
    TunedConfig config; // after the launch-time resolution
    QStringList command;
    QStringList notes;       // "[KV cache] ...", "[MoE Cache] ..."
    QStringList adjustments; // arguments changed or removed for this binary
};
BenchmarkLaunch prepareBenchmarkLaunch(const BenchmarkRunnerOptions &options, const TunedConfig &config, int port,
                                       const QString &alias, const RuntimeProbe &probe); // throws BenchmarkFailure

class BenchmarkRunner {
public:
    // _request_json replacement: (port, method, path, payload or null, timeout, accepted statuses) -> (status, json)
    using RequestFn = std::function<std::pair<int, Json>(int port, const QString &method, const QString &path,
                                                         const Json *payload, double timeout,
                                                         const QList<int> &acceptStatus)>;
    struct Hooks {
        ProcessFactory processFactory;                                        // default: makeServerProcess
        RequestFn request;                                                    // replaces _request_json entirely
        std::function<CandidateResult(const BenchmarkCandidate &)> benchmarkCandidate; // replaces _benchmark_candidate
        std::function<std::optional<int>(const QString &)> buildNumber;       // probe_binary_build_number
        std::function<double()> monotonic;                                    // time.monotonic
        std::optional<RuntimeProbe> runtimeProbe;                             // build_command / preflight probes
        std::function<int()> freePort;                                        // _free_loopback_port
        std::function<qint64()> pid;                                          // os.getpid
    };

    explicit BenchmarkRunner(BenchmarkRunnerOptions options, Hooks hooks = {});

    const BenchmarkRunnerOptions &options() const { return m_o; }
    const BenchmarkLimits &limits() const { return m_o.limits; }
    int totalRuns() const { return m_totalRuns; }
    void setProgress(ProgressCallback progress) { m_progress = std::move(progress); }

    BenchmarkResult run(); // throws BenchmarkCancelled / BenchmarkFailure
    void cancel();         // thread-safe
    bool cancelled() const { return m_cancel.load(); }

    // Exposed for parity tests.
    long long targetPromptTokens(long long context) const;
    std::pair<long long, long long> draftDepthBounds() const { return {m_draftDepthMin, m_draftDepthMax}; }
    double sampleSpreadLimit() const;
    QString promptForServer(int port, long long targetTokens, long long variant = 0);
    Json measurementPayload(long long context, std::optional<int> port = std::nullopt, long long variant = 0);
    CandidateResult benchmarkCandidate(const BenchmarkCandidate &candidate);
    // _run_candidate: progress + run counter around benchmarkCandidate
    CandidateResult runCandidate(const BenchmarkCandidate &candidate, bool confirmation = false);

private:
    std::pair<long long, long long> computeDraftDepthBounds() const;
    void checkCancelled() const;
    void emitProgress(const QString &message);
    std::pair<int, Json> requestJson(int port, const QString &method, const QString &path, const Json *payload = nullptr,
                                     double timeout = 0.0, const QList<int> &acceptStatus = {200});
    void waitReady(BenchmarkProcess &process, int port, const QString &alias);
    static double riskDistance(const BenchmarkCandidate &candidate, const BenchmarkCandidate &baseline);
    static double score(const CandidateResult &item, const CandidateResult &baseline);
    using ResultPtr = std::shared_ptr<CandidateResult>;
    using Results = std::vector<ResultPtr>;
    static Results rank(const Results &results, const CandidateResult &baseline);
    void exploreAndConfirm(const BenchmarkCandidate &baselineSpec, const ResultPtr &baseline, Results &results,
                           std::set<CandidateKey> &seen, std::set<QString> &confirmedIds);
    bool waitCancel(double seconds) const; // threading.Event.wait
    double now() const;

    BenchmarkRunnerOptions m_o;
    Hooks m_hooks;
    ProgressCallback m_progress;
    std::atomic<bool> m_cancel{false};
    std::atomic<bool> m_requestAbort{false};
    int m_completedRuns = 0;
    int m_totalRuns = 0;
    double m_deadline = 0.0;
    long long m_draftDepthMin = 1;
    long long m_draftDepthMax = 1;
    QHash<long long, QString> m_calibratedPrompts;
    QHash<long long, long long> m_calibratedPromptTargets;
    QHash<long long, long long> m_calibratedPromptTokens;
};

// --- suite -------------------------------------------------------------------------
struct BenchmarkSuiteJob {
    QString key;
    QString label;
    QString performanceTarget;
    std::shared_ptr<BenchmarkRunner> runner;
    Json metadata = Json::object(); // JSON-safe metadata (model_key, model_path, ...)
    // Non-JSON job context for the caller (e.g. the SystemInfo); opaque here.
    std::shared_ptr<void> context;
};

struct BenchmarkSuiteJobResult {
    BenchmarkSuiteJob job;
    std::optional<BenchmarkResult> result;
    QString error;
    bool valid() const { return result.has_value() && error.isEmpty(); }
};

struct BenchmarkSuiteResult {
    QList<BenchmarkSuiteJobResult> jobs;
    double elapsedS = 0.0;
    int plannedJobs = 0;
    QString stopReason;
    bool stoppedEarly() const { return !stopReason.isEmpty(); }
};

class BenchmarkSuiteRunner {
public:
    // A checkpoint that throws BenchmarkFailure stops the suite (fail path).
    using Checkpoint = std::function<void(const BenchmarkSuiteJobResult &)>;
    explicit BenchmarkSuiteRunner(QList<BenchmarkSuiteJob> jobs, ProgressCallback progress = {},
                                  Checkpoint checkpoint = {});

    void setProgress(ProgressCallback progress) { m_progress = std::move(progress); }
    void setCheckpoint(Checkpoint checkpoint) { m_checkpoint = std::move(checkpoint); }
    const QList<BenchmarkSuiteJob> &jobs() const { return m_jobs; }
    // Replaces job.runner->run() (tests only).
    void setJobRunHook(std::function<BenchmarkResult(BenchmarkSuiteJob &)> hook) { m_runHook = std::move(hook); }

    BenchmarkSuiteResult run(); // throws BenchmarkCancelled / BenchmarkFailure
    void cancel();
    void stopAfterPerformanceMode() { m_stopAfterMode = true; }
    void stopAfterModel() { m_stopAfterModel = true; }
    static QString jobModelKey(const BenchmarkSuiteJob &job);

private:
    QList<BenchmarkSuiteJob> m_jobs;
    ProgressCallback m_progress;
    Checkpoint m_checkpoint;
    std::function<BenchmarkResult(BenchmarkSuiteJob &)> m_runHook;
    std::atomic<bool> m_cancel{false};
    std::atomic<bool> m_stopAfterMode{false};
    std::atomic<bool> m_stopAfterModel{false};
    std::mutex m_activeLock;
    std::shared_ptr<BenchmarkRunner> m_active;
};

} // namespace autotuner::tuning::bench
