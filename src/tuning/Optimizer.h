#pragma once
// Advanced optimization (native-only): an adaptive search on top of the
// performance test. It looks for the best *tested and confirmed* candidate for
// one model on this machine inside the user's limits:
//
//   baseline -> builds -> llama.cpp's own MoE automatic -> placement -> MoE cache -> threads / batches -> KV
//   -> speculation -> (load mode, priority) -> alternating confirmation
//
// Every candidate goes through the launch path of the normal start
// (prepareBenchmarkLaunch). Duplicates are removed after that resolution, so
// what is compared, shown and saved are the settings that were really used.
//
// UI-independent and blocking; it runs on a worker thread. Processes, HTTP,
// clock, memory readings and whole server sessions can be replaced in tests.
// The classic performance test (Benchmark.h) is untouched by all of this.

#include "tuning/Benchmark.h"
#include "tuning/ComputeConfig.h"
#include "tuning/MoeFit.h"

#include <QHash>
#include <QList>
#include <QMap>
#include <QSet>
#include <QString>
#include <QStringList>

#include <atomic>
#include <functional>
#include <memory>
#include <optional>
#include <set>

namespace autotuner::tuning::opt {

inline constexpr int kOptimizerSchema = 1;        // stored dataset
inline constexpr int kOptimizerSearchVersion = 2; // search strategy

enum class SearchMode { Quick, Balanced, MaxPerformance, Deep };
enum class SearchGoal { ResponseTime, Throughput };
QString searchModeName(SearchMode mode); // quick | balanced | max | deep
SearchMode searchModeFromName(const QString &name);
QString searchGoalName(SearchGoal goal); // response | throughput

// ---------------------------------------------------------------------------
// Central, configurable defaults. Nothing here is a recommended server
// setting: these are budgets and the grid steps of the search. A JSON file
// `optimizer_defaults.json` in the data folder may override single keys.

struct ModeBudget {
    int finalists = 2;         // confirmed besides the baseline
    int rounds = 2;            // alternating confirmation rounds
    int samplesPerRound = 2;   // per load, round and finalist
    int maxRounds = 4;         // extra rounds when results scatter
    int exploreSamples = 1;    // per load while searching
    int draftPMinSteps = 2;    // how many p-min values are combined with n-max
    double budgetMinutes = 60; // suggested time budget
};

struct SearchDefaults {
    ModeBudget quick{1, 2, 2, 3, 1, 1, 20};
    ModeBudget balanced{2, 2, 2, 4, 1, 2, 90};
    ModeBudget max{3, 3, 2, 5, 1, 3, 150};
    ModeBudget deep{4, 4, 2, 6, 2, 3, 300};
    QList<double> cacheFactors{0.5, 0.75, 1.25, 1.5};
    QList<double> placementFractions{0.0625, 0.125}; // share of the layer count
    QList<long long> draftDepths{1, 2, 3, 5};
    QList<double> draftPMins{0.0, 0.5, 0.75};
    QList<long long> contextDepths{4096, 32768, 131072};
    double nearCapacityShare = 0.95;
    long long templateReserveTokens = 128;
    int minConfirmSamples = 3;
    double tolerance = 0.01;         // equivalence floor when ranking
    double exploreTolerance = 0.02;  // a stage winner must beat this
    double maxSpread = 0.35;         // (max - min) / max of the inliers
    double outlierShare = 0.25;      // more outliers than this: not confirmed
    double confirmReserveShare = 0.4; // of the budget, kept for the confirmation
    double memoryIntervalS = 1.0;
    double startupTimeoutS = 300.0;
    double requestTimeoutS = 900.0;
    long long vramReserveMib = 1024;
    double maxRamPercent = 90.0;
    // Only for the runtime estimate before anything was measured.
    double assumedLoadGbPerS = 1.0;
    double assumedPromptTps = 400.0;
    double assumedGenerationTps = 20.0;

    const ModeBudget &budget(SearchMode mode) const;
    void apply(const Json &overrides); // unknown or invalid keys are ignored
    static SearchDefaults load();      // built-in values + optional user file
};

// ---------------------------------------------------------------------------
// Request

struct LoadProfile {
    QString id;
    QString label;
    QString kind = QStringLiteral("chat"); // chat | code | document
    long long promptTokens = 4096;
    long long outputTokens = 256;
    double weight = 1.0;
    bool required = true;
    bool reusePrefix = false; // own scenario, never part of the ranking
    Json toJson() const;
};

struct ResolvedLoad {
    LoadProfile load;
    bool valid = true;
    QString reason; // why it cannot run
};
// Loads that do not fit are marked with a reason, never shortened.
QList<ResolvedLoad> resolveLoads(const QList<LoadProfile> &loads, long long ctxPerSlot, long long templateReserve);
// profile: chat | code | document | mixed. Levels above the capacity are left out.
QList<LoadProfile> defaultLoads(const QString &profile, SearchMode mode, long long ctxPerSlot, const SearchDefaults &d);

struct ParameterLock {
    QString key;    // a key of effectiveSettings(), e.g. "threads"
    QString value;  // shown to the user
    QString origin; // where the value comes from ("Expert settings", "Extra CLI flags", ...)
};

// One server binary with everything the launch path needs.
struct BuildSpec {
    QString id;
    QString label;
    QString version;
    QString backend;
    bool current = false;
    bench::BenchmarkRunnerOptions options; // model, profile, baseConfig, system, draft ...
    // For re-planning placement and KV on the worker. Unset: values are set
    // directly on the base configuration.
    std::optional<ComputeArgs> compute;
    QString incompatible; // known before the start
};

struct OptimizerRequest {
    SearchMode mode = SearchMode::Balanced;
    SearchGoal goal = SearchGoal::ResponseTime;
    std::optional<double> targetTps;
    long long minCtxPerSlot = 0;
    double vramReserveMib = 1024; // on every GPU
    double maxRamPercent = 90.0;
    QStringList allowedCacheK; // empty: only the current type
    QStringList allowedCacheV;
    QList<ParameterLock> locks;
    double budgetS = 3600.0;
    QList<LoadProfile> loads;
    QList<BuildSpec> builds; // the current build first
    bool testPriority = false;
    bool testLoadModes = false;
    SearchDefaults defaults;

    bool locked(const QString &key) const;
    const ParameterLock *lock(const QString &key) const;
    Json toJson() const;
};

// ---------------------------------------------------------------------------
// Effective settings (parsed from the final argument list)

// threads, batch_threads, batch, ubatch, ctx, parallel, ngl, n_cpu_moe,
// cache_k, cache_v, flash_attn, moe_device_cache, moe_host_cache, load_mode,
// lazy_mode, spec_type, draft_n_max, draft_p_min, moe_fit (strings; absent = not passed)
QMap<QString, QString> effectiveSettings(const QStringList &command);
// The search parameter a flag belongs to, "" when it is none of them.
QString parameterForFlag(const QString &flag);
// Keys present in a free list of arguments.
QStringList parametersInArguments(const QStringList &arguments);
QString parameterLabel(const QString &key); // English source text
// Order for tables and lock lists.
const QStringList &parameterKeys();

// API keys, tokens and credential files replaced by <redacted>.
QStringList redactedArguments(const QStringList &arguments);
QString quotedCommand(const QStringList &arguments); // for copy & paste

// path, size and time of the binary, its version, its options and the
// libraries next to it. The build number alone proves nothing.
Json buildFingerprint(const QString &binary);
Json fileIdentity(const QString &path);
Json hardwareIdentity(const hardware::SystemInfo &system, const QString &driver);
// Model, projector, drafter, PLE / Engram table and LoRA adapters (with scale).
Json modelIdentity(const bench::BenchmarkRunnerOptions &options);

// ---------------------------------------------------------------------------
// Measurements

struct OptSample {
    QString loadId;
    QString measurementId; // unique per server session
    QString phase;         // explore | confirm
    double promptTps = 0.0;
    double generationTps = 0.0;
    long long promptTokens = 0;
    long long generatedTokens = 0;
    long long cachedTokens = 0;
    std::optional<double> ttftS;
    double responseS = 0.0;
    long long draftTokens = 0;
    long long draftAccepted = 0;
    QString discarded; // reason; empty = valid
    Json toJson() const;
    static OptSample fromJson(const Json &j);
};

struct DeviceMemory {
    QString name;
    long long totalMb = 0;
    long long freeMb = 0;
    long long startFreeMb = 0; // before the server was started
};
struct MemoryReading {
    double ramTotalGb = 0.0; // 0 = not available
    double ramFreeGb = 0.0;
    QList<DeviceMemory> devices; // empty = not available
    QString ramSource;
    QString vramSource;
};
struct MemorySummary {
    int readings = 0;
    double intervalS = 0.0;
    double ramTotalGb = 0.0;
    double ramMaxUsedGb = 0.0;
    QList<DeviceMemory> devices; // freeMb = lowest value seen
    QString ramSource;
    QString vramSource;

    bool ramMeasured() const { return readings > 0 && ramTotalGb > 0.0; }
    bool vramMeasured() const { return readings > 0 && !devices.isEmpty(); }
    double ramMaxPercent() const { return ramTotalGb > 0 ? 100.0 * ramMaxUsedGb / ramTotalGb : 0.0; }
    std::optional<long long> minFreeVramMb() const;
    void add(const MemoryReading &r);
    void merge(const MemorySummary &o);
    Json toJson() const;
    static MemorySummary fromJson(const Json &j);
};

struct LoadStats {
    QString loadId;
    int valid = 0;
    int discarded = 0;
    int outliers = 0;
    double promptTps = 0.0; // medians
    double generationTps = 0.0;
    double responseS = 0.0;
    std::optional<double> ttftS;
    double promptTokens = 0.0;
    double generatedTokens = 0.0;
    double spread = 0.0;      // (max - min) / max over all valid samples
    double inlierSpread = 0.0;
    double relativeMad = 0.0; // 1.4826 * MAD / median (generation rate)
    std::optional<double> draftAcceptance; // unset without proposals
    Json toJson() const;
};
LoadStats loadStats(const QList<OptSample> &samples, const QString &loadId, const QString &phase = {});
// Enough valid samples, few outliers, bounded spread. `why` gets the refusal.
bool statsStable(const LoadStats &s, const SearchDefaults &d, QString *why = nullptr);

// Differences from the base configuration, in search parameters.
struct Tuning {
    std::optional<long long> threads, batchThreads, batch, ubatch, ngl, nCpuMoe;
    std::optional<QString> cacheK, cacheV;
    std::optional<bool> flashAttn;
    std::optional<QString> moeMode; // auto | manual | off | native
    std::optional<long long> moeDeviceMib, moeHostMib;
    std::optional<bool> speculation;
    std::optional<long long> draftNMax;
    std::optional<double> draftPMin;
    std::optional<QString> loadMode;
    std::optional<QString> priority;

    Tuning with(const Tuning &o) const; // o wins
    bool replans() const { return ngl || nCpuMoe || cacheK || cacheV || flashAttn; }
    Json toJson() const;
};

enum class CandidateState { Provisional, Confirmed, Skipped, Failed };
QString candidateStateName(CandidateState s);

struct OptCandidate {
    QString id;
    QString label;
    QString buildId;
    QString stage; // baseline | safe | build | native | placement | cache | threads | batch | kv | speculation | load | priority
    Tuning tuning;
    TunedConfig config; // effective (after the launch-time resolution)
    QStringList command;
    QMap<QString, QString> effective;
    QString fingerprint;
    QStringList notes;
    QStringList alsoRequested; // labels that resolved to the same command
    CandidateState state = CandidateState::Provisional;
    QString reason;
    QString errorKind; // memory | limit | timeout | incompatible | lock | start | request | unstable
    QStringList logTail;
    QList<OptSample> samples;
    QList<double> startups;
    QList<double> firstRequests;
    MemorySummary memory;
    long long ctxPerSlot = 0;
    bool ctxFromServer = false;
    QString priorityEffective;
    bool limitsVerified = false; // measured, not estimated
    QString limitNote;
    bool resumed = false;
    MoeFitReport moeFit; // native MoE mode: what llama.cpp picked

    bool failed() const { return state == CandidateState::Failed || state == CandidateState::Skipped; }
    Json toJson(const QList<LoadProfile> &loads) const;
};

// Weighted results over loads (weights are normalised).
double weightedGenerationTps(const QList<std::pair<LoadStats, double>> &items);
double weightedResponseS(const QList<std::pair<LoadStats, double>> &items);

// ---------------------------------------------------------------------------
// One server start

struct SessionRequest {
    QString candidateId;
    QString measurementId;
    QString phase;
    const BuildSpec *build = nullptr;
    const OptCandidate *candidate = nullptr;
    QList<LoadProfile> loads;
    int samples = 1;
    bool enforceLimits = true;
};
struct SessionResult {
    QList<OptSample> samples;
    std::optional<double> startupS;
    std::optional<double> firstRequestS;
    MemorySummary memory;
    long long ctxPerSlot = 0; // 0 = the server does not tell
    QString priorityEffective;
    QString error;
    QString errorKind;
    QStringList logTail;
    QStringList notes;
    MoeFitReport moeFit;
};

struct OptimizerProgress {
    QString phase;
    QString message;
    int done = 0;
    int planned = 0;
    double elapsedS = 0.0;
    double remainingBudgetS = 0.0;
    double estimatedRemainingS = 0.0;
    bool measuredEstimate = false; // false: assumption before the first measurement
};

struct PlannedStep {
    QString stage;
    QString buildId;
    QString label;
    int sessions = 1;
};
struct OptimizerPlan {
    QStringList conflicts; // the search must not start
    QStringList warnings;
    QList<ResolvedLoad> loads;
    QList<PlannedStep> steps;
    QList<std::pair<QString, QString>> skipped; // option, reason
    int sessions = 0;
    double estimateS = 0.0;
};

class OptimizerRunner {
public:
    struct Hooks {
        bench::ProcessFactory processFactory;
        std::optional<RuntimeProbe> runtimeProbe;
        std::function<int()> freePort;
        std::function<qint64()> pid;
        std::function<double()> monotonic;
        std::function<MemoryReading(const hardware::SystemInfo &)> memory;
        std::function<QString(qint64, const QString &)> setPriority;
        std::function<QStringList()> priorities; // values that can be tested here
        std::function<bench::BenchmarkLaunch(const BuildSpec &, const TunedConfig &, int port, const QString &alias)> prepare;
        std::function<SessionResult(const SessionRequest &)> session; // replaces a whole server session
        std::function<Json(const QString &)> buildFingerprint;
        std::function<QString()> driver;
        std::function<QList<int>()> coreClasses;
        std::function<int()> usableCores;
    };

    explicit OptimizerRunner(OptimizerRequest request, Hooks hooks = {});
    ~OptimizerRunner();

    // Checks and preview; starts --help / --version probes but no model.
    OptimizerPlan plan();
    // Uses samples of an interrupted run with the same identity key.
    bool resumeFrom(const Json &record);
    // Never throws for measurement problems: the record says what happened.
    // Throws BenchmarkFailure only when the request itself is contradictory.
    Json run();
    void cancel(); // thread-safe
    bool cancelled() const { return m_cancel.load(); }

    void setProgress(std::function<void(const OptimizerProgress &)> f) { m_progress = std::move(f); }
    // Called after every server session with a complete, consistent record.
    void setCheckpoint(std::function<void(const Json &)> f) { m_checkpoint = std::move(f); }

    const OptimizerRequest &request() const { return m_r; }
    QString identityKey();
    Json record() const; // current state
    const QList<std::shared_ptr<OptCandidate>> &candidates() const { return m_candidates; }
    // Effective configuration of a candidate, with the unredacted arguments.
    std::optional<TunedConfig> configOf(const QString &candidateId) const;

private:
    using CandidatePtr = std::shared_ptr<OptCandidate>;
    struct Proposal {
        QString stage;
        QString label;
        Tuning tuning;
    };

    double now() const;
    void checkStop() const; // throws BenchmarkCancelled / BenchmarkBudgetExhausted
    RuntimeProbe probe() const;
    QSet<QString> flagsOf(const BuildSpec &build) const;
    const BuildSpec *buildById(const QString &id) const;
    long long plannedCtxPerSlot(const TunedConfig &cfg, const QStringList &command) const;

    QStringList stagesFor(SearchMode mode) const;
    QList<Proposal> proposals(const QString &stage, const BuildSpec &build, const OptCandidate &incumbent);
    void skip(const QString &option, const QString &reason);
    void limitation(const QString &text);
    void resetSearch();
    MemoryReading currentMemory(const BuildSpec &build) const;
    TunedConfig materialize(const BuildSpec &build, const Tuning &tuning) const;
    // Re-plans the base of the current build for another build.
    TunedConfig baseFor(const BuildSpec &build) const;
    CandidatePtr prepare(const BuildSpec &build, const Proposal &p, bool baseline = false);
    CandidatePtr seedFor(const BuildSpec &build);
    CandidatePtr safeStart(const BuildSpec &first);
    QString lockViolation(const OptCandidate &c) const;
    QString estimatedLimitViolation(const BuildSpec &build, const OptCandidate &c) const;
    // "" inside the limits. Only GPUs the server really occupies are judged.
    QString measuredLimitViolation(const MemorySummary &m) const;
    void verifyLimits(const BuildSpec &build, OptCandidate &c) const;

    void measure(const BuildSpec &build, const CandidatePtr &c, const QList<LoadProfile> &loads, int samples,
                 const QString &phase, bool baseline);
    SessionResult runSession(const SessionRequest &request);
    void absorb(OptCandidate &c, const SessionResult &s) const;
    CandidatePtr runStage(const QString &stage, const BuildSpec &build, const CandidatePtr &incumbent);
    void exploreBuild(const BuildSpec &build, const CandidatePtr &seed, double deadline);
    bool takeResumed(const BuildSpec &build, OptCandidate &c, bool baseline);
    void confirm();
    void judgeConfirmation(const QList<CandidatePtr> &order) const;
    void select();

    QList<LoadProfile> exploreLoads(const QString &stage) const;
    QList<LoadProfile> rankedLoads() const; // the ones that count
    QList<std::pair<LoadStats, double>> weighted(const OptCandidate &c, const QList<LoadProfile> &loads,
                                                 const QString &phase = {}) const;
    bool reachesTarget(const OptCandidate &c, const QList<LoadProfile> &loads, const QString &phase = {}) const;
    // > 1: a is better than b by that factor; 0 when a has no complete data.
    double advantage(const OptCandidate &a, const OptCandidate &b, const QList<LoadProfile> &loads,
                     const QString &phase = {}) const;
    double noise(const OptCandidate &c, const QList<LoadProfile> &loads, const QString &phase = {}) const;
    static double reserveOf(const OptCandidate &c); // MiB
    Json targetJson(const OptCandidate &c) const;
    Json comparisonJson(const OptCandidate &base, const OptCandidate &best) const;
    Json buildComparisonJson() const;

    QString promptFor(const BuildSpec &build, int port, const LoadProfile &load, long long *count, QStringList *notes,
                      const std::function<bool()> &abort, const QList<std::pair<QByteArray, QByteArray>> &headers);
    double sessionEstimateS() const;
    void emitProgress(const QString &phase, const QString &message);
    void saveCheckpoint();

    OptimizerRequest m_r;
    Hooks m_hooks;
    std::function<void(const OptimizerProgress &)> m_progress;
    std::function<void(const Json &)> m_checkpoint;
    std::atomic<bool> m_cancel{false};

    QList<LoadProfile> m_loads; // valid ones
    QList<ResolvedLoad> m_resolved;
    QList<CandidatePtr> m_candidates;
    QHash<QString, CandidatePtr> m_byFingerprint;
    QList<std::pair<QString, QString>> m_skipped;
    QHash<QString, TunedConfig> m_bases; // build id -> base
    QHash<QString, CandidatePtr> m_bestOfBuild;
    QHash<QString, CandidatePtr> m_identicalOfBuild;
    QHash<QString, double> m_vramCorrectionGb; // build id -> measured minus estimated use
    QList<CandidatePtr> m_reserveCandidates;
    CandidatePtr m_baseline;
    CandidatePtr m_safe;
    QString m_recommended;
    QString m_bestReason;
    QString m_status = QStringLiteral("running");
    QString m_statusReason;
    QStringList m_limitations;
    Json m_identity = Json::object();
    QString m_identityKey;
    QString m_runId;
    QString m_startedAt;
    Json m_resume;
    double m_started = 0.0;
    double m_deadline = 0.0;      // whole run
    double m_stageDeadline = 0.0; // current exploration share
    QList<double> m_sessionTimes;
    int m_done = 0;
    int m_planned = 0;
    int m_measurement = 0;
    int m_candidateCounter = 0;
    mutable MemoryReading m_memoryNow;
    mutable QString m_memoryBuild;
    mutable double m_memoryAt = 0.0;
    struct Prompt {
        QString text;
        QHash<QString, long long> tokens; // per build
    };
    QHash<QString, Prompt> m_prompts;
};

// ---------------------------------------------------------------------------
// Storage: one versioned file per run, written atomically, independent of the
// classic records (schema 4 / search schema 6), which are never touched.

class OptimizerStore {
public:
    static QString directory();
    static bool save(const Json &record, QString *error = nullptr);
    static std::optional<Json> load(const QString &runId);
    // Newest first; unreadable or newer-schema files are left alone.
    static QList<Json> list(const QString &modelPath = {});
    static std::optional<Json> resumable(const QString &identityKey);
    static bool remove(const QString &runId);
    static void prune(int keep = 40);
};

// What has to match before a confirmed result may be used again. Returns the
// differences (empty = still confirmed).
QStringList identityDifferences(const Json &storedIdentity, const Json &currentIdentity, const QString &buildId);

// The confirmed configuration for later starts: cache sizes that were decided
// for the measured start are fixed instead of planned again.
TunedConfig relaunchConfig(const TunedConfig &confirmed);
TunedConfig relaunchConfigFromJson(const Json &stored);
// "Threads: 8 -> 6" for every differing search parameter.
QStringList effectiveDifferences(const QMap<QString, QString> &confirmed, const QMap<QString, QString> &now);
// The search parameters of a configuration as shown in lock lists.
QMap<QString, QString> configuredSettings(const TunedConfig &config);

} // namespace autotuner::tuning::opt
