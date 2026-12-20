// Advanced optimization, search side: search space, planning, server sessions,
// confirmation and selection. Data types and storage are in OptimizerModel.cpp.

#include "tuning/Optimizer.h"
#include "tuning/OptimizerDetail.h"

#include "hardware/HostProbes.h"
#include "llama/LlamaRuntime.h"
#include "tuning/CommandBuilder.h"
#include "tuning/KvCacheTypes.h"
#include "tuning/MoeDiskCache.h"
#include "tuning/Placement.h" // pyFixed, pyRound

#include <QCoreApplication>
#include <QDateTime>
#include <QFile>
#include <QHostAddress>
#include <QTcpServer>
#include <QUuid>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <limits>
#include <mutex>
#include <thread>

namespace autotuner::tuning::opt {

using namespace detail;
using bench::BenchmarkBudgetExhausted;
using bench::BenchmarkCancelled;
using bench::BenchmarkCandidate;
using bench::BenchmarkFailure;

namespace {

const QString kExplore = QStringLiteral("explore");
const QString kConfirm = QStringLiteral("confirm");
constexpr double kReserveStepMib = 128.0; // smaller differences in free memory are no argument
constexpr double kInf = std::numeric_limits<double>::infinity();

QString nowIso()
{
    return QDateTime::currentDateTimeUtc().toString(QStringLiteral("yyyy-MM-ddTHH:mm:ss")) + QStringLiteral("+00:00");
}

bool isMemoryError(const QString &text)
{
    static const QStringList marks{
        QStringLiteral("out of memory"),       QStringLiteral("outofdevicememory"),
        QStringLiteral("outofhostmemory"),     QStringLiteral("out_of_memory"),
        QStringLiteral("failed to allocate"),  QStringLiteral("unable to allocate"),
        QStringLiteral("bad_alloc"),           QStringLiteral("insufficient memory"),
        QStringLiteral("not enough memory"),   QStringLiteral("cannot allocate memory")};
    const QString t = text.toLower();
    return std::any_of(marks.begin(), marks.end(), [&t](const QString &m) { return t.contains(m); });
}

// Value that follows one of `flags` (or "flag=value"); nullopt when absent.
std::optional<QString> argValue(const QStringList &cmd, const QStringList &flags)
{
    for (qsizetype i = 1; i < cmd.size(); ++i) {
        if (flags.contains(cmd[i]))
            return cmd.value(i + 1);
        const qsizetype eq = cmd[i].indexOf(QLatin1Char('='));
        if (eq > 0 && flags.contains(cmd[i].left(eq)))
            return cmd[i].mid(eq + 1);
    }
    return std::nullopt;
}

void setArgValue(QStringList &cmd, const QStringList &flags, const QString &value)
{
    for (qsizetype i = 1; i + 1 < cmd.size(); ++i)
        if (flags.contains(cmd[i])) {
            cmd[i + 1] = value;
            return;
        }
}

const QStringList kAliasFlags{QStringLiteral("-a"), QStringLiteral("--alias")};
const QStringList kPortFlags{QStringLiteral("--port")};
const QStringList kHostFlags{QStringLiteral("--host")};

// Everything that identifies *what* is run, without port, alias and host.
QString commandFingerprint(const QStringList &cmd, const QList<std::pair<QString, QString>> &env, const QString &priority,
                           const QString &buildKey)
{
    QStringList parts{buildKey};
    for (qsizetype i = 1; i < cmd.size(); ++i) {
        if (kAliasFlags.contains(cmd[i]) || kPortFlags.contains(cmd[i]) || kHostFlags.contains(cmd[i])) {
            ++i;
            continue;
        }
        parts << cmd[i];
    }
    for (const auto &[k, v] : env)
        parts << QStringLiteral("env:") + k + QLatin1Char('=') + v;
    if (!priority.isEmpty())
        parts << QStringLiteral("priority:") + priority;
    return sha(parts.join(QChar(0x1f)).toUtf8()).left(24);
}

// Files and overrides that must be the same in every comparable run.
QMap<QString, QStringList> requiredParts(const QStringList &cmd)
{
    static const QHash<QString, QString> keys{
        {QStringLiteral("--ple"), QStringLiteral("--ple")},
        {QStringLiteral("--shard"), QStringLiteral("--ple")},
        {QStringLiteral("--mmproj"), QStringLiteral("--mmproj")},
        {QStringLiteral("-mm"), QStringLiteral("--mmproj")},
        {QStringLiteral("--lora"), QStringLiteral("--lora")},
        {QStringLiteral("--lora-scaled"), QStringLiteral("--lora")},
        {QStringLiteral("--override-kv"), QStringLiteral("--override-kv")},
        {QStringLiteral("--chat-template"), QStringLiteral("--chat-template")},
        {QStringLiteral("--chat-template-file"), QStringLiteral("--chat-template-file")},
        {QStringLiteral("-m"), QStringLiteral("--model")},
        {QStringLiteral("--model"), QStringLiteral("--model")}};
    QMap<QString, QStringList> out;
    for (qsizetype i = 1; i < cmd.size(); ++i) {
        const auto it = keys.constFind(cmd[i].section(QLatin1Char('='), 0, 0));
        if (it != keys.constEnd())
            out[*it] << (cmd[i].contains(QLatin1Char('=')) ? cmd[i].section(QLatin1Char('='), 1) : cmd.value(i + 1));
    }
    for (QStringList &v : out)
        v.sort();
    return out;
}

// Deterministic texts; nothing is read from chats or files.
QString syntheticPrompt(const QString &kind, long long targetTokens)
{
    if (kind != QLatin1String("code") && kind != QLatin1String("document"))
        return bench::fixedPrompt(targetTokens, 0);
    static const char *const nouns[] = {"queue", "ledger", "sensor", "parser", "archive", "router", "planner", "index"};
    static const char *const verbs[] = {"updates", "validates", "merges", "filters",
                                        "records", "splits",    "orders", "checks"};
    const bool code = kind == QLatin1String("code");
    QStringList lines;
    long long estimated = 0;
    for (long long i = 0; estimated < std::max<long long>(1, targetTokens); ++i) {
        const QString n = QString::fromLatin1(nouns[i % 8]);
        const QString v = QString::fromLatin1(verbs[(i / 8 + i) % 8]);
        const QString m = QString::fromLatin1(nouns[(i * 5 + 3) % 8]);
        if (code)
            lines << QStringLiteral("int %1_%2(const std::vector<int> &input, int limit) {\n    int total = %3;\n"
                                    "    for (int value : input)\n        if (value < limit)\n"
                                    "            total += value * %4;\n    return total;\n}\n")
                         .arg(n)
                         .arg(i)
                         .arg((i * 37) % 101)
                         .arg((i % 9) + 1);
        else
            lines << QStringLiteral("Section %1. The %2 %3 the %4 before the next step begins. In case %5 the previous "
                                    "value stays valid, and the report lists the reason, the date and the owner.")
                         .arg(i + 1)
                         .arg(n, v, m)
                         .arg((i * 13) % 211);
        estimated += code ? 62 : 38;
    }
    return lines.join(QLatin1Char('\n'));
}

Json parseJson(const QByteArray &bytes)
{
    return Json::parse(bytes.constData(), bytes.constData() + bytes.size(), nullptr, false);
}

} // namespace

// =============================================================================
// Setup

OptimizerRunner::OptimizerRunner(OptimizerRequest request, Hooks hooks) : m_r(std::move(request)), m_hooks(std::move(hooks))
{
    if (!m_hooks.processFactory)
        m_hooks.processFactory = bench::makeServerProcess;
    if (!m_hooks.freePort)
        m_hooks.freePort = [] {
            QTcpServer server;
            if (!server.listen(QHostAddress::LocalHost, 0))
                throw BenchmarkFailure("no free loopback port");
            return int(server.serverPort());
        };
    if (!m_hooks.pid)
        m_hooks.pid = [] { return QCoreApplication::applicationPid(); };
    if (!m_hooks.monotonic)
        m_hooks.monotonic = [] {
            using namespace std::chrono;
            return duration<double>(steady_clock::now().time_since_epoch()).count();
        };
    if (!m_hooks.memory)
        m_hooks.memory = [](const hardware::SystemInfo &system) {
            MemoryReading r;
            if (const auto vm = hardware::memoryStatus()) {
                r.ramTotalGb = double(vm->totalBytes) / (1024.0 * 1024.0 * 1024.0);
                r.ramFreeGb = double(vm->availableBytes) / (1024.0 * 1024.0 * 1024.0);
                r.ramSource = QStringLiteral("operating system");
            }
            for (const auto &g : hardware::sampleGpuMemory(system.gpus, &r.vramSource))
                r.devices << DeviceMemory{g.name, g.totalVramMb, g.freeVramMb, 0};
            return r;
        };
    if (!m_hooks.setPriority)
        m_hooks.setPriority = [](qint64 pid, const QString &p) { return hardware::setProcessPriority(pid, p); };
    if (!m_hooks.priorities)
        m_hooks.priorities = [] {
#ifdef Q_OS_WIN
            return QStringList{QStringLiteral("normal"), QStringLiteral("above_normal"), QStringLiteral("high")};
#else
            return QStringList{};
#endif
        };
    if (!m_hooks.prepare)
        m_hooks.prepare = [this](const BuildSpec &b, const TunedConfig &cfg, int port, const QString &alias) {
            return bench::prepareBenchmarkLaunch(b.options, cfg, port, alias, probe());
        };
    if (!m_hooks.buildFingerprint)
        m_hooks.buildFingerprint = opt::buildFingerprint;
    if (!m_hooks.driver)
        m_hooks.driver = [] { return hardware::gpuDriverVersion(); };
    if (!m_hooks.coreClasses)
        m_hooks.coreClasses = [] { return hardware::cpuCoreClasses(); };
    if (!m_hooks.usableCores)
        m_hooks.usableCores = [] { return hardware::usableLogicalCores(); };
    m_startedAt = nowIso();
    m_runId = QDateTime::currentDateTimeUtc().toString(QStringLiteral("yyyyMMdd-HHmmsszzz-"))
              + QUuid::createUuid().toString(QUuid::Id128).left(8);
}

OptimizerRunner::~OptimizerRunner() = default;

void OptimizerRunner::cancel()
{
    m_cancel = true;
}

double OptimizerRunner::now() const
{
    return m_hooks.monotonic();
}

void OptimizerRunner::checkStop() const
{
    if (m_cancel.load())
        throw BenchmarkCancelled("Advanced optimization cancelled");
    const double t = now();
    if ((m_deadline > 0 && t >= m_deadline) || (m_stageDeadline > 0 && t >= m_stageDeadline))
        throw BenchmarkBudgetExhausted("time budget reached");
}

RuntimeProbe OptimizerRunner::probe() const
{
    return m_hooks.runtimeProbe ? *m_hooks.runtimeProbe : RuntimeProbe::native();
}

QSet<QString> OptimizerRunner::flagsOf(const BuildSpec &build) const
{
    return probe().supportedFlags(build.options.runtimeBinary).value_or(QSet<QString>{});
}

const BuildSpec *OptimizerRunner::buildById(const QString &id) const
{
    for (const BuildSpec &b : m_r.builds)
        if (b.id == id)
            return &b;
    return nullptr;
}

MemoryReading OptimizerRunner::currentMemory(const BuildSpec &build) const
{
    // One reading serves a burst of checks; vendor tools take a moment each.
    if (m_memoryBuild != build.id || now() - m_memoryAt > 3.0 || now() < m_memoryAt) {
        m_memoryNow = m_hooks.memory(build.options.system.value_or(hardware::SystemInfo{}));
        m_memoryBuild = build.id;
        m_memoryAt = now();
    }
    return m_memoryNow;
}

long long OptimizerRunner::plannedCtxPerSlot(const TunedConfig &cfg, const QStringList &cmd) const
{
    const QMap<QString, QString> eff = effectiveSettings(cmd);
    const QString c = eff.value(QStringLiteral("ctx")), p = eff.value(QStringLiteral("parallel"));
    const long long ctx = c.isEmpty() ? cfg.ctx : c.toLongLong();
    const long long slotCount = std::max<long long>(1, p.isEmpty() ? cfg.nParallel : p.toLongLong());
    const bool unified = cmd.contains(QStringLiteral("--kv-unified")) || cmd.contains(QStringLiteral("-kvu"));
    return unified ? ctx : ctx / slotCount;
}

QString OptimizerRunner::identityKey()
{
    if (!m_identityKey.isEmpty() || m_r.builds.isEmpty())
        return m_identityKey;
    Json builds = Json::object();
    for (const BuildSpec &b : m_r.builds)
        builds[b.id.toStdString()] = m_hooks.buildFingerprint(b.options.runtimeBinary);
    const BuildSpec &first = m_r.builds.first();
    m_identity = Json::object();
    m_identity["model"] = modelIdentity(first.options);
    m_identity["builds"] = builds;
    m_identity["hardware"] = hardwareIdentity(first.options.system.value_or(hardware::SystemInfo{}), m_hooks.driver());
    Json request = m_r.toJson();
    request.erase("budget_s"); // more time may continue the same search
    Json key = Json::object();
    key["schema"] = kOptimizerSchema;
    key["search"] = kOptimizerSearchVersion;
    key["identity"] = m_identity;
    key["request"] = request;
    key["ctx"] = first.options.baseConfig.ctx;
    key["parallel"] = first.options.baseConfig.nParallel;
    key["extras"] = strings(first.options.baseConfig.extraCliFlags);
    m_identityKey = sha(QByteArray::fromStdString(key.dump(-1, ' ', false, Json::error_handler_t::replace))).left(32);
    return m_identityKey;
}

void OptimizerRunner::skip(const QString &option, const QString &reason)
{
    for (const auto &[o, r] : m_skipped)
        if (o == option && r == reason)
            return;
    m_skipped.append({option, reason});
}

void OptimizerRunner::limitation(const QString &text)
{
    if (!m_limitations.contains(text))
        m_limitations << text;
}

QStringList OptimizerRunner::stagesFor(SearchMode mode) const
{
    const QString placement = QStringLiteral("placement"), cache = QStringLiteral("cache"), threads = QStringLiteral("threads"),
                  batch = QStringLiteral("batch"), refine = QStringLiteral("batch_refine"), kv = QStringLiteral("kv"),
                  spec = QStringLiteral("speculation");
    QStringList s;
    switch (mode) {
    case SearchMode::Quick: s = {threads, batch, spec}; break;
    case SearchMode::Balanced: s = {placement, cache, threads, batch, kv, spec}; break;
    case SearchMode::MaxPerformance: s = {placement, cache, threads, batch, refine, kv, placement, spec}; break;
    // The second pass looks for interactions from the then best combination.
    case SearchMode::Deep: s = {placement, cache, threads, batch, refine, kv, placement, cache, spec, threads, refine, spec}; break;
    }
    // llama.cpp's own choice first: the later stages refine it when it is ahead.
    s.prepend(QStringLiteral("native"));
    if (m_r.testLoadModes)
        s << QStringLiteral("load");
    if (m_r.testPriority)
        s << QStringLiteral("priority");
    return s;
}

// =============================================================================
// Search space

QList<OptimizerRunner::Proposal> OptimizerRunner::proposals(const QString &stage, const BuildSpec &build,
                                                           const OptCandidate &inc)
{
    // Native mode leaves arguments open; the search starts from what llama.cpp
    // reported for them, so every proposal is a step from the real values.
    TunedConfig cfg = inc.config;
    applyMoeFitReport(cfg, inc.moeFit, build.options.model.nLayers());
    const SearchDefaults &d = m_r.defaults;
    const bool quick = m_r.mode == SearchMode::Quick;
    const bool wide = m_r.mode == SearchMode::MaxPerformance || m_r.mode == SearchMode::Deep;
    const hardware::SystemInfo system = build.options.system.value_or(hardware::SystemInfo{});
    QList<Proposal> out;
    auto add = [&](const QString &label, const Tuning &t) { out.append({stage, label, inc.tuning.with(t)}); };
    auto lockedSkip = [&](const QString &key) {
        const ParameterLock *l = m_r.lock(key);
        if (l == nullptr)
            return false;
        skip(parameterLabel(key), QStringLiteral("locked at %1 (%2)").arg(l->value, l->origin));
        return true;
    };

    if (stage == QLatin1String("native")) {
        const QString name = parameterLabel(QStringLiteral("moe_fit"));
        if (!cfg.isMoe || (isNativeMoeMode(cfg.moeCacheMode) && cfg.moeFitOverrides.isEmpty()))
            return out;
        if (system.gpus.isEmpty() || cfg.unifiedMemory) {
            skip(name, QStringLiteral("no separate GPU memory"));
            return out;
        }
        if (!llama::moeCacheCapabilitiesFromFlags(flagsOf(build)).cacheFit) {
            skip(name, QStringLiteral("%1 does not offer --moe-cache-fit").arg(build.label));
            return out;
        }
        Tuning t;
        t.moeMode = QString::fromLatin1(kMoeModeNative);
        add(name, t);
        return out;
    }

    if (stage == QLatin1String("placement")) {
        const QString name = QStringLiteral("GPU offload");
        const long long layers = build.options.model.nLayers();
        if (system.gpus.isEmpty() || cfg.unifiedMemory) {
            skip(name, system.gpus.isEmpty() ? QStringLiteral("no GPU detected for this build")
                                             : QStringLiteral("unified memory: nothing to distribute"));
            return out;
        }
        if (layers <= 0) {
            skip(name, QStringLiteral("the GGUF does not state a layer count"));
            return out;
        }
        const bool moe = cfg.isMoe;
        if (lockedSkip(moe ? QStringLiteral("n_cpu_moe") : QStringLiteral("ngl")))
            return out;
        const long long upper = moe ? layers : layers + 1; // ngl also counts the output layer
        const long long current = std::clamp<long long>(moe ? cfg.nCpuMoe.value_or(0) : cfg.ngl, 0, upper);
        if (!moe && (cfg.fullOffload || current >= upper)) {
            skip(name, QStringLiteral("all layers are already on the GPU"));
            return out;
        }
        std::set<long long> values;
        for (const double f : d.placementFractions) {
            const long long step = std::max<long long>(1, std::llround(double(layers) * f));
            for (const long long v : {current - step, current + step})
                if (v >= 0 && v <= upper && v != current)
                    values.insert(v);
        }
        QList<long long> ordered(values.begin(), values.end());
        std::stable_sort(ordered.begin(), ordered.end(), [&](long long a, long long b) {
            return std::llabs(a - current) < std::llabs(b - current);
        });
        for (const long long v : ordered) {
            Tuning t;
            (moe ? t.nCpuMoe : t.ngl) = v;
            add(moe ? QStringLiteral("Layers with CPU experts: %1 of %2").arg(v).arg(layers)
                    : QStringLiteral("GPU layers: %1 of %2").arg(v).arg(upper),
                t);
        }
        return out;
    }

    if (stage == QLatin1String("cache")) {
        const QString name = QStringLiteral("MoE cache");
        if (!cfg.isMoe) {
            skip(name, QStringLiteral("the model has no expert layers"));
            return out;
        }
        if (system.gpus.isEmpty() || cfg.unifiedMemory) {
            skip(name, QStringLiteral("no separate GPU memory"));
            return out;
        }
        const auto caps = llama::moeCacheCapabilitiesFromFlags(flagsOf(build));
        if (!caps.deviceCache) {
            skip(name, QStringLiteral("%1 does not offer an MoE cache").arg(build.label));
            return out;
        }
        if (lockedSkip(QStringLiteral("moe_device_cache")))
            return out;
        const bool hostLocked = m_r.locked(QStringLiteral("moe_host_cache"));
        const long long current = cfg.moeDeviceCacheMib;
        const std::optional<long long> host =
            cfg.moeHostCacheMib > 0 ? std::optional<long long>(cfg.moeHostCacheMib) : std::nullopt;
        if (cfg.moeCacheMode != QLatin1String("auto") && !hostLocked) {
            Tuning t;
            t.moeMode = QStringLiteral("auto");
            add(QStringLiteral("MoE cache: automatic"), t);
        }
        auto aligned = [](double mib) { return (long long)std::llround(mib / double(kMoeCacheAlignMib)) * kMoeCacheAlignMib; };
        const long long anchor = current > 0 ? current : calculateMoeDeviceCacheMib(system, cfg);
        std::set<long long> sizes;
        for (const double f : d.cacheFactors)
            sizes.insert(aligned(double(anchor) * f));
        sizes.insert(anchor);
        for (const long long size : sizes) {
            if (size < kMinMoeDeviceCacheMib || size > kMaxMoeCacheMib || size == current)
                continue;
            Tuning t;
            t.moeMode = isNativeMoeMode(cfg.moeCacheMode) ? cfg.moeCacheMode : QStringLiteral("manual");
            t.moeDeviceMib = size;
            t.moeHostMib = host;
            add(QStringLiteral("MoE cache: %1 MiB on the GPU").arg(size), t);
        }
        if (current > 0 && !host) {
            Tuning t;
            t.moeMode = QStringLiteral("off");
            add(QStringLiteral("MoE cache: off"), t);
        }
        if (current > 0 && host && caps.hostCache && !hostLocked)
            for (const double f : {0.5, 1.5}) {
                const long long size = aligned(double(*host) * f);
                if (size < kMinMoeHostCacheMib || size == *host)
                    continue;
                Tuning t;
                t.moeMode = QStringLiteral("manual");
                t.moeDeviceMib = current;
                t.moeHostMib = size;
                add(QStringLiteral("MoE cache: %1 MiB in RAM").arg(size), t);
            }
        return out;
    }

    const BenchmarkCandidate seed = bench::baselineCandidate(cfg);
    if (stage == QLatin1String("threads")) {
        const bool tLocked = lockedSkip(QStringLiteral("threads"));
        const bool tbLocked = lockedSkip(QStringLiteral("batch_threads"));
        if (tLocked && tbLocked)
            return out;
        const long long usable = std::clamp<long long>(m_hooks.usableCores(), 1, std::max(1LL, build.options.logicalCores));
        const long long physical = std::clamp<long long>(build.options.physicalCores, 1, usable);
        QList<BenchmarkCandidate> list = bench::threadCandidates(seed, physical, usable, cfg.fullOffload);
        if (const QList<int> classes = m_hooks.coreClasses(); classes.size() > 1) {
            QStringList text;
            for (const int n : classes)
                text << QString::number(n);
            limitation(QStringLiteral("CPU with different core classes (logical processors, fastest first): %1")
                           .arg(text.join(QStringLiteral(" / "))));
            BenchmarkCandidate c = seed;
            c.threads = c.batchThreads = std::clamp<long long>(classes.first(), 1, usable);
            c.label = QStringLiteral("Threads %1 / batch threads %1 (fast cores)").arg(c.threads);
            list.prepend(c);
        }
        for (BenchmarkCandidate c : list) {
            if (tLocked)
                c.threads = seed.threads;
            if (tbLocked)
                c.batchThreads = seed.batchThreads;
            if (c.threads > usable || c.batchThreads > usable || c.key() == seed.key())
                continue;
            Tuning t;
            if (!tLocked)
                t.threads = c.threads;
            if (!tbLocked)
                t.batchThreads = c.batchThreads;
            add(QStringLiteral("Threads %1 / batch threads %2").arg(c.threads).arg(c.batchThreads), t);
        }
        return out;
    }

    if (stage == QLatin1String("batch") || stage == QLatin1String("batch_refine")) {
        if (cfg.adaptiveMemory) {
            skip(parameterLabel(QStringLiteral("batch")), QStringLiteral("fixed by the adaptive memory plan"));
            return out;
        }
        const bool bLocked = lockedSkip(QStringLiteral("batch"));
        const bool uLocked = lockedSkip(QStringLiteral("ubatch"));
        if (bLocked && uLocked)
            return out;
        // The small modes look around the current pair; the wide ones start
        // with the broad grid of the classic test and refine afterwards.
        const QList<BenchmarkCandidate> list = stage == QLatin1String("batch") && wide ? bench::batchCandidates(seed)
                                                                                       : bench::refineBatchCandidates(seed, {});
        for (BenchmarkCandidate c : list) {
            if (bLocked)
                c.batch = seed.batch;
            if (uLocked)
                c.ubatch = seed.ubatch;
            if (c.ubatch < 1 || c.ubatch > c.batch || c.key() == seed.key())
                continue;
            Tuning t;
            if (!bLocked)
                t.batch = c.batch;
            if (!uLocked)
                t.ubatch = c.ubatch;
            add(QStringLiteral("Batch %1 / ubatch %2").arg(c.batch).arg(c.ubatch), t);
        }
        return out;
    }

    if (stage == QLatin1String("kv")) {
        const bool kLocked = lockedSkip(QStringLiteral("cache_k"));
        const bool vLocked = lockedSkip(QStringLiteral("cache_v"));
        const QString k0 = cfg.cacheK, v0 = cfg.cacheV;
        const auto help = m_hooks.runtimeProbe ? std::nullopt : llama::probeHelpText(build.options.runtimeBinary);
        const auto caps = help ? llama::parseKvCacheCapabilities(*help) : llama::KvCacheCapabilities{};
        const QStringList backends = system.runtimeBackends();
        auto usable = [&](bool locked, const QStringList &allowed, const QString &current, bool key) {
            QStringList keep;
            for (const QString &t : locked || allowed.isEmpty() ? QStringList{current} : allowed)
                if (kvTypeUsable(t, key, caps, backends))
                    keep << t;
                else
                    skip(QStringLiteral("%1 = %2").arg(
                             parameterLabel(key ? QStringLiteral("cache_k") : QStringLiteral("cache_v")), t),
                         QStringLiteral("%1 does not offer it").arg(build.label));
            return keep;
        };
        const QStringList ks = usable(kLocked, m_r.allowedCacheK, k0, true);
        const QStringList vs = usable(vLocked, m_r.allowedCacheV, v0, false);
        const bool faLocked = m_r.locked(QStringLiteral("flash_attn"));
        auto quantised = [](const QString &t) { return !t.startsWith(QLatin1Char('f')) && !t.startsWith(QLatin1String("bf")); };
        for (const QString &k : ks)
            for (const QString &v : vs) {
                if (k == k0 && v == v0)
                    continue;
                // Deep tries every pair, the others equal types and single changes.
                if (m_r.mode != SearchMode::Deep && k != v && k != k0 && v != v0)
                    continue;
                Tuning t;
                t.cacheK = k;
                t.cacheV = v;
                if (quantised(v) && !cfg.flashAttn) {
                    if (faLocked) {
                        skip(QStringLiteral("%1 = %2").arg(parameterLabel(QStringLiteral("cache_v")), v),
                             QStringLiteral("needs Flash Attention, which is locked off"));
                        continue;
                    }
                    t.flashAttn = true;
                }
                add(QStringLiteral("KV cache K %1 / V %2").arg(k, v), t);
            }
        if (!faLocked && wide && !quantised(v0)) {
            Tuning t;
            t.flashAttn = !cfg.flashAttn;
            add(QStringLiteral("Flash Attention %1").arg(cfg.flashAttn ? QStringLiteral("off") : QStringLiteral("on")), t);
        }
        if (out.isEmpty() && !kLocked && !vLocked)
            skip(QStringLiteral("KV cache types"), QStringLiteral("only the current types are allowed"));
        return out;
    }

    if (stage == QLatin1String("speculation")) {
        const QString type = inc.effective.value(QStringLiteral("spec_type"));
        const bool active = !type.isEmpty() && type != QLatin1String("none");
        if (!build.options.enableSpeculative && !build.options.enableNgram) {
            skip(parameterLabel(QStringLiteral("spec_type")),
                 QStringLiteral("switched off in the profile or not offered by the model"));
            return out;
        }
        if (active && !lockedSkip(QStringLiteral("spec_type"))) {
            Tuning t;
            t.speculation = false;
            add(QStringLiteral("Control run without speculation"), t);
        }
        // The grid needs a model-based drafter; n-gram lookup has no such depth.
        const OptCandidate &ref = active || !m_bestOfBuild.value(build.id) ? inc : *m_bestOfBuild.value(build.id);
        const bool hasDepth = ref.effective.contains(QStringLiteral("draft_n_max")) || (!active && cfg.draftNMax > 0);
        if (!build.options.enableSpeculative || !hasDepth)
            return out;
        const bool nLocked = lockedSkip(QStringLiteral("draft_n_max"));
        const bool pLocked = lockedSkip(QStringLiteral("draft_p_min"));
        const long long n0 = active ? inc.effective.value(QStringLiteral("draft_n_max")).toLongLong() : cfg.draftNMax;
        const double p0 = active ? inc.effective.value(QStringLiteral("draft_p_min")).toDouble() : cfg.draftPMin.value_or(0.0);
        const auto [lo, hi] = bench::BenchmarkRunner(build.options).draftDepthBounds();
        std::set<long long> depths;
        for (const long long n : nLocked ? QList<long long>{n0} : quick ? QList<long long>{n0 - 1, n0, n0 + 1} : d.draftDepths)
            if (nLocked || (n >= lo && n <= hi))
                depths.insert(n);
        if (n0 > 0)
            depths.insert(n0);
        QList<double> pmins{p0};
        if (!pLocked) {
            if (flagsOf(build).contains(QStringLiteral("--spec-draft-p-min"))) {
                for (const double p : d.draftPMins)
                    if (pmins.size() < d.budget(m_r.mode).draftPMinSteps
                        && std::none_of(pmins.begin(), pmins.end(), [p](double x) { return std::abs(x - p) < 1e-6; }))
                        pmins << p;
            } else {
                skip(parameterLabel(QStringLiteral("draft_p_min")), QStringLiteral("%1 does not offer it").arg(build.label));
            }
        }
        for (const long long n : depths)
            for (const double p : pmins) {
                const bool sameP = std::abs(p - p0) < 1e-6;
                if (active && n == n0 && sameP)
                    continue;
                Tuning t;
                t.speculation = true;
                t.draftNMax = n;
                if (!sameP)
                    t.draftPMin = p;
                add(QStringLiteral("MTP / draft n-max %1, p-min %2").arg(n).arg(p), t);
            }
        return out;
    }

    if (stage == QLatin1String("load")) {
        const QString name = parameterLabel(QStringLiteral("load_mode"));
        if (cfg.adaptiveMemory) {
            skip(name, QStringLiteral("fixed by the adaptive memory plan"));
            return out;
        }
        if (lockedSkip(QStringLiteral("load_mode")))
            return out;
        const QSet<QString> flags = flagsOf(build);
        if (!flags.contains(QStringLiteral("--load-mode")) && !flags.contains(QStringLiteral("-lm"))
            && !flags.contains(QStringLiteral("--no-mmap"))) {
            skip(name, QStringLiteral("%1 does not offer it").arg(build.label));
            return out;
        }
        // "auto" keeps a row table resident when it fits, an explicit mmap maps
        // it lazily: the lazy mode is covered through the load mode.
        const QString current =
            cfg.pleResidentInRam ? QStringLiteral("auto") : effectiveLoadMode(cfg).value_or(QStringLiteral("auto"));
        for (const QString &mode : {QStringLiteral("auto"), QStringLiteral("mmap"), QStringLiteral("none")}) {
            if (mode == current)
                continue;
            Tuning t;
            t.loadMode = mode;
            add(QStringLiteral("Load mode %1").arg(mode), t);
        }
        return out;
    }

    if (stage == QLatin1String("priority")) {
        const QStringList values = m_hooks.priorities();
        if (values.isEmpty()) {
            skip(parameterLabel(QStringLiteral("priority")), QStringLiteral("only available on Windows"));
            return out;
        }
        if (lockedSkip(QStringLiteral("priority")))
            return out;
        const QString current = cfg.processPriority.isEmpty() ? QStringLiteral("normal") : cfg.processPriority;
        for (const QString &v : values) {
            if (v == current || normalizeProcessPriority(v).isEmpty())
                continue;
            Tuning t;
            t.priority = v;
            add(QStringLiteral("Process priority %1").arg(v), t);
        }
    }
    return out;
}

TunedConfig OptimizerRunner::baseFor(const BuildSpec &build) const
{
    // Same requested values as on the current build; only device names, splits
    // and estimates are planned again for the other backend.
    const TunedConfig &base = m_r.builds.first().options.baseConfig;
    if (build.id == m_r.builds.first().id || !build.compute)
        return base;
    Tuning same;
    same.cacheK = base.cacheK;
    same.cacheV = base.cacheV;
    same.flashAttn = base.flashAttn;
    return materialize(build, same);
}

TunedConfig OptimizerRunner::materialize(const BuildSpec &build, const Tuning &t) const
{
    const TunedConfig base = m_bases.value(build.id, m_r.builds.first().options.baseConfig);
    TunedConfig cfg = base;
    if (t.replans()) {
        const QString k = t.cacheK.value_or(base.cacheK), v = t.cacheV.value_or(base.cacheV);
        const bool fa = t.flashAttn.value_or(base.flashAttn);
        if (build.compute) {
            ComputeArgs a = *build.compute;
            a.userCtx = base.ctx;
            a.forceCacheK = k;
            a.forceCacheV = v;
            a.forceFlashAttn = fa;
            a.forceNParallel = std::max<long long>(1, base.nParallel);
            a.kvUnified = base.kvUnified;
            a.forceRopeScale = base.ropeScaling;
            if (base.draftNMax > 0)
                a.forceDraftNMax = base.draftNMax;
            if (base.expertUsedCount)
                a.forceExpertUsedCount = base.expertUsedCount;
            if (base.indexerTopK)
                a.forceIndexerTopK = base.indexerTopK;
            if (base.yarnAttnFactor > 0.0)
                a.forceYarnAttnFactor = base.yarnAttnFactor;
            // The streaming plan sets n-cpu-moe itself; a pin would switch it off.
            const bool streaming = base.moeStreamingCacheMib > 0 && !t.nCpuMoe && !t.ngl
                                   && base.moeCacheMode == QLatin1String("auto");
            if (base.isMoe && !streaming) {
                a.forceNCpuMoe = t.nCpuMoe.value_or(base.nCpuMoe.value_or(0));
                if (t.ngl)
                    a.forceNgl = *t.ngl;
            } else if (!base.isMoe) {
                a.forceNgl = t.ngl.value_or(base.ngl);
            }
            cfg = computeConfig(a); // throws when nothing safe is left
            // Not part of the placement: the profile's values stay.
            cfg.threads = base.threads;
            cfg.batchThreads = base.batchThreads;
            cfg.batch = base.batch;
            cfg.ubatch = base.ubatch;
            cfg.loadMode = base.loadMode;
            cfg.mlock = base.mlock;
            cfg.noMmap = base.noMmap;
            cfg.numa = base.numa;
            cfg.metricsEnabled = base.metricsEnabled;
            cfg.slotsApiEnabled = base.slotsApiEnabled;
            cfg.sampling = base.sampling;
            cfg.extraCliFlags = base.extraCliFlags;
            cfg.nParallel = base.nParallel;
            cfg.nParallelForced = base.nParallelForced;
            cfg.draftNMax = base.draftNMax;
            cfg.draftPMin = base.draftPMin;
            cfg.speculationDisabled = base.speculationDisabled;
            cfg.processPriority = base.processPriority;
            cfg.moeCacheMode = base.moeCacheMode;
            cfg.requestedMoeDeviceCacheMib = base.requestedMoeDeviceCacheMib;
            cfg.requestedMoeHostCacheMib = base.requestedMoeHostCacheMib;
        } else {
            cfg.cacheK = k;
            cfg.cacheV = v;
            cfg.flashAttn = fa;
            if (t.ngl)
                cfg.ngl = *t.ngl;
        }
        cfg.nCpuMoeForced = base.nCpuMoeForced;
        if (t.nCpuMoe) {
            cfg.nCpuMoe = *t.nCpuMoe > 0 ? t.nCpuMoe : std::nullopt;
            cfg.nCpuMoeForced = true; // the launch must not move the experts again
            cfg.nCpuMoeSaved = false;
            syncExpertEstimates(cfg, build.options.model);
        }
        // A locked automatic cache size would otherwise follow the new budget.
        if (m_baseline && !t.moeMode && m_r.locked(QStringLiteral("moe_device_cache"))
            && cfg.moeCacheMode == QLatin1String("auto") && m_baseline->config.moeDeviceCacheMib > 0) {
            cfg.moeCacheMode = QStringLiteral("manual");
            cfg.requestedMoeDeviceCacheMib = m_baseline->config.moeDeviceCacheMib;
            if (m_baseline->config.moeHostCacheMib > 0)
                cfg.requestedMoeHostCacheMib = m_baseline->config.moeHostCacheMib;
        }
    }
    if (t.threads)
        cfg.threads = std::max<long long>(1, *t.threads);
    if (t.batchThreads)
        cfg.batchThreads = std::max<long long>(1, *t.batchThreads);
    if (t.batch)
        cfg.batch = std::max<long long>(1, *t.batch);
    if (t.ubatch)
        cfg.ubatch = std::max<long long>(1, *t.ubatch);
    if (t.batch || t.ubatch)
        cfg.ubatch = std::min(cfg.ubatch, cfg.batch);
    if (t.moeMode) {
        cfg.moeCacheMode = *t.moeMode;
        cfg.requestedMoeDeviceCacheMib = t.moeDeviceMib;
        cfg.requestedMoeHostCacheMib = t.moeHostMib;
    }
    if (isNativeMoeMode(cfg.moeCacheMode) && cfg.isMoe && !t.toJson().empty()) {
        // Everything stays open except what this candidate varies, what the
        // user keeps and what is locked at a value.
        const bool baseNative = isNativeMoeMode(base.moeCacheMode);
        QStringList keep = baseNative ? base.moeFitOverrides : QStringList{};
        auto varied = [&keep](const char *key, bool given) {
            if (given)
                keep << QString::fromLatin1(key);
        };
        varied("threads", t.threads.has_value());
        varied("batch_threads", t.batchThreads.has_value());
        varied("batch", t.batch.has_value());
        varied("ubatch", t.ubatch.has_value());
        varied("load_mode", t.loadMode.has_value());
        varied("n_cpu_moe", t.nCpuMoe.has_value());
        varied("moe_device_cache", t.moeDeviceMib.has_value());
        if (m_baseline)
            for (const QString &key : moeFitManagedKeys())
                if (const QString was = m_baseline->effective.value(key); m_r.locked(key) && !was.isEmpty()) {
                    keep << key;
                    if (key == QLatin1String("moe_device_cache") && !t.moeDeviceMib)
                        cfg.requestedMoeDeviceCacheMib = was.toLongLong();
                }
        cfg.moeFitOverrides = normalizeMoeFitOverrides(keep);
        if (!cfg.moeFitOverrides.contains(QStringLiteral("moe_device_cache")))
            cfg.requestedMoeDeviceCacheMib.reset();
        // The reserve of this search, unless the user passes a margin.
        static const QStringList margin{QStringLiteral("-fitt"), QStringLiteral("--fit-target")};
        if (!argValue(cfg.extraCliFlags, margin) && !argValue(build.options.profile.extraArgs, margin))
            cfg.moeFitTargetMib = (long long)std::ceil(std::max(0.0, m_r.vramReserveMib));
    }
    if (t.speculation)
        cfg.speculationDisabled = !*t.speculation;
    if (t.draftNMax)
        cfg.draftNMax = *t.draftNMax;
    if (t.draftPMin)
        cfg.draftPMin = t.draftPMin;
    if (t.loadMode) {
        cfg.loadMode = *t.loadMode;
        cfg.mlock = false;
        cfg.noMmap = *t.loadMode == QLatin1String("none");
    }
    if (t.priority)
        cfg.processPriority = normalizeProcessPriority(*t.priority);
    return cfg;
}

QString OptimizerRunner::lockViolation(const OptCandidate &c) const
{
    if (!m_baseline)
        return {};
    for (const ParameterLock &l : m_r.locks) {
        // Without speculation its details do not exist; that changes no locked value.
        if ((l.key == QLatin1String("draft_n_max") || l.key == QLatin1String("draft_p_min")) && c.config.speculationDisabled)
            continue;
        const QString was = m_baseline->effective.value(l.key), is = c.effective.value(l.key);
        if (was != is)
            return QStringLiteral("%1 is locked at %2 (%3), but %4 would be used")
                .arg(parameterLabel(l.key), was.isEmpty() ? l.value : was, l.origin,
                     is.isEmpty() ? QStringLiteral("no value") : is);
        // Not passed before and not passed now, but llama.cpp would pick it.
        if (moeFitPicks(c.config, l.key) && !moeFitPicks(m_baseline->config, l.key))
            return QStringLiteral("%1 is locked at %2 (%3), but llama.cpp would choose it")
                .arg(parameterLabel(l.key), l.value, l.origin);
    }
    return {};
}

QString OptimizerRunner::estimatedLimitViolation(const BuildSpec &build, const OptCandidate &c) const
{
    // Native mode sizes itself against the free memory; the plan's numbers do
    // not describe it. The measured limits still apply.
    if (c.config.isMoe && isNativeMoeMode(c.config.moeCacheMode))
        return {};
    const MemoryReading r = currentMemory(build);
    if (!r.devices.isEmpty() && !c.config.unifiedMemory && c.config.ngl > 0) {
        double freeGb = 0.0;
        for (const DeviceMemory &d : r.devices)
            freeGb += std::max(0.0, double(d.freeMb) - m_r.vramReserveMib) / 1024.0;
        const double need = moeVramNeedGb(c.config) + double(c.config.moeDeviceCacheMib) / 1024.0
                            + m_vramCorrectionGb.value(build.id, 0.0);
        if (need > freeGb)
            return QStringLiteral("estimated %1 GiB VRAM needed, %2 GiB free besides the reserve (estimate, not measured)")
                .arg(pyFixed(need, 1), pyFixed(freeGb, 1));
    }
    if (r.ramTotalGb > 0) {
        // Mapped weights can be dropped by the system; loaded ones cannot.
        const double need = moeRuntimeRamNeedGb(c.config) + double(c.config.moeHostCacheMib) / 1024.0
                            + (c.config.noMmap ? c.config.estimatedModelRamGb : 0.0);
        const double percent = 100.0 * (r.ramTotalGb - r.ramFreeGb + need) / r.ramTotalGb;
        if (percent > m_r.maxRamPercent)
            return QStringLiteral("estimated %1% RAM use, %2% allowed (estimate, not measured)")
                .arg(pyFixed(percent, 0), pyFixed(m_r.maxRamPercent, 0));
    }
    return {};
}

QString OptimizerRunner::measuredLimitViolation(const MemorySummary &m) const
{
    for (const DeviceMemory &d : m.devices)
        if (d.startFreeMb - d.freeMb >= 64 && double(d.freeMb) < m_r.vramReserveMib)
            return QStringLiteral("%1: only %2 MiB VRAM left, %3 MiB reserve required")
                .arg(d.name)
                .arg(d.freeMb)
                .arg((long long)m_r.vramReserveMib);
    if (m.ramMeasured() && m.ramMaxPercent() > m_r.maxRamPercent)
        return QStringLiteral("RAM use reached %1%, %2% allowed")
            .arg(pyFixed(m.ramMaxPercent(), 0), pyFixed(m_r.maxRamPercent, 0));
    return {};
}

void OptimizerRunner::verifyLimits(const BuildSpec &build, OptCandidate &c) const
{
    const bool usesGpu = build.options.system && !build.options.system->gpus.isEmpty() && c.config.ngl > 0;
    QStringList open;
    if (usesGpu && m_r.vramReserveMib > 0 && !c.memory.vramMeasured())
        open << QStringLiteral("the VRAM reserve could not be measured");
    if (m_r.maxRamPercent < 100.0 && !c.memory.ramMeasured())
        open << QStringLiteral("the RAM use could not be measured");
    if (const QString v = measuredLimitViolation(c.memory); !v.isEmpty())
        open = {v};
    c.limitsVerified = open.isEmpty();
    c.limitNote = open.join(QStringLiteral("; "));
}

OptimizerRunner::CandidatePtr OptimizerRunner::prepare(const BuildSpec &build, const Proposal &p, bool baseline)
{
    auto c = std::make_shared<OptCandidate>();
    c->id = baseline ? QStringLiteral("baseline") : QStringLiteral("c%1").arg(++m_candidateCounter);
    c->label = p.label;
    c->buildId = build.id;
    c->stage = p.stage;
    c->tuning = p.tuning;
    auto reject = [&](const QString &kind, const QString &reason) {
        for (const CandidatePtr &old : m_candidates)
            if (old->label == c->label && old->buildId == c->buildId && old->reason == reason)
                return old; // the same refusal in a repeated stage
        c->state = CandidateState::Skipped;
        c->errorKind = kind;
        c->reason = reason;
        m_candidates << c;
        return c;
    };
    try {
        const TunedConfig wanted = materialize(build, p.tuning);
        const bench::BenchmarkLaunch launch = m_hooks.prepare(build, wanted, 1, QStringLiteral("autotuner-opt"));
        c->config = launch.config;
        c->command = launch.command;
        c->notes = launch.notes + launch.adjustments;
        // The launch may keep another size than requested; show and save that one.
        if (p.tuning.moeDeviceMib && launch.config.moeDeviceCacheMib != *p.tuning.moeDeviceMib)
            c->notes << QStringLiteral("MoE cache: %1 MiB requested, %2 MiB used")
                            .arg(*p.tuning.moeDeviceMib)
                            .arg(launch.config.moeDeviceCacheMib);
    } catch (const std::exception &exc) {
        return reject(QStringLiteral("incompatible"), QString::fromUtf8(exc.what()));
    }
    c->effective = effectiveSettings(c->command);
    if (!c->config.processPriority.isEmpty())
        c->effective.insert(QStringLiteral("priority"), c->config.processPriority);
    c->ctxPerSlot = plannedCtxPerSlot(c->config, c->command);
    c->fingerprint = commandFingerprint(c->command, c->config.envOverrides, c->config.processPriority, build.id);

    if (const QString host = argValue(c->command, kHostFlags).value_or(QString()); host != QLatin1String("127.0.0.1"))
        return reject(QStringLiteral("incompatible"), QStringLiteral("an argument binds the test server to another address"));
    if (baseline) {
        m_candidates << c;
        m_byFingerprint.insert(c->fingerprint, c);
        return c;
    }
    if (const CandidatePtr same = m_byFingerprint.value(c->fingerprint)) {
        // Different request, same command: measured once.
        if (!same->alsoRequested.contains(p.label) && same->label != p.label)
            same->alsoRequested << p.label;
        return same;
    }
    m_byFingerprint.insert(c->fingerprint, c);
    if (p.tuning.speculation == std::optional<bool>(false)) {
        const QString type = c->effective.value(QStringLiteral("spec_type"));
        if (!type.isEmpty() && type != QLatin1String("none"))
            return reject(QStringLiteral("incompatible"),
                          QStringLiteral("a profile argument switches speculation on again (--spec-type %1)").arg(type));
    }
    if (const QString v = lockViolation(*c); !v.isEmpty())
        return reject(QStringLiteral("lock"), v);
    if (c->ctxPerSlot < m_r.minCtxPerSlot || c->config.ctx < m_r.builds.first().options.baseConfig.ctx)
        return reject(QStringLiteral("limit"),
                      QStringLiteral("only %1 tokens per slot would fit; the context is never reduced").arg(c->ctxPerSlot));
    if (const QString v = estimatedLimitViolation(build, *c); !v.isEmpty())
        return reject(QStringLiteral("limit"), v);
    m_candidates << c;
    return c;
}

// =============================================================================
// Plan

void OptimizerRunner::resetSearch()
{
    m_skipped.clear();
    m_limitations.clear();
    m_candidates.clear();
    m_byFingerprint.clear();
    m_bases.clear();
    m_bestOfBuild.clear();
    m_identicalOfBuild.clear();
    m_reserveCandidates.clear();
    m_vramCorrectionGb.clear();
    m_baseline.reset();
    m_safe.reset();
    m_candidateCounter = 0;
}

OptimizerPlan OptimizerRunner::plan()
{
    OptimizerPlan out;
    auto conflict = [&out](const QString &t) { out.conflicts << t; };
    if (m_r.builds.isEmpty()) {
        conflict(QStringLiteral("No llama-server build selected."));
        return out;
    }
    resetSearch();
    const BuildSpec &first = m_r.builds.first();
    const TunedConfig &base = first.options.baseConfig;
    if (m_r.budgetS <= 0)
        conflict(QStringLiteral("The time budget must be positive."));
    if (m_r.targetTps && *m_r.targetTps <= 0)
        conflict(QStringLiteral("The target speed must be positive."));
    if (m_r.maxRamPercent <= 0 || m_r.maxRamPercent > 100)
        conflict(QStringLiteral("The RAM limit must be between 1 and 100 percent."));
    auto typeConflict = [&](const QString &key, const QStringList &allowed, const QString &current) {
        if (const ParameterLock *l = m_r.lock(key); l != nullptr && !allowed.isEmpty() && !allowed.contains(current))
            conflict(QStringLiteral("%1 is locked at %2 (%3), but this type is not in the allowed list.")
                         .arg(parameterLabel(key), current, l->origin));
    };
    typeConflict(QStringLiteral("cache_k"), m_r.allowedCacheK, base.cacheK);
    typeConflict(QStringLiteral("cache_v"), m_r.allowedCacheV, base.cacheV);

    long long ctxPerSlot = base.ctx / std::max<long long>(1, base.nParallel);
    CandidatePtr baseline;
    if (!first.incompatible.isEmpty()) {
        conflict(QStringLiteral("%1: %2").arg(first.label, first.incompatible));
    } else {
        m_bases.insert(first.id, base);
        baseline = prepare(first, {QStringLiteral("baseline"), QStringLiteral("Current profile"), {}}, true);
        if (baseline->failed())
            out.warnings << QStringLiteral("The current profile cannot be started on %1: %2").arg(first.label, baseline->reason);
        else
            ctxPerSlot = baseline->ctxPerSlot;
    }
    if (m_r.minCtxPerSlot > ctxPerSlot) {
        const ParameterLock *l = m_r.lock(QStringLiteral("ctx"));
        conflict(QStringLiteral("The minimum context of %1 tokens per slot is larger than the %2 tokens of the current profile "
                                "(%3). Raise the context in the profile or lower the minimum.")
                     .arg(m_r.minCtxPerSlot)
                     .arg(ctxPerSlot)
                     .arg(l != nullptr ? l->origin : QStringLiteral("Profile")));
    }
    m_resolved = out.loads = resolveLoads(m_r.loads, ctxPerSlot, m_r.defaults.templateReserveTokens);
    m_loads.clear();
    QSet<QString> ids;
    for (const ResolvedLoad &l : out.loads) {
        if (!l.valid) {
            const QString text = QStringLiteral("%1: %2").arg(l.load.label, l.reason);
            if (l.load.required && !l.load.reusePrefix)
                conflict(text);
            else
                out.warnings << text;
            continue;
        }
        if (ids.contains(l.load.id))
            conflict(QStringLiteral("Two loads use the same name: %1").arg(l.load.id));
        ids.insert(l.load.id);
        m_loads << l.load;
    }
    double weights = 0.0;
    for (const LoadProfile &l : rankedLoads())
        weights += std::max(0.0, l.weight);
    if (weights <= 0.0)
        conflict(QStringLiteral("At least one required load with a positive weight is needed."));
    const MemoryReading memory = currentMemory(first);
    for (const DeviceMemory &dev : memory.devices)
        if (dev.totalMb > 0 && m_r.vramReserveMib >= double(dev.totalMb))
            conflict(QStringLiteral("The VRAM reserve of %1 MiB is larger than %2 (%3 MiB).")
                         .arg((long long)m_r.vramReserveMib)
                         .arg(dev.name)
                         .arg(dev.totalMb));
    if (memory.ramTotalGb > 0) {
        const double used = 100.0 * (memory.ramTotalGb - memory.ramFreeGb) / memory.ramTotalGb;
        if (used >= m_r.maxRamPercent)
            conflict(QStringLiteral("%1% of the RAM is already in use; the limit is %2%.")
                         .arg(pyFixed(used, 0), pyFixed(m_r.maxRamPercent, 0)));
    }
    if (first.options.system && !first.options.system->gpus.isEmpty() && base.ngl > 0 && memory.devices.isEmpty()
        && m_r.vramReserveMib > 0)
        out.warnings << QStringLiteral("The VRAM use cannot be measured on this system. Results will be shown, but not "
                                       "recommended automatically while a VRAM reserve is required.");

    const ModeBudget &budget = m_r.defaults.budget(m_r.mode);
    out.steps << PlannedStep{QStringLiteral("baseline"), first.id, QStringLiteral("Current profile"), 1};
    if (baseline && !baseline->failed()) {
        m_baseline = baseline;
        for (const BuildSpec &b : m_r.builds) {
            CandidatePtr seed = baseline;
            if (b.id != first.id) {
                seed = seedFor(b);
                if (!seed)
                    continue;
                out.steps << PlannedStep{QStringLiteral("build"), b.id, seed->label, 1};
            }
            QStringList seen;
            for (const QString &stage : stagesFor(m_r.mode)) {
                for (const Proposal &p : proposals(stage, b, *seed)) {
                    // Repeated stages start from a better candidate later on.
                    if (!seen.contains(stage)) {
                        const qsizetype before = m_candidates.size();
                        const CandidatePtr c = prepare(b, p);
                        if (c->failed()) {
                            skip(p.label, c->reason);
                            continue;
                        }
                        if (m_candidates.size() == before)
                            continue; // same command as an earlier one
                    }
                    out.steps << PlannedStep{stage, b.id, p.label, 1};
                }
                seen << stage;
            }
        }
        out.steps << PlannedStep{kConfirm, {},
                                 QStringLiteral("Alternating confirmation of the best candidates and the current profile"),
                                 (budget.finalists + 1) * budget.rounds};
    }
    out.skipped = m_skipped;

    // Assumed rates; replaced by measured ones as soon as there are any.
    const double startup = first.options.model.sizeGb() / m_r.defaults.assumedLoadGbPerS + 5.0;
    auto seconds = [&](const QList<LoadProfile> &loads, int samples) {
        double s = startup;
        for (const LoadProfile &l : loads)
            s += samples * (double(l.promptTokens) / m_r.defaults.assumedPromptTps
                            + double(l.outputTokens) / m_r.defaults.assumedGenerationTps);
        return s;
    };
    for (const PlannedStep &s : out.steps) {
        out.sessions += s.sessions;
        const bool full = s.stage == QLatin1String("baseline") || s.stage == QLatin1String("build");
        out.estimateS += s.stage == kConfirm ? s.sessions * seconds(m_loads, budget.samplesPerRound)
                                             : seconds(full ? rankedLoads() : exploreLoads(s.stage), budget.exploreSamples);
    }
    if (out.estimateS > m_r.budgetS)
        out.warnings << QStringLiteral("The plan is longer than the time budget. The most promising tests run first; the rest "
                                       "is reported as not tested.");
    return out;
}

// The current build's settings on another build; null when it is excluded.
OptimizerRunner::CandidatePtr OptimizerRunner::seedFor(const BuildSpec &b)
{
    if (!b.incompatible.isEmpty()) {
        skip(b.label, b.incompatible);
        return nullptr;
    }
    const BuildSpec &first = m_r.builds.first();
    const CandidatePtr reference = m_safe ? m_safe : m_baseline;
    try {
        m_bases.insert(b.id, m_safe ? m_bases.value(first.id) : baseFor(b));
    } catch (const std::exception &exc) {
        skip(b.label, QStringLiteral("incompatible: %1").arg(QString::fromUtf8(exc.what())));
        return nullptr;
    }
    const CandidatePtr c = prepare(b, {QStringLiteral("build"), QStringLiteral("Same settings on %1").arg(b.label), {}});
    if (!c->failed()) {
        QStringList missing;
        const auto needed = requiredParts(reference->command), parts = requiredParts(c->command);
        for (auto it = needed.cbegin(); it != needed.cend(); ++it)
            if (parts.value(it.key()) != it.value())
                missing << it.key();
        if (!missing.isEmpty()) {
            c->state = CandidateState::Skipped;
            c->errorKind = QStringLiteral("incompatible");
            c->reason = QStringLiteral("incompatible: %1 is not supported by this build").arg(missing.join(QStringLiteral(", ")));
        }
    }
    m_identicalOfBuild.insert(b.id, c);
    if (c->failed()) {
        skip(b.label, c->reason);
        return nullptr;
    }
    return c;
}

// =============================================================================
// Evaluation

QList<LoadProfile> OptimizerRunner::rankedLoads() const
{
    QList<LoadProfile> out;
    for (const LoadProfile &l : m_loads)
        if (l.required && !l.reusePrefix)
            out << l;
    return out;
}

QList<LoadProfile> OptimizerRunner::exploreLoads(const QString &stage) const
{
    QList<LoadProfile> ranked = rankedLoads();
    std::stable_sort(ranked.begin(), ranked.end(),
                     [](const LoadProfile &a, const LoadProfile &b) { return a.promptTokens < b.promptTokens; });
    // Threads, batches and the like show on the short load; what depends on the
    // context is also checked with a longer one.
    static const QStringList both{QStringLiteral("placement"), QStringLiteral("cache"), QStringLiteral("kv"),
                                  QStringLiteral("speculation")};
    if (ranked.size() < 2 || m_r.mode == SearchMode::Quick || !both.contains(stage))
        return ranked.mid(0, 1);
    return {ranked.first(), m_r.mode == SearchMode::Deep ? ranked.last() : ranked[1]};
}

QList<std::pair<LoadStats, double>> OptimizerRunner::weighted(const OptCandidate &c, const QList<LoadProfile> &loads,
                                                              const QString &phase) const
{
    double total = 0.0;
    for (const LoadProfile &l : loads)
        total += std::max(0.0, l.weight);
    QList<std::pair<LoadStats, double>> out;
    for (const LoadProfile &l : loads) {
        const LoadStats s = loadStats(c.samples, l.id, phase);
        if (s.valid == 0)
            return {}; // incomplete: no ranking
        out.append({s, total > 0 ? std::max(0.0, l.weight) / total : 1.0 / double(loads.size())});
    }
    return out;
}

bool OptimizerRunner::reachesTarget(const OptCandidate &c, const QList<LoadProfile> &loads, const QString &phase) const
{
    if (!m_r.targetTps)
        return true;
    const auto items = weighted(c, loads, phase);
    return !items.isEmpty() && std::all_of(items.begin(), items.end(), [this](const auto &i) {
        return i.first.generationTps >= *m_r.targetTps;
    });
}

double OptimizerRunner::advantage(const OptCandidate &a, const OptCandidate &b, const QList<LoadProfile> &loads,
                                  const QString &phase) const
{
    const auto x = weighted(a, loads, phase), y = weighted(b, loads, phase);
    if (x.isEmpty())
        return 0.0;
    if (y.isEmpty())
        return kInf;
    const double gb = weightedGenerationTps(y);
    const double throughput = gb > 0 ? weightedGenerationTps(x) / gb : 0.0;
    if (m_r.goal == SearchGoal::Throughput)
        return throughput;
    if (m_r.targetTps) {
        const bool ha = reachesTarget(a, loads, phase), hb = reachesTarget(b, loads, phase);
        if (ha != hb)
            return ha ? kInf : 0.0;
        if (!ha)
            return throughput; // nobody reaches it: best stable throughput
    }
    const double ta = weightedResponseS(x);
    return ta > 0 ? weightedResponseS(y) / ta : 0.0;
}

double OptimizerRunner::noise(const OptCandidate &c, const QList<LoadProfile> &loads, const QString &phase) const
{
    double worst = 0.0;
    for (const auto &item : weighted(c, loads, phase))
        worst = std::max(worst, item.first.relativeMad);
    return worst;
}

double OptimizerRunner::reserveOf(const OptCandidate &c)
{
    if (const auto v = c.memory.minFreeVramMb())
        return double(*v);
    return c.memory.ramMeasured() ? (c.memory.ramTotalGb - c.memory.ramMaxUsedGb) * 1024.0 : 0.0;
}

double OptimizerRunner::sessionEstimateS() const
{
    return median(m_sessionTimes.mid(std::max<qsizetype>(0, m_sessionTimes.size() - 8)));
}

void OptimizerRunner::emitProgress(const QString &phase, const QString &message)
{
    if (!m_progress)
        return;
    OptimizerProgress p;
    p.phase = phase;
    p.message = message;
    p.done = m_done;
    p.planned = std::max(m_planned, m_done);
    p.elapsedS = m_started > 0 ? now() - m_started : 0.0;
    p.remainingBudgetS = std::max(0.0, m_deadline - now());
    p.measuredEstimate = !m_sessionTimes.isEmpty();
    if (p.measuredEstimate)
        p.estimatedRemainingS = std::min(p.remainingBudgetS, double(p.planned - p.done) * sessionEstimateS());
    m_progress(p);
}

void OptimizerRunner::saveCheckpoint()
{
    if (m_checkpoint)
        m_checkpoint(record());
}

// =============================================================================
// One server session

QString OptimizerRunner::promptFor(const BuildSpec &build, int port, const LoadProfile &load, long long *count,
                                   QStringList *notes, const std::function<bool()> &abort,
                                   const QList<std::pair<QByteArray, QByteArray>> &headers)
{
    auto tokenize = [&](const QString &text) -> long long {
        Json payload = Json::object();
        payload["content"] = text.toStdString();
        payload["add_special"] = false;
        payload["parse_special"] = true;
        const QByteArray body = QByteArray::fromStdString(payload.dump());
        const auto reply = bench::httpRequest(QStringLiteral("127.0.0.1"), port, QStringLiteral("POST"),
                                              QStringLiteral("/tokenize"), &body, m_r.defaults.requestTimeoutS, abort, headers);
        const Json j = parseJson(reply.body);
        const Json *tokens = j.is_object() ? py::get(j, "tokens") : nullptr;
        return reply.status == 200 && tokens != nullptr && tokens->is_array() ? (long long)tokens->size() : 0;
    };
    Prompt &p = m_prompts[load.id];
    if (p.text.isEmpty()) {
        // One text per load, cut to size with the real tokenizer and then kept.
        long long best = 0;
        for (long long length = load.promptTokens * 3 / 2 + 64, round = 0; round < 4 && best == 0; ++round, length *= 2) {
            const QString full = syntheticPrompt(load.kind, length);
            qsizetype chars = full.size();
            for (int attempt = 0; attempt < 8; ++attempt) {
                const QString text = full.left(chars);
                const long long n = tokenize(text);
                if (n <= 0)
                    break;
                if (n <= load.promptTokens && n > best) {
                    best = n;
                    p.text = text;
                }
                if (n <= load.promptTokens && (chars == full.size() || double(n) >= 0.98 * double(load.promptTokens)))
                    break;
                chars = std::clamp<qsizetype>(qsizetype(double(chars) * double(load.promptTokens) / double(n) * 0.995), 1,
                                              full.size());
            }
            if (round < 3 && double(best) < 0.9 * double(load.promptTokens))
                best = 0; // the text was too short for this tokenizer
        }
        if (p.text.isEmpty())
            throw BenchmarkFailure(QStringLiteral("the prompt for '%1' could not be checked with the tokenizer").arg(load.label));
        p.tokens.insert(build.id, best);
    }
    if (!p.tokens.contains(build.id)) {
        const long long n = tokenize(p.text);
        if (n <= 0)
            throw BenchmarkFailure("llama-server /tokenize returned no tokens");
        for (auto it = p.tokens.cbegin(); it != p.tokens.cend(); ++it)
            if (it.value() != n && notes != nullptr) {
                *notes << QStringLiteral("The tokenizers of the compared builds differ: the same text has %1 and %2 tokens. "
                                         "Their results are only comparable to a limited extent.")
                              .arg(it.value())
                              .arg(n);
                break;
            }
        p.tokens.insert(build.id, n);
    }
    *count = p.tokens.value(build.id);
    return p.text;
}

SessionResult OptimizerRunner::runSession(const SessionRequest &rq)
{
    if (m_hooks.session)
        return m_hooks.session(rq);
    SessionResult out;
    const BuildSpec &build = *rq.build;
    const OptCandidate &cand = *rq.candidate;
    const hardware::SystemInfo system = build.options.system.value_or(hardware::SystemInfo{});
    QStringList cmd = cand.command;
    const int port = m_hooks.freePort();
    setArgValue(cmd, kPortFlags, QString::number(port));
    const QString alias = QStringLiteral("autotuner-opt-%1-%2").arg(m_hooks.pid()).arg(port);
    setArgValue(cmd, kAliasFlags, alias);
    const QString expectedAlias = argValue(cmd, kAliasFlags).value_or(alias);
    QString apiKey = argValue(cmd, {QStringLiteral("--api-key")}).value_or(QString()).section(QLatin1Char(','), 0, 0);
    if (apiKey.isEmpty())
        if (const auto file = argValue(cmd, {QStringLiteral("--api-key-file")})) {
            QFile f(*file);
            if (f.open(QIODevice::ReadOnly))
                apiKey = QString::fromUtf8(f.readLine(4096)).trimmed();
        }
    QList<std::pair<QByteArray, QByteArray>> headers;
    if (!apiKey.isEmpty())
        headers.append({"Authorization", "Bearer " + apiKey.toUtf8()});
    auto clean = [&apiKey](QString text) {
        return apiKey.isEmpty() ? text : text.replace(apiKey, QStringLiteral("<redacted>"));
    };

    // Memory watch: limits are enforced while the server is running.
    const MemoryReading before = m_hooks.memory(system);
    out.memory.add(before);
    out.memory.intervalS = m_r.defaults.memoryIntervalS;
    std::mutex mutex;
    std::condition_variable wake;
    bool finished = false;
    std::atomic<bool> violated{false};
    auto sample = [&] {
        MemoryReading r = m_hooks.memory(system);
        for (qsizetype i = 0; i < r.devices.size() && i < before.devices.size(); ++i)
            r.devices[i].startFreeMb = before.devices[i].freeMb;
        std::lock_guard guardLock(mutex);
        out.memory.add(r);
        if (rq.enforceLimits && !measuredLimitViolation(out.memory).isEmpty())
            violated = true;
    };
    std::thread watcher([&] {
        std::unique_lock lock(mutex);
        while (!wake.wait_for(lock, std::chrono::duration<double>(m_r.defaults.memoryIntervalS), [&] { return finished; })) {
            lock.unlock();
            sample();
            lock.lock();
        }
    });
    auto stopWatcher = [&] {
        {
            std::lock_guard lock(mutex);
            finished = true;
        }
        wake.notify_all();
        if (watcher.joinable())
            watcher.join();
    };
    auto expired = [this] { return m_deadline > 0 && now() >= m_deadline; };
    const std::function<bool()> abort = [&] { return m_cancel.load() || violated.load() || expired(); };
    auto guard = [&] {
        if (m_cancel.load())
            throw BenchmarkCancelled("Advanced optimization cancelled");
        if (violated.load()) {
            std::lock_guard lock(mutex);
            throw BenchmarkFailure(measuredLimitViolation(out.memory));
        }
        if (expired())
            throw BenchmarkBudgetExhausted("time budget reached");
    };
    auto request = [&](const QString &method, const QString &path, const Json *payload, double timeout,
                       const std::function<void(const QByteArray &)> &onBody = {}) {
        guard();
        const QByteArray body = payload != nullptr ? QByteArray::fromStdString(payload->dump()) : QByteArray();
        try {
            return bench::httpRequest(QStringLiteral("127.0.0.1"), port, method, path, payload != nullptr ? &body : nullptr,
                                      timeout, abort, headers, onBody);
        } catch (const BenchmarkFailure &) {
            throw;
        } catch (const std::exception &exc) {
            guard(); // the reason of an abort says more than "aborted"
            throw BenchmarkFailure(QStringLiteral("HTTP request to %1 failed: %2").arg(path, QString::fromUtf8(exc.what())));
        }
    };

    struct Completion {
        Json last;
        std::optional<double> ttft;
        double elapsed = 0.0;
    };
    auto complete = [&](const QString &prompt, long long nPredict, bool cache) {
        Json p = Json::object();
        p["prompt"] = prompt.toStdString();
        p["n_predict"] = nPredict;
        p["temperature"] = 0.0;
        p["top_k"] = 1;
        p["top_p"] = 1.0;
        p["min_p"] = 0.0;
        p["repeat_penalty"] = 1.0;
        p["seed"] = 424242;
        p["ignore_eos"] = true;
        p["cache_prompt"] = cache;
        p["stream"] = true;
        Completion c;
        QByteArray pending;
        bool streamed = false;
        const double start = now();
        auto line = [&](const QByteArray &raw) {
            const QByteArray l = raw.trimmed();
            if (!l.startsWith("data:"))
                return;
            const Json j = parseJson(l.mid(5).trimmed());
            if (!j.is_object())
                return; // "[DONE]"
            streamed = true;
            if (const Json *err = py::get(j, "error"))
                throw BenchmarkFailure(QStringLiteral("llama-server reported an error: %1").arg(qs(err->dump()).left(300)));
            const Json *content = py::get(j, "content");
            if (!c.ttft && content != nullptr && content->is_string() && !content->get<std::string>().empty())
                c.ttft = now() - start;
            if (py::get(j, "timings") != nullptr || c.last.is_null())
                c.last = j;
        };
        const auto reply = request(QStringLiteral("POST"), QStringLiteral("/completion"), &p, m_r.defaults.requestTimeoutS,
                                   [&](const QByteArray &chunk) {
                                       pending += chunk;
                                       qsizetype eol;
                                       while ((eol = pending.indexOf('\n')) >= 0) {
                                           line(pending.left(eol));
                                           pending.remove(0, eol + 1);
                                       }
                                   });
        c.elapsed = now() - start;
        if (reply.status != 200)
            throw BenchmarkFailure(QStringLiteral("HTTP %1 from /completion: %2")
                                       .arg(reply.status)
                                       .arg(QString::fromUtf8(reply.body).left(300)));
        line(pending);
        if (!streamed) // plain answer: the time to the first token is not available
            c.last = parseJson(reply.body);
        if (!c.last.is_object())
            throw BenchmarkFailure("llama-server sent no usable answer");
        return c;
    };

    std::unique_ptr<bench::BenchmarkProcess> process;
    QStringList logs;
    QStringList fitLines; // printed early: kept apart from the bounded log
    const bool nativeMoe = cand.config.isMoe && isNativeMoeMode(cand.config.moeCacheMode);
    auto collect = [&] {
        if (process) {
            const QStringList fresh = process->takeLogs();
            if (nativeMoe)
                for (const QString &l : fresh)
                    if (isMoeFitLogLine(l))
                        fitLines << l;
            logs += fresh;
        }
        logs = logs.mid(std::max<qsizetype>(0, logs.size() - 400));
    };
    auto tail = [&](int n) { return logs.mid(std::max<qsizetype>(0, logs.size() - n)); };
    auto finish = [&] {
        if (process) {
            collect();
            process->stop(); // graceful, then killed after a bounded wait
            collect();
        }
        stopWatcher();
        if (nativeMoe)
            out.moeFit = parseMoeFitLog(fitLines, cmd.contains(QStringLiteral("--cpu-moe")));
        for (const QString &l : tail(20))
            if (!l.trimmed().isEmpty())
                out.logTail << clean(l.trimmed());
    };
    try {
        guard();
        process = m_hooks.processFactory(cmd, cand.config.envOverrides);
        const double start = now();
        process->start();
        if (!cand.config.processPriority.isEmpty()) {
            out.priorityEffective = m_hooks.setPriority(process->pid(), cand.config.processPriority);
            if (out.priorityEffective != cand.config.processPriority)
                throw BenchmarkFailure(
                    QStringLiteral("the process priority %1 was not granted (effective: %2)")
                        .arg(cand.config.processPriority,
                             out.priorityEffective.isEmpty() ? QStringLiteral("unknown") : out.priorityEffective));
        }
        QString last = QStringLiteral("server still loading");
        for (bool ready = false; !ready;) {
            guard();
            if (const auto code = process->exitCode()) {
                collect();
                throw BenchmarkFailure(QStringLiteral("llama-server exited during startup (%1): %2")
                                           .arg(*code)
                                           .arg(clean(tail(12).join(QLatin1Char('\n')).right(1500))));
            }
            if (now() - start >= m_r.defaults.startupTimeoutS)
                throw BenchmarkFailure(QStringLiteral("llama-server did not become ready within %1s (%2)")
                                           .arg(pyFixed(m_r.defaults.startupTimeoutS, 0), last));
            try {
                if (request(QStringLiteral("GET"), QStringLiteral("/health"), nullptr, 2.0).status == 200) {
                    const Json models = parseJson(request(QStringLiteral("GET"), QStringLiteral("/v1/models"), nullptr, 5.0).body);
                    if (const Json *data = models.is_object() ? py::get(models, "data") : nullptr;
                        data != nullptr && data->is_array())
                        for (const auto &m : *data)
                            ready = ready || str(m, "id") == expectedAlias;
                    if (!ready)
                        last = QStringLiteral("the port answered, but not with this test server");
                }
            } catch (const BenchmarkFailure &exc) {
                if (violated.load())
                    throw;
                last = QString::fromUtf8(exc.what());
            }
            if (!ready)
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        out.startupS = now() - start;

        if (!build.options.model.loraAdapters.isEmpty()) {
            const auto lora =
                resolveLoraLaunchPlan(build.options.model.loraAdapters, build.options.model.loraInitWithoutApply);
            if (!lora.startupScales.empty()) {
                Json scales = Json::array();
                for (const auto &s : lora.startupScales) {
                    Json one = Json::object();
                    one["id"] = s.at("id");
                    one["scale"] = s.at("scale");
                    scales.push_back(one);
                }
                if (const auto r = request(QStringLiteral("POST"), QStringLiteral("/lora-adapters"), &scales, 30.0); r.status != 200)
                    throw BenchmarkFailure(QStringLiteral("the LoRA scales could not be set (HTTP %1)").arg(r.status));
            }
        }
        if (const auto r = request(QStringLiteral("GET"), QStringLiteral("/props"), nullptr, 10.0); r.status == 200) {
            const Json props = parseJson(r.body);
            if (const Json *g = props.is_object() ? py::get(props, "default_generation_settings") : nullptr)
                out.ctxPerSlot = (long long)num(*g, "n_ctx");
        }
        if (out.ctxPerSlot > 0 && out.ctxPerSlot < m_r.minCtxPerSlot)
            throw BenchmarkFailure(QStringLiteral("the server offers %1 tokens per slot, %2 are required")
                                       .arg(out.ctxPerSlot)
                                       .arg(m_r.minCtxPerSlot));
        // Warm-up, not part of the results; its duration is the first request.
        out.firstRequestS =
            complete(QStringLiteral("Warm-up: answer with a short deterministic sequence."), 8, false).elapsed;

        for (int i = 0; i < rq.samples; ++i)
            for (const LoadProfile &load : rq.loads) {
                guard();
                long long count = 0;
                QString text = promptFor(build, port, load, &count, &out.notes, abort, headers);
                if (load.reusePrefix) {
                    complete(text, 1, true);
                    text += QStringLiteral("\nFollow-up %1: continue with the next section.").arg(i + 1);
                }
                const Completion c = complete(text, load.outputTokens, load.reusePrefix);
                OptSample s;
                s.loadId = load.id;
                s.measurementId = rq.measurementId;
                s.phase = rq.phase;
                s.responseS = c.elapsed;
                s.ttftS = c.ttft;
                const Json *timings = py::get(c.last, "timings");
                const Json *truncated = py::get(c.last, "truncated");
                s.cachedTokens = timings != nullptr && timings->is_object() ? (long long)num(*timings, "cache_n") : 0;
                try {
                    const auto parsed = bench::parseTimingPayload(c.last, c.elapsed, 1, 1);
                    s.promptTps = parsed.promptTps;
                    s.generationTps = parsed.generationTps;
                    s.promptTokens = parsed.promptTokens + (load.reusePrefix ? s.cachedTokens : 0);
                    s.generatedTokens = parsed.generatedTokens;
                    s.draftTokens = parsed.draftTokens;
                    s.draftAccepted = parsed.draftTokensAccepted;
                    const double processed = double(parsed.promptTokens);
                    if (truncated != nullptr && py::truthy(*truncated))
                        s.discarded = QStringLiteral("the prompt was truncated");
                    else if (parsed.generatedTokens < load.outputTokens)
                        s.discarded = QStringLiteral("the answer ended after %1 of %2 tokens")
                                          .arg(parsed.generatedTokens)
                                          .arg(load.outputTokens);
                    else if (load.reusePrefix && processed > 0.5 * double(count))
                        s.discarded = QStringLiteral("the prefix was not reused");
                    else if (!load.reusePrefix && (s.cachedTokens > 0 || processed < 0.98 * double(count)))
                        s.discarded = QStringLiteral("unexpected cache hit or shortened prompt (%1 of %2 tokens processed)")
                                          .arg(parsed.promptTokens)
                                          .arg(count);
                } catch (const BenchmarkFailure &exc) {
                    s.discarded = QString::fromUtf8(exc.what());
                }
                out.samples << s;
            }
        sample(); // also when the run was shorter than one interval
        guard();
    } catch (const BenchmarkCancelled &) {
        finish();
        throw;
    } catch (const BenchmarkBudgetExhausted &) {
        finish();
        throw;
    } catch (const std::exception &exc) {
        finish();
        out.error = clean(QString::fromUtf8(exc.what()));
        const bool timeout = out.error.contains(QLatin1String("timed out"))
                             || out.error.contains(QLatin1String("did not become ready"));
        out.errorKind = violated.load()                                                   ? QStringLiteral("limit")
                        : isMemoryError(out.error + logs.join(QLatin1Char('\n')))         ? QStringLiteral("memory")
                        : timeout                                                         ? QStringLiteral("timeout")
                        : out.startupS                                                    ? QStringLiteral("request")
                                                                                          : QStringLiteral("start");
        if (out.errorKind == QLatin1String("memory")) {
            long long used = 0;
            for (const DeviceMemory &d : before.devices)
                used += std::max<long long>(0, d.totalMb - d.freeMb);
            if (used > 512)
                out.notes << QStringLiteral("%1 MiB VRAM were already in use by other programs before the start.").arg(used);
        }
        return out;
    }
    finish();
    return out;
}

void OptimizerRunner::absorb(OptCandidate &c, const SessionResult &s) const
{
    c.samples << s.samples;
    if (s.startupS)
        c.startups << *s.startupS;
    if (s.firstRequestS)
        c.firstRequests << *s.firstRequestS;
    c.memory.merge(s.memory);
    if (s.ctxPerSlot > 0) {
        c.ctxPerSlot = s.ctxPerSlot;
        c.ctxFromServer = true;
    }
    if (!s.priorityEffective.isEmpty())
        c.priorityEffective = s.priorityEffective;
    if (!s.logTail.isEmpty())
        c.logTail = s.logTail;
    for (const QString &n : s.notes)
        if (!c.notes.contains(n))
            c.notes << n;
    if (c.config.isMoe && isNativeMoeMode(c.config.moeCacheMode)) {
        const QString text = s.moeFit.summary();
        // It measures the free memory at every start, so the choice can move.
        if (c.moeFit.applied() && s.moeFit.applied() && !c.moeFit.sameValues(s.moeFit)) {
            const QString moved = QStringLiteral("Another start of this candidate: %1").arg(text);
            if (!c.notes.contains(moved))
                c.notes << moved;
        } else if (!c.notes.contains(text)) {
            c.notes << text;
        }
        if (s.moeFit.applied() || !c.moeFit.applied())
            c.moeFit = s.moeFit;
    }
    if (!s.error.isEmpty()) {
        c.state = CandidateState::Failed;
        c.reason = s.error;
        c.errorKind = s.errorKind;
    }
}

bool OptimizerRunner::takeResumed(const BuildSpec &build, OptCandidate &c, bool baseline)
{
    // Exploratory samples and memory failures of the interrupted run. The
    // confirmation is always measured again, other failures get a new try.
    const Json *list = m_resume.is_object() ? py::get(m_resume, "candidates") : nullptr;
    if (list == nullptr || !list->is_array() || c.resumed)
        return false;
    for (const auto &old : *list) {
        if (str(old, "fingerprint") != c.fingerprint)
            continue;
        const bool memoryFailure = str(old, "error_kind") == QLatin1String("memory");
        if (memoryFailure && !baseline) {
            c.resumed = true;
            c.state = CandidateState::Failed;
            c.errorKind = QStringLiteral("memory");
            c.reason = str(old, "reason");
            return true;
        }
        if (const QString state = str(old, "state"); state == QLatin1String("failed") || state == QLatin1String("skipped"))
            return false;
        if (const Json *rows = py::get(old, "samples"); rows != nullptr && rows->is_array())
            for (const auto &row : *rows)
                if (const OptSample s = OptSample::fromJson(row); s.phase == kExplore && s.discarded.isEmpty())
                    c.samples << s;
        if (c.samples.isEmpty())
            return false;
        c.resumed = true;
        if (const Json *f = py::get(old, "moe_fit"))
            c.moeFit = MoeFitReport::fromJson(*f);
        if (const Json *m = py::get(old, "memory"))
            c.memory.merge(MemorySummary::fromJson(*m));
        verifyLimits(build, c);
        return true;
    }
    return false;
}

void OptimizerRunner::measure(const BuildSpec &build, const CandidatePtr &c, const QList<LoadProfile> &loadsIn, int samples,
                              const QString &phase, bool baseline)
{
    const bool confirm = phase == kConfirm;
    if (c->failed())
        return;
    if (!confirm && takeResumed(build, *c, baseline) && c->failed())
        return;
    QList<LoadProfile> loads;
    for (const LoadProfile &l : loadsIn)
        if (confirm || loadStats(c->samples, l.id, phase).valid == 0)
            loads << l;
    if (loads.isEmpty())
        return;
    checkStop();
    emitProgress(phase, c->label);
    SessionRequest rq;
    rq.candidateId = c->id;
    rq.measurementId = QStringLiteral("m%1").arg(++m_measurement);
    rq.phase = phase;
    rq.build = &build;
    rq.candidate = c.get();
    rq.loads = loads;
    rq.samples = samples;
    rq.enforceLimits = !baseline; // the user's own profile is measured as it is
    const double start = now();
    SessionResult result;
    try {
        result = runSession(rq);
    } catch (const BenchmarkCancelled &) {
        throw;
    } catch (const BenchmarkBudgetExhausted &) {
        throw;
    } catch (const std::exception &exc) {
        result.error = QString::fromUtf8(exc.what());
        result.errorKind = QStringLiteral("start");
    }
    m_sessionTimes << now() - start;
    m_memoryBuild.clear(); // read again before the next estimate
    ++m_done;
    absorb(*c, result);
    if (!c->failed()) {
        verifyLimits(build, *c);
        auto exclude = [&](const QString &why) {
            c->state = CandidateState::Failed;
            c->errorKind = QStringLiteral("limit");
            c->reason = why;
        };
        if (c->ctxPerSlot < m_r.minCtxPerSlot)
            exclude(QStringLiteral("the server offers %1 tokens per slot, %2 are required")
                        .arg(c->ctxPerSlot)
                        .arg(m_r.minCtxPerSlot));
        else if (const QString v = measuredLimitViolation(c->memory); !v.isEmpty() && !baseline)
            exclude(v);
    }
    for (const QString &n : result.notes)
        if (n.contains(QLatin1String("tokenizers")))
            limitation(n);
    // Later estimates are corrected by what this build really used.
    if (c->memory.vramMeasured() && !c->failed() && !m_vramCorrectionGb.contains(build.id)
        && !isNativeMoeMode(c->config.moeCacheMode)) {
        double used = 0.0;
        for (const DeviceMemory &d : c->memory.devices)
            used += double(std::max<long long>(0, d.startFreeMb - d.freeMb)) / 1024.0;
        m_vramCorrectionGb.insert(build.id,
                                  used - moeVramNeedGb(c->config) - double(c->config.moeDeviceCacheMib) / 1024.0);
    }
    emitProgress(phase, c->label);
    saveCheckpoint();
}

// =============================================================================
// Search

OptimizerRunner::CandidatePtr OptimizerRunner::runStage(const QString &stage, const BuildSpec &build, const CandidatePtr &inc)
{
    const QList<LoadProfile> loads = exploreLoads(stage);
    const int samples = m_r.defaults.budget(m_r.mode).exploreSamples;
    const QList<Proposal> list = proposals(stage, build, *inc);
    if (list.isEmpty())
        return inc;
    CandidatePtr best = inc;
    qsizetype i = 0;
    try {
        measure(build, inc, loads, samples, kExplore, inc == m_baseline);
        for (; i < list.size(); ++i) {
            checkStop();
            const CandidatePtr c = prepare(build, list[i]);
            if (c->failed() || c == best)
                continue;
            measure(build, c, loads, samples, kExplore, c == m_baseline);
            if (c->failed())
                continue;
            const double margin = std::max({m_r.defaults.exploreTolerance, noise(*c, loads), noise(*best, loads)});
            const bool better = best->failed() || advantage(*c, *best, loads) > 1.0 + margin;
            const CandidatePtr other = better ? best : c;
            best = better ? c : best;
            m_bestOfBuild.insert(build.id, best);
            // Equally fast within the scatter, but with more free memory: keep it.
            if (!other->failed() && advantage(*other, *best, loads) >= 1.0 - margin
                && reserveOf(*other) > reserveOf(*best) + kReserveStepMib && !m_reserveCandidates.contains(other))
                m_reserveCandidates << other;
        }
    } catch (const BenchmarkBudgetExhausted &) {
        for (; i < list.size(); ++i)
            skip(list[i].label, QStringLiteral("not tested: time budget"));
        throw;
    }
    return best;
}

void OptimizerRunner::exploreBuild(const BuildSpec &build, const CandidatePtr &seed, double deadline)
{
    m_stageDeadline = deadline;
    CandidatePtr best = seed;
    m_bestOfBuild.insert(build.id, best);
    try {
        for (const QString &stage : stagesFor(m_r.mode)) {
            const QString k = best->config.cacheK, v = best->config.cacheV;
            best = runStage(stage, build, best);
            // Another KV size changes what is left for experts and cache. Max
            // and Deep have their own second pass.
            if (stage == QLatin1String("kv") && m_r.mode == SearchMode::Balanced
                && (best->config.cacheK != k || best->config.cacheV != v)) {
                best = runStage(QStringLiteral("placement"), build, best);
                best = runStage(QStringLiteral("cache"), build, best);
            }
        }
    } catch (const BenchmarkBudgetExhausted &) {
        limitation(QStringLiteral("The search on %1 ended with its share of the time budget; not everything was tested.")
                       .arg(build.label));
    }
    m_stageDeadline = 0.0;
}

void OptimizerRunner::judgeConfirmation(const QList<CandidatePtr> &order) const
{
    for (const CandidatePtr &c : order) {
        if (c->failed())
            continue;
        QStringList open;
        for (const LoadProfile &l : rankedLoads()) {
            QString why;
            if (!statsStable(loadStats(c->samples, l.id, kConfirm), m_r.defaults, &why))
                open << QStringLiteral("%1: %2").arg(l.label, why);
        }
        c->state = open.isEmpty() ? CandidateState::Confirmed : CandidateState::Provisional;
        c->reason = open.join(QStringLiteral("; "));
        c->errorKind = open.isEmpty() ? QString() : QStringLiteral("unstable");
    }
}

void OptimizerRunner::confirm()
{
    const ModeBudget &budget = m_r.defaults.budget(m_r.mode);
    const QList<LoadProfile> common = exploreLoads(QStringLiteral("threads")); // the load everybody has
    const bool withBaseline = m_baseline && !m_baseline->failed();
    QList<CandidatePtr> pool;
    for (const CandidatePtr &c : m_candidates)
        if (!c->failed() && c != m_baseline && loadStats(c->samples, common.value(0).id).valid > 0)
            pool << c;
    if (!pool.isEmpty()) {
        const CandidatePtr reference = withBaseline ? m_baseline : pool.first();
        std::stable_sort(pool.begin(), pool.end(), [&](const CandidatePtr &a, const CandidatePtr &b) {
            return advantage(*a, *reference, common) > advantage(*b, *reference, common);
        });
    }
    QList<CandidatePtr> finalists;
    auto take = [&](const CandidatePtr &c) {
        if (c && !c->failed() && c != m_baseline && !finalists.contains(c))
            finalists << c;
    };
    for (const BuildSpec &b : m_r.builds)
        take(m_bestOfBuild.value(b.id));
    take(m_safe);
    const qsizetype wanted = std::max<qsizetype>(finalists.size(), budget.finalists);
    for (const CandidatePtr &c : pool)
        if (finalists.size() < wanted)
            take(c);
    if (m_r.mode != SearchMode::Quick) {
        for (const CandidatePtr &c : m_reserveCandidates)
            if (finalists.size() <= wanted)
                take(c);
        // Every finalist with speculation gets its own control run without it.
        for (const CandidatePtr &c : QList<CandidatePtr>(finalists)) {
            const QString type = c->effective.value(QStringLiteral("spec_type"));
            if (type.isEmpty() || type == QLatin1String("none") || m_r.locked(QStringLiteral("spec_type")))
                continue;
            if (m_deadline - now() < double((finalists.size() + 1) * budget.rounds + 1) * sessionEstimateS())
                break;
            const BuildSpec &build = *buildById(c->buildId);
            Tuning off;
            off.speculation = false;
            const CandidatePtr control = prepare(
                build, {QStringLiteral("speculation"), QStringLiteral("%1, without speculation").arg(c->label), c->tuning.with(off)});
            if (control->failed() || finalists.contains(control))
                continue;
            measure(build, control, common, budget.exploreSamples, kExplore, control == m_baseline);
            if (!control->failed() && advantage(*control, *c, common) >= 1.0 - m_r.defaults.exploreTolerance)
                take(control);
        }
    }
    // A complete comparison of fewer finalists beats an incomplete one of many.
    const double perSession = sessionEstimateS();
    while (finalists.size() > 1
           && double((finalists.size() + (withBaseline ? 1 : 0)) * budget.rounds) * perSession > m_deadline - now()) {
        limitation(QStringLiteral("Not confirmed for lack of time: %1").arg(finalists.last()->label));
        finalists.removeLast();
    }
    QList<CandidatePtr> order = finalists;
    if (withBaseline)
        order.prepend(m_baseline);
    m_planned = m_done + int(order.size()) * budget.rounds;
    try {
        for (int round = 0; round < std::max(budget.rounds, budget.maxRounds); ++round) {
            QList<CandidatePtr> turn = order;
            if (round >= budget.rounds) // only what still scatters
                turn.erase(std::remove_if(turn.begin(), turn.end(),
                                          [](const CandidatePtr &c) { return c->state == CandidateState::Confirmed; }),
                           turn.end());
            if (turn.isEmpty())
                break;
            if (round > 0) // another starting point every time, so drift hits everybody
                std::rotate(turn.begin(), turn.begin() + round % turn.size(), turn.end());
            if (round % 2 == 1)
                std::reverse(turn.begin(), turn.end());
            for (const CandidatePtr &c : turn)
                measure(*buildById(c->buildId), c, m_loads, budget.samplesPerRound, kConfirm, c == m_baseline);
            judgeConfirmation(order);
        }
    } catch (...) {
        judgeConfirmation(order);
        throw;
    }
}

void OptimizerRunner::select()
{
    const QList<LoadProfile> ranked = rankedLoads();
    m_recommended.clear();
    QList<CandidatePtr> eligible;
    bool unverified = false;
    for (const CandidatePtr &c : m_candidates) {
        if (c->state != CandidateState::Confirmed)
            continue;
        if (c->limitsVerified)
            eligible << c;
        else
            unverified = true;
    }
    if (eligible.isEmpty()) {
        m_bestReason = unverified
                           ? QStringLiteral("No recommendation: a required memory limit was violated or could not be measured.")
                           : QStringLiteral("No candidate was confirmed.");
        return;
    }
    auto top = [&](const QList<CandidatePtr> &list) {
        CandidatePtr best = list.first();
        for (const CandidatePtr &c : list)
            if (advantage(*c, *best, ranked, kConfirm) > 1.0)
                best = c;
        return best;
    };
    const CandidatePtr fastest = top(eligible);
    // Practically equal results: more free memory first, then the current profile.
    QList<CandidatePtr> equal;
    double reserve = 0.0;
    for (const CandidatePtr &c : eligible) {
        const double margin =
            std::max({m_r.defaults.tolerance, noise(*c, ranked, kConfirm), noise(*fastest, ranked, kConfirm)});
        if (c != fastest && advantage(*c, *fastest, ranked, kConfirm) < 1.0 - margin)
            continue;
        equal << c;
        reserve = std::max(reserve, reserveOf(*c));
    }
    QList<CandidatePtr> roomy;
    for (const CandidatePtr &c : equal)
        if (reserveOf(*c) >= reserve - kReserveStepMib)
            roomy << c;
    const CandidatePtr best = roomy.contains(m_baseline) ? m_baseline : top(roomy);
    m_recommended = best->id;
    if (best == m_baseline)
        m_bestReason = QStringLiteral("No confirmed candidate was better than the current profile beyond the measured scatter.");
    else if (best != fastest)
        m_bestReason = QStringLiteral("Equally good within the measured scatter, with more free memory.");
    else if (m_r.goal == SearchGoal::ResponseTime && reachesTarget(*best, ranked, kConfirm))
        m_bestReason = QStringLiteral("Lowest weighted response time of the confirmed candidates.");
    else
        m_bestReason = QStringLiteral("Highest confirmed generation rate over the required loads.");
}

bool OptimizerRunner::resumeFrom(const Json &record)
{
    if (!record.is_object() || num(record, "schema") != kOptimizerSchema || m_r.builds.isEmpty()
        || str(record, "identity_key") != identityKey())
        return false;
    m_resume = record;
    return true;
}

// A safe automatic plan under its own name; context and KV types stay.
OptimizerRunner::CandidatePtr OptimizerRunner::safeStart(const BuildSpec &first)
{
    limitation(QStringLiteral("The current profile could not be measured, so no gain in percent is stated."));
    if (!first.compute)
        return nullptr;
    const TunedConfig &b = first.options.baseConfig;
    try {
        ComputeArgs a = *first.compute;
        a.userCtx = b.ctx;
        a.forceCacheK = b.cacheK;
        a.forceCacheV = b.cacheV;
        a.forceNParallel = std::max<long long>(1, b.nParallel);
        a.kvUnified = b.kvUnified;
        TunedConfig safe = computeConfig(a);
        safe.sampling = b.sampling;
        safe.extraCliFlags = b.extraCliFlags;
        m_bases.insert(first.id, safe);
    } catch (const std::exception &exc) {
        limitation(QStringLiteral("No safe starting configuration: %1").arg(QString::fromUtf8(exc.what())));
        return nullptr;
    }
    const CandidatePtr c = prepare(first, {QStringLiteral("safe"), QStringLiteral("Safe starting configuration"), {}});
    if (c != m_baseline)
        measure(first, c, rankedLoads(), m_r.defaults.budget(m_r.mode).exploreSamples, kExplore, false);
    return c->failed() ? nullptr : c;
}

Json OptimizerRunner::run()
{
    const OptimizerPlan preview = plan();
    if (!preview.conflicts.isEmpty())
        throw BenchmarkFailure(preview.conflicts.join(QLatin1Char('\n')));
    identityKey();
    resetSearch(); // the plan only looked ahead
    m_planned = preview.sessions;
    m_started = now();
    m_deadline = m_started + m_r.budgetS;
    const BuildSpec &first = m_r.builds.first();
    const int samples = m_r.defaults.budget(m_r.mode).exploreSamples;
    try {
        // 1. Baseline: the unchanged profile on the current build.
        m_bases.insert(first.id, first.options.baseConfig);
        m_baseline = prepare(first, {QStringLiteral("baseline"), QStringLiteral("Current profile"), {}}, true);
        measure(first, m_baseline, rankedLoads(), samples, kExplore, true);
        if (m_baseline->failed())
            m_safe = safeStart(first);
        if (const CandidatePtr seed = m_safe ? m_safe : m_baseline; !seed->failed()) {
            // 2. Other builds: the same settings, short functional test first.
            QList<std::pair<const BuildSpec *, CandidatePtr>> seeds{{&first, seed}};
            for (const BuildSpec &b : m_r.builds) {
                if (b.id == first.id)
                    continue;
                const CandidatePtr c = seedFor(b);
                if (!c)
                    continue;
                measure(b, c, exploreLoads(QStringLiteral("threads")), samples, kExplore, false);
                measure(b, c, rankedLoads(), samples, kExplore, false);
                if (c->failed())
                    skip(b.label, c->reason);
                else
                    seeds.append({&b, c});
            }
            // 3.-6. Stages; every build gets the same share of what is left.
            const double exploreEnd = m_started + m_r.budgetS * (1.0 - m_r.defaults.confirmReserveShare);
            for (qsizetype i = 0; i < seeds.size(); ++i)
                exploreBuild(*seeds[i].first, seeds[i].second,
                             now() + std::max(1e-6, (exploreEnd - now()) / double(seeds.size() - i)));
            // 7. Confirmation
            confirm();
        }
        m_status = m_safe || !m_baseline->failed() ? QStringLiteral("complete") : QStringLiteral("failed");
        if (m_status == QLatin1String("failed"))
            m_statusReason = m_baseline->reason;
    } catch (const BenchmarkCancelled &) {
        m_status = QStringLiteral("cancelled");
        m_statusReason = QStringLiteral("Cancelled. Completed measurements were kept.");
    } catch (const BenchmarkBudgetExhausted &) {
        m_status = QStringLiteral("budget");
        m_statusReason = QStringLiteral("The time budget ended before the confirmation was complete.");
    }
    m_stageDeadline = 0.0;
    for (const CandidatePtr &c : m_candidates)
        if (!c->failed() && c->samples.isEmpty()) {
            c->state = CandidateState::Skipped;
            c->reason = QStringLiteral("not measured before the end of the run");
        }
    select();
    emitProgress(QStringLiteral("finished"), m_status);
    saveCheckpoint();
    return record();
}

std::optional<TunedConfig> OptimizerRunner::configOf(const QString &id) const
{
    for (const CandidatePtr &c : m_candidates)
        if (c->id == id)
            return c->config;
    return std::nullopt;
}

// =============================================================================
// Record

Json OptimizerRunner::targetJson(const OptCandidate &c) const
{
    Json t = Json::object();
    t["tps"] = optNum(m_r.targetTps);
    if (!m_r.targetTps) {
        t["status"] = "none";
        return t;
    }
    Json rows = Json::array();
    for (const LoadProfile &l : rankedLoads()) {
        const LoadStats s = loadStats(c.samples, l.id, kConfirm);
        Json row = Json::object();
        row["load"] = l.id.toStdString();
        row["generation_tps"] = s.valid > 0 ? Json(s.generationTps) : Json(nullptr);
        row["difference_tps"] = s.valid > 0 ? Json(s.generationTps - *m_r.targetTps) : Json(nullptr);
        row["met"] = s.valid > 0 && s.generationTps >= *m_r.targetTps;
        rows.push_back(row);
    }
    t["status"] = reachesTarget(c, rankedLoads(), kConfirm) ? "met" : "missed";
    t["loads"] = rows;
    if (t["status"] == "missed") {
        // What was observed on the best candidate; no guess at a cause.
        Json seen = Json::array();
        auto add = [&seen](const QString &text) { seen.push_back(text.toStdString()); };
        if (const auto vram = c.memory.minFreeVramMb())
            add(QStringLiteral("Lowest free VRAM %1 MiB, %2 MiB reserve required").arg(*vram).arg((long long)m_r.vramReserveMib));
        if (c.memory.ramMeasured())
            add(QStringLiteral("Highest RAM use %1%, %2% allowed")
                    .arg(pyFixed(c.memory.ramMaxPercent(), 0), pyFixed(m_r.maxRamPercent, 0)));
        if (c.moeFit.applied() && c.moeFit.coveragePercent)
            add(QStringLiteral("The MoE cache holds %1% of the experts in RAM").arg(pyFixed(*c.moeFit.coveragePercent, 0)));
        for (const LoadProfile &l : rankedLoads())
            if (const LoadStats s = loadStats(c.samples, l.id, kConfirm); s.draftAcceptance)
                add(QStringLiteral("%1: %2% of the drafted tokens were accepted")
                        .arg(l.label, pyFixed(*s.draftAcceptance * 100, 0)));
        t["observed"] = seen;
    }
    return t;
}

namespace {

Json settingDifferences(const OptCandidate &a, const OptCandidate &b)
{
    Json diff = Json::array();
    for (const QString &key : parameterKeys()) {
        const QString was = a.effective.value(key), is = b.effective.value(key);
        if (was == is)
            continue;
        Json row = Json::object();
        row["key"] = key.toStdString();
        row["base"] = was.toStdString();
        row["best"] = is.toStdString();
        diff.push_back(row);
    }
    return diff;
}

} // namespace

Json OptimizerRunner::comparisonJson(const OptCandidate &base, const OptCandidate &best) const
{
    Json j = Json::object();
    const auto a = weighted(base, rankedLoads(), kConfirm), b = weighted(best, rankedLoads(), kConfirm);
    const bool valid = base.state == CandidateState::Confirmed; // no gain without a confirmed reference
    auto put = [&](const char *key, double x, double y) {
        Json row = Json::object();
        row["base"] = x > 0 ? Json(x) : Json(nullptr);
        row["best"] = y > 0 ? Json(y) : Json(nullptr);
        row["change_percent"] = valid && x > 0 && y > 0 ? Json(100.0 * (y / x - 1.0)) : Json(nullptr);
        j[key] = row;
    };
    put("generation_tps", weightedGenerationTps(a), weightedGenerationTps(b));
    put("response_s", weightedResponseS(a), weightedResponseS(b));
    j["settings"] = settingDifferences(base, best);
    const QString k = QStringLiteral("cache_k"), v = QStringLiteral("cache_v");
    j["kv_changed"] = base.effective.value(k) != best.effective.value(k) || base.effective.value(v) != best.effective.value(v);
    j["build_changed"] = base.buildId != best.buildId;
    return j;
}

Json OptimizerRunner::buildComparisonJson() const
{
    // First the same settings on every build, then the best of each.
    auto measured = [this](Json &row, const OptCandidate &c, const QString &phase) {
        row["candidate"] = c.id.toStdString();
        const auto items = weighted(c, rankedLoads(), phase);
        row["generation_tps"] = items.isEmpty() ? Json(nullptr) : Json(weightedGenerationTps(items));
        row["response_s"] = items.isEmpty() ? Json(nullptr) : Json(weightedResponseS(items));
    };
    const CandidatePtr reference = m_safe ? m_safe : m_baseline;
    Json identical = Json::array(), bestOf = Json::array();
    for (const BuildSpec &b : m_r.builds) {
        Json row = Json::object();
        row["build"] = b.id.toStdString();
        row["label"] = b.label.toStdString();
        Json best = row;
        const CandidatePtr same = b.id == m_r.builds.first().id ? reference : m_identicalOfBuild.value(b.id);
        if (same) {
            measured(row, *same, kExplore);
            row["problem"] = same->failed() ? same->reason.toStdString() : std::string();
            row["differences"] = same->failed() || !reference ? Json::array() : settingDifferences(*reference, *same);
        } else {
            row["problem"] = b.incompatible.isEmpty() ? std::string("not tested") : b.incompatible.toStdString();
        }
        identical.push_back(row);
        if (const CandidatePtr top = m_bestOfBuild.value(b.id)) {
            measured(best, *top, top->state == CandidateState::Confirmed ? kConfirm : QString());
            best["state"] = candidateStateName(top->state).toStdString();
            bestOf.push_back(best);
        }
    }
    Json out = Json::object();
    out["identical"] = identical;
    out["best"] = bestOf;
    return out;
}

Json OptimizerRunner::record() const
{
    Json j = Json::object();
    j["schema"] = kOptimizerSchema;
    j["search_version"] = kOptimizerSearchVersion;
    j["kind"] = "advanced-optimization";
    j["run_id"] = m_runId.toStdString();
    j["started_at"] = m_startedAt.toStdString();
    j["saved_at"] = nowIso().toStdString();
    j["elapsed_s"] = m_started > 0 ? pyRound(now() - m_started, 1) : 0.0;
    j["status"] = m_status.toStdString();
    j["status_reason"] = m_statusReason.toStdString();
    j["identity_key"] = m_identityKey.toStdString();
    j["identity"] = m_identity;
    j["request"] = m_r.toJson();
    if (!m_r.builds.isEmpty()) {
        j["model_name"] = m_r.builds.first().options.model.name.toStdString();
        j["model_path"] = m_r.builds.first().options.model.path.toStdString();
    }
    Json loads = Json::array();
    for (const ResolvedLoad &l : m_resolved) {
        Json x = l.load.toJson();
        x["valid"] = l.valid;
        x["reason"] = l.reason.toStdString();
        loads.push_back(x);
    }
    j["loads"] = loads;
    Json skipped = Json::array();
    for (const auto &[option, reason] : m_skipped) {
        Json row = Json::object();
        row["option"] = option.toStdString();
        row["reason"] = reason.toStdString();
        skipped.push_back(row);
    }
    j["skipped"] = skipped;
    j["limitations"] = strings(m_limitations);
    Json list = Json::array();
    CandidatePtr best;
    for (const CandidatePtr &c : m_candidates) {
        list.push_back(c->toJson(m_loads));
        if (c->id == m_recommended)
            best = c;
    }
    j["candidates"] = list;
    j["baseline_id"] = m_baseline ? Json(m_baseline->id.toStdString()) : Json(nullptr);
    j["baseline_valid"] = m_baseline && m_baseline->state == CandidateState::Confirmed;
    j["safe_id"] = m_safe ? Json(m_safe->id.toStdString()) : Json(nullptr);
    j["recommended_id"] = best ? Json(best->id.toStdString()) : Json(nullptr);
    j["recommended_reason"] = m_bestReason.toStdString();
    if (best) {
        j["target"] = targetJson(*best);
        if (m_baseline)
            j["comparison"] = comparisonJson(*m_baseline, *best);
    } else {
        Json t = Json::object();
        t["tps"] = optNum(m_r.targetTps);
        t["status"] = m_r.targetTps ? "open" : "none";
        j["target"] = t;
    }
    if (m_r.builds.size() > 1)
        j["build_comparison"] = buildComparisonJson();
    return j;
}

} // namespace autotuner::tuning::opt
