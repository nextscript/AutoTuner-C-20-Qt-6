// Advanced optimization, data side: defaults, loads, effective settings,
// identities, statistics, records and their storage. The search itself is in
// Optimizer.cpp.

#include "tuning/Optimizer.h"
#include "tuning/OptimizerDetail.h"

#include "core/AppPaths.h"
#include "gguf/MetadataCache.h" // statSignature
#include "llama/LlamaRuntime.h"
#include "tuning/Placement.h" // pyFixed, pyRound

#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QFileInfo>

#include <algorithm>
#include <cmath>
#include <limits>

namespace autotuner::tuning::opt {

using namespace detail;

namespace {

double spreadOf(const QList<double> &v)
{
    if (v.isEmpty())
        return 0.0;
    const auto [lo, hi] = std::minmax_element(v.begin(), v.end());
    return *hi > 0 ? (*hi - *lo) / *hi : 1.0;
}

} // namespace

// =============================================================================
// Names and defaults

QString searchModeName(SearchMode mode)
{
    switch (mode) {
    case SearchMode::Quick: return QStringLiteral("quick");
    case SearchMode::MaxPerformance: return QStringLiteral("max");
    case SearchMode::Deep: return QStringLiteral("deep");
    case SearchMode::Balanced: break;
    }
    return QStringLiteral("balanced");
}

SearchMode searchModeFromName(const QString &name)
{
    if (name == QLatin1String("quick"))
        return SearchMode::Quick;
    if (name == QLatin1String("max"))
        return SearchMode::MaxPerformance;
    if (name == QLatin1String("deep"))
        return SearchMode::Deep;
    return SearchMode::Balanced;
}

QString searchGoalName(SearchGoal goal)
{
    return goal == SearchGoal::Throughput ? QStringLiteral("throughput") : QStringLiteral("response");
}

const ModeBudget &SearchDefaults::budget(SearchMode mode) const
{
    switch (mode) {
    case SearchMode::Quick: return quick;
    case SearchMode::MaxPerformance: return max;
    case SearchMode::Deep: return deep;
    case SearchMode::Balanced: break;
    }
    return balanced;
}

void SearchDefaults::apply(const Json &o)
{
    if (!o.is_object())
        return;
    auto set = [&o](const char *key, auto &target, double lo, double hi) {
        if (const auto v = optNumOf(o, key); v && *v >= lo && *v <= hi)
            target = static_cast<std::remove_reference_t<decltype(target)>>(*v);
    };
    auto list = [&o](const char *key, auto &target, double lo, double hi) {
        const Json *v = py::get(o, key);
        if (v == nullptr || !v->is_array())
            return;
        using List = std::remove_reference_t<decltype(target)>;
        List out;
        for (const auto &x : *v)
            if (x.is_number() && x.get<double>() >= lo && x.get<double>() <= hi)
                out << static_cast<typename List::value_type>(x.get<double>());
        if (!out.isEmpty())
            target = out;
    };
    list("cache_factors", cacheFactors, 0.05, 20.0);
    list("placement_fractions", placementFractions, 0.001, 1.0);
    list("draft_depths", draftDepths, 1, 64);
    list("draft_p_mins", draftPMins, 0.0, 1.0);
    list("context_depths", contextDepths, 1, 1e8);
    set("near_capacity_share", nearCapacityShare, 0.1, 1.0);
    set("template_reserve_tokens", templateReserveTokens, 0, 65536);
    set("min_confirm_samples", minConfirmSamples, 3, 50);
    set("tolerance", tolerance, 0.0, 0.5);
    set("explore_tolerance", exploreTolerance, 0.0, 0.5);
    set("max_spread", maxSpread, 0.01, 1.0);
    set("outlier_share", outlierShare, 0.0, 0.5);
    set("confirm_reserve_share", confirmReserveShare, 0.1, 0.8);
    set("memory_interval_s", memoryIntervalS, 0.1, 60.0);
    set("startup_timeout_s", startupTimeoutS, 1.0, 7200.0);
    set("request_timeout_s", requestTimeoutS, 1.0, 86400.0);
    set("vram_reserve_mib", vramReserveMib, 0, 1 << 20);
    set("max_ram_percent", maxRamPercent, 1.0, 100.0);
    set("assumed_load_gb_per_s", assumedLoadGbPerS, 0.01, 1000.0);
    set("assumed_prompt_tps", assumedPromptTps, 0.1, 1e6);
    set("assumed_generation_tps", assumedGenerationTps, 0.1, 1e6);
    const std::pair<const char *, ModeBudget *> modes[] = {
        {"quick", &quick}, {"balanced", &balanced}, {"max", &max}, {"deep", &deep}};
    for (const auto &[name, b] : modes) {
        const Json *m = py::get(o, name);
        if (m == nullptr || !m->is_object())
            continue;
        auto count = [m = m](const char *key, int &target, int hi) {
            if (const auto v = optNumOf(*m, key); v && *v >= 1 && *v <= hi)
                target = int(*v);
        };
        count("finalists", b->finalists, 20);
        count("rounds", b->rounds, 20);
        count("samples_per_round", b->samplesPerRound, 20);
        count("max_rounds", b->maxRounds, 40);
        count("explore_samples", b->exploreSamples, 20);
        count("draft_p_min_steps", b->draftPMinSteps, 20);
        if (const auto v = optNumOf(*m, "budget_minutes"); v && *v >= 1 && *v <= 10080)
            b->budgetMinutes = *v;
    }
}

SearchDefaults SearchDefaults::load()
{
    SearchDefaults d;
    QFile f(appDataDir(false) + QStringLiteral("/optimizer_defaults.json"));
    if (f.open(QIODevice::ReadOnly) && f.size() < 1024 * 1024) {
        const QByteArray bytes = f.readAll();
        d.apply(Json::parse(bytes.constData(), bytes.constData() + bytes.size(), nullptr, false));
    }
    return d;
}

// =============================================================================
// Loads

Json LoadProfile::toJson() const
{
    return Json{{"id", id.toStdString()},        {"label", label.toStdString()},  {"kind", kind.toStdString()},
                {"prompt_tokens", promptTokens}, {"output_tokens", outputTokens}, {"weight", weight},
                {"required", required},          {"reuse_prefix", reusePrefix}};
}

QList<ResolvedLoad> resolveLoads(const QList<LoadProfile> &loads, long long ctxPerSlot, long long templateReserve)
{
    QList<ResolvedLoad> out;
    for (const LoadProfile &l : loads) {
        ResolvedLoad r;
        r.load = l;
        if (l.promptTokens < 1 || l.outputTokens < 1) {
            r.valid = false;
            r.reason = QStringLiteral("Prompt and output need at least one token.");
        } else if (l.promptTokens + l.outputTokens + templateReserve > ctxPerSlot) {
            r.valid = false;
            r.reason = QStringLiteral("%1 prompt + %2 output + %3 reserve tokens do not fit into %4 tokens per slot.")
                           .arg(l.promptTokens)
                           .arg(l.outputTokens)
                           .arg(templateReserve)
                           .arg(ctxPerSlot);
        }
        out << r;
    }
    return out;
}

QList<LoadProfile> defaultLoads(const QString &profile, SearchMode mode, long long ctxPerSlot, const SearchDefaults &d)
{
    // Short enough to leave room for the prompt on small contexts.
    const long long output = std::clamp<long long>(ctxPerSlot / 8, 16, 256);
    const long long room = ctxPerSlot - output - d.templateReserveTokens;
    QList<LoadProfile> out;
    auto add = [&](const QString &kind, const QString &label, long long prompt, double weight) {
        prompt = std::min(prompt, room);
        if (prompt < 16)
            return;
        for (const LoadProfile &l : out)
            if (l.kind == kind && l.promptTokens == prompt)
                return;
        LoadProfile l;
        l.id = QStringLiteral("%1-%2").arg(kind).arg(prompt);
        l.label = label;
        l.kind = kind;
        l.promptTokens = prompt;
        l.outputTokens = output;
        l.weight = weight;
        out << l;
    };
    QList<long long> depths;
    for (const long long depth : d.contextDepths)
        if (depth <= room)
            depths << depth;
    if (depths.isEmpty())
        depths << std::max<long long>(16, room / 2);
    const bool quick = mode == SearchMode::Quick;
    const bool deep = mode == SearchMode::Deep;
    const QString chat = QStringLiteral("chat"), code = QStringLiteral("code"), doc = QStringLiteral("document");
    if (profile == code) {
        add(code, QStringLiteral("Code"), depths.first(), 0.6);
        if (!quick && depths.size() > 1)
            add(code, QStringLiteral("Code, large files"), depths[1], 0.4);
        if (deep && depths.size() > 2)
            add(code, QStringLiteral("Code, whole project"), depths[2], 0.1);
    } else if (profile == doc) {
        const qsizetype count = quick ? 1 : deep ? depths.size() : std::min<qsizetype>(2, depths.size());
        for (qsizetype i = 0; i < count; ++i)
            add(doc, QStringLiteral("Long document"), depths[i], 1.0);
        if (deep)
            add(doc, QStringLiteral("Near the context limit"), (long long)(double(room) * d.nearCapacityShare), 0.5);
    } else if (profile == QLatin1String("mixed")) {
        add(chat, QStringLiteral("Chat"), depths.first(), 0.5);
        if (!quick) {
            add(code, QStringLiteral("Code"), depths.first(), 0.3);
            add(doc, QStringLiteral("Long document"), depths.value(1, depths.first()), 0.2);
        }
    } else {
        add(chat, QStringLiteral("Chat"), depths.first(), 0.7);
        if (!quick && depths.size() > 1)
            add(chat, QStringLiteral("Chat, long history"), depths[1], 0.3);
        if (deep && depths.size() > 2)
            add(chat, QStringLiteral("Chat, very long history"), depths[2], 0.1);
    }
    return out;
}

// =============================================================================
// Request

const ParameterLock *OptimizerRequest::lock(const QString &key) const
{
    for (const ParameterLock &l : locks)
        if (l.key == key)
            return &l;
    return nullptr;
}

bool OptimizerRequest::locked(const QString &key) const
{
    return lock(key) != nullptr;
}

Json OptimizerRequest::toJson() const
{
    Json j = Json::object();
    j["mode"] = searchModeName(mode).toStdString();
    j["goal"] = searchGoalName(goal).toStdString();
    j["target_tps"] = optNum(targetTps);
    j["min_ctx_per_slot"] = minCtxPerSlot;
    j["vram_reserve_mib"] = vramReserveMib;
    j["max_ram_percent"] = maxRamPercent;
    j["allowed_cache_k"] = strings(allowedCacheK);
    j["allowed_cache_v"] = strings(allowedCacheV);
    j["budget_s"] = budgetS;
    j["test_priority"] = testPriority;
    j["test_load_modes"] = testLoadModes;
    Json lockList = Json::array();
    for (const ParameterLock &l : locks)
        lockList.push_back(
            Json{{"key", l.key.toStdString()}, {"value", l.value.toStdString()}, {"origin", l.origin.toStdString()}});
    j["locks"] = lockList;
    Json loadList = Json::array();
    for (const LoadProfile &l : loads)
        loadList.push_back(l.toJson());
    j["loads"] = loadList;
    Json buildList = Json::array();
    for (const BuildSpec &b : builds)
        buildList.push_back(Json{{"id", b.id.toStdString()},
                                 {"label", b.label.toStdString()},
                                 {"version", b.version.toStdString()},
                                 {"backend", b.backend.toStdString()},
                                 {"binary", b.options.runtimeBinary.toStdString()},
                                 {"current", b.current},
                                 {"incompatible", b.incompatible.toStdString()}});
    j["builds"] = buildList;
    return j;
}

// =============================================================================
// Effective settings

const QStringList &parameterKeys()
{
    static const QStringList keys{
        QStringLiteral("ctx"),              QStringLiteral("parallel"),       QStringLiteral("threads"),
        QStringLiteral("batch_threads"),    QStringLiteral("batch"),          QStringLiteral("ubatch"),
        QStringLiteral("ngl"),              QStringLiteral("n_cpu_moe"),      QStringLiteral("moe_device_cache"),
        QStringLiteral("moe_host_cache"),   QStringLiteral("moe_fit"),        QStringLiteral("cache_k"),
        QStringLiteral("cache_v"),
        QStringLiteral("flash_attn"),       QStringLiteral("spec_type"),      QStringLiteral("draft_n_max"),
        QStringLiteral("draft_p_min"),      QStringLiteral("load_mode"),      QStringLiteral("lazy_mode"),
        QStringLiteral("priority")};
    return keys;
}

QString parameterLabel(const QString &key)
{
    static const QHash<QString, QString> labels{
        {QStringLiteral("ctx"), QStringLiteral("Context")},
        {QStringLiteral("parallel"), QStringLiteral("Slots")},
        {QStringLiteral("threads"), QStringLiteral("Threads")},
        {QStringLiteral("batch_threads"), QStringLiteral("Batch threads")},
        {QStringLiteral("batch"), QStringLiteral("Batch")},
        {QStringLiteral("ubatch"), QStringLiteral("UBatch")},
        {QStringLiteral("ngl"), QStringLiteral("GPU layers")},
        {QStringLiteral("n_cpu_moe"), QStringLiteral("Layers with CPU experts")},
        {QStringLiteral("moe_device_cache"), QStringLiteral("MoE cache, GPU (MiB)")},
        {QStringLiteral("moe_host_cache"), QStringLiteral("MoE cache, RAM (MiB)")},
        {QStringLiteral("moe_fit"), QStringLiteral("Native MoE automatic")},
        {QStringLiteral("cache_k"), QStringLiteral("KV cache type K")},
        {QStringLiteral("cache_v"), QStringLiteral("KV cache type V")},
        {QStringLiteral("flash_attn"), QStringLiteral("Flash Attention")},
        {QStringLiteral("spec_type"), QStringLiteral("Speculation (MTP / draft)")},
        {QStringLiteral("draft_n_max"), QStringLiteral("Draft n-max")},
        {QStringLiteral("draft_p_min"), QStringLiteral("Draft p-min")},
        {QStringLiteral("load_mode"), QStringLiteral("Load mode")},
        {QStringLiteral("lazy_mode"), QStringLiteral("Lazy mode")},
        {QStringLiteral("priority"), QStringLiteral("Process priority")}};
    return labels.value(key, key);
}

QString parameterForFlag(const QString &flag)
{
    static const QHash<QString, QString> map = [] {
        QHash<QString, QString> m;
        auto add = [&m](const char *key, std::initializer_list<const char *> flags) {
            for (const char *f : flags)
                m.insert(QString::fromLatin1(f), QString::fromLatin1(key));
        };
        add("ctx", {"-c", "--ctx-size"});
        add("parallel", {"-np", "--parallel"});
        add("threads", {"-t", "--threads"});
        add("batch_threads", {"-tb", "--threads-batch"});
        add("batch", {"-b", "--batch-size"});
        add("ubatch", {"-ub", "--ubatch-size"});
        add("ngl", {"-ngl", "--gpu-layers", "--n-gpu-layers"});
        add("n_cpu_moe", {"-ncmoe", "--n-cpu-moe", "-cmoe", "--cpu-moe"});
        add("cache_k", {"-ctk", "--cache-type-k"});
        add("cache_v", {"-ctv", "--cache-type-v"});
        add("flash_attn", {"-fa", "--flash-attn"});
        add("spec_type", {"--spec-type", "-md", "--model-draft", "--spec-draft-model"});
        add("draft_n_max", {"--spec-draft-n-max", "--draft", "--draft-n", "--draft-max"});
        add("draft_p_min", {"--spec-draft-p-min", "--draft-p-min"});
        add("load_mode", {"-lm", "--load-mode", "--no-mmap", "--mmap", "--mlock"});
        add("lazy_mode", {"-lzm", "--lazy-mode", "--tensor-read-lazy"});
        add("priority", {"--prio"});
        for (const QString &f : llama::moeDeviceCacheFlagAliases())
            m.insert(f, QStringLiteral("moe_device_cache"));
        for (const QString &f : llama::moeHostCacheFlagAliases())
            m.insert(f, QStringLiteral("moe_host_cache"));
        return m;
    }();
    return map.value(flag.section(QLatin1Char('='), 0, 0));
}

QMap<QString, QString> effectiveSettings(const QStringList &cmd)
{
    QMap<QString, QString> out;
    for (qsizetype i = 1; i < cmd.size(); ++i) {
        const QString &tok = cmd[i];
        if (!tok.startsWith(QLatin1Char('-')))
            continue;
        if (tok == QLatin1String("--moe-cache-fit")) { // a switch without a value
            out.insert(QStringLiteral("moe_fit"), QStringLiteral("on"));
            continue;
        }
        const QString key = parameterForFlag(tok);
        if (key.isEmpty())
            continue;
        const QString flag = tok.section(QLatin1Char('='), 0, 0);
        QString value = tok.contains(QLatin1Char('=')) ? tok.section(QLatin1Char('='), 1) : cmd.value(i + 1);
        if (flag == QLatin1String("--no-mmap"))
            value = QStringLiteral("none");
        else if (flag == QLatin1String("--mmap"))
            value = QStringLiteral("mmap");
        else if (flag == QLatin1String("--mlock"))
            value = QStringLiteral("mlock");
        else if (flag == QLatin1String("-cmoe") || flag == QLatin1String("--cpu-moe"))
            value = QStringLiteral("all");
        else if (key == QLatin1String("flash_attn") && (value.isEmpty() || value.startsWith(QLatin1Char('-'))))
            value = QStringLiteral("on");
        if (key == QLatin1String("spec_type") && flag != QLatin1String("--spec-type")) {
            if (!out.contains(key)) // a drafter without an explicit type
                out.insert(key, QStringLiteral("draft model"));
            continue;
        }
        out.insert(key, value);
    }
    // Native mode always passes --cpu-moe; it is not a value of the user.
    if (out.contains(QStringLiteral("moe_fit")) && out.value(QStringLiteral("n_cpu_moe")) == QLatin1String("all"))
        out.remove(QStringLiteral("n_cpu_moe"));
    return out;
}

QStringList parametersInArguments(const QStringList &arguments)
{
    QStringList out;
    for (const QString &a : arguments)
        if (a.startsWith(QLatin1Char('-')))
            if (const QString key = parameterForFlag(a); !key.isEmpty() && !out.contains(key))
                out << key;
    return out;
}

QStringList redactedArguments(const QStringList &arguments)
{
    static const QStringList secret{QStringLiteral("--api-key"),      QStringLiteral("--api-key-file"),
                                    QStringLiteral("--connect-code"), QStringLiteral("--hf-token"),
                                    QStringLiteral("-hft"),           QStringLiteral("--ssl-key-file")};
    const QString mark = QStringLiteral("<redacted>");
    QStringList out;
    bool hide = false;
    for (const QString &a : arguments) {
        if (hide) {
            out << mark;
            hide = false;
            continue;
        }
        const QString flag = a.section(QLatin1Char('='), 0, 0);
        if (secret.contains(flag) && a.contains(QLatin1Char('='))) {
            out << flag + QLatin1Char('=') + mark;
            continue;
        }
        out << a;
        hide = secret.contains(a);
    }
    return out;
}

QString quotedCommand(const QStringList &arguments)
{
    QStringList out;
    for (const QString &a : arguments) {
        const bool quote = a.isEmpty() || std::any_of(a.begin(), a.end(), [](QChar c) {
            return c.isSpace() || QStringLiteral("\"'&|<>^();$`").contains(c);
        });
        if (!quote) {
            out << a;
            continue;
        }
        QString v = a;
#ifdef Q_OS_WIN
        v.replace(QLatin1Char('"'), QStringLiteral("\\\""));
        out << QLatin1Char('"') + v + QLatin1Char('"');
#else
        v.replace(QLatin1Char('\''), QStringLiteral("'\\''"));
        out << QLatin1Char('\'') + v + QLatin1Char('\'');
#endif
    }
    return out.join(QLatin1Char(' '));
}

// =============================================================================
// Identity

Json fileIdentity(const QString &path)
{
    qint64 size = 0;
    long long mtime = 0;
    if (!gguf::statSignature(path, &size, &mtime))
        size = mtime = 0;
    return Json{{"path", QDir::cleanPath(QDir::fromNativeSeparators(path)).toStdString()},
                {"size", size},
                {"mtime_ns", mtime}};
}

Json buildFingerprint(const QString &binary)
{
    QString resolved = llama::resolveBinary(binary);
    if (resolved.isEmpty())
        resolved = binary;
    Json j = fileIdentity(resolved);
    j["version"] = llama::probeBuildInfo(binary).toStdString();
    j["options"] = sha(llama::probeHelpText(binary).value_or(QString()).toUtf8()).left(16).toStdString();
    // A thin llama-server loads its backends from neighbouring libraries.
    QByteArray libs;
    const QStringList patterns{QStringLiteral("*.dll"), QStringLiteral("*.so"), QStringLiteral("*.so.*"),
                               QStringLiteral("*.dylib")};
    for (const QFileInfo &f : QFileInfo(resolved).absoluteDir().entryInfoList(patterns, QDir::Files, QDir::Name))
        libs += f.fileName().toUtf8() + '|' + QByteArray::number(f.size()) + '|'
                + QByteArray::number(f.lastModified().toMSecsSinceEpoch()) + '\n';
    j["libraries"] = sha(libs).left(16).toStdString();
    return j;
}

Json hardwareIdentity(const hardware::SystemInfo &s, const QString &driver)
{
    Json gpus = Json::array();
    for (const auto &g : s.gpus)
        gpus.push_back(Json{{"name", g.name.toStdString()}, {"vram_mb", g.totalVramMb}});
    return Json{{"os", s.osName.toStdString()},
                {"cpu", s.cpuName.toStdString()},
                {"physical_cores", s.cpuCoresPhysical},
                {"logical_cores", s.cpuCoresLogical},
                {"ram_gb", pyRound(s.totalRamGb, 1)},
                {"gpus", gpus},
                {"driver", driver.toStdString()}};
}

Json modelIdentity(const bench::BenchmarkRunnerOptions &o)
{
    Json files = Json::array();
    auto add = [&files](const char *role, const QString &path, std::optional<double> scale = std::nullopt) {
        Json f = fileIdentity(path);
        f["role"] = role;
        if (scale)
            f["scale"] = *scale;
        files.push_back(f);
    };
    for (const QString &p : o.model.partPaths.isEmpty() ? QStringList{o.model.path} : o.model.partPaths)
        add("model", p);
    if (const auto ple = o.model.launchPle())
        add("ple", *ple);
    if (o.model.mmproj)
        add("mmproj", *o.model.mmproj);
    if (o.draftModel)
        add("draft", o.draftModel->path);
    for (const auto &l : o.model.loraAdapters)
        add("lora", l.path, l.effectiveScale());
    return Json{{"name", o.model.name.toStdString()}, {"files", files}};
}

QStringList identityDifferences(const Json &stored, const Json &current, const QString &buildId)
{
    auto part = [](const Json &j, const std::string &key) {
        const Json *v = j.is_object() ? py::get(j, key) : nullptr;
        return v != nullptr ? nlohmann::json::parse(v->dump()) : nlohmann::json(nullptr);
    };
    QStringList out;
    if (part(stored, "model") != part(current, "model"))
        out << QStringLiteral("model or additional files");
    if (part(stored, "hardware") != part(current, "hardware"))
        out << QStringLiteral("hardware or driver");
    const std::string id = buildId.toStdString();
    const Json *a = stored.is_object() ? py::get(stored, "builds") : nullptr;
    const Json *b = current.is_object() ? py::get(current, "builds") : nullptr;
    if (part(a ? *a : Json(), id) != part(b ? *b : Json(), id))
        out << QStringLiteral("llama-server build");
    return out;
}

TunedConfig relaunchConfig(const TunedConfig &confirmed)
{
    TunedConfig c = confirmed;
    // Native mode stays native: llama.cpp picks again at every start, only the
    // values the confirmed start passed are passed again.
    if (c.isMoe && c.moeCacheMode != QLatin1String("off") && !isNativeMoeMode(c.moeCacheMode)) {
        c.moeCacheMode = QStringLiteral("manual");
        c.requestedMoeDeviceCacheMib = c.moeDeviceCacheMib;
        c.requestedMoeHostCacheMib = c.moeHostCacheMib;
    }
    if (c.isMoe) {
        c.nCpuMoeForced = true;
        c.estimateNCpuMoe = c.nCpuMoe.value_or(0);
    }
    return c;
}

TunedConfig relaunchConfigFromJson(const Json &stored)
{
    TunedConfig c = TunedConfig::fromJson(stored);
    if (c.isMoe) { // not part of the stored form
        c.nCpuMoeForced = true;
        c.estimateNCpuMoe = c.nCpuMoe.value_or(0);
    }
    return c;
}

QStringList effectiveDifferences(const QMap<QString, QString> &confirmed, const QMap<QString, QString> &now)
{
    QStringList out;
    for (const QString &key : parameterKeys()) {
        // The priority is set after the start and is not in the command.
        if (key == QLatin1String("priority"))
            continue;
        const QString a = confirmed.value(key), b = now.value(key);
        if (a != b)
            out << QString::fromUtf8("%1: %2 → %3").arg(parameterLabel(key), a.isEmpty() ? QString::fromUtf8("–") : a,
                                                         b.isEmpty() ? QString::fromUtf8("–") : b);
    }
    return out;
}

QMap<QString, QString> configuredSettings(const TunedConfig &c)
{
    auto n = [](long long v) { return QString::number(v); };
    QMap<QString, QString> m{{QStringLiteral("ctx"), n(c.ctx)},
                             {QStringLiteral("parallel"), n(std::max<long long>(1, c.nParallel))},
                             {QStringLiteral("threads"), n(c.threads)},
                             {QStringLiteral("batch_threads"), n(c.batchThreads)},
                             {QStringLiteral("batch"), n(c.batch)},
                             {QStringLiteral("ubatch"), n(c.ubatch)},
                             {QStringLiteral("ngl"), n(std::min<long long>(999, c.ngl))},
                             {QStringLiteral("cache_k"), c.cacheK},
                             {QStringLiteral("cache_v"), c.cacheV},
                             {QStringLiteral("flash_attn"), c.flashAttn ? QStringLiteral("on") : QStringLiteral("off")},
                             {QStringLiteral("load_mode"), effectiveLoadMode(c).value_or(QStringLiteral("auto"))}};
    if (c.isMoe) {
        m.insert(QStringLiteral("n_cpu_moe"), n(c.nCpuMoe.value_or(0)));
        const bool manual = c.moeCacheMode == QLatin1String("manual");
        for (const auto &[key, value] : {std::pair{QStringLiteral("moe_device_cache"), c.requestedMoeDeviceCacheMib},
                                         std::pair{QStringLiteral("moe_host_cache"), c.requestedMoeHostCacheMib}})
            m.insert(key, manual ? n(value.value_or(0)) : c.moeCacheMode);
        if (isNativeMoeMode(c.moeCacheMode))
            for (const QString &key : moeFitManagedKeys()) {
                if (moeFitPicks(c, key))
                    m.insert(key, QString::fromLatin1(kMoeModeNative));
                else if (key == QLatin1String("moe_device_cache"))
                    m.insert(key, n(*c.requestedMoeDeviceCacheMib));
            }
    }
    if (c.draftNMax > 0 && !c.speculationDisabled)
        m.insert(QStringLiteral("draft_n_max"), n(c.draftNMax));
    if (c.draftPMin)
        m.insert(QStringLiteral("draft_p_min"), QString::number(*c.draftPMin));
    if (!c.processPriority.isEmpty())
        m.insert(QStringLiteral("priority"), c.processPriority);
    return m;
}

// =============================================================================
// Samples, memory, statistics

Json OptSample::toJson() const
{
    return Json{{"load", loadId.toStdString()},
                {"measurement", measurementId.toStdString()},
                {"phase", phase.toStdString()},
                {"prompt_tps", promptTps},
                {"generation_tps", generationTps},
                {"prompt_tokens", promptTokens},
                {"generated_tokens", generatedTokens},
                {"cached_tokens", cachedTokens},
                {"ttft_s", optNum(ttftS)},
                {"response_s", responseS},
                {"draft_tokens", draftTokens},
                {"draft_accepted", draftAccepted},
                {"discarded", discarded.toStdString()}};
}

OptSample OptSample::fromJson(const Json &j)
{
    OptSample s;
    s.loadId = str(j, "load");
    s.measurementId = str(j, "measurement");
    s.phase = str(j, "phase");
    s.promptTps = num(j, "prompt_tps");
    s.generationTps = num(j, "generation_tps");
    s.promptTokens = (long long)num(j, "prompt_tokens");
    s.generatedTokens = (long long)num(j, "generated_tokens");
    s.cachedTokens = (long long)num(j, "cached_tokens");
    s.ttftS = optNumOf(j, "ttft_s");
    s.responseS = num(j, "response_s");
    s.draftTokens = (long long)num(j, "draft_tokens");
    s.draftAccepted = (long long)num(j, "draft_accepted");
    s.discarded = str(j, "discarded");
    return s;
}

std::optional<long long> MemorySummary::minFreeVramMb() const
{
    if (!vramMeasured())
        return std::nullopt;
    long long v = std::numeric_limits<long long>::max();
    for (const DeviceMemory &d : devices)
        v = std::min(v, d.freeMb);
    return v;
}

void MemorySummary::add(const MemoryReading &r)
{
    MemorySummary one;
    one.readings = 1;
    one.ramTotalGb = r.ramTotalGb;
    one.ramMaxUsedGb = std::max(0.0, r.ramTotalGb - r.ramFreeGb);
    one.devices = r.devices;
    for (DeviceMemory &d : one.devices)
        if (d.startFreeMb <= 0)
            d.startFreeMb = d.freeMb;
    one.ramSource = r.ramSource;
    one.vramSource = r.vramSource;
    merge(one);
}

void MemorySummary::merge(const MemorySummary &o)
{
    if (o.readings == 0)
        return;
    readings += o.readings;
    intervalS = std::max(intervalS, o.intervalS);
    if (o.ramTotalGb > 0) {
        ramTotalGb = o.ramTotalGb;
        ramMaxUsedGb = std::max(ramMaxUsedGb, o.ramMaxUsedGb);
        ramSource = o.ramSource;
    }
    if (o.devices.isEmpty())
        return; // a failed reading does not erase the earlier ones
    vramSource = o.vramSource;
    if (devices.size() != o.devices.size()) {
        devices = o.devices;
        return;
    }
    for (qsizetype i = 0; i < devices.size(); ++i) {
        devices[i].freeMb = std::min(devices[i].freeMb, o.devices[i].freeMb);
        devices[i].startFreeMb = std::max(devices[i].startFreeMb, o.devices[i].startFreeMb);
    }
}

Json MemorySummary::toJson() const
{
    Json list = Json::array();
    for (const DeviceMemory &d : devices)
        list.push_back(Json{{"name", d.name.toStdString()},
                            {"total_mb", d.totalMb},
                            {"min_free_mb", d.freeMb},
                            {"max_used_mb", std::max<long long>(0, d.totalMb - d.freeMb)},
                            {"start_free_mb", d.startFreeMb}});
    return Json{{"readings", readings},
                {"interval_s", intervalS},
                {"ram_total_gb", ramTotalGb},
                {"ram_max_used_gb", ramMaxUsedGb},
                {"ram_source", ramSource.toStdString()},
                {"vram_source", vramSource.toStdString()},
                {"devices", list}};
}

MemorySummary MemorySummary::fromJson(const Json &j)
{
    MemorySummary m;
    m.readings = int(num(j, "readings"));
    m.intervalS = num(j, "interval_s");
    m.ramTotalGb = num(j, "ram_total_gb");
    m.ramMaxUsedGb = num(j, "ram_max_used_gb");
    m.ramSource = str(j, "ram_source");
    m.vramSource = str(j, "vram_source");
    if (const Json *d = j.is_object() ? py::get(j, "devices") : nullptr; d != nullptr && d->is_array())
        for (const auto &x : *d)
            m.devices << DeviceMemory{str(x, "name"), (long long)num(x, "total_mb"), (long long)num(x, "min_free_mb"),
                                      (long long)num(x, "start_free_mb")};
    return m;
}

LoadStats loadStats(const QList<OptSample> &samples, const QString &loadId, const QString &phase)
{
    LoadStats s;
    s.loadId = loadId;
    QList<double> pp, gen, resp, ttft, prompt, output;
    long long drafted = 0, accepted = 0;
    for (const OptSample &x : samples) {
        if (x.loadId != loadId || (!phase.isEmpty() && x.phase != phase))
            continue;
        if (!x.discarded.isEmpty()) {
            ++s.discarded;
            continue;
        }
        ++s.valid;
        pp << x.promptTps;
        gen << x.generationTps;
        resp << x.responseS;
        prompt << double(x.promptTokens);
        output << double(x.generatedTokens);
        if (x.ttftS)
            ttft << *x.ttftS;
        drafted += x.draftTokens;
        accepted += std::min(x.draftTokens, x.draftAccepted);
    }
    if (s.valid == 0)
        return s;
    s.promptTps = median(pp);
    s.generationTps = median(gen);
    s.responseS = median(resp);
    s.promptTokens = median(prompt);
    s.generatedTokens = median(output);
    if (!ttft.isEmpty())
        s.ttftS = median(ttft);
    if (drafted > 0)
        s.draftAcceptance = double(accepted) / double(drafted);
    s.spread = spreadOf(gen);
    QList<double> deviations;
    for (const double g : gen)
        deviations << std::abs(g - s.generationTps);
    const double sigma = 1.4826 * median(deviations);
    s.relativeMad = s.generationTps > 0 ? sigma / s.generationTps : 0.0;
    // An outlier is far outside the scatter of the others and clearly off the median.
    const double bound = std::max(3.0 * sigma, 0.15 * s.generationTps);
    QList<double> inliers;
    for (const double g : gen)
        if (std::abs(g - s.generationTps) <= bound)
            inliers << g;
    s.outliers = int(gen.size() - inliers.size());
    s.inlierSpread = spreadOf(inliers);
    return s;
}

bool statsStable(const LoadStats &s, const SearchDefaults &d, QString *why)
{
    const auto fail = [why](const QString &text) {
        if (why)
            *why = text;
        return false;
    };
    if (s.valid < d.minConfirmSamples)
        return fail(QStringLiteral("%1 of %2 required valid measurements").arg(s.valid).arg(d.minConfirmSamples));
    if (double(s.outliers) > d.outlierShare * double(s.valid))
        return fail(QStringLiteral("%1 outlier(s) in %2 measurements").arg(s.outliers).arg(s.valid));
    if (s.inlierSpread > d.maxSpread)
        return fail(QStringLiteral("results scatter by %1%").arg(pyFixed(s.inlierSpread * 100, 0)));
    return true;
}

Json LoadStats::toJson() const
{
    return Json{{"load", loadId.toStdString()},
                {"valid", valid},
                {"discarded", discarded},
                {"outliers", outliers},
                {"prompt_tps", promptTps},
                {"generation_tps", generationTps},
                {"response_s", responseS},
                {"ttft_s", optNum(ttftS)},
                {"prompt_tokens", promptTokens},
                {"generated_tokens", generatedTokens},
                {"spread", spread},
                {"inlier_spread", inlierSpread},
                {"relative_mad", relativeMad},
                {"draft_acceptance", optNum(draftAcceptance)}};
}

double weightedGenerationTps(const QList<std::pair<LoadStats, double>> &items)
{
    // Weighted tokens / weighted generation time. With one output length for
    // all loads this is the weighted harmonic mean 1 / sum(w / g).
    double tokens = 0.0, seconds = 0.0;
    for (const auto &[s, w] : items) {
        if (s.generationTps <= 0.0 || s.generatedTokens <= 0.0)
            return 0.0;
        tokens += w * s.generatedTokens;
        seconds += w * s.generatedTokens / s.generationTps;
    }
    return seconds > 0.0 ? tokens / seconds : 0.0;
}

double weightedResponseS(const QList<std::pair<LoadStats, double>> &items)
{
    double total = 0.0, weights = 0.0;
    for (const auto &[s, w] : items) {
        if (s.responseS <= 0.0)
            return 0.0;
        total += w * s.responseS;
        weights += w;
    }
    return weights > 0.0 ? total / weights : 0.0;
}

// =============================================================================
// Tuning and candidates

Tuning Tuning::with(const Tuning &o) const
{
    Tuning t = *this;
    auto take = [](auto &a, const auto &b) {
        if (b)
            a = b;
    };
    take(t.threads, o.threads);
    take(t.batchThreads, o.batchThreads);
    take(t.batch, o.batch);
    take(t.ubatch, o.ubatch);
    take(t.ngl, o.ngl);
    take(t.nCpuMoe, o.nCpuMoe);
    take(t.cacheK, o.cacheK);
    take(t.cacheV, o.cacheV);
    take(t.flashAttn, o.flashAttn);
    if (o.moeMode) { // the sizes belong to the mode
        t.moeMode = o.moeMode;
        t.moeDeviceMib = o.moeDeviceMib;
        t.moeHostMib = o.moeHostMib;
    }
    take(t.speculation, o.speculation);
    take(t.draftNMax, o.draftNMax);
    take(t.draftPMin, o.draftPMin);
    take(t.loadMode, o.loadMode);
    take(t.priority, o.priority);
    return t;
}

Json Tuning::toJson() const
{
    Json j = Json::object();
    auto put = [&j](const char *key, const auto &v) {
        if (!v)
            return;
        if constexpr (std::is_same_v<std::decay_t<decltype(*v)>, QString>)
            j[key] = v->toStdString();
        else
            j[key] = *v;
    };
    put("threads", threads);
    put("batch_threads", batchThreads);
    put("batch", batch);
    put("ubatch", ubatch);
    put("ngl", ngl);
    put("n_cpu_moe", nCpuMoe);
    put("cache_k", cacheK);
    put("cache_v", cacheV);
    put("flash_attn", flashAttn);
    put("moe_cache_mode", moeMode);
    put("moe_device_cache_mib", moeDeviceMib);
    put("moe_host_cache_mib", moeHostMib);
    put("speculation", speculation);
    put("draft_n_max", draftNMax);
    put("draft_p_min", draftPMin);
    put("load_mode", loadMode);
    put("process_priority", priority);
    return j;
}

QString candidateStateName(CandidateState s)
{
    switch (s) {
    case CandidateState::Confirmed: return QStringLiteral("confirmed");
    case CandidateState::Skipped: return QStringLiteral("skipped");
    case CandidateState::Failed: return QStringLiteral("failed");
    case CandidateState::Provisional: break;
    }
    return QStringLiteral("provisional");
}

Json OptCandidate::toJson(const QList<LoadProfile> &loads) const
{
    Json j = Json::object();
    j["id"] = id.toStdString();
    j["label"] = label.toStdString();
    j["build"] = buildId.toStdString();
    j["stage"] = stage.toStdString();
    j["state"] = candidateStateName(state).toStdString();
    j["reason"] = reason.toStdString();
    j["error_kind"] = errorKind.toStdString();
    j["tuning"] = tuning.toJson();
    Json eff = Json::object();
    for (auto it = effective.begin(); it != effective.end(); ++it)
        eff[it.key().toStdString()] = it.value().toStdString();
    j["effective"] = eff;
    j["command"] = strings(redactedArguments(command));
    TunedConfig stored = config;
    stored.extraCliFlags = redactedArguments(config.extraCliFlags);
    j["config"] = stored.toJson();
    j["fingerprint"] = fingerprint.toStdString();
    j["notes"] = strings(notes);
    j["also_requested"] = strings(alsoRequested);
    j["log_tail"] = strings(logTail);
    Json rows = Json::array();
    for (const OptSample &s : samples)
        rows.push_back(s.toJson());
    j["samples"] = rows;
    Json stats = Json::array();
    const QString phase = state == CandidateState::Confirmed ? QStringLiteral("confirm") : QString();
    for (const LoadProfile &l : loads)
        if (const LoadStats s = loadStats(samples, l.id, phase); s.valid + s.discarded > 0)
            stats.push_back(s.toJson());
    j["stats"] = stats;
    j["startup_s"] = startups.isEmpty() ? Json(nullptr) : Json(median(startups));
    j["first_request_s"] = firstRequests.isEmpty() ? Json(nullptr) : Json(median(firstRequests));
    j["memory"] = memory.toJson();
    j["ctx_per_slot"] = ctxPerSlot;
    j["ctx_from_server"] = ctxFromServer;
    j["priority_effective"] = priorityEffective.toStdString();
    j["limits_verified"] = limitsVerified;
    j["limit_note"] = limitNote.toStdString();
    j["resumed"] = resumed;
    if (config.isMoe && isNativeMoeMode(config.moeCacheMode))
        j["moe_fit"] = moeFit.toJson();
    return j;
}

// =============================================================================
// Store

QString OptimizerStore::directory()
{
    return appDataDir() + QStringLiteral("/optimizer_runs");
}

namespace {

QString runFile(const QString &runId)
{
    QString safe;
    for (const QChar c : runId)
        if (c.isLetterOrNumber() || c == QLatin1Char('-'))
            safe += c;
    return OptimizerStore::directory() + QLatin1Char('/') + safe + QStringLiteral(".json");
}

std::optional<Json> readRun(const QString &path)
{
    QFile f(path);
    if (!f.open(QIODevice::ReadOnly) || f.size() > 64 * 1024 * 1024)
        return std::nullopt;
    const QByteArray bytes = f.readAll();
    Json j = Json::parse(bytes.constData(), bytes.constData() + bytes.size(), nullptr, false);
    if (!j.is_object() || num(j, "schema") < 1 || num(j, "schema") > kOptimizerSchema || str(j, "run_id").isEmpty())
        return std::nullopt;
    return j;
}

} // namespace

bool OptimizerStore::save(const Json &record, QString *error)
{
    const QString id = str(record, "run_id");
    if (id.isEmpty() || !QDir().mkpath(directory())) {
        if (error)
            *error = QStringLiteral("the folder for optimization results is not writable");
        return false;
    }
    return writeFileAtomically(runFile(id),
                               QByteArray::fromStdString(record.dump(1, ' ', false, Json::error_handler_t::replace)), false,
                               error);
}

std::optional<Json> OptimizerStore::load(const QString &runId)
{
    return readRun(runFile(runId));
}

QList<Json> OptimizerStore::list(const QString &modelPath)
{
    auto clean = [](const QString &p) { return QDir::cleanPath(QDir::fromNativeSeparators(p)); };
    QList<Json> out;
    const QDir dir(directory());
    for (const QString &name : dir.entryList({QStringLiteral("*.json")}, QDir::Files, QDir::Name | QDir::Reversed))
        if (auto j = readRun(dir.filePath(name)))
            if (modelPath.isEmpty() || clean(str(*j, "model_path")) == clean(modelPath))
                out << *j;
    return out;
}

std::optional<Json> OptimizerStore::resumable(const QString &identityKey)
{
    if (identityKey.isEmpty())
        return std::nullopt;
    for (const Json &j : list())
        if (str(j, "identity_key") == identityKey)
            return str(j, "status") == QLatin1String("complete") ? std::nullopt : std::optional<Json>(j);
    return std::nullopt;
}

bool OptimizerStore::remove(const QString &runId)
{
    return QFile::remove(runFile(runId));
}

void OptimizerStore::prune(int keep)
{
    const QDir dir(directory());
    const QStringList names = dir.entryList({QStringLiteral("*.json")}, QDir::Files, QDir::Name | QDir::Reversed);
    for (qsizetype i = std::max(1, keep); i < names.size(); ++i)
        QFile::remove(dir.filePath(names[i]));
}

} // namespace autotuner::tuning::opt
