#include "tuning/ExpertValues.h"

#include "tuning/MoeFit.h"

#include "tuning/KvMath.h"
#include "tuning/ModelOverrides.h"

#include <QRegularExpression>
#include <QSet>

#include <algorithm>
#include <cmath>
#include <optional>

namespace autotuner::tuning {

namespace {

const Json kNull;

// vals.get(key, default)
const Json &getOr(const Json &vals, const char *key, const Json &fallback)
{
    if (vals.is_object()) {
        const auto it = vals.find(key);
        if (it != vals.end())
            return *it;
    }
    return fallback;
}

bool has(const Json &vals, const char *key)
{
    return vals.is_object() && vals.contains(key);
}

// Python float(x); raises like Python.
double pyFloat(const Json &v)
{
    const auto f = py::toFloat(v);
    if (!f)
        throw ExpertValueError("could not convert to float");
    return *f;
}

// Python int(x); raises like Python.
long long pyInt(const Json &v)
{
    const auto n = py::toInt(v);
    if (!n)
        throw ExpertValueError("could not convert to int");
    return *n;
}

QString pyStrOf(const Json &v)
{
    return QString::fromStdString(py::str(v));
}

} // namespace

bool isTurboKvType(const QString &value)
{
    static const QSet<QString> turbo{QStringLiteral("turbo2"), QStringLiteral("turbo2_tcq"), QStringLiteral("turbo3"),
                                     QStringLiteral("turbo3_tcq"), QStringLiteral("turbo4"), QStringLiteral("tq3_0")};
    return turbo.contains(value.trimmed().toLower());
}

Json expertSamplingFromValues(const Json &vals)
{
    Json s = Json::object();
    s["temperature"] = pyFloat(getOr(vals, "temperature", Json(0.7)));
    s["top_k"] = pyInt(getOr(vals, "top_k", Json(40)));
    s["top_p"] = pyFloat(getOr(vals, "top_p", Json(0.9)));
    s["min_p"] = pyFloat(getOr(vals, "min_p", Json(0.05)));
    s["repeat_penalty"] = pyFloat(getOr(vals, "repeat_penalty", Json(1.05)));
    s["presence_penalty"] = pyFloat(getOr(vals, "presence_penalty", Json(0.0)));
    return s;
}

namespace {

// Python shlex.split(text, posix=False): whitespace_split, no comments, no escapes. A quote that
// opens a token closes it again at the matching quote; inside a word quotes are ordinary chars.
std::optional<QStringList> shlexSplitNonPosix(const QString &text)
{
    auto isWs = [](QChar c) { return c == QLatin1Char(' ') || c == QLatin1Char('\t') || c == QLatin1Char('\r')
                                     || c == QLatin1Char('\n'); };
    auto isQuote = [](QChar c) { return c == QLatin1Char('"') || c == QLatin1Char('\''); };
    QStringList out;
    qsizetype i = 0;
    const qsizetype n = text.size();
    while (i < n) {
        while (i < n && isWs(text[i]))
            ++i;
        if (i >= n)
            break;
        QString token;
        if (isQuote(text[i])) {
            const QChar q = text[i];
            token += q;
            ++i;
            bool closed = false;
            while (i < n) {
                token += text[i];
                if (text[i++] == q) {
                    closed = true;
                    break;
                }
            }
            if (!closed)
                return std::nullopt; // ValueError: No closing quotation
        } else {
            while (i < n && !isWs(text[i]))
                token += text[i++];
        }
        out << token;
    }
    return out;
}

bool quotedToken(const QString &tok)
{
    return tok.size() >= 2 && tok.front() == tok.back()
           && (tok.front() == QLatin1Char('\'') || tok.front() == QLatin1Char('"'));
}

} // namespace

QStringList splitExtraCliFlags(const QString &raw)
{
    const QString text = raw.trimmed();
    if (text.isEmpty())
        return {};
    const auto tokens = shlexSplitNonPosix(text);
    if (!tokens)
        return text.split(QRegularExpression(QStringLiteral("\\s+")), Qt::SkipEmptyParts);
    QStringList cleaned;
    for (const QString &tok : *tokens)
        cleaned << (quotedToken(tok) ? tok.mid(1, tok.size() - 2) : tok);
    return cleaned;
}

QString formatExtraCliFlags(const QStringList &flags)
{
    QStringList parts;
    for (const QString &tok : flags) {
        if (tok.isEmpty())
            continue;
        const bool hasSpace = std::any_of(tok.begin(), tok.end(), [](QChar c) { return c.isSpace(); });
        if (hasSpace && !quotedToken(tok)) {
            const QChar quote = (tok.contains(QLatin1Char('"')) && !tok.contains(QLatin1Char('\'')))
                                    ? QLatin1Char('\'')
                                    : QLatin1Char('"');
            parts << quote + tok + quote;
        } else {
            parts << tok;
        }
    }
    return parts.join(QLatin1Char(' '));
}

QStringList reasoningFlagsFromValues(const Json &reasoning, const Json &thinkBudget, const Json &reasoningFormat,
                                     const Json &thinkBudgetMessage, const Json &thinkBudgetMin, bool allowBudgetMin)
{
    QStringList out;
    const QString choice =
        (py::truthy(reasoning) ? pyStrOf(reasoning) : QStringLiteral("auto")).trimmed().toLower();
    if (choice == QLatin1String("off")) {
        out << QStringLiteral("--reasoning") << QStringLiteral("off");
    } else if (!choice.isEmpty() && choice != QLatin1String("auto")) {
        out << QStringLiteral("--chat-template-kwargs")
            << QStringLiteral("{\"reasoning_effort\":\"%1\"}").arg(choice);
    }
    long long budget = -1;
    if (!thinkBudget.is_null()) {
        const auto n = py::toInt(thinkBudget);
        budget = n ? *n : -1;
    }
    if (budget >= 0)
        out << QStringLiteral("--reasoning-budget") << QString::number(budget);
    // 5.7.3: wrap-up message, and the fork-only minimum (only when the probed
    // binary lists --reasoning-budget-min; mainline has no minimum).
    const QString msg = (py::truthy(thinkBudgetMessage) ? pyStrOf(thinkBudgetMessage) : QString()).trimmed();
    if (!msg.isEmpty())
        out << QStringLiteral("--reasoning-budget-message") << msg;
    if (allowBudgetMin) {
        const long long bmin = thinkBudgetMin.is_null() ? -1 : py::toInt(thinkBudgetMin).value_or(-1);
        if (bmin >= 0)
            out << QStringLiteral("--reasoning-budget-min") << QString::number(bmin);
    }
    const QString fmt =
        (py::truthy(reasoningFormat) ? pyStrOf(reasoningFormat) : QStringLiteral("auto")).trimmed().toLower();
    if (fmt == QLatin1String("none") || fmt == QLatin1String("deepseek") || fmt == QLatin1String("deepseek-legacy"))
        out << QStringLiteral("--reasoning-format") << fmt;
    return out;
}

QStringList expertExtrasFromValues(const Json &vals)
{
    QStringList extras;
    if (py::truthy(getOr(vals, "jinja", kNull)))
        extras << QStringLiteral("--jinja");
    if (py::truthy(getOr(vals, "verbose", kNull)))
        extras << QStringLiteral("--verbose");
    auto strOr = [&](const char *key, const char *fallback) {
        const Json &v = getOr(vals, key, kNull);
        return (py::truthy(v) ? pyStrOf(v) : QString::fromLatin1(fallback)).trimmed().toLower();
    };
    const QString chatAgent = strOr("chat_agent", "off");
    if (chatAgent == QLatin1String("ui-agent"))
        extras << QStringLiteral("--ui-agent");
    else if (chatAgent == QLatin1String("agent"))
        extras << QStringLiteral("--agent");
    const QString kvUnified = strOr("kv_unified", "auto");
    if (kvUnified == QLatin1String("on"))
        extras << QStringLiteral("--kv-unified");
    else if (kvUnified == QLatin1String("off"))
        extras << QStringLiteral("--no-kv-unified");
    if (py::truthy(getOr(vals, "backend_sampling", kNull)))
        extras << QStringLiteral("--backend-sampling");
    if (py::truthy(getOr(vals, "swa_full", kNull)))
        extras << QStringLiteral("--swa-full");
    if (py::truthy(getOr(vals, "no_warmup", kNull)))
        extras << QStringLiteral("--no-warmup");
    if (py::truthy(getOr(vals, "connect", kNull)))
        extras << QStringLiteral("--connect");
    long long sleepIdle = -1;
    if (const Json &v = getOr(vals, "sleep_idle_seconds", kNull); !v.is_null())
        sleepIdle = py::toInt(v).value_or(-1);
    if (sleepIdle >= 0)
        extras << QStringLiteral("--sleep-idle-seconds") << QString::number(sleepIdle);
    const QString specSampling = strOr("spec_draft_sampling", "auto");
    if (specSampling == QLatin1String("greedy") || specSampling == QLatin1String("probabilistic"))
        extras << QStringLiteral("--spec-draft-sampling") << specSampling;
    long long specUbatch = 0;
    if (const Json &v = getOr(vals, "spec_draft_n_ubatch", kNull); py::truthy(v))
        specUbatch = py::toInt(v).value_or(0);
    if (specUbatch > 0)
        extras << QStringLiteral("--spec-draft-n-ubatch") << QString::number(specUbatch);
    extras << reasoningFlagsFromValues(getOr(vals, "reasoning", Json("auto")), getOr(vals, "think_budget", Json(-1)),
                                       getOr(vals, "reasoning_format", Json("auto")),
                                       getOr(vals, "think_budget_message", Json("")),
                                       getOr(vals, "think_budget_min", Json(-1)),
                                       py::truthy(getOr(vals, "think_budget_min_supported", Json(false))));
    if (py::truthy(getOr(vals, "reasoning_preserve", kNull)))
        extras << QStringLiteral("--reasoning-preserve");
    const Json &freeJson = getOr(vals, "extras", kNull);
    if (py::truthy(freeJson) && !freeJson.is_string())
        throw ExpertValueError("extras must be a string"); // Python: AttributeError on .strip()
    const QString free = py::truthy(freeJson) ? pyStrOf(freeJson).trimmed() : QString();
    if (!free.isEmpty())
        extras << splitExtraCliFlags(free);
    return extras;
}

QString expertLoadModeFromValues(const TunedConfig &cfg, const Json &vals)
{
    static const QSet<QString> modes{QStringLiteral("auto"), QStringLiteral("none"), QStringLiteral("mmap"),
                                     QStringLiteral("mlock"), QStringLiteral("mmap+mlock"), QStringLiteral("dio")};
    if (has(vals, "load_mode")) {
        const Json &v = vals["load_mode"];
        const QString mode = (py::truthy(v) ? pyStrOf(v) : QStringLiteral("auto")).trimmed().toLower();
        return modes.contains(mode) ? mode : QStringLiteral("auto");
    }
    if (has(vals, "mlock") || has(vals, "no_mmap")) {
        const bool locked = has(vals, "mlock") ? py::truthy(vals["mlock"]) : cfg.mlock;
        const bool noMmap = has(vals, "no_mmap") ? py::truthy(vals["no_mmap"]) : cfg.noMmap;
        if (locked)
            return noMmap ? QStringLiteral("mlock") : QStringLiteral("mmap+mlock");
        return noMmap ? QStringLiteral("none") : QStringLiteral("auto");
    }
    return effectiveLoadMode(cfg).value_or(QStringLiteral("auto"));
}

Json expertCascadingPins(const Json &snapshot)
{
    Json pins = Json::object();
    const Json &raw = getOr(snapshot, "pins", kNull);
    if (raw.is_object())
        for (auto it = raw.begin(); it != raw.end(); ++it)
            if (!it.value().is_null())
                pins[it.key()] = it.value();
    const Json &values = getOr(snapshot, "values", kNull);
    if (!pins.contains("force_flash_attn") && values.is_object() && values.contains("flash_attn"))
        pins["force_flash_attn"] = py::truthy(values["flash_attn"]);
    // 5.7.3: the override values cascade (they change the launch plan).
    auto positiveInt = [&](const char *key) -> std::optional<long long> {
        if (!values.is_object() || !values.contains(key))
            return std::nullopt;
        const Json &v = values[key];
        const auto n = py::truthy(v) ? py::toInt(v) : std::optional<long long>(0);
        return n && *n > 0 ? n : std::nullopt;
    };
    if (!pins.contains("force_expert_used_count"))
        if (const auto ev = positiveInt("expert_used_count"))
            pins["force_expert_used_count"] = *ev;
    if (!pins.contains("force_indexer_top_k"))
        if (const auto iv = positiveInt("indexer_top_k"))
            pins["force_indexer_top_k"] = *iv;
    if (!pins.contains("force_yarn_attn_factor") && values.is_object() && values.contains("yarn_attn_factor")) {
        const double yv = normalizeYarnAttnFactor(values["yarn_attn_factor"]);
        if (yv > 0.0)
            pins["force_yarn_attn_factor"] = yv;
    }
    // 5.8.0: the unified-KV mode and a pinned slot count change the plan too.
    if (!pins.contains("kv_unified") && values.is_object() && values.contains("kv_unified")) {
        const QString kvu = values["kv_unified"].is_string()
                                ? QString::fromStdString(values["kv_unified"].get<std::string>()).trimmed().toLower()
                                : (py::truthy(values["kv_unified"]) ? pyStrOf(values["kv_unified"]).trimmed().toLower()
                                                                    : QStringLiteral("auto"));
        if (kvu == QLatin1String("auto") || kvu == QLatin1String("on") || kvu == QLatin1String("off"))
            pins["kv_unified"] = kvu.toStdString();
    }
    // 5.8.2: a manual or switched-off MoE cache excludes the Direct-I/O streaming plan.
    if (values.is_object() && values.contains("moe_cache_mode")) {
        pins.erase("moe_cache_mode");
        if (const Json &m = values["moe_cache_mode"]; m == "manual" || m == "off" || m == kMoeModeNative)
            pins["moe_cache_mode"] = m;
    }
    if (!pins.contains("force_n_parallel") && values.is_object() && py::truthy(getOr(values, "parallel_enabled", kNull))) {
        const Json pc = getOr(values, "parallel_count", Json(0));
        const auto n = py::truthy(pc) ? py::toInt(pc) : std::optional<long long>(0);
        if (n && *n >= 1)
            pins["force_n_parallel"] = *n;
    }
    return pins;
}

std::optional<QSet<QString>> snapshotEditedNoncascading(const Json &snapshot)
{
    if (!snapshot.is_object() || !snapshot.contains("noncascading_edits"))
        return std::nullopt;
    QSet<QString> edited;
    auto insertAll = [&edited](const Json &keys) {
        if (keys.is_array())
            for (const auto &k : keys)
                if (k.is_string() && !k.get_ref<const std::string &>().empty())
                    edited.insert(QString::fromStdString(k.get<std::string>()));
    };
    insertAll(snapshot["noncascading_edits"]);
    if (const Json &values = getOr(snapshot, "values", kNull);
        values.is_object() && getOr(values, "moe_cache_mode", kNull) == kMoeModeNative)
        insertAll(getOr(values, "moe_fit_overrides", kNull));
    return edited;
}

TunedConfig &replayExpertSnapshot(TunedConfig &cfg, const Json &snapshot)
{
    const auto edited = snapshotEditedNoncascading(snapshot);
    return applyExpertValues(cfg, getOr(snapshot, "values", kNull), edited ? &*edited : nullptr);
}

TunedConfig &applyExpertValues(TunedConfig &cfg, const Json &vals, const QSet<QString> *editedNoncascading)
{
    const long long plannedParallel = cfg.nParallel;
    // 5.8.0: with an edit set, auto-tuned threads / batch / ubatch / load mode stay
    // unless the user changed them in the panel.
    auto applyKey = [&](const char *key) {
        return editedNoncascading == nullptr || editedNoncascading->contains(QLatin1String(key));
    };
    // Native-only MoE cache section (absent from older snapshots: keep the
    // config's values). Never throws, so it cannot cut the Python block short.
    if (vals.is_object()) {
        if (vals.contains("moe_cache_mode") && vals["moe_cache_mode"].is_string()) {
            cfg.moeCacheMode = normalizeMoeCacheMode(QString::fromStdString(vals["moe_cache_mode"].get<std::string>()));
        }
        if (vals.contains("moe_fit_overrides") && vals["moe_fit_overrides"].is_array()) {
            QStringList keys;
            for (const auto &k : vals["moe_fit_overrides"])
                if (k.is_string())
                    keys << QString::fromStdString(k.get<std::string>());
            cfg.moeFitOverrides = normalizeMoeFitOverrides(keys);
        }
        auto requested = [&](const char *key, std::optional<long long> &out) {
            if (!vals.contains(key))
                return;
            const auto v = vals[key].is_null() ? std::nullopt : py::toInt(vals[key]);
            out = v && *v > 0 ? v : std::nullopt; // 0 = Auto
        };
        requested("moe_device_cache_mib", cfg.requestedMoeDeviceCacheMib);
        requested("moe_host_cache_mib", cfg.requestedMoeHostCacheMib);
        // Native-only fields written by the advanced optimization.
        if (vals.contains("draft_p_min")) {
            const auto v = vals["draft_p_min"].is_null() ? std::nullopt : py::toFloat(vals["draft_p_min"]);
            cfg.draftPMin = v && *v >= 0.0 && *v <= 1.0 ? v : std::nullopt;
        }
        if (vals.contains("speculation_disabled"))
            cfg.speculationDisabled = py::truthy(vals["speculation_disabled"]);
        if (vals.contains("process_priority") && vals["process_priority"].is_string())
            cfg.processPriority =
                normalizeProcessPriority(QString::fromStdString(vals["process_priority"].get<std::string>()));
    }
    // Python wraps the whole block in `try: ... except Exception: pass`; a bad
    // value stops the remaining assignments but keeps the earlier ones.
    try {
        if (!vals.is_object())
            throw ExpertValueError("values must be a dict"); // Python: AttributeError on vals.get
        auto truthyKey = [&](const char *k) { return py::truthy(getOr(vals, k, kNull)); };
        if (applyKey("threads") && truthyKey("threads")) {
            const long long v = pyInt(vals["threads"]);
            cfg.threads = v != 0 ? v : cfg.threads;
        }
        if (applyKey("batch_threads") && truthyKey("batch_threads")) {
            const long long v = pyInt(vals["batch_threads"]);
            cfg.batchThreads = v != 0 ? v : cfg.batchThreads;
        }
        if (applyKey("batch") && truthyKey("batch")) {
            const long long v = pyInt(vals["batch"]);
            cfg.batch = v != 0 ? v : cfg.batch;
        }
        if (applyKey("ubatch") && truthyKey("ubatch")) {
            const long long v = pyInt(vals["ubatch"]);
            cfg.ubatch = v != 0 ? v : cfg.ubatch;
        }
        if (applyKey("load_mode") || !vals.contains("load_mode")) {
            QString loadMode = expertLoadModeFromValues(cfg, vals);
            // 5.8.1: a stale "none" from an earlier resident-PLE snapshot must not undo the
            // automatic lazy-load for a raised context unless the user picked it.
            if (editedNoncascading == nullptr && cfg.pleAutoLazyForCtx && loadMode == QLatin1String("none")
                && cfg.loadMode.trimmed().toLower() == QLatin1String("auto"))
                loadMode = QStringLiteral("auto");
            cfg.loadMode = loadMode;
            cfg.mlock = loadMode == QLatin1String("mlock") || loadMode == QLatin1String("mmap+mlock");
            cfg.noMmap = loadMode == QLatin1String("none") || loadMode == QLatin1String("mlock");
        }
        const Json numaJson = getOr(vals, "numa", Json("off"));
        const QString numa = py::truthy(numaJson) ? pyStrOf(numaJson) : QStringLiteral("off");
        cfg.numa = numa == QLatin1String("off") ? std::nullopt : std::optional<QString>(numa);
        cfg.sampling = expertSamplingFromValues(vals);
        cfg.extraCliFlags = expertExtrasFromValues(vals);
        {
            const Json kv = getOr(vals, "kv_unified", Json(cfg.kvUnified.toStdString()));
            const QString kvu = py::truthy(kv) ? pyStrOf(kv).trimmed().toLower() : QStringLiteral("auto");
            if (kvu == QLatin1String("auto") || kvu == QLatin1String("on") || kvu == QLatin1String("off")) {
                cfg.kvUnified = kvu;
                if (kvu == QLatin1String("on"))
                    cfg.kvUnifiedEffective = true;
                else if (kvu == QLatin1String("off") && editedNoncascading == nullptr)
                    cfg.kvUnifiedEffective = false;
            }
        }
        {
            const Json d = getOr(vals, "draft_n_max", Json(cfg.draftNMax));
            const auto n = py::truthy(d) ? py::toInt(d) : std::optional<long long>(0);
            cfg.draftNMax = n ? std::max<long long>(0, *n) : 0;
        }
        cfg.metricsEnabled = py::truthy(getOr(vals, "metrics_enabled", Json(cfg.metricsEnabled)));
        cfg.slotsApiEnabled = py::truthy(getOr(vals, "slots_api_enabled", Json(cfg.slotsApiEnabled)));
        if (vals.contains("expert_used_count")) {
            const Json &v = vals["expert_used_count"];
            if (const auto n = py::truthy(v) ? py::toInt(v) : std::optional<long long>(0))
                cfg.expertUsedCount = *n > 0 ? n : std::nullopt;
        }
        if (vals.contains("yarn_attn_factor"))
            cfg.yarnAttnFactor = normalizeYarnAttnFactor(vals["yarn_attn_factor"]);
        // Architecture-clamped models (Kolibri/Bienenelfe 1.1, encoder-decoder) stay at one slot.
        if (cfg.nParallelClamped) {
            cfg.nParallel = 1;
            cfg.nParallelForced = false;
        } else if (truthyKey("parallel_enabled")) {
            const Json pc = getOr(vals, "parallel_count", Json(cfg.nParallel));
            const auto n = py::truthy(pc) ? py::toInt(pc) : std::optional<long long>(cfg.nParallel);
            if (n)
                cfg.nParallel = std::max<long long>(1, *n);
            cfg.nParallelForced = true;
        } else {
            cfg.nParallelForced = false;
        }
    } catch (const std::exception &) {
    }
    if (cfg.adaptiveMemory) {
        cfg.batch = std::min<long long>(cfg.batch, 256);
        cfg.ubatch = std::min<long long>(cfg.ubatch, 128);
        cfg.loadMode = QStringLiteral("none");
        cfg.noMmap = true;
        cfg.mlock = false;
        cfg.nParallel = plannedParallel;
        QStringList kept;
        for (const QString &a : cfg.extraCliFlags)
            if (a != QLatin1String("--op-offload") && a != QLatin1String("--no-op-offload"))
                kept << a;
        kept << QStringLiteral("--no-op-offload");
        cfg.extraCliFlags = kept;
    }
    return cfg;
}

TunedConfig expertCfgFromValues(const TunedConfig &base, const Json &vals)
{
    if (!vals.is_object())
        throw ExpertValueError("values must be a dict");
    TunedConfig cfg = base;
    const long long baseCtx = std::max<long long>(1, base.ctx ? base.ctx : 1);
    const long long baseParallel = std::max<long long>(1, base.nParallel ? base.nParallel : 1);
    cfg.ctx = pyInt(getOr(vals, "ctx", Json(base.ctx)));
    cfg.cacheK = has(vals, "cache_k") ? pyStrOf(vals["cache_k"]) : base.cacheK;
    cfg.cacheV = has(vals, "cache_v") ? pyStrOf(vals["cache_v"]) : base.cacheV;
    cfg.flashAttn = has(vals, "flash_attn") ? py::truthy(vals["flash_attn"]) : base.flashAttn;
    cfg.ngl = pyInt(getOr(vals, "ngl", Json(base.ngl)));
    long long nCpu = 0;
    {
        const Json v = getOr(vals, "n_cpu_moe", Json(0));
        const auto n = py::truthy(v) ? py::toInt(v) : std::optional<long long>(0);
        nCpu = n.value_or(0);
    }
    cfg.nCpuMoe = nCpu > 0 ? std::optional<long long>(nCpu) : std::nullopt;
    cfg.nCpuMoeForced = base.nCpuMoeForced || (has(vals, "n_cpu_moe") && nCpu != base.nCpuMoe.value_or(0));
    cfg.nCpuMoeSaved = cfg.nCpuMoeForced && !base.nCpuMoeForced;
    cfg.ropeScaling = has(vals, "rope_scaling") ? py::truthy(vals["rope_scaling"]) : base.ropeScaling;
    {
        const Json v = getOr(vals, "rope_factor", Json(base.ropeScaleFactor));
        const auto f = py::truthy(v) ? py::toFloat(v) : std::optional<double>(1.0);
        cfg.ropeScaleFactor = f ? *f : (base.ropeScaleFactor != 0.0 ? base.ropeScaleFactor : 1.0);
    }
    if (vals.contains("expert_used_count")) {
        const Json &v = vals["expert_used_count"];
        if (const auto n = py::truthy(v) ? py::toInt(v) : std::optional<long long>(0))
            cfg.expertUsedCount = *n > 0 ? n : std::nullopt;
    }
    if (vals.contains("indexer_top_k")) {
        const Json &v = vals["indexer_top_k"];
        if (const auto n = py::truthy(v) ? py::toInt(v) : std::optional<long long>(0)) {
            const long long kpool = std::max<long long>(1, base.indexerKpool);
            cfg.indexerTopK = *n > 0 ? std::optional<long long>(alignIndexerTopK(*n, kpool, kpool)) : std::nullopt;
        }
    }
    if (vals.contains("yarn_attn_factor"))
        cfg.yarnAttnFactor = normalizeYarnAttnFactor(vals["yarn_attn_factor"]);
    applyExpertValues(cfg, vals);
    {
        const Json kv = getOr(vals, "kv_unified", Json(base.kvUnified.toStdString()));
        QString kvu = py::truthy(kv) ? pyStrOf(kv).trimmed().toLower() : QStringLiteral("auto");
        if (kvu != QLatin1String("on") && kvu != QLatin1String("off"))
            kvu = QStringLiteral("auto");
        cfg.kvUnified = kvu;
        cfg.kvUnifiedEffective =
            kvu == QLatin1String("on") ? true : (kvu == QLatin1String("off") ? false : base.kvUnifiedEffective);
    }
    const double keyShare = std::max(0.0, std::min(1.0, base.kvKeyFraction));
    const double keyScale = keyShare * kvQuantFactor(cfg.cacheK) / kvQuantFactor(base.cacheK);
    const double valueScale = (1.0 - keyShare) * kvQuantFactor(cfg.cacheV) / kvQuantFactor(base.cacheV);
    const double quantScale = keyScale + valueScale;
    cfg.kvKeyFraction = quantScale > 0 ? keyScale / quantScale : 0.5;
    // 5.8.0: -c is the total KV pool (shared or split across slots), so the KV
    // scales with the context only; the F32 recurrent state scales with the slots.
    const double kvScale = quantScale * double(std::max<long long>(1, cfg.ctx ? cfg.ctx : 1)) / double(baseCtx);
    if (std::fabs(kvScale - 1.0) > 1e-9) {
        cfg.estimatedKvGb = std::max(0.0, base.estimatedKvGb * kvScale);
        cfg.kvVramGb = std::max(0.0, base.kvVramGb * kvScale);
        cfg.kvRamGb = std::max(0.0, base.kvRamGb * kvScale);
    }
    const double parallelScale = double(std::max<long long>(1, cfg.nParallel ? cfg.nParallel : 1)) / double(baseParallel);
    if (std::fabs(parallelScale - 1.0) > 1e-9) {
        cfg.recurrentStateVramGb = std::max(0.0, base.recurrentStateVramGb * parallelScale);
        cfg.recurrentStateRamGb = std::max(0.0, base.recurrentStateRamGb * parallelScale);
    }
    cfg.kvQuantStrategy = QStringLiteral("manual");
    return cfg;
}

} // namespace autotuner::tuning
