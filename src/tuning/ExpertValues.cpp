#include "tuning/ExpertValues.h"

#include "tuning/KvMath.h"

#include <QRegularExpression>
#include <QSet>

#include <algorithm>
#include <cmath>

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

QStringList reasoningFlagsFromValues(const Json &reasoning, const Json &thinkBudget)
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
    return out;
}

QStringList expertExtrasFromValues(const Json &vals)
{
    QStringList extras;
    if (py::truthy(getOr(vals, "jinja", kNull)))
        extras << QStringLiteral("--jinja");
    if (py::truthy(getOr(vals, "verbose", kNull)))
        extras << QStringLiteral("--verbose");
    extras << reasoningFlagsFromValues(getOr(vals, "reasoning", Json("auto")), getOr(vals, "think_budget", Json(-1)));
    if (py::truthy(getOr(vals, "reasoning_preserve", kNull)))
        extras << QStringLiteral("--reasoning-preserve");
    const Json &freeJson = getOr(vals, "extras", kNull);
    if (py::truthy(freeJson) && !freeJson.is_string())
        throw ExpertValueError("extras must be a string"); // Python: AttributeError on .strip()
    const QString free = py::truthy(freeJson) ? pyStrOf(freeJson).trimmed() : QString();
    if (!free.isEmpty())
        extras << free.split(QRegularExpression(QStringLiteral("\\s+")), Qt::SkipEmptyParts);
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
    return pins;
}

TunedConfig &applyExpertValues(TunedConfig &cfg, const Json &vals)
{
    const long long plannedParallel = cfg.nParallel;
    // Native-only MoE cache section (absent from older snapshots: keep the
    // config's values). Never throws, so it cannot cut the Python block short.
    if (vals.is_object()) {
        if (vals.contains("moe_cache_mode") && vals["moe_cache_mode"].is_string()) {
            const QString mode = QString::fromStdString(vals["moe_cache_mode"].get<std::string>()).trimmed().toLower();
            cfg.moeCacheMode = mode == QLatin1String("manual") || mode == QLatin1String("off") ? mode
                                                                                                : QStringLiteral("auto");
        }
        auto requested = [&](const char *key, std::optional<long long> &out) {
            if (!vals.contains(key))
                return;
            const auto v = vals[key].is_null() ? std::nullopt : py::toInt(vals[key]);
            out = v && *v > 0 ? v : std::nullopt; // 0 = Auto
        };
        requested("moe_device_cache_mib", cfg.requestedMoeDeviceCacheMib);
        requested("moe_host_cache_mib", cfg.requestedMoeHostCacheMib);
    }
    // Python wraps the whole block in `try: ... except Exception: pass`; a bad
    // value stops the remaining assignments but keeps the earlier ones.
    try {
        if (!vals.is_object())
            throw ExpertValueError("values must be a dict"); // Python: AttributeError on vals.get
        auto truthyKey = [&](const char *k) { return py::truthy(getOr(vals, k, kNull)); };
        if (truthyKey("threads")) {
            const long long v = pyInt(vals["threads"]);
            cfg.threads = v != 0 ? v : cfg.threads;
        }
        if (truthyKey("batch_threads")) {
            const long long v = pyInt(vals["batch_threads"]);
            cfg.batchThreads = v != 0 ? v : cfg.batchThreads;
        }
        if (truthyKey("batch")) {
            const long long v = pyInt(vals["batch"]);
            cfg.batch = v != 0 ? v : cfg.batch;
        }
        if (truthyKey("ubatch")) {
            const long long v = pyInt(vals["ubatch"]);
            cfg.ubatch = v != 0 ? v : cfg.ubatch;
        }
        const QString loadMode = expertLoadModeFromValues(cfg, vals);
        cfg.loadMode = loadMode;
        cfg.mlock = loadMode == QLatin1String("mlock") || loadMode == QLatin1String("mmap+mlock");
        cfg.noMmap = loadMode == QLatin1String("none") || loadMode == QLatin1String("mlock");
        const Json numaJson = getOr(vals, "numa", Json("off"));
        const QString numa = py::truthy(numaJson) ? pyStrOf(numaJson) : QStringLiteral("off");
        cfg.numa = numa == QLatin1String("off") ? std::nullopt : std::optional<QString>(numa);
        cfg.sampling = expertSamplingFromValues(vals);
        cfg.extraCliFlags = expertExtrasFromValues(vals);
        {
            const Json d = getOr(vals, "draft_n_max", Json(cfg.draftNMax));
            const auto n = py::truthy(d) ? py::toInt(d) : std::optional<long long>(0);
            cfg.draftNMax = n ? std::max<long long>(0, *n) : 0;
        }
        cfg.metricsEnabled = py::truthy(getOr(vals, "metrics_enabled", Json(cfg.metricsEnabled)));
        cfg.slotsApiEnabled = py::truthy(getOr(vals, "slots_api_enabled", Json(cfg.slotsApiEnabled)));
        if (truthyKey("parallel_enabled")) {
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
    cfg.ropeScaling = has(vals, "rope_scaling") ? py::truthy(vals["rope_scaling"]) : base.ropeScaling;
    {
        const Json v = getOr(vals, "rope_factor", Json(base.ropeScaleFactor));
        const auto f = py::truthy(v) ? py::toFloat(v) : std::optional<double>(1.0);
        cfg.ropeScaleFactor = f ? *f : (base.ropeScaleFactor != 0.0 ? base.ropeScaleFactor : 1.0);
    }
    applyExpertValues(cfg, vals);
    const double keyShare = std::max(0.0, std::min(1.0, base.kvKeyFraction));
    const double keyScale = keyShare * kvQuantFactor(cfg.cacheK) / kvQuantFactor(base.cacheK);
    const double valueScale = (1.0 - keyShare) * kvQuantFactor(cfg.cacheV) / kvQuantFactor(base.cacheV);
    const double quantScale = keyScale + valueScale;
    cfg.kvKeyFraction = quantScale > 0 ? keyScale / quantScale : 0.5;
    const double kvScale = quantScale
                           * double(std::max<long long>(1, cfg.ctx ? cfg.ctx : 1)
                                    * std::max<long long>(1, cfg.nParallel ? cfg.nParallel : 1))
                           / double(baseCtx * baseParallel);
    if (std::fabs(kvScale - 1.0) > 1e-9) {
        cfg.estimatedKvGb = std::max(0.0, base.estimatedKvGb * kvScale);
        cfg.kvVramGb = std::max(0.0, base.kvVramGb * kvScale);
        cfg.kvRamGb = std::max(0.0, base.kvRamGb * kvScale);
    }
    cfg.kvQuantStrategy = QStringLiteral("manual");
    return cfg;
}

} // namespace autotuner::tuning
