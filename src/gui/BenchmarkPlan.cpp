#include "gui/BenchmarkPlan.h"

#include "gguf/MetadataCache.h" // statSignature (st_size, st_mtime_ns like CPython)
#include "gui/ExpertPanel.h"    // parseReasoningFromExtras
#include "launcher/BinaryResolver.h"
#include "settings/AppSettings.h"

#include <QDateTime>

#include <nlohmann/json.hpp>

namespace autotuner::gui {

QString runtimeIdentity(const QString &value)
{
    const auto found = launcher::ResolverContext::native().which(value);
    const QString resolved = found ? *found : value;
    return settings::normcase(settings::pyResolve(resolved));
}

QString benchmarkBackendKey(const QString &runtimeBinary, const hardware::SystemInfo &system, const QString &buildName)
{
    static const QStringList order{QStringLiteral("hip"),   QStringLiteral("vulkan"), QStringLiteral("cuda"),
                                   QStringLiteral("metal"), QStringLiteral("sycl"),   QStringLiteral("cpu")};
    QSet<QString> detected;
    for (const auto &gpu : system.gpus)
        if (gpu.runtimeBackend && !gpu.runtimeBackend->isEmpty())
            detected.insert(settings::normalisePerformanceBackend(*gpu.runtimeBackend));
    detected.remove(QString());
    if (detected.size() == 1)
        return *detected.begin();
    if (!detected.isEmpty()) {
        for (const QString &backend : order)
            if (detected.contains(backend))
                return backend;
        return QStringLiteral("other");
    }
    const QString identity = (buildName + QLatin1Char(' ') + runtimeBinary).toLower();
    static const QList<std::pair<QString, QStringList>> aliases{
        {QStringLiteral("hip"), {QStringLiteral("_hip_"), QStringLiteral("-hip-"), QStringLiteral("rocm")}},
        {QStringLiteral("vulkan"), {QStringLiteral("_vulkan_"), QStringLiteral("-vulkan-"), QStringLiteral("vulkan")}},
        {QStringLiteral("cuda"), {QStringLiteral("_cuda_"), QStringLiteral("-cuda-"), QStringLiteral("cuda")}},
        {QStringLiteral("metal"), {QStringLiteral("_metal_"), QStringLiteral("-metal-"), QStringLiteral("metal")}},
        {QStringLiteral("sycl"), {QStringLiteral("_sycl_"), QStringLiteral("-sycl-"), QStringLiteral("oneapi")}},
        {QStringLiteral("cpu"),
         {QStringLiteral("_cpu_"), QStringLiteral("-cpu-"), QStringLiteral("cpu-only"), QStringLiteral("cpu_only")}},
    };
    for (const auto &[backend, tokens] : aliases)
        for (const QString &token : tokens)
            if (identity.contains(token))
                return backend;
    return system.gpus.isEmpty() ? QStringLiteral("cpu") : QStringLiteral("other");
}

Json benchmarkEnvironmentFingerprint(const QString &runtimeBinary, std::optional<int> runtimeBuild,
                                     const hardware::SystemInfo &system, const tuning::TunedConfig &baseline)
{
    const QString runtimePath = runtimeIdentity(runtimeBinary);
    qint64 size = 0;
    long long mtime = 0;
    if (!gguf::statSignature(runtimePath, &size, &mtime))
        size = mtime = 0;
    Json j = Json::object();
    j["search_schema"] = tuning::bench::kBenchmarkSearchSchema;
    j["runtime_path"] = runtimePath.toStdString();
    j["runtime_build"] = runtimeBuild ? Json(*runtimeBuild) : Json(nullptr);
    j["runtime_size"] = size;
    j["runtime_mtime_ns"] = mtime;
    j["backend"] = benchmarkBackendKey(runtimeBinary, system).toStdString();
    j["os"] = system.osName.toStdString();
    j["cpu"] = system.cpuName.toStdString();
    j["physical_cores"] = system.cpuCoresPhysical;
    j["logical_cores"] = system.cpuCoresLogical;
    Json devices = Json::array();
    for (const auto &gpu : system.gpus) {
        Json d = Json::object();
        d["name"] = gpu.name.toStdString();
        d["backend"] = gpu.runtimeBackend.value_or(QString()).toStdString();
        d["device"] = gpu.runtimeDevice.value_or(QString()).toStdString();
        d["vram_mb"] = gpu.totalVramMb;
        devices.push_back(d);
    }
    j["devices"] = devices;
    Json quality = Json::object();
    quality["cache_k"] = baseline.cacheK.toStdString();
    quality["cache_v"] = baseline.cacheV.toStdString();
    quality["flash_attn"] = baseline.flashAttn;
    quality["ctx"] = baseline.ctx;
    quality["ngl"] = baseline.ngl;
    quality["n_cpu_moe"] = baseline.nCpuMoe ? Json(*baseline.nCpuMoe) : Json(nullptr);
    quality["tensor_split"] = baseline.tensorSplit.value_or(QString()).toStdString();
    quality["main_gpu"] = baseline.mainGpu ? Json(*baseline.mainGpu) : Json(nullptr);
    quality["no_kv_offload"] = baseline.noKvOffload;
    quality["rope_scaling"] = baseline.ropeScaling;
    quality["rope_factor"] = baseline.ropeScaleFactor;
    quality["parallel"] = 1;
    j["quality"] = quality;
    j["baseline_runtime"] = tuning::bench::baselineCandidate(baseline).settings();
    return j;
}

bool jsonEqualUnordered(const Json &a, const Json &b)
{
    return nlohmann::json::parse(a.dump()) == nlohmann::json::parse(b.dump());
}

tuning::bench::BenchmarkLimits benchmarkLimitsForWorkload(const QString &benchmarkType, double promptContextFraction)
{
    return tuning::bench::limitsForWorkload(benchmarkType, promptContextFraction);
}

Json benchmarkSnapshot(const tuning::TunedConfig &cfg, bool validatedExactContext, const QString &savedAt)
{
    const QStringList extrasIn = cfg.extraCliFlags;
    const ParsedReasoning parsed = parseReasoningFromExtras(extrasIn);
    static const QStringList modeled{QStringLiteral("--jinja"), QStringLiteral("--verbose"), QStringLiteral("--metrics"),
                                     QStringLiteral("--slots"), QStringLiteral("--reasoning-preserve")};
    auto sampleFloat = [&cfg](const char *key, double dflt) {
        const Json *v = py::get(cfg.sampling, key);
        if (v == nullptr)
            return dflt;
        const auto f = py::toFloat(*v);
        if (!f)
            throw std::invalid_argument(std::string("could not convert sampling ") + key + " to float");
        return *f;
    };
    auto sampleInt = [&cfg](const char *key, long long dflt) {
        const Json *v = py::get(cfg.sampling, key);
        if (v == nullptr)
            return dflt;
        const auto i = py::toInt(*v);
        if (!i)
            throw std::invalid_argument(std::string("invalid literal for int(): sampling ") + key);
        return *i;
    };
    QStringList extras;
    for (const QString &flag : parsed.leftover)
        if (!modeled.contains(flag))
            extras << flag;
    Json values = Json::object();
    values["ctx"] = cfg.ctx;
    values["cache_k"] = cfg.cacheK.toStdString();
    values["cache_v"] = cfg.cacheV.toStdString();
    values["ngl"] = cfg.ngl;
    values["n_cpu_moe"] = cfg.nCpuMoe.value_or(0);
    values["threads"] = cfg.threads;
    values["batch_threads"] = cfg.batchThreads;
    values["batch"] = cfg.batch;
    values["ubatch"] = cfg.ubatch;
    values["flash_attn"] = cfg.flashAttn;
    values["load_mode"] = tuning::effectiveLoadMode(cfg).value_or(QStringLiteral("auto")).toStdString();
    values["jinja"] = extrasIn.contains(QStringLiteral("--jinja"));
    values["verbose"] = extrasIn.contains(QStringLiteral("--verbose"));
    values["metrics_enabled"] = cfg.metricsEnabled;
    values["slots_api_enabled"] = cfg.slotsApiEnabled;
    values["numa"] = (cfg.numa && !cfg.numa->isEmpty() ? *cfg.numa : QStringLiteral("off")).toStdString();
    values["rope_scaling"] = cfg.ropeScaling;
    values["rope_factor"] = cfg.ropeScaleFactor != 0.0 ? cfg.ropeScaleFactor : 1.0;
    values["temperature"] = sampleFloat("temperature", 0.7);
    values["top_k"] = sampleInt("top_k", 40);
    values["top_p"] = sampleFloat("top_p", 0.9);
    values["min_p"] = sampleFloat("min_p", 0.05);
    values["repeat_penalty"] = sampleFloat("repeat_penalty", 1.05);
    values["presence_penalty"] = sampleFloat("presence_penalty", 0.0);
    values["reasoning"] = parsed.reasoning.toStdString();
    values["think_budget"] = parsed.budget;
    values["reasoning_preserve"] = extrasIn.contains(QStringLiteral("--reasoning-preserve"));
    values["parallel_enabled"] = true;
    values["parallel_count"] = 1;
    values["draft_n_max"] = cfg.draftNMax;
    values["extras"] = extras.join(QLatin1Char(' ')).toStdString();
    Json snap = Json::object();
    // A real server can prove a context above the static ceiling; store that
    // exact winner as manual so an auto recascade cannot clamp it back down.
    snap["mode"] = validatedExactContext ? "manual" : "auto";
    snap["pins"] = Json{{"user_ctx", cfg.ctx}, {"force_n_parallel", 1}};
    snap["values"] = values;
    snap["source"] = validatedExactContext ? "measured-real-context-validation" : "measured-performance-test";
    snap["saved_at"] =
        (savedAt.isEmpty() ? QDateTime::currentDateTime().toString(QStringLiteral("yyyy-MM-ddTHH:mm:ss")) : savedAt)
            .toStdString();
    return snap;
}

} // namespace autotuner::gui
