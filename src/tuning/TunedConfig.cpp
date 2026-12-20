#include "tuning/TunedConfig.h"

#include "tuning/MoeFit.h"

#include <algorithm>

namespace autotuner::tuning {

namespace {

Json optS(const std::optional<QString> &v)
{
    return v ? Json(py::s(*v)) : Json(nullptr);
}

Json optI(const std::optional<long long> &v)
{
    return v ? Json(*v) : Json(nullptr);
}

Json list(const QStringList &l)
{
    Json a = Json::array();
    for (const QString &s : l)
        a.push_back(py::s(s));
    return a;
}

std::optional<QString> getOptS(const Json &j, const char *k)
{
    if (!j.contains(k) || j[k].is_null())
        return std::nullopt;
    return py::q(j[k].get<std::string>());
}

std::optional<long long> getOptI(const Json &j, const char *k)
{
    if (!j.contains(k) || j[k].is_null())
        return std::nullopt;
    return py::toInt(j[k]);
}

QStringList getList(const Json &j, const char *k)
{
    QStringList out;
    if (j.contains(k) && j[k].is_array())
        for (const auto &x : j[k])
            out << py::q(py::str(x));
    return out;
}

} // namespace

void TunedConfig::setEnv(const QString &key, const QString &value)
{
    for (auto &kv : envOverrides)
        if (kv.first == key) {
            kv.second = value;
            return;
        }
    envOverrides.append({key, value});
}

Json TunedConfig::toJson() const
{
    Json j = Json::object();
    j["ctx"] = ctx;
    j["ngl"] = ngl;
    j["threads"] = threads;
    j["batch_threads"] = batchThreads;
    j["batch"] = batch;
    j["ubatch"] = ubatch;
    j["cache_k"] = py::s(cacheK);
    j["cache_v"] = py::s(cacheV);
    j["flash_attn"] = flashAttn;
    j["sampling"] = sampling;
    j["adaptive_memory"] = adaptiveMemory;
    j["memory_disable_vision"] = memoryDisableVision;
    j["memory_disable_draft"] = memoryDisableDraft;
    j["memory_adjustments"] = list(memoryAdjustments);
    j["load_mode"] = py::s(loadMode);
    if (pleResidentEligible)
        j["ple_resident_eligible"] = true;
    if (pleResidentInRam)
        j["ple_resident_in_ram"] = true;
    if (pleTightForUserCtx)
        j["ple_tight_for_user_ctx"] = true;
    if (pleAutoLazyForCtx)
        j["ple_auto_lazy_for_ctx"] = true;
    j["mlock"] = mlock;
    j["no_mmap"] = noMmap;
    j["numa"] = optS(numa);
    j["tensor_split"] = optS(tensorSplit);
    j["main_gpu"] = optI(mainGpu);
    j["device_order"] = optS(deviceOrder);
    j["mmproj_device"] = optS(mmprojDevice);
    j["draft_device"] = optS(draftDevice);
    j["n_cpu_moe"] = optI(nCpuMoe);
    j["is_moe"] = isMoe;
    j["expert_count"] = expertCount;
    j["estimated_model_vram_gb"] = estimatedModelVramGb;
    j["estimated_model_ram_gb"] = estimatedModelRamGb;
    j["mapped_model_ram_gb"] = mappedModelRamGb;
    j["mapped_model_resident_gb"] = mappedModelResidentGb;
    j["estimated_kv_gb"] = estimatedKvGb;
    j["full_offload"] = fullOffload;
    j["unified_memory"] = unifiedMemory;
    j["vision_vram_gb"] = visionVramGb;
    j["vision_ram_gb"] = visionRamGb;
    j["draft_vram_gb"] = draftVramGb;
    if (loraVramGb != 0.0)
        j["lora_vram_gb"] = loraVramGb;
    j["no_mmproj_offload"] = noMmprojOffload;
    j["prompt_cache_ram_mib"] = promptCacheRamMib;
    j["prompt_cache_ram_gb"] = promptCacheRamGb;
    j["runtime_vram_overhead_gb"] = runtimeVramOverheadGb;
    j["runtime_ram_overhead_gb"] = runtimeRamOverheadGb;
    j["batch_vram_overhead_gb"] = batchVramOverheadGb;
    j["compute_vram_gb"] = computeVramGb;
    j["compute_ram_gb"] = computeRamGb;
    j["kv_vram_gb"] = kvVramGb;
    j["kv_ram_gb"] = kvRamGb;
    j["kv_key_fraction"] = kvKeyFraction;
    j["recurrent_state_vram_gb"] = recurrentStateVramGb;
    j["recurrent_state_ram_gb"] = recurrentStateRamGb;
    j["kv_quant_strategy"] = py::s(kvQuantStrategy);
    j["no_context_shift"] = noContextShift;
    j["no_kv_offload"] = noKvOffload;
    j["rope_scaling"] = ropeScaling;
    j["rope_scale_factor"] = ropeScaleFactor;
    j["draft_n_max"] = draftNMax;
    j["extra_cli_flags"] = list(extraCliFlags);
    Json env = Json::object();
    for (const auto &[k, v] : envOverrides)
        env[py::s(k)] = py::s(v);
    j["env_overrides"] = env;
    j["performance_target"] = py::s(performanceTarget);
    j["n_parallel"] = nParallel;
    j["n_parallel_forced"] = nParallelForced;
    if (nParallelClamped)
        j["n_parallel_clamped"] = true;
    if (kvUnified != QLatin1String("auto"))
        j["kv_unified"] = py::s(kvUnified);
    if (kvUnifiedEffective)
        j["kv_unified_effective"] = true;
    j["metrics_enabled"] = metricsEnabled;
    j["slots_api_enabled"] = slotsApiEnabled;
    j["warning"] = optS(warning);
    if (expertUsedCount)
        j["expert_used_count"] = *expertUsedCount;
    if (expertUsedCountDefault != 0)
        j["expert_used_count_default"] = expertUsedCountDefault;
    if (indexerTopK)
        j["indexer_top_k"] = *indexerTopK;
    if (indexerTopKDefault != 0)
        j["indexer_top_k_default"] = indexerTopKDefault;
    if (indexerKpool != 0)
        j["indexer_kpool"] = indexerKpool;
    if (yarnAttnFactor > 0.0)
        j["yarn_attn_factor"] = yarnAttnFactor;
    if (!runtimeNotes.isEmpty()) {
        Json notes = Json::array();
        for (const QString &n : runtimeNotes)
            notes.push_back(py::s(n));
        j["runtime_notes"] = notes;
    }
    if (moeCacheMode != QLatin1String("auto"))
        j["moe_cache_mode"] = py::s(moeCacheMode);
    if (requestedMoeDeviceCacheMib)
        j["requested_moe_device_cache_mib"] = *requestedMoeDeviceCacheMib;
    if (requestedMoeHostCacheMib)
        j["requested_moe_host_cache_mib"] = *requestedMoeHostCacheMib;
    if (moeDeviceCacheMib != 0)
        j["moe_device_cache_mib"] = moeDeviceCacheMib;
    if (moeHostCacheMib != 0)
        j["moe_host_cache_mib"] = moeHostCacheMib;
    if (moeDeviceCacheSupported)
        j["moe_device_cache_supported"] = true;
    if (moeHostCacheSupported)
        j["moe_host_cache_supported"] = true;
    if (diskMoeCacheEnabled)
        j["disk_moe_cache_enabled"] = true;
    if (moeStreamingCacheMib > 0)
        j["moe_streaming_cache_mib"] = moeStreamingCacheMib;
    if (!moeCacheReason.isEmpty())
        j["moe_cache_reason"] = py::s(moeCacheReason);
    if (!moeStorageType.isEmpty())
        j["moe_storage_type"] = py::s(moeStorageType);
    if (!moeFitOverrides.isEmpty()) {
        Json keys = Json::array();
        for (const QString &k : moeFitOverrides)
            keys.push_back(py::s(k));
        j["moe_fit_overrides"] = keys;
    }
    if (moeFitTargetMib)
        j["moe_fit_target_mib"] = *moeFitTargetMib;
    if (draftPMin)
        j["draft_p_min"] = *draftPMin;
    if (speculationDisabled)
        j["speculation_disabled"] = true;
    if (!processPriority.isEmpty())
        j["process_priority"] = py::s(processPriority);
    return j;
}

TunedConfig TunedConfig::fromJson(const Json &j)
{
    TunedConfig c;
    auto i = [&](const char *k, long long d) { return j.contains(k) && !j[k].is_null() ? py::toInt(j[k]).value_or(d) : d; };
    auto f = [&](const char *k, double d) { return j.contains(k) && !j[k].is_null() ? py::toFloat(j[k]).value_or(d) : d; };
    auto b = [&](const char *k, bool d) { return j.contains(k) && !j[k].is_null() ? py::truthy(j[k]) : d; };
    auto s = [&](const char *k, const QString &d) {
        return j.contains(k) && j[k].is_string() ? py::q(j[k].get<std::string>()) : d;
    };
    c.ctx = i("ctx", 0);
    c.ngl = i("ngl", 0);
    c.threads = i("threads", 0);
    c.batchThreads = i("batch_threads", 0);
    c.batch = i("batch", 0);
    c.ubatch = i("ubatch", 0);
    c.cacheK = s("cache_k", {});
    c.cacheV = s("cache_v", {});
    c.flashAttn = b("flash_attn", false);
    if (j.contains("sampling") && j["sampling"].is_object())
        c.sampling = j["sampling"];
    c.adaptiveMemory = b("adaptive_memory", false);
    c.memoryDisableVision = b("memory_disable_vision", false);
    c.memoryDisableDraft = b("memory_disable_draft", false);
    c.memoryAdjustments = getList(j, "memory_adjustments");
    c.loadMode = s("load_mode", QStringLiteral("auto"));
    c.pleResidentEligible = j.contains("ple_resident_eligible") && py::truthy(j["ple_resident_eligible"]);
    c.pleResidentInRam = j.contains("ple_resident_in_ram") && py::truthy(j["ple_resident_in_ram"]);
    c.pleTightForUserCtx = j.contains("ple_tight_for_user_ctx") && py::truthy(j["ple_tight_for_user_ctx"]);
    c.pleAutoLazyForCtx = j.contains("ple_auto_lazy_for_ctx") && py::truthy(j["ple_auto_lazy_for_ctx"]);
    c.mlock = b("mlock", false);
    c.noMmap = b("no_mmap", false);
    c.numa = getOptS(j, "numa");
    c.tensorSplit = getOptS(j, "tensor_split");
    c.mainGpu = getOptI(j, "main_gpu");
    c.deviceOrder = getOptS(j, "device_order");
    c.mmprojDevice = getOptS(j, "mmproj_device");
    c.draftDevice = getOptS(j, "draft_device");
    c.nCpuMoe = getOptI(j, "n_cpu_moe");
    c.isMoe = b("is_moe", false);
    c.expertCount = i("expert_count", 0);
    c.estimatedModelVramGb = f("estimated_model_vram_gb", 0);
    c.estimatedModelRamGb = f("estimated_model_ram_gb", 0);
    c.mappedModelRamGb = f("mapped_model_ram_gb", 0);
    c.mappedModelResidentGb = f("mapped_model_resident_gb", 0);
    c.estimatedKvGb = f("estimated_kv_gb", 0);
    c.fullOffload = b("full_offload", false);
    c.unifiedMemory = b("unified_memory", false);
    c.visionVramGb = f("vision_vram_gb", 0);
    c.visionRamGb = f("vision_ram_gb", 0);
    c.draftVramGb = f("draft_vram_gb", 0);
    c.loraVramGb = f("lora_vram_gb", 0);
    c.noMmprojOffload = b("no_mmproj_offload", false);
    c.promptCacheRamMib = i("prompt_cache_ram_mib", 2048);
    c.promptCacheRamGb = f("prompt_cache_ram_gb", 0);
    c.runtimeVramOverheadGb = f("runtime_vram_overhead_gb", 0);
    c.runtimeRamOverheadGb = f("runtime_ram_overhead_gb", 0);
    c.batchVramOverheadGb = f("batch_vram_overhead_gb", 0);
    c.computeVramGb = f("compute_vram_gb", 0);
    c.computeRamGb = f("compute_ram_gb", 0);
    c.kvVramGb = f("kv_vram_gb", 0);
    c.kvRamGb = f("kv_ram_gb", 0);
    c.kvKeyFraction = f("kv_key_fraction", 0.5);
    c.recurrentStateVramGb = f("recurrent_state_vram_gb", 0);
    c.recurrentStateRamGb = f("recurrent_state_ram_gb", 0);
    c.kvQuantStrategy = s("kv_quant_strategy", QStringLiteral("symmetric"));
    c.noContextShift = b("no_context_shift", false);
    c.noKvOffload = b("no_kv_offload", false);
    c.ropeScaling = b("rope_scaling", false);
    c.ropeScaleFactor = f("rope_scale_factor", 1.0);
    c.draftNMax = i("draft_n_max", 0);
    c.extraCliFlags = getList(j, "extra_cli_flags");
    if (j.contains("env_overrides") && j["env_overrides"].is_object())
        for (auto it = j["env_overrides"].begin(); it != j["env_overrides"].end(); ++it)
            c.envOverrides.append({py::q(it.key()), py::q(py::str(it.value()))});
    c.performanceTarget = s("performance_target", QStringLiteral("balanced"));
    c.nParallel = i("n_parallel", 1);
    c.nParallelForced = b("n_parallel_forced", false);
    c.nParallelClamped = b("n_parallel_clamped", false);
    {
        const QString kvu = s("kv_unified", QStringLiteral("auto")).trimmed().toLower();
        c.kvUnified = (kvu == QLatin1String("on") || kvu == QLatin1String("off")) ? kvu : QStringLiteral("auto");
    }
    c.kvUnifiedEffective = b("kv_unified_effective", false);
    if (j.contains("runtime_notes") && j["runtime_notes"].is_array())
        for (const auto &n : j["runtime_notes"])
            if (n.is_string())
                c.runtimeNotes << py::q(n.get<std::string>());
    c.metricsEnabled = b("metrics_enabled", true);
    c.slotsApiEnabled = b("slots_api_enabled", false);
    c.warning = getOptS(j, "warning");
    c.expertUsedCount = getOptI(j, "expert_used_count");
    if (c.expertUsedCount && *c.expertUsedCount <= 0)
        c.expertUsedCount.reset();
    c.expertUsedCountDefault = i("expert_used_count_default", 0);
    c.indexerTopK = getOptI(j, "indexer_top_k");
    if (c.indexerTopK && *c.indexerTopK <= 0)
        c.indexerTopK.reset();
    c.indexerTopKDefault = i("indexer_top_k_default", 0);
    c.indexerKpool = i("indexer_kpool", 0);
    c.yarnAttnFactor = f("yarn_attn_factor", -1.0);
    if (!(c.yarnAttnFactor > 0.0))
        c.yarnAttnFactor = -1.0;
    c.moeCacheMode = normalizeMoeCacheMode(s("moe_cache_mode", QStringLiteral("auto")));
    c.moeFitOverrides = normalizeMoeFitOverrides(getList(j, "moe_fit_overrides"));
    c.moeFitTargetMib = getOptI(j, "moe_fit_target_mib");
    if (c.moeFitTargetMib && *c.moeFitTargetMib < 0)
        c.moeFitTargetMib.reset();
    c.requestedMoeDeviceCacheMib = getOptI(j, "requested_moe_device_cache_mib");
    c.requestedMoeHostCacheMib = getOptI(j, "requested_moe_host_cache_mib");
    c.moeDeviceCacheMib = std::max<long long>(0, i("moe_device_cache_mib", 0));
    c.moeHostCacheMib = std::max<long long>(0, i("moe_host_cache_mib", 0));
    c.moeDeviceCacheSupported = b("moe_device_cache_supported", false);
    c.moeHostCacheSupported = b("moe_host_cache_supported", false);
    c.diskMoeCacheEnabled = b("disk_moe_cache_enabled", false);
    c.moeStreamingCacheMib = std::max<long long>(0, i("moe_streaming_cache_mib", 0));
    c.moeCacheReason = s("moe_cache_reason", {});
    c.moeStorageType = s("moe_storage_type", {});
    if (j.contains("draft_p_min") && !j["draft_p_min"].is_null())
        c.draftPMin = py::toFloat(j["draft_p_min"]);
    c.speculationDisabled = b("speculation_disabled", false);
    c.processPriority = normalizeProcessPriority(s("process_priority", {}));
    return c;
}

QString normalizeProcessPriority(const QString &value)
{
    const QString v = value.trimmed().toLower();
    return v == QLatin1String("normal") || v == QLatin1String("above_normal") || v == QLatin1String("high") ? v : QString();
}

long long effectiveCtxPerSlot(const TunedConfig &config)
{
    if (config.nParallel <= 1 || config.kvUnifiedEffective)
        return config.ctx;
    return std::max<long long>(256, config.ctx / std::max<long long>(1, config.nParallel));
}

std::optional<QString> effectiveLoadMode(const TunedConfig &config)
{
    const QString mode = (config.loadMode.isEmpty() ? QStringLiteral("auto") : config.loadMode).trimmed().toLower();
    if (mode == QLatin1String("none") || mode == QLatin1String("mmap") || mode == QLatin1String("mlock")
        || mode == QLatin1String("mmap+mlock") || mode == QLatin1String("dio"))
        return mode;
    if (config.mlock)
        return config.noMmap ? QStringLiteral("mlock") : QStringLiteral("mmap+mlock");
    if (config.noMmap)
        return QStringLiteral("none");
    return std::nullopt;
}

} // namespace autotuner::tuning
