#include "tuning/MoeDiskCache.h"

#include "tuning/MoeFit.h"

#include "core/PyCompat.h"
#include "hardware/HostProbes.h"
#include "llama/LlamaRuntime.h"
#include "tuning/CommandFlags.h"

#include <algorithm>
#include <cmath>
#include <QLocale>

namespace autotuner::tuning {

namespace {

long long alignDownMib(double mib)
{
    if (!(mib > 0) || !std::isfinite(mib))
        return 0;
    const double capped = std::min(mib, double(kMaxMoeCacheMib));
    return (static_cast<long long>(capped) / kMoeCacheAlignMib) * kMoeCacheAlignMib;
}

long long gbToMib(double gb)
{
    return alignDownMib(gb * 1024.0);
}

QString storageLabel(const QString &type)
{
    if (type == QLatin1String("nvme"))
        return QStringLiteral("NVMe");
    if (type == QLatin1String("ssd"))
        return QStringLiteral("SSD");
    if (type == QLatin1String("hdd"))
        return QStringLiteral("HDD");
    if (type == QLatin1String("network"))
        return QStringLiteral("network");
    if (type == QLatin1String("removable"))
        return QStringLiteral("removable");
    return QStringLiteral("unknown (local)");
}

QString mib(long long v)
{
    return QStringLiteral("%1 MiB").arg(v);
}

constexpr const char *kTag = "[MoE Cache] ";

} // namespace

MoeCacheMode moeCacheModeFromString(const QString &mode)
{
    const QString m = mode.trimmed().toLower();
    if (m == QLatin1String("manual"))
        return MoeCacheMode::Manual;
    if (m == QLatin1String("off"))
        return MoeCacheMode::Off;
    if (m == QLatin1String(kMoeModeNative))
        return MoeCacheMode::Native;
    return MoeCacheMode::Auto;
}

QString moeCacheModeName(MoeCacheMode mode)
{
    switch (mode) {
    case MoeCacheMode::Manual:
        return QStringLiteral("manual");
    case MoeCacheMode::Off:
        return QStringLiteral("off");
    case MoeCacheMode::Native:
        return QString::fromLatin1(kMoeModeNative);
    case MoeCacheMode::Auto:
        break;
    }
    return QStringLiteral("auto");
}

double moeHostReserveGb(const hardware::SystemInfo &system)
{
    return std::max(4.0, system.totalRamGb * 0.10);
}

double moeDeviceReserveGb(const hardware::SystemInfo &system)
{
    return std::max(1.0, system.totalVramGb() * 0.10);
}

double moeRuntimeRamNeedGb(const TunedConfig &c)
{
    return c.mappedModelResidentGb + c.visionRamGb + c.kvRamGb + c.recurrentStateRamGb + c.runtimeRamOverheadGb
           + c.computeRamGb + c.promptCacheRamGb;
}

double moeVramNeedGb(const TunedConfig &c)
{
    return c.estimatedModelVramGb + c.kvVramGb + c.visionVramGb + c.draftVramGb + c.loraVramGb + c.runtimeVramOverheadGb
           + c.computeVramGb + c.batchVramOverheadGb + c.recurrentStateVramGb;
}

long long safeMoeHostBudgetMib(const hardware::SystemInfo &system, const TunedConfig &config)
{
    const double available = system.freeRamGb - moeHostReserveGb(system) - moeRuntimeRamNeedGb(config);
    return available < 0.5 ? 0 : gbToMib(available);
}

long long safeMoeDeviceBudgetMib(const hardware::SystemInfo &system, const TunedConfig &config)
{
    if (system.gpus.isEmpty())
        return 0;
    const double available = system.freeVramGb() - moeVramNeedGb(config) - moeDeviceReserveGb(system);
    return available < 0.5 ? 0 : gbToMib(available);
}

long long calculateMoeHostCacheMib(const hardware::SystemInfo &system, const TunedConfig &config)
{
    const long long budget = safeMoeHostBudgetMib(system, config);
    const long long cap = gbToMib(std::min(kMoeHostCacheHardCapGb, system.totalRamGb * kMoeHostCacheRamShare));
    const long long size = std::min(budget, cap);
    return size < kMinMoeHostCacheMib ? 0 : size;
}

long long calculateMoeDeviceCacheMib(const hardware::SystemInfo &system, const TunedConfig &config)
{
    long long budget = safeMoeDeviceBudgetMib(system, config);
    if (config.moeStreamingCacheMib > 0) {
        // 5.8.2 streaming plan: its size respects every single GPU, the budget only their sum. Without
        // estimates for the current expert placement no size is safe.
        if (config.estimateNCpuMoe >= 0 && config.estimateNCpuMoe != config.nCpuMoe.value_or(0))
            return 0;
        budget = std::min(budget, config.moeStreamingCacheMib);
    }
    // More cache than there are host-resident experts would only waste VRAM.
    const long long hostExperts = gbToMib(std::max(config.estimatedModelRamGb, config.mappedModelRamGb));
    const long long size = hostExperts > 0 ? std::min(budget, hostExperts) : budget;
    return size < kMinMoeDeviceCacheMib ? 0 : size;
}

bool moeExpertsOnHost(const TunedConfig &config)
{
    if (!config.isMoe || config.unifiedMemory || config.ngl <= 0)
        return false;
    return (config.nCpuMoe && *config.nCpuMoe > 0) || !config.fullOffload;
}

bool memoryPressureJustifiesDiskMoe(const hardware::SystemInfo &system, const TunedConfig &config)
{
    if (!moeExpertsOnHost(config))
        return false;
    const double safeFree = system.freeRamGb - moeHostReserveGb(system);
    if (safeFree <= 0)
        return true;
    const double resident = std::max(config.estimatedModelRamGb, config.mappedModelRamGb);
    return resident + moeRuntimeRamNeedGb(config) > kMoeRamPressureShare * safeFree
           || config.mappedModelResidentGb > kMoeRamPressureShare * safeFree;
}

bool storageEligibleForDiskMoe(const hardware::StorageInfo &storage, QString *why)
{
    QString reason;
    if (!storage.local || storage.type == QLatin1String("network"))
        reason = QStringLiteral("the model is on network storage");
    else if (storage.type == QLatin1String("hdd") || storage.rotational)
        reason = QStringLiteral("the model is on a rotational disk (HDD)");
    else if (storage.type == QLatin1String("removable"))
        reason = QStringLiteral("the model is on removable storage");
    if (why)
        *why = reason;
    return reason.isEmpty();
}

MoeCachePlan calculateMoeCachePlan(MoeCacheMode mode, const hardware::SystemInfo &system, const TunedConfig &config,
                                   const hardware::StorageInfo &storage, const llama::MoeCacheCapabilities &caps)
{
    MoeCachePlan plan;
    plan.mode = mode;
    plan.deviceSupported = caps.deviceCache;
    plan.hostSupported = caps.hostCache;
    auto note = [&](const QString &line) { plan.log << QString::fromLatin1(kTag) + line; };

    if (!config.isMoe) {
        plan.reason = QStringLiteral("Dense model");
        return plan;
    }
    note(QStringLiteral("Model type: MoE"));
    note(QStringLiteral("llama.cpp device cache: %1").arg(caps.deviceCache ? QStringLiteral("supported")
                                                                            : QStringLiteral("not supported")));
    note(QStringLiteral("llama.cpp host cache: %1").arg(caps.hostCache ? QStringLiteral("supported")
                                                                        : QStringLiteral("not supported")));
    if (mode == MoeCacheMode::Off) {
        plan.reason = QStringLiteral("MoE cache switched off");
        note(QStringLiteral("Disabled (mode Off)"));
        return plan;
    }
    if (!caps.deviceCache) {
        plan.reason = QStringLiteral("Selected llama.cpp binary has no MoE cache support");
        note(QStringLiteral("Unavailable: --moe-cache-mib not exposed by llama.cpp"));
        return plan;
    }

    const bool manual = mode == MoeCacheMode::Manual;
    const bool onHost = moeExpertsOnHost(config);

    // ---- 1. Device tier (VRAM) first
    const long long deviceBudget = safeMoeDeviceBudgetMib(system, config);
    long long device = 0;
    if (manual && config.requestedMoeDeviceCacheMib) {
        const long long requested = std::clamp<long long>(*config.requestedMoeDeviceCacheMib, 0, kMaxMoeCacheMib);
        if (requested > 0 && system.gpus.isEmpty()) {
            plan.adjustments << QStringLiteral("Requested MoE device cache ignored: no GPU in use");
        } else if (requested > deviceBudget) {
            device = deviceBudget >= kMinMoeDeviceCacheMib ? deviceBudget : 0;
            plan.adjustments << (device > 0 ? QStringLiteral("Requested MoE device cache reduced from %1 to %2 to preserve "
                                                             "VRAM headroom")
                                                  .arg(mib(requested), mib(device))
                                            : QStringLiteral("Requested MoE device cache of %1 disabled: no safe VRAM "
                                                             "headroom left")
                                                  .arg(mib(requested)));
        } else {
            device = requested;
        }
    } else if (onHost) {
        device = calculateMoeDeviceCacheMib(system, config);
    }
    plan.deviceCacheMib = device;
    if (device <= 0) {
        if (manual && config.requestedMoeDeviceCacheMib && *config.requestedMoeDeviceCacheMib <= 0)
            plan.reason = QStringLiteral("Device MoE cache set to 0");
        else if (system.gpus.isEmpty() || config.ngl <= 0)
            plan.reason = QStringLiteral("CPU-only placement; no device MoE cache");
        else if (config.unifiedMemory && !manual)
            plan.reason = QStringLiteral("Unified memory; experts are already device-addressable");
        else if (onHost || manual)
            plan.reason = QStringLiteral("No safe VRAM headroom for a device MoE cache");
        else
            plan.reason = QStringLiteral("All experts are GPU-resident; no MoE cache needed");
        note(QStringLiteral("Device cache disabled: %1").arg(plan.reason.toLower()));
        plan.adjustments.removeDuplicates();
        return plan;
    }
    plan.enabled = true;
    note(QStringLiteral("Device cache selected: %1").arg(mib(device)));

    // ---- 2. Host tier (RAM, disk-backed by the GGUF); needs the device tier
    const bool hostRequested = manual && config.requestedMoeHostCacheMib && *config.requestedMoeHostCacheMib > 0;
    if (!caps.hostCache) {
        plan.reason = QStringLiteral("Device MoE cache only; the selected llama.cpp build has no disk-backed host cache");
        note(QStringLiteral("Host cache unavailable: --moe-cache-host-mib not exposed by llama.cpp"));
        if (hostRequested)
            plan.adjustments << QStringLiteral("Requested MoE host cache omitted: not supported by the selected llama.cpp "
                                               "build");
        return plan;
    }
    if (manual && config.requestedMoeHostCacheMib && *config.requestedMoeHostCacheMib <= 0) {
        plan.reason = QStringLiteral("Host MoE cache set to 0");
        return plan;
    }
    plan.storageType = storage.type;
    note(QStringLiteral("Model storage: %1").arg(storageLabel(storage.type)));
    QString storageWhy;
    if (!storageEligibleForDiskMoe(storage, &storageWhy)) {
        plan.reason = QStringLiteral("Model storage is not suitable for disk-backed MoE (%1)").arg(storageWhy);
        note(QStringLiteral("Host cache disabled: %1. Move the GGUF to an SSD/NVMe volume to allow it.").arg(storageWhy));
        if (hostRequested)
            plan.adjustments << QStringLiteral("Requested MoE host cache disabled: %1").arg(storageWhy);
        return plan;
    }
    const long long hostBudget = safeMoeHostBudgetMib(system, config);
    note(QStringLiteral("Safe RAM budget: %1").arg(mib(hostBudget)));
    long long host = 0;
    if (hostRequested) {
        const long long requested = std::min<long long>(*config.requestedMoeHostCacheMib, kMaxMoeCacheMib);
        if (requested > hostBudget) {
            host = hostBudget >= kMinMoeHostCacheMib ? hostBudget : 0;
            plan.adjustments << (host > 0 ? QStringLiteral("Requested MoE host cache reduced from %1 to %2 to preserve "
                                                           "RAM headroom")
                                                .arg(mib(requested), mib(host))
                                          : QStringLiteral("Requested MoE host cache of %1 disabled: no safe RAM headroom "
                                                           "left")
                                                .arg(mib(requested)));
        } else {
            host = requested;
        }
    } else {
        if (!memoryPressureJustifiesDiskMoe(system, config)) {
            plan.reason = QStringLiteral("Model fits without disk-backed MoE");
            note(QStringLiteral("Host cache disabled: model fits in preferred residency"));
            return plan;
        }
        host = calculateMoeHostCacheMib(system, config);
    }
    if (host <= 0) {
        plan.reason = QStringLiteral("Insufficient safe RAM for host MoE cache");
        note(QStringLiteral("Host cache disabled: insufficient safe RAM"));
        return plan;
    }
    plan.hostCacheMib = host;
    plan.diskBacked = true;
    plan.reason = hostRequested ? QStringLiteral("Manual MoE cache sizes within the safe VRAM/RAM budget")
                                : QStringLiteral("MoE memory pressure; local SSD-backed host cache enabled");
    note(QStringLiteral("Host cache selected: %1").arg(mib(host)));
    return plan;
}

void applyMoeCachePlan(TunedConfig &config, const MoeCachePlan &plan)
{
    config.moeDeviceCacheSupported = plan.deviceSupported;
    config.moeHostCacheSupported = plan.hostSupported;
    config.moeDeviceCacheMib = plan.deviceCacheMib;
    config.moeHostCacheMib = plan.hostCacheMib;
    config.diskMoeCacheEnabled = plan.diskBacked;
    config.moeCacheReason = plan.reason;
    config.moeStorageType = plan.storageType;
    for (const QString &adj : plan.adjustments)
        if (!config.memoryAdjustments.contains(adj))
            config.memoryAdjustments << adj;
}

MoeDiskCacheDecision decideMoeDiskCache(const QString &llamaBinary, const QString &modelPath,
                                        const hardware::SystemInfo &system, const TunedConfig &config)
{
    const auto caps = llama::detectMoeCacheCapabilities(llamaBinary);
    const hardware::StorageInfo storage =
        config.isMoe && caps.hostCache ? hardware::probeStorageForPath(modelPath) : hardware::StorageInfo{};
    const MoeCachePlan plan =
        calculateMoeCachePlan(moeCacheModeFromString(config.moeCacheMode), system, config, storage, caps);
    MoeDiskCacheDecision out;
    out.supported = caps.hostCache;
    out.enabled = plan.diskBacked;
    out.hostCacheMib = plan.hostCacheMib;
    out.storageType = plan.storageType;
    out.reason = plan.reason;
    return out;
}

bool syncExpertEstimates(TunedConfig &config, const gguf::ModelEntry &model)
{
    const long long target = config.nCpuMoe.value_or(0);
    if (!config.isMoe || config.estimateNCpuMoe < 0 || config.estimateNCpuMoe == target)
        return false;
    const long long nLayers = model.nLayers();
    const Json *spans = py::get(model.metadata, "__moe_expert_bytes_by_layer__");
    if (nLayers <= 0 || spans == nullptr || !spans->is_array() || (long long)spans->size() != nLayers)
        return false;
    const auto hostBytes = [&](long long n) -> std::optional<double> {
        double sum = 0.0;
        for (long long i = 0; i < std::min(n, nLayers); ++i) {
            const auto v = py::toInt((*spans)[size_t(i)]);
            if (!v || *v < 0)
                return std::nullopt;
            sum += double(*v);
        }
        return sum / (1024.0 * 1024.0 * 1024.0);
    };
    const auto now = hostBytes(target);
    const auto before = hostBytes(config.estimateNCpuMoe);
    if (!now || !before)
        return false;
    const double delta = *now - *before; // > 0: experts moved from the GPU to the host
    config.estimatedModelVramGb = std::max(0.0, config.estimatedModelVramGb - delta);
    config.estimatedModelRamGb = std::max(0.0, config.estimatedModelRamGb + delta);
    config.estimateNCpuMoe = target;
    return true;
}

QStringList consolidateExpertsForDeviceCache(TunedConfig &config, const hardware::SystemInfo &system,
                                             const gguf::ModelEntry &model,
                                             const QString &binary, const std::optional<QSet<QString>> &flags)
{
    QStringList lines;
    if (adoptMoeFitArgument(config))
        lines << QString::fromLatin1(kTag) + QStringLiteral("--moe-cache-fit in the extra arguments: native automatic, threads, batch "
                                                            "sizes, load mode and expert placement are left to llama.cpp");
    if (!config.isMoe || config.unifiedMemory || config.ngl <= 0)
        return lines;
    // n-cpu-moe from Expert values / a profile: bring the VRAM/RAM estimates
    // in line first, otherwise e.g. 41 host layers still count as GPU experts
    // and a device cache looks impossible.
    syncExpertEstimates(config, model);
    // Auto cache mode, or a manual device cache request that does not fit next
    // to the GPU-resident experts (it would otherwise be dropped entirely and
    // leave the slowest layout: experts split, no cache). An explicit manual
    // cache request wins over a pinned n-cpu-moe: both together cannot fit,
    // and the pinned value is usually an auto value saved into a profile.
    const MoeCacheMode cacheMode = moeCacheModeFromString(config.moeCacheMode);
    const long long requestedMib =
        cacheMode == MoeCacheMode::Manual ? std::max<long long>(0, config.requestedMoeDeviceCacheMib.value_or(0)) : 0;
    if (cacheMode == MoeCacheMode::Manual) {
        if (requestedMib <= 0 || safeMoeDeviceBudgetMib(system, config) >= requestedMib)
            return lines;
    } else if (cacheMode != MoeCacheMode::Auto) {
        return lines;
    }
    // More than the GPU has free: the driver then pages VRAM to the RAM. This
    // does not depend on the size of the cache that remains.
    const bool overbooked = !system.gpus.isEmpty() && moeVramNeedGb(config) > system.freeVramGb();
    if (cacheMode == MoeCacheMode::Auto && config.nCpuMoeForced && !(overbooked && config.nCpuMoeSaved))
        return lines;
    if (model.architecture().trimmed().toLower() != QLatin1String("qwen4exp"))
        return lines;
    const long long nLayers = model.nLayers();
    const long long onHost = config.nCpuMoe.value_or(0);
    if (nLayers <= 0 || onHost >= nLayers || !moeExpertsOnHost(config))
        return lines;
    const Json *spans = py::get(model.metadata, "__moe_expert_bytes_by_layer__");
    if (spans == nullptr || !spans->is_array() || (long long)spans->size() != nLayers)
        return lines;
    double gpuExpertGb = 0.0;
    for (long long i = onHost; i < nLayers; ++i) {
        const auto v = py::toInt((*spans)[size_t(i)]);
        if (!v || *v < 0)
            return lines;
        gpuExpertGb += double(*v) / (1024.0 * 1024.0 * 1024.0);
    }
    if (gpuExpertGb <= 0.0 || gpuExpertGb > config.estimatedModelVramGb)
        return lines;
    const auto supported = flags ? flags : probeSupportedFlags(binary);
    if (!llama::moeCacheCapabilitiesFromFlags(supported.value_or(QSet<QString>{})).deviceCache)
        return lines;

    TunedConfig moved = config;
    moved.nCpuMoe = nLayers;
    moved.estimateNCpuMoe = nLayers;
    moved.fullOffload = false;
    moved.estimatedModelVramGb = std::max(0.0, config.estimatedModelVramGb - gpuExpertGb);
    moved.estimatedModelRamGb += gpuExpertGb;
    // Only worth it when the cache actually receives (most of) the freed VRAM.
    if (overbooked) {
        // always
    } else if (requestedMib > 0) {
        // Manual: worth it when the request (or most of the freed VRAM) now fits.
        const double need = std::min(double(requestedMib), 0.75 * gpuExpertGb * 1024.0);
        if (double(safeMoeDeviceBudgetMib(system, moved)) < need)
            return lines;
    } else {
        const long long cacheMib = calculateMoeDeviceCacheMib(system, moved);
        if (double(cacheMib) < 0.75 * gpuExpertGb * 1024.0)
            return lines;
    }
    const double needGb = moeVramNeedGb(config);
    config = moved;
    if (overbooked)
        lines << QStringLiteral("%1The plan needs %2 GiB of VRAM, %3 GiB are free: a split like this would be paged to the RAM")
                     .arg(QString::fromLatin1(kTag))
                     .arg(needGb, 0, 'f', 1)
                     .arg(system.freeVramGb(), 0, 'f', 1);
    lines << QStringLiteral("%1qwen4exp: all %2 expert layers kept on the host (was %3); %4 GiB of VRAM goes to the "
                            "device MoE cache instead")
                 .arg(QString::fromLatin1(kTag))
                 .arg(nLayers)
                 .arg(onHost)
                 .arg(gpuExpertGb, 0, 'f', 1)
             + (requestedMib > 0 ? QStringLiteral(" (manual request: %1 MiB%2)")
                                       .arg(requestedMib)
                                       .arg(config.nCpuMoeForced ? QStringLiteral(", overrides the pinned n-cpu-moe")
                                                                 : QString())
                                 : QString());
    // The estimates leave no room for a cache, and without one this layout is
    // hardly faster. llama.cpp measures the real need and finds what is left
    // (Qwen4-35B-A3B, 512k, q8_0: 2022 MiB, 10-25 instead of 1-9 tok/s).
    const bool tensorSplitMode = config.extraCliFlags.join(QLatin1Char(' ')).contains(QLatin1String("split-mode tensor"))
                                 || config.extraCliFlags.join(QLatin1Char(' ')).contains(QLatin1String("split-mode=tensor"))
                                 || config.extraCliFlags.join(QLatin1Char(' ')).contains(QLatin1String("-sm tensor"));
    if (overbooked && cacheMode == MoeCacheMode::Auto && !config.adaptiveMemory && !tensorSplitMode
        && calculateMoeDeviceCacheMib(system, config) == 0 && llama::moeCacheCapabilitiesFromFlags(*supported).cacheFit) {
        config.moeCacheMode = QString::fromLatin1(kMoeModeNative);
        config.moeFitOverrides.clear();
        lines << QString::fromLatin1(kTag) + QStringLiteral("No room for a cache by estimate: llama.cpp measures it (--moe-cache-fit) and "
                                                            "also chooses threads, batch sizes and load mode for this start");
    }
    return lines;
}

MoeCacheEnvironment MoeCacheEnvironment::native()
{
    MoeCacheEnvironment env;
    env.supportedFlags = [](const QString &binary) { return probeSupportedFlags(binary); };
    env.storage = [](const QString &path) { return hardware::probeStorageForPath(path); };
    env.buildNumber = [](const QString &binary) { return llama::probeBuildNumber(binary); };
    env.freeRamGb = []() -> std::optional<double> {
        const auto m = hardware::memoryStatus();
        if (!m || m->availableBytes <= 0)
            return std::nullopt;
        return double(m->availableBytes) / (1024.0 * 1024.0 * 1024.0);
    };
    return env;
}

std::optional<QString> moeDirectIoNote(const TunedConfig &config, double freeRamGb, std::optional<int> buildNumber)
{
    if (config.moeDeviceCacheMib <= 0 || config.moeHostCacheMib > 0 || !buildNumber || *buildNumber < 13022)
        return std::nullopt;
    const QString loadMode = effectiveLoadMode(config).value_or(QStringLiteral("auto"));
    if (loadMode != QLatin1String("auto") && loadMode != QLatin1String("mmap"))
        return std::nullopt;
    const double modelRam = std::max(config.estimatedModelRamGb, config.mappedModelRamGb);
    if (!(modelRam > std::max(0.0, freeRamGb) * 1.2))
        return std::nullopt;
    return QStringLiteral("[MoE Cache] b13022+ (PR #33698) pipelined Direct I/O active for mmap'd MoE cache uploads "
                          "(~64 MiB pinned host ring/GPU; override via LLAMA_MOE_CACHE_DIRECT_IO=0|1).");
}

std::optional<QString> moeHostPinNote(const TunedConfig &config, const hardware::SystemInfo &system,
                                      std::optional<int> buildNumber)
{
    if (config.moeDeviceCacheMib <= 0 || config.noMmap || !buildNumber || *buildNumber < 13042)
        return std::nullopt;
    if (effectiveLoadMode(config).value_or(QStringLiteral("auto")) != QLatin1String("auto"))
        return std::nullopt;
    if (!system.osName.trimmed().toLower().startsWith(QLatin1String("win")))
        return std::nullopt;
    // detect_execution_backend(system, ngl) == "cuda": every GPU reports the CUDA runtime.
    if (system.gpus.isEmpty() || config.ngl <= 0)
        return std::nullopt;
    for (const hardware::GpuInfo &gpu : system.gpus)
        if (gpu.runtimeBackend.value_or(QString()).trimmed().toLower() != QLatin1String("cuda"))
            return std::nullopt;
    const double pinCapGb = std::max(0.0, system.totalRamGb / 2.0 - 4.0);
    return QStringLiteral("[MoE Cache] b13042+ (PR #33612) pins mmap'd host experts in place on Windows CUDA with -lm auto "
                          "(up to ~%1 GiB; disable with -lm mmap, --no-host, or GGML_CUDA_REGISTER_HOST=0).")
        .arg(QString::number(pinCapGb, 'f', 1));
}

std::optional<QString> planResidentPle(TunedConfig &config, const hardware::SystemInfo &system,
                                       std::optional<int> buildNumber)
{
    if (config.pleResidentInRam) // already planned for this launch
        return std::nullopt;
    const double tableGb = config.mappedModelRamGb;
    if (!config.pleResidentEligible || tableGb <= 0 || config.unifiedMemory || config.mlock || config.adaptiveMemory)
        return std::nullopt;
    if (!buildNumber || *buildNumber < kPleResidentMinBuild)
        return std::nullopt;
    if (effectiveLoadMode(config).value_or(QStringLiteral("auto")) != QLatin1String("auto"))
        return std::nullopt; // an explicit load mode is the user's decision
    if (config.moeHostCacheMib > 0 || config.diskMoeCacheEnabled)
        return std::nullopt; // disk-backed experts are read from the mapped GGUF
    // Windows ROCm/HIP: --load-mode none --lazy-mode off fails in pinned host allocations.
    for (const hardware::GpuInfo &gpu : system.gpus)
        if (gpu.runtimeBackend.value_or(QString()).trimmed().toLower() == QLatin1String("hip"))
            return std::nullopt;
    // With a device cache the launch plan may keep every expert in host memory: count all weights.
    const double hostWeightsGb =
        config.estimatedModelRamGb + (config.isMoe && config.moeDeviceCacheMib > 0 ? config.estimatedModelVramGb : 0.0);
    const double reserveGb = std::max(4.0, system.totalRamGb * 0.10);
    const double hostTotalGb = hostWeightsGb + tableGb + config.visionRamGb + config.promptCacheRamGb
                               + config.runtimeRamOverheadGb + config.recurrentStateRamGb + config.kvRamGb + reserveGb;
    const double cushionGb = config.pleTightForUserCtx ? kPleResidentTightRamCushionGb : kPleResidentRamCushionGb;
    if (hostTotalGb > system.freeRamGb - cushionGb) {
        // 5.8.1: a raised context that made RAM/VRAM tight keeps the table lazy on purpose.
        const double baseWithoutCtxGb = hostTotalGb - config.kvRamGb;
        if (config.pleTightForUserCtx || baseWithoutCtxGb <= system.freeRamGb - kPleResidentRamCushionGb) {
            config.pleAutoLazyForCtx = true;
            return QStringLiteral("[PLE] Context set to %1 tokens with tight RAM/VRAM - PLE/n-gram table (%2 GiB) switched "
                                  "automatically to lazy-load (--lazy-mode on).")
                .arg(QLocale(QLocale::English).toString(config.ctx), QString::number(tableGb, 'f', 1));
        }
        return std::nullopt;
    }
    config.pleResidentInRam = true;
    config.pleAutoLazyForCtx = false;
    config.loadMode = QStringLiteral("none");
    config.noMmap = true;
    config.estimatedModelRamGb += tableGb;
    config.mappedModelRamGb = 0.0;
    config.mappedModelResidentGb = 0.0;
    return QStringLiteral("[PLE] Per-layer embedding table (%1 GiB) kept resident in host RAM (--lazy-mode off --load-mode "
                          "none -ot per_layer_token_embd=CPU) to avoid page faults; needs ~%2 of %3 GiB free RAM.")
        .arg(QString::number(tableGb, 'f', 1), QString::number(hostTotalGb, 'f', 1),
             QString::number(system.freeRamGb, 'f', 1));
}

QStringList resolveMoeCacheForLaunch(TunedConfig &config, const hardware::SystemInfo &system, const QString &modelPath,
                                     const QString &binary, const MoeCacheEnvironment &env)
{
    QStringList lines;
    try {
        const bool previouslyDiskBacked = config.diskMoeCacheEnabled || config.moeHostCacheMib > 0;
        const long long previousHost = config.moeHostCacheMib;
        hardware::SystemInfo fresh = system;
        if (env.freeRamGb)
            if (const auto freeGb = env.freeRamGb())
                fresh.freeRamGb = *freeGb;
        const auto flags = env.supportedFlags ? env.supportedFlags(binary) : std::nullopt;
        const auto caps = llama::moeCacheCapabilitiesFromFlags(flags.value_or(QSet<QString>{}));
        const MoeCacheMode mode = moeCacheModeFromString(config.moeCacheMode);
        if (config.isMoe && mode == MoeCacheMode::Native) {
            const bool keepSize = !moeFitPicks(config, QStringLiteral("moe_device_cache"));
            config.moeDeviceCacheSupported = caps.deviceCache;
            config.moeHostCacheSupported = caps.hostCache;
            config.moeDeviceCacheMib = keepSize ? config.requestedMoeDeviceCacheMib.value_or(0) : 0;
            config.moeHostCacheMib = 0;
            config.diskMoeCacheEnabled = false;
            config.moeStorageType.clear();
            // A resident PLE table needs -ot, which llama.cpp takes for a
            // placement by the user and then leaves the experts alone.
            config.pleResidentInRam = false;
            QStringList picked, kept;
            for (const QString &key : moeFitManagedKeys())
                (moeFitPicks(config, key) ? picked : kept) << key;
            config.moeCacheReason = QStringLiteral("Chosen by llama.cpp (--moe-cache-fit)");
            lines << QString::fromLatin1(kTag) + QStringLiteral("Native automatic: llama.cpp chooses %1").arg(picked.join(QStringLiteral(", ")));
            if (!kept.isEmpty())
                lines << QString::fromLatin1(kTag) + QStringLiteral("Kept as your own values: %1").arg(kept.join(QStringLiteral(", ")));
            if (!caps.cacheFit)
                lines << QString::fromLatin1(kTag) + QStringLiteral("Unavailable: the selected llama.cpp build does not offer --moe-cache-fit");
            return lines;
        }
        hardware::StorageInfo storage;
        if (config.isMoe && caps.hostCache && caps.deviceCache && mode != MoeCacheMode::Off && env.storage)
            storage = env.storage(modelPath);
        const MoeCachePlan plan = calculateMoeCachePlan(mode, fresh, config, storage, caps);
        if (!config.isMoe) {
            applyMoeCachePlan(config, plan);
            if (env.buildNumber)
                if (const auto note = planResidentPle(config, fresh, env.buildNumber(binary)))
                    lines << *note;
            return lines;
        }
        lines << plan.log;
        if (previouslyDiskBacked && !caps.hostCache)
            lines << QStringLiteral("[MoE Cache] Warning: Disk-backed MoE host cache is not supported by the selected "
                                    "llama.cpp binary. The host-cache option will be omitted.");
        else if (previouslyDiskBacked && !plan.diskBacked && !plan.storageType.isEmpty()
                 && !storageEligibleForDiskMoe(storage))
            lines << QStringLiteral("[MoE Cache] Warning: Disk-backed MoE cache disabled because the model is not "
                                    "located on eligible local solid-state storage.");
        else if (previousHost > 0 && plan.hostCacheMib < previousHost && mode == MoeCacheMode::Auto)
            lines << QStringLiteral("[MoE Cache] Warning: MoE host cache reduced or disabled to preserve system memory "
                                    "headroom (%1 -> %2 MiB).")
                         .arg(previousHost)
                         .arg(plan.hostCacheMib);
        for (const QString &adj : plan.adjustments)
            lines << QStringLiteral("[MoE Cache] %1").arg(adj);
        applyMoeCachePlan(config, plan);
        if (env.buildNumber)
            if (const auto note = planResidentPle(config, fresh, env.buildNumber(binary)))
                lines << *note;
        if (config.moeDeviceCacheMib > 0 && config.moeHostCacheMib == 0 && env.buildNumber)
            if (const auto note = moeDirectIoNote(config, fresh.freeRamGb, env.buildNumber(binary)))
                lines << *note;
        if (config.moeDeviceCacheMib > 0 && env.buildNumber)
            if (const auto note = moeHostPinNote(config, fresh, env.buildNumber(binary)))
                lines << *note;
    } catch (const std::exception &exc) {
        config.moeDeviceCacheMib = 0;
        config.moeHostCacheMib = 0;
        config.diskMoeCacheEnabled = false;
        lines << QStringLiteral("[MoE Cache] Planning failed (%1); launching without MoE cache flags.")
                     .arg(QString::fromUtf8(exc.what()));
    }
    return lines;
}

} // namespace autotuner::tuning
