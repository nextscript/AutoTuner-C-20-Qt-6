#include "tuning/ModelOverrides.h"

#include "tuning/KvMath.h"
#include "tuning/Placement.h"
#include "tuning/Preflight.h"

#include <algorithm>
#include <cmath>

namespace autotuner::tuning {

namespace {

QString archOf(const Json &md)
{
    if (!md.is_object())
        return {};
    const Json *v = py::get(md, "general.architecture");
    return v == nullptr ? QString() : py::q(py::strOrEmpty(*v)).trimmed();
}

double nonNegative(double v)
{
    return std::isnan(v) ? 0.0 : std::max(0.0, v);
}

} // namespace

Json ExpertOverrideInfo::toJson() const
{
    Json j = Json::object();
    j["arch"] = py::s(arch);
    j["kv_key"] = py::s(kvKey);
    j["expert_count"] = expertCount;
    j["default"] = defaultUsed;
    j["min"] = min;
    j["max"] = max;
    j["overridable"] = overridable;
    j["is_array"] = isArray;
    j["reason"] = py::s(reason);
    return j;
}

static ExpertOverrideInfo expertInfo(const Json &md, const gguf::ModelEntry *model)
{
    ExpertOverrideInfo info;
    info.arch = archOf(md);
    info.kvKey = info.arch.isEmpty() ? QString() : info.arch + QStringLiteral(".expert_used_count");
    long long expertCount =
        info.arch.isEmpty() ? 0 : metadataArchInt(md, info.arch, {QStringLiteral("expert_count")});
    if (expertCount <= 0 && model != nullptr)
        expertCount = moeExpertCount(*model);
    info.expertCount = std::max<long long>(0, expertCount);

    const Json *raw = (info.arch.isEmpty() || !md.is_object()) ? nullptr : py::get(md, py::s(info.kvKey));
    const bool present = !info.arch.isEmpty() && md.is_object() && md.contains(py::s(info.kvKey));
    if (!present) {
        info.reason = QStringLiteral("No expert_used_count metadata (dense or unindexed model).");
        return info;
    }
    if (raw == nullptr || raw->is_null() || raw->is_array()) {
        long long best = 0;
        if (raw != nullptr && raw->is_array())
            for (const Json &item : *raw)
                if (const auto iv = py::toInt(item); iv && *iv > 0)
                    best = std::max(best, *iv);
        info.defaultUsed = best;
        info.isArray = true;
        info.reason = info.kvKey
                      + QStringLiteral(" is a per-layer GGUF array; llama.cpp ignores scalar --override-kv on array keys.");
        return info;
    }
    const long long defaultUsed = py::toInt(*raw).value_or(0);
    if (defaultUsed <= 0 || expertCount <= 1) {
        info.defaultUsed = std::max<long long>(0, defaultUsed);
        info.reason = QStringLiteral("Model reports <= 1 routed expert.");
        return info;
    }
    info.expertCount = expertCount;
    info.defaultUsed = defaultUsed;
    info.min = 1;
    info.max = expertCount;
    info.overridable = true;
    return info;
}

ExpertOverrideInfo modelExpertOverrideInfo(const Json &metadata)
{
    return expertInfo(metadata, nullptr);
}

ExpertOverrideInfo modelExpertOverrideInfo(const gguf::ModelEntry &model)
{
    return expertInfo(model.metadata, &model);
}

long long alignIndexerTopK(long long value, long long kpool, long long minimum, std::optional<long long> maximum)
{
    if (value <= 0)
        return 0;
    const long long step = std::max<long long>(1, kpool);
    long long lo = std::max(step, minimum != 0 ? minimum : 1);
    if (lo % step != 0)
        lo = ((lo + step - 1) / step) * step;
    // int(round(v / step)): Python rounds ties to even.
    long long rounded = std::max(lo, (long long)pyRound(double(value) / double(step), 0) * step);
    if (maximum && *maximum > 0)
        rounded = std::min(std::max(lo, (*maximum / step) * step), rounded);
    return rounded;
}

Json IndexerTopKInfo::toJson() const
{
    Json j = Json::object();
    j["arch"] = py::s(arch);
    j["kv_key"] = py::s(kvKey);
    j["supported"] = supported;
    j["default"] = defaultTopK;
    j["kpool"] = kpool;
    j["select_tail"] = selectTail;
    j["step"] = step;
    j["min"] = min;
    j["max"] = max;
    j["native_ctx"] = nativeCtx;
    j["is_block_count"] = isBlockCount;
    return j;
}

IndexerTopKInfo modelIndexerTopKInfo(const Json &md)
{
    IndexerTopKInfo info;
    info.arch = archOf(md);
    const QString &arch = info.arch;
    info.kvKey = arch.isEmpty() ? QString() : arch + QStringLiteral(".attention.indexer.top_k");
    info.nativeCtx = arch.isEmpty() ? 0 : metadataArchInt(md, arch, {QStringLiteral("context_length")});
    if (arch.isEmpty() || !md.is_object() || !md.contains(py::s(info.kvKey)))
        return info;
    const long long defaultTopK = py::intOr(md, py::s(info.kvKey), 0).value_or(0);
    if (defaultTopK <= 0)
        return info;

    long long kpool = metadataArchInt(md, arch, {QStringLiteral("attention.indexer.kpool")});
    if (kpool <= 1) {
        const Json *rawCr = py::get(md, py::s(arch + QStringLiteral(".attention.compress_ratios")));
        if (rawCr != nullptr && rawCr->is_array()) {
            for (const Json &item : *rawCr)
                if (const auto rv = py::toInt(item); rv && *rv > 1) {
                    kpool = *rv;
                    break;
                }
        } else if (rawCr != nullptr && !rawCr->is_null()) {
            if (const auto rv = py::toInt(*rawCr); rv && *rv > 1)
                kpool = *rv;
        }
    }
    kpool = std::max<long long>(1, kpool);
    const QString archLow = arch.toLower();
    const Json *tail = py::get(md, py::s(arch + QStringLiteral(".attention.indexer.kpool_select_tail")));
    const bool selectTail = tail != nullptr && py::truthy(*tail);
    const bool flash = archLow == QLatin1String("hy-v4-flash") || archLow == QLatin1String("hy_v4_flash");
    const long long minValid = (flash && selectTail && kpool > 1) ? 2 * kpool : kpool;
    const bool isBlockCount = archLow == QLatin1String("minimax-m3") || archLow == QLatin1String("minimax_m3");
    long long maxValid =
        std::max(defaultTopK * 16, (info.nativeCtx > 0 && !isBlockCount) ? info.nativeCtx : defaultTopK * 16);
    if (kpool > 1)
        maxValid = std::max(minValid, (maxValid / kpool) * kpool);

    info.supported = true;
    info.defaultTopK = defaultTopK;
    info.kpool = kpool;
    info.selectTail = selectTail;
    info.step = kpool;
    info.min = minValid;
    info.max = maxValid;
    info.isBlockCount = isBlockCount;
    return info;
}

double normalizeYarnAttnFactor(double value)
{
    if (std::isnan(value) || value <= 0.0)
        return -1.0;
    return pyRound(std::min(10.0, std::max(0.1, value)), 4);
}

double normalizeYarnAttnFactor(const Json &value)
{
    if (value.is_null())
        return -1.0;
    const auto fv = py::toFloat(value);
    return fv ? normalizeYarnAttnFactor(*fv) : -1.0;
}

QString formatCleanFloat(double value)
{
    QString text = pyFixed(value, 4);
    if (text.contains(QLatin1Char('.'))) {
        while (text.endsWith(QLatin1Char('0')))
            text.chop(1);
        if (text.endsWith(QLatin1Char('.')))
            text.chop(1);
    }
    return text.isEmpty() ? QStringLiteral("0") : text;
}

QSet<QString> existingOverrideKvKeys(const QList<const QStringList *> &flagLists)
{
    QSet<QString> keys;
    const QString flag = QStringLiteral("--override-kv");
    for (const QStringList *seq : flagLists) {
        if (seq == nullptr || seq->isEmpty())
            continue;
        const qsizetype n = seq->size();
        qsizetype i = 0;
        while (i < n) {
            const QString &tok = seq->at(i);
            QString payload;
            if (tok == flag && i + 1 < n) {
                payload = seq->at(i + 1);
                i += 2;
            } else if (tok.startsWith(flag + QLatin1Char('='))) {
                payload = tok.mid(flag.size() + 1);
                i += 1;
            } else {
                i += 1;
                continue;
            }
            for (const QString &part : payload.split(QLatin1Char(','))) {
                const qsizetype eq = part.indexOf(QLatin1Char('='));
                if (eq < 0)
                    continue;
                const QString key = part.left(eq).trimmed();
                if (!key.isEmpty())
                    keys.insert(key);
            }
        }
    }
    return keys;
}

QStringList modelKvOverrideArgs(const gguf::ModelEntry &model, const TunedConfig &config, const QSet<QString> &existingKeys)
{
    QStringList out;
    if (config.expertUsedCount && *config.expertUsedCount > 0) {
        const ExpertOverrideInfo info = modelExpertOverrideInfo(model);
        if (info.overridable && !existingKeys.contains(info.kvKey)) {
            const long long clamped = std::max(info.min, std::min(info.max, *config.expertUsedCount));
            out << QStringLiteral("--override-kv") << QStringLiteral("%1=int:%2").arg(info.kvKey).arg(clamped);
        }
    }
    if (config.indexerTopK && *config.indexerTopK > 0) {
        const IndexerTopKInfo info = modelIndexerTopKInfo(model);
        if (info.supported && !existingKeys.contains(info.kvKey)) {
            const long long aligned = alignIndexerTopK(*config.indexerTopK, info.kpool, info.min);
            if (aligned > 0)
                out << QStringLiteral("--override-kv") << QStringLiteral("%1=int:%2").arg(info.kvKey).arg(aligned);
        }
    }
    return out;
}

double qwen4expIndexerExtraGb(long long ctx, long long ubatch, long long nParallel, long long indexerTopK,
                              long long indexerTopKDefault, int gpuCount, bool isHip)
{
    const long long nCtx = std::max<long long>(0, ctx);
    if (!isHip || indexerTopK <= 0 || indexerTopKDefault <= 0 || nCtx <= 0)
        return 0.0;
    const long long extra = std::max<long long>(0, std::min(nCtx, indexerTopK) - std::min(nCtx, indexerTopKDefault));
    Q_UNUSED(nParallel); // 5.8.0: ctx is the total pool across all slots
    return double(extra) * double(std::max<long long>(1, ubatch))
           * kQwen4expHipIndexerExtraBytesPerGpu * double(std::max(1, gpuCount)) / (1024.0 * 1024.0 * 1024.0);
}

Json memoryBreakdown(const TunedConfig &cfg, const hardware::SystemInfo *system)
{
    const bool moeActive = cfg.moeCacheMode.trimmed().toLower() != QLatin1String("off") && cfg.moeDeviceCacheSupported
                           && cfg.moeDeviceCacheMib > 0;
    const double modelVram = nonNegative(cfg.estimatedModelVramGb);
    const double moeCacheVram = moeActive ? double(cfg.moeDeviceCacheMib) / 1024.0 : 0.0;
    const double visionVram = nonNegative(cfg.visionVramGb);
    const double draftVram = nonNegative(cfg.draftVramGb);
    const double draftKvVram = 0.0; // the native estimate keeps the draft KV inside draft_vram_gb
    const double loraVram = nonNegative(cfg.loraVramGb);
    const double kvVram = nonNegative(cfg.kvVramGb);
    const double recurrentVram = nonNegative(cfg.recurrentStateVramGb);
    const double runtimeVram = nonNegative(cfg.runtimeVramOverheadGb);
    const double computeVram = nonNegative(cfg.computeVramGb);
    const double batchVram = nonNegative(cfg.batchVramOverheadGb);

    const double modelRam = nonNegative(cfg.estimatedModelRamGb);
    const double moeCacheRam =
        (moeActive && cfg.moeHostCacheSupported && cfg.moeHostCacheMib > 0) ? double(cfg.moeHostCacheMib) / 1024.0 : 0.0;
    const double mappedVirtual = nonNegative(cfg.mappedModelRamGb);
    const double mappedResident = nonNegative(cfg.mappedModelResidentGb);
    const double visionRam = nonNegative(cfg.visionRamGb);
    const double kvRam = nonNegative(cfg.kvRamGb);
    const double recurrentRam = nonNegative(cfg.recurrentStateRamGb);
    const double runtimeRam = nonNegative(cfg.runtimeRamOverheadGb);
    const double computeRam = nonNegative(cfg.computeRamGb);
    const double promptCacheRam = nonNegative(cfg.promptCacheRamGb);
    const double diskBacked = (cfg.diskMoeCacheEnabled && moeCacheRam > 0) ? std::max(0.0, modelRam - moeCacheRam) : 0.0;

    const double totalVramUsed = modelVram + moeCacheVram + visionVram + draftVram + draftKvVram + loraVram + kvVram
                                 + recurrentVram + runtimeVram + computeVram + batchVram;
    const double totalRamUsed = modelRam + moeCacheRam + mappedResident + visionRam + kvRam + recurrentRam + runtimeRam
                                + computeRam + promptCacheRam;

    const double freeVram = system ? nonNegative(system->freeVramGb()) : 0.0;
    const double totalVramHw = system ? nonNegative(system->totalVramGb()) : 0.0;
    const double freeRam = system ? nonNegative(system->freeRamGb) : 0.0;
    const double totalRamHw = system ? nonNegative(system->totalRamGb) : 0.0;
    const double unifiedCap = (freeRam > 0 && freeVram > 0) ? std::min(freeRam, freeVram) : std::max(freeRam, freeVram);
    auto r = [](double x) { return pyRound(x, 3); };

    Json vram = Json::object();
    vram["model_gb"] = r(modelVram);
    vram["kv_gb"] = r(kvVram);
    vram["recurrent_gb"] = r(recurrentVram);
    vram["moe_cache_gb"] = r(moeCacheVram);
    vram["vision_gb"] = r(visionVram);
    vram["draft_gb"] = r(draftVram);
    vram["draft_kv_gb"] = r(draftKvVram);
    vram["lora_gb"] = r(loraVram);
    vram["compute_gb"] = r(computeVram + runtimeVram + batchVram);
    vram["total_used_gb"] = r(totalVramUsed);
    vram["free_capacity_gb"] = r(freeVram);
    vram["hardware_total_gb"] = r(totalVramHw);
    vram["headroom_gb"] = r(freeVram - totalVramUsed);
    vram["overflow"] = freeVram > 0 && totalVramUsed > freeVram;

    Json ram = Json::object();
    ram["model_gb"] = r(modelRam);
    ram["lazy_resident_gb"] = r(mappedResident);
    ram["lazy_virtual_gb"] = r(mappedVirtual);
    ram["kv_gb"] = r(kvRam);
    ram["recurrent_gb"] = r(recurrentRam);
    ram["moe_cache_gb"] = r(moeCacheRam);
    ram["prompt_cache_gb"] = r(promptCacheRam);
    ram["vision_gb"] = r(visionRam);
    ram["compute_gb"] = r(computeRam + runtimeRam);
    ram["total_used_gb"] = r(totalRamUsed);
    ram["free_capacity_gb"] = r(freeRam);
    ram["hardware_total_gb"] = r(totalRamHw);
    ram["headroom_gb"] = r(freeRam - totalRamUsed);
    ram["overflow"] = freeRam > 0 && totalRamUsed > freeRam;

    Json out = Json::object();
    out["unified_memory"] = cfg.unifiedMemory;
    out["vram"] = vram;
    out["ram"] = ram;
    out["unified_total_used_gb"] = r(totalVramUsed + totalRamUsed);
    out["unified_capacity_gb"] = r(unifiedCap);
    out["disk_backed_moe_gb"] = r(diskBacked);
    return out;
}

} // namespace autotuner::tuning
