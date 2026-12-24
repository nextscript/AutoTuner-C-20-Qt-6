// Port of tuner._compute_config. The body follows the Python function
// section by section with the same local variable names, so each block can
// be compared with tuner.py directly. Section markers quote the Python ones.

#include "tuning/ComputeConfig.h"

#include "gguf/MetadataCache.h"
#include "gguf/ModelMetadata.h"
#include "hardware/HostProbes.h"
#include "llama/LlamaRuntime.h"
#include "tuning/CommandAdapt.h"
#include "tuning/CommandFlags.h"
#include "tuning/KvMath.h"
#include "tuning/MoeDiskCache.h"
#include "tuning/ModelOverrides.h"
#include "tuning/Preflight.h"

#include <QFileInfo>
#include <QRegularExpression>
#include <QSet>

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <stdexcept>
#include <tuple>
#include <vector>

#ifdef Q_OS_WIN
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  include <shlobj.h>
#else
#  include <unistd.h>
#endif

namespace autotuner::tuning {

std::optional<MoeStreamingRuntime> probeMoeStreamingRuntime(const QString &binary, const gguf::ModelEntry &model,
                                                            const hardware::SystemInfo &system)
{
    if (binary.isEmpty() || system.gpus.isEmpty() || system.hasUnifiedMemory() || moeExpertCount(model) <= 1
        || model.placementSizeGb() <= std::max(1.0, system.freeRamGb) * kMoeDirectIoRamFactor)
        return std::nullopt;
    MoeStreamingRuntime out;
    out.deviceCache = llama::detectMoeCacheCapabilities(binary).deviceCache;
    if (out.deviceCache)
        out.buildNumber = llama::probeBuildNumber(binary);
    return out;
}

namespace {
// tuner.py _RS_REPLAY_ARCHS (b12977+)
const QSet<QString> &rsReplayArchs()
{
    static const QSet<QString> archs{
        QStringLiteral("qwen35"),     QStringLiteral("qwen35moe"), QStringLiteral("qwen4exp"),
        QStringLiteral("clover_moe"), QStringLiteral("kimi-k3"),   QStringLiteral("kimi_k3"),
        QStringLiteral("kimi-k31"),   QStringLiteral("glm5-next"), QStringLiteral("glm5next"),
        QStringLiteral("bailingmoe3"), QStringLiteral("raon1"),
    };
    return archs;
}
constexpr int kRsReplayMinBuild = 12977;
constexpr int kNemochonkRsReplayMinBuild = 13518; // PR #35206
} // namespace

bool recurrentStateReplay(const QString &arch, std::optional<int> build)
{
    if (!build)
        return false;
    return (*build >= kRsReplayMinBuild && rsReplayArchs().contains(arch))
           || (*build >= kNemochonkRsReplayMinBuild && arch == QLatin1String("nemochonk"));
}

std::optional<int> recurrentReplayRuntimeBuild(const QString &binary, const gguf::ModelEntry &model)
{
    const QString arch = model.architecture().toLower();
    if (binary.isEmpty() || (!rsReplayArchs().contains(arch) && arch != QLatin1String("nemochonk")))
        return std::nullopt;
    return llama::probeBuildNumber(binary);
}

// detect_execution_backend: cpu, vulkan, cuda, hip, metal, sycl or unknown.
QString executionBackend(const hardware::SystemInfo &system, long long ngl)
{
    if (system.gpus.isEmpty() || ngl <= 0)
        return QStringLiteral("cpu");
    QSet<QString> backends;
    for (const auto &gpu : system.gpus) {
        QString raw = gpu.runtimeBackend.value_or(QString()).trimmed().toLower();
        if (raw == QLatin1String("rocm"))
            raw = QStringLiteral("hip");
        if (raw.isEmpty())
            return QStringLiteral("unknown");
        backends.insert(raw);
    }
    static const QSet<QString> known = {QStringLiteral("vulkan"), QStringLiteral("cuda"), QStringLiteral("hip"),
                                        QStringLiteral("metal"), QStringLiteral("sycl")};
    if (backends.size() == 1 && known.contains(*backends.begin()))
        return *backends.begin();
    return QStringLiteral("unknown");
}

namespace {

using hardware::GpuInfo;

constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
constexpr double kReadLazyResidentFraction = 0.05;
constexpr double kReadLazyResidentMinGb = 0.5;
constexpr double kQwen4expFixedHostRuntimeGb = 5.5;

QSet<QString> digitTokens(const QString &s)
{
    static const QRegularExpression tok(QStringLiteral("[a-z0-9]+"));
    QSet<QString> out;
    for (auto it = tok.globalMatch(s); it.hasNext();) {
        const QString t = it.next().captured(0);
        for (const QChar c : t)
            if (c.isDigit()) {
                out.insert(t);
                break;
            }
    }
    return out;
}

// _gpu_priority (nested in _compute_config)
long long gpuPriority(const GpuInfo &g, const QList<std::pair<QString, long long>> &prio)
{
    for (const auto &[k, v] : prio)
        if (k == g.name)
            return std::max<long long>(1, v);
    const QString gLower = g.name.trimmed().toLower();
    if (gLower.isEmpty())
        return 1;
    for (const auto &[k, v] : prio) {
        const QString kLower = k.trimmed().toLower();
        if (kLower == gLower || gLower.contains(kLower) || kLower.contains(gLower))
            return std::max<long long>(1, v);
    }
    const QSet<QString> gTokens = digitTokens(gLower);
    if (!gTokens.isEmpty())
        for (const auto &[k, v] : prio) {
            const QSet<QString> kTokens = digitTokens(k.toLower());
            if (!kTokens.isEmpty() && gTokens.intersects(kTokens))
                return std::max<long long>(1, v);
        }
    return 1;
}

// _slot_attention_mask (5.7.2): per-cache-slot full-attention mask, or nullopt.
std::optional<std::vector<bool>> slotAttentionMask(const Json &md, long long effLayers)
{
    if (!py::truthy(md) || effLayers <= 0)
        return std::nullopt;
    const Json *archV = py::get(md, "general.architecture");
    const QString arch = archV == nullptr ? QString() : py::q(py::strip(py::strOrEmpty(*archV)));
    if (arch.isEmpty())
        return std::nullopt;
    const long long nPhys = gguf::layerCount(md);
    if (nPhys <= 0)
        return std::nullopt;
    auto firstN = [&](const Json &src) {
        Json out = Json::array();
        for (long long i = 0; i < std::min<long long>(nPhys, (long long)src.size()); ++i)
            out.push_back(src[size_t(i)]);
        return out;
    };

    const Json *pat = metadataArchValue(md, arch, {QStringLiteral("attention.sliding_window_pattern")});
    if (pat != nullptr && pat->is_array() && !pat->empty()) {
        Json list = *pat;
        if (nPhys > 1 && (long long)list.size() < nPhys) {
            const Json scalar = list[0];
            list = Json::array();
            for (long long i = 0; i < nPhys; ++i)
                list.push_back(scalar);
        }
        const Json expanded = gguf::expandLoopArray(md, firstN(list));
        if ((long long)expanded.size() == effLayers) {
            std::vector<bool> mask;
            for (const auto &v : expanded)
                mask.push_back(!py::truthy(v));
            return mask;
        }
    }
    const Json *rec = metadataArchValue(md, arch, {QStringLiteral("attention.recurrent_layers")});
    if (rec != nullptr && rec->is_array() && (long long)rec->size() >= nPhys) {
        const Json expanded = gguf::expandLoopArray(md, firstN(*rec));
        if ((long long)expanded.size() == effLayers) {
            std::vector<bool> mask;
            for (const auto &v : expanded)
                mask.push_back(!py::truthy(v));
            return mask;
        }
    }
    const Json *kv = metadataArchValue(md, arch, kvHeadCountSuffixes());
    if (kv != nullptr && kv->is_array() && (long long)kv->size() >= nPhys) {
        const Json expanded = gguf::expandLoopArray(md, firstN(*kv));
        if ((long long)expanded.size() == effLayers) {
            std::vector<long long> ints;
            for (const auto &v : expanded) {
                const auto n = py::toInt(v);
                if (!n) {
                    ints.clear();
                    break;
                }
                ints.push_back(*n);
            }
            const bool anyZero = std::any_of(ints.begin(), ints.end(), [](long long v) { return v == 0; });
            const bool anyPos = std::any_of(ints.begin(), ints.end(), [](long long v) { return v > 0; });
            if (!ints.empty() && anyZero && anyPos) {
                std::vector<bool> mask;
                for (long long v : ints)
                    mask.push_back(v > 0);
                return mask;
            }
        }
    }
    const long long interval = metadataArchInt(md, arch, {QStringLiteral("full_attention_interval")});
    if (interval > 1 && effLayers == nPhys) {
        const long long nextn = std::max<long long>(0, metadataArchInt(md, arch, {QStringLiteral("nextn_predict_layers")}));
        const long long trunk = std::max<long long>(0, nPhys - nextn);
        std::vector<bool> mask;
        for (long long i = 0; i < trunk; ++i)
            mask.push_back((i + 1) % interval == 0);
        for (long long i = trunk; i < nPhys; ++i)
            mask.push_back(true);
        if (std::find(mask.begin(), mask.end(), true) != mask.end())
            return mask;
    }
    return std::nullopt;
}

// _compute_slot_layer_gpu_bytes (5.7.2): per-cache-slot GPU byte weights in
// llama.cpp split order. Looped slots past n_phys share weights (0 bytes) and
// carry only their own KV / shortconv cache. qwen4exp keeps the uniform
// per-layer KV/recurrent spread of the native port (local Qwen4 tuning).
QList<double> computeSlotLayerGpuBytes(const Json &md, long long nPhys, double placementModelSizeGb, bool isMoeCfg,
                                       std::optional<long long> nCpuMoe, double estimatedKvGb, bool noKvOffload,
                                       double recurrentStateVramGb, double embeddedMtpKvGb, double lastGpuMtpComputeGb,
                                       double swaKvGb)
{
    long long effLayers = py::truthy(md) ? gguf::effectiveLayerCount(md) : nPhys;
    if (effLayers <= 0)
        effLayers = nPhys;
    if (effLayers <= 0 || nPhys <= 0)
        return {};
    const Json *archV = py::get(md, "general.architecture");
    const QString arch = archV == nullptr ? QString() : py::q(py::strip(py::strOrEmpty(*archV))).toLower();
    const bool isLooped = effLayers > nPhys;
    const size_t n = size_t(effLayers);

    std::vector<double> weightSlots(n, 0.0);
    if (isMoeCfg) {
        const long long cpuMoeLayers = std::min(nPhys, nCpuMoe.value_or(0));
        const double sharedGb = placementModelSizeGb * 0.08;
        const double perLayerExpert = std::max(0.001, (placementModelSizeGb - sharedGb) / double(nPhys));
        const double lightGb = sharedGb / double(nPhys);
        for (long long li = 0; li < effLayers; ++li)
            weightSlots[size_t(li)] = li < nPhys ? lightGb + (li < cpuMoeLayers ? 0.0 : perLayerExpert) : 0.0;
    } else {
        const double perLayerW = placementModelSizeGb / double(nPhys);
        for (long long li = 0; li < effLayers; ++li)
            weightSlots[size_t(li)] = li < nPhys ? perLayerW : 0.0;
    }

    std::vector<double> kvSlots(n, 0.0);
    const double totalKvGb = noKvOffload ? 0.0 : std::max(0.0, estimatedKvGb);
    long long nextn = (!arch.isEmpty() && embeddedMtpKvGb > 0)
                          ? std::max<long long>(0, metadataArchInt(md, arch, {QStringLiteral("nextn_predict_layers")}))
                          : 0;
    nextn = std::min(nextn, effLayers);
    const double mtpKvGb = nextn > 0 ? std::min(totalKvGb, std::max(0.0, embeddedMtpKvGb)) : 0.0;
    const double trunkKvGb = std::max(0.0, totalKvGb - mtpKvGb);
    const long long trunkEnd = nextn > 0 ? effLayers - nextn : effLayers;

    const auto attnMask = arch == QLatin1String("qwen4exp") ? std::nullopt : slotAttentionMask(md, effLayers);
    auto spreadUniform = [&](double gb) {
        if (trunkEnd > 0) {
            const double share = gb / double(trunkEnd);
            for (long long i = 0; i < trunkEnd; ++i)
                kvSlots[size_t(i)] += share;
        }
    };
    if (trunkKvGb > 0) {
        if (attnMask) {
            std::vector<long long> idx;
            for (long long i = 0; i < trunkEnd; ++i)
                if ((*attnMask)[size_t(i)])
                    idx.push_back(i);
            if (!idx.empty()) {
                const double share = trunkKvGb / double(idx.size());
                for (long long i : idx)
                    kvSlots[size_t(i)] += share;
            } else {
                spreadUniform(trunkKvGb);
            }
        } else {
            spreadUniform(trunkKvGb);
        }
    }
    if (mtpKvGb > 0 && nextn > 0) {
        const double share = mtpKvGb / double(nextn);
        for (long long i = effLayers - nextn; i < effLayers; ++i)
            kvSlots[size_t(i)] += share;
    }
    if (isLooped && swaKvGb > 0 && !noKvOffload && attnMask) {
        std::vector<size_t> swaIdx;
        for (size_t i = 0; i < attnMask->size(); ++i)
            if (!(*attnMask)[i])
                swaIdx.push_back(i);
        if (!swaIdx.empty()) {
            const double share = swaKvGb / double(swaIdx.size());
            for (size_t i : swaIdx)
                kvSlots[i] += share;
        }
    }

    std::vector<double> recSlots(n, 0.0);
    const double recGb = std::max(0.0, recurrentStateVramGb);
    if (recGb > 0) {
        static const QSet<QString> allLayerRec = {QStringLiteral("inkling2"), QStringLiteral("inkling2_loop"),
                                                  QStringLiteral("falcon_h1"), QStringLiteral("falcon-h1"),
                                                  QStringLiteral("zaya1")};
        std::vector<size_t> recIdx;
        if (!allLayerRec.contains(arch) && attnMask)
            for (size_t i = 0; i < attnMask->size(); ++i)
                if (!(*attnMask)[i])
                    recIdx.push_back(i);
        if (!recIdx.empty()) {
            const double share = recGb / double(recIdx.size());
            for (size_t i : recIdx)
                recSlots[i] += share;
        } else {
            const double share = recGb / double(effLayers);
            std::fill(recSlots.begin(), recSlots.end(), share);
        }
    }

    QList<double> result;
    for (size_t i = 0; i < n; ++i)
        result << weightSlots[i] + kvSlots[i] + recSlots[i];
    if (lastGpuMtpComputeGb > 0) {
        const long long tail = std::max<long long>(1, nextn);
        const double share = lastGpuMtpComputeGb / double(tail);
        for (long long i = effLayers - tail; i < effLayers; ++i)
            result[qsizetype(i)] += share;
    }
    return result;
}

bool hostIsWindows()
{
#ifdef Q_OS_WIN
    return true;
#else
    return false;
#endif
}

// ctypes.windll.shell32.IsUserAnAdmin() / os.getuid() == 0
bool hostIsAdmin(bool isWindows)
{
#ifdef Q_OS_WIN
    if (isWindows)
        return IsUserAnAdmin() != FALSE;
    return true; // Python: getattr(os, "getuid", None) is None on Windows -> True
#else
    if (isWindows)
        return false;
    return ::getuid() == 0;
#endif
}

// Python floor division for possibly negative values.
long long pyFloorDiv(long long a, long long b)
{
    long long q = a / b;
    if ((a % b != 0) && ((a < 0) != (b < 0)))
        --q;
    return q;
}

// Python f"{n:,}"
QString pyThousands(long long n)
{
    QString digits = QString::number(n < 0 ? -n : n);
    for (qsizetype i = digits.size() - 3; i > 0; i -= 3)
        digits.insert(i, QLatin1Char(','));
    return n < 0 ? QLatin1Char('-') + digits : digits;
}

} // namespace

long long noncausalVisionTokenBudget(const std::optional<QString> &mmprojPath)
{
    if (!mmprojPath || mmprojPath->isEmpty())
        return 0;
    qint64 size = 0;
    long long mtimeNs = 0;
    if (!gguf::statSignature(*mmprojPath, &size, &mtimeNs))
        return 0;
    Json metadata;
    try {
        metadata = gguf::MetadataCache::instance().read(*mmprojPath);
    } catch (...) {
        return 0;
    }
    if (!metadata.is_object())
        return 0;
    const QString projector =
        QString::fromStdString(py::strOrEmpty(metadata.value("clip.vision.projector_type", Json()))).toLower();
    if (projector == QLatin1String("gemma4uv"))
        return kGemma4ImageMaxTokens;
    if (projector == QLatin1String("gemma4v")) {
        long long width = 0;
        if (const Json *w = py::get(metadata, "clip.vision.projection_dim")) {
            if (py::truthy(*w))
                width = py::toInt(*w).value_or(0);
        }
        return (width == 1536 || width == 2560) ? 0 : kGemma4ImageMaxTokens;
    }
    return 0;
}

TunedConfig computeConfigCore(const ComputeArgs &a)
{
    const gguf::ModelEntry &model = a.model;
    const hardware::SystemInfo &system = a.system;
    const profiles::ModelProfile &profile = a.profile;
    const gguf::ModelEntry *draftModel = a.draftModel ? &*a.draftModel : nullptr;
    const std::optional<long long> userCtx = a.userCtx;
    const auto &forceRopeScale = a.forceRopeScale;
    long long promptCacheRamMib = a.promptCacheRamMib;

    // ---- Resolve performance target.
    const PerformanceTarget perfTarget = a.perfTarget ? *a.perfTarget
                                                      : resolvePerformanceTarget(QString(), profile.performanceTarget);
    const double ramSafetyGb = a.ramSafetyGb ? *a.ramSafetyGb : perfTarget.ramSafetyGb;
    const double vramSafetyGb = a.vramSafetyGb ? *a.vramSafetyGb : perfTarget.denseVramSafetyGb;

    const bool nParallelForced = a.forceNParallel.has_value();
    long long nParallel = a.forceNParallel ? std::max<long long>(1, *a.forceNParallel)
                                           : std::max<long long>(1, perfTarget.nParallel);
    // 5.8.0: -c is the TOTAL KV pool across the N slots (shared with --kv-unified,
    // split as n_ctx_seq = GGML_PAD(c / N, 256) otherwise).
    QStringList earlyCapNotes;
    bool nParallelClamped = false;
    {
        QString archNorm = model.architecture();
        if (archNorm.isEmpty())
            archNorm = py::q(py::strOrEmpty(model.metadata.value("general.architecture", Json(""))));
        archNorm = archNorm.trimmed().toLower();
        // PR #32891's Kolibri-1.1 / Bienenelfe-1.1 sparse attention graph asserts a
        // single KV stream (GGML_ASSERT(k->ne[3] == 1)).
        if (isKolibri11Model(model) && nParallel != 1) {
            earlyCapNotes << QStringLiteral("Clamped --parallel %1 to 1: Kolibri-1.1 / Bienenelfe-1.1 requires a single "
                                            "KV stream (GGML_ASSERT(k->ne[3] == 1)).")
                                 .arg(nParallel);
            nParallel = 1;
            nParallelClamped = true;
        } else if (isEncDecModel(model) && nParallel != 1) {
            earlyCapNotes << QStringLiteral("Clamped --parallel %1 to 1: %2 supports single-stream execution only.")
                                 .arg(nParallel)
                                 .arg(archNorm.isEmpty() ? QStringLiteral("encoder-decoder") : archNorm);
            nParallel = 1;
            nParallelClamped = true;
        }
    }

    const bool hasGpu = !system.gpus.isEmpty() && system.totalVramGb() > 1;
    const bool unifiedMemory = system.hasUnifiedMemory();
    double freeVram = std::max(0.0, system.freeVramGb());
    const long long nLayers = model.nLayers();
    const QString modelArch = py::q(py::strOrEmpty(model.metadata.value("general.architecture", Json("")))).toLower();
    double placementModelSizeGb = model.placementSizeGb();
    const Json *expertBytes = py::get(model.metadata, "__moe_expert_bytes_by_layer__");
    std::optional<QList<double>> expertLayerGb;
    {
        const Json *exact = py::get(model.metadata, "__exact_moe_placement__");
        if (exact != nullptr && py::truthy(*exact) && expertBytes != nullptr && expertBytes->is_array()
            && (long long)expertBytes->size() == nLayers) {
            bool allInts = true;
            long long sum = 0;
            for (const auto &v : *expertBytes) {
                if (!(v.is_number_integer() || v.is_number_unsigned()) || py::toInt(v).value_or(-1) < 0) {
                    allInts = false;
                    break;
                }
                sum += py::toInt(v).value_or(0);
            }
            if (allInts && 0 < sum && sum <= model.sizeBytes) {
                QList<double> l;
                for (const auto &v : *expertBytes)
                    l << double(py::toInt(v).value_or(0)) / kGiB;
                expertLayerGb = l;
            }
        }
    }
    double inputRamGb = 0.0;
    bool cpuTiedOutput = false;
    if (expertLayerGb && hasGpu) {
        inputRamGb = double(std::max<long long>(0, py::intOr(model.metadata, "__input_embedding_bytes__", 0).value_or(0)))
                     / kGiB;
        if (const Json *t = py::get(model.metadata, "__tied_output_embedding__"); t && py::truthy(*t)) {
            const Json *pref = py::get(model.metadata, "__prefer_cpu_tied_output__");
            cpuTiedOutput = pref != nullptr && py::truthy(*pref);
            if (!cpuTiedOutput)
                placementModelSizeGb += inputRamGb;
        }
    }
    const double readLazyTableGb = model.readLazySizeGb();
    const double mappedModelRamGb = readLazyTableGb;
    const double mappedModelResidentGb =
        readLazyTableGb > 0
            ? std::min(readLazyTableGb, std::max(kReadLazyResidentMinGb, readLazyTableGb * kReadLazyResidentFraction))
            : 0.0;
    const bool isQwen4exp = modelArch == QLatin1String("qwen4exp");
    const long long qwen4expUbatch = qwen4expUbatchForTarget(perfTarget.name);

    // ---- 5.7.3: modeled --override-kv entries and --yarn-attn-factor
    const ExpertOverrideInfo expertOvInfo = modelExpertOverrideInfo(model);
    std::optional<long long> resolvedExpertUsed;
    if (a.forceExpertUsedCount && *a.forceExpertUsedCount > 0 && expertOvInfo.overridable)
        resolvedExpertUsed = std::max(expertOvInfo.min, std::min(expertOvInfo.max, *a.forceExpertUsedCount));
    const IndexerTopKInfo indexerOvInfo = modelIndexerTopKInfo(model);
    std::optional<long long> resolvedIndexerTopK;
    if (a.forceIndexerTopK && *a.forceIndexerTopK > 0 && indexerOvInfo.supported)
        resolvedIndexerTopK = alignIndexerTopK(*a.forceIndexerTopK, indexerOvInfo.kpool, indexerOvInfo.min);
    const double resolvedYarnAttnFactor = a.forceYarnAttnFactor ? normalizeYarnAttnFactor(*a.forceYarnAttnFactor) : -1.0;

    // ---- 5.8.0: unified KV pool for --parallel > 1.
    QString kvUnifiedMode = a.kvUnified.trimmed().toLower();
    if (kvUnifiedMode != QLatin1String("on") && kvUnifiedMode != QLatin1String("off"))
        kvUnifiedMode = QStringLiteral("auto");
    bool kvUnifiedEffective = false;
    {
        const long long rawKpool = metadataArchInt(model.metadata, modelArch, {QStringLiteral("attention.indexer.kpool")});
        const bool isSparseKpool = modelArch == QLatin1String("qwen4exp") || modelArch == QLatin1String("glm5-next")
                                   || modelArch == QLatin1String("glm5next")
                                   || (indexerOvInfo.supported && indexerOvInfo.kpool > 1) || rawKpool > 0;
        const bool isHyV4Flash = modelArch == QLatin1String("hy_v4_flash");
        const bool isMinimaxM3 = modelArch == QLatin1String("minimax-m3") || modelArch == QLatin1String("minimax_m3");
        if (nParallel <= 1) {
            kvUnifiedEffective = kvUnifiedMode == QLatin1String("on");
        } else if (kvUnifiedMode == QLatin1String("on")) {
            kvUnifiedEffective = true;
            if (isMinimaxM3)
                earlyCapNotes << QStringLiteral(
                    "MiniMax-M3 requires non-unified KV when --parallel > 1 (streams_ok = !kv_unified).");
        } else if (kvUnifiedMode == QLatin1String("off")) {
            kvUnifiedEffective = isHyV4Flash;
            if (isHyV4Flash)
                earlyCapNotes << QStringLiteral("llama.cpp forces --kv-unified on hy_v4_flash when --parallel > 1.");
            else if (isSparseKpool)
                earlyCapNotes << QStringLiteral("Disabling --kv-unified with --parallel > 1 disables fused K-pool KV "
                                                "reuse (auto_fkvr) on sparse-indexer architectures.");
        } else {
            kvUnifiedEffective = isSparseKpool || isHyV4Flash;
        }
    }
    const long long slotMultiplier = (nParallel > 1 && !kvUnifiedEffective) ? nParallel : 1;
    constexpr long long kMaxTotalCtx = 4194304;

    // ---- (0) MoE detection
    const long long expertCount = moeExpertCount(model);
    const bool isMoe = expertCount > 1;
    const double paramsB = extractParamsBillion(model.name);

    // ---- (0.2) Primary inference GPU selection (multi-GPU only)
    auto gpuScore = [&](const GpuInfo &g) { return double(gpuPriority(g, a.gpuPriorities)) * double(g.totalVramMb); };
    std::optional<int> forcedGpu;
    if (!a.forceGpu.isEmpty() && hasGpu && !system.gpus.isEmpty())
        forcedGpu = matchGpuByToken(a.forceGpu, system.gpus);
    std::optional<int> primaryGpu;
    double primaryFreeVramGb = freeVram;
    if (hasGpu && !system.gpus.isEmpty()) {
        if (forcedGpu) {
            primaryGpu = forcedGpu;
        } else if (system.gpus.size() > 1) {
            QList<int> ranked;
            for (int i = 0; i < system.gpus.size(); ++i)
                ranked << i;
            std::stable_sort(ranked.begin(), ranked.end(),
                             [&](int x, int y) { return gpuScore(system.gpus[x]) > gpuScore(system.gpus[y]); });
            primaryGpu = ranked.first();
            const double needGb = placementModelSizeGb;
            if (needGb > 0)
                for (int i : ranked)
                    if (double(system.gpus[i].freeVramMb) / 1024.0 >= needGb) {
                        primaryGpu = i;
                        break;
                    }
        } else {
            int best = 0;
            for (int i = 1; i < system.gpus.size(); ++i)
                if (gpuScore(system.gpus[i]) > gpuScore(system.gpus[best]))
                    best = i;
            primaryGpu = best;
        }
        if (system.gpus.size() > 1 && primaryGpu)
            primaryFreeVramGb = std::max(0.0, double(system.gpus[*primaryGpu].freeVramMb) / 1024.0);
    }
    if (forcedGpu)
        freeVram = primaryFreeVramGb;

    // ---- (0.1) KV per-token
    const auto [baseKMb, baseVMb] = resolveKvPerTokenPartsMb(model, paramsB);
    const double baseKvMb = baseKMb + baseVMb;

    const bool hasStateSnapshots = draftModel != nullptr || model.hasEmbeddedMtp();
    const long long resolvedDraftNMax = resolveDraftNMax(profile, draftModel, a.forceDraftNMax);
    const long long snapshotCount = hasStateSnapshots ? resolvedDraftNMax : 0;
    // rs_replay needs the runtime build; without it the snapshots stay counted like Python
    // without runtime caps.
    const double recurrentStateTotalGb = recurrentStateGbFromMetadata(
        model.metadata, nParallel, snapshotCount, recurrentStateReplay(modelArch, a.runtimeBuild));

    const long long nativeCtx = model.nativeContext();
    const long long nativeCtxTotal = nativeCtx > 0 ? std::min(kMaxTotalCtx, nativeCtx * slotMultiplier) : 0;
    const bool profileRopeScale = profile.ropeScaleEnabled;
    const long long profileRopeMax = profile.ropeScaleMaxCtx;
    const long long profileRopeMaxTotal =
        profileRopeMax > 0 ? std::min(kMaxTotalCtx, profileRopeMax * slotMultiplier) : profileRopeMax;
    const double profileRopeFactor = profile.ropeScaleFactor;
    long long ropeScaledCtx = 0;
    bool ropeScalingActive = false;

    long long profileMax = profile.maxContext;
    if (nativeCtx > 0)
        profileMax = std::min(profileMax, nativeCtx);
    const long long profileMaxTotal = profileMax > 0 ? std::min(kMaxTotalCtx, profileMax * slotMultiplier) : profileMax;
    long long targetCtxForPlacement = profileMaxTotal;
    if (userCtx) {
        const bool ropeExtPossible =
            a.forceRopeScale == std::optional<bool>(true)
            || ((model.supportsRopeScale() || profileRopeScale) && nativeCtx > 0 && nativeCtx < profileRopeMax
                && a.forceRopeScale != std::optional<bool>(false));
        const long long placementCtxCap = (ropeExtPossible && profileRopeMaxTotal > 0)
                                              ? profileRopeMaxTotal
                                              : (nativeCtxTotal > 0 ? nativeCtxTotal : profileMaxTotal);
        targetCtxForPlacement = placementCtxCap > 0 ? std::min(*userCtx, placementCtxCap) : *userCtx;
    }

    // ---- DiffusionGemma runner special case
    const bool isDiffusionGemma = profile.runner == QLatin1String("llama-diffusion-gemma-server");
    double runtimeVramOverheadGb = isDiffusionGemma ? kDiffusionGemmaRuntimeVramOverheadGb : 0.0;
    double runtimeRamOverheadGb = 0.0;
    if (const Json *r = py::get(model.metadata, "__host_runtime_reserve_gb__"))
        runtimeRamOverheadGb = py::toFloat(*r).value_or(0.0);

    bool flashAttn = profile.flashAttn ? *profile.flashAttn : true;
    if (a.forceFlashAttn)
        flashAttn = *a.forceFlashAttn;
    if (modelArch == QLatin1String("grok"))
        flashAttn = false;
    const QString kvCompatibilityReason = autoKvRequiresF16(model, flashAttn);
    const QString autoQuant = !kvCompatibilityReason.isEmpty() ? QStringLiteral("f16") : kDefaultKvCacheType;
    QString placementK = a.forceCacheK.isEmpty() ? autoQuant : a.forceCacheK;
    QString placementV = a.forceCacheV.isEmpty() ? autoQuant : a.forceCacheV;
    if (isDiffusionGemma) {
        placementK = placementV = QStringLiteral("f16");
    } else if (a.turboKv && kvCompatibilityReason.isEmpty()) {
        placementK = turboQuantFor(placementK);
        placementV = turboQuantFor(placementV);
    }
    const double placementKvPerTok = baseKMb * kvQuantFactor(placementK) + baseVMb * kvQuantFactor(placementV);
    const double placementKvScale = baseKvMb > 0 ? placementKvPerTok / baseKvMb : 1.0;

    // ---- (0.5) VRAM reserved for Vision + Draft models
    double visionVramGb = 0.0;
    double visionRamGb = 0.0;
    double draftVramGb = 0.0;
    if (model.mmproj) {
        double mmprojGb = 6.0;
        if (a.mmprojSizeGbOverride) {
            mmprojGb = *a.mmprojSizeGbOverride;
        } else {
            const QFileInfo fi(*model.mmproj);
            if (fi.exists())
                mmprojGb = double(fi.size()) / kGiB;
        }
        if (a.noMmprojOffload)
            visionRamGb = mmprojGb;
        else
            visionVramGb = mmprojGb;
    }
    if (draftModel)
        draftVramGb = draftModel->sizeGb();
    // LoRA adapters (5.7.9) live on the GPU next to the draft model, so every
    // budget below counts them with it; the config lists them separately.
    double loraVramGb = 0.0;
    for (const auto &lora : model.loraAdapters)
        if (const QFileInfo fi(lora.path); fi.exists())
            loraVramGb += double(fi.size()) / kGiB * 1.10;
    const double draftOnlyVramGb = draftVramGb;
    draftVramGb += loraVramGb;

    // ---- Host-memory prompt cache RAM reservation
    if (!decisionModelType(model).isEmpty() || singleBatchPromptTokens(model) > 0)
        promptCacheRamMib = 0;
    double promptCacheRamGb = 0.0;
    if (promptCacheRamMib > 0)
        promptCacheRamGb = double(promptCacheRamMib) / 1024.0;
    else if (promptCacheRamMib == -1)
        promptCacheRamGb = kPromptCacheUnlimitedReserveGb;

    long long qwen4expPlanCtx = 0;
    double qwenGpuPlanGb = 0.0;
    double qwenHostPlanGb = 0.0;
    if (isQwen4exp) {
        qwen4expPlanCtx = std::max<long long>(
            2048, std::min(targetCtxForPlacement, userCtx ? targetCtxForPlacement : perfTarget.moePlacementCtxTarget));
        const auto [qg, qh] = qwen4expComputeBuffersGb(qwen4expPlanCtx, qwen4expUbatch, nParallel);
        qwenGpuPlanGb = qg;
        qwenHostPlanGb = qh;
        runtimeVramOverheadGb += qg;
        runtimeRamOverheadGb = kQwen4expFixedHostRuntimeGb + qh;
    }

    const double effectiveFreeRamForWeights =
        std::max(0.0, system.freeRamGb - ramSafetyGb - mappedModelResidentGb - runtimeRamOverheadGb - visionRamGb
                          - promptCacheRamGb);
    const double sharedHostReserveGb =
        unifiedMemory ? visionRamGb + promptCacheRamGb + mappedModelResidentGb + runtimeRamOverheadGb : 0.0;
    double effectiveFreeVram = freeVram - visionVramGb - draftVramGb - runtimeVramOverheadGb - sharedHostReserveGb;
    if (effectiveFreeVram < 0)
        effectiveFreeVram = 0.0;
    double effectivePrimaryFreeVram =
        primaryFreeVramGb - visionVramGb - draftVramGb - runtimeVramOverheadGb - sharedHostReserveGb;
    if (effectivePrimaryFreeVram < 0)
        effectivePrimaryFreeVram = 0.0;

    const bool multiGpuCandidate = hasGpu && system.gpus.size() > 1 && !forcedGpu && primaryGpu.has_value();
    std::map<int, double> gpuUsableCaps;
    if (multiGpuCandidate)
        for (int i = 0; i < system.gpus.size(); ++i)
            gpuUsableCaps[i] = gpuUsableCapGb(system.gpus[i], i == *primaryGpu);
    bool hasMultipleGpus = false;
    if (multiGpuCandidate)
        for (int i = 0; i < system.gpus.size(); ++i)
            if (i != *primaryGpu && gpuUsableCaps[i] > 0)
                hasMultipleGpus = true;
    double combinedUsableVramGb = 0.0;
    double effectiveMoeVram = 0.0;
    if (hasMultipleGpus) {
        for (const auto &[i, cap] : gpuUsableCaps)
            combinedUsableVramGb += cap;
        effectiveMoeVram = combinedUsableVramGb - visionVramGb - draftVramGb - runtimeVramOverheadGb;
    } else {
        if (multiGpuCandidate && primaryGpu) {
            const double primaryPoolCap = gpuUsableCaps.count(*primaryGpu)
                                              ? gpuUsableCaps[*primaryGpu]
                                              : gpuUsableCapGb(system.gpus[*primaryGpu], true);
            freeVram = primaryPoolCap;
            effectiveFreeVram = std::max(0.0, primaryPoolCap - visionVramGb - draftVramGb - runtimeVramOverheadGb
                                                  - sharedHostReserveGb);
            effectivePrimaryFreeVram = effectiveFreeVram;
        }
        effectiveMoeVram = effectivePrimaryFreeVram;
    }
    if (effectiveMoeVram < 0)
        effectiveMoeVram = 0.0;

    // ---- (1) Model placement
    const bool disableMoePlacement = isDiffusionGemma || modelArch == QLatin1String("k2-horizon");
    const double stateVramReserveForPlacement = perfTarget.kvToRam ? 0.0 : recurrentStateTotalGb;
    const double densePlacementSafetyGb = unifiedMemory ? std::max(vramSafetyGb, ramSafetyGb) : vramSafetyGb;
    const double moePlacementSafetyGb =
        unifiedMemory ? std::max(perfTarget.moeVramSafetyGb, ramSafetyGb) : perfTarget.moeVramSafetyGb;
    std::optional<long long> nCpuMoe;
    long long ngl = 0;
    double modelVram = 0.0;
    double modelRam = 0.0;
    bool fullOff = false;
    const bool placementRope = forceRopeScale == std::optional<bool>(true)
                               || (profileRopeScale && nativeCtx > 0 && targetCtxForPlacement > nativeCtx);
    if (isMoe && hasGpu && nLayers > 0 && !disableMoePlacement) {
        // 5.8.0: a raised context places for that context, and the embedded MTP KV
        // (kept unquantized) joins the placement scale.
        const long long moeCtxTargetEff =
            userCtx ? std::max(perfTarget.moePlacementCtxTarget, targetCtxForPlacement) : perfTarget.moePlacementCtxTarget;
        const bool placeMtpActive = draftModel == nullptr && model.hasEmbeddedMtp() && !embeddedMtpDraftUnusable(model)
                                    && !isQwen4exp;
        const auto [placeMtpKMb, placeMtpVMb] = (placeMtpActive && userCtx)
                                                    ? embeddedMtpKvPartsMb(model, baseKMb, baseVMb)
                                                    : std::pair<double, double>{0.0, 0.0};
        double placeScaleEff = placementKvScale;
        if (placeMtpKMb + placeMtpVMb > 0.0 && baseKvMb > 0.0)
            placeScaleEff = (placementKvPerTok + placeMtpKMb * std::max(0.0, 1.0 - kvQuantFactor(placementK))
                             + placeMtpVMb * std::max(0.0, 1.0 - kvQuantFactor(placementV)))
                            / baseKvMb;
        MoeOffloadInput in;
        in.modelSizeGb = placementModelSizeGb;
        in.freeVramGb = effectiveMoeVram;
        in.freeRamGb = effectiveFreeRamForWeights;
        in.nLayers = nLayers;
        in.expertCount = expertCount;
        in.paramsBillion = paramsB;
        in.targetCtx = targetCtxForPlacement;
        in.baseKvPerTokenMb = baseKvMb;
        in.kvQuantScale = placeScaleEff;
        in.kvToRam = perfTarget.kvToRam;
        in.expertLayerGb = expertLayerGb;
        in.fixedCpuGb = inputRamGb;
        in.ramSafetyGb = ramSafetyGb;
        in.moeVramSafetyGb = moePlacementSafetyGb;
        in.moePlacementCtxTarget = moeCtxTargetEff;
        in.batchVramReserveGb = perfTarget.moeBatchVramReserveGb + stateVramReserveForPlacement;
        in.nParallel = nParallel;
        in.ropeScaling = placementRope;
        auto d = decideMoeOffload(in);
        ngl = d.ngl;
        nCpuMoe = d.nCpuMoe;
        modelVram = d.modelVramGb;
        modelRam = d.modelRamGb;
        fullOff = d.fullOffload;
        if (nCpuMoe && nLayers > 0 && *nCpuMoe >= nLayers && effectiveMoeVram > 4.0
            && perfTarget.moePlacementCtxTarget > 16384) {
            MoeOffloadInput in2 = in;
            in2.moePlacementCtxTarget = std::max<long long>(16384, perfTarget.moePlacementCtxTarget / 2);
            auto d2 = decideMoeOffload(in2);
            if (d2.nCpuMoe && *d2.nCpuMoe < *nCpuMoe) {
                ngl = d2.ngl;
                nCpuMoe = d2.nCpuMoe;
                modelVram = d2.modelVramGb;
                modelRam = d2.modelRamGb;
                fullOff = d2.fullOffload;
            }
        }
        // 5.8.0: a raised context above the Q8 range that pushed experts onto the CPU
        // tries denser Q4 KV on the GPU first (unless KV precision is pinned or F16).
        if (userCtx && targetCtxForPlacement > std::max<long long>(perfTarget.moePlacementCtxTarget, 131072) && nCpuMoe
            && *nCpuMoe > 0 && a.forceCacheK.isEmpty() && a.forceCacheV.isEmpty() && kvCompatibilityReason.isEmpty()
            && !isDiffusionGemma && !a.turboKv) {
            const double q4f = kvQuantFactor(kKvCapacityFallbackType);
            double q4Scale = q4f;
            if (placeMtpKMb + placeMtpVMb > 0.0 && baseKvMb > 0.0)
                q4Scale = (baseKvMb * q4f + (placeMtpKMb + placeMtpVMb) * std::max(0.0, 1.0 - q4f)) / baseKvMb;
            if (q4Scale < placeScaleEff) {
                MoeOffloadInput in4 = in;
                in4.kvQuantScale = q4Scale;
                try {
                    const auto d4 = decideMoeOffload(in4);
                    if (d4.fullOffload || (d4.nCpuMoe && *d4.nCpuMoe < *nCpuMoe)) {
                        ngl = d4.ngl;
                        nCpuMoe = d4.nCpuMoe;
                        modelVram = d4.modelVramGb;
                        modelRam = d4.modelRamGb;
                        fullOff = d4.fullOffload;
                    }
                } catch (const PlacementMemoryError &) {
                }
            }
        }
        if (ngl <= 0)
            nCpuMoe.reset();
        else if (nCpuMoe == std::optional<long long>(0))
            nCpuMoe.reset();
    } else {
        double desiredDenseKvReserveGb = stateVramReserveForPlacement;
        if (!perfTarget.kvToRam && perfTarget.denseKvReserveCtx > 0) {
            long long reserveCtx = perfTarget.denseKvReserveCtx;
            if (nativeCtx > 0)
                reserveCtx = std::min(reserveCtx, nativeCtx);
            desiredDenseKvReserveGb += double(reserveCtx) * placementKvPerTok / 1024.0;
        }
        const bool modelWeightsFitVram = placementModelSizeGb + kFullOffHeadroomGb + stateVramReserveForPlacement
                                         <= effectiveFreeVram - densePlacementSafetyGb;
        bool modelAndKvFitVram = placementModelSizeGb + kFullOffHeadroomGb + desiredDenseKvReserveGb
                                 <= effectiveFreeVram - densePlacementSafetyGb;
        if (hasMultipleGpus && modelWeightsFitVram)
            modelAndKvFitVram = true;
        const double denseKvReserveGb = modelAndKvFitVram ? 0.0 : desiredDenseKvReserveGb;
        const auto d = decideOffload(placementModelSizeGb, effectiveFreeVram, nLayers, hasGpu, densePlacementSafetyGb,
                                     denseKvReserveGb, effectiveFreeRamForWeights);
        ngl = d.ngl;
        modelVram = d.modelVramGb;
        modelRam = d.modelRamGb;
        fullOff = d.fullOffload;
    }

    // ---- (1.5) Expert overrides: force_ngl / force_n_cpu_moe
    if (a.forceNCpuMoe && isMoe && hasGpu && nLayers > 0 && !disableMoePlacement) {
        const long long newCpuMoe = std::max<long long>(0, std::min(nLayers, *a.forceNCpuMoe));
        const double sharedOverheadGb = placementModelSizeGb * 0.08;
        const double perLayerExpertGb = std::max(0.001, (placementModelSizeGb - sharedOverheadGb) / double(nLayers));
        const long long layersOnGpu = nLayers - newCpuMoe;
        modelVram = sharedOverheadGb + double(layersOnGpu) * perLayerExpertGb;
        modelRam = double(newCpuMoe) * perLayerExpertGb;
        if (expertLayerGb) {
            double s = 0;
            for (long long i = 0; i < newCpuMoe && i < expertLayerGb->size(); ++i)
                s += (*expertLayerGb)[i];
            modelRam = inputRamGb + s;
            modelVram = placementModelSizeGb - modelRam;
        }
        nCpuMoe = newCpuMoe > 0 ? std::optional<long long>(newCpuMoe) : std::nullopt;
        fullOff = newCpuMoe == 0;
        ngl = 999;
    }
    if (a.forceNgl && nLayers > 0 && !(isMoe && hasGpu && !disableMoePlacement)) {
        const long long newNgl = std::max<long long>(0, std::min(nLayers, *a.forceNgl));
        const double perLayerGb = placementModelSizeGb / double(nLayers);
        ngl = newNgl < nLayers ? newNgl : 999;
        if (newNgl >= nLayers) {
            modelVram = placementModelSizeGb;
            modelRam = 0.0;
            fullOff = true;
        } else {
            modelVram = double(newNgl) * perLayerGb;
            modelRam = double(nLayers - newNgl) * perLayerGb + placementModelSizeGb * 0.02;
            fullOff = false;
        }
    }
    if (cpuTiedOutput && ngl > 0) {
        ngl = nLayers;
        fullOff = false;
    }

    double recurrentStateVramGb = 0.0;
    double recurrentStateRamGb = 0.0;
    if (perfTarget.kvToRam || !hasGpu || ngl <= 0) {
        recurrentStateRamGb = recurrentStateTotalGb;
    } else if (fullOff || ngl == 999 || nLayers <= 0) {
        recurrentStateVramGb = recurrentStateTotalGb;
    } else {
        const double frac = std::min(1.0, std::max(0.0, double(ngl) / double(nLayers)));
        recurrentStateVramGb = recurrentStateTotalGb * frac;
        recurrentStateRamGb = recurrentStateTotalGb - recurrentStateVramGb;
    }

    // ---- (2) Remaining KV budget — include vision/draft/state in total
    double effectiveVramSafety = nCpuMoe ? perfTarget.moeVramSafetyGb : vramSafetyGb;
    if (unifiedMemory)
        effectiveVramSafety = std::max(effectiveVramSafety, ramSafetyGb);
    const double moeBatchVramReserveGb =
        (nCpuMoe && *nCpuMoe > 0 && ngl > 0) ? perfTarget.moeBatchVramReserveGb : 0.0;

    // ---- 5.8.2: Direct-I/O streaming for huge MoE models (b13022+). When the experts left on the
    // host exceed 1.2x the free RAM, a few static GPU expert layers only starve the dynamic cache:
    // keep every routed expert on the host and give the remaining VRAM to --moe-cache-mib.
    // qwen4exp keeps its own measured plan (consolidateExpertsForDeviceCache).
    long long moeStreamingMib = 0;
    const bool streamingCandidate =
        a.moeRuntime && a.moeRuntime->deviceCache && a.moeRuntime->buildNumber
        && *a.moeRuntime->buildNumber >= kMoeDirectIoMinBuild && isMoe && hasGpu && ngl > 0 && nLayers > 0
        && !disableMoePlacement && !unifiedMemory && !isQwen4exp && !a.forceNCpuMoe && !a.forceNgl && nCpuMoe
        && *nCpuMoe > 0 && modelRam > std::max(1.0, system.freeRamGb) * kMoeDirectIoRamFactor;
    if (streamingCandidate
        && storageEligibleForDiskMoe(a.moeRuntime->storage ? *a.moeRuntime->storage
                                                           : hardware::probeStorageForPath(model.path))) {
        double totalExpertGb = 0.0;
        double sharedGpuGb = 0.0;
        if (expertLayerGb) {
            for (double v : *expertLayerGb)
                totalExpertGb += v;
            sharedGpuGb = std::max(0.0, placementModelSizeGb - totalExpertGb - inputRamGb);
        } else {
            sharedGpuGb = placementModelSizeGb * (expertCount >= 128 ? 0.055 : 0.08);
            totalExpertGb = std::max(0.0, placementModelSizeGb - sharedGpuGb);
        }
        const QString backend = executionBackend(system, ngl);
        const bool vulkan = backend == QLatin1String("vulkan");
        const bool winAmdVulkan = (a.isWindowsOverride ? *a.isWindowsOverride : hostIsWindows()) && vulkan
                                  && std::any_of(system.gpus.begin(), system.gpus.end(), [](const GpuInfo &g) {
                                         return g.vendor.trimmed().toLower() == QLatin1String("amd");
                                     });
        QList<int> streamGpus;
        if (forcedGpu) {
            streamGpus << *forcedGpu;
        } else if (hasMultipleGpus) {
            for (int i = 0; i < system.gpus.size(); ++i)
                streamGpus << i;
        } else if (primaryGpu) {
            streamGpus << *primaryGpu;
        }
        const bool largeEmbd = metadataArchInt(model.metadata, model.architecture(), {QStringLiteral("embedding_length")}) >= 4096;
        const long long nativeOrProfile =
            nativeCtxTotal > 0 ? nativeCtxTotal : (profileMaxTotal > 0 ? profileMaxTotal : kMoeStreamingAutoCtx);
        const long long plannedCtx =
            userCtx ? *userCtx : std::min(kMoeStreamingAutoCtx, std::max<long long>(16384, nativeOrProfile));
        const double kvReserveGb =
            perfTarget.kvToRam ? 0.0 : std::max(1.0, double(plannedCtx) * placementKvPerTok / 1024.0 + 0.35);
        const double gpuSafetyGb = winAmdVulkan ? 1.75 : 1.0;
        // Compute buffers per GPU as measured upstream on b13435 (HIP -ub 4096, Vulkan -ub 2048 at 131k).
        const double primaryComputeGb = vulkan ? (largeEmbd ? 6.0 : 3.5) : (largeEmbd ? 5.8 : 3.2);
        const double peerComputeGb = vulkan ? (largeEmbd ? 3.5 : 2.2) : (largeEmbd ? 5.0 : 2.5);
        const double primaryExtrasGb = visionVramGb + draftVramGb + runtimeVramOverheadGb + recurrentStateVramGb;
        // llama.cpp splits the cache by --tensor-split: the GPU with the least room per share decides.
        QList<double> shares;
        double shareSum = 0.0;
        for (int gi : streamGpus) {
            double w = std::max(0.0, std::max(0.0, system.gpus[gi].freeVramGb()) - gpuSafetyGb);
            if (primaryGpu && gi == *primaryGpu)
                w = std::max(0.0, w - primaryExtrasGb);
            shares << std::max(0.1, w);
            shareSum += shares.last();
        }
        double capGb = streamGpus.isEmpty() ? 0.0 : std::numeric_limits<double>::infinity();
        for (int i = 0; i < streamGpus.size(); ++i) {
            const bool primary = primaryGpu && streamGpus[i] == *primaryGpu;
            const double share = shares[i] / shareSum;
            const double used = share * (sharedGpuGb + kvReserveGb) + (primary ? primaryComputeGb : peerComputeGb)
                                + gpuSafetyGb + (primary ? primaryExtrasGb : 0.0);
            double room = std::max(0.0, std::max(0.0, system.gpus[streamGpus[i]].freeVramGb()) - used);
            // Adrenalin's Vulkan driver refuses single buffers above 2 GiB; more than about 12.5 GiB of
            // cache per card needs one.
            if (winAmdVulkan)
                room = std::min(room, 11.5);
            capGb = std::min(capGb, room / share);
        }
        // The common pool keeps the weights, the reserves and 1 GiB of working KV free.
        const double poolGb = hasMultipleGpus && !forcedGpu ? combinedUsableVramGb : freeVram;
        const double poolRoomGb = poolGb - sharedGpuGb - visionVramGb - draftVramGb - runtimeVramOverheadGb
                                  - moeBatchVramReserveGb - recurrentStateVramGb - effectiveVramSafety
                                  - (perfTarget.kvToRam ? 0.0 : 1.0);
        const double targetGb = std::max(0.0, std::min({capGb, totalExpertGb, poolRoomGb}));
        const long long targetMib =
            ((long long)(targetGb * 1024.0) / kMoeCacheAlignMib) * kMoeCacheAlignMib;
        if (targetMib >= 2048) {
            moeStreamingMib = targetMib;
            nCpuMoe = nLayers;
            fullOff = false;
            ngl = 999;
            modelVram = sharedGpuGb;
            modelRam = std::max(0.0, placementModelSizeGb - sharedGpuGb);
            earlyCapNotes << QStringLiteral("Auto Direct-I/O MoE streaming: all %1 expert layers kept on host (%2 GB) with "
                                            "%3 MiB dynamic GPU MoE cache (avoids OS page-fault thrashing when experts "
                                            "exceed 1.2x free RAM).")
                                 .arg(nLayers)
                                 .arg(pyFixed(totalExpertGb, 1))
                                 .arg(targetMib);
            if (winAmdVulkan)
                earlyCapNotes << QStringLiteral("Windows AMD Vulkan caps single MoE cache buffers at 2 GiB "
                                                "(max_buffer_size) and cannot borrow compute buffers; GPU MoE cache is "
                                                "safely capped. Use ROCm/HIP for a larger cache (+compute-buffer "
                                                "borrowing) and higher speed.");
        }
    }
    const double moeStreamingVramGb = double(moeStreamingMib) / 1024.0;

    bool plannedSingleGpu = forcedGpu.has_value();
    double gpuBudgetFreeVram = freeVram;
    const double fixedGpuFootprint = modelVram + moeStreamingVramGb + visionVramGb + draftVramGb + runtimeVramOverheadGb
                                     + moeBatchVramReserveGb + recurrentStateVramGb;
    if (!plannedSingleGpu && hasMultipleGpus && primaryGpu) {
        gpuBudgetFreeVram = combinedUsableVramGb;
        const double primaryCap = gpuUsableCapGb(system.gpus[*primaryGpu], true);
        if (fixedGpuFootprint <= primaryCap) {
            const long long qualityTargetCtx = std::max<long long>(2048, targetCtxForPlacement);
            const bool qualityRopeScaling =
                forceRopeScale == std::optional<bool>(true) || profileRopeScale
                || (userCtx && nativeCtx > 0 && *userCtx > nativeCtx && (model.supportsRopeScale() || profileRopeScale));
            const double primaryRawKvBudget = std::max(0.0, primaryCap - effectiveVramSafety - fixedGpuFootprint);
            const double primaryUsableKvBudget =
                usableKvBudgetAfterHeadroom(primaryRawKvBudget, qualityTargetCtx, nParallel, qualityRopeScaling);
            const double defaultKvGb = double(qualityTargetCtx) * placementKvPerTok / 1024.0;
            if (defaultKvGb <= primaryUsableKvBudget * 0.98) {
                plannedSingleGpu = true;
                gpuBudgetFreeVram = primaryCap;
            }
        }
    }

    double freeVramAfter = std::max(0.0, gpuBudgetFreeVram - effectiveVramSafety - modelVram - moeStreamingVramGb - visionVramGb - draftVramGb
                                             - runtimeVramOverheadGb - moeBatchVramReserveGb - recurrentStateVramGb);
    double freeRamAfter = std::max(0.0, system.freeRamGb - ramSafetyGb - modelRam - mappedModelResidentGb - visionRamGb
                                            - promptCacheRamGb - runtimeRamOverheadGb - recurrentStateRamGb);
    if (unifiedMemory) {
        const double sharedAvailable = std::min(freeVram, std::max(0.0, system.freeRamGb));
        const double sharedRemaining =
            std::max(0.0, sharedAvailable - std::max(effectiveVramSafety, ramSafetyGb) - modelVram - modelRam
                              - mappedModelResidentGb - visionVramGb - visionRamGb - draftVramGb - runtimeVramOverheadGb
                              - runtimeRamOverheadGb - promptCacheRamGb - moeBatchVramReserveGb - recurrentStateVramGb
                              - recurrentStateRamGb);
        freeVramAfter = sharedRemaining;
        freeRamAfter = sharedRemaining;
    }

    bool noKvOffload = false;
    double kvBudgetGb = 0.0;
    if (isDiffusionGemma && hasGpu) {
        kvBudgetGb = freeVramAfter;
    } else if (perfTarget.kvToRam && hasGpu) {
        kvBudgetGb = std::min(freeRamAfter, perfTarget.kvRamCapGb);
        noKvOffload = true;
    } else if (unifiedMemory && hasGpu) {
        kvBudgetGb = std::min(freeVramAfter, freeRamAfter);
    } else if (isMoe && hasGpu && ngl > 0 && !disableMoePlacement) {
        if (hasMultipleGpus && !plannedSingleGpu)
            kvBudgetGb = std::max(0.0, combinedUsableVramGb - effectiveVramSafety - modelVram - moeStreamingVramGb - visionVramGb
                                           - draftVramGb - runtimeVramOverheadGb - moeBatchVramReserveGb
                                           - recurrentStateVramGb);
        else
            kvBudgetGb = freeVramAfter;
    } else if (fullOff) {
        kvBudgetGb = freeVramAfter;
    } else if (ngl > 0 && nLayers > 0) {
        const double gpuLayerFraction = double(ngl) / double(nLayers);
        const double ramCap = std::min(freeRamAfter, perfTarget.denseKvRamCapGb);
        if (gpuLayerFraction >= 0.99) {
            kvBudgetGb = freeVramAfter;
        } else if (gpuLayerFraction <= 0.0) {
            kvBudgetGb = ramCap;
        } else {
            const double cpuLayerFraction = 1.0 - gpuLayerFraction;
            kvBudgetGb = std::max(0.0, std::min(freeVramAfter / gpuLayerFraction, ramCap / cpuLayerFraction));
        }
    } else {
        kvBudgetGb = freeRamAfter;
    }

    // ---- (2.5) RoPE-Scaling (YaRN) auto-detection
    ropeScaledCtx = 0;
    ropeScalingActive = false;
    if ((model.supportsRopeScale() || profileRopeScale) && nativeCtx > 0 && nativeCtx < profileRopeMax) {
        const double kvPerTokMin = baseKvMb * kvQuantFactor(kKvCapacityFallbackType);
        long long ropeTargetCtx = 0;
        if (profileRopeScale)
            ropeTargetCtx = userCtx ? *userCtx : profileRopeMaxTotal;
        else if (userCtx && *userCtx > nativeCtxTotal)
            ropeTargetCtx = *userCtx;
        if (ropeTargetCtx > nativeCtxTotal) {
            // 5.8.0: -c is the total pool across the slots; kvHeadroomReserve keeps the per-slot guard.
            const long long budgetCtx = kvPerTokMin > 0 ? (long long)((kvBudgetGb * 1024) / kvPerTokMin) : 0;
            if (budgetCtx > nativeCtxTotal) {
                ropeScaledCtx = std::min({budgetCtx, ropeTargetCtx, profileRopeMaxTotal});
                ropeScalingActive = true;
            }
        }
    }
    if (forceRopeScale == std::optional<bool>(true)) {
        ropeScaledCtx = std::min(userCtx ? *userCtx : profileRopeMaxTotal, profileRopeMaxTotal);
        ropeScalingActive = true;
    } else if (forceRopeScale == std::optional<bool>(false)) {
        ropeScaledCtx = 0;
        ropeScalingActive = false;
    }

    // ---- (2.6) Compute-buffer reserve (long-context / YaRN OOM guard)
    const long long reserveTargetCtx = userCtx ? *userCtx : (ropeScalingActive ? ropeScaledCtx : profileMaxTotal);
    // 5.8.0: split slots each keep a sliding-window KV beyond the first 0.35 GiB/slot.
    if (nParallel > 1 && !noKvOffload && !isQwen4exp) {
        const double swaEstGb = swaKvCacheGbFromMetadata(model.metadata, placementK, placementV, nParallel, 512);
        const double extraSwaGb = std::max(0.0, swaEstGb - 0.35 * double(nParallel));
        if (extraSwaGb > 0)
            kvBudgetGb = std::max(0.0, kvBudgetGb - extraSwaGb);
    }
    const double rawKvBudgetGb = kvBudgetGb;
    kvBudgetGb = usableKvBudgetAfterHeadroom(kvBudgetGb, reserveTargetCtx, nParallel, ropeScalingActive);

    // ---- (3) Context + KV quant
    long long modelCtxLimit = ropeScaledCtx > 0 ? ropeScaledCtx : nativeCtxTotal;
    if (modelCtxLimit <= 0)
        modelCtxLimit = profileMaxTotal;
    if (isDiffusionGemma && !userCtx)
        modelCtxLimit = std::min(modelCtxLimit, profileMax);
    if ((!decisionModelType(model).isEmpty() || singleBatchPromptTokens(model)) && !userCtx)
        modelCtxLimit = std::min(modelCtxLimit, profileMaxTotal);
    // 5.8.9: validated window of the profile (e.g. Edama Petit: 262,144 in the GGUF, 65,536 validated).
    if (profile.capAutoContext && !userCtx && profileMaxTotal > 0)
        modelCtxLimit = std::min(modelCtxLimit, profileMaxTotal);
    // 5.8.2: streaming pairs a large device cache with large prefill batches; the Auto context stays
    // at 131k per slot so ctx x ubatch is bounded. A manual context may go higher (see 4b).
    if (moeStreamingMib > 0 && !userCtx)
        modelCtxLimit = std::min(modelCtxLimit,
                                 kMoeStreamingAutoCtx * (kvUnifiedEffective ? 1 : std::max<long long>(1, nParallel)));
    long long targetCtx = userCtx ? *userCtx : modelCtxLimit;

    const QString primaryVendor =
        (primaryGpu ? system.gpus[*primaryGpu].vendor : system.primaryVendor()).toLower();
    const bool autoAsymmetricKv = primaryVendor != QLatin1String("nvidia");

    QString kvQuantStrategy = QStringLiteral("symmetric");
    QString cacheK, cacheV;
    const bool pinK = !a.forceCacheK.isEmpty();
    const bool pinV = !a.forceCacheV.isEmpty();
    if (isDiffusionGemma) {
        cacheK = cacheV = QStringLiteral("f16");
        kvQuantStrategy = QStringLiteral("symmetric");
    } else if (pinK && pinV) {
        cacheK = a.forceCacheK;
        cacheV = a.forceCacheV;
        if (a.turboKv) {
            cacheK = turboQuantFor(cacheK);
            cacheV = turboQuantFor(cacheV);
            kvQuantStrategy = QStringLiteral("manual+turbo");
        } else {
            kvQuantStrategy = QStringLiteral("manual");
        }
    } else {
        if (!kvCompatibilityReason.isEmpty()) {
            cacheK = cacheV = QStringLiteral("f16");
            kvQuantStrategy = QStringLiteral("compatibility-f16");
        } else {
            KvQuantPickInput pick;
            pick.profileRecommended = profile.recommendedKvQuant;
            pick.targetCtx = targetCtx;
            pick.baseKvPerTokenMb = baseKvMb;
            pick.kvBudgetGb = kvBudgetGb;
            pick.modelMaxCtx = modelCtxLimit;
            pick.turbo = a.turboKv;
            pick.asymmetric = autoAsymmetricKv;
            pick.baseKPerTokenMb = baseKMb;
            pick.baseVPerTokenMb = baseVMb;
            pick.forceCacheK = a.forceCacheK;
            pick.forceCacheV = a.forceCacheV;
            std::tie(cacheK, cacheV) = pickKvQuant(pick);
        }
        if (pinK)
            cacheK = a.turboKv ? turboQuantFor(a.forceCacheK) : a.forceCacheK;
        if (pinV)
            cacheV = a.turboKv ? turboQuantFor(a.forceCacheV) : a.forceCacheV;
        if (cacheK != cacheV)
            kvQuantStrategy = QStringLiteral("asymmetric");
        if (a.turboKv && kvCompatibilityReason.isEmpty())
            kvQuantStrategy = kvQuantStrategy != QLatin1String("symmetric") ? kvQuantStrategy + QStringLiteral("+turbo")
                                                                            : QStringLiteral("turbo");
    }

    // 5.7.2: embedded draft-mtp allocates its NextN KV (and QSA indexer) cache
    // in F16 even with quantized -ctk/-ctv. qwen4exp is excluded: the native
    // port keeps its own measured Qwen4 planning unchanged.
    const bool embeddedMtpActive =
        draftModel == nullptr && model.hasEmbeddedMtp() && !embeddedMtpDraftUnusable(model) && !isQwen4exp;
    const auto [mtpKMb, mtpVMb] =
        embeddedMtpActive ? embeddedMtpKvPartsMb(model, baseKMb, baseVMb) : std::pair<double, double>{0.0, 0.0};
    const double fK = kvQuantFactor(cacheK);
    const double fV = kvQuantFactor(cacheV);
    double actualKPerTokMb = baseKMb * fK + mtpKMb * std::max(0.0, 1.0 - fK);
    const double actualVPerTokMb = baseVMb * fV + mtpVMb * std::max(0.0, 1.0 - fV);
    const double actualPerTokMb = actualKPerTokMb + actualVPerTokMb;
    long long maxFitCtx = 0;
    std::optional<long long> pinClampedToBudget;
    // 5.8.1: solve the largest context that fits monotonically; the headroom grows
    // with the context, so evaluating it at an unreachable pin used to shrink the fit.
    if (actualPerTokMb > 0) {
        if (isQwen4exp && userCtx) {
            // Re-fold the qwen4exp plan (sized at the pin) into the raw pool and solve
            // with the true per-token QSA + KV cost, so a high pin is not penalised twice.
            const auto [qGpuPerCtxGb, qHostPerCtxGb] = qwen4expComputeBuffersPerCtxGb(qwen4expUbatch, nParallel);
            const double qfitRawGb =
                rawKvBudgetGb
                + (unifiedMemory ? qwenGpuPlanGb + qwenHostPlanGb : (noKvOffload ? 0.0 : qwenGpuPlanGb));
            const double qfitPerTokMb =
                actualPerTokMb
                + (unifiedMemory ? (qGpuPerCtxGb + qHostPerCtxGb) * 1024.0
                                 : (noKvOffload ? qHostPerCtxGb * 1024.0 : qGpuPerCtxGb * 1024.0));
            maxFitCtx = solveMaxFitCtxWithHeadroom(qfitRawGb, qfitPerTokMb, nParallel, ropeScalingActive);
        } else {
            maxFitCtx = solveMaxFitCtxWithHeadroom(rawKvBudgetGb, actualPerTokMb, nParallel, ropeScalingActive);
        }
    } else {
        maxFitCtx = profileMaxTotal;
    }
    // Split slots align to GGML_PAD(c / N, 256) per slot.
    const long long alignStep = (nParallel > 1 && !kvUnifiedEffective) ? 256 * nParallel : 0;
    const long long ctxFloor = alignStep > 0 ? std::max<long long>(2048, alignStep) : 2048;
    if (actualPerTokMb > 0 && maxFitCtx < ctxFloor)
        throw PlacementMemoryError(
            ("Insufficient KV/compute memory for the minimum " + pyThousands(ctxFloor)
             + "-token context (estimated capacity: "
             + pyThousands(maxFitCtx)
             + " tokens). Disable vision/drafting or the host prompt cache, free memory, or use a smaller model; "
               "low_vram requires spare system RAM.")
                .toStdString());
    long long ctx = 0;
    if (userCtx) {
        ctx = *userCtx;
        if (modelCtxLimit > 0 && ctx > modelCtxLimit)
            ctx = modelCtxLimit;
        if (actualPerTokMb > 0 && ctx > maxFitCtx) {
            pinClampedToBudget = ctx;
            ctx = maxFitCtx;
            if (alignStep > 0)
                ctx = std::max(ctxFloor, (ctx / alignStep) * alignStep);
        }
    } else {
        ctx = modelCtxLimit > 0 ? std::min(maxFitCtx, modelCtxLimit) : std::min(maxFitCtx, profileMaxTotal * 3);
    }
    if (!userCtx) {
        long long effectiveMin = 32768;
        if (modelCtxLimit > 0 && modelCtxLimit < effectiveMin)
            effectiveMin = (modelCtxLimit / 1024) * 1024;
        if (actualPerTokMb > 0 && maxFitCtx < effectiveMin)
            effectiveMin = std::max<long long>(ctxFloor, (maxFitCtx / 1024) * 1024);
        ctx = std::max(effectiveMin, pyFloorDiv(ctx, 1024) * 1024);
        if (alignStep > 0)
            ctx = std::max(ctxFloor, (ctx / alignStep) * alignStep);
    } else {
        ctx = std::max<long long>(ctxFloor, ctx);
    }

    // qwen4exp final two-pool ceiling
    double actualPerTok = actualPerTokMb;
    if (isQwen4exp) {
        const double baseRuntimeVramGb = isDiffusionGemma ? kDiffusionGemmaRuntimeVramOverheadGb : 0.0;
        const double kvPerCtxGb = actualPerTok / 1024.0;
        const auto [qwenGpuPerCtxGb, qwenHostPerCtxGb] = qwen4expComputeBuffersPerCtxGb(qwen4expUbatch, nParallel);
        const auto [qwenGpuBaseGbPlain, qwenHostBaseGb] = qwen4expComputeBuffersBaseGb();
        // 5.7.3: a raised indexer.top_k costs extra HIP scratch on every active GPU.
        // The ceiling reserves the full amount (context >= top_k); the final
        // estimate below uses the context that was actually chosen.
        QList<int> qwenActiveGpus;
        if (hasMultipleGpus) {
            for (const auto &[gi, cap] : gpuUsableCaps)
                if (cap > 0)
                    qwenActiveGpus << gi;
        } else if (primaryGpu) {
            qwenActiveGpus << *primaryGpu;
        }
        const int qwenGpuCount = std::max(1, int(qwenActiveGpus.size()));
        const bool qwenIsHip = !qwenActiveGpus.isEmpty()
                               && std::all_of(qwenActiveGpus.begin(), qwenActiveGpus.end(), [&](int gi) {
                                      const QString b = system.gpus[gi].runtimeBackend.value_or(QString()).trimmed().toLower();
                                      return b == QLatin1String("hip") || b == QLatin1String("rocm");
                                  });
        const long long qwenIndexerTopK = resolvedIndexerTopK.value_or(0);
        const long long qwenIndexerDefault = indexerOvInfo.defaultTopK > 0 ? indexerOvInfo.defaultTopK : 2048;
        auto qwenIndexerExtra = [&](long long atCtx) {
            return qwen4expIndexerExtraGb(atCtx, qwen4expUbatch, nParallel, qwenIndexerTopK, qwenIndexerDefault,
                                          qwenGpuCount, qwenIsHip);
        };
        const double qwenGpuBaseGb =
            qwenGpuBaseGbPlain + qwenIndexerExtra(std::max<long long>(qwenIndexerTopK, qwenIndexerDefault));
        long long qwenPhysicalMaxCtx = 0;
        double sharedFixedGb = 0, sharedCapGb = 0, gpuFixedGb = 0, hostFixedGb = 0;
        if (unifiedMemory) {
            sharedFixedGb = modelVram + modelRam + mappedModelResidentGb + visionVramGb + visionRamGb + draftVramGb
                            + baseRuntimeVramGb + qwenGpuBaseGb + qwenHostBaseGb + kQwen4expFixedHostRuntimeGb + promptCacheRamGb
                            + moeBatchVramReserveGb
                            + recurrentStateTotalGb + std::max(effectiveVramSafety, ramSafetyGb);
            const double sharedDynamic = qwenGpuPerCtxGb + qwenHostPerCtxGb + kvPerCtxGb;
            sharedCapGb = std::min(freeVram, std::max(0.0, system.freeRamGb));
            qwenPhysicalMaxCtx = (long long)(std::max(0.0, sharedCapGb - sharedFixedGb) / std::max(sharedDynamic, 1e-12));
        } else {
            gpuFixedGb = modelVram + visionVramGb + draftVramGb + baseRuntimeVramGb + qwenGpuBaseGb + moeBatchVramReserveGb
                         + recurrentStateVramGb + effectiveVramSafety;
            hostFixedGb = modelRam + mappedModelResidentGb + visionRamGb + promptCacheRamGb + recurrentStateRamGb
                          + kQwen4expFixedHostRuntimeGb + qwenHostBaseGb + ramSafetyGb;
            const double gpuDynamic = qwenGpuPerCtxGb + (noKvOffload ? 0.0 : kvPerCtxGb);
            const double hostDynamic = qwenHostPerCtxGb + (noKvOffload ? kvPerCtxGb : 0.0);
            const long long gpuMax = (long long)(std::max(0.0, gpuBudgetFreeVram - gpuFixedGb) / std::max(gpuDynamic, 1e-12));
            const long long hostMax = (long long)(std::max(0.0, system.freeRamGb - hostFixedGb) / std::max(hostDynamic, 1e-12));
            qwenPhysicalMaxCtx = std::min(gpuMax, hostMax);
        }
        if (qwenPhysicalMaxCtx < ctxFloor)
            throw PlacementMemoryError(("qwen4exp fixed model/runtime reservations leave insufficient RAM or VRAM for the "
                                        "minimum " + pyThousands(ctxFloor) + "-token context")
                                           .toStdString());
        if (ctx > qwenPhysicalMaxCtx) {
            if (userCtx && !pinClampedToBudget)
                pinClampedToBudget = ctx;
            ctx = qwenPhysicalMaxCtx;
            if (alignStep > 0)
                ctx = std::max(ctxFloor, (ctx / alignStep) * alignStep);
        }
        const auto [qGpuActual, qHostActual] = qwen4expComputeBuffersGb(ctx, qwen4expUbatch, nParallel);
        runtimeVramOverheadGb = baseRuntimeVramGb + qGpuActual + qwenIndexerExtra(ctx);
        runtimeRamOverheadGb = kQwen4expFixedHostRuntimeGb + qHostActual;
        if (!a.turboKv && kvCompatibilityReason.isEmpty() && !pinK && !pinV && cacheK == cacheV
            && cacheK == kKvCapacityFallbackType) {
            KvQuantPickInput pick;
            pick.profileRecommended = profile.recommendedKvQuant;
            pick.targetCtx = ctx;
            pick.baseKvPerTokenMb = baseKvMb;
            pick.kvBudgetGb = kvBudgetGb;
            pick.modelMaxCtx = modelCtxLimit;
            pick.baseKPerTokenMb = baseKMb;
            pick.baseVPerTokenMb = baseVMb;
            const auto candidate = pickKvQuant(pick);
            const double candidatePerTok = baseKvMb * kvQuantFactor(candidate.first);
            const double candidateGb = double(ctx) * candidatePerTok / 1024.0;
            bool fits = false;
            if (unifiedMemory)
                fits = sharedFixedGb + qGpuActual + qHostActual + candidateGb <= sharedCapGb;
            else
                fits = gpuFixedGb + qGpuActual + (noKvOffload ? 0.0 : candidateGb) <= gpuBudgetFreeVram
                       && hostFixedGb + qHostActual + (noKvOffload ? candidateGb : 0.0) <= system.freeRamGb;
            if (fits) {
                cacheK = candidate.first;
                cacheV = candidate.second;
                actualPerTok = candidatePerTok;
                actualKPerTokMb = baseKMb * kvQuantFactor(candidate.first);
            }
        }
    }

    // 5.8.0: -c is the total KV pool shared by (or split across) the slots.
    const double estimatedKvGb = (double(ctx) * actualPerTok) / 1024;
    const double embeddedMtpKvGb =
        (embeddedMtpActive && !noKvOffload) ? double(ctx) * (mtpKMb + mtpVMb) / 1024.0 : 0.0;

    // ---- (3b) VRAM Overcommit Warning
    std::optional<QString> warning;
    auto appendWarning = [&](const QString &detail) {
        warning = warning ? *warning + QLatin1Char(' ') + detail : detail;
    };
    auto f1 = [](double v) { return pyFixed(v, 1); };
    if (pinClampedToBudget)
        warning = QStringLiteral("Requested context %1 exceeds the safe KV/compute-memory budget; clamped to %2 to avoid "
                                 "VRAM/RAM OOM.")
                      .arg(pyThousands(*pinClampedToBudget), pyThousands(ctx));
    if (kvQuantStrategy == QLatin1String("compatibility-f16")) {
        appendWarning(QStringLiteral("F16 KV compatibility fallback: %1.").arg(kvCompatibilityReason));
    } else if (cacheK == cacheV && cacheK == kKvCapacityFallbackType && !pinK && !pinV && !a.turboKv) {
        kvQuantStrategy = QStringLiteral("capacity-q4");
        appendWarning(QStringLiteral("Q8 KV cannot hold the target in the available memory; using Q4. For "
                                     "long-context/tool-calling quality, reduce context or pin Q8."));
    }
    if (unifiedMemory) {
        const double sharedTotal = modelVram + modelRam + mappedModelResidentGb + estimatedKvGb + recurrentStateTotalGb
                                   + visionVramGb + visionRamGb + draftVramGb + runtimeVramOverheadGb
                                   + runtimeRamOverheadGb + promptCacheRamGb + moeBatchVramReserveGb
                                   + std::max(effectiveVramSafety, ramSafetyGb);
        const double sharedFree = std::min(freeVram, std::max(0.0, system.freeRamGb));
        if (sharedTotal > sharedFree * 0.98)
            appendWarning(QStringLiteral("Unified-memory budget tight: resident model %1 GB + KV %2 GB + overhead/reserves "
                                         "%3 GB ≈ %4 GB of %5 GB available.")
                              .arg(f1(modelVram + modelRam + mappedModelResidentGb), f1(estimatedKvGb),
                                   f1(sharedTotal - modelVram - modelRam - mappedModelResidentGb - estimatedKvGb),
                                   f1(sharedTotal), f1(sharedFree)));
    } else if (nCpuMoe || fullOff) {
        const double vramKvComponent = noKvOffload ? 0.0 : estimatedKvGb;
        const double gpuTotal = modelVram + moeStreamingVramGb + vramKvComponent + runtimeVramOverheadGb + moeBatchVramReserveGb
                                + recurrentStateVramGb + effectiveVramSafety;
        if (gpuTotal > gpuBudgetFreeVram * 0.98)
            appendWarning(QStringLiteral("VRAM budget tight: model %1 GB + KV %2 GB + runtime/batch %3 GB + recurrent "
                                         "state %4 GB + safety %5 GB ≈ %6 GB of %7 GB free.")
                              .arg(f1(modelVram), f1(vramKvComponent), f1(runtimeVramOverheadGb + moeStreamingVramGb + moeBatchVramReserveGb),
                                   f1(recurrentStateVramGb), f1(effectiveVramSafety), f1(gpuTotal), f1(gpuBudgetFreeVram)));
    }
    if (!unifiedMemory) {
        const double hostTotal = modelRam + mappedModelResidentGb + visionRamGb + promptCacheRamGb + runtimeRamOverheadGb
                                 + recurrentStateRamGb + (noKvOffload ? estimatedKvGb : 0.0) + ramSafetyGb;
        if (hostTotal > system.freeRamGb * 0.98 && moeStreamingMib > 0)
            appendWarning(QStringLiteral("Direct-I/O MoE streaming: host experts (%1 GB) exceed %2 GB free RAM and stream on "
                                         "demand from storage via 8-thread unbuffered Direct I/O (~64 MiB pinned host "
                                         "ring/GPU) into the %3 MiB GPU MoE cache.")
                              .arg(f1(modelRam), f1(system.freeRamGb))
                              .arg(moeStreamingMib));
        else if (hostTotal > system.freeRamGb * 0.98)
            appendWarning(QStringLiteral("RAM budget tight: CPU weights %1 GB + lazy-map resident budget %2 GB + "
                                         "runtime/cache/state %3 GB + safety %4 GB ≈ %5 GB of %6 GB free.")
                              .arg(f1(modelRam), f1(mappedModelResidentGb),
                                   f1(hostTotal - modelRam - mappedModelResidentGb - ramSafetyGb), f1(ramSafetyGb),
                                   f1(hostTotal), f1(system.freeRamGb)));
        const double fullLazyPressureGb = hostTotal - mappedModelResidentGb + mappedModelRamGb;
        if (mappedModelRamGb > mappedModelResidentGb + 0.05 && fullLazyPressureGb > system.freeRamGb * 0.98)
            appendWarning(QStringLiteral("Lazy tensor map is %1 GB file-backed (%2 GB active-row budget); Windows/OS may "
                                         "reclaim or page cold rows under current RAM pressure.")
                              .arg(f1(mappedModelRamGb), f1(mappedModelResidentGb)));
    }

    // ---- (4) Threads
    const long long physical = system.cpuCoresPhysical;
    const long long logical = system.cpuCoresLogical;
    const long long optimalThreads = logical > 8 ? logical / 2 : logical;
    long long threads = 0, batchThreads = 0;
    if (fullOff) {
        threads = std::min<long long>(optimalThreads, 16);
        batchThreads = std::min<long long>(physical, 16);
    } else if (nCpuMoe && *nCpuMoe > 0) {
        threads = std::min<long long>(optimalThreads, 24);
        batchThreads = std::min<long long>(logical, 32);
    } else if (ngl > 0) {
        threads = std::min<long long>(optimalThreads, 20);
        batchThreads = std::min<long long>(logical, 32);
    } else {
        threads = std::min<long long>(optimalThreads, 32);
        batchThreads = std::min<long long>(logical, 64);
    }

    // ---- (4b) Batch / ubatch sizing
    long long batch = 0, ubatch = 0;
    if (singleBatchPromptTokens(model) > 0) {
        batch = ubatch = std::max<long long>(512, std::min<long long>(ctx, singleBatchPromptTokens(model)));
    } else if (isQwen4exp) {
        batch = 2048;
        ubatch = qwen4expUbatch;
    } else if (nCpuMoe && *nCpuMoe > 0) {
        batch = perfTarget.moeHybridBatch;
        ubatch = perfTarget.moeHybridUbatch;
        if (model.hasEmbeddedMtp() && ubatch > 512) {
            ubatch = 512;
        } else if (moeStreamingMib > 0) {
            // 5.8.2: CUDA/HIP lend prefill compute buffers to the cache during decode, the others do
            // not (ubatch <= 2048). Above 131k context the ubatch halves so ctx x ubatch stays bounded.
            const QString backend = executionBackend(system, ngl);
            const bool canBorrow = backend == QLatin1String("cuda") || backend == QLatin1String("hip");
            const long long maxUbatch = canBorrow ? 4096 : 2048;
            if (!canBorrow)
                ubatch = std::min(ubatch, maxUbatch);
            while (ubatch > 512 && ctx * ubatch > kMoeStreamingAutoCtx * maxUbatch)
                ubatch /= 2;
            batch = std::max(ubatch, std::min(batch, maxUbatch));
        }
    } else if (placementModelSizeGb > 30 || ctx > 32768 || placementModelSizeGb > 10) {
        batch = ubatch = 1024;
    } else {
        batch = 2048;
        ubatch = 512;
    }
    // 5.8.9: these causal decision types read per-token embeddings; llama-server would cut
    // n_batch down to n_ubatch with a warning.
    if (const QString decision = decisionModelType(model);
        (decision == QLatin1String("kev") || decision == QLatin1String("minicpm-ocr-jev")) && batch > ubatch)
        ubatch = batch;
    const long long visionUbatch =
        a.visionTokenBudgetOverride ? *a.visionTokenBudgetOverride : noncausalVisionTokenBudget(model.mmproj);
    if (visionUbatch > ubatch && !isQwen4exp) {
        ubatch = visionUbatch;
        batch = std::max(batch, ubatch);
    }
    Q_UNUSED(qwen4expPlanCtx);

    // ---- (4c) mlock + no_mmap
    const double ramResidentGb = modelRam;
    const bool isWindows = a.isWindowsOverride ? *a.isWindowsOverride : hostIsWindows();
    const bool isAdmin = a.isAdminOverride ? *a.isAdminOverride : hostIsAdmin(isWindows);
    const double vramResidentGb = modelVram;
    const bool hasEnoughVram = system.totalVramGb() > 8;
    bool mlock = false;
    if (a.forceMlock) {
        const bool cpuLockFits = !hasGpu && modelRam > 0
                                 && modelRam + estimatedKvGb + mappedModelResidentGb + recurrentStateTotalGb
                                            + runtimeRamOverheadGb + visionRamGb + promptCacheRamGb + ramSafetyGb
                                        < system.freeRamGb;
        mlock = (hasEnoughVram || vramResidentGb > 0 || cpuLockFits) && ((isWindows && isAdmin) || !isWindows);
    } else if (fullOff) {
        mlock = hasEnoughVram && vramResidentGb > 0 && vramResidentGb < (system.freeVramGb() - 2)
                && (!isWindows || isAdmin);
    } else {
        mlock = system.totalRamGb > 32 && ramResidentGb > 0 && ramResidentGb < (system.freeRamGb - 8)
                && (!isWindows || isAdmin);
    }
    if (mlock && readLazyTableGb > 0 && !a.forceMlock)
        mlock = false;
    if (mlock && mlockUnsafeWithGpu(system, a.forceMlock, QString()))
        mlock = false;
    if (mlock && !isWindows && !isAdmin) {
        const std::optional<double> limit = a.memlockLimitGbOverride ? *a.memlockLimitGbOverride : memlockLimitGb();
        const double modelTotalGb = ramResidentGb + vramResidentGb;
        if (limit && *limit < modelTotalGb + 0.25)
            mlock = false;
    }
    const bool noMmap = mlock;

    // ---- (4d) Multi-GPU placement & device visibility.
    std::optional<QString> tensorSplit;
    std::optional<long long> mainGpu;
    std::optional<QString> deviceOrder;
    bool deviceOrderKeepsOriginalNames = false;
    std::optional<QString> mmprojDevice;
    std::optional<QString> draftDevice;
    TunedConfig cfg; // env_overrides collected here (insertion ordered)

    if (hasGpu && system.gpus.size() > 1 && primaryGpu) {
        const int primaryPos = *primaryGpu;
        const int nGpus = int(system.gpus.size());
        bool hipKnown = true;
        for (const auto &g : system.gpus)
            if (!g.hipIndex)
                hipKnown = false;
        const bool isMoeCfg = isMoe && hasGpu && ngl > 0 && !disableMoePlacement;
        const double primaryCap = gpuUsableCapGb(system.gpus[primaryPos], true);

        double gpuKvFootprintGb = (noKvOffload || ngl <= 0) ? 0.0 : estimatedKvGb;
        if (!fullOff && !isMoeCfg && 0 < ngl && ngl < nLayers)
            gpuKvFootprintGb *= double(ngl) / double(nLayers);
        const double fixedPrimaryFootprintGb = modelVram + moeStreamingVramGb + visionVramGb + draftVramGb + runtimeVramOverheadGb
                                               + moeBatchVramReserveGb + recurrentStateVramGb;
        const double modelFootprintGb = fixedPrimaryFootprintGb + gpuKvFootprintGb;
        const double primaryRawKvBudget = std::max(0.0, primaryCap - effectiveVramSafety - fixedPrimaryFootprintGb);
        const double primaryUsableKvBudget =
            usableKvBudgetAfterHeadroom(primaryRawKvBudget, ctx, nParallel, ropeScalingActive);
        const bool fixedFootprintFitsPrimary = fixedPrimaryFootprintGb + effectiveVramSafety <= primaryCap;
        const bool selectedCacheFitsPrimary =
            fixedFootprintFitsPrimary && gpuKvFootprintGb <= primaryUsableKvBudget * 0.98;
        const bool pinToPrimary = forcedGpu.has_value() || !hasMultipleGpus
                                  || (selectedCacheFitsPrimary && moeStreamingMib == 0);

        auto oneHot = [&](int hotPos) {
            QStringList parts;
            for (int i = 0; i < nGpus; ++i)
                parts << (i == hotPos ? QStringLiteral("1.000") : QStringLiteral("0.000"));
            return parts.join(QLatin1Char(','));
        };

        if (pinToPrimary) {
            if (hipKnown) {
                const int primaryIndex = *system.gpus[primaryPos].hipIndex;
                const auto [selectors, remapped] = visibilityEnvForGpus({system.gpus[primaryPos]}, {primaryIndex});
                for (const auto &[k, v] : selectors)
                    cfg.setEnv(k, v);
                if (remapped) {
                    mainGpu = 0;
                } else {
                    QList<int> idxOrder;
                    for (int i = 0; i < nGpus; ++i)
                        idxOrder << i;
                    std::stable_sort(idxOrder.begin(), idxOrder.end(), [&](int x, int y) {
                        return *system.gpus[x].hipIndex < *system.gpus[y].hipIndex;
                    });
                    tensorSplit = oneHot(int(idxOrder.indexOf(primaryPos)));
                    mainGpu = primaryIndex;
                }
            } else {
                tensorSplit = oneHot(primaryPos);
                mainGpu = primaryPos;
            }
        } else {
            // ---- Spread across GPUs
            QList<int> ordered; // indices into system.gpus, score descending (stable)
            for (int i = 0; i < nGpus; ++i)
                ordered << i;
            std::stable_sort(ordered.begin(), ordered.end(),
                             [&](int x, int y) { return gpuScore(system.gpus[x]) > gpuScore(system.gpus[y]); });
            QList<double> caps;
            for (int gi : ordered)
                caps << gpuUsableCapGb(system.gpus[gi], gi == primaryPos);
            const double primaryOnlyGpuGb = visionVramGb + draftVramGb + runtimeVramOverheadGb + moeBatchVramReserveGb;
            QList<double> distributionCaps;
            double distributionFootprintGb = 0;
            if (isMoeCfg) {
                distributionCaps = caps;
                distributionFootprintGb = modelFootprintGb;
            } else {
                for (int i = 0; i < ordered.size(); ++i)
                    distributionCaps << (ordered[i] == primaryPos ? std::max(0.0, caps[i] - primaryOnlyGpuGb) : caps[i]);
                distributionFootprintGb = std::max(0.0, modelFootprintGb - primaryOnlyGpuGb);
            }
            double totalCap = 0;
            for (double c : distributionCaps)
                totalCap += c;

            QList<double> layerGpuBytes;
            const bool hasLoopSlots = gguf::loopParams(model.metadata).has_value();
            if ((isMoeCfg || hasLoopSlots) && nLayers > 0) {
                const double swaGb =
                    hasLoopSlots ? swaKvCacheGbFromMetadata(model.metadata, cacheK, cacheV, nParallel, ubatch) : 0.0;
                layerGpuBytes = computeSlotLayerGpuBytes(model.metadata, nLayers, placementModelSizeGb, isMoeCfg,
                                                         nCpuMoe, estimatedKvGb, noKvOffload, recurrentStateVramGb,
                                                         embeddedMtpKvGb, 0.0, swaGb);
            }

            QList<double> weights;
            if (isMoeCfg)
                weights = caps;
            else
                for (int gi : ordered)
                    weights << gpuScore(system.gpus[gi]);
            double totalWeight = 0;
            for (double w : weights)
                totalWeight += w;

            QList<double> alloc;
            for (int i = 0; i < distributionCaps.size(); ++i) {
                const double proportion = totalWeight > 0 ? weights[i] / totalWeight : 0.0;
                alloc << std::min(distributionCaps[i], distributionFootprintGb * proportion);
            }
            auto sum = [](const QList<double> &l) {
                double s = 0;
                for (double v : l)
                    s += v;
                return s;
            };
            const double remaining = std::max(0.0, distributionFootprintGb - sum(alloc));
            if (remaining > 1e-9) {
                QList<double> spaces;
                for (int i = 0; i < alloc.size(); ++i)
                    spaces << std::max(0.0, distributionCaps[i] - alloc[i]);
                const double totalSpace = sum(spaces);
                if (totalSpace > 0) {
                    for (int i = 0; i < alloc.size(); ++i)
                        alloc[i] = remaining >= totalSpace ? alloc[i] + spaces[i]
                                                           : alloc[i] + remaining * (spaces[i] / totalSpace);
                }
            }
            const double allocSum = sum(alloc);
            const double denom = allocSum > 0 ? allocSum : (totalCap != 0 ? totalCap : 1.0);
            const double primaryReservedOnly =
                visionVramGb + draftVramGb + runtimeVramOverheadGb + moeBatchVramReserveGb;
            auto joinCounts = [](const QList<long long> &counts) {
                QStringList parts;
                for (long long c : counts)
                    parts << pyFixed(double(c), 3);
                return parts.join(QLatin1Char(','));
            };

            if (hipKnown) {
                QList<int> idxOrder; // positions into `ordered`
                for (int i = 0; i < ordered.size(); ++i)
                    idxOrder << i;
                std::stable_sort(idxOrder.begin(), idxOrder.end(), [&](int x, int y) {
                    return *system.gpus[ordered[x]].hipIndex < *system.gpus[ordered[y]].hipIndex;
                });
                QSet<QString> orderedBackends;
                for (int gi : ordered)
                    orderedBackends.insert(system.gpus[gi].runtimeBackend.value_or(QString()).trimmed().toLower());
                static const QSet<QString> kTailBackends{QStringLiteral("vulkan"), QStringLiteral("cuda"),
                                                         QStringLiteral("hip"), QStringLiteral("rocm")};
                const QList<int> ascOrder = idxOrder;
                bool reordered = false;
                if (draftModel != nullptr && orderedBackends.size() == 1 && kTailBackends.contains(*orderedBackends.begin())) {
                    const int primaryIndexInOrdered = int(ordered.indexOf(primaryPos));
                    if (idxOrder.last() != primaryIndexInOrdered) {
                        idxOrder.removeOne(primaryIndexInOrdered);
                        idxOrder.append(primaryIndexInOrdered);
                        reordered = true;
                    }
                }
                // 5.7.2: Windows ROCm/HIP 7.2 ignores the order of HIP_VISIBLE_DEVICES=1,0.
                // Keep the selector ascending and reorder with --device ROCm1,ROCm0.
                const bool hipOnly = std::all_of(orderedBackends.begin(), orderedBackends.end(), [](const QString &b) {
                    return b == QLatin1String("hip") || b == QLatin1String("rocm");
                });
                bool remapped = false;
                if (reordered && isWindows && hipOnly) {
                    QList<GpuInfo> ascGpus;
                    QList<int> ascIndices;
                    for (int i : ascOrder) {
                        ascGpus << system.gpus[ordered[i]];
                        ascIndices << *system.gpus[ordered[i]].hipIndex;
                    }
                    const auto [selectors, rm] = visibilityEnvForGpus(ascGpus, ascIndices);
                    remapped = rm;
                    for (const auto &[k, v] : selectors)
                        cfg.setEnv(k, v);
                    QStringList devices;
                    for (int i : idxOrder)
                        devices << system.gpus[ordered[i]].runtimeBackend.value_or(QString()).trimmed()
                                       + QString::number(*system.gpus[ordered[i]].hipIndex);
                    deviceOrder = devices.join(QLatin1Char(','));
                    deviceOrderKeepsOriginalNames = true;
                } else {
                    QList<GpuInfo> visibleGpus;
                    QList<int> visibleIndices;
                    for (int i : idxOrder) {
                        visibleGpus << system.gpus[ordered[i]];
                        visibleIndices << *system.gpus[ordered[i]].hipIndex;
                    }
                    const auto [selectors, rm] = visibilityEnvForGpus(visibleGpus, visibleIndices);
                    remapped = rm;
                    for (const auto &[k, v] : selectors)
                        cfg.setEnv(k, v);
                }
                if (!layerGpuBytes.isEmpty()) {
                    QList<double> capsVis;
                    for (int i : idxOrder) {
                        double c = std::max(0.0, caps[i]);
                        if (ordered[i] == primaryPos)
                            c = std::max(0.0, c - primaryReservedOnly);
                        capsVis << c;
                    }
                    tensorSplit = joinCounts(splitLayersByBytes(layerGpuBytes, capsVis));
                } else {
                    QStringList parts;
                    for (int i : idxOrder)
                        parts << pyFixed(alloc[i] / denom, 3);
                    tensorSplit = parts.join(QLatin1Char(','));
                }
                const int primaryVisiblePos = int(idxOrder.indexOf(int(ordered.indexOf(primaryPos))));
                mainGpu = (remapped || deviceOrderKeepsOriginalNames) ? (long long)primaryVisiblePos
                                                                      : (long long)*system.gpus[primaryPos].hipIndex;
            } else {
                if (!layerGpuBytes.isEmpty()) {
                    QList<double> capsPos;
                    for (int gi = 0; gi < nGpus; ++gi) {
                        double c = std::max(0.0, gpuUsableCapGb(system.gpus[gi], gi == primaryPos));
                        if (gi == primaryPos)
                            c = std::max(0.0, c - primaryReservedOnly);
                        capsPos << c;
                    }
                    tensorSplit = joinCounts(splitLayersByBytes(layerGpuBytes, capsPos));
                } else {
                    QStringList parts;
                    for (int gi = 0; gi < nGpus; ++gi) {
                        const qsizetype at = ordered.indexOf(gi);
                        parts << pyFixed((at >= 0 ? alloc[at] : 0.0) / denom, 3);
                    }
                    tensorSplit = parts.join(QLatin1Char(','));
                }
                mainGpu = primaryPos;
            }
        }
    }

    if (primaryGpu) {
        static const QRegularExpression backendRe(QStringLiteral("^[A-Za-z][A-Za-z0-9]*\\z"));
        static const QRegularExpression deviceRe(QStringLiteral("^[A-Za-z][A-Za-z0-9]*\\d+\\z"));
        const GpuInfo &pg = system.gpus[*primaryGpu];
        std::optional<QString> primaryDevice;
        const QString backend = pg.runtimeBackend.value_or(QString()).trimmed();
        if (deviceOrderKeepsOriginalNames && pg.hipIndex && backendRe.match(backend).hasMatch()) {
            primaryDevice = backend + QString::number(*pg.hipIndex); // --device keeps original ordinals
        } else if (mainGpu && backendRe.match(backend).hasMatch()) {
            primaryDevice = backend + QString::number(*mainGpu);
        } else if (std::none_of(cfg.envOverrides.begin(), cfg.envOverrides.end(), [](const auto &kv) {
                       return kv.first == QLatin1String("CUDA_VISIBLE_DEVICES")
                              || kv.first == QLatin1String("HIP_VISIBLE_DEVICES")
                              || kv.first == QLatin1String("GGML_VK_VISIBLE_DEVICES")
                              || kv.first == QLatin1String("ONEAPI_DEVICE_SELECTOR");
                   })) {
            const QString runtimeDevice = pg.runtimeDevice.value_or(QString()).trimmed();
            if (deviceRe.match(runtimeDevice).hasMatch())
                primaryDevice = runtimeDevice;
        }
        if (model.mmproj && !a.noMmprojOffload)
            mmprojDevice = primaryDevice;
        if (draftModel)
            draftDevice = primaryDevice;
    }

    // 5.7.6: temporary ROCm/HIP stability workaround for official Qwen4
    // (verified through b13145): HIP graph capture/replay crashes at random in
    // amdhip64_7.dll+0x11897f on Windows. Vulkan/CUDA/CPU are unaffected.
    if (qwen4HipDisableGraphsNeeded(model, executionBackend(system, ngl), int(ngl)))
        cfg.setEnv(QStringLiteral("GGML_CUDA_DISABLE_GRAPHS"), QStringLiteral("1"));

    // ---- (4d) NUMA
    std::optional<QString> numa;
    if (system.cpuCoresPhysical >= 16)
        numa = QStringLiteral("distribute");

    // ---- (4f) Sampling
    const Json rawSampling = profile.sampling.is_object() ? profile.sampling : Json::object();
    const bool hasChatBlock = rawSampling.contains("chat") && rawSampling["chat"].is_object();
    const bool hasCodingBlock = rawSampling.contains("coding") && rawSampling["coding"].is_object();
    Json sd = Json::object();
    if (hasChatBlock || hasCodingBlock) {
        const std::string modeKey = a.mode.toStdString();
        if (rawSampling.contains(modeKey) && rawSampling[modeKey].is_object()) {
            sd = rawSampling[modeKey];
        } else {
            const std::string other = a.mode == QLatin1String("chat") ? "coding" : "chat";
            if (rawSampling.contains(other) && rawSampling[other].is_object())
                sd = rawSampling[other];
        }
    } else {
        for (auto it = rawSampling.begin(); it != rawSampling.end(); ++it)
            if (!it.value().is_object())
                sd[it.key()] = it.value();
    }
    const std::map<std::string, double> ggufSampling = model.recommendedSampling();
    const bool profileIsFallback = profile.patterns.isEmpty();
    static const std::map<std::string, double> kDefaults{{"temperature", 0.7},   {"top_k", 40.0},
                                                         {"top_p", 0.9},         {"min_p", 0.05},
                                                         {"repeat_penalty", 1.05}, {"presence_penalty", 0.0}};
    auto resolveSampling = [&](const std::string &field) -> double {
        const Json *profileVal = py::get(sd, field);
        if (profileVal != nullptr && profileVal->is_null())
            profileVal = nullptr;
        const auto ggufIt = ggufSampling.find(field);
        auto profileFloat = [&]() {
            const auto f = py::toFloat(*profileVal);
            if (!f)
                throw std::invalid_argument("could not convert sampling value to float: " + field);
            return *f;
        };
        if (profileIsFallback) {
            if (ggufIt != ggufSampling.end())
                return ggufIt->second;
            if (profileVal)
                return profileFloat();
        } else {
            if (profileVal)
                return profileFloat();
            if (ggufIt != ggufSampling.end())
                return ggufIt->second;
        }
        return kDefaults.at(field);
    };
    Json sampling = Json::object();
    sampling["temperature"] = resolveSampling("temperature");
    {
        const double topK = resolveSampling("top_k");
        if (!std::isfinite(topK))
            throw std::invalid_argument("cannot convert float infinity or NaN to integer");
        sampling["top_k"] = (long long)std::trunc(topK);
    }
    sampling["top_p"] = resolveSampling("top_p");
    sampling["min_p"] = resolveSampling("min_p");
    sampling["repeat_penalty"] = resolveSampling("repeat_penalty");
    sampling["presence_penalty"] = resolveSampling("presence_penalty");

    const bool noContextShift = (ctx >= 32768) || fullOff;

    double kvVramGb = 0.0, kvRamGb = 0.0;
    if (noKvOffload) {
        kvRamGb = estimatedKvGb;
    } else if (isMoe && hasGpu && ngl > 0 && !disableMoePlacement) {
        kvVramGb = estimatedKvGb;
    } else if (fullOff) {
        kvVramGb = estimatedKvGb;
    } else if (ngl > 0 && nLayers > 0) {
        const double gpuLayerFraction = std::min(1.0, double(ngl) / double(nLayers));
        kvVramGb = estimatedKvGb * gpuLayerFraction;
        kvRamGb = estimatedKvGb * (1.0 - gpuLayerFraction);
    } else {
        kvRamGb = estimatedKvGb;
    }

    QStringList seedExtras;
    for (const QString &arg : profile.extraArgs)
        if (!arg.isEmpty())
            seedExtras << arg;

    cfg.ctx = ctx;
    cfg.ngl = ngl;
    cfg.threads = threads;
    cfg.batchThreads = batchThreads;
    cfg.batch = batch;
    cfg.ubatch = ubatch;
    cfg.cacheK = cacheK;
    cfg.cacheV = cacheV;
    cfg.flashAttn = flashAttn;
    cfg.sampling = sampling;
    cfg.mlock = mlock;
    cfg.noMmap = noMmap;
    cfg.numa = numa;
    cfg.tensorSplit = tensorSplit;
    cfg.mainGpu = mainGpu;
    cfg.deviceOrder = deviceOrder;
    cfg.mmprojDevice = mmprojDevice;
    cfg.draftDevice = draftDevice;
    cfg.nCpuMoe = nCpuMoe;
    cfg.nCpuMoeForced = a.forceNCpuMoe.has_value();
    cfg.estimateNCpuMoe = nCpuMoe.value_or(0);
    cfg.isMoe = isMoe;
    cfg.expertCount = expertCount;
    cfg.expertUsedCount = resolvedExpertUsed;
    cfg.expertUsedCountDefault = expertOvInfo.defaultUsed;
    cfg.indexerTopK = resolvedIndexerTopK;
    cfg.indexerTopKDefault = indexerOvInfo.defaultTopK;
    cfg.indexerKpool = indexerOvInfo.supported ? indexerOvInfo.kpool : 0;
    cfg.yarnAttnFactor = resolvedYarnAttnFactor;
    cfg.estimatedModelVramGb = modelVram;
    cfg.estimatedModelRamGb = modelRam;
    cfg.mappedModelRamGb = mappedModelRamGb;
    cfg.mappedModelResidentGb = mappedModelResidentGb;
    cfg.pleResidentEligible = isQwen4exp && readLazyTableGb > 0;
    cfg.estimatedKvGb = estimatedKvGb;
    cfg.fullOffload = fullOff;
    cfg.unifiedMemory = unifiedMemory;
    cfg.visionVramGb = visionVramGb;
    cfg.visionRamGb = visionRamGb;
    cfg.draftVramGb = draftOnlyVramGb;
    cfg.loraVramGb = loraVramGb;
    cfg.noMmprojOffload = a.noMmprojOffload && model.mmproj.has_value();
    cfg.promptCacheRamMib = promptCacheRamMib;
    cfg.promptCacheRamGb = promptCacheRamGb;
    cfg.runtimeVramOverheadGb = runtimeVramOverheadGb;
    cfg.runtimeRamOverheadGb = runtimeRamOverheadGb;
    cfg.batchVramOverheadGb = moeBatchVramReserveGb;
    cfg.kvVramGb = kvVramGb;
    cfg.kvRamGb = kvRamGb;
    cfg.kvKeyFraction = actualPerTok > 0 ? actualKPerTokMb / actualPerTok : 0.5;
    cfg.recurrentStateVramGb = recurrentStateVramGb;
    cfg.recurrentStateRamGb = recurrentStateRamGb;
    cfg.kvQuantStrategy = kvQuantStrategy;
    cfg.noContextShift = noContextShift;
    cfg.noKvOffload = noKvOffload;
    // 5.8.0: YaRN follows the context one slot actually sees.
    const long long ctxPerSlot =
        (nParallel <= 1 || kvUnifiedEffective) ? ctx : std::max<long long>(256, ctx / std::max<long long>(1, nParallel));
    cfg.ropeScaling = ropeScalingActive && profileRopeFactor > 1.0
                      && (forceRopeScale == std::optional<bool>(true) || nativeCtx <= 0 || ctxPerSlot > nativeCtx);
    if (ropeScalingActive) {
        const double inner = nativeCtx > 0 ? std::ceil(double(ctxPerSlot) / double(nativeCtx)) : profileRopeFactor;
        cfg.ropeScaleFactor = std::max(1.0, std::min(profileRopeFactor, inner));
    } else {
        cfg.ropeScaleFactor = 1.0;
    }
    cfg.performanceTarget = perfTarget.name;
    cfg.nParallel = nParallel;
    cfg.nParallelForced = nParallelForced;
    cfg.nParallelClamped = nParallelClamped;
    cfg.kvUnified = kvUnifiedMode;
    cfg.kvUnifiedEffective = kvUnifiedEffective;
    cfg.runtimeNotes = earlyCapNotes;
    if (moeStreamingMib > 0) {
        cfg.moeStreamingCacheMib = moeStreamingMib;
        cfg.moeDeviceCacheMib = moeStreamingMib; // re-planned within this cap right before the launch
        cfg.moeDeviceCacheSupported = true;
    }
    // 5.8.1: a raised context with CPU experts, partial offload, KV in RAM, a clamped pin or
    // a nearly full GPU leaves little room: the resident PLE table needs the larger cushion.
    if (userCtx) {
        const double pleGpuTotal = modelVram + moeStreamingVramGb + visionVramGb + draftVramGb + runtimeVramOverheadGb + moeBatchVramReserveGb
                                   + recurrentStateVramGb + (noKvOffload ? 0.0 : estimatedKvGb);
        cfg.pleTightForUserCtx = (nCpuMoe && *nCpuMoe > 0) || (hasGpu && !fullOff) || noKvOffload
                                 || pinClampedToBudget.has_value()
                                 || (hasGpu && gpuBudgetFreeVram > 0 && pleGpuTotal >= gpuBudgetFreeVram - 1.5);
    }
    cfg.draftNMax = (a.forceDraftNMax && *a.forceDraftNMax > 0) ? std::max<long long>(1, *a.forceDraftNMax) : 0;
    cfg.warning = warning;
    cfg.extraCliFlags = seedExtras;
    return cfg;
}

// ---------------------------------------------------------------------------
// compute_buffer_estimate_gb / _split_device_count / _finalize_runtime_buffers

std::pair<double, double> computeBufferEstimateGb(long long ctx, long long ubatch, bool splitDevices, bool gpu,
                                                  long long nEmbd)
{
    const long long ub = std::max<long long>(1, ubatch);
    const double maskGb = double(std::max<long long>(0, ctx) * ub * 2) / kGiB;
    const long long width = nEmbd > 0 ? nEmbd : kComputeDefaultEmbd;
    const double activationGb = double(ub * width * kComputeActivationBytes) / kGiB;
    const int index = splitDevices ? 1 : 0;
    if (!gpu)
        return {0.0, (kComputeMaskCopiesVram[0] + 1.0) * maskGb + activationGb};
    return {kComputeMaskCopiesVram[index] * maskGb + activationGb, kComputeMaskCopiesRam[index] * maskGb};
}

int splitDeviceCount(const TunedConfig &config)
{
    int count = 0;
    for (const QString &part : config.tensorSplit.value_or(QString()).split(QLatin1Char(','))) {
        const auto v = py::toFloat(Json(part.toStdString()));
        if (v && *v > 0)
            ++count;
    }
    return count;
}

double finalizeRuntimeBuffers(TunedConfig &config, const gguf::ModelEntry &model, const hardware::SystemInfo &system,
                              std::optional<long long> visionTokenBudget)
{
    const QString arch = model.architecture();
    if (config.adaptiveMemory || arch.toLower() == QLatin1String("qwen4exp"))
        return 0.0;
    double overflowGb = 0.0;
    const bool onGpu = config.ngl > 0 && !system.gpus.isEmpty();
    const int devices = splitDeviceCount(config);
    const bool split = devices > 1;
    const long long nEmbd = metadataArchInt(model.metadata, arch, {QStringLiteral("embedding_length")});
    const bool fullyOnGpu = onGpu && config.fullOffload && !(config.nCpuMoe && *config.nCpuMoe != 0);

    if (split && fullyOnGpu && singleBatchPromptTokens(model) == 0) {
        std::vector<double> frees;
        for (const auto &g : system.gpus)
            frees.push_back(double(g.freeVramMb) / 1024.0);
        std::stable_sort(frees.begin(), frees.end(), std::greater<double>());
        double freeGb = 0.0;
        for (size_t i = 0; i < frees.size() && i < size_t(devices); ++i)
            freeGb += frees[i];
        const double fixedGb = config.estimatedModelVramGb + config.visionVramGb + config.draftVramGb
                               + config.loraVramGb + config.kvVramGb + config.recurrentStateVramGb + config.runtimeVramOverheadGb
                               + config.batchVramOverheadGb;
        const double budgetGb = freeGb - kSplitComputeReserveGbPerGpu * double(devices);
        const long long vision = visionTokenBudget ? *visionTokenBudget : noncausalVisionTokenBudget(model.mmproj);
        const long long floor = std::max<long long>(kMinSplitUbatch, vision);
        long long ubatch = config.ubatch;
        while (ubatch / 2 >= floor
               && fixedGb + computeBufferEstimateGb(config.ctx, ubatch, true, true, nEmbd).first > budgetGb)
            ubatch /= 2;
        config.ubatch = ubatch;
        overflowGb =
            std::max(0.0, fixedGb + computeBufferEstimateGb(config.ctx, ubatch, true, true, nEmbd).first - budgetGb);
    }

    const auto [computeVram, computeRam] =
        computeBufferEstimateGb(config.ctx, config.ubatch, split && fullyOnGpu, onGpu, nEmbd);
    double hostGb = computeRam;
    if (onGpu) {
        hostGb += kHostRuntimeBaseGb;
        if (fullyOnGpu && config.estimatedModelRamGb < 0.05) {
            long long embeddingBytes = 0;
            if (const Json *v = py::get(model.metadata, "__input_embedding_bytes__"); v && py::truthy(*v))
                embeddingBytes = py::toInt(*v).value_or(0);
            if (embeddingBytes > 0)
                hostGb += double(embeddingBytes) / kGiB;
            else
                hostGb += std::min(0.6, 0.05 * double(model.sizeBytes) / kGiB);
        }
    }
    config.computeVramGb = pyRound(computeVram, 3);
    config.computeRamGb = pyRound(hostGb, 3);

    if (system.osName.toLower().startsWith(QLatin1String("windows")) && fullyOnGpu && !config.unifiedMemory
        && config.loadMode == QLatin1String("auto") && !config.mlock && !config.noMmap
        && config.mappedModelRamGb <= 0 && model.readLazySizeBytes() == 0) {
        config.loadMode = QStringLiteral("none");
        config.noMmap = true;
    }
    return overflowGb;
}

// ---------------------------------------------------------------------------
// adaptive_memory.py

namespace adaptive {

bool eligible(const gguf::ModelEntry &model, const hardware::SystemInfo &system)
{
    if (!system.osName.toLower().startsWith(QLatin1String("windows")) || system.gpus.size() != 1
        || system.hasUnifiedMemory()
        || system.gpus[0].runtimeBackend.value_or(QString()).toLower() != QLatin1String("vulkan")
        || !(system.totalVramGb() <= 12) || !(system.totalRamGb <= 32)
        || !(model.placementSizeGb() > system.freeVramGb()) || model.readLazySizeBytes() != 0)
        return false;
    const Json *spans = py::get(model.metadata, "__moe_expert_bytes_by_layer__");
    if (spans == nullptr || !spans->is_array() || (long long)spans->size() != model.nLayers())
        return false;
    long long sum = 0;
    for (const auto &v : *spans) {
        // isinstance(v, int): bool is an int in Python.
        long long x = 0;
        if (v.is_boolean())
            x = v.get<bool>() ? 1 : 0;
        else if (v.is_number_integer() || v.is_number_unsigned())
            x = v.get<long long>();
        else
            return false;
        if (x < 0)
            return false;
        sum += x;
    }
    if (!(0 < sum && sum <= model.sizeBytes))
        return false;
    const QString arch = model.architecture();
    return arch != QLatin1String("qwen4exp") && arch != QLatin1String("k2-horizon");
}

bool fits(const TunedConfig &cfg, const hardware::SystemInfo &system, const PerformanceTarget &target,
          std::optional<double> ramSafety, std::optional<double> vramSafety)
{
    double host = cfg.estimatedModelRamGb + cfg.mappedModelResidentGb + cfg.visionRamGb + cfg.promptCacheRamGb
                  + cfg.kvRamGb + cfg.runtimeRamOverheadGb + cfg.recurrentStateRamGb;
    double device = cfg.estimatedModelVramGb + cfg.visionVramGb + cfg.draftVramGb + cfg.loraVramGb + cfg.kvVramGb
                    + cfg.recurrentStateVramGb + cfg.runtimeVramOverheadGb + 0.6 * double(cfg.nParallel)
                    + cfg.batchVramOverheadGb;
    host += ramSafety ? *ramSafety : target.ramSafetyGb;
    device += vramSafety ? *vramSafety : (cfg.nCpuMoe ? target.moeVramSafetyGb : target.denseVramSafetyGb);
    return host <= system.freeRamGb && device <= system.freeVramGb();
}

TunedConfig plan(const ComputeArgs &arguments)
{
    ComputeArgs args = arguments;
    args.moeRuntime.reset(); // own exact expert placement, no 5.8.2 streaming plan
    gguf::ModelEntry model = arguments.model;
    model.metadata["__exact_moe_placement__"] = true;
    model.metadata["__prefer_cpu_tied_output__"] = true;
    model.metadata["__host_runtime_reserve_gb__"] = 0.5;
    args.model = model;
    const PerformanceTarget target =
        args.perfTarget ? *args.perfTarget : resolvePerformanceTarget(QString(), arguments.profile.performanceTarget);
    PerformanceTarget smallTarget = target;
    smallTarget.moeHybridBatch = 256;
    smallTarget.moeHybridUbatch = 128;
    smallTarget.moeBatchVramReserveGb = 0.0;
    args.perfTarget = smallTarget;
    QList<TunedConfig> candidates;
    QString error;
    const Json *tiedValue = py::get(model.metadata, "__tied_output_embedding__");
    const bool tied = tiedValue != nullptr && py::truthy(*tiedValue);
    for (int stage = 0; stage < 4; ++stage) {
        if (stage >= 1)
            args.promptCacheRamMib = 0;
        if (stage >= 2) {
            args.draftModel.reset();
            args.forceDraftNMax = 0;
        }
        if (stage >= 3) {
            args.model = model;
            args.model.mmproj.reset();
        }
        TunedConfig cfg;
        try {
            cfg = computeConfigCore(args);
        } catch (const PlacementMemoryError &exc) {
            error = QString::fromStdString(exc.what());
            continue;
        }
        if (!fits(cfg, args.system, smallTarget, args.ramSafetyGb, args.vramSafetyGb)) {
            error = QStringLiteral("Fixed weights, runtime workspace and safety reserves exceed available RAM/VRAM.");
            continue;
        }
        cfg.adaptiveMemory = true;
        cfg.memoryDisableVision = stage >= 3 && model.mmproj.has_value();
        cfg.memoryDisableDraft = stage >= 2;
        cfg.batch = std::min<long long>(cfg.batch, 256);
        cfg.ubatch = std::min<long long>(cfg.ubatch, 128);
        if (args.system.osName.toLower().startsWith(QLatin1String("windows")) && !args.forceMlock) {
            cfg.loadMode = QStringLiteral("none");
            cfg.noMmap = true;
            cfg.mlock = false;
        }
        cfg.extraCliFlags << QStringLiteral("--no-op-offload");
        QStringList adjustments{QStringLiteral("small Vulkan batches (256/128)"),
                                QStringLiteral("0.5 GiB host runtime reserve"),
                                QStringLiteral("CPU experts computed on CPU (no Vulkan operation staging)")};
        if (tied)
            adjustments << QStringLiteral("tied output on CPU (no duplicate vocabulary tensor)");
        if (stage >= 1 && arguments.promptCacheRamMib != 0)
            adjustments << QStringLiteral("host prompt cache disabled");
        if (cfg.memoryDisableDraft)
            adjustments << QStringLiteral("drafting disabled");
        if (cfg.memoryDisableVision)
            adjustments << QStringLiteral("vision disabled (text-only)");
        cfg.memoryAdjustments = adjustments;
        const QString detail =
            QStringLiteral("Adaptive low-memory Auto: ") + adjustments.join(QStringLiteral("; ")) + QLatin1Char('.');
        const bool hasWarning = cfg.warning && !cfg.warning->isEmpty();
        cfg.warning = (hasWarning ? *cfg.warning + QLatin1Char(' ') : QString()) + detail;
        candidates << cfg;
    }
    if (!candidates.isEmpty()) {
        int best = 0;
        for (int i = 1; i < candidates.size(); ++i)
            if (candidates[i].ctx > candidates[best].ctx)
                best = i;
        return candidates[best];
    }
    const QString message = QStringLiteral("No safe Auto placement even after disabling optional vision, drafting "
                                           "and host prompt cache. Free more RAM/VRAM or use a smaller model. ")
                            + error;
    throw PlacementMemoryError(message.toStdString());
}

} // namespace adaptive

TunedConfig computeConfig(const ComputeArgs &arguments)
{
    const bool diffusion = arguments.profile.runner == QLatin1String("llama-diffusion-gemma-server");
    if (adaptive::eligible(arguments.model, arguments.system) && !arguments.forceMlock && !diffusion)
        return adaptive::plan(arguments);
    TunedConfig config = computeConfigCore(arguments);
    if (diffusion)
        return config;
    const auto &model = arguments.model;
    const auto &system = arguments.system;
    double overflow = finalizeRuntimeBuffers(config, model, system, arguments.visionTokenBudgetOverride);
    const long long originalCtx = config.ctx;
    for (int i = 0; i < 6; ++i) {
        if (overflow <= 0 || arguments.userCtx || config.ctx <= 16384)
            break;
        const double perTokenGb = (config.kvVramGb + computeBufferEstimateGb(config.ctx, config.ubatch, true).first)
                                  / double(std::max<long long>(1, config.ctx));
        if (perTokenGb <= 0)
            break;
        long long target = config.ctx - (long long)((overflow + 0.25) / perTokenGb);
        const long long capped = std::min<long long>((long long)(double(config.ctx) * 0.97), target);
        target = std::max<long long>(16384, pyFloorDiv(capped, 1024) * 1024);
        ComputeArgs next = arguments;
        next.userCtx = target;
        TunedConfig candidate;
        try {
            candidate = computeConfigCore(next);
        } catch (const PlacementMemoryError &) {
            break;
        } catch (const std::invalid_argument &) {
            break;
        }
        overflow = finalizeRuntimeBuffers(candidate, model, system, arguments.visionTokenBudgetOverride);
        config = candidate;
    }
    if (config.ctx != originalCtx)
        config.memoryAdjustments << QStringLiteral(
                                        "context %1 -> %2: multi-GPU compute buffers would not fit beside the "
                                        "weights and KV cache")
                                        .arg(originalCtx)
                                        .arg(config.ctx);
    return config;
}

} // namespace autotuner::tuning
