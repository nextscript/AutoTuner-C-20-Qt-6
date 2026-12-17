#include "tuning/Placement.h"

#include "tuning/CommandAdapt.h"
#include "tuning/KvMath.h"

#include <QSet>

#include <charconv>
#include <cmath>
#include <cstdio>

#if defined(__APPLE__)
#include <xlocale.h> // snprintf_l: no floating to_chars before macOS 13.3
#endif
#include <limits>
#include <string>
#include <tuple>
#include <vector>

namespace autotuner::tuning {

namespace {
constexpr int kMinDistinctMlockBuild = 10151;
} // namespace

QString pyFixed(double x, int ndigits)
{
    // CPython float formatting / __round__: the EXACT binary value rounded to
    // ndigits decimals, ties to even. Print enough digits to see the tail.
    if (!std::isfinite(x))
        return std::isnan(x) ? QStringLiteral("nan") : (x > 0 ? QStringLiteral("inf") : QStringLiteral("-inf"));
    ndigits = std::max(0, std::min(ndigits, 40));
    char buf[700];
#if defined(__APPLE__)
    const int n = snprintf_l(buf, sizeof(buf), LC_C_LOCALE, "%.*f", ndigits + 60, std::fabs(x));
    if (n <= 0 || n >= int(sizeof(buf)))
        return QString::number(x, 'f', ndigits);
    std::string s(buf, size_t(n));
#else
    const auto res = std::to_chars(buf, buf + sizeof(buf), std::fabs(x), std::chars_format::fixed, ndigits + 60);
    if (res.ec != std::errc())
        return QString::number(x, 'f', ndigits);
    std::string s(buf, res.ptr);
#endif
    const size_t dot = s.find('.');
    std::string head = s.substr(0, dot + 1 + size_t(ndigits));
    const std::string tail = s.substr(dot + 1 + size_t(ndigits));
    bool roundUp = false;
    if (!tail.empty()) {
        const char first = tail[0];
        const bool restZero = tail.find_first_not_of('0', 1) == std::string::npos;
        if (first > '5' || (first == '5' && !restZero)) {
            roundUp = true;
        } else if (first == '5' && restZero) {
            const char last = head.back() == '.' ? head[head.size() - 2] : head.back();
            roundUp = ((last - '0') % 2) == 1;
        }
    }
    if (roundUp) {
        int i = int(head.size()) - 1;
        while (i >= 0) {
            if (head[size_t(i)] == '.') {
                --i;
                continue;
            }
            if (head[size_t(i)] == '9') {
                head[size_t(i)] = '0';
                --i;
            } else {
                head[size_t(i)] = char(head[size_t(i)] + 1);
                break;
            }
        }
        if (i < 0)
            head.insert(head.begin(), '1');
    }
    if (!head.empty() && head.back() == '.')
        head.pop_back();
    // Python keeps the sign of negative values, including "-0.0".
    if (std::signbit(x))
        head.insert(head.begin(), '-');
    return QString::fromStdString(head);
}

double pyRound(double x, int ndigits)
{
    if (!std::isfinite(x) || ndigits < 0 || ndigits > 15)
        return x;
    return pyFixed(x, ndigits).toDouble();
}

OffloadDecision decideOffload(double modelSizeGb, double freeVramGb, long long nLayers, bool hasGpu,
                              double vramHeadroomGb, double kvReserveGb, std::optional<double> freeRamGb)
{
    if (!hasGpu || freeVramGb < 1.0)
        return {0, 0.0, modelSizeGb, false};
    const double usable = std::max(0.0, freeVramGb - vramHeadroomGb);
    kvReserveGb = std::max(0.0, kvReserveGb);
    const double weightBudget = std::max(usable * 0.60, usable - kvReserveGb);
    if (weightBudget >= modelSizeGb + kFullOffHeadroomGb)
        return {999, modelSizeGb, 0.0, true};
    if (weightBudget < 0.5)
        return {0, 0.0, modelSizeGb, false};
    if (nLayers > 0) {
        const double perLayer = modelSizeGb / double(nLayers);
        const double residual = modelSizeGb * 0.02;
        if (freeRamGb && kvReserveGb > 0) {
            const double hostUsable = std::max(0.0, *freeRamGb);
            struct Row {
                long long layers;
                double vram, ram;
                bool full;
                double capacity;
            };
            std::vector<Row> feasible, fallback;
            for (long long l = 0; l <= nLayers; ++l) {
                const bool full = l == nLayers;
                const double modelVram = double(l) * perLayer;
                const double modelRam = full ? 0.0 : double(nLayers - l) * perLayer + residual;
                const double gpuFraction = double(l) / double(nLayers);
                const double cpuFraction = 1.0 - gpuFraction;
                const double gpuFixed = modelVram + (full ? kFullOffHeadroomGb : 0.0);
                const double gpuRemaining = std::max(0.0, usable - gpuFixed);
                const double ramRemaining = std::max(0.0, hostUsable - modelRam);
                const double gpuCap = gpuFraction <= 0.0 ? std::numeric_limits<double>::infinity() : gpuRemaining / gpuFraction;
                const double ramCap = cpuFraction <= 0.0 ? std::numeric_limits<double>::infinity() : ramRemaining / cpuFraction;
                const double total = std::min(gpuCap, ramCap);
                if (modelRam <= hostUsable && gpuFixed <= usable) {
                    fallback.push_back({l, modelVram, modelRam, full, total});
                    if (total >= kvReserveGb)
                        feasible.push_back({l, modelVram, modelRam, full, total});
                }
            }
            if (!feasible.empty()) {
                const Row *best = &feasible.front();
                for (const auto &r : feasible)
                    if (r.layers > best->layers)
                        best = &r;
                return {best->full ? 999 : best->layers, best->vram, best->ram, best->full};
            }
            if (!fallback.empty()) {
                const Row *best = &fallback.front();
                for (const auto &r : fallback)
                    if (r.capacity > best->capacity || (r.capacity == best->capacity && r.layers > best->layers))
                        best = &r;
                return {best->full ? 999 : best->layers, best->vram, best->ram, best->full};
            }
        }
        long long ngl = (long long)(weightBudget / perLayer);
        ngl = std::max<long long>(0, std::min(nLayers, ngl));
        const double modelVram = double(ngl) * perLayer;
        const double modelRam = double(nLayers - ngl) * perLayer + residual;
        return {ngl, modelVram, modelRam, false};
    }
    const double fraction = weightBudget / modelSizeGb;
    const long long ngl = std::max<long long>(0, (long long)(fraction * 50));
    return {ngl, weightBudget, std::max(0.0, modelSizeGb - weightBudget), false};
}

MoeOffloadDecision decideMoeOffload(const MoeOffloadInput &in)
{
    double baseKv = in.baseKvPerTokenMb;
    if (baseKv <= 0)
        baseKv = kvPerTokenMbF16(in.paramsBillion);
    std::optional<QList<double>> exact;
    if (in.expertLayerGb && in.expertLayerGb->size() == in.nLayers) {
        double sum = 0;
        for (double v : *in.expertLayerGb)
            sum += v;
        if (0 < sum && sum <= in.modelSizeGb)
            exact = in.expertLayerGb;
    }
    double exactSum = 0;
    if (exact)
        for (double v : *exact)
            exactSum += v;
    const double shared = exact ? in.modelSizeGb - exactSum : in.modelSizeGb * 0.08;
    const double perLayerExpert = std::max(0.001, (in.modelSizeGb - shared) / double(in.nLayers));
    const long long reservationCtx = std::max<long long>(2048, std::min(in.targetCtx, in.moePlacementCtxTarget));
    // 5.8.0: -c is one total KV pool across the slots (split or unified); the
    // per-slot compute guard comes from kvHeadroomReserve below.
    const double kvReserveGb = double(reservationCtx) * baseKv
                               * (in.kvQuantScale ? *in.kvQuantScale : kvQuantFactor(kDefaultKvCacheType)) / 1024.0;
    const auto [absGb, frac] = kvHeadroomReserve(reservationCtx, std::max<long long>(1, in.nParallel), in.ropeScaling);
    const double rawKvReserve = in.kvToRam ? absGb : (kvReserveGb + absGb) / std::max(0.01, 1.0 - frac);

    if (exact) {
        struct Choice {
            long long count;
            double gpu, cpu, spare;
        };
        std::vector<Choice> choices;
        double cpu = in.fixedCpuGb;
        for (long long count = 0; count <= in.nLayers; ++count) {
            const double gpu = in.modelSizeGb - cpu;
            const double spare = in.freeVramGb - in.moeVramSafetyGb - gpu - std::max(0.0, in.batchVramReserveGb);
            if (cpu <= in.freeRamGb && spare >= absGb)
                choices.push_back({count, gpu, cpu, spare});
            if (count < in.nLayers)
                cpu += (*exact)[count];
        }
        std::vector<Choice> preferred;
        for (const auto &c : choices)
            if (c.spare >= rawKvReserve)
                preferred.push_back(c);
        if (!preferred.empty() || !choices.empty()) {
            Choice pick{};
            if (!preferred.empty()) {
                // min() over (count, gpu, cpu, spare) tuples
                pick = preferred.front();
                for (const auto &c : preferred)
                    if (std::tie(c.count, c.gpu, c.cpu, c.spare) < std::tie(pick.count, pick.gpu, pick.cpu, pick.spare))
                        pick = c;
            } else {
                pick = choices.front();
                for (const auto &c : choices)
                    if (c.spare > pick.spare)
                        pick = c;
            }
            return {999, pick.count, pick.gpu, pick.cpu, pick.count == 0};
        }
        throw PlacementMemoryError("MoE weights and compute workspace do not fit the available RAM/VRAM with the "
                                   "selected vision, draft and prompt-cache options.");
    }

    if (in.freeVramGb - in.moeVramSafetyGb < shared)
        return {0, in.nLayers, 0.0, in.modelSizeGb, false};
    const double usableForExperts =
        in.freeVramGb - in.moeVramSafetyGb - shared - rawKvReserve - std::max(0.0, in.batchVramReserveGb);
    if (usableForExperts < 0)
        return {999, in.nLayers, shared, in.modelSizeGb - shared, false};
    long long layersOnGpu = (long long)(usableForExperts / perLayerExpert);
    layersOnGpu = std::max<long long>(0, std::min(in.nLayers, layersOnGpu));
    const long long minGpuLayers =
        std::max<long long>(0, in.nLayers - (long long)(std::max(0.0, in.freeRamGb) / perLayerExpert));
    if (minGpuLayers > layersOnGpu) {
        const long long floorCtx = std::min(reservationCtx, kMoeMinWorkingCtx);
        const auto [fAbs, fFrac] = kvHeadroomReserve(floorCtx, std::max<long long>(1, in.nParallel), in.ropeScaling);
        const double floorRaw = in.kvToRam
                                    ? fAbs
                                    : (kvReserveGb * double(floorCtx) / double(reservationCtx) + fAbs)
                                          / std::max(0.01, 1.0 - fFrac);
        const double budget = in.freeVramGb - in.moeVramSafetyGb - shared - floorRaw - std::max(0.0, in.batchVramReserveGb);
        if (double(minGpuLayers) * perLayerExpert <= budget)
            layersOnGpu = std::min(in.nLayers, minGpuLayers);
    }
    const long long nCpuMoe = in.nLayers - layersOnGpu;
    const double modelVram = shared + double(layersOnGpu) * perLayerExpert;
    if (nCpuMoe == 0)
        return {999, 0, in.modelSizeGb, 0.0, true};
    return {999, nCpuMoe, modelVram, double(nCpuMoe) * perLayerExpert, false};
}

double gpuUsableCapGb(const hardware::GpuInfo &gpu, bool isPrimary)
{
    const double total = double(gpu.totalVramMb) / 1024.0;
    const double frac = isPrimary ? 0.06 : 0.10;
    const double floor = isPrimary ? 1.0 : 1.5;
    const double capFlat = isPrimary ? 2.0 : 3.0;
    const double headroom = std::min(capFlat, std::max(floor, total * frac));
    const double capByTotal = total - headroom;
    const double freeGb = double(gpu.freeVramMb) / 1024.0;
    const double usable = std::max(0.0, std::min(capByTotal, freeGb));
    if (!isPrimary && usable < 2.0)
        return 0.0;
    return usable;
}

std::pair<QList<std::pair<QString, QString>>, bool> visibilityEnvForGpus(const QList<hardware::GpuInfo> &gpus,
                                                                       const QList<int> &indices)
{
    if (gpus.isEmpty() || gpus.size() != indices.size())
        return {{}, false};
    QSet<QString> backends;
    for (const auto &g : gpus)
        if (g.runtimeBackend && !g.runtimeBackend->isEmpty())
            backends.insert(g.runtimeBackend->trimmed().toLower());
    QStringList idx;
    for (int i : indices)
        idx << QString::number(i);
    const QString comma = idx.join(QLatin1Char(','));
    QStringList lz;
    for (int i : indices)
        lz << QStringLiteral("level_zero:%1").arg(i);
    const QString selector = lz.join(QLatin1Char(';'));
    if (backends.size() == 1) {
        const QString b = *backends.begin();
        if (b.startsWith(QLatin1String("cuda")))
            return {{{QStringLiteral("CUDA_VISIBLE_DEVICES"), comma}}, true};
        if (b.startsWith(QLatin1String("hip")) || b.startsWith(QLatin1String("rocm")))
            return {{{QStringLiteral("HIP_VISIBLE_DEVICES"), comma}}, true};
        if (b.startsWith(QLatin1String("vulkan")))
            return {{{QStringLiteral("GGML_VK_VISIBLE_DEVICES"), comma}}, true};
        if (b.startsWith(QLatin1String("sycl")))
            return {{{QStringLiteral("ONEAPI_DEVICE_SELECTOR"), selector}}, true};
        return {{}, false};
    }
    if (!backends.isEmpty())
        return {{}, false};
    QSet<QString> vendors;
    for (const auto &g : gpus)
        vendors.insert(g.vendor.toLower());
    if (vendors == QSet<QString>{QStringLiteral("amd")})
        return {{{QStringLiteral("HIP_VISIBLE_DEVICES"), comma}, {QStringLiteral("GGML_VK_VISIBLE_DEVICES"), comma}}, true};
    if (vendors == QSet<QString>{QStringLiteral("nvidia")})
        return {{{QStringLiteral("CUDA_VISIBLE_DEVICES"), comma}, {QStringLiteral("GGML_VK_VISIBLE_DEVICES"), comma}}, true};
    if (vendors == QSet<QString>{QStringLiteral("intel")})
        return {{{QStringLiteral("ONEAPI_DEVICE_SELECTOR"), selector}, {QStringLiteral("GGML_VK_VISIBLE_DEVICES"), comma}},
                true};
    return {{}, false};
}

QList<long long> splitLayersByBytes(const QList<double> &layerBytes, const QList<double> &caps)
{
    const qsizetype nDev = caps.size();
    const qsizetype nLay = layerBytes.size();
    QList<long long> counts(nDev, 0);
    if (nDev == 0 || nLay == 0)
        return counts;
    double totalBytes = 0, totalCap = 0;
    for (double v : layerBytes)
        totalBytes += v;
    for (double v : caps)
        totalCap += v;
    if (totalBytes <= 0 || totalCap <= 0) {
        const long long base = nLay / nDev;
        for (auto &c : counts)
            c = base;
        counts.back() += nLay - base * nDev;
        return counts;
    }
    QList<double> targets;
    for (double c : caps)
        targets << totalBytes * (c / totalCap);
    qsizetype i = 0;
    for (qsizetype j = 0; j < nDev - 1; ++j) {
        double acc = 0.0;
        while (i < nLay) {
            const double w = layerBytes[i];
            if (acc + w > caps[j] + 1e-9)
                break;
            if (acc + w > targets[j] && (acc + w - targets[j]) >= (targets[j] - acc))
                break;
            acc += w;
            counts[j] += 1;
            ++i;
        }
    }
    counts.back() = nLay - i;
    auto devBytes = [&](qsizetype j) {
        long long start = 0;
        for (qsizetype k = 0; k < j; ++k)
            start += counts[k];
        double s = 0;
        for (long long k = start; k < start + counts[j]; ++k)
            s += layerBytes[k];
        return s;
    };
    for (qsizetype iter = 0; iter < nLay; ++iter) {
        bool moved = false;
        for (qsizetype j = 0; j < nDev - 1; ++j) {
            if (counts[j + 1] > 0 && devBytes(j + 1) > caps[j + 1] + 1e-9) {
                long long boundary = 0;
                for (qsizetype k = 0; k <= j; ++k)
                    boundary += counts[k];
                const double w = layerBytes[boundary];
                if (devBytes(j) + w <= caps[j] + 1e-9) {
                    counts[j] += 1;
                    counts[j + 1] -= 1;
                    moved = true;
                }
            }
        }
        if (!moved)
            break;
    }
    return counts;
}

QString turboQuantFor(const QString &label)
{
    static const QHash<QString, QString> map = {
        {QStringLiteral("f16"), QStringLiteral("turbo4")},  {QStringLiteral("q8_0"), QStringLiteral("turbo4")},
        {QStringLiteral("q5_0"), QStringLiteral("turbo3")}, {QStringLiteral("q5_1"), QStringLiteral("turbo3")},
        {QStringLiteral("q4_0"), QStringLiteral("turbo3")}, {QStringLiteral("q4_1"), QStringLiteral("turbo3")},
        {QStringLiteral("iq4_nl"), QStringLiteral("turbo3")},
    };
    return map.value(label.toLower(), label);
}

QString autoKvRequiresF16(const gguf::ModelEntry &model, bool flashAttn)
{
    if (!flashAttn)
        return QStringLiteral("Flash Attention is disabled; quantised V cache is unsupported");
    const Json &md = model.metadata;
    const QString arch = model.architecture();
    for (const char *side : {"key", "value"}) {
        for (const QString &suffix : {QStringLiteral("attention.%1_length").arg(QLatin1String(side)),
                                      QStringLiteral("attention.%1_length_swa").arg(QLatin1String(side))}) {
            const Json *value = metadataArchValue(md, arch, {suffix});
            Json values;
            if (value != nullptr && value->is_array())
                values = *value;
            else
                values = Json::array({value ? *value : Json(nullptr)});
            if (value == nullptr && suffix.endsWith(QLatin1String("_length"))) {
                const long long heads = metadataArchInt(md, arch, {QStringLiteral("attention.head_count")});
                const long long embd = metadataArchInt(md, arch, {QStringLiteral("embedding_length")});
                values = (heads > 0 && embd > 0) ? Json::array({embd / heads}) : Json::array();
            }
            for (const auto &dim : values) {
                const auto n = py::toInt(dim);
                if (!n)
                    continue;
                if (*n > 0 && *n % 32)
                    return QStringLiteral("%1=%2 is not aligned to Q8/Q4's 32-element blocks").arg(suffix).arg(*n);
            }
        }
    }
    return {};
}

std::pair<QString, QString> pickKvQuant(const KvQuantPickInput &in)
{
    long long targetCtx = in.targetCtx;
    if (in.modelMaxCtx > 0 && targetCtx > in.modelMaxCtx)
        targetCtx = in.modelMaxCtx;
    QList<std::pair<QString, QString>> pairs;
    for (const QString &quant : {kDefaultKvCacheType, kKvCapacityFallbackType})
        pairs.append({in.forceCacheK.isEmpty() ? quant : in.forceCacheK, in.forceCacheV.isEmpty() ? quant : in.forceCacheV});
    const double budgetMb = in.kvBudgetGb * 1024 * 0.98;
    auto perToken = [&](QString k, QString v) {
        if (in.turbo) {
            k = turboQuantFor(k);
            v = turboQuantFor(v);
        }
        const double kf = kvQuantFactor(k);
        const double vf = kvQuantFactor(v);
        if (in.baseKPerTokenMb && in.baseVPerTokenMb && *in.baseKPerTokenMb + *in.baseVPerTokenMb > 0)
            return *in.baseKPerTokenMb * kf + *in.baseVPerTokenMb * vf;
        return in.baseKvPerTokenMb * (kf + vf) / 2;
    };
    std::optional<std::pair<QString, QString>> chosen;
    for (const auto &[k, v] : pairs) {
        const double pt = perToken(k, v);
        if (pt <= 0) {
            chosen = {k, v};
            break;
        }
        const long long maxFit = (long long)(budgetMb / pt);
        if (maxFit >= targetCtx) {
            chosen = {k, v};
            break;
        }
    }
    if (!chosen)
        chosen = pairs.back();
    if (in.turbo)
        return {turboQuantFor(chosen->first), turboQuantFor(chosen->second)};
    return *chosen;
}

std::pair<double, double> kvHeadroomReserve(long long targetCtx, long long nParallel, bool ropeScaling)
{
    const long long slotCount = std::max<long long>(1, nParallel);
    const double absoluteGb = 0.6 * double(slotCount);
    double fractional;
    if (targetCtx > 0) {
        const double steps = std::max(0.0, std::log2(double(targetCtx) / 32768.0));
        fractional = 0.03 + 0.06 * (steps / 5.0);
    } else {
        fractional = 0.03;
    }
    fractional = std::min(std::max(fractional, 0.03), 0.15);
    if (ropeScaling)
        fractional = std::min(fractional * 1.35, 0.20);
    return {pyRound(absoluteGb, 2), pyRound(fractional, 3)};
}

double usableKvBudgetAfterHeadroom(double rawBudgetGb, long long targetCtx, long long nParallel, bool ropeScaling)
{
    const auto [absGb, frac] = kvHeadroomReserve(targetCtx, nParallel, ropeScaling);
    rawBudgetGb = std::max(0.0, rawBudgetGb);
    return std::max(0.0, rawBudgetGb - absGb - frac * rawBudgetGb);
}

long long solveMaxFitCtxWithHeadroom(double rawBudgetGb, double perTokMb, long long nParallel, bool ropeScaling,
                                     bool applyHeadroom)
{
    rawBudgetGb = std::max(0.0, rawBudgetGb);
    if (perTokMb <= 0.0 || rawBudgetGb <= 0.0)
        return 0;
    long long hi = (long long)((rawBudgetGb * 1024.0 * 0.995) / perTokMb);
    if (!applyHeadroom || hi <= 0)
        return std::max<long long>(0, hi);
    auto fits = [&](long long c) {
        const double usable = usableKvBudgetAfterHeadroom(rawBudgetGb, std::max<long long>(2048, c), nParallel, ropeScaling);
        return double(c) * perTokMb <= usable * 1024.0 * 0.995;
    };
    if (fits(hi))
        return hi;
    if (!fits(1))
        return 0;
    long long lo = 1;
    while (lo < hi) {
        const long long mid = (lo + hi + 1) / 2;
        if (fits(mid))
            lo = mid;
        else
            hi = mid - 1;
    }
    return lo;
}

bool mlockUnsafeWithGpu(const hardware::SystemInfo &system, bool forceMlock, const QString &binary,
                        const RuntimeProbe &probe)
{
    if (system.gpus.isEmpty() || forceMlock)
        return false;
    const auto build = binary.isEmpty() ? std::nullopt : probe.buildNumber(binary);
    return !build || *build < kMinDistinctMlockBuild;
}

bool vetoUnsafeMlock(TunedConfig &config, const hardware::SystemInfo &system, bool forceMlock, const QString &binary,
                     const RuntimeProbe &probe)
{
    const auto mode = effectiveLoadMode(config);
    if (mode && (*mode == QLatin1String("mlock") || *mode == QLatin1String("mmap+mlock"))
        && mlockUnsafeWithGpu(system, forceMlock, binary, probe)) {
        config.loadMode = QStringLiteral("auto");
        config.mlock = false;
        config.noMmap = false;
        return true;
    }
    return false;
}

} // namespace autotuner::tuning
