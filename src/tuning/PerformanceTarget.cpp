#include "tuning/PerformanceTarget.h"

#include <QMap>

namespace autotuner::tuning {

namespace {

const QMap<QString, PerformanceTarget> &registry()
{
    static const QMap<QString, PerformanceTarget> r = [] {
        QMap<QString, PerformanceTarget> m;
        PerformanceTarget safe;
        safe.name = QStringLiteral("safe");
        safe.moeVramSafetyGb = 0.30;
        safe.moePlacementCtxTarget = 131072;
        safe.denseVramSafetyGb = 0.30;
        safe.ramSafetyGb = 1.50;
        safe.moeHybridBatch = 1024;
        safe.moeHybridUbatch = 1024;
        safe.moeBatchVramReserveGb = 0.0;
        safe.nParallel = 1;
        safe.denseKvReserveCtx = 65536;
        safe.denseKvRamCapGb = 24.0;
        safe.description = QStringLiteral("Conservative. KV reserved for 128k (MoE) / 64k (dense) context, generous "
                                          "safety bands. Single slot with the full context. Pick this for long-context "
                                          "sessions.");
        m.insert(safe.name, safe);

        PerformanceTarget balanced;
        balanced.name = QStringLiteral("balanced");
        balanced.moeVramSafetyGb = 0.25;
        balanced.moePlacementCtxTarget = 65536;
        balanced.denseVramSafetyGb = 0.25;
        balanced.ramSafetyGb = 1.25;
        balanced.moeHybridBatch = 2048;
        balanced.moeHybridUbatch = 2048;
        balanced.moeBatchVramReserveGb = 0.3;
        balanced.nParallel = 1;
        balanced.denseKvReserveCtx = 32768;
        balanced.denseKvRamCapGb = 16.0;
        balanced.description = QStringLiteral("Default. KV reserved for 64k (MoE) / 32k (dense) context — enough "
                                              "headroom for most chats while letting more weight/expert layers fit on "
                                              "GPU. Single slot.");
        m.insert(balanced.name, balanced);

        PerformanceTarget throughput;
        throughput.name = QStringLiteral("throughput");
        throughput.moeVramSafetyGb = 0.15;
        throughput.moePlacementCtxTarget = 32768;
        throughput.denseVramSafetyGb = 0.15;
        throughput.ramSafetyGb = 1.00;
        throughput.moeHybridBatch = 4096;
        throughput.moeHybridUbatch = 4096;
        throughput.moeBatchVramReserveGb = 0.9;
        throughput.nParallel = 1;
        throughput.denseKvReserveCtx = 16384;
        throughput.denseKvRamCapGb = 8.0;
        throughput.description = QStringLiteral("Aggressive. KV reserved for only 32k (MoE) / 16k (dense) — every spare "
                                                "GB of VRAM goes to weight/expert layers for max tokens/s. Single slot. "
                                                "Not recommended for very long context.");
        m.insert(throughput.name, throughput);

        PerformanceTarget low;
        low.name = QStringLiteral("low_vram");
        low.moeVramSafetyGb = 0.15;
        low.moePlacementCtxTarget = 4096;
        low.denseVramSafetyGb = 0.15;
        low.ramSafetyGb = 1.00;
        low.moeHybridBatch = 1024;
        low.moeHybridUbatch = 1024;
        low.moeBatchVramReserveGb = 0.0;
        low.nParallel = 1;
        low.kvToRam = true;
        low.kvRamCapGb = 32.0;
        low.denseKvReserveCtx = 0;
        low.denseKvRamCapGb = 32.0;
        low.description = QStringLiteral("Max context for low-VRAM / high-RAM systems (e.g. 8 GB VRAM, 64 GB RAM). KV "
                                         "cache moves to system RAM (--no-kv-offload), trading generation speed for far "
                                         "larger context — the only way to reach 90k+ on a 20 GB MoE that barely fits "
                                         "the GPU. Single parallel slot.");
        m.insert(low.name, low);
        return m;
    }();
    return r;
}

} // namespace

QStringList listTargetNames()
{
    return {QStringLiteral("safe"), QStringLiteral("balanced"), QStringLiteral("throughput"), QStringLiteral("low_vram")};
}

std::optional<PerformanceTarget> getTarget(const QString &name)
{
    if (name.isEmpty())
        return std::nullopt;
    const QString key = name.toLower().trimmed();
    if (!registry().contains(key))
        return std::nullopt;
    return registry().value(key);
}

PerformanceTarget resolvePerformanceTarget(const QString &cliChoice, const QString &profileChoice, const QString &dflt)
{
    for (const QString &choice : {cliChoice, profileChoice, dflt})
        if (!choice.isEmpty())
            if (auto t = getTarget(choice))
                return *t;
    return registry().value(kDefaultTargetName);
}

QString describeTargets()
{
    QStringList lines;
    for (const QString &name : listTargetNames())
        lines << QStringLiteral("  %1 %2").arg(name.leftJustified(11), registry().value(name).description);
    return lines.join(QLatin1Char('\n'));
}

} // namespace autotuner::tuning
