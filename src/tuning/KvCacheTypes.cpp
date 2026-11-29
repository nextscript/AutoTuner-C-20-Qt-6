#include "tuning/KvCacheTypes.h"

#include "tuning/KvMath.h"

#include <algorithm>

namespace autotuner::tuning {

namespace {

const QStringList &experimentalTypes()
{
    static const QStringList types{QStringLiteral("q2_0"), QStringLiteral("q2_1"), QStringLiteral("q2_0m")};
    return types;
}

bool isTurbo(const QString &type)
{
    return type.toLower().startsWith(QLatin1String("turbo")) || type.toLower() == QLatin1String("tq3_0");
}

QString displayType(const QString &type)
{
    return type.toUpper();
}

} // namespace

bool isExperimentalKvType(const QString &type)
{
    return experimentalTypes().contains(type.trimmed().toLower());
}

bool experimentalKvTypeBackendsOk(const QStringList &runtimeBackends)
{
    for (const QString &backend : runtimeBackends) {
        const QString b = backend.trimmed().toLower();
        if (b != QLatin1String("cpu") && b != QLatin1String("vulkan"))
            return false;
    }
    return true;
}

bool kvTypeUsable(const QString &type, bool key, const llama::KvCacheCapabilities &caps,
                  const QStringList &runtimeBackends)
{
    const QString t = type.trimmed().toLower();
    if (t.isEmpty())
        return false;
    Q_UNUSED(runtimeBackends); // the backend only produces a warning (see resolveKvCacheTypesForLaunch)
    const bool listed = key ? caps.supportsKey(t) : caps.supportsValue(t);
    // TurboQuant types are fork-only and already guarded by their own warning;
    // a fork's help text may not list them in the mainline format.
    if (!caps.known || isTurbo(t))
        return true;
    return listed;
}

QStringList availableKvTypes(const QStringList &base, const llama::KvCacheCapabilities &caps,
                             const QStringList &runtimeBackends, bool key)
{
    Q_UNUSED(runtimeBackends);
    // The 2-bit types are always selectable and lead the list (smallest
    // first): q2_0, then q2_1 - or the q2_0m draft name of q2_1 when the build
    // lists only that spelling. The rest keeps the order of `base`.
    auto listed = [&](const char *t) {
        return key ? caps.supportsKey(QString::fromLatin1(t)) : caps.supportsValue(QString::fromLatin1(t));
    };
    const bool draftNameOnly = caps.known && !listed("q2_1") && listed("q2_0m");
    QStringList out{QStringLiteral("q2_0"), draftNameOnly ? QStringLiteral("q2_0m") : QStringLiteral("q2_1")};
    for (const QString &type : base)
        if (!isExperimentalKvType(type))
            out << type;
    return out;
}

QStringList resolveKvCacheTypesForLaunch(TunedConfig &config, const llama::KvCacheCapabilities &caps,
                                         const QStringList &runtimeBackends)
{
    static const QStringList fallbacks{QStringLiteral("q4_0"), QStringLiteral("iq4_nl"), QStringLiteral("q8_0"),
                                       QStringLiteral("f16")};
    QStringList notes;
    auto resolve = [&](QString &type, bool key) {
        if (type.isEmpty() || kvTypeUsable(type, key, caps, runtimeBackends))
            return;
        QString replacement = QStringLiteral("f16");
        for (const QString &candidate : fallbacks)
            if (kvTypeUsable(candidate, key, caps, runtimeBackends)) {
                replacement = candidate;
                break;
            }
        const QString note = QStringLiteral("%1 KV cache (%2) not supported by the selected llama.cpp build; fallback to %3")
                                 .arg(displayType(type), key ? QStringLiteral("K") : QStringLiteral("V"),
                                      displayType(replacement));
        type = replacement;
        notes << note;
    };
    const QString oldK = config.cacheK;
    const QString oldV = config.cacheV;
    resolve(config.cacheK, true);
    resolve(config.cacheV, false);
    // The user's choice is kept on other backends; only say what upstream covers.
    QStringList warnings;
    if ((isExperimentalKvType(config.cacheK) || isExperimentalKvType(config.cacheV))
        && !experimentalKvTypeBackendsOk(runtimeBackends))
        warnings << QStringLiteral("%1 KV cache is experimental and implemented upstream for CPU and Vulkan only; the "
                                   "selected backend (%2) may reject it or run it slowly")
                        .arg(displayType(isExperimentalKvType(config.cacheK) ? config.cacheK : config.cacheV),
                             runtimeBackends.join(QStringLiteral(", ")));
    if (notes.isEmpty())
        return warnings;
    // Keep the memory estimate honest for the plans that follow (MoE caches).
    const double keyShare = std::clamp(config.kvKeyFraction, 0.0, 1.0);
    const double keyScale = keyShare * kvQuantFactor(config.cacheK) / kvQuantFactor(oldK);
    const double valueScale = (1.0 - keyShare) * kvQuantFactor(config.cacheV) / kvQuantFactor(oldV);
    const double scale = keyScale + valueScale;
    if (scale > 0) {
        config.kvKeyFraction = keyScale / scale;
        config.estimatedKvGb *= scale;
        config.kvVramGb *= scale;
        config.kvRamGb *= scale;
    }
    config.memoryAdjustments << notes;
    return notes + warnings;
}

} // namespace autotuner::tuning
