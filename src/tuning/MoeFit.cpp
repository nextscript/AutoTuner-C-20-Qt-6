#include "tuning/MoeFit.h"

#include "gguf/MetadataCache.h"
#include "tuning/MoeDiskCache.h"
#include "tuning/TunedConfig.h"

#include <QDir>
#include <QFileInfo>
#include <QRegularExpression>

namespace autotuner::tuning {

namespace {

const QString &fitTag()
{
    static const QString tag = QStringLiteral("common_moe_cache_fit:");
    return tag;
}

// Sanity bounds, not limits of the server: values beyond them mean that the
// output was misread or damaged.
constexpr long long kMaxPlausibleThreads = 4096;
constexpr long long kMaxPlausibleBatch = 1LL << 20;

} // namespace

bool isNativeMoeMode(const QString &mode)
{
    return mode.trimmed().toLower() == QLatin1String(kMoeModeNative);
}

QString normalizeMoeCacheMode(const QString &mode)
{
    const QString m = mode.trimmed().toLower();
    return m == QLatin1String("manual") || m == QLatin1String("off") || m == QLatin1String(kMoeModeNative)
               ? m
               : QStringLiteral("auto");
}

const QStringList &moeFitManagedKeys()
{
    static const QStringList keys{QStringLiteral("threads"),   QStringLiteral("batch_threads"), QStringLiteral("batch"),
                                  QStringLiteral("ubatch"),    QStringLiteral("load_mode"),     QStringLiteral("n_cpu_moe"),
                                  QStringLiteral("moe_device_cache")};
    return keys;
}

QStringList normalizeMoeFitOverrides(const QStringList &keys)
{
    QStringList out;
    for (const QString &key : moeFitManagedKeys())
        if (keys.contains(key))
            out << key;
    return out;
}

bool moeFitPicks(const TunedConfig &config, const QString &key)
{
    if (!config.isMoe || !isNativeMoeMode(config.moeCacheMode) || !moeFitManagedKeys().contains(key))
        return false;
    // 0 cannot be passed as a value of its own: llama.cpp would pick anyway.
    if (key == QLatin1String("n_cpu_moe") && config.nCpuMoe.value_or(0) <= 0)
        return true;
    if (key == QLatin1String("moe_device_cache") && config.requestedMoeDeviceCacheMib.value_or(0) <= 0)
        return true;
    return !config.moeFitOverrides.contains(key);
}

bool adoptMoeFitArgument(TunedConfig &config)
{
    const QString flag = QStringLiteral("--moe-cache-fit");
    if (!config.isMoe || !config.extraCliFlags.contains(flag) || normalizeMoeCacheMode(config.moeCacheMode) != QLatin1String("auto"))
        return false;
    config.extraCliFlags.removeAll(flag);
    config.moeCacheMode = QString::fromLatin1(kMoeModeNative);
    return true;
}

bool moeFitKeepsExpertsInCpu(const TunedConfig &config)
{
    return moeFitPicks(config, QStringLiteral("n_cpu_moe")) && !config.unifiedMemory && config.ngl > 0
           && config.nCpuMoe.value_or(0) > 0;
}

bool MoeFitReport::sameValues(const MoeFitReport &o) const
{
    return status == o.status && expertsInCpu == o.expertsInCpu && cacheMib == o.cacheMib && loadMode == o.loadMode
           && threads == o.threads && batchThreads == o.batchThreads && ubatch == o.ubatch && batch == o.batch;
}

QString MoeFitReport::summary() const
{
    switch (status) {
    case Status::Applied: {
        QStringList parts;
        if (expertsInCpu)
            parts << QStringLiteral("all experts in RAM");
        parts << QStringLiteral("MoE cache %1 MiB").arg(cacheMib) << QStringLiteral("load mode %1").arg(loadMode)
              << QStringLiteral("threads %1 / %2").arg(threads).arg(batchThreads) << QStringLiteral("ubatch %1").arg(ubatch);
        if (batch)
            parts << QStringLiteral("batch %1").arg(*batch);
        return QStringLiteral("llama.cpp chose: %1").arg(parts.join(QStringLiteral(", ")));
    }
    case Status::ModelFits:
        return QStringLiteral("llama.cpp uses no MoE cache: the model fits into the GPU memory");
    case Status::Unchanged:
        return QStringLiteral("llama.cpp changed nothing: %1").arg(message);
    case Status::Invalid:
        return QStringLiteral("The values reported by llama.cpp could not be read: %1").arg(message);
    case Status::Missing:
        break;
    }
    return QStringLiteral("llama.cpp did not report the values it chose");
}

Json MoeFitReport::toJson() const
{
    static const char *const names[] = {"missing", "applied", "model_fits", "unchanged", "invalid"};
    Json j = Json::object();
    j["status"] = names[int(status)];
    if (!message.isEmpty())
        j["message"] = message.toStdString();
    if (!applied())
        return j;
    j["experts_in_cpu"] = expertsInCpu;
    j["moe_device_cache"] = cacheMib;
    j["cpu_share"] = cpuShare;
    j["load_mode"] = loadMode.toStdString();
    j["threads"] = threads;
    j["batch_threads"] = batchThreads;
    j["ubatch"] = ubatch;
    if (batch)
        j["batch"] = *batch;
    if (coveragePercent)
        j["coverage_percent"] = *coveragePercent;
    return j;
}

MoeFitReport MoeFitReport::fromJson(const Json &j)
{
    MoeFitReport r;
    if (!j.is_object())
        return r;
    auto text = [&j](const char *key) {
        return j.contains(key) && j[key].is_string() ? QString::fromStdString(j[key].get<std::string>()) : QString();
    };
    auto number = [&j](const char *key) {
        return j.contains(key) && j[key].is_number() ? std::optional<double>(j[key].get<double>()) : std::nullopt;
    };
    const QString status = text("status");
    r.message = text("message");
    r.status = status == QLatin1String("applied")      ? Status::Applied
               : status == QLatin1String("model_fits") ? Status::ModelFits
               : status == QLatin1String("unchanged")  ? Status::Unchanged
               : status == QLatin1String("invalid")    ? Status::Invalid
                                                       : Status::Missing;
    if (!r.applied())
        return r;
    r.expertsInCpu = j.contains("experts_in_cpu") && j["experts_in_cpu"] == true;
    r.cacheMib = (long long)number("moe_device_cache").value_or(0);
    r.cpuShare = number("cpu_share").value_or(0);
    r.loadMode = text("load_mode");
    r.threads = (long long)number("threads").value_or(0);
    r.batchThreads = (long long)number("batch_threads").value_or(0);
    r.ubatch = (long long)number("ubatch").value_or(0);
    if (const auto b = number("batch"))
        r.batch = (long long)*b;
    r.coveragePercent = number("coverage_percent");
    if (r.cacheMib <= 0 || r.threads <= 0 || r.batchThreads <= 0 || r.ubatch <= 0) {
        r = {};
        r.status = Status::Invalid;
        r.message = QStringLiteral("stored values are incomplete");
    }
    return r;
}

bool isMoeFitLogLine(const QString &line)
{
    return line.contains(fitTag());
}

MoeFitReport parseMoeFitLog(const QStringList &lines, bool expertsGiven)
{
    // common/common.cpp: LOG_INF("%s: same as: %s--moe-cache-mib %zu --moe-cache-cpu-share %.2f -lm %s -t %d -tb %d -ub %d%s")
    static const QRegularExpression same(
        QStringLiteral("^same as: (-cmoe )?--moe-cache-mib (\\d{1,9}) --moe-cache-cpu-share (\\d{1,3}\\.\\d{2}) "
                       "-lm (none|mmap|mlock|mmap\\+mlock|dio) -t (\\d{1,6}) -tb (\\d{1,6}) -ub (\\d{1,8})(?: -b (\\d{1,8}))?$"));
    static const QRegularExpression coverage(QStringLiteral("^the cache holds (\\d{1,3})% of the "));
    MoeFitReport out;
    std::optional<MoeFitReport> found;
    std::optional<double> share;
    auto invalid = [](const QString &why) {
        MoeFitReport r;
        r.status = MoeFitReport::Status::Invalid;
        r.message = why;
        return r;
    };
    for (const QString &raw : lines) {
        const qsizetype at = raw.indexOf(fitTag());
        if (at < 0)
            continue;
        const QString text = raw.mid(at + fitTag().size()).trimmed();
        if (text.startsWith(QLatin1String("same as:"))) {
            const auto m = same.match(text);
            if (!m.hasMatch())
                return invalid(QStringLiteral("unknown format"));
            MoeFitReport r;
            r.status = MoeFitReport::Status::Applied;
            r.expertsInCpu = expertsGiven || !m.captured(1).isEmpty();
            r.cacheMib = m.captured(2).toLongLong();
            r.cpuShare = m.captured(3).toDouble();
            r.loadMode = m.captured(4);
            r.threads = m.captured(5).toLongLong();
            r.batchThreads = m.captured(6).toLongLong();
            r.ubatch = m.captured(7).toLongLong();
            if (!m.captured(8).isEmpty())
                r.batch = m.captured(8).toLongLong();
            const bool plausible = r.cacheMib > 0 && r.cacheMib <= kMaxMoeCacheMib && r.cpuShare <= 1.0 && r.threads > 0
                                   && r.threads <= kMaxPlausibleThreads && r.batchThreads > 0
                                   && r.batchThreads <= kMaxPlausibleThreads && r.ubatch > 0 && r.ubatch <= kMaxPlausibleBatch
                                   && (!r.batch || (*r.batch >= r.ubatch && *r.batch <= kMaxPlausibleBatch));
            if (!plausible)
                return invalid(QStringLiteral("a value is out of range"));
            if (found && !found->sameValues(r))
                return invalid(QStringLiteral("two different results in one start"));
            found = r;
        } else if (text.endsWith(QLatin1String("nothing is changed"))
                   || text.startsWith(QLatin1String("failed to measure the memory use"))) {
            out.status = MoeFitReport::Status::Unchanged;
            out.message = text.left(300);
        } else if (text.startsWith(QLatin1String("the model fits in the device memory"))) {
            out.status = MoeFitReport::Status::ModelFits;
            out.message = text.left(300);
        } else if (const auto c = coverage.match(text); c.hasMatch() && c.captured(1).toInt() <= 100) {
            share = c.captured(1).toDouble();
        }
    }
    if (!found)
        return out;
    found->coveragePercent = share;
    return *found;
}

void applyMoeFitReport(TunedConfig &config, const MoeFitReport &r, long long layers)
{
    if (!r.applied())
        return;
    auto open = [&config](const char *key) { return moeFitPicks(config, QString::fromLatin1(key)); };
    if (open("threads"))
        config.threads = r.threads;
    if (open("batch_threads"))
        config.batchThreads = r.batchThreads;
    if (open("ubatch"))
        config.ubatch = r.ubatch;
    if (open("batch") && r.batch)
        config.batch = *r.batch;
    config.batch = std::max(config.batch, config.ubatch);
    if (open("load_mode")) {
        config.loadMode = r.loadMode;
        config.mlock = r.loadMode.contains(QLatin1String("mlock"));
        config.noMmap = r.loadMode == QLatin1String("none") || r.loadMode == QLatin1String("mlock");
    }
    if (open("n_cpu_moe") && r.expertsInCpu && layers > 0)
        config.nCpuMoe = layers;
    if (open("moe_device_cache"))
        config.moeDeviceCacheMib = r.cacheMib;
}

Json moeFitBinaryIdentity(const QString &binary, std::optional<int> buildNumber)
{
    if (binary.isEmpty())
        return Json::object();
    qint64 size = 0;
    long long mtime = 0;
    if (!gguf::statSignature(binary, &size, &mtime))
        return Json::object();
    Json j{{"path", QDir::cleanPath(QDir::fromNativeSeparators(QFileInfo(binary).absoluteFilePath())).toStdString()},
           {"size", size},
           {"mtime_ns", mtime}};
    if (buildNumber)
        j["build"] = *buildNumber;
    return j;
}

QString moeFitBinaryChange(const Json &saved, const Json &current)
{
    if (!saved.is_object() || saved.empty())
        return QString();
    auto text = [](const Json &j, const char *key) {
        const Json *v = py::get(j, key);
        return v != nullptr && v->is_string() ? QString::fromStdString(v->get<std::string>()) : QString();
    };
    auto number = [](const Json &j, const char *key) -> std::optional<long long> {
        const Json *v = py::get(j, key);
        if (v == nullptr || !v->is_number_integer())
            return std::nullopt;
        return v->get<long long>();
    };
    if (!current.is_object() || current.empty())
        return QStringLiteral("the llama.cpp build it was saved with is not available");
    const auto oldBuild = number(saved, "build"), newBuild = number(current, "build");
    const bool otherBuild = oldBuild && newBuild && *oldBuild != *newBuild;
#ifdef Q_OS_WIN
    const Qt::CaseSensitivity cs = Qt::CaseInsensitive;
#else
    const Qt::CaseSensitivity cs = Qt::CaseSensitive;
#endif
    if (text(saved, "path").compare(text(current, "path"), cs) != 0)
        return QStringLiteral("saved with another llama.cpp build");
    if (number(saved, "size") != number(current, "size") || number(saved, "mtime_ns") != number(current, "mtime_ns")
        || otherBuild)
        return QStringLiteral("the llama.cpp build was replaced since it was saved");
    return QString();
}

} // namespace autotuner::tuning
