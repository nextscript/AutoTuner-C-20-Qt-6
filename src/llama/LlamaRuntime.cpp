#include "llama/LlamaRuntime.h"

#include <QFileInfo>
#include <QHash>
#include <QMutex>
#include <QMutexLocker>
#include <QProcess>
#include <QRegularExpression>
#include <QStandardPaths>

#include <algorithm>

namespace autotuner::llama {

namespace {

QString cacheKey(const QString &binary, const char *kind)
{
    const QFileInfo info(binary);
    return QStringLiteral("%1|%2|%3|%4")
        .arg(info.absoluteFilePath())
        .arg(info.size())
        .arg(info.lastModified().toMSecsSinceEpoch())
        .arg(QLatin1String(kind));
}

QMutex g_cacheMutex;
QHash<QString, std::optional<QString>> g_cache;
QHash<QString, QString> g_failures; // same keys

std::optional<QString> cachedProbe(const QString &binary, const char *kind, const QStringList &args, int timeoutMs,
                                   bool merge, bool requireSuccess, int maxChars)
{
    const QString resolved = resolveBinary(binary);
    if (resolved.isEmpty())
        return std::nullopt;
    const QString key = cacheKey(resolved, kind);
    {
        QMutexLocker lock(&g_cacheMutex);
        if (auto it = g_cache.constFind(key); it != g_cache.constEnd())
            return *it;
    }
    QString failure;
    std::optional<QString> out = runProbe(resolved, args, timeoutMs, merge, requireSuccess, &failure);
    if (out && maxChars > 0)
        out = out->left(maxChars);
    QMutexLocker lock(&g_cacheMutex);
    g_cache.insert(key, out);
    if (!failure.isEmpty())
        g_failures.insert(key, failure);
    return out;
}

} // namespace

std::optional<int> parseBuildNumber(const QString &versionOutput)
{
    static const QRegularExpression current(QStringLiteral("^\\s*version:[^\\r\\n]*?\\(\\s*build\\s+b?(\\d+)\\b"),
                                            QRegularExpression::CaseInsensitiveOption
                                                | QRegularExpression::MultilineOption);
    static const QRegularExpression legacy(QStringLiteral("^\\s*version:\\s*b?(\\d+)(?=\\s|$)"),
                                           QRegularExpression::CaseInsensitiveOption
                                               | QRegularExpression::MultilineOption);
    auto m = current.match(versionOutput);
    if (!m.hasMatch())
        m = legacy.match(versionOutput);
    if (!m.hasMatch())
        return std::nullopt;
    bool ok = false;
    const int n = m.captured(1).toInt(&ok);
    return ok ? std::optional<int>(n) : std::nullopt;
}

std::optional<QString> parseCommit(const QString &versionOutput)
{
    static const QRegularExpression word(QStringLiteral("\\bcommit\\s+([0-9a-f]{7,40})\\b"),
                                         QRegularExpression::CaseInsensitiveOption);
    static const QRegularExpression legacy(QStringLiteral("^\\s*version:[^\\r\\n]*?\\(([0-9a-f]{7,40})\\)\\s*$"),
                                           QRegularExpression::CaseInsensitiveOption
                                               | QRegularExpression::MultilineOption);
    auto m = word.match(versionOutput);
    if (!m.hasMatch())
        m = legacy.match(versionOutput);
    if (!m.hasMatch())
        return std::nullopt;
    return m.captured(1).toLower();
}

DeviceProbe parseDeviceList(const QString &out)
{
    static const QRegularExpression linePat(QStringLiteral("^\\s*([A-Za-z][A-Za-z0-9]*?)(\\d+):\\s*(.+?)\\s*$"),
                                            QRegularExpression::MultilineOption);
    static const QRegularExpression memPat(QStringLiteral("\\s*\\(\\s*(\\d+)\\s*(MiB|MB|GiB|GB)\\s*,\\s*"
                                                          "(\\d+)\\s*(MiB|MB|GiB|GB)\\s*free\\s*\\)\\s*$"));
    auto toMb = [](int value, const QString &unit) {
        return (unit == QLatin1String("GiB") || unit == QLatin1String("GB")) ? value * 1024 : value;
    };
    DeviceProbe probe;
    auto it = linePat.globalMatch(out);
    while (it.hasNext()) {
        const auto m = it.next();
        bool ok = false;
        const int idx = m.captured(2).toInt(&ok);
        if (!ok)
            continue;
        QString rawName = m.captured(3).trimmed();
        int total = 0;
        int freeMb = 0;
        if (const auto mem = memPat.match(rawName); mem.hasMatch()) {
            rawName = rawName.left(mem.capturedStart()).trimmed();
            total = toMb(mem.captured(1).toInt(), mem.captured(2));
            freeMb = std::min(total, toMb(mem.captured(3).toInt(), mem.captured(4)));
        }
        const QString name = rawName.toLower();
        if (!name.isEmpty())
            probe.devices.append(DeviceRecord{m.captured(1), idx, name, total, freeMb});
    }
    probe.authoritative = !probe.devices.isEmpty() || out.toLower().contains(QLatin1String("available devices"));
    return probe;
}

QSet<QString> parseHelpFlags(const QString &helpOutput)
{
    // Identical to tuner._FLAG_RE so capability probing matches Python.
    static const QRegularExpression re(QStringLiteral("(?<![\\w-])-{1,2}[A-Za-z][A-Za-z0-9_-]*"),
                                       QRegularExpression::UseUnicodePropertiesOption);
    QSet<QString> flags;
    auto it = re.globalMatch(helpOutput);
    while (it.hasNext())
        flags.insert(it.next().captured(0));
    return flags;
}

std::optional<QString> runProbe(const QString &program, const QStringList &args, int timeoutMs, bool mergeStderr,
                                bool requireSuccess, QString *failure)
{
    auto failed = [failure](const QString &why) {
        if (failure != nullptr)
            *failure = why;
        return std::nullopt;
    };
    QProcess process;
    process.setProcessChannelMode(mergeStderr ? QProcess::MergedChannels : QProcess::SeparateChannels);
#ifdef Q_OS_WIN
    process.setCreateProcessArgumentsModifier([](QProcess::CreateProcessArguments *a) {
        a->flags |= 0x08000000; // CREATE_NO_WINDOW: no console flash
    });
#endif
    process.start(program, args, QIODevice::ReadOnly);
    if (!process.waitForStarted(timeoutMs))
        return failed(QStringLiteral("it could not be started (%1)").arg(process.errorString()));
    if (!process.waitForFinished(timeoutMs)) {
        process.kill();
        process.waitForFinished(2000);
        return failed(QStringLiteral("no answer within %1 s").arg(double(timeoutMs) / 1000.0));
    }
    if (requireSuccess && (process.exitStatus() != QProcess::NormalExit || process.exitCode() != 0))
        return failed(process.exitStatus() != QProcess::NormalExit
                          ? QStringLiteral("it crashed")
                          : QStringLiteral("exit code %1").arg(process.exitCode()));
    return QString::fromUtf8(process.readAllStandardOutput());
}

QString resolveBinary(const QString &nameOrPath)
{
    if (nameOrPath.isEmpty())
        return {};
    const QFileInfo info(nameOrPath);
    if (info.isFile())
        return info.absoluteFilePath();
    if (nameOrPath.contains(QLatin1Char('/')) || nameOrPath.contains(QLatin1Char('\\')))
        return {};
    return QStandardPaths::findExecutable(nameOrPath);
}

std::optional<QString> probeVersionOutput(const QString &binary)
{
    return cachedProbe(binary, "version", {QStringLiteral("--version")}, 6000, true, false, 4096);
}

std::optional<int> probeBuildNumber(const QString &binary)
{
    const auto out = probeVersionOutput(binary);
    return out ? parseBuildNumber(*out) : std::nullopt;
}

QString probeBuildInfo(const QString &binary)
{
    const QString out = probeVersionOutput(binary).value_or(QString());
    const auto build = parseBuildNumber(out);
    if (!build)
        return {};
    const auto commit = parseCommit(out);
    return commit ? QStringLiteral("b%1-%2").arg(*build).arg(*commit) : QStringLiteral("b%1").arg(*build);
}

DeviceProbe probeDevices(const QString &binary)
{
    // hardware._run: stdout only, success required, 15 s timeout.
    const auto out = cachedProbe(binary, "devices", {QStringLiteral("--list-devices")}, 15000, false, true, 0);
    return out ? parseDeviceList(*out) : DeviceProbe{};
}

std::optional<QString> probeHelpText(const QString &binary)
{
    return cachedProbe(binary, "help", {QStringLiteral("--help")}, 6000, true, true, 0);
}

void clearProbeCache()
{
    QMutexLocker lock(&g_cacheMutex);
    g_cache.clear();
    g_failures.clear();
}

void warmProbeCache(const QString &binary)
{
    if (binary.isEmpty())
        return;
    probeVersionOutput(binary);
    probeHelpText(binary);
}

QString probeFailure(const QString &binary)
{
    const QString resolved = resolveBinary(binary);
    if (resolved.isEmpty())
        return QStringLiteral("the file was not found");
    if (probeHelpText(binary))
        return {};
    QMutexLocker lock(&g_cacheMutex);
    return g_failures.value(cacheKey(resolved, "help"));
}

QSet<QString> probeHelpFlags(const QString &binary)
{
    const auto out = probeHelpText(binary);
    return out ? parseHelpFlags(*out) : QSet<QString>{};
}

const QStringList &moeDeviceCacheFlagAliases()
{
    static const QStringList aliases{QStringLiteral("--moe-cache-mib")};
    return aliases;
}

const QStringList &moeHostCacheFlagAliases()
{
    static const QStringList aliases{QStringLiteral("--moe-cache-host-mib")};
    return aliases;
}

MoeCacheCapabilities moeCacheCapabilitiesFromFlags(const QSet<QString> &flags)
{
    MoeCacheCapabilities out;
    for (const QString &flag : moeDeviceCacheFlagAliases())
        if (flags.contains(flag)) {
            out.deviceCache = true;
            out.deviceCacheFlag = flag;
            break;
        }
    for (const QString &flag : moeHostCacheFlagAliases())
        if (flags.contains(flag)) {
            out.hostCache = true;
            out.hostCacheFlag = flag;
            break;
        }
    out.cacheFit = out.deviceCache && flags.contains(QStringLiteral("--moe-cache-fit"));
    return out;
}

MoeCacheCapabilities detectMoeCacheCapabilities(const QString &binary)
{
    return moeCacheCapabilitiesFromFlags(probeHelpFlags(binary));
}

OverrideCapabilities overrideCapabilitiesFromFlags(const QSet<QString> &flags)
{
    OverrideCapabilities out;
    // tuner.parse_runtime_capabilities_from_help: text without -m / --model is
    // not a llama.cpp help page, so nothing is concluded from it.
    out.known = flags.contains(QStringLiteral("-m")) || flags.contains(QStringLiteral("--model"));
    if (!out.known)
        return out;
    out.overrideKv = flags.contains(QStringLiteral("--override-kv"));
    out.reasoningBudget = flags.contains(QStringLiteral("--reasoning-budget"));
    out.reasoningBudgetMessage = flags.contains(QStringLiteral("--reasoning-budget-message"));
    out.reasoningBudgetMin = flags.contains(QStringLiteral("--reasoning-budget-min"));
    out.yarnAttnFactor = flags.contains(QStringLiteral("--yarn-attn-factor"));
    out.cacheDisk = flags.contains(QStringLiteral("--cache-disk"));
    out.kvUnifiedPreempt = flags.contains(QStringLiteral("--kv-unified-preempt"));
    out.kvOffloadDir = flags.contains(QStringLiteral("--kv-offload-dir"));
    return out;
}

OverrideCapabilities detectOverrideCapabilities(const QString &binary)
{
    return binary.isEmpty() ? OverrideCapabilities{} : overrideCapabilitiesFromFlags(probeHelpFlags(binary));
}

namespace {

// The value list that follows `flag` in llama.cpp's help layout:
//   -ctk,  --cache-type-k TYPE   KV cache data type for K
//                                allowed values: f32, f16, bf16, q8_0, ...
std::optional<QSet<QString>> allowedValuesForFlag(const QStringList &lines, const QString &flag)
{
    const QRegularExpression flagRe(QStringLiteral("(?<![\\w-])%1(?![\\w-])").arg(QRegularExpression::escape(flag)));
    static const QRegularExpression optionStart(QStringLiteral("^\\s*-{1,2}[A-Za-z]"));
    static const QRegularExpression allowed(QStringLiteral("allowed values?\\s*:\\s*(.*)$"),
                                            QRegularExpression::CaseInsensitiveOption);
    static const QRegularExpression separators(QStringLiteral("[,\\s]+"));
    for (qsizetype i = 0; i < lines.size(); ++i) {
        if (!optionStart.match(lines[i]).hasMatch() || !flagRe.match(lines[i]).hasMatch())
            continue;
        for (qsizetype j = i; j < std::min<qsizetype>(lines.size(), i + 8); ++j) {
            if (j > i && optionStart.match(lines[j]).hasMatch())
                break;
            const auto m = allowed.match(lines[j]);
            if (!m.hasMatch())
                continue;
            QSet<QString> out;
            for (const QString &part : m.captured(1).split(separators, Qt::SkipEmptyParts)) {
                const QString v = part.trimmed().toLower();
                if (!v.isEmpty() && !v.startsWith(QLatin1Char('(')))
                    out.insert(v);
            }
            if (!out.isEmpty())
                return out;
        }
    }
    return std::nullopt;
}

} // namespace

KvCacheCapabilities parseKvCacheCapabilities(const QString &helpOutput)
{
    KvCacheCapabilities caps;
    const QStringList lines = helpOutput.split(QLatin1Char('\n'));
    const auto keys = allowedValuesForFlag(lines, QStringLiteral("--cache-type-k"));
    const auto values = allowedValuesForFlag(lines, QStringLiteral("--cache-type-v"));
    if (!keys || !values)
        return caps;
    caps.known = true;
    caps.keyTypes = *keys;
    caps.valueTypes = *values;
    return caps;
}

KvCacheCapabilities detectKvCacheCapabilities(const QString &binary)
{
    const auto out = probeHelpText(binary);
    return out ? parseKvCacheCapabilities(*out) : KvCacheCapabilities{};
}

} // namespace autotuner::llama
