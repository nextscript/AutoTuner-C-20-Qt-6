#include "llama/LlamaRuntime.h"

#include <QFileInfo>
#include <QHash>
#include <QMutex>
#include <QMutexLocker>
#include <QProcess>
#include <QRegularExpression>
#include <QStandardPaths>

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
    std::optional<QString> out = runProbe(resolved, args, timeoutMs, merge, requireSuccess);
    if (out && maxChars > 0)
        out = out->left(maxChars);
    QMutexLocker lock(&g_cacheMutex);
    g_cache.insert(key, out);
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
                                bool requireSuccess)
{
    QProcess process;
    process.setProcessChannelMode(mergeStderr ? QProcess::MergedChannels : QProcess::SeparateChannels);
#ifdef Q_OS_WIN
    process.setCreateProcessArgumentsModifier([](QProcess::CreateProcessArguments *a) {
        a->flags |= 0x08000000; // CREATE_NO_WINDOW: no console flash
    });
#endif
    process.start(program, args, QIODevice::ReadOnly);
    if (!process.waitForStarted(timeoutMs))
        return std::nullopt;
    if (!process.waitForFinished(timeoutMs)) {
        process.kill();
        process.waitForFinished(2000);
        return std::nullopt;
    }
    if (requireSuccess && (process.exitStatus() != QProcess::NormalExit || process.exitCode() != 0))
        return std::nullopt;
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

QSet<QString> probeHelpFlags(const QString &binary)
{
    const auto out = cachedProbe(binary, "help", {QStringLiteral("--help")}, 6000, true, true, 0);
    return out ? parseHelpFlags(*out) : QSet<QString>{};
}

} // namespace autotuner::llama
