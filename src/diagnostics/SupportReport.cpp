// Port of diagnostics.py: privacy-conscious support report.

#include "diagnostics/SupportReport.h"

#include "core/AppPaths.h"
#include "diagnostics/Diagnostics.h"
#include "diagnostics/MetadataInventory.h"
#include "settings/AppSettings.h"

#include <QCoreApplication>
#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QRegularExpression>
#include <QSysInfo>
#include <QTimeZone>

#include <algorithm>

#ifndef AUTOTUNER_APP_VERSION
#define AUTOTUNER_APP_VERSION "0.0.0"
#endif

namespace autotuner::diagnostics {

namespace {

QString fmt1(double value)
{
    return QString::number(value, 'f', 1);
}

QString pathName(const QString &path)
{
    QString p = path;
    while (p.size() > 1 && (p.endsWith(QLatin1Char('/')) || p.endsWith(QLatin1Char('\\'))))
        p.chop(1);
    return QFileInfo(p).fileName();
}

QString pythonPlatform()
{
#if defined(Q_OS_WIN)
    // platform.platform(): "Windows-<release>-<version>-SP<n>"; modern
    // Windows reports no service pack (SP0).
    // Server editions: Qt says "server2022", Python's release is "2022Server".
    QString release = QSysInfo::productVersion();
    if (release.startsWith(QLatin1String("server")))
        release = release.mid(6) + QStringLiteral("Server");
    return QStringLiteral("Windows-%1-%2-SP0").arg(release, QSysInfo::kernelVersion());
#elif defined(Q_OS_MACOS)
    return QStringLiteral("macOS-%1-%2").arg(QSysInfo::productVersion(), QSysInfo::currentCpuArchitecture());
#else
    return QStringLiteral("%1-%2-%3").arg(QSysInfo::kernelType().left(1).toUpper() + QSysInfo::kernelType().mid(1),
                                          QSysInfo::kernelVersion(), QSysInfo::currentCpuArchitecture());
#endif
}

QString pythonMachine()
{
    const QString arch = QSysInfo::currentCpuArchitecture();
#if defined(Q_OS_WIN)
    if (arch == QLatin1String("x86_64"))
        return QStringLiteral("AMD64");
    if (arch == QLatin1String("arm64"))
        return QStringLiteral("ARM64");
    if (arch == QLatin1String("i386"))
        return QStringLiteral("x86");
#endif
    return arch.isEmpty() ? QStringLiteral("?") : arch;
}

const QString kRule(80, QLatin1Char('-'));

} // namespace

SupportReportHeader currentSupportHeader()
{
    SupportReportHeader h;
    h.generatedUtc = QDateTime::currentDateTimeUtc().toString(QStringLiteral("yyyy-MM-ddTHH:mm:ss")) + QStringLiteral("+00:00");
    h.appVersion = QStringLiteral(AUTOTUNER_APP_VERSION);
    QString exe;
    if (QCoreApplication::instance() != nullptr)
        exe = QFileInfo(QCoreApplication::applicationFilePath()).fileName();
    h.runtimeLine = QStringLiteral("Qt: %1 (%2)").arg(QString::fromLatin1(qVersion()), exe);
    h.runtimeKind = QStringLiteral("native binary");
    h.platform = pythonPlatform();
    h.machine = pythonMachine();
    return h;
}

QString supportTailText(const std::optional<QString> &path, qint64 maxBytes)
{
    if (!path)
        return {};
    QFile file(*path);
    if (!file.open(QIODevice::ReadOnly))
        return {};
    const qint64 size = file.size();
    if (!file.seek(std::max<qint64>(0, size - maxBytes)))
        return {};
    const QByteArray raw = file.read(maxBytes);
    return py::decodeUtf8Replace(raw);
}

QString supportAppRoot()
{
    if (QCoreApplication::instance() == nullptr)
        return {};
    return settings::pyResolve(QCoreApplication::applicationDirPath());
}

QString redactSupportText(const QString &text, const QStringList &roots, const QString &appRoot, bool caseInsensitive)
{
    QList<std::pair<QString, QString>> replacements;
    replacements.append({settings::pyResolve(pyHome()), QStringLiteral("~")});
    int index = 0;
    for (const QString &raw : roots) {
        ++index;
        replacements.append({settings::pyResolve(raw), QStringLiteral("<MODEL_ROOT_%1>").arg(index)});
    }
    if (!appRoot.isEmpty())
        replacements.append({appRoot, QStringLiteral("<AUTOTUNER_APP>")});
    std::stable_sort(replacements.begin(), replacements.end(), [](const auto &a, const auto &b) {
        return py::codePointCount(a.first) > py::codePointCount(b.first);
    });
    QString out = text;
    const Qt::CaseSensitivity cs = caseInsensitive ? Qt::CaseInsensitive : Qt::CaseSensitive;
    for (const auto &[source, replacement] : replacements) {
        if (source.isEmpty())
            continue;
        QStringList variants{source};
        for (const QString &v : {QString(source).replace(QLatin1Char('\\'), QLatin1Char('/')),
                                 QString(source).replace(QLatin1Char('/'), QLatin1Char('\\'))})
            if (!variants.contains(v))
                variants << v;
        for (const QString &variant : variants)
            out.replace(variant, replacement, cs);
    }
    using RE = QRegularExpression;
    const auto opts = RE::UseUnicodePropertiesOption | RE::CaseInsensitiveOption;
    static const RE bearer(QStringLiteral(R"(\bBearer\s+[A-Za-z0-9._~+/=-]+)"), opts);
    static const RE flags(QStringLiteral(R"((--(?:api-key|connect-code|hf-token)|-hft)(?:\s+|=)(?!<redacted>)[^\s"']+)"), opts);
    static const RE pairs(
        QStringLiteral(R"(\b(api[_-]?key|access[_-]?token|authorization|password|secret)\s*[:=]\s*[^\r\n,;]+)"), opts);
    out.replace(bearer, QStringLiteral("Bearer <redacted>"));
    out.replace(flags, QStringLiteral("\\1 <redacted>"));
    out.replace(pairs, QStringLiteral("\\1=<redacted>"));
    return out;
}

QStringList formatSystemSupport(const std::optional<hardware::SystemInfo> &system)
{
    if (!system)
        return {QStringLiteral("Hardware snapshot: unavailable")};
    const hardware::SystemInfo &s = *system;
    QStringList lines{
        QStringLiteral("OS snapshot: %1").arg(s.osName),
        QStringLiteral("CPU: %1").arg(s.cpuName),
        QStringLiteral("CPU cores: %1 physical / %2 logical").arg(s.cpuCoresPhysical).arg(s.cpuCoresLogical),
        QStringLiteral("RAM: %1 GiB free / %2 GiB total").arg(fmt1(s.freeRamGb), fmt1(s.totalRamGb)),
    };
    if (s.gpus.isEmpty())
        lines << QStringLiteral("GPUs: none selected/detected");
    for (qsizetype i = 0; i < s.gpus.size(); ++i) {
        const hardware::GpuInfo &gpu = s.gpus[i];
        const QString backend = gpu.runtimeBackend && !gpu.runtimeBackend->isEmpty() ? *gpu.runtimeBackend : QStringLiteral("?");
        const QString device = gpu.runtimeDevice && !gpu.runtimeDevice->isEmpty() ? *gpu.runtimeDevice : QStringLiteral("?");
        lines << QString::fromUtf8("GPU %1: %2 · %3/%4 GiB free/total · backend=%5 · device=%6")
                     .arg(QString::number(i), gpu.name, fmt1(gpu.freeVramGb()), fmt1(gpu.totalVramGb()), backend, device);
    }
    return lines;
}

QString formatSupportReport(const SupportReportInputs &in, const std::optional<SupportReportHeader> &headerIn,
                            const std::optional<gguf::CacheStats> &cacheIn, const std::optional<QString> &appRootIn)
{
    const SupportReportHeader header = headerIn ? *headerIn : currentSupportHeader();
    const gguf::CacheStats cache = cacheIn ? *cacheIn : gguf::MetadataCache::instance().stats();
    QStringList lines{
        QStringLiteral("AutoTuner support report"),
        QString(80, QLatin1Char('=')),
        QStringLiteral("Generated (UTC): %1").arg(header.generatedUtc),
        QStringLiteral("AutoTuner: v%1").arg(header.appVersion),
        header.runtimeLine,
        QStringLiteral("Runtime: %1").arg(header.runtimeKind),
        QStringLiteral("Platform: %1").arg(header.platform),
        QStringLiteral("Machine: %1").arg(header.machine.isEmpty() ? QStringLiteral("?") : header.machine),
        QStringLiteral("Debug mode: %1").arg(in.debugEnabled ? QStringLiteral("on") : QStringLiteral("off")),
        QString(),
        QStringLiteral("Privacy boundary"),
        kRule,
        QStringLiteral("No prompts, API payloads, credentials, environment-variable values, raw settings,"),
        QStringLiteral("or llama-server output are included. Known home/model paths are redacted in the"),
        QStringLiteral("bounded AutoTuner application-log tail below."),
        QString(),
        QStringLiteral("Hardware"),
        kRule,
    };
    lines << formatSystemSupport(in.system);
    lines << QString() << QStringLiteral("llama.cpp builds") << kRule
          << QStringLiteral("Discovered builds: %1").arg(in.forks.size());
    lines << QStringLiteral("Active build folder: %1").arg(in.activeFork ? pathName(*in.activeFork) : QStringLiteral("none"));
    for (qsizetype i = 0; i < std::min<qsizetype>(in.forks.size(), 128); ++i)
        lines << QStringLiteral("- %1").arg(in.forks[i].first);
    lines << QString() << QStringLiteral("Scanner") << kRule << QStringLiteral("Models: %1").arg(in.models.size())
          << QStringLiteral("Configured active roots: %1").arg(in.modelRoots.size())
          << QStringLiteral("Metadata cache: %1 entries, %2 hit(s), %3 miss(es), up to %4 worker(s)")
                 .arg(cache.entries)
                 .arg(cache.hits)
                 .arg(cache.misses)
                 .arg(cache.workers)
          << QString() << QStringLiteral("Model diagnostics") << kRule;
    if (in.models.isEmpty())
        lines << QStringLiteral("No scanned models were available.");
    for (const gguf::ModelEntry &model : in.models)
        lines << formatDiagnosticReport(model) << QString();

    const QString appLog = supportTailText(in.appLogPath);
    lines << QStringLiteral("Application log tail (redacted)") << kRule;
    if (!appLog.isEmpty()) {
        QStringList roots = in.modelRoots;
        for (const auto &fork : in.forks)
            roots << fork.second;
        const QStringList redacted =
            py::splitlines(redactSupportText(appLog, roots, appRootIn ? *appRootIn : supportAppRoot()));
        lines << redacted.mid(std::max<qsizetype>(0, redacted.size() - 400));
    } else {
        lines << QStringLiteral("No application log was available.");
    }
    lines << QString() << QStringLiteral("End of report") << QString();
    return lines.join(QLatin1Char('\n'));
}

QString writeSupportReport(const SupportReportInputs &inputs, const std::optional<QString> &outputDir)
{
    const QString base = outputDir ? *outputDir : QDir(appDataDir()).filePath(QStringLiteral("reports"));
    const QString directory = settings::pyResolve(base);
    if (!QDir().mkpath(directory))
        throw SupportReportError(
            QStringLiteral("Could not create folder: %1").arg(QDir::toNativeSeparators(directory)).toStdString());
    const QDateTime now = QDateTime::currentDateTime();
    const QString stamp = now.toString(QStringLiteral("yyyyMMdd-HHmmss-"))
        + QStringLiteral("%1").arg(now.time().msec() * 1000, 6, 10, QLatin1Char('0'));
    const QString output = QDir::toNativeSeparators(QDir(directory).filePath(QStringLiteral("AutoTuner-support-%1.txt").arg(stamp)));
    QString error;
    if (!writeFileAtomically(output, pyTextModeBytes(formatSupportReport(inputs)), false, &error))
        throw SupportReportError((error.isEmpty() ? QStringLiteral("Could not write %1").arg(output) : error).toStdString());
    return output;
}

} // namespace autotuner::diagnostics
