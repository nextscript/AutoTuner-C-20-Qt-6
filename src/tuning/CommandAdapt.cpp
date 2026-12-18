#include "tuning/CommandAdapt.h"

#include "tuning/CommandFlags.h"

#include <QRegularExpression>
#include <QVersionNumber>

#ifndef Q_OS_WIN
#include <sys/resource.h>
#endif

namespace autotuner::tuning {

namespace {

constexpr int kMinDistinctMlockBuild = 10151;
constexpr int kMinDsparkBuild = 10164;
constexpr int kBrokenNextnBuildStart = 10741;
constexpr int kFixedNextnBuild = 10749;

const QSet<QString> &draftValueFlags()
{
    static const QSet<QString> s = {
        QStringLiteral("--spec-draft-device"), QStringLiteral("--device-draft"), QStringLiteral("-devd"),
        QStringLiteral("-md"), QStringLiteral("--model-draft"), QStringLiteral("--spec-draft-model"),
        QStringLiteral("--spec-draft-ngl"), QStringLiteral("--spec-draft-n-max"), QStringLiteral("--spec-draft-n-min"),
        QStringLiteral("--spec-draft-n-ubatch"), QStringLiteral("--spec-draft-p-min"),
        QStringLiteral("--spec-draft-p-split"), QStringLiteral("--spec-draft-sampling"),
    };
    return s;
}

QStringList splitValues(const QString &raw)
{
    QStringList values;
    for (const QString &v : raw.split(QLatin1Char(',')))
        if (!v.trimmed().isEmpty())
            values << v.trimmed();
    return values;
}

// Shared body of _adapt_spec_types_for_binary / _adapt_nextn_regression_for_binary:
// drop `specType` from every --spec-type value; returns whether it was found.
bool removeSpecType(QStringList &adapted, const QString &specType)
{
    bool found = false;
    qsizetype i = 1;
    while (i < adapted.size()) {
        const QString token = adapted[i];
        if (flagName(token) != QLatin1String("--spec-type")) {
            ++i;
            continue;
        }
        const bool inl = token.contains(QLatin1Char('='));
        QString raw;
        if (inl) {
            raw = token.section(QLatin1Char('='), 1);
        } else if (i + 1 < adapted.size()) {
            raw = adapted[i + 1];
        } else {
            ++i;
            continue;
        }
        const QStringList values = splitValues(raw);
        if (!values.contains(specType)) {
            i += inl ? 1 : 2;
            continue;
        }
        found = true;
        QStringList kept;
        for (const QString &v : values)
            if (v != specType)
                kept << v;
        if (!kept.isEmpty()) {
            const QString replacement = kept.join(QLatin1Char(','));
            if (inl)
                adapted[i] = QStringLiteral("--spec-type=") + replacement;
            else
                adapted[i + 1] = replacement;
            i += inl ? 1 : 2;
        } else {
            adapted.remove(i, inl ? 1 : std::min<qsizetype>(2, adapted.size() - i));
        }
    }
    return found;
}

QStringList dropDraftValueFlags(const QStringList &adapted)
{
    QStringList cleaned{adapted.first()};
    qsizetype i = 1;
    while (i < adapted.size()) {
        const QString token = adapted[i];
        if (draftValueFlags().contains(flagName(token))) {
            ++i;
            if (!token.contains(QLatin1Char('=')) && i < adapted.size())
                ++i;
            continue;
        }
        cleaned << token;
        ++i;
    }
    return cleaned;
}

} // namespace

std::optional<double> memlockLimitGb()
{
#ifdef Q_OS_WIN
    return std::nullopt;
#else
    struct rlimit rl;
    if (getrlimit(RLIMIT_MEMLOCK, &rl) != 0)
        return std::nullopt;
    if (rl.rlim_cur == RLIM_INFINITY)
        return std::nullopt;
    return double(rl.rlim_cur) / (1024.0 * 1024.0 * 1024.0);
#endif
}

CommandChanges normalizeLegacyLoadFlags(const QStringList &args)
{
    static const QHash<QString, QString> legacy = {
        {QStringLiteral("--mmap"), QStringLiteral("mmap")},     {QStringLiteral("--no-mmap"), QStringLiteral("none")},
        {QStringLiteral("--mlock"), QStringLiteral("mlock")},   {QStringLiteral("-dio"), QStringLiteral("dio")},
        {QStringLiteral("--direct-io"), QStringLiteral("dio")}, {QStringLiteral("-ndio"), QStringLiteral("none")},
        {QStringLiteral("--no-direct-io"), QStringLiteral("none")},
    };
    QList<QStringList> chunks;
    QStringList notes;
    std::optional<qsizetype> lastMode;
    qsizetype i = 0;
    while (i < args.size()) {
        const QString token = args[i];
        const QString flag = flagName(token);
        const bool isMode = legacy.contains(flag) || flag == QLatin1String("--load-mode") || flag == QLatin1String("-lm");
        QStringList chunk;
        if (legacy.contains(flag)) {
            if (token.contains(QLatin1Char('=')))
                throw LoadFlagError((flag + QStringLiteral(" was a value-less switch; use --load-mode MODE instead."))
                                        .toStdString());
            const QString mode = legacy.value(flag);
            chunk = {QStringLiteral("--load-mode"), mode};
            notes << QStringLiteral("%1 -> --load-mode %2 (removed in b10875)").arg(flag, mode);
        } else {
            chunk = {token};
            if (argFlagsWithTwoValues().contains(flag) && !token.contains(QLatin1Char('='))) {
                for (int k = 0; k < 2; ++k)
                    if (i + 1 < args.size())
                        chunk << args[++i];
            } else if (argFlagsWithValues().contains(flag) && !token.contains(QLatin1Char('=')) && i + 1 < args.size()) {
                ++i;
                chunk << args[i];
            }
        }
        if (isMode) {
            if (lastMode)
                chunks[*lastMode].clear();
            lastMode = chunks.size();
        }
        chunks << chunk;
        ++i;
    }
    QStringList out;
    for (const auto &c : chunks)
        out << c;
    return {out, notes};
}

CommandChanges adaptLoadModeForBinary(const QStringList &cmd, const RuntimeProbe &probe)
{
    if (cmd.isEmpty())
        return {{}, {}};
    const auto build = probe.buildNumber(cmd.first());
    if (!build || *build >= kMinDistinctMlockBuild)
        return {cmd, {}};
    QStringList adapted = cmd;
    QStringList notes;
    qsizetype i = 1;
    while (i < adapted.size()) {
        const QString token = adapted[i];
        const QString flag = flagName(token);
        if (flag != QLatin1String("-lm") && flag != QLatin1String("--load-mode")) {
            ++i;
            continue;
        }
        const bool inl = token.contains(QLatin1Char('='));
        QString mode;
        if (inl)
            mode = token.section(QLatin1Char('='), 1).trimmed().toLower();
        else if (i + 1 < adapted.size())
            mode = adapted[i + 1].trimmed().toLower();
        else {
            ++i;
            continue;
        }
        if (mode == QLatin1String("mmap+mlock")) {
            if (inl)
                adapted[i] = flag + QStringLiteral("=mlock");
            else
                adapted[i + 1] = QStringLiteral("mlock");
            notes << QStringLiteral("--load-mode mmap+mlock -> --load-mode mlock (legacy equivalent before b10151)");
        } else if (mode == QLatin1String("mlock")) {
            if (inl)
                adapted.removeAt(i);
            else
                adapted.remove(i, 2);
            notes << QStringLiteral("--load-mode mlock (non-mmap mlock requires b10151+)");
            continue;
        }
        i += inl ? 1 : 2;
    }
    return {adapted, notes};
}

CommandChanges adaptLazyModeForBinary(const QStringList &cmd, const QSet<QString> &supportedFlags)
{
    if (cmd.isEmpty() || supportedFlags.isEmpty())
        return {cmd, {}};
    const QStringList spellings = {QStringLiteral("--lazy-mode"), QStringLiteral("-lzm"), QStringLiteral("--tensor-read-lazy")};
    QString target;
    for (const QString &f : spellings)
        if (supportedFlags.contains(f)) {
            target = f;
            break;
        }
    if (target.isEmpty())
        return {cmd, {}};
    QStringList adapted = cmd;
    QStringList notes;
    for (qsizetype i = 1; i < adapted.size(); ++i) {
        const QString token = adapted[i];
        const QString flag = flagName(token);
        if (!spellings.contains(flag) || supportedFlags.contains(flag))
            continue;
        const QString suffix = token.startsWith(flag) ? token.mid(flag.size()) : QString();
        adapted[i] = target + suffix;
        notes << QStringLiteral("%1 -> %2 (llama.cpp b10700 option rename)").arg(flag, target);
    }
    return {adapted, notes};
}

CommandChanges adaptSpecTypesForBinary(const QStringList &cmd, const RuntimeProbe &probe)
{
    if (cmd.isEmpty())
        return {{}, {}};
    const auto build = probe.buildNumber(cmd.first());
    if (!build || *build >= kMinDsparkBuild)
        return {cmd, {}};
    QStringList adapted = cmd;
    if (!removeSpecType(adapted, QStringLiteral("draft-dspark")))
        return {adapted, {}};
    return {dropDraftValueFlags(adapted),
            {QStringLiteral("draft-dspark and its external draft model disabled (requires llama.cpp b%1+, selected b%2)")
                 .arg(kMinDsparkBuild)
                 .arg(*build)}};
}

CommandChanges adaptNextnRegressionForBinary(const QStringList &cmd, const RuntimeProbe &probe)
{
    if (cmd.isEmpty())
        return {{}, {}};
    const auto build = probe.buildNumber(cmd.first());
    if (!build || *build < kBrokenNextnBuildStart || *build >= kFixedNextnBuild)
        return {cmd, {}};
    QStringList adapted = cmd;
    if (!removeSpecType(adapted, QStringLiteral("draft-mtp")))
        return {adapted, {}};
    return {dropDraftValueFlags(adapted),
            {QStringLiteral("draft-mtp disabled for llama.cpp b%1 (upstream NextN regression in b%2-b%3; fixed in b%4+)")
                 .arg(*build)
                 .arg(kBrokenNextnBuildStart)
                 .arg(kFixedNextnBuild - 1)
                 .arg(kFixedNextnBuild)}};
}

CommandChanges prepareCommandForBinary(const QStringList &cmd, const RuntimeProbe &probe)
{
    if (cmd.isEmpty())
        return {{}, {}};
    QStringList input = cmd;
    QStringList agentChanges;
    if (input.contains(QStringLiteral("--ui-agent")) && probe.versionOutput) {
        // llama.cpp v1.2.0 keeps --ui-agent as a deprecated no-op. Browser tools
        // are available in Llama Chat without it; older builds still need it.
        static const QRegularExpression versionRe(QStringLiteral("^\\s*version:\\s*(\\d+\\.\\d+(?:\\.\\d+)?)"));
        const auto match = versionRe.match(probe.versionOutput(cmd.first()));
        if (match.hasMatch() && QVersionNumber::compare(QVersionNumber::fromString(match.captured(1)),
                                                        QVersionNumber(1, 2, 0)) >= 0) {
            input.removeAll(QStringLiteral("--ui-agent"));
            agentChanges << QStringLiteral("--ui-agent omitted (llama.cpp v1.2.0+: deprecated no-op)");
        }
    }
    const auto flags = probe.supportedFlags(cmd.first());
    if (!flags || flags->isEmpty()
        || !(flags->contains(QStringLiteral("-m")) || flags->contains(QStringLiteral("--model"))))
    {
        auto [adapted, changes] = adaptNextnRegressionForBinary(input, probe);
        return {adapted, agentChanges + changes};
    }
    const auto build = probe.buildNumber(cmd.first());
    const bool legacyLock = build && *build < kMinDistinctMlockBuild && flags->contains(QStringLiteral("--mlock"));
    QStringList normalized;
    QStringList legacyChanges;
    if ((flags->contains(QStringLiteral("--load-mode")) || flags->contains(QStringLiteral("-lm"))) && !legacyLock) {
        auto r = normalizeLegacyLoadFlags(input.mid(1));
        normalized = r.first;
        legacyChanges = r.second;
    } else {
        normalized = input.mid(1);
    }
    auto [a1, modeChanges] = adaptLoadModeForBinary(QStringList{cmd.first()} + normalized, probe);
    auto [a2, lazyChanges] = adaptLazyModeForBinary(a1, *flags);
    auto [a3, specChanges] = adaptSpecTypesForBinary(a2, probe);
    auto [a4, nextnChanges] = adaptNextnRegressionForBinary(a3, probe);
    auto [filtered, removed] = filterCommandForSupportedFlags(a4, *flags);
    return {filtered, agentChanges + legacyChanges + modeChanges + lazyChanges + specChanges + nextnChanges + removed};
}

bool gemmaDraftNeedsIkFork(const QString &modelName, bool useDraft, const QString &resolvedBinary,
                           const RuntimeProbe &probe)
{
    if (!useDraft)
        return false;
    const QString n = modelName.toLower();
    if (!n.contains(QLatin1String("gemma-4")) && !n.contains(QLatin1String("gemma4")))
        return false;
    const auto flags = probe.supportedFlags(resolvedBinary);
    return flags.has_value() && !flags->contains(QStringLiteral("--spec-type"));
}

std::optional<int> matchGpuByToken(const QString &token, const QList<hardware::GpuInfo> &gpus)
{
    if (token.isEmpty() || gpus.isEmpty())
        return std::nullopt;
    const QString needle = token.trimmed().toLower();
    if (needle.isEmpty())
        return std::nullopt;
    for (int i = 0; i < gpus.size(); ++i)
        if (gpus[i].name.trimmed().toLower() == needle)
            return i;
    for (int i = 0; i < gpus.size(); ++i) {
        const QString g = gpus[i].name.trimmed().toLower();
        if (!g.isEmpty() && (g.contains(needle) || needle.contains(g)))
            return i;
    }
    static const QRegularExpression tok(QStringLiteral("[a-z0-9]+"));
    auto digitTokens = [](const QString &s) {
        QSet<QString> out;
        auto it = tok.globalMatch(s);
        while (it.hasNext()) {
            const QString t = it.next().captured(0);
            for (const QChar c : t)
                if (c.isDigit()) {
                    out.insert(t);
                    break;
                }
        }
        return out;
    };
    const QSet<QString> nTokens = digitTokens(needle);
    if (!nTokens.isEmpty())
        for (int i = 0; i < gpus.size(); ++i)
            if (digitTokens(gpus[i].name.toLower()).intersects(nTokens))
                return i;
    return std::nullopt;
}

double extractParamsBillion(const QString &name)
{
    static const QRegularExpression b(QStringLiteral("(?<![A-Za-z])(\\d+(?:\\.\\d+)?)\\s*B(?![a-zA-Z0-9_])"));
    static const QRegularExpression t(QStringLiteral("(?<![A-Za-z])(\\d+(?:\\.\\d+)?)\\s*T(?![a-zA-Z0-9_])"));
    QList<double> counts;
    for (auto it = b.globalMatch(name); it.hasNext();)
        counts << it.next().captured(1).toDouble();
    for (auto it = t.globalMatch(name); it.hasNext();)
        counts << it.next().captured(1).toDouble() * 1000.0;
    if (!counts.isEmpty())
        return *std::max_element(counts.begin(), counts.end());
    static const QRegularExpression e(QStringLiteral("E(\\d+(?:\\.\\d+)?)B"), QRegularExpression::CaseInsensitiveOption);
    if (const auto m = e.match(name); m.hasMatch())
        return m.captured(1).toDouble();
    return 0.0;
}

double kvPerTokenMbF16(double p)
{
    if (p <= 0)
        return 0.20;
    if (p < 1.5)
        return 0.04;
    if (p < 4)
        return 0.10;
    if (p < 9)
        return 0.18;
    if (p < 16)
        return 0.30;
    if (p < 32)
        return 0.50;
    if (p < 70)
        return 0.85;
    return 1.40;
}

} // namespace autotuner::tuning
