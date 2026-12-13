#include "control/ControlCatalogue.h"

#include "gguf/ModelScanner.h"
#include "settings/AppSettings.h"
#include "tuning/CommandAdapt.h"
#include "tuning/ModelOverrides.h"

#include <QCryptographicHash>
#include <QFile>
#include <QFileInfo>
#include <QRegularExpression>

namespace autotuner::control {

QString controlModelId(const QString &name, const QString &path)
{
    static const QRegularExpression nonSlug(QStringLiteral("[^A-Za-z0-9._-]+"));
    auto stripChars = [](QString s, const QString &chars, bool left, bool right) {
        while (right && !s.isEmpty() && chars.contains(s.back()))
            s.chop(1);
        while (left && !s.isEmpty() && chars.contains(s.front()))
            s.remove(0, 1);
        return s;
    };
    QString slug = name;
    slug.replace(nonSlug, QStringLiteral("-"));
    slug = stripChars(slug, QStringLiteral("-._"), true, true).toLower();
    slug = stripChars((slug.isEmpty() ? QStringLiteral("model") : slug).left(96), QStringLiteral("-._"), false, true);
    if (slug.isEmpty())
        slug = QStringLiteral("model");
    const QString identity = settings::normcase(settings::pyResolve(path));
    const QString digest =
        QString::fromLatin1(QCryptographicHash::hash(identity.toUtf8(), QCryptographicHash::Sha256).toHex()).left(10);
    return slug + QStringLiteral("--") + digest;
}

QString controlQuantLabel(const QString &name)
{
    static const QRegularExpression re(
        QStringLiteral("(?<![A-Za-z0-9])((?:UD-)?(?:i\\d+-)?(?:IQ\\d+(?:_[A-Z0-9]+)*|Q\\d+(?:_[A-Z0-9]+)*"
                       "|MXFP4(?:_MOE)?|NVFP4|TQ\\d+_\\d+|BF16|F16|F32))(?![A-Za-z0-9])"),
        QRegularExpression::CaseInsensitiveOption);
    QString last;
    auto it = re.globalMatch(name);
    while (it.hasNext())
        last = it.next().captured(1);
    return last.toUpper();
}

QString controlRuntimeId(const QString &label)
{
    static const QRegularExpression re(QStringLiteral("[^a-z0-9]+"));
    QString slug = label.toLower();
    slug.replace(re, QStringLiteral("-"));
    while (slug.startsWith(QLatin1Char('-')))
        slug.remove(0, 1);
    while (slug.endsWith(QLatin1Char('-')))
        slug.chop(1);
    slug = slug.left(96);
    while (slug.endsWith(QLatin1Char('-')))
        slug.chop(1);
    return slug.isEmpty() ? QStringLiteral("runtime") : slug;
}

QString controlRuntimeBackend(const QString &label, const QString &binary)
{
    const QString identity = (label + QLatin1Char(' ') + binary).toLower();
    const std::pair<const char *, QStringList> aliases[] = {
        {"hip", {QStringLiteral("_hip_"), QStringLiteral("-hip-"), QStringLiteral("rocm"), QStringLiteral("hip_llama"),
                 QStringLiteral("hip/")}},
        {"vulkan", {QStringLiteral("_vulkan_"), QStringLiteral("-vulkan-"), QStringLiteral("vulkan")}},
        {"cuda", {QStringLiteral("_cuda_"), QStringLiteral("-cuda-"), QStringLiteral("cuda")}},
        {"sycl", {QStringLiteral("_sycl_"), QStringLiteral("-sycl-"), QStringLiteral("oneapi"), QStringLiteral("sycl")}},
        {"metal", {QStringLiteral("_metal_"), QStringLiteral("-metal-"), QStringLiteral("metal")}},
        {"opencl", {QStringLiteral("_opencl_"), QStringLiteral("-opencl-"), QStringLiteral("opencl")}},
        {"cpu", {QStringLiteral("_cpu_"), QStringLiteral("-cpu-"), QStringLiteral("cpu-only"), QStringLiteral("cpu_only")}}};
    for (const auto &[backend, tokens] : aliases)
        for (const QString &t : tokens)
            if (identity.contains(t))
                return QString::fromLatin1(backend);
    return QStringLiteral("unknown");
}

std::optional<QString> commandValue(const QStringList &command, const QStringList &flags)
{
    std::optional<QString> found;
    for (qsizetype i = 0; i < command.size(); ++i) {
        const QString &arg = command[i];
        if (flags.contains(arg) && i + 1 < command.size()) {
            found = command[i + 1];
        } else {
            for (const QString &flag : flags)
                if (arg.startsWith(flag + QLatin1Char('=')))
                    found = arg.mid(flag.size() + 1);
        }
    }
    return found;
}

std::optional<QString> extractServerApiKey(const QStringList &args)
{
    for (qsizetype i = 0; i < args.size(); ++i) {
        const QString &arg = args[i];
        if (arg == QLatin1String("--api-key") && i + 1 < args.size())
            return args[i + 1].isEmpty() ? std::nullopt : std::optional<QString>(args[i + 1]);
        if (arg.startsWith(QLatin1String("--api-key="))) {
            const QString v = arg.section(QLatin1Char('='), 1);
            return v.isEmpty() ? std::nullopt : std::optional<QString>(v);
        }
        if (arg == QLatin1String("--api-key-file") && i + 1 < args.size()) {
            QFile f(args[i + 1]);
            if (!f.exists() || f.size() > 1024 * 1024 || !f.open(QIODevice::ReadOnly))
                return std::nullopt;
            const QString text = QString::fromUtf8(f.readAll());
            for (const QString &line : text.split(QRegularExpression(QStringLiteral("\r\n|\r|\n")))) {
                const QString candidate = line.trimmed();
                if (!candidate.isEmpty() && !candidate.startsWith(QLatin1Char('#')))
                    return candidate;
            }
            return std::nullopt;
        }
    }
    return std::nullopt;
}

QString redactedCommand(const QStringList &args)
{
    static const QStringList credentialFlags{QStringLiteral("--api-key"), QStringLiteral("--api-key-file"),
                                             QStringLiteral("--connect-code"), QStringLiteral("--hf-token"),
                                             QStringLiteral("-hft")};
    QStringList out;
    bool hideNext = false;
    for (const QString &arg : args) {
        if (hideNext) {
            out << QStringLiteral("<redacted>");
            hideNext = false;
            continue;
        }
        const QString flag = arg.section(QLatin1Char('='), 0, 0);
        if (credentialFlags.contains(flag) && arg.contains(QLatin1Char('='))) {
            out << flag + QStringLiteral("=<redacted>");
        } else if (credentialFlags.contains(arg)) {
            out << arg;
            hideNext = true;
        } else {
            out << arg;
        }
    }
    return out.join(QLatin1Char(' '));
}

QStringList redactedCommandList(const QStringList &command)
{
    if (command.isEmpty())
        return {};
    return redactedCommand(command).split(QLatin1Char(' '));
}

QList<ApiModel> controlApiCatalogue(const QList<gguf::ModelEntry> &entries, const QList<profiles::ModelProfile> &profiles,
                                    const QString &defaultRuntimeId)
{
    QList<ApiModel> models;
    QSet<QString> usedIds;
    for (const gguf::ModelEntry &entry : entries) {
        const profiles::ModelProfile profile = profiles::matchProfile(entry.name, profiles, entry.architecture());
        const QString runner = profile.runner.isEmpty() ? QStringLiteral("llama-server") : profile.runner;
        QSet<QString> extra;
        for (const QString &a : profile.extraArgs)
            extra.insert(a.trimmed().toCaseFolded());
        QString reason;
        if (entry.isStandaloneDrafter())
            reason = QStringLiteral("Standalone draft models cannot serve requests by themselves.");
        else if (entry.isDiffusion() && runner != QLatin1String("llama-diffusion-gemma-server"))
            reason = QStringLiteral("This diffusion model uses a single-shot CLI rather than an HTTP server.");
        else if (extra.contains(QStringLiteral("--embeddings")) || extra.contains(QStringLiteral("--embedding")))
            reason = QStringLiteral("This profile exposes embeddings rather than chat completions.");

        QString modelId = controlModelId(entry.name, entry.path);
        if (usedIds.contains(modelId)) {
            const QString suffix =
                QString::fromLatin1(QCryptographicHash::hash(entry.path.toUtf8(), QCryptographicHash::Sha256).toHex()).left(16);
            modelId = modelId.section(QStringLiteral("--"), 0, -2) + QStringLiteral("--") + suffix;
        }
        usedIds.insert(modelId);

        QList<long long> limits;
        for (long long v : {entry.nativeContext(), profile.maxContext})
            if (v > 0)
                limits << v;
        const long long contextWindow = limits.isEmpty() ? 8192 : *std::min_element(limits.begin(), limits.end());
        const long long maxTokens = std::max<long long>(256, std::min<long long>(16384, contextWindow / 2));
        const Json overrides = settings::getModelOverrides(entry.name);
        const std::optional<QString> rememberedMmproj = settings::getMmprojSelection(entry.name);
        bool vision = entry.mmproj.has_value() && !entry.mmproj->isEmpty();
        if (rememberedMmproj == settings::kMmprojNoneSentinel
            || (!rememberedMmproj && overrides.is_object() && overrides.contains("vision")
                && overrides["vision"].is_boolean() && !overrides["vision"].get<bool>()))
            vision = false;

        ApiModel m;
        m.id = modelId;
        m.name = entry.name;
        m.path = entry.path;
        m.contextWindow = contextWindow;
        m.maxTokens = maxTokens;
        m.reasoning = entry.supportsThinking();
        m.inputTypes = vision ? QStringList{QStringLiteral("text"), QStringLiteral("image")} : QStringList{QStringLiteral("text")};
        m.runnable = reason.isEmpty();
        m.unavailableReason = reason;
        m.sizeBytes = entry.sizeBytes;
        m.quant = controlQuantLabel(entry.name);
        m.paramsB = tuning::extractParamsBillion(entry.name);
        m.family = profile.displayName;
        m.architecture = entry.architecture();
        m.defaultRuntimeId = defaultRuntimeId;
        const tuning::ExpertOverrideInfo expInfo = tuning::modelExpertOverrideInfo(entry);
        const tuning::IndexerTopKInfo idxInfo = tuning::modelIndexerTopKInfo(entry);
        m.isMoe = expInfo.expertCount > 1;
        m.expertCount = expInfo.expertCount;
        m.expertUsedCountDefault = expInfo.defaultUsed;
        m.expertUsedCountOverridable = expInfo.overridable;
        m.indexerTopKDefault = idxInfo.defaultTopK;
        m.indexerKpool = idxInfo.supported ? idxInfo.kpool : 0;
        for (const QString &lora : entry.loraCandidates)
            m.availableLoras.push_back(gguf::loraMetadataSummary(lora));
        models << m;
    }
    return models;
}

} // namespace autotuner::control
