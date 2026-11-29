#include "tuning/CommandFlags.h"

#include "llama/LlamaRuntime.h"

#include <QDateTime>
#include <QDir>
#include <QFileInfo>
#include <QHash>
#include <QMutex>
#include <QMutexLocker>
#include <QRegularExpression>
#include <QStandardPaths>

namespace autotuner::tuning {

namespace {

QSet<QString> setOf(std::initializer_list<const char *> items)
{
    QSet<QString> s;
    for (const char *i : items)
        s.insert(QString::fromLatin1(i));
    return s;
}

const QRegularExpression &flagRe()
{
    // Python: (?<![\w-])-{1,2}[A-Za-z][A-Za-z0-9_-]*  (\w is Unicode-aware)
    static const QRegularExpression re(QStringLiteral("(?<![\\w-])-{1,2}[A-Za-z][A-Za-z0-9_-]*"),
                                       QRegularExpression::UseUnicodePropertiesOption);
    return re;
}

} // namespace

const QSet<QString> &argFlagsWithValues()
{
    static const QSet<QString> s = setOf({
        "-a", "-b", "-c", "-cram", "-ctk", "-ctv", "-dev", "-fa", "-m", "-md", "-mmdev", "-lm", "-n", "-ngl", "-np",
        "-p", "-rea", "-sm", "-t", "-tb", "-ub", "--alias", "--batch-size", "--cache-ram", "--cache-reuse",
        "--cache-type-k", "--cache-type-v", "--chat-template", "--chat-template-file", "--connect-code",
        "--chat-template-kwargs", "--ctx-size", "--diffusion-algorithm", "--diffusion-block-length", "--diffusion-eps",
        "--diffusion-steps", "--device", "--dry-allowed-length", "--dry-base", "--dry-multiplier",
        "--dry-penalty-last-n", "--dry-sequence-breaker", "--fit", "--flash-attn", "--frequency-penalty",
        "--gpu-layers", "--host", "--image-max-tokens", "--image-min-tokens", "--load-mode", "--main-gpu",
        "--media-path", "--mcp-servers-config", "--mcp-servers-json", "--min-p", "--mmproj", "--mmproj-device",
        "--models-dir", "--models-max", "--models-memory-margin", "--models-preset", "--moe-cache-cpu-share", "--moe-cache-mib", "--moe-cache-host-mib",
        "--mtmd-batch-max-tokens", "--model", "--model-draft", "--n-cpu-moe", "--n-gpu-layers", "--numa", "--parallel",
        "--ple", "--pooling", "--port", "--predict", "--presence-penalty", "--prompt", "--repeat-last-n", "--reasoning",
        "--reasoning-budget", "--reasoning-budget-message", "--reasoning-effort", "--repeat-penalty", "--rope-scale",
        "--rope-scaling", "--samplers", "--shard", "--spec-draft-device", "--device-draft", "-devd", "--spec-draft-model",
        "--spec-draft-n-max", "--spec-draft-n-min", "--spec-draft-n-ubatch", "--spec-draft-ngl", "--spec-draft-p-min",
        "--spec-draft-p-split", "--spec-draft-sampling", "--spec-ngram-simple-min-hits", "--spec-ngram-simple-size-m",
        "--spec-ngram-simple-size-n", "--spec-ngram-map-k-min-hits", "--spec-ngram-map-k-size-m",
        "--spec-ngram-map-k-size-n", "--spec-ngram-map-k4v-min-hits", "--spec-ngram-map-k4v-size-m",
        "--spec-ngram-map-k4v-size-n", "--spec-ngram-mod-n-match", "--spec-ngram-mod-n-max", "--spec-ngram-mod-n-min",
        "--spec-type", "--slot-prompt-similarity", "--split-mode", "--temp", "--lazy-mode", "--tensor-read-lazy",
        "--tensor-split", "--threads", "--threads-batch", "--tools", "--tools-runtime", "--top-k", "--top-p",
        "--tts-lang", "--tts-voice", "--ubatch-size", "-lzm", "-ts", "-mg", "-ncmoe", "-fit", "-ot", "--override-tensor", "-otd",
        "--override-tensor-draft", "--spec-draft-override-tensor", "--override-kv", "--lora", "--lora-scaled",
        "--control-vector", "--control-vector-scaled", "--api-key", "--api-key-file", "-ncmoed", "--n-cpu-moe-draft",
        "--spec-draft-n-cpu-moe", "--spec-draft-ncmoe",
    });
    return s;
}

const QSet<QString> &repeatableValueFlags()
{
    static const QSet<QString> s = setOf({"-ot", "--override-tensor", "-otd", "--override-tensor-draft",
                                          "--spec-draft-override-tensor", "--override-kv", "--lora", "--lora-scaled",
                                          "--control-vector", "--control-vector-scaled", "--api-key", "--ple",
                                          "--shard"});
    return s;
}

const QList<QSet<QString>> &flagAliasGroups()
{
    static const QList<QSet<QString>> g = {
        setOf({"-a", "--alias"}),           setOf({"-b", "--batch-size"}),
        setOf({"-c", "--ctx-size"}),        setOf({"-ctk", "--cache-type-k"}),
        setOf({"-ctv", "--cache-type-v"}),  setOf({"-dev", "--device"}),
        setOf({"-fa", "--flash-attn"}),     setOf({"-m", "--model"}),
        setOf({"-md", "--model-draft", "--spec-draft-model"}),
        setOf({"-mmdev", "--mmproj-device"}), setOf({"-lm", "--load-mode"}),
        setOf({"-lzm", "--lazy-mode"}),     setOf({"-devd", "--device-draft", "--spec-draft-device"}),
        setOf({"-n", "--predict"}),         setOf({"-ngl", "--gpu-layers", "--n-gpu-layers"}),
        setOf({"-np", "--parallel"}),       setOf({"-p", "--prompt"}),
        setOf({"--ple", "--shard"}),
        setOf({"-sm", "--split-mode"}),     setOf({"-t", "--threads"}),
        setOf({"-tb", "--threads-batch"}),  setOf({"-ub", "--ubatch-size"}),
        setOf({"-cram", "--cache-ram"}),    setOf({"-rea", "--reasoning"}),
        setOf({"-ts", "--tensor-split"}),   setOf({"-mg", "--main-gpu"}),
        setOf({"-ncmoe", "--n-cpu-moe"}),   setOf({"-fit", "--fit"}),
    };
    return g;
}

QSet<QString> findFlags(const QString &text)
{
    QSet<QString> out;
    auto it = flagRe().globalMatch(text);
    while (it.hasNext())
        out.insert(it.next().captured(0));
    return out;
}

bool isFlagToken(const QString &token)
{
    if (token == QLatin1String("-") || token == QLatin1String("--"))
        return false;
    // re.match: anchored at position 0 (the lookbehind trivially holds there).
    const auto m = flagRe().match(token, 0, QRegularExpression::NormalMatch, QRegularExpression::AnchorAtOffsetMatchOption);
    return m.hasMatch();
}

QSet<QString> expandSupportedFlagAliases(const QSet<QString> &flags)
{
    QSet<QString> expanded = flags;
    bool changed = true;
    while (changed) {
        changed = false;
        for (const QSet<QString> &group : flagAliasGroups()) {
            if (expanded.intersects(group) && !expanded.contains(group)) {
                expanded.unite(group);
                changed = true;
            }
        }
    }
    return expanded;
}

QString flagName(const QString &token)
{
    return token.section(QLatin1Char('='), 0, 0);
}

std::pair<QStringList, QStringList> filterCommandForSupportedFlags(const QStringList &cmd,
                                                                   const QSet<QString> &supportedFlags)
{
    if (cmd.isEmpty() || supportedFlags.isEmpty())
        return {cmd, {}};
    const QSet<QString> supported = expandSupportedFlagAliases(supportedFlags);
    if (!supported.contains(QStringLiteral("-m")) && !supported.contains(QStringLiteral("--model")))
        return {cmd, {}};
    static const QSet<QString> requiredMemoryFlags = setOf({"-ctk", "--cache-type-k", "-ctv", "--cache-type-v", "-fa",
                                                            "--flash-attn", "--lazy-mode", "-lzm", "--tensor-read-lazy",
                                                            "--spec-draft-device", "--device-draft", "-devd"});
    QStringList filtered{cmd.first()};
    QStringList removed;
    qsizetype i = 1;
    while (i < cmd.size()) {
        const QString tok = cmd[i];
        if (isFlagToken(tok)) {
            const QString flag = flagName(tok);
            const bool takesValue = !tok.contains(QLatin1Char('=')) && argFlagsWithValues().contains(flag);
            if (!supported.contains(flag) && !requiredMemoryFlags.contains(flag)) {
                QStringList chunk{tok};
                ++i;
                if (!tok.contains(QLatin1Char('=')) && i < cmd.size() && (takesValue || !isFlagToken(cmd[i]))) {
                    chunk << cmd[i];
                    ++i;
                }
                removed << chunk.join(QLatin1Char(' '));
                continue;
            }
            filtered << tok;
            ++i;
            if (takesValue && i < cmd.size()) {
                filtered << cmd[i];
                ++i;
            }
            continue;
        }
        filtered << tok;
        ++i;
    }
    return {filtered, removed};
}

std::optional<QSet<QString>> probeSupportedFlags(const QString &binary)
{
    if (binary.isEmpty())
        return std::nullopt;
    QString resolved;
    const QFileInfo fi(QDir::fromNativeSeparators(binary));
    if (fi.isFile()) {
#ifndef Q_OS_WIN
        if (!fi.isExecutable())
            return std::nullopt;
#endif
        resolved = fi.filePath();
    } else {
        resolved = QStandardPaths::findExecutable(binary);
    }
    if (resolved.isEmpty())
        return std::nullopt;
    const QFileInfo info(resolved);
    const QString key = QStringLiteral("%1|%2|%3").arg(info.absoluteFilePath()).arg(info.lastModified().toMSecsSinceEpoch()).arg(info.size());
    static QMutex mutex;
    static QHash<QString, std::optional<QSet<QString>>> cache;
    {
        QMutexLocker lock(&mutex);
        if (auto it = cache.constFind(key); it != cache.constEnd())
            return *it;
    }
    std::optional<QSet<QString>> result;
    if (const auto out = llama::runProbe(resolved, {QStringLiteral("--help")}, 6000, true, true)) {
        const QSet<QString> flags = findFlags(*out);
        if (!flags.isEmpty())
            result = flags;
    }
    QMutexLocker lock(&mutex);
    cache.insert(key, result);
    return result;
}

int qwen4expUbatchForTarget(const QString &targetName)
{
    const QString n = targetName.trimmed().toLower();
    if (n == QLatin1String("safe") || n == QLatin1String("low_vram"))
        return 64;
    if (n == QLatin1String("balanced"))
        return 128;
    return 256;
}

std::pair<double, double> qwen4expComputeBuffersGb(long long ctx, long long ubatch, long long nParallel)
{
    const double elements = double(std::max<long long>(0, ctx)) * double(std::max<long long>(1, ubatch))
                            * double(std::max<long long>(1, nParallel));
    const double gib = 1024.0 * 1024.0 * 1024.0;
    return {elements * 72.0 / gib, elements * 215.0 / gib};
}

} // namespace autotuner::tuning
