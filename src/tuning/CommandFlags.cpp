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
        "-a", "-b", "-c", "-cdisk", "-cram", "-ctk", "-ctv", "-dev", "-fa", "-m", "-md", "-mmdev", "-lm", "-n", "-ngl", "-np",
        "-p", "-rea", "-sm", "-t", "-tb", "-ub", "--alias", "--batch-size", "--cache-disk", "--cache-disk-max-size",
        "--cache-disk-min-tokens", "--cache-ram", "--cache-reuse",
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
        "--rope-scaling", "--samplers", "--service-sock", "--shard", "--spec-draft-device", "--device-draft", "-devd", "--spec-draft-model",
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
        // llama.cpp b12900: every remaining value-taking llama-server flag (upstream 5.6.9).
        "-C", "--cpu-mask", "-Cr", "--cpu-range", "--cpu-strict", "--prio", "--poll", "-Cb", "--cpu-mask-batch",
        "-Crb", "--cpu-range-batch", "--cpu-strict-batch", "--prio-batch", "--poll-batch", "--n-predict", "--keep",
        "--rope-freq-base", "--rope-freq-scale", "--yarn-orig-ctx", "--yarn-ext-factor", "--yarn-attn-factor",
        "--yarn-beta-slow", "--yarn-beta-fast", "--rpc", "-ncffn", "--n-cpu-ffn", "-fitt", "--fit-target", "-fitc",
        "--fit-ctx", "-mu", "--model-url", "-dr", "--docker-repo", "-hf", "-hfr", "--hf-repo", "-hff", "--hf-file",
        "-hft", "--hf-token", "--log-file", "--log-colors", "-lv", "--verbosity", "--log-verbosity", "-s", "--seed",
        "--sampler-seq", "--sampling-seq", "--temperature", "--top-nsigma", "--top-n-sigma", "--xtc-probability",
        "--xtc-threshold", "--typical", "--typical-p", "--adaptive-target", "--adaptive-decay", "--dynatemp-range",
        "--dynatemp-exp", "--mirostat", "--mirostat-lr", "--mirostat-ent", "-l", "--logit-bias", "--grammar",
        "--grammar-file", "-j", "--json-schema", "-jf", "--json-schema-file", "--spec-draft-hf", "-hfd", "-hfrd",
        "--hf-repo-draft", "--spec-draft-threads", "-td", "--threads-draft", "--spec-draft-threads-batch", "-tbd",
        "--threads-batch-draft", "--spec-draft-cpu-mask", "-Cd", "--cpu-mask-draft", "--spec-draft-cpu-range",
        "-Crd", "--cpu-range-draft", "--spec-draft-cpu-strict", "--cpu-strict-draft", "--spec-draft-prio",
        "--prio-draft", "--spec-draft-poll", "--poll-draft", "--spec-draft-cpu-mask-batch", "-Cbd",
        "--cpu-mask-batch-draft", "--spec-draft-cpu-strict-batch", "--cpu-strict-batch-draft",
        "--spec-draft-prio-batch", "--prio-batch-draft", "--spec-draft-poll-batch", "--poll-batch-draft",
        "--spec-synth-len", "--spec-synth-rates", "--draft-p-split", "--draft-p-min", "-ngld", "--gpu-layers-draft",
        "--n-gpu-layers-draft", "--draft", "--draft-n", "--draft-max", "--draft-min", "--draft-n-min",
        "--spec-ngram-size-n", "--spec-ngram-size-m", "--spec-ngram-min-hits", "-lcs", "--lookup-cache-static",
        "-lcd", "--lookup-cache-dynamic", "--kv-unified-per-slot", "-ctxcp", "--ctx-checkpoints",
        "--swa-checkpoints", "-cms", "--checkpoint-min-step", "-r", "--reverse-prompt", "-mm", "-mmu",
        "--mmproj-url", "--video-fps", "--video-timestamp-interval", "--video-ffmpeg-dir", "--tags",
        "--embd-normalize", "--path", "--cors-origins", "--cors-methods", "--cors-headers", "--api-prefix",
        "--ui-config", "--webui-config", "--ui-config-file", "--webui-config-file", "--ssl-key-file",
        "--ssl-cert-file", "-to", "--timeout", "--sse-ping-interval", "--threads-http", "--slot-save-path",
        "--kv-offload-dir", // 5.8.8: b13576 mapped-file host KV offload for sparse attention (PR #34174)
        "--reasoning-format", "-sps", "--sleep-idle-seconds", "--log-prompts-dir",
    });
    return s;
}

const QSet<QString> &argFlagsWithTwoValues()
{
    static const QSet<QString> s = setOf({"--control-vector-layer-range"});
    return s;
}

const QSet<QString> &repeatableValueFlags()
{
    static const QSet<QString> s = setOf({"-ot", "--override-tensor", "-otd", "--override-tensor-draft",
                                          "--spec-draft-override-tensor", "--override-kv", "--lora", "--lora-scaled",
                                          "--control-vector", "--control-vector-scaled", "--api-key", "--ple",
                                          "--shard", "-l", "--logit-bias", "--dry-sequence-breaker", "-r",
                                          "--reverse-prompt"});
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
        setOf({"-mm", "--mmproj"}), setOf({"-mmdev", "--mmproj-device"}), setOf({"-lm", "--load-mode"}),
        setOf({"-lzm", "--lazy-mode"}),     setOf({"-devd", "--device-draft", "--spec-draft-device"}),
        setOf({"-n", "--predict", "--n-predict"}), setOf({"-ngl", "--gpu-layers", "--n-gpu-layers"}),
        setOf({"-np", "--parallel"}),       setOf({"-p", "--prompt"}),
        setOf({"--ple", "--shard"}),
        setOf({"-sm", "--split-mode"}),     setOf({"-t", "--threads"}),
        setOf({"-tb", "--threads-batch"}),  setOf({"-ub", "--ubatch-size"}),
        setOf({"-cram", "--cache-ram"}),    setOf({"-cdisk", "--cache-disk"}),
        setOf({"-rea", "--reasoning"}),
        setOf({"-ts", "--tensor-split"}),   setOf({"-mg", "--main-gpu"}),
        setOf({"-ncmoe", "--n-cpu-moe"}),   setOf({"-fit", "--fit"}),
        setOf({"-fitt", "--fit-target"}),   setOf({"-fitc", "--fit-ctx"}),
        setOf({"-cmoe", "--cpu-moe"}),      setOf({"-ncffn", "--n-cpu-ffn"}),
        setOf({"-ctxcp", "--ctx-checkpoints", "--swa-checkpoints"}),
        setOf({"-cms", "--checkpoint-min-step"}), setOf({"-sps", "--slot-prompt-similarity"}),
        setOf({"-to", "--timeout"}),        setOf({"-bs", "--backend-sampling"}),
        setOf({"-kvu", "--kv-unified"}),    setOf({"-no-kvu", "--no-kv-unified"}),
        setOf({"-kvo", "--kv-offload"}),    setOf({"-nkvo", "--no-kv-offload"}),
        setOf({"-nr", "--no-repack"}),      setOf({"-cb", "--cont-batching"}),
        setOf({"-nocb", "--no-cont-batching"}), setOf({"-ag", "--agent"}),
        setOf({"-no-ag", "--no-agent"}),    setOf({"-C", "--cpu-mask"}),
        setOf({"-Cr", "--cpu-range"}),      setOf({"-Cb", "--cpu-mask-batch"}),
        setOf({"-Crb", "--cpu-range-batch"}), setOf({"-ot", "--override-tensor"}),
        setOf({"-s", "--seed"}),            setOf({"--temp", "--temperature"}),
        setOf({"--top-nsigma", "--top-n-sigma"}), setOf({"--typical", "--typical-p"}),
        setOf({"--sampler-seq", "--sampling-seq"}), setOf({"-l", "--logit-bias"}),
        setOf({"-j", "--json-schema"}),     setOf({"-jf", "--json-schema-file"}),
        setOf({"-lcs", "--lookup-cache-static"}), setOf({"-lcd", "--lookup-cache-dynamic"}),
        setOf({"-mmu", "--mmproj-url"}),    setOf({"--no-mmproj", "--no-mmproj-auto"}),
        setOf({"-mu", "--model-url"}),      setOf({"-dr", "--docker-repo"}),
        setOf({"-hf", "-hfr", "--hf-repo"}), setOf({"-hff", "--hf-file"}),
        setOf({"-hft", "--hf-token"}),      setOf({"-v", "--verbose", "--log-verbose"}),
        setOf({"-lv", "--verbosity", "--log-verbosity"}), setOf({"--embedding", "--embeddings"}),
        setOf({"--rerank", "--reranking"}),
    };
    return g;
}

const QList<QSet<QString>> &mergeAliasGroups()
{
    // Legacy-to-modern synonyms used only to de-duplicate merged command lines, never to expand a
    // --help capability set (an older binary advertising only --webui-config stays as it is).
    static const QList<QSet<QString>> g = [] {
        QList<QSet<QString>> out = flagAliasGroups();
        out << setOf({"--ui", "--webui"}) << setOf({"--no-ui", "--no-webui"})
            << setOf({"--ui-config", "--webui-config"}) << setOf({"--ui-config-file", "--webui-config-file"})
            << setOf({"--ui-mcp-proxy", "--webui-mcp-proxy"}) << setOf({"--no-ui-mcp-proxy", "--no-webui-mcp-proxy"})
            << setOf({"--spec-draft-hf", "-hfd", "-hfrd", "--hf-repo-draft"})
            << setOf({"--spec-draft-threads", "-td", "--threads-draft"})
            << setOf({"--spec-draft-threads-batch", "-tbd", "--threads-batch-draft"})
            << setOf({"--spec-draft-cpu-mask", "-Cd", "--cpu-mask-draft"})
            << setOf({"--spec-draft-cpu-range", "-Crd", "--cpu-range-draft"})
            << setOf({"--spec-draft-cpu-strict", "--cpu-strict-draft"})
            << setOf({"--spec-draft-prio", "--prio-draft"}) << setOf({"--spec-draft-poll", "--poll-draft"})
            << setOf({"--spec-draft-cpu-mask-batch", "-Cbd", "--cpu-mask-batch-draft"})
            << setOf({"--spec-draft-cpu-strict-batch", "--cpu-strict-batch-draft"})
            << setOf({"--spec-draft-prio-batch", "--prio-batch-draft"})
            << setOf({"--spec-draft-poll-batch", "--poll-batch-draft"})
            << setOf({"--spec-draft-override-tensor", "-otd", "--override-tensor-draft"})
            << setOf({"--spec-draft-cpu-moe", "-cmoed", "--cpu-moe-draft"})
            << setOf({"--spec-draft-n-cpu-moe", "--spec-draft-ncmoe", "-ncmoed", "--n-cpu-moe-draft"})
            << setOf({"--spec-draft-p-split", "--draft-p-split"}) << setOf({"--spec-draft-p-min", "--draft-p-min"})
            << setOf({"--spec-draft-ngl", "-ngld", "--gpu-layers-draft", "--n-gpu-layers-draft"})
            << setOf({"--draft", "--draft-n", "--draft-max"}) << setOf({"--draft-min", "--draft-n-min"})
            // 5.8.0: one switch, either polarity (b13229 --chat-input-special).
            << setOf({"-kvu", "--kv-unified", "-no-kvu", "--no-kv-unified"})
            << setOf({"--chat-input-special", "--no-chat-input-special"});
        return out;
    }();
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
            const bool takesTwo = !tok.contains(QLatin1Char('=')) && argFlagsWithTwoValues().contains(flag);
            const bool takesValue = !tok.contains(QLatin1Char('=')) && argFlagsWithValues().contains(flag);
            if (!supported.contains(flag) && !requiredMemoryFlags.contains(flag)) {
                QStringList chunk{tok};
                ++i;
                if (takesTwo) {
                    for (int k = 0; k < 2 && i < cmd.size(); ++k)
                        chunk << cmd[i++];
                } else if (!tok.contains(QLatin1Char('=')) && i < cmd.size()
                           && (takesValue || !isFlagToken(cmd[i]))) {
                    chunk << cmd[i];
                    ++i;
                }
                removed << chunk.join(QLatin1Char(' '));
                continue;
            }
            filtered << tok;
            ++i;
            if (takesTwo) {
                for (int k = 0; k < 2 && i < cmd.size(); ++k)
                    filtered << cmd[i++];
            } else if (takesValue && i < cmd.size()) {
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

namespace {

QString rstripSpace(QString s)
{
    while (!s.isEmpty() && s.back().isSpace())
        s.chop(1);
    return s;
}

QString rstripCommas(QString s)
{
    while (s.endsWith(QLatin1Char(',')))
        s.chop(1);
    return s;
}

QString resolveProbeBinary(const QString &binary)
{
    if (binary.isEmpty())
        return {};
    const QFileInfo fi(QDir::fromNativeSeparators(binary));
    if (fi.isFile()) {
#ifndef Q_OS_WIN
        if (!fi.isExecutable())
            return {};
#endif
        return fi.filePath();
    }
    return QStandardPaths::findExecutable(binary);
}

} // namespace

QString ServerHelpOption::primaryFlag() const
{
    for (const QString &f : flags)
        if (f.startsWith(QLatin1String("--")) && !f.startsWith(QLatin1String("--no-")))
            return f;
    for (const QString &f : flags)
        if (f.startsWith(QLatin1String("--")))
            return f;
    return flags.isEmpty() ? QString() : flags.first();
}

QList<ServerHelpOption> parseServerHelpOptions(const QString &helpText)
{
    QList<ServerHelpOption> options;
    if (helpText.isEmpty())
        return options;
    static const QRegularExpression lineBreaks(
        QStringLiteral(R"(\r\n|[\n\r\x{0b}\x{0c}\x{1c}\x{1d}\x{1e}\x{85}\x{2028}\x{2029}])"));
    static const QRegularExpression sectionRe(QStringLiteral(R"(^-{3,}\s*(.+?)\s*-{3,}$)"),
                                              QRegularExpression::UseUnicodePropertiesOption);
    static const QRegularExpression commaSpace(QStringLiteral(R"(,\s+)"), QRegularExpression::UseUnicodePropertiesOption);
    static const QRegularExpression wideGap(QStringLiteral(R"(\s{2,})"), QRegularExpression::UseUnicodePropertiesOption);
    static const QRegularExpression ws(QStringLiteral(R"(\s+)"), QRegularExpression::UseUnicodePropertiesOption);
    QString section = QStringLiteral("common params");
    QStringList curFlags;
    QString curVal;
    QStringList curDesc;
    auto flush = [&] {
        if (curFlags.isEmpty())
            return;
        QStringList parts;
        for (const QString &p : curDesc)
            if (!p.trimmed().isEmpty())
                parts << p.trimmed();
        const QString desc = parts.join(QLatin1Char(' '));
        options.append({section, curFlags, curVal, desc,
                        desc.toLower().contains(QLatin1String("the argument has been removed"))});
        curFlags.clear();
        curVal.clear();
        curDesc.clear();
    };
    QStringList lines = helpText.split(lineBreaks);
    if (!lines.isEmpty() && lines.last().isEmpty())
        lines.removeLast();
    for (const QString &raw : lines) {
        const QString line = rstripSpace(raw);
        if (line.isEmpty())
            continue;
        if (const auto m = sectionRe.match(line.trimmed()); m.hasMatch()) {
            flush();
            section = m.captured(1).trimmed();
            continue;
        }
        if (line.front().isSpace()) {
            if (!curFlags.isEmpty())
                curDesc << line.trimmed();
            continue;
        }
        if (!line.startsWith(QLatin1Char('-')))
            continue;
        flush();
        QString norm = line;
        norm.replace(commaSpace, QStringLiteral(", "));
        QString spec = norm;
        QString descFirst;
        if (const auto m = wideGap.match(norm); m.hasMatch()) {
            spec = norm.left(m.capturedStart());
            descFirst = norm.mid(m.capturedEnd()).trimmed();
        }
        QStringList flags;
        QStringList nonFlags;
        for (const QString &t0 : spec.trimmed().split(ws, Qt::SkipEmptyParts)) {
            const QString t = rstripCommas(t0);
            if (t.startsWith(QLatin1Char('-')))
                flags << t;
            else
                nonFlags << t;
        }
        if (flags.isEmpty())
            continue;
        curFlags = flags;
        curVal = nonFlags.join(QLatin1Char(' '));
        curDesc = descFirst.isEmpty() ? QStringList{} : QStringList{descFirst};
    }
    flush();
    return options;
}

QList<FlagValuePreset> flagValuePresets(const QString &primaryFlag)
{
    if (primaryFlag == QLatin1String("--override-tensor") || primaryFlag == QLatin1String("--override-tensor-draft")
        || primaryFlag == QLatin1String("--spec-draft-override-tensor"))
        return {
            {QStringLiteral("per_layer_token_embd=CPU"),
             QStringLiteral("per-layer embeddings (Engram / PLE, e.g. Qwen4, Gemma 3n) stay in RAM")},
            {QStringLiteral("exps=CPU"), QStringLiteral("all MoE expert weights stay in RAM (like --cpu-moe)")},
            {QStringLiteral("token_embd=CPU"), QStringLiteral("token embedding table stays in RAM")},
        };
    return {};
}

QList<ServerHelpOption> probeServerHelpOptions(const QString &binary)
{
    const QString resolved = resolveProbeBinary(binary);
    if (resolved.isEmpty())
        return {};
    const auto help = llama::probeHelpText(resolved);
    return help ? parseServerHelpOptions(*help) : QList<ServerHelpOption>{};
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

// qwen4exp compute buffers, calibrated on llama.cpp b13011 CUDA (RTX 5060 Ti,
// Qwen4-35B-A3B, q4_0 KV, FA on, embedded MTP context included). Measured
// device compute buffers (main + MTP context):
//   ctx  65536: ub 64 -> 612 MiB, ub 512 -> 712 MiB
//   ctx 262144: ub 64 -> 870 MiB, ub 256 -> 1195 MiB, ub 512 -> 1729 MiB
// Host compute buffers stay below 180 MiB. The former 72 / 215 bytes per
// ctx x ubatch overestimated this ~6x (VRAM) and ~150x (RAM), which forced
// ubatch 64 and starved prompt processing on CPU-MoE setups by 3-4x.
// The coefficients below keep ~35% headroom over the measurements.
namespace {
constexpr double kQwen4expGpuBaseGb = 0.6;
constexpr double kQwen4expGpuBytesPerCtx = 1024.0;
constexpr double kQwen4expGpuBytesPerCtxUbatch = 12.0;
constexpr double kQwen4expHostBaseGb = 0.1;
constexpr double kQwen4expHostBytesPerCtxUbatch = 2.0;
} // namespace

int qwen4expUbatchForTarget(const QString &targetName)
{
    // ubatch 512 costs ~0.5 GiB more than 256 at 256k context but prompt
    // processing with CPU-resident experts scales almost linearly with it.
    const QString n = targetName.trimmed().toLower();
    if (n == QLatin1String("low_vram"))
        return 256;
    return 512;
}

std::pair<double, double> qwen4expComputeBuffersPerCtxGb(long long ubatch, long long nParallel)
{
    // 5.8.0: ctx is llama.cpp's total KV pool across all slots, so the graph
    // buffers grow with ctx x ubatch and not with --parallel.
    Q_UNUSED(nParallel);
    const double ub = double(std::max<long long>(1, ubatch));
    const double gib = 1024.0 * 1024.0 * 1024.0;
    return {(kQwen4expGpuBytesPerCtx + kQwen4expGpuBytesPerCtxUbatch * ub) / gib,
            kQwen4expHostBytesPerCtxUbatch * ub / gib};
}

std::pair<double, double> qwen4expComputeBuffersBaseGb()
{
    return {kQwen4expGpuBaseGb, kQwen4expHostBaseGb};
}

std::pair<double, double> qwen4expComputeBuffersGb(long long ctx, long long ubatch, long long nParallel)
{
    const auto [gpuPerCtx, hostPerCtx] = qwen4expComputeBuffersPerCtxGb(ubatch, nParallel);
    const double c = double(std::max<long long>(0, ctx));
    return {kQwen4expGpuBaseGb + gpuPerCtx * c, kQwen4expHostBaseGb + hostPerCtx * c};
}

} // namespace autotuner::tuning
