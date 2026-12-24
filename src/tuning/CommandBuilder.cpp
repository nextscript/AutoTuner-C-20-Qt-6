// Port of tuner.build_command and the two diffusion builders. Comments name
// the Python sections; the order of emitted tokens is identical.

#include "tuning/CommandBuilder.h"

#include "llama/LlamaRuntime.h"
#include "tuning/MoeFit.h"

#include "gguf/ModelMetadata.h"
#include "tuning/CommandAdapt.h"
#include "tuning/CommandFlags.h"
#include "tuning/ModelOverrides.h"
#include "tuning/Placement.h"

#include <QDir>
#include <QFileInfo>
#include <QSet>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>

namespace autotuner::tuning {

namespace {

constexpr long long kMoeFitDefaultMarginMib = 1024; // llama.cpp's own --fit-target default

// str(Path): native separators (backslashes on Windows).
QString pathArg(const QString &path)
{
    return QDir::toNativeSeparators(path);
}

QString pyStr(const Json &v)
{
    return QString::fromStdString(py::str(v));
}

QString floatRepr(double v)
{
    return QString::fromStdString(py::repr(v));
}

// Python repr() of a str (the common, quote-free cases).
QString strRepr(const QString &s)
{
    if (s.contains(QLatin1Char('\'')) && !s.contains(QLatin1Char('"')))
        return QLatin1Char('"') + s + QLatin1Char('"');
    QString e = s;
    e.replace(QLatin1Char('\\'), QStringLiteral("\\\\")).replace(QLatin1Char('\''), QStringLiteral("\\'"));
    return QLatin1Char('\'') + e + QLatin1Char('\'');
}

// profile.sampling.get("chat") or profile.sampling or {}
const Json *chatSampling(const profiles::ModelProfile &profile, const Json &empty)
{
    const Json *chat = py::get(profile.sampling, "chat");
    if (chat != nullptr && py::truthy(*chat))
        return chat;
    if (py::truthy(profile.sampling))
        return &profile.sampling;
    return &empty;
}

void appendTemp(QStringList &cmd, const profiles::ModelProfile &profile)
{
    const Json empty = Json::object();
    const Json *chat = chatSampling(profile, empty);
    if (!chat->is_object())
        return;
    const Json *temp = py::get(*chat, "temperature");
    if (temp == nullptr || temp->is_null())
        return;
    if (const auto f = py::toFloat(*temp))
        cmd << QStringLiteral("--temp") << floatRepr(*f);
}

void appendPositiveInt(QStringList &cmd, const Json &diff, const char *key, const QString &flag)
{
    const Json *v = py::get(diff, key);
    if (v == nullptr || v->is_null())
        return;
    const auto n = py::toInt(*v);
    if (n && *n > 0)
        cmd << flag << QString::number(*n);
}

QString mergeKey(const QString &flag)
{
    if (flag == QLatin1String("--tensor-read-lazy") || flag == QLatin1String("-lzm")
        || flag == QLatin1String("--lazy-mode"))
        return QStringLiteral("--lazy-mode");
    for (const auto &group : mergeAliasGroups()) {
        if (group.contains(flag)) {
            QString best;
            for (const QString &g : group)
                if (best.isNull() || g < best)
                    best = g;
            return best;
        }
    }
    return flag;
}

bool samePath(const QString &a, const QString &b)
{
    const QString x = QDir::cleanPath(QDir::fromNativeSeparators(a.trimmed()));
    const QString y = QDir::cleanPath(QDir::fromNativeSeparators(b.trimmed()));
#ifdef Q_OS_WIN
    return x.compare(y, Qt::CaseInsensitive) == 0;
#else
    return x == y;
#endif
}

// Values of every --ple option in an argument list (also --ple=VALUE).
QStringList pleValues(const QStringList &args)
{
    QStringList out;
    for (qsizetype i = 0; i < args.size(); ++i) {
        const QString &tok = args[i];
        if (tok == QLatin1String("--ple") && i + 1 < args.size())
            out << args[++i];
        else if (tok.startsWith(QLatin1String("--ple=")))
            out << tok.mid(6);
    }
    return out;
}

// Key of a repeatable flag: the flag together with its value.
QString repeatableKey(const QString &mergedFlag, const QString &value)
{
    return QStringLiteral("\x01") + mergedFlag + QStringLiteral("\x1f") + value.trimmed();
}

// Merge keys of an argument list. A repeatable flag counts per value, so an
// extra flag never loads the same --lora / --override-kv value twice (5.7.9).
QStringList flagKeys(const QStringList &seq)
{
    QStringList keys;
    const auto &withValues = argFlagsWithValues();
    qsizetype j = 0;
    const qsizetype n = seq.size();
    while (j < n) {
        const QString &tok = seq[j];
        const QString flag = flagName(tok);
        const bool takesTwo = argFlagsWithTwoValues().contains(flag);
        const bool takesValue = withValues.contains(flag);
        auto keyFor = [&](const QString &value) {
            return repeatableValueFlags().contains(flag) ? repeatableKey(mergeKey(flag), value) : mergeKey(flag);
        };
        if (tok.contains(QLatin1Char('='))) {
            keys << keyFor(tok.section(QLatin1Char('='), 1));
            j += 1;
        } else if (takesTwo && j + 2 < n) {
            keys << mergeKey(flag);
            j += 3;
        } else if (takesValue && j + 1 < n) {
            keys << keyFor(seq[j + 1]);
            j += 2;
        } else {
            keys << mergeKey(tok);
            j += 1;
        }
    }
    return keys;
}

// _model_supports_cache_reuse (5.8.9): false where llama-server switches --cache-reuse off with a
// warning (server-context.cpp and llama_memory_can_shift()). `arguments`: profile, Expert and extra flags.
bool supportsCacheReuse(const gguf::ModelEntry &model, const TunedConfig &config, bool nonGenerative,
                        const QStringList &arguments)
{
    if (model.mmproj || nonGenerative)
        return false;
    const QString arch = model.architecture().trimmed().toLower();
    if (arch == QLatin1String("step35") || arch == QLatin1String("deepseek41") || arch == QLatin1String("raon1nano"))
        return false; // caches that never shift
    if (arch.isEmpty())
        return true;
    // M-RoPE / IM-RoPE: more than one position per embedding.
    if (const Json *sections = py::get(model.metadata, py::s(arch + QStringLiteral(".rope.dimension_sections")));
        sections != nullptr && sections->is_array())
        for (const auto &v : *sections)
            if ((v.is_number() || v.is_boolean()) && py::toInt(v).value_or(0) > 0)
                return false;
    // A partial sliding-window cache cannot shift.
    const Json *window = py::get(model.metadata, py::s(arch + QStringLiteral(".attention.sliding_window")));
    const long long swa = window != nullptr && !window->is_null() ? py::toInt(*window).value_or(0) : 0;
    return swa <= 0 || config.ctx <= swa || arguments.contains(QStringLiteral("--swa-full"));
}

} // namespace

LoraLaunchPlan resolveLoraLaunchPlan(const QList<gguf::LoraAdapterSpec> &adapters, bool initWithoutApply,
                                     bool preferPostStartScales)
{
    LoraLaunchPlan plan;
    QList<gguf::LoraAdapterSpec> unique;
    for (const auto &a : adapters) {
        const bool known = std::any_of(unique.begin(), unique.end(), [&](const auto &u) { return samePath(u.path, a.path); });
        if (!a.path.trimmed().isEmpty() && !known)
            unique << a;
    }
    if (unique.isEmpty())
        return plan;
    const bool allUnit = std::all_of(unique.begin(), unique.end(), [](const auto &a) {
        return a.enabled && std::abs(a.scale - 1.0) <= 1e-6;
    });
    const bool colon = std::any_of(unique.begin(), unique.end(),
                                   [](const auto &a) { return a.path.contains(QLatin1Char(':')); });
    auto scaleOf = [](const gguf::LoraAdapterSpec &a) { return pyRound(a.effectiveScale(), 4); };
    if (!initWithoutApply && !allUnit && !preferPostStartScales && !colon) {
        for (const auto &a : unique) {
            const double scale = scaleOf(a);
            if (std::abs(scale - 1.0) <= 1e-6)
                plan.flags << QStringLiteral("--lora") << pathArg(a.path);
            else
                plan.flags << QStringLiteral("--lora-scaled")
                           << pathArg(a.path) + QLatin1Char(':') + QString::number(scale, 'g', 6);
        }
        return plan;
    }
    for (const auto &a : unique)
        plan.flags << QStringLiteral("--lora") << pathArg(a.path);
    if (!initWithoutApply && allUnit)
        return plan;
    plan.flags << QStringLiteral("--lora-init-without-apply");
    plan.initWithoutApply = true;
    // Zero is posted too: llama-server otherwise reports 1.0 for adapters it has not applied.
    for (qsizetype i = 0; i < unique.size(); ++i)
        plan.startupScales.push_back(Json{{"id", i},
                                          {"scale", initWithoutApply ? 0.0 : scaleOf(unique[i])},
                                          {"path", pathArg(unique[i].path).toStdString()}});
    return plan;
}

QStringList buildCommand(const gguf::ModelEntry &modelIn, const TunedConfig &configIn,
                         const profiles::ModelProfile &profile, const BuildCommandOptions &options,
                         const RuntimeProbe &probe)
{
    gguf::ModelEntry model = modelIn;
    TunedConfig config = configIn;
    std::optional<gguf::ModelEntry> draftModelStore = options.draftModel;
    bool enableSpeculative = options.enableSpeculative;
    bool enableNgram = options.enableNgram;
    std::optional<long long> promptCacheRamMib = options.promptCacheRamMib;
    const QString &serverBinary = options.serverBinary;

    // Native MoE mode: what llama.cpp picks is not passed at all.
    const bool nativeFit = config.isMoe && isNativeMoeMode(config.moeCacheMode);
    std::optional<QSet<QString>> fitFlags;
    if (nativeFit) {
        fitFlags = probe.supportedFlags ? probe.supportedFlags(serverBinary) : std::nullopt;
        if (!fitFlags)
            throw CommandBuildError(QStringLiteral("The native MoE automatic was not started: the options of the selected "
                                                   "llama.cpp build could not be read (%1). Check the build or choose "
                                                   "another MoE cache mode.")
                                        .arg(llama::probeFailure(serverBinary))
                                        .toStdString());
        if (!llama::moeCacheCapabilitiesFromFlags(*fitFlags).cacheFit)
            throw CommandBuildError("The selected llama.cpp build does not offer --moe-cache-fit (added in b13435). Select a "
                                    "newer build or choose another MoE cache mode.");
        if (config.adaptiveMemory) // fixed by the adaptive memory plan
            config.moeFitOverrides = normalizeMoeFitOverrides(
                config.moeFitOverrides
                + QStringList{QStringLiteral("batch"), QStringLiteral("ubatch"), QStringLiteral("load_mode")});
    }
    auto passes = [&config](const char *key) { return !moeFitPicks(config, QString::fromLatin1(key)); };

    if (config.adaptiveMemory) {
        config.batch = std::min<long long>(config.batch, 256);
        config.ubatch = std::min<long long>(config.ubatch, 128);
        config.loadMode = QStringLiteral("none");
        config.noMmap = true;
        config.mlock = false;
        promptCacheRamMib = config.promptCacheRamMib;
        if (config.memoryDisableVision)
            model.mmproj.reset();
        if (config.memoryDisableDraft) {
            enableSpeculative = enableNgram = false;
            draftModelStore.reset();
        }
    }
    if (config.speculationDisabled) {
        enableSpeculative = enableNgram = false;
        draftModelStore.reset();
    }
    const gguf::ModelEntry *draftModel = draftModelStore ? &*draftModelStore : nullptr;

    QString blocked = profile.runtimeBlockReason;
    if (blocked.isEmpty())
        blocked = modelRuntimeBlockReason(model);
    if (!blocked.isEmpty())
        throw CommandBuildError(blocked.toStdString());
    if (draftModel != nullptr && enableSpeculative) {
        blocked = modelRuntimeBlockReason(*draftModel);
        if (!blocked.isEmpty())
            throw CommandBuildError(blocked.toStdString());
        std::optional<int> build;
        if (model.mmproj && model.architecture().toLower() == QLatin1String("qwen35") && draftModel->isDflash2Drafter())
            build = probe.buildNumber(serverBinary);
        if (build && kQwen35VisionDflash2BrokenSince <= *build && *build < kQwen35VisionDflash2FixedSince)
            throw CommandBuildError(
                QStringLiteral("llama.cpp b%1 cannot reliably combine Qwen3.5/3.8 vision with DFlash2: since b10896 "
                               "(verified through b11249; rechecked on b11302) image requests fail with inconsistent "
                               "draft cache positions (HTTP 500). Disable Draft to use images, or disable Vision for "
                               "text-only DFlash2, or upgrade to b11319 or newer.")
                    .arg(*build)
                    .toStdString());
    }

    QStringList cmd{serverBinary,
                    QStringLiteral("-m"),
                    pathArg(model.path),
                    QStringLiteral("-c"),
                    QString::number(config.ctx),
                    QStringLiteral("-ngl"),
                    QString::number(config.ngl)};
    if (passes("threads"))
        cmd << QStringLiteral("-t") << QString::number(config.threads);
    if (passes("batch_threads"))
        cmd << QStringLiteral("-tb") << QString::number(config.batchThreads);
    if (passes("batch"))
        cmd << QStringLiteral("-b") << QString::number(config.batch);
    if (passes("ubatch"))
        cmd << QStringLiteral("-ub") << QString::number(config.ubatch);
    cmd << QStringLiteral("-ctk") << config.cacheK << QStringLiteral("-ctv") << config.cacheV << QStringLiteral("--host")
        << options.host << QStringLiteral("--port") << QString::number(options.port);

    cmd << QStringLiteral("--fit") << QStringLiteral("off");

    const bool hasLazyTable = model.readLazySizeBytes() > 0 || model.architecture().toLower() == QLatin1String("qwen4exp");
    // Resident PLE table (planResidentPle): loaded into RAM and kept on the CPU instead of being
    // mapped on demand. An Engram file (--ple) is still passed and replaces the embedded table.
    const bool pleResident = config.pleResidentInRam && hasLazyTable && !nativeFit;
    const bool lazyRequired = hasLazyTable && !pleResident;
    if (pleResident)
        cmd << QStringLiteral("--lazy-mode") << QStringLiteral("off") << QStringLiteral("-ot")
            << QStringLiteral("per_layer_token_embd=CPU");
    else if (lazyRequired)
        cmd << QStringLiteral("--lazy-mode") << QStringLiteral("on");

    cmd << QStringLiteral("--perf");
    const bool metricsOn = options.enableMetrics ? *options.enableMetrics : config.metricsEnabled;
    const bool slotsOn = options.enableSlotsApi ? *options.enableSlotsApi : config.slotsApiEnabled;
    if (metricsOn)
        cmd << QStringLiteral("--metrics");
    cmd << (slotsOn ? QStringLiteral("--slots") : QStringLiteral("--no-slots"));

    // ---- Host-memory prompt caching
    const bool visionActive = model.mmproj.has_value();
    bool visionCacheOk = !visionActive;
    if (visionActive) {
        const auto buildNumber = probe.buildNumber(serverBinary);
        visionCacheOk = buildNumber && *buildNumber >= kMinVisionPromptCacheBuild;
    }
    // 5.8.9: decision and embedding models never sample, so speculation is left out.
    const QStringList givenExtras = options.extraArgs.value_or(QStringList());
    const bool nonGenerative = isNonGenerativeModel(model, profile.extraArgs + givenExtras);
    if (nonGenerative)
        enableSpeculative = enableNgram = false;
    const long long resolvedCacheRamMib = promptCacheRamMib ? *promptCacheRamMib : config.promptCacheRamMib;
    if (options.enablePromptCache && visionCacheOk) {
        cmd << QStringLiteral("--cache-ram") << QString::number(resolvedCacheRamMib);
        // llama-server keeps idle slots in the prompt cache by default and warns when there is none.
        // Builds without the option lose it in the compatibility filter.
        if (resolvedCacheRamMib == 0)
            cmd << QStringLiteral("--no-cache-idle-slots");
        else if (supportsCacheReuse(model, config, nonGenerative,
                                    profile.extraArgs + config.extraCliFlags + givenExtras))
            cmd << QStringLiteral("--cache-reuse") << QString::number(kPromptCacheReuseMinChunk);
    } else {
        cmd << QStringLiteral("--cache-ram") << QStringLiteral("0") << QStringLiteral("--no-cache-idle-slots");
    }
    if (visionActive && config.noMmprojOffload)
        cmd << QStringLiteral("--no-mmproj-offload");

    // ---- Speculative decoding
    const long long draftNMaxForced = config.draftNMax;
    const int draftVal = resolveDraftNMax(profile, draftModel,
                                          draftNMaxForced != 0 ? std::optional<long long>(draftNMaxForced) : std::nullopt);
    const double draftPMin = config.draftPMin ? *config.draftPMin : resolveDraftPMin(profile, draftModel);
    const bool visionLoaded = model.mmproj.has_value();
    bool visionBlocksExternal = visionLoaded;
    if (visionLoaded && enableSpeculative && draftModel != nullptr) {
        const auto binFlags = probe.supportedFlags(serverBinary);
        visionBlocksExternal = !(binFlags && binFlags->contains(QStringLiteral("--spec-type")));
    }
    const bool useExternal = enableSpeculative && draftModel != nullptr && !visionBlocksExternal;
    const bool externalIsMtpHead =
        useExternal && (draftModel->isStandaloneDrafter() || draftModel->hasEmbeddedMtp());
    std::optional<QString> externalSpecType;
    if (useExternal)
        externalSpecType = draftModel->drafterSpecType();
    const bool useIntegrated =
        enableSpeculative && model.hasEmbeddedMtp() && draftModel == nullptr && !embeddedMtpDraftUnusable(model);

    const QString ngramMethod = (profile.ngramMethod.isEmpty() ? QStringLiteral("ngram-mod") : profile.ngramMethod).toLower();
    const bool ngramConflictsWithMtp = ngramMethod == QLatin1String("ngram-mod");
    const bool useNgram = enableNgram && !(useIntegrated && ngramConflictsWithMtp);

    QStringList specTypes;
    if (useIntegrated)
        specTypes << QStringLiteral("draft-mtp");
    else if (externalIsMtpHead)
        specTypes << QStringLiteral("draft-mtp");
    else if (externalSpecType == QStringLiteral("eagle3"))
        specTypes << QStringLiteral("draft-eagle3");
    else if (externalSpecType == QStringLiteral("dflash"))
        specTypes << QStringLiteral("draft-dflash");
    else if (externalSpecType == QStringLiteral("dspark"))
        specTypes << QStringLiteral("draft-dspark");
    if (useNgram)
        specTypes << ngramMethod;
    if (!specTypes.isEmpty())
        cmd << QStringLiteral("--spec-type") << specTypes.join(QLatin1Char(','));

    if (useExternal) {
        cmd << QStringLiteral("-md") << pathArg(draftModel->path);
        const auto dst = draftModel->drafterSpecType();
        if (config.tensorSplit && !config.tensorSplit->isEmpty() && dst
            && (*dst == QLatin1String("eagle3") || *dst == QLatin1String("dflash") || *dst == QLatin1String("dspark"))
            && config.ngl > std::max(model.nLayers(), gguf::effectiveLayerCount(model.metadata))
            && std::max(model.nLayers(), gguf::effectiveLayerCount(model.metadata)) > 0) {
            long long outputDevice = -1;
            const QStringList parts = config.tensorSplit->split(QLatin1Char(','));
            for (qsizetype i = 0; i < parts.size(); ++i) {
                const auto v = py::toFloat(Json(parts[i].toStdString()));
                if (!v)
                    throw CommandBuildError(
                        ("could not convert string to float: " + strRepr(parts[i])).toStdString());
                if (*v > 0)
                    outputDevice = std::max<long long>(outputDevice, i);
            }
            if (config.mainGpu != std::optional<long long>(outputDevice))
                throw CommandBuildError("The external drafter shares the target output tensor, but the multi-GPU plan "
                                        "places it outside the budgeted draft GPU. Use a single GPU or a runtime with "
                                        "verified device reordering.");
        }
        // 5.7.2: single-GPU DSpark shares embeddings and the LM head with the
        // target, so -devd is omitted without a tensor split; multi-GPU plans
        // keep the pin to the shared output GPU.
        const bool hasSplit = config.tensorSplit && !config.tensorSplit->isEmpty();
        if (config.draftDevice && !config.draftDevice->isEmpty()
            && !(externalSpecType == QStringLiteral("dspark") && !hasSplit))
            cmd << QStringLiteral("--spec-draft-device") << *config.draftDevice;
        else if (config.tensorSplit && !config.tensorSplit->isEmpty())
            throw CommandBuildError("Cannot pin the external drafter to its budgeted GPU: the multi-GPU plan has no "
                                    "exact backend device identity. Re-detect hardware with the selected llama-server "
                                    "or disable the external drafter.");
        cmd << QStringLiteral("--spec-draft-ngl") << QStringLiteral("99");
        cmd << QStringLiteral("--spec-draft-n-max") << QString::number(draftVal);
        cmd << QStringLiteral("--spec-draft-p-min") << floatRepr(draftPMin);
        // 5.8.2: DSpark too (draft compute buffers 5,978 -> 93 MiB on b13435).
        // 5.8.3: and every external MTP head, also one of the target's own architecture.
        if (externalIsMtpHead || (dst && (*dst == QLatin1String("dflash") || *dst == QLatin1String("dspark") || *dst == QLatin1String("mtp"))))
            cmd << QStringLiteral("--spec-draft-n-ubatch")
                << QString::number(std::min<long long>(kDraftContextUbatch, std::max<long long>(1, config.ubatch)));
    } else if (useIntegrated) {
        cmd << QStringLiteral("--spec-draft-n-max") << QString::number(draftVal);
        cmd << QStringLiteral("--spec-draft-ngl") << QStringLiteral("99");
        cmd << QStringLiteral("--spec-draft-p-min") << floatRepr(draftPMin);
    }

    if (useNgram) {
        auto orDefault = [](long long v, long long d) { return v != 0 ? v : d; };
        if (ngramMethod == QLatin1String("ngram-mod")) {
            cmd << QStringLiteral("--spec-ngram-mod-n-match") << QString::number(orDefault(profile.ngramNMatch, 24));
            cmd << QStringLiteral("--spec-ngram-mod-n-min") << QString::number(orDefault(profile.ngramNMin, 48));
            cmd << QStringLiteral("--spec-ngram-mod-n-max") << QString::number(orDefault(profile.ngramNMax, 64));
        } else if (ngramMethod == QLatin1String("ngram-map-k4v")) {
            cmd << QStringLiteral("--spec-ngram-map-k4v-size-n") << QString::number(orDefault(profile.ngramK4vSizeN, 16));
            cmd << QStringLiteral("--spec-ngram-map-k4v-size-m") << QString::number(orDefault(profile.ngramK4vSizeM, 24));
            cmd << QStringLiteral("--spec-ngram-map-k4v-min-hits")
                << QString::number(orDefault(profile.ngramK4vMinHits, 1));
        }
    }

    cmd << QStringLiteral("-fa") << (config.flashAttn ? QStringLiteral("on") : QStringLiteral("off"));
    if (config.numa && !config.numa->isEmpty())
        cmd << QStringLiteral("--numa") << *config.numa;
    if (const auto loadMode = effectiveLoadMode(config); loadMode && passes("load_mode"))
        cmd << QStringLiteral("--load-mode") << *loadMode;
    else if (nativeFit && passes("load_mode")) // kept at llama.cpp's default: it has to be told
        cmd << QStringLiteral("--load-mode") << QStringLiteral("auto");
    if (config.noContextShift)
        cmd << QStringLiteral("--no-context-shift");
    if (config.noKvOffload)
        cmd << QStringLiteral("--no-kv-offload");
    if (config.ropeScaling && config.ropeScaleFactor > 1.0)
        cmd << QStringLiteral("--rope-scaling") << QStringLiteral("yarn") << QStringLiteral("--rope-scale")
            << QString::number((long long)config.ropeScaleFactor);
    if (const double yarnAttn = normalizeYarnAttnFactor(config.yarnAttnFactor); yarnAttn > 0.0)
        cmd << QStringLiteral("--yarn-attn-factor") << formatCleanFloat(yarnAttn);
    if (config.nCpuMoe && *config.nCpuMoe > 0 && passes("n_cpu_moe"))
        cmd << QStringLiteral("--n-cpu-moe") << QString::number(*config.nCpuMoe);
    // MoE expert caches (native-only, planned by MoeDiskCache right before the
    // launch): the host tier exists only on top of a device tier.
    if (nativeFit) {
        cmd << QStringLiteral("--moe-cache-fit");
        if (moeFitKeepsExpertsInCpu(config))
            cmd << QStringLiteral("--cpu-moe");
        // llama.cpp does not count the vision projector: it goes on top of the margin.
        const long long visionMib = (long long)std::ceil(std::max(0.0, config.visionVramGb) * 1024.0);
        const auto setsMargin = [](const QStringList &args) {
            return std::any_of(args.begin(), args.end(), [](const QString &a) {
                const QString flag = a.section(QLatin1Char('='), 0, 0);
                return flag == QLatin1String("-fitt") || flag == QLatin1String("--fit-target");
            });
        };
        if ((config.moeFitTargetMib || visionMib > 0) && fitFlags->contains(QStringLiteral("--fit-target"))
            && !setsMargin(profile.extraArgs) && !setsMargin(config.extraCliFlags))
            cmd << QStringLiteral("--fit-target")
                << QString::number(config.moeFitTargetMib.value_or(kMoeFitDefaultMarginMib) + visionMib);
        if (passes("moe_device_cache") && config.requestedMoeDeviceCacheMib.value_or(0) > 0)
            cmd << QStringLiteral("--moe-cache-mib") << QString::number(*config.requestedMoeDeviceCacheMib);
    } else if (config.moeCacheMode.trimmed().toLower() != QLatin1String("off") && config.moeDeviceCacheSupported
        && config.moeDeviceCacheMib > 0) {
        cmd << QStringLiteral("--moe-cache-mib") << QString::number(config.moeDeviceCacheMib);
        if (config.moeHostCacheSupported && config.moeHostCacheMib > 0)
            cmd << QStringLiteral("--moe-cache-host-mib") << QString::number(config.moeHostCacheMib);
    }
    if (config.deviceOrder && !config.deviceOrder->isEmpty())
        cmd << QStringLiteral("--device") << *config.deviceOrder;
    if (config.tensorSplit && !config.tensorSplit->isEmpty())
        cmd << QStringLiteral("--tensor-split") << *config.tensorSplit;
    if (config.mainGpu)
        cmd << QStringLiteral("--main-gpu") << QString::number(*config.mainGpu);
    cmd << QStringLiteral("--parallel") << QString::number(std::max<long long>(1, config.nParallel));
    // 5.8.0: unified KV pool. "on" always, "auto" when the plan resolved to a shared
    // pool for several slots (sparse K-pool, hy_v4_flash); "off" forces split streams.
    {
        const QString kvu = config.kvUnified.trimmed().toLower();
        if (kvu == QLatin1String("on") || (kvu == QLatin1String("auto") && config.kvUnifiedEffective && config.nParallel > 1))
            cmd << QStringLiteral("--kv-unified");
        else if (kvu == QLatin1String("off"))
            cmd << QStringLiteral("--no-kv-unified");
    }

    const Json &s = config.sampling;
    auto sample = [&](const char *key) -> QString {
        if (!s.is_object() || !s.contains(key))
            throw std::out_of_range(std::string("'") + key + "'"); // str(KeyError)
        return pyStr(s[key]);
    };
    cmd << QStringLiteral("--temp") << sample("temperature") << QStringLiteral("--top-k") << sample("top_k")
        << QStringLiteral("--top-p") << sample("top_p") << QStringLiteral("--min-p") << sample("min_p")
        << QStringLiteral("--repeat-penalty") << sample("repeat_penalty");
    cmd << QStringLiteral("--presence-penalty")
        << (s.is_object() && s.contains("presence_penalty") ? pyStr(s["presence_penalty"]) : floatRepr(0.0));

    if (model.mmproj) {
        cmd << QStringLiteral("--mmproj") << pathArg(*model.mmproj);
        if (config.mmprojDevice && !config.mmprojDevice->isEmpty() && !config.noMmprojOffload)
            cmd << QStringLiteral("--mmproj-device") << *config.mmprojDevice;
    }
    // ---- External per-layer embeddings (Engram selector, native-only)
    if (model.ple) {
        const QString &ple = *model.ple;
        if (!QFileInfo(ple).isFile())
            throw CommandBuildError(QStringLiteral("The selected Engram / per-layer embedding file no longer exists: %1. "
                                                   "Choose another file or None in the Engram selector.")
                                        .arg(pathArg(ple))
                                        .toStdString());
        if (!serverBinary.isEmpty()) {
            const auto flags = probe.supportedFlags(serverBinary);
            if (flags && !flags->contains(QStringLiteral("--ple")))
                throw CommandBuildError("The selected llama-server does not support --ple (external per-layer "
                                        "embeddings). Select None in the Engram selector or choose a build that "
                                        "lists --ple in its --help.");
        }
        const QStringList *const sources[] = {&profile.extraArgs, &config.extraCliFlags,
                                               options.extraArgs ? &*options.extraArgs : nullptr};
        for (const QStringList *src : sources) {
            if (src == nullptr)
                continue;
            for (const QString &v : pleValues(*src))
                if (!samePath(v, ple))
                    throw CommandBuildError(QStringLiteral("Two different per-layer embedding files are requested: the "
                                                           "Engram selector chose %1, the Extra CLI flags or the profile "
                                                           "pass --ple %2. Keep only one of them.")
                                                .arg(pathArg(ple), v)
                                                .toStdString());
        }
        cmd << QStringLiteral("--ple") << pathArg(ple);
    } else if (model.pleShard) {
        // 5.7.6: external PLE / n-gram shard paired by the scanner, unless the
        // profile or the Extra CLI flags already pass --ple / --shard.
        bool userSupplied = false;
        const QStringList *const sources[] = {&profile.extraArgs, &config.extraCliFlags,
                                               options.extraArgs ? &*options.extraArgs : nullptr};
        for (const QStringList *src : sources) {
            if (src == nullptr)
                continue;
            for (const QString &tok : *src) {
                const QString key = tok.section(QLatin1Char('='), 0, 0);
                if (key == QLatin1String("--ple") || key == QLatin1String("--shard"))
                    userSupplied = true;
            }
        }
        if (!userSupplied) {
            if (!QFileInfo(*model.pleShard).isFile())
                throw CommandBuildError(QStringLiteral("External PLE/n-gram shard no longer exists on disk: %1. "
                                                       "Refresh the model list in AutoTuner.")
                                            .arg(pathArg(*model.pleShard))
                                            .toStdString());
            cmd << QStringLiteral("--ple") << pathArg(*model.pleShard);
        }
    }
    cmd << resolveLoraLaunchPlan(model.loraAdapters, model.loraInitWithoutApply, options.preferPostStartLoraScales).flags;
    if (const QString karch = model.architecture().trimmed().toLower();
        karch == QLatin1String("kolibri1") || karch == QLatin1String("bienenelfe1"))
        cmd << kolibriMainlineOverrides(model, serverBinary.isEmpty() ? std::nullopt : probe.buildNumber(serverBinary));
    // 5.7.3: modeled --override-kv entries (active experts, sparse-attention top-k);
    // a key the user already sets in the profile or the Extra CLI flags wins.
    cmd << modelKvOverrideArgs(model, config,
                               existingOverrideKvKeys({&profile.extraArgs, &config.extraCliFlags,
                                                       options.extraArgs ? &*options.extraArgs : nullptr}));

    // ---- Extra-flag merge (de-duplicated, order-preserving)
    QSet<QString> seen;
    for (const QString &key : flagKeys(cmd))
        seen.insert(key);
    const QString loadModeKey = mergeKey(QStringLiteral("--load-mode"));
    const auto &withValues = argFlagsWithValues();
    const auto &repeatable = repeatableValueFlags();

    auto appendUnique = [&](const QStringList &srcIn) {
        if (srcIn.isEmpty())
            return;
        const QStringList src = normalizeLegacyLoadFlags(srcIn).first;
        qsizetype j = 0;
        const qsizetype n = src.size();
        while (j < n) {
            const QString tok = src[j];
            const QString flag = flagName(tok);
            const bool inlineValue = tok.contains(QLatin1Char('='));
            const bool takesTwo = argFlagsWithTwoValues().contains(flag);
            const bool takesValue = withValues.contains(flag);
            QString key;
            QStringList chunk;
            if (inlineValue) {
                key = flag;
                chunk = {tok};
                j += 1;
            } else if (takesTwo && j + 2 < n) {
                key = flag;
                chunk = {tok, src[j + 1], src[j + 2]};
                j += 3;
            } else if (takesValue && j + 1 < n) {
                key = flag;
                chunk = {tok, src[j + 1]};
                j += 2;
            } else {
                key = tok;
                chunk = {tok};
                j += 1;
            }
            key = mergeKey(key);
            auto valueOf = [&]() {
                return inlineValue ? tok.section(QLatin1Char('='), 1) : (chunk.size() > 1 ? chunk[1] : QString());
            };
            if (repeatable.contains(flag)) // tuple key (key, value.strip())
                key = repeatableKey(key, valueOf());
            if (key == loadModeKey && !seen.contains(key)) {
                const QString value = valueOf().trimmed().toLower();
                if (value == QLatin1String("mlock") || value == QLatin1String("mmap+mlock"))
                    throw CommandBuildError("Memory locking in Extra CLI flags bypasses safety checks. Select "
                                            "mlock/mmap+mlock in the Expert load-mode dropdown or use --force-mlock "
                                            "instead.");
            }
            if (lazyRequired && key == QLatin1String("--lazy-mode")) {
                const QString value = valueOf().trimmed().toLower();
                if (value != QLatin1String("auto") && value != QLatin1String("on"))
                    throw CommandBuildError("This model's memory plan requires --lazy-mode on for its giant row table. "
                                            "Remove the conflicting lazy-mode override; eager loading requires a full "
                                            "memory replan.");
            }
            if (model.ple && flag == QLatin1String("--ple") && samePath(valueOf(), *model.ple))
                continue; // the same file as the Engram selector: already emitted
            if (seen.contains(key))
                continue;
            seen.insert(key);
            cmd << chunk;
        }
    };
    appendUnique(profile.extraArgs);
    appendUnique(config.extraCliFlags);
    if (options.extraArgs)
        appendUnique(*options.extraArgs);
    if (config.adaptiveMemory) {
        QStringList filtered;
        for (const QString &arg : cmd)
            if (arg != QLatin1String("--op-offload") && arg != QLatin1String("--no-op-offload"))
                filtered << arg;
        cmd = filtered;
        cmd << QStringLiteral("--no-op-offload");
    }
    if (nativeFit)
        for (qsizetype i = 1; i < cmd.size(); ++i) {
            const QString flag = flagName(cmd[i]);
            if (flag != QLatin1String("-sm") && flag != QLatin1String("--split-mode"))
                continue;
            const QString value = cmd[i].contains(QLatin1Char('=')) ? cmd[i].section(QLatin1Char('='), 1) : cmd.value(i + 1);
            if (value.trimmed().toLower() == QLatin1String("tensor"))
                throw CommandBuildError("The native MoE automatic does not work with --split-mode tensor. Remove that argument "
                                        "or choose another MoE cache mode.");
        }
    return cmd;
}

std::optional<int> diffusionAlgorithmValue(const Json &raw)
{
    if (raw.is_null() || (raw.is_string() && raw.get<std::string>().empty()))
        return std::nullopt;
    if (raw.is_boolean())
        return std::nullopt;
    if (raw.is_number_integer() || raw.is_number_unsigned()) {
        const long long v = raw.get<long long>();
        return (0 <= v && v <= 4) ? std::optional<int>(int(v)) : std::nullopt;
    }
    const QString name = QString::fromStdString(py::str(raw)).trimmed().toLower();
    bool allDigits = !name.isEmpty();
    for (const QChar c : name)
        if (!c.isDigit())
            allDigits = false;
    if (allDigits) {
        bool ok = false;
        const long long v = name.toLongLong(&ok);
        return (ok && 0 <= v && v <= 4) ? std::optional<int>(int(v)) : std::nullopt;
    }
    static const std::map<QString, int> kAlgorithms{
        {QStringLiteral("origin"), 0},      {QStringLiteral("entropy"), 1},          {QStringLiteral("entropy_based"), 1},
        {QStringLiteral("margin"), 2},      {QStringLiteral("margin_based"), 2},     {QStringLiteral("random"), 3},
        {QStringLiteral("confidence"), 4},  {QStringLiteral("confidence_based"), 4}};
    const auto it = kAlgorithms.find(name);
    return it == kAlgorithms.end() ? std::nullopt : std::optional<int>(it->second);
}

QStringList buildDiffusionCommand(const gguf::ModelEntry &model, const TunedConfig &config,
                                  const profiles::ModelProfile &profile, const QString &diffusionBinary,
                                  const QString &prompt, const std::optional<QStringList> &extraArgs, QStringList *notes)
{
    const Json diff = py::truthy(profile.diffusion) ? profile.diffusion : Json::object();
    QStringList cmd{diffusionBinary,
                    QStringLiteral("-m"),
                    pathArg(model.path),
                    QStringLiteral("-c"),
                    QString::number(config.ctx),
                    QStringLiteral("-ngl"),
                    QString::number(config.ngl),
                    QStringLiteral("-b"),
                    QString::number(config.batch),
                    QStringLiteral("-ub"),
                    QString::number(config.ubatch)};
    cmd << QStringLiteral("-ctk") << config.cacheK << QStringLiteral("-ctv") << config.cacheV;
    cmd << QStringLiteral("-fa") << (config.flashAttn ? QStringLiteral("on") : QStringLiteral("off"));
    cmd << QStringLiteral("--perf");
    if (config.tensorSplit && !config.tensorSplit->isEmpty())
        cmd << QStringLiteral("--tensor-split") << *config.tensorSplit;
    if (config.mainGpu)
        cmd << QStringLiteral("--main-gpu") << QString::number(*config.mainGpu);

    appendPositiveInt(cmd, diff, "n_predict", QStringLiteral("-n"));
    appendPositiveInt(cmd, diff, "steps", QStringLiteral("--diffusion-steps"));
    if (const Json *algRaw = py::get(diff, "algorithm")) {
        if (const auto alg = diffusionAlgorithmValue(*algRaw))
            cmd << QStringLiteral("--diffusion-algorithm") << QString::number(*alg);
    }

    const Json *epsRaw = py::get(diff, "eps");
    const Json *blockRaw = py::get(diff, "block_length");
    bool hasEps = epsRaw != nullptr && !epsRaw->is_null();
    const bool hasBlock = blockRaw != nullptr && !blockRaw->is_null();
    if (hasEps && hasBlock) {
        const QString line = QStringLiteral(
            "[AutoTuner] diffusion profile sets BOTH eps and block_length; using block_length (pick one to silence "
            "this).");
        if (notes)
            notes->append(line);
        else
            std::fprintf(stdout, "%s\n", line.toUtf8().constData());
        hasEps = false;
    }
    if (hasBlock) {
        const auto bl = py::toInt(*blockRaw);
        if (bl && *bl > 0)
            cmd << QStringLiteral("--diffusion-block-length") << QString::number(*bl);
    } else if (hasEps) {
        if (const auto e = py::toFloat(*epsRaw))
            cmd << QStringLiteral("--diffusion-eps") << floatRepr(*e);
    }
    if (const Json *visual = py::get(diff, "visual"); visual && py::truthy(*visual))
        cmd << QStringLiteral("--diffusion-visual");
    appendTemp(cmd, profile);
    if (!prompt.isEmpty())
        cmd << QStringLiteral("-p") << prompt;
    if (const Json *forkArgs = py::get(diff, "fork_args"); forkArgs && py::truthy(*forkArgs) && forkArgs->is_array())
        for (const auto &arg : *forkArgs)
            cmd << pyStr(arg);
    if (extraArgs)
        cmd << *extraArgs;
    return cmd;
}

QStringList buildDiffusionServerCommand(const gguf::ModelEntry &model, const TunedConfig &config,
                                        const profiles::ModelProfile &profile, const QString &serverBinary,
                                        const QString &host, int port, const QString &alias,
                                        const std::optional<QStringList> &extraArgs, std::optional<bool> enableMetrics,
                                        std::optional<bool> enableSlotsApi)
{
    const Json diff = py::truthy(profile.diffusion) ? profile.diffusion : Json::object();
    QStringList cmd{serverBinary, QStringLiteral("-m"), pathArg(model.path)};
    if (const auto table = model.launchPle()) { // 5.7.6: PLE / engram table unless passed by the user
        QStringList user = profile.extraArgs + config.extraCliFlags;
        if (extraArgs)
            user << *extraArgs;
        const bool supplied = std::any_of(user.begin(), user.end(), [](const QString &tok) {
            const QString key = tok.section(QLatin1Char('='), 0, 0);
            return key == QLatin1String("--ple") || key == QLatin1String("--shard");
        });
        if (!supplied)
            cmd << QStringLiteral("--ple") << pathArg(*table);
    }
    cmd << QStringLiteral("-c") << QString::number(config.ctx) << QStringLiteral("-ngl") << QString::number(config.ngl)
        << QStringLiteral("-b") << QString::number(config.batch) << QStringLiteral("-ub")
        << QString::number(config.ubatch);
    cmd << QStringLiteral("--perf");
    if (config.tensorSplit && !config.tensorSplit->isEmpty())
        cmd << QStringLiteral("--tensor-split") << *config.tensorSplit;
    if (config.mainGpu)
        cmd << QStringLiteral("--main-gpu") << QString::number(*config.mainGpu);
    if (model.mmproj && !model.mmproj->isEmpty())
        cmd << QStringLiteral("--mmproj") << pathArg(*model.mmproj);
    appendPositiveInt(cmd, diff, "steps", QStringLiteral("--diffusion-steps"));
    appendTemp(cmd, profile);
    cmd << QStringLiteral("--host") << host << QStringLiteral("--port") << QString::number(port);
    // The alias is accepted for the callers but not forwarded: llama-diffusion-gemma-server
    // (PR #24427) exits with "error: invalid argument: -a".
    Q_UNUSED(alias);
    const bool metricsOn = enableMetrics ? *enableMetrics : config.metricsEnabled;
    const bool slotsOn = enableSlotsApi ? *enableSlotsApi : config.slotsApiEnabled;
    if (metricsOn)
        cmd << QStringLiteral("--metrics");
    if (slotsOn)
        cmd << QStringLiteral("--slots");
    if (extraArgs)
        cmd << *extraArgs;
    return cmd;
}

} // namespace autotuner::tuning
