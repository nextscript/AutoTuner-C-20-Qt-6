// Port of the qt_launcher.MainWindow settings side of the control API
// (upstream 5.7.3): reading, patching and resetting a model's persisted
// launch settings from GET/POST/PUT/PATCH /api/v1/models/<id>/settings.
// Everything here runs on the GUI thread (see handleControlRequest).

#include "gui/MainWindow.h"

#include "control/ControlCatalogue.h"
#include "gguf/LoraAdapters.h"
#include "gguf/ModelScanner.h"
#include "gui/ExpertPanel.h"
#include "gui/GuiCommon.h"
#include "llama/LlamaRuntime.h"
#include "settings/AppSettings.h"
#include "tuning/CommandBuilder.h"
#include "tuning/ExpertValues.h"
#include "tuning/ModelOverrides.h"
#include "tuning/PerformanceTarget.h"

#include <QDateTime>
#include <QFileInfo>
#include <QLabel>
#include <QDir>
#include <QSignalBlocker>
#include <QSpinBox>

#include <algorithm>
#include <cmath>

namespace autotuner::gui {

namespace {

using control::ControlApiError;

[[noreturn]] void invalid(const QString &message)
{
    throw ControlApiError(message, 400, QStringLiteral("invalid_request"), true);
}

[[noreturn]] void unsupported(const QString &message)
{
    throw ControlApiError(message, 409, QStringLiteral("unsupported_setting"), true);
}

// repr() of a sorted Python list of strings: ['a', 'b'].
QString pyListRepr(QStringList items, bool sort = true)
{
    if (sort)
        items.sort();
    QStringList quoted;
    for (const QString &s : items)
        quoted << QStringLiteral("'%1'").arg(s);
    return QStringLiteral("[%1]").arg(quoted.join(QStringLiteral(", ")));
}

QString pyValue(const Json &v)
{
    return QString::fromStdString(py::str(v));
}

QString pyFloat(double v)
{
    return pyValue(Json(v));
}

QString optString(const Json &obj, const char *key)
{
    if (!obj.is_object() || !obj.contains(key) || !py::truthy(obj[key]))
        return {};
    return QString::fromStdString(py::str(obj[key]));
}

// _req_int: a JSON integer (never a bool) inside [lo, hi].
long long reqInt(const QString &key, const Json &raw, long long lo, long long hi)
{
    if (!raw.is_number_integer())
        invalid(QStringLiteral("%1 must be an integer between %2 and %3.").arg(key).arg(lo).arg(hi));
    const long long v = raw.get<long long>();
    if (v < lo || v > hi)
        invalid(QStringLiteral("%1 must be between %2 and %3 (got %4).").arg(key).arg(lo).arg(hi).arg(v));
    return v;
}

double reqFloat(const QString &key, const Json &raw, double lo, double hi)
{
    if (!raw.is_number())
        invalid(QStringLiteral("%1 must be a number between %2 and %3.").arg(key, pyFloat(lo), pyFloat(hi)));
    const double v = raw.get<double>();
    if (std::isnan(v) || v < lo || v > hi)
        invalid(QStringLiteral("%1 must be between %2 and %3 (got %4).").arg(key, pyFloat(lo), pyFloat(hi), pyValue(raw)));
    return v;
}

bool reqBool(const QString &key, const Json &raw)
{
    if (!raw.is_boolean())
        invalid(QStringLiteral("%1 must be a boolean.").arg(key));
    return raw.get<bool>();
}

// A lower-cased choice out of `allowed`; anything else is a 400.
QString reqChoice(const QString &key, const Json &raw, const QStringList &allowed, bool sortedMessage = true)
{
    const QString sv = raw.is_string() ? QString::fromStdString(raw.get<std::string>()).trimmed().toLower() : QString();
    if (!raw.is_string() || !allowed.contains(sv))
        invalid(QStringLiteral("%1 must be one of %2.").arg(key, pyListRepr(allowed, sortedMessage)));
    return sv;
}

// "lora_adapters" of a settings patch: file names or paths, or objects with
// path/filename/name, scale and enabled. Known file names become full paths.
Json parseLoraAdapters(const Json &raw, const QStringList &folderLoras)
{
    Json out = Json::array();
    if (raw.is_null())
        return out;
    if (!raw.is_array())
        invalid(QStringLiteral("lora_adapters must be a list."));
    auto resolve = [&](const QString &name) {
        for (const QString &f : folderLoras)
            if (QFileInfo(f).fileName().compare(name, Qt::CaseInsensitive) == 0)
                return QDir::toNativeSeparators(f).toStdString();
        return name.toStdString();
    };
    for (const Json &item : raw) {
        if (item.is_string()) {
            out.push_back(Json{{"path", resolve(QString::fromStdString(item.get<std::string>()).trimmed())},
                               {"scale", 1.0},
                               {"enabled", true}});
            continue;
        }
        if (!item.is_object())
            invalid(QStringLiteral("lora_adapters items must be path strings or objects."));
        QString path;
        for (const char *key : {"path", "filename", "name"})
            if (path.isEmpty())
                path = optString(item, key).trimmed();
        if (path.isEmpty())
            invalid(QStringLiteral("Each lora_adapters item must include 'path' or 'filename'."));
        out.push_back(Json{{"path", resolve(path)},
                           {"scale", reqFloat(QStringLiteral("lora scale"), item.value("scale", Json(1.0)), -10.0, 10.0)},
                           {"enabled", reqBool(QStringLiteral("lora enabled"), item.value("enabled", Json(true)))}});
    }
    return out;
}

const QStringList &loadModes()
{
    static const QStringList modes{QStringLiteral("auto"), QStringLiteral("none"), QStringLiteral("mmap"),
                                   QStringLiteral("mlock"), QStringLiteral("mmap+mlock"), QStringLiteral("dio")};
    return modes;
}

const QStringList &reasoningEfforts()
{
    static const QStringList efforts{QStringLiteral("auto"),   QStringLiteral("off"),  QStringLiteral("minimal"),
                                     QStringLiteral("low"),    QStringLiteral("medium"), QStringLiteral("high"),
                                     QStringLiteral("xhigh"),  QStringLiteral("extra_high"), QStringLiteral("max")};
    return efforts;
}

} // namespace

// MainWindow._values_dict_from_cfg: any TunedConfig in the Expert "values" shape.
Json MainWindow::expertValuesFromCfg(const tuning::TunedConfig &cfg)
{
    const QStringList extrasIn = cfg.extraCliFlags;
    const ParsedReasoning reasoning = parseReasoningFromExtras(extrasIn);
    const ParsedReasoningBudget budget = parseReasoningBudgetExtras(reasoning.leftover);
    const ParsedModeledValues modeledValues = parseModeledValueExtras(budget.leftover);
    auto has = [&](const char *flag) { return extrasIn.contains(QLatin1String(flag)); };
    QString chatAgent = QStringLiteral("off");
    if (has("--agent") || has("-ag"))
        chatAgent = QStringLiteral("agent");
    else if (has("--ui-agent"))
        chatAgent = QStringLiteral("ui-agent");
    // 5.8.0: the tuned kv_unified mode first, extra flags only refine "auto".
    QString kvUnified = cfg.kvUnified.trimmed().toLower();
    if (kvUnified != QLatin1String("on") && kvUnified != QLatin1String("off"))
        kvUnified = QStringLiteral("auto");
    if (kvUnified == QLatin1String("auto")) {
        if (has("--kv-unified") || has("-kvu"))
            kvUnified = QStringLiteral("on");
        else if (has("--no-kv-unified") || has("-no-kvu"))
            kvUnified = QStringLiteral("off");
    }
    static const QSet<QString> modeled{
        QStringLiteral("--jinja"),        QStringLiteral("--verbose"),       QStringLiteral("-v"),
        QStringLiteral("--metrics"),      QStringLiteral("--slots"),         QStringLiteral("--reasoning-preserve"),
        QStringLiteral("--ui-agent"),     QStringLiteral("--agent"),         QStringLiteral("-ag"),
        QStringLiteral("--kv-unified"),   QStringLiteral("-kvu"),            QStringLiteral("--no-kv-unified"),
        QStringLiteral("-no-kvu"),        QStringLiteral("--backend-sampling"), QStringLiteral("-bs"),
        QStringLiteral("--swa-full"),     QStringLiteral("--no-warmup"),     QStringLiteral("--connect")};
    QStringList freeFlags;
    for (const QString &f : modeledValues.leftover)
        if (!modeled.contains(f))
            freeFlags << f;
    const Json &s = cfg.sampling;
    auto sample = [&](const char *key, double fallback) {
        if (s.is_object() && s.contains(key))
            if (const auto v = py::toFloat(s[key]))
                return *v;
        return fallback;
    };
    const double yarnAttn = tuning::normalizeYarnAttnFactor(cfg.yarnAttnFactor);
    const QString moeMode = cfg.moeCacheMode.trimmed().toLower();

    Json v = Json::object();
    v["ctx"] = cfg.ctx;
    v["cache_k"] = cfg.cacheK.toStdString();
    v["cache_v"] = cfg.cacheV.toStdString();
    v["ngl"] = std::min<long long>(999, cfg.ngl);
    v["n_cpu_moe"] = cfg.nCpuMoe.value_or(0);
    v["expert_used_count"] = cfg.expertUsedCount.value_or(0);
    v["indexer_top_k"] = cfg.indexerTopK.value_or(0);
    v["yarn_attn_factor"] = yarnAttn;
    v["moe_cache_mode"] = tuning::normalizeMoeCacheMode(moeMode).toStdString();
    if (tuning::isNativeMoeMode(moeMode)) {
        Json keys = Json::array();
        for (const QString &k : cfg.moeFitOverrides)
            keys.push_back(k.toStdString());
        v["moe_fit_overrides"] = keys;
    }
    v["moe_device_cache_mib"] = cfg.requestedMoeDeviceCacheMib.value_or(0);
    v["moe_host_cache_mib"] = cfg.requestedMoeHostCacheMib.value_or(0);
    v["threads"] = cfg.threads;
    v["batch_threads"] = cfg.batchThreads;
    v["batch"] = cfg.batch;
    v["ubatch"] = cfg.ubatch;
    v["flash_attn"] = cfg.flashAttn;
    v["load_mode"] = tuning::effectiveLoadMode(cfg).value_or(QStringLiteral("auto")).toStdString();
    v["jinja"] = has("--jinja");
    v["verbose"] = has("--verbose") || has("-v");
    v["metrics_enabled"] = cfg.metricsEnabled || has("--metrics");
    v["slots_api_enabled"] = cfg.slotsApiEnabled || has("--slots");
    v["chat_agent"] = chatAgent.toStdString();
    v["kv_unified"] = kvUnified.toStdString();
    v["backend_sampling"] = has("--backend-sampling") || has("-bs");
    v["swa_full"] = has("--swa-full");
    v["no_warmup"] = has("--no-warmup");
    v["connect"] = has("--connect");
    v["sleep_idle_seconds"] = modeledValues.sleepIdleSeconds;
    v["numa"] = (cfg.numa && !cfg.numa->isEmpty() ? *cfg.numa : QStringLiteral("off")).toStdString();
    v["rope_scaling"] = cfg.ropeScaling;
    v["rope_factor"] = cfg.ropeScaleFactor > 0 ? cfg.ropeScaleFactor : 1.0;
    v["temperature"] = sample("temperature", 0.7);
    v["top_k"] = static_cast<long long>(sample("top_k", 40));
    v["top_p"] = sample("top_p", 0.9);
    v["min_p"] = sample("min_p", 0.05);
    v["repeat_penalty"] = sample("repeat_penalty", 1.05);
    v["presence_penalty"] = sample("presence_penalty", 0.0);
    v["reasoning"] = reasoning.reasoning.toStdString();
    v["reasoning_format"] = modeledValues.reasoningFormat.toStdString();
    v["think_budget"] = reasoning.budget;
    v["think_budget_min"] = budget.budgetMin;
    v["think_budget_message"] = budget.message.toStdString();
    v["reasoning_preserve"] = has("--reasoning-preserve");
    v["parallel_enabled"] = cfg.nParallelForced;
    v["parallel_count"] = cfg.nParallel;
    v["draft_n_max"] = cfg.draftNMax;
    v["spec_draft_sampling"] = modeledValues.specDraftSampling.toStdString();
    v["spec_draft_n_ubatch"] = modeledValues.specDraftNUbatch;
    v["extras"] = tuning::formatExtraCliFlags(freeFlags).toStdString();
    // Native-only values exist only in profiles of the advanced optimization.
    if (cfg.draftPMin)
        v["draft_p_min"] = *cfg.draftPMin;
    if (cfg.speculationDisabled)
        v["speculation_disabled"] = true;
    if (!cfg.processPriority.isEmpty())
        v["process_priority"] = cfg.processPriority.toStdString();
    return v;
}

// _control_resolve_entry: explicit ID, else the API-managed model, else the selection.
std::pair<QString, std::optional<gguf::ModelEntry>> MainWindow::controlResolveEntry(const QString &modelId) const
{
    QString targetId = modelId.trimmed();
    if (targetId.isEmpty()) {
        if (m_controlApiRecord && !m_controlApiRecord->controlModelId.isEmpty())
            targetId = m_controlApiRecord->controlModelId;
        else if (m_currentEntry)
            return {m_controlModelPaths.key(m_currentEntry->path), m_currentEntry};
    }
    if (targetId.isEmpty())
        return {QString(), std::nullopt};
    const QString path = m_controlModelPaths.value(targetId);
    if (!path.isEmpty())
        for (const auto &e : m_allEntries)
            if (e.path == path)
                return {targetId, e};
    return {targetId, std::nullopt};
}

// _control_drafter_key_for_entry
QString MainWindow::controlDrafterKeyForEntry(const gguf::ModelEntry &entry) const
{
    if (m_currentEntry && m_currentEntry->path == entry.path)
        return currentDrafterProfileKey();
    const auto remembered = settings::getDraftSelection(entry.name);
    if (remembered && *remembered == settings::kDraftNoneSentinel)
        return settings::kNoDrafterKey;
    if (remembered && *remembered == settings::kDraftEmbeddedSentinel)
        return settings::kEmbeddedDrafterKey;
    if (remembered && !remembered->isEmpty())
        return drafterProfileKey(remembered);
    if (entry.draft)
        return drafterProfileKey(entry.draft);
    if (entry.hasEmbeddedMtp())
        return settings::kEmbeddedDrafterKey;
    return settings::kNoDrafterKey;
}

// _control_build_settings_response
Json MainWindow::controlBuildSettingsResponse(const QString &modelId, const gguf::ModelEntry &entryIn,
                                              const QString &performanceTarget, const QString &profileSlot,
                                              const QString &runtimeIdIn)
{
    // 5.8.0: a settings read/reset may name the runtime it is computed for.
    if (!runtimeIdIn.isEmpty()) {
        const QString root = m_controlRuntimePaths.value(runtimeIdIn);
        if (root.isEmpty() || !selectControlRuntime(root))
            throw ControlApiError(QStringLiteral("Unknown or unavailable runtime_id: '%1'.").arg(runtimeIdIn), 409,
                                  QStringLiteral("runtime_unavailable"), true);
    }
    gguf::ModelEntry entry = entryIn;
    applySavedEngram(entry);
    applySavedLoras(entry);
    const profiles::ModelProfile profile = profileFor(entry);
    const QString backend = currentPerformanceBackend();
    const QStringList targets = tuning::listTargetNames();
    QString targetName = performanceTarget;
    if (targetName.isEmpty())
        targetName = settings::getModelPerformanceTarget(entry.path, backend).value_or(QString());
    if (targetName.isEmpty() || !targets.contains(targetName))
        targetName = currentPerformanceTargetName();
    const QString drafterKey = controlDrafterKeyForEntry(entry);
    QString slot = profileSlot;
    if (slot.isEmpty())
        slot = settings::getSelectedSettingProfile(entry.name, entry.path, targetName, drafterKey, backend);
    if (slot.isEmpty())
        slot = settings::kProfileAuto;
    const auto savedSnap = settings::getSettingProfileSnapshot(entry.name, entry.path, targetName, slot, drafterKey);

    QString mode = QStringLiteral("auto");
    Json pins = Json::object();
    const auto base = buildAutoConfig(entry, profile, Json::object(), targetName);
    if (!base)
        throw ControlApiError(m_configError.isEmpty() ? QStringLiteral("Could not compute config for %1.").arg(entry.name)
                                                      : m_configError,
                              409, QStringLiteral("config_failed"), true);
    tuning::TunedConfig eff = *base;
    if (savedSnap && savedSnap->is_object() && savedSnap->contains("values") && py::truthy((*savedSnap)["values"])
        && measuredSnapshotMatchesEnvironment(*savedSnap, *base)) {
        const Json &vals = (*savedSnap)["values"];
        mode = savedSnap->contains("mode") && (*savedSnap)["mode"] == "manual" ? QStringLiteral("manual")
                                                                               : QStringLiteral("auto");
        pins = tuning::expertCascadingPins(*savedSnap);
        if (mode == QLatin1String("manual")) {
            eff = tuning::expertCfgFromValues(*base, vals);
        } else {
            const auto cascaded = buildAutoConfig(entry, profile, pins, targetName);
            eff = cascaded ? *cascaded : *base;
            tuning::replayExpertSnapshot(eff, *savedSnap);
        }
    }

    const Json persisted = settings::getModelOverrides(entry.name);
    auto persistedBool = [&](const char *key, bool fallback) {
        return persisted.is_object() && persisted.contains(key) ? py::truthy(persisted[key]) : fallback;
    };
    const bool thinking = persistedBool("thinking", entry.supportsThinking());
    const bool ngram = persistedBool("ngram", true);
    const bool promptCache = persistedBool("prompt_cache", true);
    const int promptCacheMib = settings::getPromptCacheRamMib();
    Json launchOptions = Json::object();
    launchOptions["thinking"] = thinking;
    launchOptions["ngram"] = ngram;
    launchOptions["prompt_cache"] = promptCache;
    launchOptions["prompt_cache_ram_mib"] = promptCacheMib;
    launchOptions["mmproj_cpu"] = persistedBool("mmproj_cpu", false);
    launchOptions["lora_adapters"] = gguf::loraSelectionJson(entry);
    launchOptions["lora_init_without_apply"] = entry.loraInitWithoutApply;

    const QString binary = activeLlamaBinary().value_or(QString());
    const llama::OverrideCapabilities caps = llama::detectOverrideCapabilities(binary);
    const llama::MoeCacheCapabilities moeCaps =
        binary.isEmpty() ? llama::MoeCacheCapabilities{} : llama::detectMoeCacheCapabilities(binary);
    const llama::KvCacheCapabilities kvCaps =
        binary.isEmpty() ? llama::KvCacheCapabilities{} : llama::detectKvCacheCapabilities(binary);
    const tuning::ExpertOverrideInfo expInfo = tuning::modelExpertOverrideInfo(entry);
    const tuning::IndexerTopKInfo idxInfo = tuning::modelIndexerTopKInfo(entry);
    // 5.8.0: split per-slot KV pools let -c grow with the slot count.
    const long long effSlots = eff.nParallel <= 1 || eff.kvUnifiedEffective ? 1 : eff.nParallel;
    const long long baseCtxMax = std::max({profile.maxContext, entry.nativeContext(), 8192LL});
    const long long ctxMax = std::max({std::min(4194304LL, baseCtxMax * effSlots), eff.ctx, 8192LL});

    Json commandPreview = Json::array();
    try {
        tuning::BuildCommandOptions o;
        o.serverBinary = binary.isEmpty() ? QStringLiteral("llama-server") : binary;
        o.useThinking = thinking;
        o.enableNgram = ngram;
        o.enablePromptCache = promptCache;
        o.promptCacheRamMib = promptCacheMib;
        for (const QString &arg : control::redactedCommandList(tuning::buildCommand(entry, eff, profile, o)))
            commandPreview.push_back(arg.toStdString());
    } catch (const std::exception &) {
        commandPreview = Json::array();
    }

    Json capabilities = Json::object();
    capabilities["ctx"] = Json{{"min", 1024}, {"max", ctxMax}, {"native", entry.nativeContext()}, {"step", 1024}};
    capabilities["expert_used_count"] = expInfo.toJson();
    capabilities["indexer_top_k"] = idxInfo.toJson();
    capabilities["yarn_attn_factor"] = Json{{"min", 0.1},
                                            {"max", 10.0},
                                            {"default", -1.0},
                                            {"auto_value", -1.0},
                                            {"supported", !caps.known || caps.yarnAttnFactor}};
    capabilities["think_budget"] = Json{{"min", -1},
                                        {"max", std::max(1048576LL, ctxMax)},
                                        {"unlimited_value", -1},
                                        {"disable_value", 0},
                                        {"supported", !caps.known || caps.reasoningBudget}};
    const bool supMin = caps.known && caps.reasoningBudgetMin;
    capabilities["think_budget_min"] =
        Json{{"min", -1},
             {"max", std::max(1048576LL, ctxMax)},
             {"supported", supMin},
             {"reason", supMin ? "" : "Not supported by mainline llama.cpp (requires a fork advertising "
                                      "--reasoning-budget-min)."}};
    capabilities["think_budget_message"] = Json{{"supported", !caps.known || caps.reasoningBudgetMessage}};
    capabilities["supports_thinking"] = entry.supportsThinking();
    Json efforts = Json::array();
    for (const QString &e : reasoningEfforts())
        efforts.push_back(e.toStdString());
    capabilities["reasoning_efforts"] = efforts;
    Json kvOptions = Json::array();
    for (const QString &k : expertKvQuantOptions())
        kvOptions.push_back(k.toStdString());
    capabilities["kv_quant_options"] = kvOptions;
    Json modes = Json::array();
    QStringList sortedModes = loadModes();
    sortedModes.sort();
    for (const QString &m : sortedModes)
        modes.push_back(m.toStdString());
    capabilities["load_modes"] = modes;
    capabilities["moe_cache_gpu_supported"] = !caps.known || moeCaps.deviceCache;
    capabilities["moe_cache_host_supported"] = caps.known && moeCaps.hostCache;
    capabilities["moe_cache_fit_supported"] = caps.known && moeCaps.cacheFit;
    capabilities["q2_kv_supported"] = kvCaps.known && (kvCaps.supports(QStringLiteral("q2_1"))
                                                       || kvCaps.supports(QStringLiteral("q2_0")));
    Json availableLoras = Json::array();
    for (const QString &lora : entry.loraCandidates)
        availableLoras.push_back(gguf::loraMetadataSummary(lora));
    capabilities["available_loras"] = availableLoras;

    const QString runtimeId = currentControlRuntimeId();
    Json out = Json::object();
    out["model_id"] = modelId.toStdString();
    out["model_name"] = entry.name.toStdString();
    out["architecture"] = entry.architecture().isEmpty() ? Json(nullptr) : Json(entry.architecture().toStdString());
    out["profile"] = profile.displayName.toStdString();
    out["runtime_id"] = runtimeId.isEmpty() ? Json(nullptr) : Json(runtimeId.toStdString());
    out["performance_target"] = targetName.toStdString();
    out["profile_slot"] = slot.toStdString();
    out["mode"] = mode.toStdString();
    out["pins"] = pins;
    out["values"] = expertValuesFromCfg(eff);
    out["launch_options"] = launchOptions;
    out["memory"] = tuning::memoryBreakdown(eff, m_system ? &*m_system : nullptr);
    out["capabilities"] = capabilities;
    out["command_preview"] = commandPreview;
    return out;
}

// _control_apply_settings_patch
Json MainWindow::controlApplySettingsPatch(const QString &modelId, const gguf::ModelEntry &entry, const Json &rawPatch)
{
    const Json patch = rawPatch.is_object() ? rawPatch : Json::object();
    const QString reqRuntime = optString(patch, "runtime_id");
    if (!reqRuntime.isEmpty()) {
        const QString root = m_controlRuntimePaths.value(reqRuntime);
        if (root.isEmpty() || !selectControlRuntime(root))
            throw ControlApiError(QStringLiteral("Unknown or unavailable runtime_id: '%1'.").arg(reqRuntime), 409,
                                  QStringLiteral("runtime_unavailable"), true);
    }
    const QString backend = currentPerformanceBackend();
    const QStringList targets = tuning::listTargetNames();
    QString targetName;
    if (patch.contains("performance_target") && !patch["performance_target"].is_null()) {
        const Json &req = patch["performance_target"];
        const QString name = req.is_string() ? QString::fromStdString(req.get<std::string>()) : QString();
        if (!req.is_string() || !targets.contains(name))
            invalid(QStringLiteral("performance_target must be one of %1.").arg(pyListRepr(targets)));
        settings::setModelPerformanceTarget(entry.path, name, backend);
        targetName = name;
    } else {
        targetName = settings::getModelPerformanceTarget(entry.path, backend).value_or(QString());
        if (targetName.isEmpty() || !targets.contains(targetName))
            targetName = currentPerformanceTargetName();
    }

    const bool hasMode = patch.contains("mode") && !patch["mode"].is_null();
    if (hasMode && patch["mode"] != "auto" && patch["mode"] != "manual")
        invalid(QStringLiteral("mode must be 'auto' or 'manual'."));
    const Json nestedVals = patch.contains("values") ? patch["values"] : Json();
    if (!nestedVals.is_null() && !nestedVals.is_object())
        invalid(QStringLiteral("values must be a JSON object."));
    const Json nestedLaunch = patch.contains("launch_options") ? patch["launch_options"] : Json();
    if (!nestedLaunch.is_null() && !nestedLaunch.is_object())
        invalid(QStringLiteral("launch_options must be a JSON object."));

    const Json current = controlBuildSettingsResponse(modelId, entry, targetName, optString(patch, "profile_slot"));
    Json values = current["values"];
    Json pins = current["pins"].is_object() ? current["pins"] : Json::object();
    const QString mode = hasMode ? QString::fromStdString(patch["mode"].get<std::string>())
                                 : QString::fromStdString(current["mode"].get<std::string>());
    const QString binary = activeLlamaBinary().value_or(QString());
    const llama::OverrideCapabilities caps = llama::detectOverrideCapabilities(binary);
    const tuning::ExpertOverrideInfo expInfo = tuning::modelExpertOverrideInfo(entry);
    const tuning::IndexerTopKInfo idxInfo = tuning::modelIndexerTopKInfo(entry);

    static const QSet<QString> metaKeys{
        QStringLiteral("model_id"),     QStringLiteral("model"),          QStringLiteral("runtime_id"),
        QStringLiteral("runtime"),      QStringLiteral("performance_target"), QStringLiteral("profile_slot"),
        QStringLiteral("mode"),         QStringLiteral("values"),         QStringLiteral("launch_options"),
        QStringLiteral("reset"),        QStringLiteral("restart"),        QStringLiteral("apply_if_active"),
        QStringLiteral("timeout_s")};
    static const QSet<QString> launchKeys{QStringLiteral("thinking"), QStringLiteral("ngram"), QStringLiteral("prompt_cache"),
                                          QStringLiteral("prompt_cache_ram_mib"), QStringLiteral("mmproj_cpu"),
                                          QStringLiteral("lora_adapters"), QStringLiteral("lora_init_without_apply")};
    // Canonical aliases accepted from API callers.
    static const QHash<QString, QString> aliases{
        {QStringLiteral("ctx_size"), QStringLiteral("ctx")},
        {QStringLiteral("kv_type_k"), QStringLiteral("cache_k")},
        {QStringLiteral("kv_type_v"), QStringLiteral("cache_v")},
        {QStringLiteral("gpu_layers"), QStringLiteral("ngl")},
        {QStringLiteral("reasoning_effort"), QStringLiteral("reasoning")},
        {QStringLiteral("reasoning_budget"), QStringLiteral("think_budget")},
        {QStringLiteral("reasoning_budget_message"), QStringLiteral("think_budget_message")},
        {QStringLiteral("reasoning_budget_min"), QStringLiteral("think_budget_min")},
        {QStringLiteral("parallel"), QStringLiteral("parallel_count")},
        {QStringLiteral("rope_scale_factor"), QStringLiteral("rope_factor")},
        {QStringLiteral("flash_attention"), QStringLiteral("flash_attn")}};

    // Insertion-ordered like the Python dicts; a later duplicate replaces the value in place.
    QList<QPair<QString, Json>> updates;
    QList<QPair<QString, Json>> launchUpdates;
    auto put = [](QList<QPair<QString, Json>> &list, const QString &key, const Json &value) {
        for (auto &kv : list)
            if (kv.first == key) {
                kv.second = value;
                return;
            }
        list.append({key, value});
    };
    for (auto it = patch.begin(); it != patch.end(); ++it) {
        const QString k = QString::fromStdString(it.key());
        if (metaKeys.contains(k))
            continue;
        put(launchKeys.contains(k) ? launchUpdates : updates, k, it.value());
    }
    if (nestedVals.is_object())
        for (auto it = nestedVals.begin(); it != nestedVals.end(); ++it)
            put(updates, QString::fromStdString(it.key()), it.value());
    if (nestedLaunch.is_object())
        for (auto it = nestedLaunch.begin(); it != nestedLaunch.end(); ++it)
            put(launchUpdates, QString::fromStdString(it.key()), it.value());
    QList<QPair<QString, Json>> normalized;
    for (const auto &kv : updates)
        put(normalized, aliases.value(kv.first, kv.first), kv.second);

    QStringList unknown;
    for (const auto &kv : normalized)
        if (!values.contains(kv.first.toStdString()) && kv.first != QLatin1String("think_budget_min_supported")
            && kv.first != QLatin1String("moe_fit_overrides"))
            unknown << kv.first;
    if (!unknown.isEmpty()) {
        unknown.sort();
        invalid(QStringLiteral("Unknown setting key(s): %1.").arg(unknown.join(QStringLiteral(", "))));
    }

    QStringList validKv = expertKvQuantOptions();
    for (const QString &extra : {QStringLiteral("f32"), QStringLiteral("fp32"), QStringLiteral("q8_1")})
        if (!validKv.contains(extra))
            validKv << extra;
    static const QHash<QString, QPair<long long, long long>> intBounds{
        {QStringLiteral("ctx"), {1024, 4194304}},
        {QStringLiteral("ngl"), {0, 999}},
        {QStringLiteral("n_cpu_moe"), {0, 999}},
        {QStringLiteral("moe_device_cache_mib"), {0, 1048576}},
        {QStringLiteral("moe_host_cache_mib"), {0, 2097152}},
        {QStringLiteral("threads"), {1, 256}},
        {QStringLiteral("batch_threads"), {1, 256}},
        {QStringLiteral("batch"), {1, 16384}},
        {QStringLiteral("ubatch"), {1, 16384}},
        {QStringLiteral("top_k"), {0, 1000}},
        {QStringLiteral("sleep_idle_seconds"), {-1, 86400}},
        {QStringLiteral("think_budget"), {-1, 4194304}},
        {QStringLiteral("parallel_count"), {1, 32}},
        {QStringLiteral("draft_n_max"), {0, 64}},
        {QStringLiteral("spec_draft_n_ubatch"), {0, 16384}}};
    static const QHash<QString, QPair<double, double>> floatBounds{
        {QStringLiteral("rope_factor"), {1.0, 32.0}},   {QStringLiteral("temperature"), {0.0, 5.0}},
        {QStringLiteral("top_p"), {0.0, 1.0}},          {QStringLiteral("min_p"), {0.0, 1.0}},
        {QStringLiteral("repeat_penalty"), {0.5, 2.5}}, {QStringLiteral("presence_penalty"), {-2.0, 2.0}}};
    static const QSet<QString> boolKeys{
        QStringLiteral("flash_attn"),       QStringLiteral("jinja"),          QStringLiteral("verbose"),
        QStringLiteral("metrics_enabled"),  QStringLiteral("slots_api_enabled"), QStringLiteral("backend_sampling"),
        QStringLiteral("swa_full"),         QStringLiteral("no_warmup"),      QStringLiteral("connect"),
        QStringLiteral("rope_scaling"),     QStringLiteral("reasoning_preserve"), QStringLiteral("parallel_enabled")};

    for (const auto &[k, raw] : normalized) {
        const std::string key = k.toStdString();
        const bool zero = raw.is_number() && raw.get<double>() == 0.0;
        if (k == QLatin1String("expert_used_count")) {
            if (raw.is_null() || zero) {
                values[key] = 0;
                pins.erase("force_expert_used_count");
            } else {
                if (!expInfo.overridable)
                    unsupported(expInfo.reason.isEmpty()
                                    ? QStringLiteral("expert_used_count override is not supported for this model.")
                                    : expInfo.reason);
                const long long iv = reqInt(k, raw, expInfo.min, expInfo.max);
                values[key] = iv;
                pins["force_expert_used_count"] = iv;
            }
        } else if (k == QLatin1String("indexer_top_k")) {
            if (raw.is_null() || zero) {
                values[key] = 0;
                pins.erase("force_indexer_top_k");
            } else {
                if (!idxInfo.supported)
                    unsupported(QStringLiteral("indexer_top_k override is not supported: this model has no "
                                               "sparse-attention indexer."));
                const long long iv = reqInt(k, raw, 1, 4194304);
                const long long aligned = tuning::alignIndexerTopK(iv, idxInfo.kpool, idxInfo.min);
                values[key] = aligned;
                pins["force_indexer_top_k"] = aligned;
            }
        } else if (k == QLatin1String("yarn_attn_factor")) {
            if (raw.is_null()) {
                values[key] = -1.0;
                pins.erase("force_yarn_attn_factor");
            } else {
                const double norm = tuning::normalizeYarnAttnFactor(reqFloat(k, raw, -1.0, 10.0));
                values[key] = norm;
                if (norm > 0.0)
                    pins["force_yarn_attn_factor"] = norm;
                else
                    pins.erase("force_yarn_attn_factor");
            }
        } else if (k == QLatin1String("think_budget_min")) {
            if (raw.is_null() || (raw.is_number() && raw.get<double>() == -1.0)) {
                values[key] = -1;
            } else {
                if (!(caps.known && caps.reasoningBudgetMin))
                    unsupported(QStringLiteral("think_budget_min (--reasoning-budget-min) is not supported by the active "
                                               "llama-server binary."));
                values[key] = reqInt(k, raw, 0, 4194304);
                values["think_budget_min_supported"] = true;
            }
        } else if (k == QLatin1String("think_budget_message") || k == QLatin1String("extras")) {
            if (raw.is_null())
                values[key] = "";
            else if (raw.is_string())
                values[key] = QString::fromStdString(raw.get<std::string>()).trimmed().toStdString();
            else
                invalid(QStringLiteral("%1 must be a string.").arg(k));
        } else if (k == QLatin1String("cache_k") || k == QLatin1String("cache_v")) {
            const QString sv = reqChoice(k, raw, validKv);
            values[key] = sv.toStdString();
            pins[k == QLatin1String("cache_k") ? "force_cache_k" : "force_cache_v"] = sv.toStdString();
        } else if (k == QLatin1String("reasoning")) {
            values[key] = reqChoice(k, raw, reasoningEfforts()).toStdString();
        } else if (k == QLatin1String("reasoning_format")) {
            values[key] = reqChoice(k, raw,
                                    {QStringLiteral("auto"), QStringLiteral("none"), QStringLiteral("deepseek"),
                                     QStringLiteral("deepseek-legacy")})
                              .toStdString();
        } else if (k == QLatin1String("load_mode")) {
            values[key] = reqChoice(k, raw, loadModes()).toStdString();
        } else if (k == QLatin1String("numa")) {
            values[key] = reqChoice(k, raw, expertNumaOptions(), false).toStdString();
        } else if (k == QLatin1String("chat_agent")) {
            values[key] = reqChoice(k, raw, {QStringLiteral("off"), QStringLiteral("ui-agent"), QStringLiteral("agent")})
                              .toStdString();
        } else if (k == QLatin1String("kv_unified")) {
            const QString sv = reqChoice(k, raw, {QStringLiteral("auto"), QStringLiteral("on"), QStringLiteral("off")});
            values[key] = sv.toStdString();
            pins["kv_unified"] = sv.toStdString();
        } else if (k == QLatin1String("spec_draft_sampling")) {
            values[key] = reqChoice(k, raw,
                                    {QStringLiteral("auto"), QStringLiteral("greedy"), QStringLiteral("probabilistic")})
                              .toStdString();
        } else if (k == QLatin1String("moe_cache_mode")) {
            // Native MoE cache section; "native" = llama.cpp's --moe-cache-fit.
            const QString sv = reqChoice(k, raw, {QStringLiteral("auto"), QStringLiteral("manual"), QStringLiteral("off"),
                                                  QString::fromLatin1(tuning::kMoeModeNative)});
            values[key] = sv.toStdString();
            if (sv == QLatin1String("auto"))
                pins.erase(key);
            else
                pins[key] = sv.toStdString();
        } else if (k == QLatin1String("moe_fit_overrides")) {
            // Arguments that stay as set while llama.cpp picks the others.
            QStringList keys;
            if (raw.is_array())
                for (const auto &e : raw)
                    keys << (e.is_string() ? QString::fromStdString(e.get<std::string>()) : QString());
            const QStringList known = tuning::normalizeMoeFitOverrides(keys);
            if (!raw.is_array() || std::any_of(keys.begin(), keys.end(), [&](const QString &e) { return !known.contains(e); }))
                invalid(QStringLiteral("'%1' must be a list of: %2.")
                            .arg(k, tuning::moeFitManagedKeys().join(QStringLiteral(", "))));
            Json list = Json::array();
            for (const QString &e : known)
                list.push_back(e.toStdString());
            values[key] = list;
        } else if (intBounds.contains(k)) {
            const auto [lo, hi] = intBounds.value(k);
            const long long iv = reqInt(k, raw, lo, hi);
            values[key] = iv;
            if (k == QLatin1String("ctx")) {
                pins["user_ctx"] = iv;
            } else if (k == QLatin1String("ngl")) {
                pins["force_ngl"] = iv;
            } else if (k == QLatin1String("n_cpu_moe")) {
                if (iv > 0)
                    pins["force_n_cpu_moe"] = iv;
                else
                    pins.erase("force_n_cpu_moe");
            } else if (k == QLatin1String("draft_n_max")) {
                if (iv > 0)
                    pins["force_draft_n_max"] = iv;
                else
                    pins.erase("force_draft_n_max");
            } else if (k == QLatin1String("parallel_count")) {
                values["parallel_enabled"] = true;
                pins["force_n_parallel"] = iv;
            }
        } else if (floatBounds.contains(k)) {
            const auto [lo, hi] = floatBounds.value(k);
            values[key] = reqFloat(k, raw, lo, hi);
        } else if (boolKeys.contains(k)) {
            const bool bv = reqBool(k, raw);
            values[key] = bv;
            if (k == QLatin1String("flash_attn")) {
                pins["force_flash_attn"] = bv;
            } else if (k == QLatin1String("rope_scaling")) {
                pins["force_rope_scale"] = bv;
            } else if (k == QLatin1String("parallel_enabled")) {
                if (bv)
                    pins["force_n_parallel"] =
                        std::max<long long>(1, py::toInt(values.value("parallel_count", Json(1))).value_or(1));
                else
                    pins.erase("force_n_parallel");
            }
        } else if (k == QLatin1String("think_budget_min_supported")) {
            values[key] = caps.known && caps.reasoningBudgetMin;
        }
    }

    // Launch-level toggles: validate everything first, then persist.
    Json loraSelection = settings::getLoraSelection(entry.name);
    bool loraChanged = false;
    for (const auto &[lk, lv] : launchUpdates) {
        if (lk == QLatin1String("prompt_cache_ram_mib")) {
            reqInt(lk, lv, -1, 65536);
        } else if (lk == QLatin1String("lora_adapters")) {
            loraSelection["adapters"] = parseLoraAdapters(lv, entry.folderLoras);
            loraChanged = true;
        } else if (lk == QLatin1String("lora_init_without_apply")) {
            loraSelection["init_without_apply"] = reqBool(lk, lv);
            loraChanged = true;
        } else {
            reqBool(lk, lv);
        }
    }
    if (loraChanged)
        settings::setLoraSelection(entry.name, loraSelection["adapters"], loraSelection["init_without_apply"].get<bool>());
    for (const auto &[lk, lv] : launchUpdates) {
        if (lk == QLatin1String("lora_adapters") || lk == QLatin1String("lora_init_without_apply"))
            continue;
        if (lk == QLatin1String("prompt_cache_ram_mib")) {
            const long long iv = lv.get<long long>();
            settings::setPromptCacheRamMib(iv);
            if (m_spPromptCacheMib) {
                const QSignalBlocker block(m_spPromptCacheMib);
                m_spPromptCacheMib->setValue(int(iv));
            }
        } else {
            const bool bv = lv.get<bool>();
            settings::setModelOverride(entry.name, lk, bv);
            m_optionOverrides[entry.name][lk] = bv;
        }
    }

    const QString drafterKey = controlDrafterKeyForEntry(entry);
    QString curSlot = optString(patch, "profile_slot");
    if (curSlot.isEmpty())
        curSlot = QString::fromStdString(current["profile_slot"].get<std::string>());
    if (curSlot.isEmpty())
        curSlot = settings::kProfileAuto;
    if (!normalized.isEmpty() || hasMode) {
        const QStringList customSlots = settings::customProfileSlots();
        if (!customSlots.contains(curSlot)) {
            // The first free Custom slot, else the first one.
            curSlot = customSlots.value(0);
            for (const QString &cand : customSlots)
                if (!settings::hasSettingProfileSnapshot(entry.name, entry.path, targetName, cand, drafterKey)) {
                    curSlot = cand;
                    break;
                }
        }
        Json cleanPins = Json::object();
        for (auto it = pins.begin(); it != pins.end(); ++it)
            if (!it.value().is_null())
                cleanPins[it.key()] = it.value();
        Json snapshot = Json::object();
        snapshot["mode"] = mode.toStdString();
        snapshot["pins"] = cleanPins;
        snapshot["values"] = values;
        snapshot["source"] = "control-api";
        snapshot["saved_at"] = QDateTime::currentDateTime().toString(Qt::ISODate).toStdString();
        if (!settings::setSettingProfileSnapshot(entry.name, entry.path, targetName, curSlot, snapshot, drafterKey, true,
                                                 backend))
            throw ControlApiError(QStringLiteral("Could not persist settings snapshot."), 500,
                                  QStringLiteral("persist_failed"), true);
    }

    // Keep the open window in step with what the API just stored.
    if (m_currentEntry && m_currentEntry->path == entry.path) {
        updateCheckboxes(*m_currentEntry);
        applySavedLoras(*m_currentEntry);
        m_lblLora->setText(gguf::loraSummaryText(*m_currentEntry));
        refreshSettingProfileSelector();
        updateConfigText(*m_currentEntry, profileFor(*m_currentEntry));
    }
    return controlBuildSettingsResponse(modelId, entry, targetName, curSlot);
}

// _control_reset_settings_for_entry
Json MainWindow::controlResetSettingsForEntry(const QString &modelId, const gguf::ModelEntry &entry, const Json &rawPatch)
{
    const QString backend = currentPerformanceBackend();
    const QStringList targets = tuning::listTargetNames();
    QString targetName = optString(rawPatch, "performance_target");
    if (targetName.isEmpty())
        targetName = settings::getModelPerformanceTarget(entry.path, backend).value_or(QString());
    if (targetName.isEmpty() || !targets.contains(targetName))
        targetName = currentPerformanceTargetName();
    const QString drafterKey = controlDrafterKeyForEntry(entry);
    QString slot = optString(rawPatch, "profile_slot");
    if (slot.isEmpty())
        slot = settings::getSelectedSettingProfile(entry.name, entry.path, targetName, drafterKey, backend);
    if (slot.isEmpty())
        slot = settings::kProfileAuto;
    if (settings::customProfileSlots().contains(slot))
        settings::clearCustomSettingProfile(entry.name, entry.path, targetName, slot, drafterKey, backend);
    settings::setSelectedSettingProfile(entry.name, entry.path, targetName, settings::kProfileAuto, drafterKey, backend);
    if (m_currentEntry && m_currentEntry->path == entry.path) {
        refreshSettingProfileSelector();
        updateConfigText(*m_currentEntry, profileFor(*m_currentEntry));
    }
    return controlBuildSettingsResponse(modelId, entry, targetName, settings::kProfileAuto,
                                        optString(rawPatch, "runtime_id"));
}

// The settings branch of _handle_control_request.
void MainWindow::handleControlSettingsRequest(const std::shared_ptr<control::ControlRequest> &request)
{
    if (!m_system) {
        request->fail(QStringLiteral("Hardware detection is still running; retry in a moment."), 503,
                      QStringLiteral("hardware_pending"), true);
        return;
    }
    const auto [resolvedId, entry] = controlResolveEntry(request->modelId);
    if (!entry) {
        if (request->modelId.isEmpty())
            request->fail(QStringLiteral("No active or selected model; specify model_id."), 400,
                          QStringLiteral("invalid_request"), true);
        else
            request->fail(QStringLiteral("The model '%1' is not available.").arg(request->modelId), 404,
                          QStringLiteral("model_not_found"), true);
        return;
    }
    try {
        Json res;
        if (request->action == QLatin1String("get_settings"))
            res = controlBuildSettingsResponse(resolvedId, *entry, optString(request->payload, "performance_target"),
                                               optString(request->payload, "profile_slot"),
                                               optString(request->payload, "runtime_id"));
        else if (request->action == QLatin1String("update_settings"))
            res = controlApplySettingsPatch(resolvedId, *entry, request->payload);
        else
            res = controlResetSettingsForEntry(resolvedId, *entry, request->payload);
        request->complete(res);
    } catch (const ControlApiError &exc) {
        request->fail(QString::fromStdString(exc.what()), exc.status, exc.code, true);
    } catch (const std::exception &exc) {
        request->fail(QStringLiteral("Settings operation failed: %1").arg(QString::fromStdString(exc.what())), 500,
                      QStringLiteral("internal_error"), true);
    }
}

} // namespace autotuner::gui
