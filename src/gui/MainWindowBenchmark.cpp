// MainWindow performance-test workflow (qt_launcher.py):
// _set_benchmark_controls_locked, _performance_runtime_options,
// _is_benchmarkable_entry, _benchmark_model_options, _benchmark_option_variants,
// _resolve_selected_benchmark_runtime, _benchmark_compute_config,
// _benchmark_config_for_target, _completed_benchmark_matches,
// _shortlist_for_full_benchmark, _update_benchmark_button,
// _start_performance_tuning, the cancel/stop requests, the worker
// (_PerformanceTuneWorker), _save_performance_job_outcome (the durable
// checkpoint, run on the worker thread), the finished / failed / cancelled
// handlers and _measured_snapshot_matches_environment.

#include "gui/MainWindow.h"

#include "core/AppPaths.h"
#include "gguf/MetadataCache.h"
#include "gguf/ModelScanner.h"
#include "gui/BenchmarkPlan.h"
#include "gui/ExpertPanel.h"
#include "gui/GuiCommon.h"
#include "gui/PerformanceAnalysisDialog.h"
#include "gui/PerformanceDialogs.h"
#include "hardware/HostProbes.h"
#include "launcher/BinaryResolver.h"
#include "ocr/OcrModels.h"
#include "report/PerformanceReport.h"
#include "tuning/CommandAdapt.h"
#include "tuning/ComputeConfig.h"
#include "tuning/ExpertValues.h"
#include "tuning/PerformanceTarget.h"
#include "tuning/Placement.h" // pyFixed
#include "tuning/Preflight.h"

#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QDir>
#include <QElapsedTimer>
#include <QFileInfo>
#include <QLineEdit>
#include <QListWidget>
#include <QMessageBox>
#include <QPushButton>
#include <QSpinBox>
#include <QStatusBar>
#include <QThread>
#include <QTreeWidget>

#include <utility>

#include <nlohmann/json.hpp>

namespace autotuner::gui {

using tuning::bench::BenchmarkCandidate;
using tuning::bench::BenchmarkFailure;
using tuning::bench::BenchmarkResult;
using tuning::bench::BenchmarkSuiteJob;
using tuning::bench::BenchmarkSuiteJobResult;
using tuning::bench::BenchmarkSuiteResult;
using tuning::bench::BenchmarkSuiteRunner;

namespace {

QString thousands(long long value)
{
    // Python f"{n:,}"
    QString digits = QString::number(std::llabs(value));
    for (qsizetype i = digits.size() - 3; i > 0; i -= 3)
        digits.insert(i, QLatin1Char(','));
    return value < 0 ? QLatin1Char('-') + digits : digits;
}

QString signedFixed(double value, int digits)
{
    // Python f"{x:+.1f}"
    const QString s = tuning::pyFixed(value, digits);
    return s.startsWith(QLatin1Char('-')) ? s : QLatin1Char('+') + s;
}

QString metaStr(const Json &meta, const char *key, const QString &dflt = {})
{
    const Json *v = py::get(meta, key);
    if (v == nullptr || v->is_null())
        return dflt;
    return QString::fromStdString(py::str(*v));
}

QString strOr(const Json &meta, const char *key, const QString &dflt = {})
{
    // str(meta.get(key, "") or dflt)
    const Json *v = py::get(meta, key);
    if (v == nullptr || !py::truthy(*v))
        return dflt;
    return QString::fromStdString(py::str(*v));
}

std::pair<qint64, long long> statOrZero(const QString &path)
{
    qint64 size = 0;
    long long mtime = 0;
    if (!gguf::statSignature(path, &size, &mtime))
        return {0, 0};
    return {size, mtime};
}

Json optInt(const std::optional<long long> &v)
{
    return v ? Json(*v) : Json(nullptr);
}

Json optStr(const std::optional<QString> &v)
{
    return v ? Json(v->toStdString()) : Json(nullptr);
}

} // namespace

// ---------------------------------------------------------------------------
// Eligibility and controls

bool MainWindow::isBenchmarkableEntry(const gguf::ModelEntry &entry, const profiles::ModelProfile &profile)
{
    const QString runner = profile.runner.isEmpty() ? QStringLiteral("llama-server") : profile.runner;
    QSet<QString> extra;
    for (const QString &arg : profile.extraArgs)
        extra.insert(arg.trimmed().toLower());
    return runner == QLatin1String("llama-server") && !entry.isDiffusion() && !entry.isStandaloneDrafter()
           && !ocr::isOcrModel(entry) && !extra.contains(QStringLiteral("--embeddings"))
           && !extra.contains(QStringLiteral("--embedding"));
}

bool MainWindow::benchmarkRunning() const
{
    return m_benchmarkThread != nullptr;
}

void MainWindow::updateBenchmarkButton(const std::optional<profiles::ModelProfile> &profileIn)
{
    if (m_btnBenchmark == nullptr)
        return;
    bool eligible = m_currentEntry && m_system && !benchmarkRunning() && m_benchmarkLockedStates.isEmpty()
                    && m_servers.isEmpty();
    if (eligible && m_currentEntry) {
        const profiles::ModelProfile profile = profileIn ? *profileIn : profileFor(*m_currentEntry);
        eligible = isBenchmarkableEntry(*m_currentEntry, profile);
    }
    m_btnBenchmark->setEnabled(eligible);
}

void MainWindow::setBenchmarkControlsLocked(bool locked)
{
    const QList<QWidget *> controls{
        m_modelList,        m_modelTree,       m_btnListView,      m_btnTreeView,    m_btnModelsFolder,
        m_btnRefresh,       m_btnSettings,     m_forkCombo,        m_btnForkFolder,  m_perfCombo,
        m_modeCombo,        m_gpuCombo,        m_chkMmprojCpu,     m_chkNgram,       m_chkPromptCache,
        m_spPromptCacheMib, m_chkThinking,     m_cbMmproj,         m_cbDraft,        m_settingProfileCombo,
        m_btnRenameSettingProfile, m_btnExpert, m_btnDiagnose,     m_btnBenchmark,   m_btnPerformanceAnalysis, m_btnLaunch,
        m_expertPanel,      m_hostEdit,        m_portEdit,         m_portOffsetCombo,
    };
    if (locked) {
        if (!m_benchmarkLockedStates.isEmpty())
            return;
        for (QWidget *w : controls)
            if (w != nullptr)
                m_benchmarkLockedStates.insert(w, w->isEnabled());
        for (QWidget *w : controls)
            if (w != nullptr)
                w->setEnabled(false);
        return;
    }
    const auto states = m_benchmarkLockedStates;
    m_benchmarkLockedStates.clear();
    for (auto it = states.cbegin(); it != states.cend(); ++it)
        if (it.key())
            it.key()->setEnabled(it.value());
    // Do not trust a stale pre-benchmark snapshot for the primary action:
    // Launch stays disabled until the worker thread really exits.
    enableLaunchWhenIdle();
}

// ---------------------------------------------------------------------------
// Runtime options

QList<PerformanceRuntimeOption> MainWindow::performanceRuntimeOptions() const
{
    const bool windows = launcher::ResolverContext::native().windows;
    QList<std::pair<QString, QString>> candidates;
    for (int i = 0; i < m_forkCombo->count(); ++i) {
        const QVariant itemData = m_forkCombo->itemData(i);
        if (itemData.isValid() && !itemData.toString().isEmpty())
            candidates.append({m_forkCombo->itemText(i), itemData.toString()});
    }
    for (const auto &fork : m_forks)
        candidates.append(fork);
    QSet<QString> seen;
    QList<PerformanceRuntimeOption> options;
    const QString activeResolved = m_forkPath ? settings::normcase(settings::pyResolve(*m_forkPath)) : QString();
    for (const auto &[name, root] : candidates) {
        const auto binary = launcher::serverBinaryInFork(root, windows);
        if (!binary)
            continue;
        const QString binaryKey = settings::normcase(settings::pyResolve(*binary));
        const QString rootResolved = settings::pyResolve(root);
        if (seen.contains(binaryKey))
            continue;
        seen.insert(binaryKey);
        const QString rootName = QFileInfo(root).fileName();
        QString hint = launcher::forkBackend(name).value_or(launcher::forkBackend(rootName).value_or(QString()));
        if (hint.isEmpty()) {
            const QString identity = QStringLiteral("_%1_%2_").arg(name, rootName).toLower();
            for (const QString &c : {QStringLiteral("cpu"), QStringLiteral("cuda"), QStringLiteral("metal"),
                                     QStringLiteral("sycl")})
                if (identity.contains(QLatin1Char('_') + c + QLatin1Char('_'))
                    || identity.contains(QLatin1Char('-') + c + QLatin1Char('-'))) {
                    hint = c;
                    break;
                }
        }
        PerformanceRuntimeOption o;
        o.displayName = name.isEmpty() ? rootName : name;
        o.binary = *binary;
        o.root = rootResolved;
        o.backendHint = settings::normalisePerformanceBackend(hint);
        o.active = !activeResolved.isEmpty() && settings::normcase(rootResolved) == activeResolved;
        options.append(o);
    }
    if (options.isEmpty()) {
        if (const auto active = activeLlamaBinary()) {
            PerformanceRuntimeOption o;
            const QString parent = QFileInfo(*active).dir().dirName();
            o.displayName = parent.isEmpty() ? QStringLiteral("active build") : parent;
            o.binary = *active;
            o.root = m_forkPath;
            o.active = true;
            options.append(o);
        }
    }
    static const QStringList order{QStringLiteral("hip"),   QStringLiteral("vulkan"), QStringLiteral("cuda"),
                                   QStringLiteral("metal"), QStringLiteral("sycl"),   QStringLiteral("cpu")};
    std::stable_sort(options.begin(), options.end(), [](const PerformanceRuntimeOption &a, const PerformanceRuntimeOption &b) {
        const int ra = order.contains(a.backendHint) ? int(order.indexOf(a.backendHint)) : 99;
        const int rb = order.contains(b.backendHint) ? int(order.indexOf(b.backendHint)) : 99;
        if (a.active != b.active)
            return a.active; // not active sorts later
        if (ra != rb)
            return ra < rb;
        return a.displayName.toCaseFolded() < b.displayName.toCaseFolded();
    });
    return options;
}

std::pair<std::optional<QString>, QString>
MainWindow::resolveSelectedBenchmarkRuntime(const PerformanceRuntimeOption &option, const profiles::ModelProfile &profile) const
{
    const QString binary = option.binary.trimmed();
    if (binary.isEmpty() || !launcher::isRunnableBinary(binary, launcher::ResolverContext::native().windows))
        return {std::nullopt, QStringLiteral("%1: llama-server is not runnable.").arg(option.displayName)};
    if (!profile.serverBinary || profile.serverBinary->isEmpty())
        return {binary, QString()};
    const QString requiredName = QDir::fromNativeSeparators(*profile.serverBinary).section(QLatin1Char('/'), 0, 0,
                                                                                         QString::SectionSkipEmpty);
    const QString selectedName = option.root ? QFileInfo(*option.root).fileName() : option.displayName;
    if (launcher::forkFamily(requiredName) != launcher::forkFamily(selectedName))
        return {std::nullopt,
                QStringLiteral("%1: model profile requires the %2 build family.").arg(option.displayName, requiredName)};
    const QString requiredBackend = launcher::forkBackend(requiredName).value_or(QString());
    QString selectedBackend = launcher::forkBackend(selectedName).value_or(QString());
    if (selectedBackend.isEmpty())
        selectedBackend = option.backendHint;
    if (!requiredBackend.isEmpty() && !selectedBackend.isEmpty() && requiredBackend != selectedBackend)
        return {std::nullopt, QStringLiteral("%1: model profile requires %2.").arg(option.displayName, requiredBackend.toUpper())};
    return {binary, QString()};
}

// ---------------------------------------------------------------------------
// Per-model options

MainWindow::BenchmarkModelOptions MainWindow::benchmarkModelOptions(const gguf::ModelEntry &entry, bool tuneMtp,
                                                                    const std::optional<QString> &drafterSelection) const
{
    BenchmarkModelOptions o;
    o.model = entry;
    applySavedEngram(o.model);
    // Measured without adapters: their scales are only set after the start.
    o.model.loraAdapters.clear();
    o.model.loraInitWithoutApply = false;
    const Json overrides = settings::getModelOverrides(entry.name);
    auto override = [&overrides](const char *key) -> std::optional<bool> {
        const Json *v = py::get(overrides, key);
        if (v == nullptr || v->is_null())
            return std::nullopt;
        return py::truthy(*v);
    };
    const auto rememberedMmproj = settings::getMmprojSelection(entry.name);
    if ((rememberedMmproj && *rememberedMmproj == settings::kMmprojNoneSentinel)
        || (!rememberedMmproj && override("vision") == std::optional<bool>(false))) {
        o.model.mmproj.reset();
    } else if (rememberedMmproj && !rememberedMmproj->isEmpty()) {
        for (const QString &path : entry.folderMmprojs)
            if (QFileInfo(path).fileName() == *rememberedMmproj) {
                o.model.mmproj = path;
                break;
            }
    }
    const std::optional<QString> rememberedDraft = drafterSelection ? drafterSelection : settings::getDraftSelection(entry.name);
    std::optional<QString> externalPath;
    if (rememberedDraft && !rememberedDraft->isEmpty() && *rememberedDraft != settings::kDraftNoneSentinel
        && *rememberedDraft != settings::kDraftEmbeddedSentinel) {
        for (const QString &path : entry.folderDrafts)
            if (QFileInfo(path).fileName() == *rememberedDraft) {
                externalPath = path;
                break;
            }
    } else if (!rememberedDraft && entry.draft) {
        externalPath = entry.draft;
    }
    bool deliberateDraftOff = (rememberedDraft && *rememberedDraft == settings::kDraftNoneSentinel)
                              || (!rememberedDraft && override("draft") == std::optional<bool>(false));
    bool embeddedSelected = (rememberedDraft && *rememberedDraft == settings::kDraftEmbeddedSentinel)
                            || (!rememberedDraft && !externalPath && entry.hasEmbeddedMtp() && !deliberateDraftOff);
    if (tuneMtp) {
        // The explicit option includes an available MTP/drafter even when the
        // normal launch selection is "none".
        if (entry.hasEmbeddedMtp()) {
            embeddedSelected = true;
            deliberateDraftOff = false;
        } else if (!externalPath && entry.draft) {
            externalPath = entry.draft;
            deliberateDraftOff = false;
        }
    }
    if (!deliberateDraftOff && externalPath) {
        o.draftModel = makeDraftEntry(*externalPath, entry.group);
        o.enableSpeculative = o.draftModel.has_value();
    } else if (!deliberateDraftOff && embeddedSelected && entry.hasEmbeddedMtp()) {
        o.enableSpeculative = true;
    }
    const bool promptCache = override("prompt_cache").value_or(true);
    if (o.draftModel)
        o.drafterKey = drafterProfileKey(o.draftModel->path);
    else
        o.drafterKey = (o.enableSpeculative && embeddedSelected) ? settings::kEmbeddedDrafterKey : settings::kNoDrafterKey;
    o.drafterLabel = o.draftModel ? QFileInfo(o.draftModel->path).fileName()
                                  : (o.enableSpeculative ? QStringLiteral("Embedded MTP") : QStringLiteral("No drafter"));
    o.useThinking = entry.supportsThinking() && override("thinking").value_or(entry.supportsThinking());
    o.enableNgram = override("ngram").value_or(true);
    o.enablePromptCache = promptCache;
    o.promptCacheRamMib = promptCache ? settings::getPromptCacheRamMib() : 0;
    o.noMmprojOffload = o.model.mmproj.has_value() && override("mmproj_cpu").value_or(false);
    return o;
}

QList<MainWindow::BenchmarkModelOptions> MainWindow::benchmarkOptionVariants(const gguf::ModelEntry &entry, bool tuneMtp,
                                                                             bool includeExternalDrafters) const
{
    if (!tuneMtp || !includeExternalDrafters)
        return {benchmarkModelOptions(entry, tuneMtp)};
    QStringList selections;
    if (entry.hasEmbeddedMtp())
        selections << settings::kDraftEmbeddedSentinel;
    QStringList draftPaths = entry.folderDrafts;
    if (entry.draft && !draftPaths.contains(*entry.draft))
        draftPaths << *entry.draft;
    const tuning::RuntimeProbe probe = tuning::RuntimeProbe::native();
    for (const QString &path : draftPaths) {
        Json metadata = Json::object();
        try {
            metadata = probe.readMetadata(path);
        } catch (...) {
            metadata = Json::object();
        }
        if (gguf::naming::isDraftCompatible(entry.path, path, &metadata))
            selections << QFileInfo(path).fileName();
    }
    QList<BenchmarkModelOptions> variants;
    QSet<QString> seen;
    for (const QString &selection : selections) {
        BenchmarkModelOptions o = benchmarkModelOptions(entry, true, selection);
        if (!o.enableSpeculative || seen.contains(o.drafterKey))
            continue;
        seen.insert(o.drafterKey);
        variants.append(o);
    }
    if (!variants.isEmpty())
        return variants;
    return {benchmarkModelOptions(entry, tuneMtp)};
}

// ---------------------------------------------------------------------------
// Configurations

tuning::TunedConfig MainWindow::benchmarkComputeConfig(const gguf::ModelEntry &, const profiles::ModelProfile &profile,
                                                       const hardware::SystemInfo &system, const QString &performanceTarget,
                                                       const BenchmarkModelOptions &options,
                                                       const QString &runtimeBinary, const Json &overrides) const
{
    tuning::ComputeArgs a;
    a.model = options.model;
    a.system = system;
    a.profile = profile;
    if (options.enableSpeculative && options.draftModel)
        a.draftModel = options.draftModel;
    a.forceMlock = false;
    a.perfTarget = tuning::getTarget(performanceTarget);
    a.mode = currentMode();
    a.noMmprojOffload = options.noMmprojOffload;
    a.promptCacheRamMib = options.promptCacheRamMib;
    const Json gp = settings::getGpuPriorities();
    if (gp.is_object())
        for (auto it = gp.begin(); it != gp.end(); ++it)
            a.gpuPriorities.append({QString::fromStdString(it.key()), py::toInt(it.value()).value_or(1)});
    a.forceGpu = settings::getForcedGpu().value_or(QString());
    a.moeRuntime = tuning::probeMoeStreamingRuntime(runtimeBinary, a.model, a.system);
    a.runtimeBuild = tuning::recurrentReplayRuntimeBuild(runtimeBinary, a.model);
    applyForceOverrides(a, overrides);
    return tuning::computeConfig(a); // throws like Python
}

MainWindow::BenchmarkTargetConfig MainWindow::benchmarkConfigForTarget(
    const gguf::ModelEntry &entry, const profiles::ModelProfile &profile, const hardware::SystemInfo &system,
    const QString &performanceTarget, const BenchmarkModelOptions &options, long long desiredContext, bool enableYarn,
    bool realValidation, const QString &benchmarkBackend, const QString &runtimeBinary, bool ignoreSavedProfile) const
{
    const tuning::TunedConfig autoCfg =
        benchmarkComputeConfig(entry, profile, system, performanceTarget, options, runtimeBinary);
    const QString drafterKey = options.drafterKey.isEmpty() ? settings::kNoDrafterKey : options.drafterKey;
    const QString seedSlot =
        settings::getSelectedSettingProfile(entry.name, entry.path, performanceTarget, drafterKey, benchmarkBackend);
    std::optional<Json> saved = ignoreSavedProfile ? std::nullopt
                                                   : settings::getSettingProfileSnapshot(entry.name, entry.path,
                                                                                         performanceTarget, seedSlot, drafterKey);
    if (saved && py::truthy(*saved)
        && QString::fromStdString(py::strOrEmpty(saved->value("source", Json("")))).toLower().startsWith(QStringLiteral("measured-"))) {
        bool matches = false;
        if (!runtimeBinary.isEmpty()) {
            const Json expected = benchmarkEnvironmentFingerprint(
                runtimeBinary, tuning::RuntimeProbe::native().buildNumber(runtimeBinary), system, autoCfg);
            const Json *stored = py::get(*saved, "benchmark_environment");
            matches = stored != nullptr && jsonEqualUnordered(*stored, expected);
        }
        if (!matches)
            saved.reset();
    }
    tuning::TunedConfig effective = autoCfg;
    if (saved && py::truthy(*saved)) {
        const Json *v = py::get(*saved, "values");
        const Json values = (v != nullptr && py::truthy(*v)) ? *v : Json::object();
        const Json *mode = py::get(*saved, "mode");
        if (mode != nullptr && *mode == "manual" && !values.empty()) {
            effective = tuning::expertCfgFromValues(autoCfg, values);
        } else {
            effective = benchmarkComputeConfig(entry, profile, system, performanceTarget, options, runtimeBinary,
                                               tuning::expertCascadingPins(*saved));
            if (!values.empty())
                tuning::replayExpertSnapshot(effective, *saved);
        }
    }

    long long requested = std::max<long long>(0, desiredContext);
    if (requested <= 0) {
        if (enableYarn && profile.ropeScaleMaxCtx > std::max<long long>(0, entry.nativeContext()))
            requested = profile.ropeScaleMaxCtx;
        else
            requested = effective.ctx;
    }
    const long long nativeLimit =
        std::max<long long>(0, entry.nativeContext() ? entry.nativeContext() : profile.maxContext);
    const long long ropeLimit = std::max(nativeLimit, profile.ropeScaleMaxCtx);
    const long long modelLimit = enableYarn ? ropeLimit : nativeLimit;
    if (modelLimit > 0)
        requested = std::min(requested, modelLimit);

    Json pins = Json::object();
    pins["user_ctx"] = requested;
    pins["force_cache_k"] = effective.cacheK.toStdString();
    pins["force_cache_v"] = effective.cacheV.toStdString();
    pins["force_flash_attn"] = effective.flashAttn;
    pins["force_n_parallel"] = 1;
    if (effective.draftNMax)
        pins["force_draft_n_max"] = effective.draftNMax;
    pins["force_rope_scale"] = enableYarn;
    if (effective.moeCacheMode != QLatin1String("auto"))
        pins["moe_cache_mode"] = effective.moeCacheMode.toStdString();
    // The streaming plan sets n-cpu-moe itself; a pin would switch it off.
    const bool streaming = effective.moeStreamingCacheMib > 0 && effective.nCpuMoe.value_or(0) == effective.estimateNCpuMoe
                           && effective.moeCacheMode == QLatin1String("auto");
    if (streaming)
        ;
    else if (effective.isMoe && effective.nCpuMoe)
        pins["force_n_cpu_moe"] = *effective.nCpuMoe;
    else
        pins["force_ngl"] = effective.ngl;
    tuning::TunedConfig safe =
        benchmarkComputeConfig(entry, profile, system, performanceTarget, options, runtimeBinary, pins);

    // Preserve the non-cascading values of the mode-specific profile; the
    // benchmark varies only threads / batches / draft depth.
    safe.threads = effective.threads;
    safe.batchThreads = effective.batchThreads;
    safe.batch = effective.batch;
    safe.ubatch = effective.ubatch;
    safe.loadMode = effective.loadMode;
    safe.mlock = effective.mlock;
    safe.noMmap = effective.noMmap;
    safe.numa = effective.numa;
    safe.metricsEnabled = effective.metricsEnabled;
    safe.slotsApiEnabled = effective.slotsApiEnabled;
    safe.sampling = effective.sampling;
    safe.extraCliFlags = effective.extraCliFlags;
    safe.nParallel = 1;
    safe.nParallelForced = true;

    const long long safeContext = safe.ctx;
    const bool tryExact = realValidation && desiredContext > 0 && requested > safeContext
                          && (modelLimit <= 0 || requested <= modelLimit);
    if (tryExact) {
        // Only the isolated benchmark gets this exact trial; normal launches
        // stay on the safe planner.
        safe.ctx = requested;
        safe.noContextShift = requested >= 32768 || safe.fullOffload;
        if (enableYarn && nativeLimit > 0 && requested > nativeLimit) {
            safe.ropeScaling = true;
            const long long factor = (requested + nativeLimit - 1) / nativeLimit;
            safe.ropeScaleFactor =
                std::max(1.0, std::min(profile.ropeScaleFactor != 0.0 ? profile.ropeScaleFactor : 4.0, double(factor)));
        }
        safe.warning = QStringLiteral("Real validation trial at %1; static safe estimate was %2.")
                           .arg(thousands(requested), thousands(safeContext));
    }
    return {safe, safeContext, tryExact};
}

bool MainWindow::completedBenchmarkMatches(const std::optional<Json> &record, const gguf::ModelEntry &entry,
                                           const tuning::TunedConfig &baseline, const QString &benchmarkType,
                                           double promptFraction, const QString &runtimeBinary,
                                           const hardware::SystemInfo &system)
{
    if (!record || !record->is_object())
        return false;
    const Json *candidates = py::get(*record, "candidates");
    if (candidates == nullptr || !candidates->is_array())
        return false;
    qint64 size = 0;
    long long mtime = 0;
    if (!gguf::statSignature(entry.path, &size, &mtime))
        return false;
    auto intOr0 = [&record](const char *key) -> std::optional<long long> {
        const Json *v = py::get(*record, key);
        if (v == nullptr || !py::truthy(*v))
            return 0;
        return py::toInt(*v);
    };
    const auto storedSize = intOr0("model_size");
    const auto storedMtime = intOr0("model_mtime_ns");
    if (!storedSize || !storedMtime)
        return false;
    if (*storedSize > 0 && *storedSize != size)
        return false;
    if (*storedMtime > 0 && *storedMtime != mtime)
        return false;
    const auto ctx = intOr0("desired_context");
    if (!ctx || *ctx != baseline.ctx)
        return false;
    const Json *fraction = py::get(*record, "prompt_context_fraction");
    const auto storedFraction = fraction == nullptr ? std::optional<double>(0.0) : py::toFloat(*fraction);
    if (!storedFraction)
        return false;
    if (std::abs(*storedFraction - promptFraction) > 1e-9)
        return false;
    if (QString::fromStdString(py::str(record->value("benchmark_type", Json("")))) != benchmarkType)
        return false;
    const Json expected =
        benchmarkEnvironmentFingerprint(runtimeBinary, tuning::RuntimeProbe::native().buildNumber(runtimeBinary), system, baseline);
    const Json *stored = py::get(*record, "environment_fingerprint");
    return stored != nullptr && jsonEqualUnordered(*stored, expected);
}

QList<BenchmarkCandidate> MainWindow::shortlistForFullBenchmark(const gguf::ModelEntry &entry,
                                                               const QString &performanceTarget,
                                                               const QString &drafterKey,
                                                               const tuning::TunedConfig &baseline,
                                                               const QString &runtimeBinary,
                                                               const hardware::SystemInfo &system,
                                                               const QString &benchmarkBackend) const
{
    const auto shortRecord =
        settings::getPerformanceTuningResult(entry.path, performanceTarget, QStringLiteral("fast"), drafterKey, benchmarkBackend);
    if (!shortRecord || !shortRecord->is_object())
        return {};
    const Json expected =
        benchmarkEnvironmentFingerprint(runtimeBinary, tuning::RuntimeProbe::native().buildNumber(runtimeBinary), system, baseline);
    const Json *stored = py::get(*shortRecord, "environment_fingerprint");
    if (stored == nullptr || !jsonEqualUnordered(*stored, expected))
        return {};
    qint64 size = 0;
    long long mtime = 0;
    if (!gguf::statSignature(entry.path, &size, &mtime))
        return {};
    auto intOr0 = [&shortRecord](const char *key) -> std::optional<long long> {
        const Json *v = py::get(*shortRecord, key);
        if (v == nullptr || !py::truthy(*v))
            return 0;
        return py::toInt(*v);
    };
    const auto ctx = intOr0("desired_context");
    const auto storedSize = intOr0("model_size");
    const auto storedMtime = intOr0("model_mtime_ns");
    if (!ctx || *ctx != baseline.ctx || !storedSize || (*storedSize != 0 && *storedSize != size) || !storedMtime
        || (*storedMtime != 0 && *storedMtime != mtime))
        return {};
    try {
        return tuning::bench::shortlistCandidatesFromRecord(*shortRecord, tuning::bench::baselineCandidate(baseline), 6);
    } catch (const std::invalid_argument &) {
        return {}; // Python: the ValueError aborts planning for this item only via the caller's except
    }
}

bool MainWindow::measuredSnapshotMatchesEnvironment(const Json &snapshot, const tuning::TunedConfig &baseline) const
{
    const QString source = snapshot.contains("source") ? QString::fromStdString(py::strOrEmpty(snapshot["source"])).toLower()
                                                       : QString();
    if (!source.startsWith(QLatin1String("measured-")))
        return true;
    const Json *stored = py::get(snapshot, "benchmark_environment");
    if (stored == nullptr || !stored->is_object() || !m_system)
        return false;
    const auto runtimeBinary = activeLlamaBinary();
    if (!runtimeBinary || runtimeBinary->isEmpty())
        return false;
    const Json expected = benchmarkEnvironmentFingerprint(
        *runtimeBinary, tuning::RuntimeProbe::native().buildNumber(*runtimeBinary), *m_system, baseline);
    return jsonEqualUnordered(*stored, expected);
}

// ---------------------------------------------------------------------------
// Report (qt_launcher._show_performance_analysis)

void MainWindow::showPerformanceAnalysis()
{
    if (!m_currentEntry) {
        QMessageBox::information(this, QStringLiteral("Select a model"),
                                 QStringLiteral("Select a model first. In-app analysis is intentionally scoped to "
                                                "that model; the generated HTML report remains global."));
        return;
    }
    const gguf::ModelEntry entry = *m_currentEntry;
    const Json allRecords = settings::listPerformanceRunResults();
    // Export remains global even though the in-app view is filtered.
    QString error;
    const QString reportPath = report::writePerformanceReport(allRecords, QString(), &error);
    if (!reportPath.isEmpty())
        log(QStringLiteral("[Performance] Detailed HTML report: ") + QDir::toNativeSeparators(reportPath));
    else
        log(QStringLiteral("[Warning] Could not write performance HTML report: ") + error);
    const Json selected = report::performanceRecordsForModel(allRecords, entry.path, entry.sizeBytes, entry.name);
    PerformanceAnalysisDialog dialog(selected, this, reportPath, entry.name);
    std::optional<Json> opened;
    dialog.addOptimizationRuns(tuning::opt::OptimizerStore::list(entry.path), [&opened](const Json &run) { opened = run; });
    dialog.exec();
    if (opened)
        showOptimizerResult(*opened, std::nullopt);
}

// ---------------------------------------------------------------------------
// Start

void MainWindow::startTargetSpeedOptimization()
{
    m_targetSpeedRequested = true;
    startPerformanceTuning();
}

void MainWindow::startPerformanceTuning()
{
    const bool targetSpeed = std::exchange(m_targetSpeedRequested, false);
    pruneDeadServers();
    if (!m_currentEntry || !m_system) {
        QMessageBox::information(this, QStringLiteral("Performance test"),
                                 QStringLiteral("Select a model and wait for hardware detection."));
        return;
    }
    const gguf::ModelEntry entry = *m_currentEntry;
    if (benchmarkRunning()) {
        QMessageBox::information(this, QStringLiteral("Performance test"),
                                 QStringLiteral("A performance test is already running."));
        return;
    }
    if (!m_servers.isEmpty()) {
        QMessageBox::warning(this, QStringLiteral("Stop running servers first"),
                             QStringLiteral("Performance measurements need uncontaminated RAM, VRAM, and GPU time. Stop "
                                            "all AutoTuner servers before starting the test."));
        return;
    }
    if (m_sysinfoBusy || m_hwDetectRunning) {
        QMessageBox::information(this, QStringLiteral("Hardware refresh in progress"),
                                 QStringLiteral("Wait for the current hardware refresh to finish, then start the "
                                                "performance test. This avoids overlapping GPU probes."));
        return;
    }
    const profiles::ModelProfile profile = profileFor(entry);
    updateBenchmarkButton(profile);
    if (!m_btnBenchmark->isEnabled()) {
        QMessageBox::information(this, QStringLiteral("Model is not benchmarkable"),
                                 QStringLiteral("The automatic performance test supports normal llama-server text/chat "
                                                "models. Diffusion, OCR-only, standalone drafters, and embedding runners "
                                                "use different workloads and are excluded."));
        return;
    }
    const auto preview = effectiveConfig(entry, profile);
    if (!preview) {
        QMessageBox::warning(this, QStringLiteral("Performance test"), QStringLiteral("AutoTuner could not build a baseline."));
        return;
    }
    const long long upperContext =
        std::min<long long>(10000000, std::max({preview->ctx, std::max<long long>(0, entry.nativeContext()),
                                                profile.maxContext, profile.ropeScaleMaxCtx, 512LL}));
    int benchmarkableCount = 0;
    for (const auto &candidate : m_allEntries)
        if (isBenchmarkableEntry(candidate, profileFor(candidate)))
            ++benchmarkableCount;
    const QList<PerformanceRuntimeOption> runtimeOptions = performanceRuntimeOptions();
    if (runtimeOptions.isEmpty()) {
        QMessageBox::warning(this, QStringLiteral("No llama build found"),
                             QStringLiteral("No runnable llama-server build is available for the performance test."));
        return;
    }
    if (targetSpeed) {
        startAdvancedOptimization(true);
        return;
    }
    PerformanceTuneSetupDialog setup(entry.name, preview->ctx, upperContext, benchmarkableCount, this, runtimeOptions);
    if (setup.exec() != QDialog::Accepted)
        return;
    if (setup.advancedRequested) {
        startAdvancedOptimization();
        return;
    }

    const QStringList selectedTargets = setup.selectedTargets();
    QList<gguf::ModelEntry> sourceEntries;
    for (const auto &candidate : setup.allModels->isChecked() ? m_allEntries : QList<gguf::ModelEntry>{entry})
        if (isBenchmarkableEntry(candidate, profileFor(candidate)))
            sourceEntries.append(candidate);
    const long long desiredContext = setup.desiredContext();
    const QString benchmarkType = setup.benchmarkType();
    const double promptContextFraction = setup.promptContextFraction();
    const bool tuneMtp = setup.tuneMtp->isChecked();
    const bool includeExternalDrafters = setup.testExternalDrafters->isChecked();
    const bool enableYarn = setup.enableYarn->isChecked();
    const bool realValidation = setup.realValidation->isChecked();
    const bool allModelsSelected = setup.allModels->isChecked();
    const bool rerunCompleted = setup.rerunAllModels->isChecked();
    const bool tryBestOnly = setup.tryBestSettings->isChecked();
    const QList<PerformanceRuntimeOption> selectedRuntimeOptions = setup.selectedRuntimeOptions();

    QList<BenchmarkSuiteJob> jobs;
    QStringList skipped;
    QStringList planningNotes;
    QHash<QString, std::shared_ptr<hardware::SystemInfo>> systemCache;
    QHash<QString, std::pair<std::optional<QString>, QString>> runtimeResolutionCache;
    QHash<QString, std::optional<QString>> draftRuntimeCache;
    QElapsedTimer planning;
    planning.start();
    m_status->showMessage(QString::fromUtf8("Preparing performance suite for %1 model(s)…").arg(sourceEntries.size()));
    QApplication::processEvents();

    const auto activeRuntime = activeLlamaBinary();
    const QString activeRuntimeKey = activeRuntime ? runtimeIdentity(*activeRuntime) : QString();
    const launcher::ResolverContext ctx = resolverContext();

    for (const auto &candidate : sourceEntries) {
        const profiles::ModelProfile candidateProfile = profileFor(candidate);
        const QList<BenchmarkModelOptions> variants = benchmarkOptionVariants(candidate, tuneMtp, includeExternalDrafters);
        struct Lane {
            PerformanceRuntimeOption option;
            QString binary;
            QString runtimeKey;
            QString backend;
            std::shared_ptr<hardware::SystemInfo> system;
        };
        QList<Lane> lanes;
        for (const PerformanceRuntimeOption &runtimeOption : selectedRuntimeOptions) {
            const QString resolveKey = runtimeOption.binary + QChar(0x1f) + candidateProfile.serverBinary.value_or(QString());
            if (!runtimeResolutionCache.contains(resolveKey))
                runtimeResolutionCache.insert(resolveKey, resolveSelectedBenchmarkRuntime(runtimeOption, candidateProfile));
            const auto [runtimeBinary, runtimeError] = runtimeResolutionCache.value(resolveKey);
            if (!runtimeBinary) {
                skipped << QStringLiteral("%1: %2").arg(candidate.name, runtimeError);
                continue;
            }
            const auto build = tuning::checkProfileBuild(candidateProfile, *runtimeBinary);
            if (!build.message.isEmpty())
                log(QStringLiteral("[Build compatibility] %1").arg(build.message));
            if (!build.allowed) {
                skipped << QStringLiteral("%1: %2").arg(candidate.name, build.message);
                continue;
            }
            const QString runtimeKey = runtimeIdentity(*runtimeBinary);
            std::shared_ptr<hardware::SystemInfo> exactSystem = systemCache.value(runtimeKey);
            if (!exactSystem) {
                try {
                    if (m_system && !activeRuntimeKey.isEmpty() && runtimeKey == activeRuntimeKey) {
                        exactSystem = std::make_shared<hardware::SystemInfo>(*m_system);
                        planningNotes << QStringLiteral("%1: reused startup hardware snapshot").arg(candidate.name);
                    } else {
                        exactSystem = std::make_shared<hardware::SystemInfo>(hardware::detectSystem(*runtimeBinary));
                    }
                    systemCache.insert(runtimeKey, exactSystem);
                } catch (const std::exception &exc) {
                    skipped << QStringLiteral("%1 [%2]: hardware probe failed (%3)")
                                   .arg(candidate.name, runtimeOption.displayName, QString::fromUtf8(exc.what()));
                    continue;
                }
            }
            const QString backend = benchmarkBackendKey(*runtimeBinary, *exactSystem, runtimeOption.displayName);
            lanes.append({runtimeOption, *runtimeBinary, runtimeKey, backend, exactSystem});
            if (candidate.path == entry.path && runtimeKey == activeRuntimeKey)
                updateSysinfoLabels(*exactSystem);
            if (!runtimeOption.backendHint.isEmpty() && runtimeOption.backendHint != backend)
                planningNotes << QStringLiteral("%1: folder suggests %2, device probe reports %3")
                                     .arg(runtimeOption.displayName, runtimeOption.backendHint, backend);
        }

        for (const Lane &lane : lanes) {
            const QString runtimeLabel =
                QString::fromUtf8("%1 · %2").arg(settings::performanceBackendLabel(lane.backend), lane.option.displayName);
            for (const BenchmarkModelOptions &options : variants) {
                const bool useDraft = options.enableSpeculative;
                const QString &drafterKey = options.drafterKey;
                const QString &drafterLabel = options.drafterLabel;
                QString runtimeBinary = lane.binary;
                QString runtimeKey = lane.runtimeKey;
                try {
                    if (tuning::gemmaDraftNeedsIkFork(candidate.name, useDraft, runtimeBinary))
                        throw BenchmarkFailure("selected build is too old for Gemma-4 --spec-type; select a current "
                                               "mainline or compatible ik build");
                    const QString compatibilityKey = drafterKey + QChar(0x1f) + runtimeKey;
                    std::optional<QString> compatible;
                    if (draftRuntimeCache.contains(compatibilityKey)) {
                        compatible = draftRuntimeCache.value(compatibilityKey);
                    } else {
                        QList<launcher::Fork> selectedForks;
                        if (lane.option.root)
                            selectedForks.append({lane.option.displayName, *lane.option.root});
                        compatible = launcher::findCompatibleDraftServer(options.draftModel ? &*options.draftModel : nullptr,
                                                                         runtimeBinary, ctx, selectedForks);
                        draftRuntimeCache.insert(compatibilityKey, compatible);
                    }
                    if (!compatible)
                        throw BenchmarkFailure("selected build cannot load this draft model");
                    runtimeBinary = *compatible;
                    runtimeKey = runtimeIdentity(runtimeBinary);
                    const auto draftCheck = tuning::checkDraftModelBuild(options.draftModel ? &*options.draftModel : nullptr,
                                                                         runtimeBinary, &candidate);
                    if (!draftCheck.message.isEmpty())
                        log(QStringLiteral("[Draft compatibility] %1").arg(draftCheck.message));
                    if (!draftCheck.allowed)
                        throw BenchmarkFailure(draftCheck.message);
                } catch (const std::exception &exc) {
                    skipped << QStringLiteral("%1 [%2, %3]: %4")
                                   .arg(candidate.name, runtimeLabel, drafterLabel, QString::fromUtf8(exc.what()));
                    continue;
                }

                for (const QString &targetName : selectedTargets) {
                    BenchmarkTargetConfig plan;
                    try {
                        plan = benchmarkConfigForTarget(candidate, candidateProfile, *lane.system, targetName, options,
                                                        desiredContext, enableYarn, realValidation, lane.backend,
                                                        runtimeBinary, rerunCompleted);
                    } catch (const std::exception &exc) {
                        skipped << QStringLiteral("%1 [%2, %3, %4]: %5")
                                       .arg(candidate.name, targetName, runtimeLabel, drafterLabel,
                                            QString::fromUtf8(exc.what()));
                        continue;
                    }
                    if (allModelsSelected && !rerunCompleted) {
                        const auto completed = settings::getPerformanceTuningResult(candidate.path, targetName,
                                                                                    benchmarkType, drafterKey, lane.backend);
                        if (completedBenchmarkMatches(completed, candidate, plan.baseline, benchmarkType,
                                                      promptContextFraction, runtimeBinary, *lane.system)) {
                            skipped << QStringLiteral("%1 [%2, %3, %4]: already completed")
                                           .arg(candidate.name, targetName, runtimeLabel, drafterLabel);
                            continue;
                        }
                    }
                    QList<BenchmarkCandidate> candidatePlan;
                    if (tryBestOnly && benchmarkType != QLatin1String("fast")) {
                        candidatePlan = shortlistForFullBenchmark(candidate, targetName, drafterKey, plan.baseline,
                                                                  runtimeBinary, *lane.system, lane.backend);
                        if (!candidatePlan.isEmpty())
                            planningNotes << QStringLiteral("%1 [%2, %3, %4]: remeasuring %5 stable Quick finalists")
                                                 .arg(candidate.name, targetName, runtimeLabel, drafterLabel)
                                                 .arg(candidatePlan.size());
                        else
                            planningNotes << QStringLiteral("%1 [%2, %3, %4]: Quick evidence missing/noisy; full search "
                                                            "retained")
                                                 .arg(candidate.name, targetName, runtimeLabel, drafterLabel);
                    }
                    tuning::bench::BenchmarkRunnerOptions ro;
                    ro.model = options.model;
                    ro.profile = candidateProfile;
                    ro.baseConfig = plan.baseline;
                    ro.runtimeBinary = runtimeBinary;
                    ro.physicalCores = lane.system->cpuCoresPhysical;
                    ro.logicalCores = lane.system->cpuCoresLogical;
                    ro.draftModel = options.draftModel;
                    ro.useThinking = options.useThinking;
                    ro.enableSpeculative = useDraft;
                    ro.enableNgram = options.enableNgram;
                    ro.tuneDraftNMax = tuneMtp && useDraft;
                    ro.enablePromptCache = options.enablePromptCache;
                    ro.promptCacheRamMib = options.promptCacheRamMib;
                    ro.limits = benchmarkLimitsForWorkload(benchmarkType, promptContextFraction);
                    ro.candidatePlan = candidatePlan;
                    ro.system = *lane.system; // launch-time KV / MoE cache preparation per candidate
                    const QString modelKey = settings::favoriteModelKey(candidate.path);
                    BenchmarkSuiteJob job;
                    job.key = QStringLiteral("%1::%2::%3::%4::%5").arg(modelKey, runtimeKey, lane.backend, targetName, drafterKey);
                    job.label = QString::fromUtf8("%1 [%2] · %3 · %4 · ctx %5")
                                    .arg(candidate.name, targetName, runtimeLabel, drafterLabel, thousands(plan.baseline.ctx));
                    job.performanceTarget = targetName;
                    job.runner = std::make_shared<tuning::bench::BenchmarkRunner>(ro);
                    job.context = lane.system;
                    Json meta = Json::object();
                    meta["model_key"] = modelKey.toStdString();
                    meta["model_path"] = settings::pyResolve(candidate.path).toStdString();
                    meta["runtime_key"] = runtimeKey.toStdString();
                    meta["runtime_label"] = runtimeLabel.toStdString();
                    meta["benchmark_backend"] = lane.backend.toStdString();
                    meta["safe_context"] = plan.safeContext;
                    meta["exact_trial"] = plan.exactTrial;
                    meta["requested_context"] = desiredContext;
                    meta["benchmark_type"] = benchmarkType.toStdString();
                    meta["prompt_context_fraction"] = promptContextFraction;
                    meta["drafter_key"] = drafterKey.toStdString();
                    meta["drafter_label"] = drafterLabel.toStdString();
                    meta["try_best_only"] = !candidatePlan.isEmpty();
                    job.metadata = meta;
                    jobs.append(job);
                }
            }
        }
    }

    log(QStringLiteral("[Performance] Prepared %1 job(s) in %2s; resolved %3 runtime family/families and probed %4 "
                       "hardware backend(s).")
            .arg(jobs.size())
            .arg(tuning::pyFixed(double(planning.elapsed()) / 1000.0, 2))
            .arg(runtimeResolutionCache.size())
            .arg(systemCache.size()));

    if (jobs.isEmpty()) {
        bool completedOnly = !skipped.isEmpty();
        for (const QString &m : skipped)
            completedOnly = completedOnly && m.endsWith(QStringLiteral("already completed"));
        const QString detail =
            skipped.isEmpty() ? QStringLiteral("No eligible model/mode profiles.") : skipped.mid(0, 12).join(QLatin1Char('\n'));
        if (completedOnly)
            QMessageBox::information(this, QStringLiteral("Performance results are up to date"),
                                     QStringLiteral("All %1 matching model/mode/drafter run(s) are already completed. "
                                                    "Nothing will be re-tested while Rerun is off.\n\n%2")
                                         .arg(skipped.size())
                                         .arg(detail));
        else
            QMessageBox::warning(this, QStringLiteral("No performance tests prepared"), detail);
        return;
    }

    int exactTrials = 0;
    int candidateRuns = 0;
    QSet<QString> distinctModels;
    for (const auto &job : jobs) {
        exactTrials += py::truthy(job.metadata.value("exact_trial", Json(false))) ? 1 : 0;
        candidateRuns += job.runner->totalRuns();
        distinctModels.insert(metaStr(job.metadata, "model_key"));
    }
    const QString contextLabel = desiredContext == 0 ? QStringLiteral("each model's safe auto maximum")
                                                     : QStringLiteral("requested %1 tokens").arg(thousands(desiredContext));
    QString warningLines;
    if (exactTrials)
        warningLines += QStringLiteral("\n\n%1 profile(s) will first try the exact requested context above the static "
                                       "safe estimate. An OOM only fails that profile.")
                            .arg(exactTrials);
    if (rerunCompleted)
        warningLines += QStringLiteral("\n\nRERUN RESET: after you confirm, every old Quick, Standard, and Custom run "
                                       "plus every measured Perform backend profile for the selected models and modes is "
                                       "deleted before the first server starts. Custom user profiles remain. If "
                                       "interrupted, only newly completed checkpoints will be visible.");
    if (!skipped.isEmpty())
        warningLines += QStringLiteral("\n\n%1 completed/ineligible item(s) were skipped.").arg(skipped.size());
    if (!planningNotes.isEmpty()) {
        int remeasuring = 0;
        for (const QString &note : planningNotes)
            remeasuring += note.contains(QStringLiteral("remeasuring")) ? 1 : 0;
        warningLines += QStringLiteral("\n\nTry-only-best used a stable shortlist for %1 item(s); other items fall back "
                                       "to the full search.")
                            .arg(remeasuring);
    }
    QString testLabel;
    if (benchmarkType == QLatin1String("fast"))
        testLabel = QString::fromUtf8("Quick pass (≤3.125% context, 16,384-token cap, 128 decode tokens, no overall "
                                      "runtime cutoff)");
    else if (benchmarkType == QLatin1String("quick"))
        testLabel = QStringLiteral("Standard test (12.5% context, 65,536-token prompt cap)");
    else
        testLabel = QStringLiteral("Custom test (%1% context, no 65,536-token cap)")
                        .arg(tuning::pyFixed(promptContextFraction * 100, 2));
    const auto confirmation = QMessageBox::question(
        this, QStringLiteral("Start real performance test?"),
        QStringLiteral("Prepared %1 independent model/mode profile(s) at %2, with up to %3 fresh server launches.\n\n%4 "
                       "measures a deterministic prompt plus the stated n_decode window and stores separate settings for "
                       "every performance mode. Runs are sequential and may take hours for all models. Hardware clocks, "
                       "voltages, and power limits are never changed.%5\n\nStart now?")
            .arg(jobs.size())
            .arg(contextLabel)
            .arg(candidateRuns)
            .arg(testLabel, warningLines),
        QMessageBox::Yes | QMessageBox::No, QMessageBox::Yes);
    if (confirmation != QMessageBox::Yes)
        return;

    int resetCount = 0;
    if (rerunCompleted) {
        QList<settings::CampaignModel> models;
        for (const auto &c : sourceEntries)
            models.append({c.path, c.sizeBytes, c.name});
        const auto [ok, removed] = settings::clearPerformanceCampaignData(models, selectedTargets);
        if (!ok) {
            QMessageBox::critical(this, QStringLiteral("Rerun reset failed"),
                                  QStringLiteral("Old performance data could not be cleared atomically. No benchmark "
                                                 "server was started and the previous data remains."));
            return;
        }
        resetCount = removed;
        log(QStringLiteral("[Performance] Rerun reset committed before execution: removed %1 old record/profile item(s).")
                .arg(resetCount));
    }

    const QString summary = QStringLiteral("%1: testing %2 model(s) across %3 selected llama build(s) in %4 "
                                           "model/mode/backend/drafter run(s).")
                                .arg(testLabel)
                                .arg(distinctModels.size())
                                .arg(selectedRuntimeOptions.size())
                                .arg(jobs.size());
    auto *dialog = new PerformanceTuneDialog(summary, int(jobs.size()), this,
                                             allModelsSelected && distinctModels.size() > 1);
    dialog->setAttribute(Qt::WA_DeleteOnClose, false);
    connect(dialog, &PerformanceTuneDialog::cancelRequested, this, &MainWindow::cancelPerformanceTuning);
    connect(dialog, &PerformanceTuneDialog::stopAfterModelRequested, this, &MainWindow::stopPerformanceTuningAfterModel);
    connect(dialog, &PerformanceTuneDialog::stopAfterModeRequested, this, &MainWindow::stopPerformanceTuningAfterMode);

    m_benchmarkCheckpoints.clear();
    m_benchmarkRerunReset = rerunCompleted;
    m_benchmarkDialog = dialog;
    m_benchmarkSuite = std::make_shared<BenchmarkSuiteRunner>(jobs);
    QPointer<MainWindow> self(this);
    std::shared_ptr<BenchmarkSuiteRunner> suite = m_benchmarkSuite;
    suite->setProgress([self](int done, int total, const QString &message) {
        QMetaObject::invokeMethod(qApp, [self, done, total, message] {
            if (self)
                self->onPerformanceTuningProgress(done, total, message);
        }, Qt::QueuedConnection);
    });
    suite->setCheckpoint([self](const BenchmarkSuiteJobResult &outcome) {
        // Runs on the worker thread before the next job may start: the
        // durable settings write is the crash/power-loss boundary.
        BenchmarkCheckpoint payload;
        try {
            payload = saveJobOutcome(outcome);
        } catch (const std::exception &exc) {
            payload = BenchmarkCheckpoint{};
            payload.key = outcome.job.key;
            payload.error = QStringLiteral("checkpoint failed: %1").arg(QString::fromUtf8(exc.what()));
        }
        QMetaObject::invokeMethod(qApp, [self, payload] {
            if (self)
                self->onPerformanceTuningCheckpointed(payload);
        }, Qt::QueuedConnection);
        if (!payload.saved)
            throw BenchmarkFailure(payload.error.isEmpty() ? QStringLiteral("benchmark checkpoint could not be saved")
                                                           : payload.error);
    });
    QThread *thread = QThread::create([self, suite] {
        try {
            BenchmarkSuiteResult result = suite->run();
            QMetaObject::invokeMethod(qApp, [self, result] {
                if (self)
                    self->onPerformanceTuningFinished(result);
            }, Qt::QueuedConnection);
        } catch (const tuning::bench::BenchmarkCancelled &) {
            QMetaObject::invokeMethod(qApp, [self] {
                if (self)
                    self->onPerformanceTuningCancelled();
            }, Qt::QueuedConnection);
        } catch (const std::exception &exc) {
            const QString message = QString::fromUtf8(exc.what());
            QMetaObject::invokeMethod(qApp, [self, message] {
                if (self)
                    self->onPerformanceTuningFailed(message);
            }, Qt::QueuedConnection);
        }
    });
    thread->setObjectName(QStringLiteral("performance-test"));
    connect(thread, &QThread::finished, this, &MainWindow::onPerformanceTuningThreadFinished);
    m_benchmarkThread = thread;
    setBenchmarkControlsLocked(true);
    m_status->showMessage(QString::fromUtf8("Performance test running — %1 model/mode profile(s)").arg(jobs.size()));
    QStringList targetsRepr;
    for (const QString &t : selectedTargets)
        targetsRepr << QLatin1Char('\'') + t + QLatin1Char('\'');
    QStringList buildsRepr;
    for (const auto &o : selectedRuntimeOptions)
        buildsRepr << QLatin1Char('\'') + o.displayName + QLatin1Char('\'');
    auto pyBool = [](bool b) { return b ? QStringLiteral("True") : QStringLiteral("False"); };
    log(QStringLiteral("[Performance] Starting realistic suite with %1 profiles, targets=[%2], desired_ctx=%3, test=%4 "
                       "(%5%% context), YaRN=%6, MTP-sweep=%7, external-drafters=%8, try-best=%9, all-models=%10, "
                       "builds=[%11], rerun-completed=%12, reset-items=%13.")
            .arg(jobs.size())
            .arg(targetsRepr.join(QStringLiteral(", ")))
            .arg(desiredContext ? QString::number(desiredContext) : QStringLiteral("auto"))
            .arg(benchmarkType)
            .arg(tuning::pyFixed(promptContextFraction * 100, 2))
            .arg(pyBool(enableYarn), pyBool(tuneMtp), pyBool(includeExternalDrafters), pyBool(tryBestOnly),
                 pyBool(allModelsSelected), buildsRepr.join(QStringLiteral(", ")), pyBool(rerunCompleted))
            .arg(resetCount));
    for (const QString &note : planningNotes.mid(0, 12))
        log(QStringLiteral("[Performance] Plan: %1").arg(note));
    for (const QString &message : skipped.mid(0, 12))
        log(QStringLiteral("[Performance] Skipped: %1").arg(message));
    dialog->show();
    thread->start();
}

void MainWindow::cancelPerformanceTuning()
{
    if (m_benchmarkSuite) {
        m_status->showMessage(QString::fromUtf8("Cancelling performance test…"));
        m_benchmarkSuite->cancel();
    }
}

void MainWindow::stopPerformanceTuningAfterModel()
{
    if (m_benchmarkSuite) {
        m_status->showMessage(
            QStringLiteral("Performance test will stop after the current model; completed modes are saved."));
        m_benchmarkSuite->stopAfterModel();
    }
}

void MainWindow::stopPerformanceTuningAfterMode()
{
    if (m_benchmarkSuite) {
        m_status->showMessage(
            QStringLiteral("Performance test will stop after the active mode; its result will be saved."));
        m_benchmarkSuite->stopAfterPerformanceMode();
    }
}

// ---------------------------------------------------------------------------
// Checkpoint (worker thread; settings writes only, no widgets)

MainWindow::BenchmarkCheckpoint MainWindow::saveJobOutcome(const BenchmarkSuiteJobResult &outcome)
{
    const BenchmarkSuiteJob &job = outcome.job;
    BenchmarkCheckpoint payload;
    payload.key = job.key;
    payload.job = job;
    const tuning::bench::BenchmarkRunnerOptions &ro = job.runner->options();
    const gguf::ModelEntry &entry = ro.model;
    const tuning::TunedConfig &base = ro.baseConfig;
    QString benchmarkType = metaStr(job.metadata, "benchmark_type", QStringLiteral("quick"));
    if (benchmarkType != QLatin1String("fast") && benchmarkType != QLatin1String("quick")
        && benchmarkType != QLatin1String("custom"))
        benchmarkType = QStringLiteral("custom");
    const QString drafterKey = metaStr(job.metadata, "drafter_key", settings::kNoDrafterKey);
    const QString benchmarkBackend = settings::normalisePerformanceBackend(metaStr(job.metadata, "benchmark_backend"));
    const QString runtimeKey = strOr(job.metadata, "runtime_key");
    const QString runtimeLabel = metaStr(job.metadata, "runtime_label");
    const QString drafterLabel = metaStr(job.metadata, "drafter_label", QStringLiteral("No drafter"));
    const auto [modelSize, modelMtime] = statOrZero(entry.path);

    if (!outcome.valid()) {
        const QString error = outcome.error.isEmpty() ? QStringLiteral("performance mode failed") : outcome.error;
        Json failureCandidate = Json::object();
        failureCandidate["id"] = "job-failure";
        failureCandidate["label"] = "Benchmark job failed";
        failureCandidate["settings"] = tuning::bench::baselineCandidate(base).settings();
        for (const char *k : {"prompt_tps", "generation_tps", "overall_tps", "inference_s", "draft_tokens",
                              "draft_tokens_accepted", "draft_acceptance", "score"})
            failureCandidate[k] = nullptr;
        failureCandidate["samples"] = Json::array();
        failureCandidate["confirmations"] = 0;
        failureCandidate["error"] = error.toStdString();
        Json tail = Json::array();
        const QStringList lines = error.split(QLatin1Char('\n'));
        for (const QString &line : lines.mid(std::max<qsizetype>(0, lines.size() - 20)))
            if (!line.isEmpty())
                tail.push_back(line.toStdString());
        failureCandidate["log_tail"] = tail;
        const Json *safeCtx = py::get(job.metadata, "safe_context");
        long long desired = base.ctx;
        if (safeCtx != nullptr && py::truthy(*safeCtx))
            desired = py::toInt(*safeCtx).value_or(base.ctx);
        const auto build = tuning::RuntimeProbe::native().buildNumber(ro.runtimeBinary);
        Json record = Json::object();
        record["schema"] = tuning::bench::kBenchmarkRecordSchema;
        record["search_schema"] = tuning::bench::kBenchmarkSearchSchema;
        record["status"] = "failed";
        record["error"] = error.toStdString();
        record["reason"] = error.toStdString();
        record["model_name"] = entry.name.toStdString();
        record["model_path"] = settings::pyResolve(entry.path).toStdString();
        record["model_size"] = modelSize;
        record["model_mtime_ns"] = modelMtime;
        record["desired_context"] = desired;
        record["runtime_binary"] = ro.runtimeBinary.toStdString();
        record["runtime_build"] = build ? Json(*build) : Json(nullptr);
        record["performance_target"] = job.performanceTarget.toStdString();
        record["benchmark_type"] = benchmarkType.toStdString();
        record["benchmark_backend"] = benchmarkBackend.toStdString();
        record["runtime_key"] = runtimeKey.toStdString();
        record["runtime_label"] = runtimeLabel.toStdString();
        record["drafter_key"] = drafterKey.toStdString();
        record["drafter_label"] = drafterLabel.toStdString();
        record["winner_id"] = "";
        record["candidates"] = Json::array({failureCandidate});
        bool saved = false;
        try {
            saved = settings::savePerformanceFailureResult(entry.path, record, job.performanceTarget, benchmarkType,
                                                           drafterKey, benchmarkBackend);
        } catch (const std::exception &exc) {
            payload.error = QStringLiteral("settings checkpoint failed: %1").arg(QString::fromUtf8(exc.what()));
            return payload;
        }
        if (!saved) {
            payload.error = QStringLiteral("settings save failed");
            return payload;
        }
        payload.saved = true;
        payload.failed = true;
        payload.error = error;
        payload.entry = entry;
        payload.modelPath = entry.path;
        payload.modelName = entry.name;
        payload.performanceTarget = job.performanceTarget;
        payload.benchmarkBackend = benchmarkBackend;
        payload.runtimeKey = runtimeKey;
        payload.runtimeLabel = runtimeLabel;
        return payload;
    }

    const BenchmarkResult &measured = *outcome.result;
    bool saved = false;
    Json record;
    try {
        const auto system = std::static_pointer_cast<hardware::SystemInfo>(job.context);
        if (!system)
            throw std::runtime_error("job has no hardware snapshot");
        const tuning::TunedConfig winningCfg = measured.winningConfig(base);
        Json snapshot = benchmarkSnapshot(winningCfg, py::truthy(job.metadata.value("exact_trial", Json(false))));
        const Json fingerprint = benchmarkEnvironmentFingerprint(measured.runtimeBinary, measured.runtimeBuild, *system, base);
        snapshot["benchmark_environment"] = fingerprint;
        record = measured.toRecord(settings::pyResolve(entry.path), modelSize, modelMtime);
        if (benchmarkType == QLatin1String("fast")) {
            snapshot["source"] = "measured-quick-pass";
            snapshot["confidence"] = "provisional";
        } else {
            snapshot["confidence"] = "validated";
        }
        const Json *fraction = py::get(job.metadata, "prompt_context_fraction");
        const double promptFraction = fraction != nullptr ? py::toFloat(*fraction).value_or(ro.limits.promptContextFraction)
                                                          : ro.limits.promptContextFraction;
        if (!benchmarkBackend.isEmpty())
            snapshot["benchmark_backend"] = benchmarkBackend.toStdString();
        record["model_name"] = entry.name.toStdString();
        record["performance_target"] = job.performanceTarget.toStdString();
        record["environment_fingerprint"] = fingerprint;
        record["benchmark_type"] = benchmarkType.toStdString();
        record["benchmark_backend"] = benchmarkBackend.toStdString();
        record["runtime_key"] = runtimeKey.toStdString();
        record["runtime_label"] = runtimeLabel.toStdString();
        record["drafter_key"] = drafterKey.toStdString();
        record["drafter_label"] = drafterLabel.toStdString();
        record["search_strategy"] = benchmarkType == QLatin1String("fast") ? "quick-pass"
                                    : py::truthy(job.metadata.value("try_best_only", Json(false)))
                                        ? "quick-shortlist-validation"
                                        : "full-staged-search";
        record["profile_confidence"] = benchmarkType == QLatin1String("fast") ? "provisional" : "validated";
        record["prompt_context_fraction"] = promptFraction;
        record["prompt_token_cap"] = optInt(ro.limits.maxPromptTokens);
        record["generated_token_target"] = ro.limits.generatedTokens;
        const Json *safeCtx = py::get(job.metadata, "safe_context");
        record["static_safe_context"] = (safeCtx != nullptr && py::truthy(*safeCtx)) ? py::toInt(*safeCtx).value_or(0) : 0;
        record["real_context_validation"] = py::truthy(job.metadata.value("exact_trial", Json(false)));
        Json quality = Json::object();
        quality["cache_k"] = winningCfg.cacheK.toStdString();
        quality["cache_v"] = winningCfg.cacheV.toStdString();
        quality["flash_attn"] = winningCfg.flashAttn;
        quality["ngl"] = winningCfg.ngl;
        quality["n_cpu_moe"] = optInt(winningCfg.nCpuMoe);
        quality["tensor_split"] = optStr(winningCfg.tensorSplit);
        quality["main_gpu"] = optInt(winningCfg.mainGpu);
        quality["no_kv_offload"] = winningCfg.noKvOffload;
        quality["rope_scaling"] = winningCfg.ropeScaling;
        quality["rope_factor"] = winningCfg.ropeScaleFactor;
        record["quality_frozen"] = quality;
        Json hw = Json::object();
        hw["os"] = system->osName.toStdString();
        hw["cpu"] = system->cpuName.toStdString();
        hw["physical_cores"] = system->cpuCoresPhysical;
        hw["logical_cores"] = system->cpuCoresLogical;
        hw["total_ram_gb"] = system->totalRamGb;
        Json gpus = Json::array();
        for (const auto &gpu : system->gpus)
            gpus.push_back(Json{{"name", gpu.name.toStdString()},
                                {"vram_mb", gpu.totalVramMb},
                                {"runtime_backend", optStr(gpu.runtimeBackend)},
                                {"runtime_device", optStr(gpu.runtimeDevice)}});
        hw["gpus"] = gpus;
        record["hardware"] = hw;
        std::set<long long> promptTokens;
        std::set<long long> generatedTokens;
        for (const auto &s : measured.winner().samples) {
            promptTokens.insert(s.promptTokens);
            generatedTokens.insert(s.generatedTokens);
        }
        Json signature = Json::object();
        signature["desired_context"] = measured.desiredContext;
        signature["benchmark_type"] = benchmarkType.toStdString();
        signature["benchmark_backend"] = benchmarkBackend.toStdString();
        signature["runtime_key"] = runtimeKey.toStdString();
        signature["drafter_key"] = drafterKey.toStdString();
        signature["prompt_context_fraction"] = promptFraction;
        signature["prompt_token_cap"] = optInt(ro.limits.maxPromptTokens);
        signature["generated_token_target"] = ro.limits.generatedTokens;
        signature["prompt_tokens"] = Json(std::vector<long long>(promptTokens.begin(), promptTokens.end()));
        signature["generated_tokens"] = Json(std::vector<long long>(generatedTokens.begin(), generatedTokens.end()));
        record["workload_signature"] = signature;
        saved = settings::savePerformanceTuningResult(entry.name, entry.path, record, snapshot, job.performanceTarget,
                                                      benchmarkType, drafterKey, benchmarkBackend);
    } catch (const std::exception &exc) {
        payload.error = QStringLiteral("settings checkpoint failed: %1").arg(QString::fromUtf8(exc.what()));
        return payload;
    }
    if (!saved) {
        payload.error = QStringLiteral("settings save failed");
        return payload;
    }
    const auto &winner = measured.winner();
    payload.saved = true;
    payload.measured = measured;
    payload.entry = entry;
    payload.modelKey = settings::favoriteModelKey(entry.path);
    payload.modelPath = entry.path;
    payload.modelName = entry.name;
    payload.performanceTarget = job.performanceTarget;
    payload.benchmarkBackend = benchmarkBackend;
    payload.runtimeKey = runtimeKey;
    payload.runtimeLabel = runtimeLabel;
    payload.promptTps = winner.promptTps();
    payload.decodeTps = winner.generationTps();
    payload.overallTps = winner.overallTps();
    payload.desiredContext = measured.desiredContext;
    payload.workloadSignature = record.value("workload_signature", Json::object());
    payload.improvement = (measured.score(winner) - 1.0) * 100.0;
    return payload;
}

// ---------------------------------------------------------------------------
// GUI-thread handlers

void MainWindow::onPerformanceTuningCheckpointed(const BenchmarkCheckpoint &value)
{
    if (!value.key.isEmpty())
        m_benchmarkCheckpoints.insert(value.key, value);
    const QString key = value.key.isEmpty() ? QStringLiteral("job") : value.key;
    if (!value.saved) {
        log(QStringLiteral("[Performance] Checkpoint failed for %1: %2")
                .arg(key, value.error.isEmpty() ? QStringLiteral("checkpoint failed") : value.error));
        return;
    }
    if (value.failed) {
        log(QStringLiteral("[Performance] Failure checkpoint saved for %1: %2")
                .arg(key, value.error.isEmpty() ? QStringLiteral("performance mode failed") : value.error));
        return;
    }
    log(QStringLiteral("[Performance] Checkpoint saved %1 [%2, %3]: PP=%4, n_decode=%5, end_to_end=%6.")
            .arg(QDir::toNativeSeparators(value.modelPath), value.performanceTarget,
                 value.runtimeLabel.isEmpty() ? value.benchmarkBackend : value.runtimeLabel,
                 tuning::pyFixed(value.promptTps, 2), tuning::pyFixed(value.decodeTps, 2),
                 tuning::pyFixed(value.overallTps, 2)));
}

void MainWindow::onPerformanceTuningProgress(int completed, int total, const QString &message)
{
    if (m_benchmarkDialog)
        m_benchmarkDialog->updateProgress(completed, total, message);
    m_status->showMessage(QStringLiteral("Performance test %1/%2: %3").arg(std::min(completed + 1, total)).arg(total).arg(message));
    log(QStringLiteral("[Performance] %1").arg(message));
}

void MainWindow::finishPerformanceTuningUi()
{
    PerformanceTuneDialog *dialog = m_benchmarkDialog;
    m_benchmarkDialog = nullptr;
    if (dialog) {
        dialog->markFinished();
        dialog->close();
        dialog->deleteLater();
    }
    setBenchmarkControlsLocked(false);
}

void MainWindow::showLongMessage(const QString &title, const QString &message, QMessageBox::Icon icon)
{
    LongMessageDialog dialog(title, message, icon, this);
    dialog.exec();
}

void MainWindow::onPerformanceTuningFinished(const BenchmarkSuiteResult &result)
{
    QStringList savedRows;
    QStringList failedRows;
    // model/backend/runtime key -> independently checkpointed mode measurements
    QStringList measurementOrder;
    QHash<QString, QList<Json>> modeMeasurements;
    QHash<QString, std::tuple<QString, QString, QString>> measuredModelPaths;
    std::optional<std::pair<BenchmarkSuiteJob, BenchmarkResult>> detailed;
    bool refreshCurrent = false;
    for (const auto &outcome : result.jobs) {
        const BenchmarkSuiteJob &job = outcome.job;
        BenchmarkCheckpoint checkpoint;
        if (m_benchmarkCheckpoints.contains(job.key)) {
            checkpoint = m_benchmarkCheckpoints.value(job.key);
        } else {
            checkpoint = saveJobOutcome(outcome);
            if (!job.key.isEmpty())
                m_benchmarkCheckpoints.insert(job.key, checkpoint);
        }
        if (!checkpoint.saved || checkpoint.failed) {
            const Json *sc = py::get(job.metadata, "safe_context");
            const long long safeContext = (sc != nullptr && py::truthy(*sc)) ? py::toInt(*sc).value_or(0) : 0;
            const QString suffix = (safeContext > 0 && py::truthy(job.metadata.value("exact_trial", Json(false))))
                                       ? QStringLiteral(" (static safe estimate: %1)").arg(thousands(safeContext))
                                       : QString();
            QString error = checkpoint.error;
            if (error.isEmpty())
                error = outcome.error.isEmpty() ? QStringLiteral("performance mode failed") : outcome.error;
            failedRows << QStringLiteral("%1: %2%3").arg(job.label, error, suffix);
            log(QStringLiteral("[Performance] Failed %1: %2%3").arg(job.label, error, suffix));
            continue;
        }
        const BenchmarkResult &measured = *checkpoint.measured;
        const auto &winner = measured.winner();
        const QString benchmarkBackend = settings::normalisePerformanceBackend(checkpoint.benchmarkBackend);
        const QString runtimeLabel =
            checkpoint.runtimeLabel.isEmpty() ? settings::performanceBackendLabel(benchmarkBackend) : checkpoint.runtimeLabel;
        savedRows << QStringLiteral("%1 [%2, %3] ctx %4: PP %5, n_decode %6 tok/s, end-to-end %7 tok/s (%8%)")
                         .arg(checkpoint.entry.name, job.performanceTarget, runtimeLabel, thousands(measured.desiredContext),
                              tuning::pyFixed(winner.promptTps(), 1), tuning::pyFixed(winner.generationTps(), 1),
                              tuning::pyFixed(winner.overallTps(), 1), signedFixed(checkpoint.improvement, 1));
        const QString runtimeKey = checkpoint.runtimeKey.isEmpty() ? QStringLiteral("legacy") : checkpoint.runtimeKey;
        const QString measurementKey = QStringLiteral("%1::%2::%3")
                                           .arg(checkpoint.modelKey,
                                                benchmarkBackend.isEmpty() ? QStringLiteral("other") : benchmarkBackend,
                                                runtimeKey);
        measuredModelPaths.insert(measurementKey, {checkpoint.modelPath, benchmarkBackend, runtimeKey});
        if (!modeMeasurements.contains(measurementKey))
            measurementOrder << measurementKey;
        Json row = Json::object();
        row["target"] = job.performanceTarget.toStdString();
        row["model_name"] = checkpoint.entry.name.toStdString();
        row["benchmark_backend"] = benchmarkBackend.toStdString();
        row["runtime_label"] = runtimeLabel.toStdString();
        row["prompt_tps"] = winner.promptTps();
        row["decode_tps"] = winner.generationTps();
        row["overall_tps"] = winner.overallTps();
        row["context"] = measured.desiredContext;
        row["workload_signature"] = checkpoint.workloadSignature;
        modeMeasurements[measurementKey].append(row);
        log(QStringLiteral("[Performance] Saved %1 [%2, %3]: threads=%4, batch_threads=%5, batch=%6, ubatch=%7, "
                           "draft_n_max=%8, PP=%9, n_decode=%10, end_to_end_score=%11.")
                .arg(QDir::toNativeSeparators(checkpoint.entry.path), job.performanceTarget, runtimeLabel)
                .arg(winner.candidate.threads)
                .arg(winner.candidate.batchThreads)
                .arg(winner.candidate.batch)
                .arg(winner.candidate.ubatch)
                .arg(winner.candidate.draftNMax)
                .arg(tuning::pyFixed(winner.promptTps(), 2), tuning::pyFixed(winner.generationTps(), 2),
                     tuning::pyFixed(measured.score(winner), 3)));
        if (!detailed)
            detailed = std::pair{job, measured};
        if (m_currentEntry && m_currentEntry->path == checkpoint.entry.path
            && currentPerformanceTargetName() == job.performanceTarget && currentPerformanceBackend() == benchmarkBackend)
            refreshCurrent = true;
    }

    finishPerformanceTuningUi();

    QHash<QString, Json> fastestByModel;
    QSet<QString> incomparableModels;
    for (const QString &modelKey : measurementOrder) {
        const QList<Json> &rows = modeMeasurements.value(modelKey);
        QSet<QString> signatures;
        for (const Json &row : rows) {
            const Json &sig = row["workload_signature"];
            if (sig.is_object() && !sig.empty())
                signatures.insert(QString::fromStdString(nlohmann::json::parse(sig.dump()).dump()));
        }
        // One mode cannot establish a cross-mode winner; differing
        // signatures make raw end-to-end TPS incomparable.
        if (rows.size() < 2 || signatures.size() != 1) {
            incomparableModels.insert(modelKey);
            continue;
        }
        Json best = rows.first();
        for (const Json &row : rows)
            if (row["overall_tps"].get<double>() > best["overall_tps"].get<double>())
                best = row;
        fastestByModel.insert(modelKey, best);
    }

    QHash<QString, QSet<QString>> backendRuntimeLanes;
    for (const auto &[path, backend, runtimeKey] : measuredModelPaths)
        backendRuntimeLanes[settings::favoriteModelKey(path) + QChar(0x1f) + backend].insert(runtimeKey);
    const auto activeRuntime = activeLlamaBinary();
    const QString activeRuntimeKey = activeRuntime ? runtimeIdentity(*activeRuntime) : QString();
    for (auto it = fastestByModel.cbegin(); it != fastestByModel.cend(); ++it) {
        if (!measuredModelPaths.contains(it.key()))
            continue;
        const auto &[modelPath, backend, runtimeKey] = measuredModelPaths.value(it.key());
        const QSet<QString> siblings = backendRuntimeLanes.value(settings::favoriteModelKey(modelPath) + QChar(0x1f) + backend);
        // Backend-level launch preferences cannot represent two builds of the
        // same backend: persist an unambiguous lane or the active build only.
        if (siblings.size() == 1 || runtimeKey == activeRuntimeKey)
            settings::setModelPerformanceTarget(modelPath, QString::fromStdString(it.value()["target"].get<std::string>()),
                                                backend);
    }

    QString selectedFastest;
    if (m_currentEntry) {
        const QString currentKey = settings::favoriteModelKey(m_currentEntry->path);
        const auto currentRuntime = activeLlamaBinary();
        const QString currentRuntimeKey = currentRuntime ? runtimeIdentity(*currentRuntime) : QStringLiteral("legacy");
        const QString backend = currentPerformanceBackend();
        const QString currentMeasurementKey = QStringLiteral("%1::%2::%3")
                                                  .arg(currentKey, backend.isEmpty() ? QStringLiteral("other") : backend,
                                                       currentRuntimeKey);
        std::optional<Json> currentFastest;
        if (fastestByModel.contains(currentMeasurementKey))
            currentFastest = fastestByModel.value(currentMeasurementKey);
        QString currentIncomparableKey = currentMeasurementKey;
        if (!currentFastest) {
            // Backward-compatible lane without a backend: use one unambiguous
            // legacy/other lane, never a concrete HIP/Vulkan/CPU sibling.
            QStringList legacyKeys;
            for (const QString &key : measurementOrder)
                if (fastestByModel.contains(key) && key.startsWith(currentKey + QStringLiteral("::"))) {
                    const QString b = QString::fromStdString(py::str(fastestByModel.value(key).value("benchmark_backend", Json(""))));
                    if (b.isEmpty() || b == QLatin1String("other"))
                        legacyKeys << key;
                }
            if (legacyKeys.size() == 1) {
                currentIncomparableKey = legacyKeys.first();
                currentFastest = fastestByModel.value(legacyKeys.first());
            }
        }
        if (currentFastest) {
            selectedFastest = QString::fromStdString((*currentFastest)["target"].get<std::string>());
            const int index = m_perfCombo->findText(selectedFastest);
            if (index >= 0) {
                if (m_perfCombo->currentIndex() != index) {
                    m_perfCombo->setCurrentIndex(index); // persists and refreshes via onPerfChanged
                } else {
                    settings::setPerformanceTarget(selectedFastest);
                    refreshCurrent = true;
                }
            }
            log(QStringLiteral("[Performance] Fastest measured mode for %1: %2 (%3 end-to-end tok/s); selected "
                               "automatically.")
                    .arg(m_currentEntry->name, selectedFastest,
                         tuning::pyFixed((*currentFastest)["overall_tps"].get<double>(), 2)));
        } else if (incomparableModels.contains(currentIncomparableKey)) {
            log(QStringLiteral("[Performance] No automatic fastest-mode selection for %1: measured workloads differed or "
                               "only one mode completed.")
                    .arg(m_currentEntry->name));
        }
    }
    if (refreshCurrent) {
        refreshSettingProfileSelector();
        refreshConfigPreview();
    }

    if (savedRows.isEmpty()) {
        m_status->showMessage(QStringLiteral("Performance test finished without a saved profile."));
        const QString detail =
            failedRows.isEmpty() ? QStringLiteral("Every profile failed.") : failedRows.mid(0, 12).join(QLatin1Char('\n'));
        showLongMessage(QStringLiteral("Performance test failed"), detail, QMessageBox::Warning);
        return;
    }
    QString status = result.stoppedEarly()
                         ? QString::fromUtf8("Performance test stopped — saved %1 profile(s)").arg(savedRows.size())
                         : QString::fromUtf8("Performance test complete — saved %1 profile(s)").arg(savedRows.size());
    if (!selectedFastest.isEmpty())
        status += QStringLiteral("; fastest mode selected: %1").arg(selectedFastest);
    m_status->showMessage(status);
    QString message;
    if (savedRows.size() == 1 && detailed) {
        const auto &[job, measured] = *detailed;
        const auto &winner = measured.winner();
        const auto &baseline = measured.baseline();
        const double improvement = (measured.score(winner) - 1.0) * 100.0;
        const Json *sc = py::get(job.metadata, "safe_context");
        const long long safeContext = (sc != nullptr && py::truthy(*sc)) ? py::toInt(*sc).value_or(0) : 0;
        QString validation;
        if (py::truthy(job.metadata.value("exact_trial", Json(false))))
            validation = QStringLiteral("\nReal context validation succeeded at %1 tokens (static safe estimate: %2).\n")
                             .arg(thousands(measured.desiredContext), thousands(safeContext));
        const QString selectionLine =
            selectedFastest == job.performanceTarget
                ? QStringLiteral("Fastest comparable measured mode: %1 (selected automatically).").arg(job.performanceTarget)
                : QStringLiteral("Only one comparable mode completed; no automatic mode selection.");
        message = QString::fromUtf8("Saved %1 for %2 at %3 context.\n%4\nWinner: %5\nThreads: %6 / batch threads: %7\n"
                                    "Batch / ubatch: %8 / %9\nMTP/draft n-max: %10\n\nPrompt processing: %11 → %12 tok/s\n"
                                    "n_decode: %13 → %14 tok/s\nMeasured end-to-end workload: %15 tok/s (%16%)\n\n"
                                    "Decision: %17\n%18\n")
                      .arg(settings::settingProfileLabel(settings::performanceProfileSlot(metaStr(job.metadata, "benchmark_backend"))),
                           job.performanceTarget, thousands(measured.desiredContext), validation, winner.candidate.label)
                      .arg(winner.candidate.threads)
                      .arg(winner.candidate.batchThreads)
                      .arg(winner.candidate.batch)
                      .arg(winner.candidate.ubatch)
                      .arg(winner.candidate.draftNMax ? QString::number(winner.candidate.draftNMax) : QStringLiteral("profile auto"))
                      .arg(tuning::pyFixed(baseline.promptTps(), 1), tuning::pyFixed(winner.promptTps(), 1),
                           tuning::pyFixed(baseline.generationTps(), 1), tuning::pyFixed(winner.generationTps(), 1),
                           tuning::pyFixed(winner.overallTps(), 1), signedFixed(improvement, 1), measured.reason,
                           selectionLine);
        if (result.stoppedEarly())
            message += result.stopReason + QLatin1Char('\n');
        message += QStringLiteral("This mode-specific profile remains editable under Expert settings.");
    } else {
        QStringList lines{QStringLiteral("Saved %1 independent performance profile(s).").arg(savedRows.size())};
        if (result.stoppedEarly())
            lines << result.stopReason;
        lines << QStringLiteral("Speeds below are the measured winning settings for every mode;")
              << QString::fromUtf8("★ marks a fastest mode only when workloads are identical.");
        int shownModes = 0;
        const QStringList targetOrder = tuning::listTargetNames();
        QStringList sortedKeys = measurementOrder;
        std::stable_sort(sortedKeys.begin(), sortedKeys.end(),
                         [](const QString &a, const QString &b) { return a.toCaseFolded() < b.toCaseFolded(); });
        for (const QString &modelKey : sortedKeys) {
            QList<Json> rows = modeMeasurements.value(modelKey);
            std::stable_sort(rows.begin(), rows.end(), [&targetOrder](const Json &a, const Json &b) {
                auto rank = [&targetOrder](const Json &r) {
                    const qsizetype i = targetOrder.indexOf(QString::fromStdString(py::str(r.value("target", Json("")))));
                    return i < 0 ? 999 : int(i);
                };
                return rank(a) < rank(b);
            });
            if (rows.isEmpty())
                continue;
            const QString label = QString::fromStdString(py::strOrEmpty(rows.first().value("runtime_label", Json(""))));
            lines << QString() << QString::fromUtf8("%1 · %2").arg(QString::fromStdString(py::str(rows.first().value("model_name", Json(modelKey.toStdString())))),
                                                                  label.isEmpty() ? QString::fromStdString(py::str(rows.first().value("benchmark_backend", Json(""))))
                                                                                  : label);
            const QString fastestTarget = fastestByModel.contains(modelKey)
                                              ? QString::fromStdString(py::str(fastestByModel.value(modelKey).value("target", Json(""))))
                                              : QString();
            for (const Json &row : rows) {
                if (shownModes >= 20)
                    break;
                const QString target = QString::fromStdString(py::str(row.value("target", Json(""))));
                const QString marker = (!fastestTarget.isEmpty() && target == fastestTarget) ? QString::fromUtf8("★")
                                                                                              : QStringLiteral(" ");
                lines << QStringLiteral("%1 %2: PP %3, n_decode %4, end-to-end %5 tok/s (ctx %6)")
                             .arg(marker, target, tuning::pyFixed(row["prompt_tps"].get<double>(), 1),
                                  tuning::pyFixed(row["decode_tps"].get<double>(), 1),
                                  tuning::pyFixed(row["overall_tps"].get<double>(), 1),
                                  thousands(row["context"].get<long long>()));
                ++shownModes;
            }
            if (!fastestTarget.isEmpty())
                lines << QStringLiteral("  Fastest comparable: %1").arg(fastestTarget);
            else
                lines << QStringLiteral("  No auto-selection: workloads differ or only one mode completed.");
            if (shownModes >= 20)
                break;
        }
        int totalModes = 0;
        for (const auto &rows : modeMeasurements)
            totalModes += int(rows.size());
        if (totalModes > shownModes)
            lines << QString::fromUtf8("\n… and %1 more mode result(s).").arg(totalModes - shownModes);
        if (!selectedFastest.isEmpty())
            lines << QStringLiteral("\nSelected model now uses the fastest measured mode: %1.").arg(selectedFastest);
        if (!failedRows.isEmpty()) {
            lines << QString() << QStringLiteral("Failed/skipped during measurement: %1").arg(failedRows.size());
            lines << failedRows.mid(0, 6);
        }
        message = lines.join(QLatin1Char('\n'));
    }
    showLongMessage(QStringLiteral("Performance test complete"), message);
}

void MainWindow::onPerformanceTuningFailed(const QString &message)
{
    finishPerformanceTuningUi();
    int savedCount = 0;
    for (const auto &item : m_benchmarkCheckpoints)
        savedCount += (item.saved && !item.failed) ? 1 : 0;
    const QString suffix =
        savedCount ? QStringLiteral(" %1 completed profile(s) were already checkpointed.").arg(savedCount) : QString();
    m_status->showMessage(QStringLiteral("Performance test failed.%1").arg(suffix));
    log(QStringLiteral("[Performance] Failed: %1.%2").arg(message, suffix));
    QMessageBox::warning(this, QStringLiteral("Performance test failed"), message + suffix);
}

void MainWindow::onPerformanceTuningCancelled()
{
    finishPerformanceTuningUi();
    int savedCount = 0;
    for (const auto &item : m_benchmarkCheckpoints)
        savedCount += (item.saved && !item.failed) ? 1 : 0;
    QString message;
    if (savedCount)
        message = QString::fromUtf8("Performance test cancelled — %1 completed profile(s) were already saved; only the "
                                    "active incomplete run was discarded.")
                      .arg(savedCount);
    else
        message = m_benchmarkRerunReset
                      ? QStringLiteral("Performance test cancelled after the rerun reset; no old measured run data was "
                                       "restored.")
                      : QStringLiteral("Performance test cancelled; previous settings preserved.");
    m_status->showMessage(message);
    log(QStringLiteral("[Performance] %1").arg(message));
}

void MainWindow::onPerformanceTuningThreadFinished()
{
    if (m_benchmarkThread)
        m_benchmarkThread->deleteLater();
    m_benchmarkThread = nullptr;
    m_benchmarkSuite.reset();
    m_benchmarkRerunReset = false;
    // The authoritative unlock after success, failure, or cancel.
    enableLaunchWhenIdle();
}

bool MainWindow::stopBenchmarkForQuit()
{
    if (!benchmarkRunning())
        return true;
    const auto reply = QMessageBox::question(this, QStringLiteral("Performance test still running"),
                                             QStringLiteral("Cancel the active performance test and quit AutoTuner?"),
                                             QMessageBox::Yes | QMessageBox::No, QMessageBox::No);
    if (reply != QMessageBox::Yes)
        return false;
    if (m_benchmarkSuite)
        m_benchmarkSuite->cancel();
    cancelAdvancedOptimization();
    QThread *thread = m_benchmarkThread;
    if (!thread->wait(20000)) {
        QMessageBox::warning(this, QStringLiteral("Performance test is still stopping"),
                             QStringLiteral("The benchmark server has not released its resources yet. Please wait a "
                                            "moment and try Quit again."));
        return false;
    }
    m_benchmarkThread = nullptr;
    thread->deleteLater();
    m_benchmarkSuite.reset();
    m_optimizer.reset();
    closeOptimizerProgress();
    finishPerformanceTuningUi();
    return true;
}

} // namespace autotuner::gui
