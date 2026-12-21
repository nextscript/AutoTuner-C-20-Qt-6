// MainWindow side of the advanced optimization (native-only): collects the
// current launch state on the GUI thread, prepares and runs the search on a
// worker, and adopts a confirmed result as a profile or for a single launch.
// A result is only used as "confirmed" while model files, build and hardware
// are the ones that were measured.

#include "gui/MainWindow.h"

#include "core/AppPaths.h"
#include "gui/GuiCommon.h"
#include "gui/LanguageUi.h"
#include "gui/OptimizerDialogs.h"
#include "gui/ExpertPanel.h"
#include "gui/PerformanceAnalysisDialog.h"
#include "hardware/HostProbes.h"
#include "launcher/BinaryResolver.h"
#include "llama/LlamaRuntime.h"
#include "report/OptimizerReport.h"
#include "tuning/CommandAdapt.h"
#include "tuning/ExpertValues.h"
#include "tuning/KvCacheTypes.h"
#include "tuning/OptimizerDetail.h"
#include "tuning/Placement.h" // pyFixed
#include "tuning/Preflight.h"

#include <QApplication>
#include <QClipboard>
#include <QComboBox>
#include <QCheckBox>
#include <QCryptographicHash>
#include <QDateTime>
#include <QDir>
#include <QFileDialog>
#include <QFileInfo>
#include <QInputDialog>
#include <QLineEdit>
#include <QMessageBox>
#include <QMutex>
#include <QPushButton>
#include <QSpinBox>
#include <QStatusBar>
#include <QThread>

namespace autotuner::gui {

namespace opt = tuning::opt;
using opt::detail::num;
using opt::detail::qs;
using opt::detail::str;

namespace {

QString t(const char *source)
{
    return gui::tr(QString::fromUtf8(source));
}

QString buildIdOf(const QString &binary)
{
    const QByteArray key = settings::normcase(settings::pyResolve(binary)).toUtf8();
    return QLatin1Char('b')
           + QString::fromLatin1(QCryptographicHash::hash(key, QCryptographicHash::Sha256).toHex().left(10));
}

const Json &member(const Json &o, const char *key)
{
    static const Json null = nullptr;
    const Json *v = o.is_object() ? py::get(o, key) : nullptr;
    return v != nullptr ? *v : null;
}

// Everything the worker needs; only values, no widgets.
struct OptimizerInputs {
    opt::SearchDefaults defaults;
    tuning::bench::BenchmarkRunnerOptions options; // without binary and system
    tuning::ComputeArgs compute;                   // without system
    QString activeBinary;
    hardware::SystemInfo activeSystem;
    QHash<QString, std::pair<std::optional<QString>, QString>> resolved; // option binary -> (binary, problem)

    QMutex mutex;
    QHash<QString, opt::BuildSpec> specs;
    std::optional<opt::OptimizerRequest> request; // of the last preview

    opt::BuildSpec spec(const PerformanceRuntimeOption &option)
    {
        const auto [binary, problem] = resolved.value(option.binary, {option.binary, QString()});
        const QString path = binary.value_or(option.binary);
        const QString id = buildIdOf(path);
        {
            QMutexLocker lock(&mutex);
            if (const auto it = specs.constFind(id); it != specs.constEnd())
                return *it;
        }
        opt::BuildSpec b;
        b.id = id;
        b.label = option.displayName;
        b.current = settings::normcase(path) == settings::normcase(activeBinary);
        b.options = options;
        b.options.runtimeBinary = path;
        b.incompatible = problem;
        try {
            b.version = llama::probeBuildInfo(path);
            const hardware::SystemInfo system = b.current ? activeSystem : hardware::detectSystem(path);
            b.options.system = system;
            b.backend = settings::performanceBackendLabel(benchmarkBackendKey(path, system, option.displayName));
            b.compute = compute;
            b.compute->system = system;
            b.compute->moeRuntime = tuning::probeMoeStreamingRuntime(path, compute.model, system);
            b.compute->runtimeBuild = tuning::recurrentReplayRuntimeBuild(path, compute.model);
            auto check = [&b](bool allowed, const QString &message) {
                if (!allowed && b.incompatible.isEmpty())
                    b.incompatible = message;
            };
            const auto *draft = options.draftModel ? &*options.draftModel : nullptr;
            const auto profileCheck = tuning::checkProfileBuild(options.profile, path);
            check(profileCheck.allowed, profileCheck.message);
            const auto modelCheck = tuning::checkModelBuild(options.model, path);
            check(modelCheck.allowed, modelCheck.message);
            const auto draftCheck = tuning::checkDraftModelBuild(draft, path, &options.model);
            check(draftCheck.allowed, draftCheck.message);
            check(!tuning::gemmaDraftNeedsIkFork(options.model.name, options.enableSpeculative, path),
                  QStringLiteral("the build is too old for the selected draft model"));
        } catch (const std::exception &exc) {
            if (b.incompatible.isEmpty())
                b.incompatible = QString::fromUtf8(exc.what());
        }
        QMutexLocker lock(&mutex);
        specs.insert(id, b);
        return b;
    }

    opt::OptimizerRequest build(const OptimizerSetup &s)
    {
        opt::OptimizerRequest r;
        r.mode = s.mode;
        r.goal = s.goal;
        r.targetTps = s.targetTps;
        r.minCtxPerSlot = s.minCtxPerSlot;
        r.vramReserveMib = s.vramReserveMib;
        r.maxRamPercent = s.maxRamPercent;
        r.allowedCacheK = s.allowedCacheK;
        r.allowedCacheV = s.allowedCacheV;
        r.locks = s.locks;
        r.budgetS = s.budgetMinutes * 60.0;
        r.loads = s.loads;
        r.testPriority = s.testPriority;
        r.testLoadModes = s.testLoadModes;
        r.defaults = defaults;
        for (const PerformanceRuntimeOption &o : s.builds)
            r.builds << spec(o);
        return r;
    }
};

} // namespace

// The launch state of the current selection, exactly as the Launch button
// would use it.
tuning::bench::BenchmarkRunnerOptions MainWindow::optimizerLaunchOptions(const gguf::ModelEntry &selected,
                                                                         const profiles::ModelProfile &profile,
                                                                         const tuning::TunedConfig &cfg) const
{
    tuning::bench::BenchmarkRunnerOptions o;
    o.model = selected;
    applySavedEngram(o.model);
    applySavedLoras(o.model);
    o.profile = profile;
    o.baseConfig = cfg;
    if (!visionEnabled() || (cfg.adaptiveMemory && cfg.memoryDisableVision))
        o.model.mmproj.reset();
    const bool draftAllowed = !(cfg.adaptiveMemory && cfg.memoryDisableDraft);
    o.enableSpeculative = draftEnabled() && draftAllowed;
    if (o.enableSpeculative)
        o.draftModel = m_currentDraft;
    o.enableNgram = m_chkNgram->isChecked() && m_chkNgram->isEnabled() && draftAllowed;
    o.useThinking = m_chkThinking->isChecked() && m_chkThinking->isEnabled();
    o.enablePromptCache = m_chkPromptCache->isChecked() && m_chkPromptCache->isEnabled() && cfg.promptCacheRamMib != 0;
    o.promptCacheRamMib = cfg.promptCacheRamMib;
    if (m_system) {
        o.physicalCores = m_system->cpuCoresPhysical;
        o.logicalCores = m_system->cpuCoresLogical;
    }
    return o;
}

void MainWindow::startAdvancedOptimization(bool presetTargetSpeed)
{
    if (!m_currentEntry || !m_system || benchmarkRunning() || !m_servers.isEmpty())
        return; // startPerformanceTuning() has explained these cases
    const gguf::ModelEntry entry = *m_currentEntry;
    const profiles::ModelProfile profile = profileFor(entry);
    if (expertOpen())
        m_expertPanel->flushPendingSave();
    const auto base = effectiveConfig(entry, profile);
    if (!base) {
        QMessageBox::warning(this, t("Advanced optimization"), m_configError);
        return;
    }
    const QString target = currentPerformanceTargetName();
    auto inputs = std::make_shared<OptimizerInputs>();
    inputs->defaults = opt::SearchDefaults::load();
    inputs->options = optimizerLaunchOptions(entry, profile, *base);
    inputs->compute = autoComputeArgs(entry, profile, Json::object(), target);
    inputs->compute.model = inputs->options.model;
    inputs->activeSystem = *m_system;

    // The build the Launch button would use is the reference.
    const std::optional<Json> optimized = optimizedProfile(entry);
    const QString storedBinary = optimized ? str(*optimized, "binary") : QString();
    const bool windows = launcher::ResolverContext::native().windows;
    const QString selectedBinary = resolveBinary(profile, inputs->options.enableSpeculative, entry.name);
    inputs->activeBinary =
        !storedBinary.isEmpty() && launcher::isRunnableBinary(storedBinary, windows) ? storedBinary : selectedBinary;
    try {
        const auto &o = inputs->options;
        if (const auto b = launcher::findCompatibleModelServer(o.model, &profile, inputs->activeBinary, resolverContext()))
            inputs->activeBinary = *b;
        if (const auto b = launcher::findCompatibleDraftServer(o.draftModel ? &*o.draftModel : nullptr, inputs->activeBinary,
                                                               resolverContext()))
            inputs->activeBinary = *b;
        if (settings::normcase(inputs->activeBinary) != settings::normcase(selectedBinary))
            inputs->activeSystem = hardware::detectSystem(inputs->activeBinary);
    } catch (const std::exception &exc) {
        log(QStringLiteral("[Optimization] Build check: %1").arg(QString::fromUtf8(exc.what())));
    }

    OptimizerSetupContext c;
    c.modelName = entry.name;
    c.ctx = base->ctx;
    c.parallel = std::max<long long>(1, base->nParallel);
    c.cacheK = base->cacheK;
    c.cacheV = base->cacheV;
    c.defaults = inputs->defaults;
    c.hasGpu = !m_system->gpus.isEmpty();
    c.windows = windows;
    const auto help = llama::probeHelpText(inputs->activeBinary);
    const auto kvCaps = help ? llama::parseKvCacheCapabilities(*help) : llama::KvCacheCapabilities{};
    c.kvTypesK = tuning::availableKvTypes(expertKvQuantOptions(), kvCaps, m_system->runtimeBackends(), true);
    c.kvTypesV = tuning::availableKvTypes(expertKvQuantOptions(), kvCaps, m_system->runtimeBackends(), false);
    for (const PerformanceRuntimeOption &o : performanceRuntimeOptions()) {
        inputs->resolved.insert(o.binary, resolveSelectedBenchmarkRuntime(o, profile));
        if (settings::normcase(settings::pyResolve(o.binary)) == settings::normcase(settings::pyResolve(inputs->activeBinary)))
            c.builds.prepend(o);
        else
            c.builds.append(o);
    }
    if (c.builds.isEmpty()
        || settings::normcase(settings::pyResolve(c.builds.first().binary))
               != settings::normcase(settings::pyResolve(inputs->activeBinary))) {
        PerformanceRuntimeOption o;
        o.binary = inputs->activeBinary;
        o.displayName = QFileInfo(o.binary).dir().dirName();
        o.active = true;
        c.builds.prepend(o);
    }

    // Where each value comes from. Values the user set are protected.
    const auto automatic = buildAutoConfig(entry, profile, Json::object(), target);
    const auto snapshot = settings::getSettingProfileSnapshot(entry.name, entry.path, target, currentSettingProfileSlot(),
                                                              currentDrafterProfileKey());
    const QString source = snapshot ? str(*snapshot, "source").toLower() : QString();
    const bool measured = source.startsWith(QLatin1String("measured-")) || source.startsWith(QLatin1String("optimizer-"));
    const QMap<QString, QString> values = opt::configuredSettings(*base);
    const QMap<QString, QString> autoValues = automatic ? opt::configuredSettings(*automatic) : values;
    const QStringList inExtras = opt::parametersInArguments(base->extraCliFlags);
    const QStringList inProfile = opt::parametersInArguments(profile.extraArgs);
    const QMap<QString, QString> extraValues = opt::effectiveSettings(base->extraCliFlags);
    const QMap<QString, QString> profileValues = opt::effectiveSettings(profile.extraArgs);
    for (const QString &key : opt::parameterKeys()) {
        opt::ParameterLock l{key, values.value(key), QStringLiteral("Automatic")};
        if (inExtras.contains(key)) {
            l.value = extraValues.value(key, l.value);
            l.origin = QStringLiteral("Extra CLI flags");
            c.presetLocks.insert(key);
        } else if (inProfile.contains(key)) {
            l.value = profileValues.value(key, l.value);
            l.origin = QStringLiteral("Model profile");
        } else if (snapshot && values.value(key) != autoValues.value(key)
                   && values.value(key) != QLatin1String(tuning::kMoeModeNative)) { // left to llama.cpp, not set by the user
            l.origin = measured ? QStringLiteral("Measured profile") : QStringLiteral("Expert settings");
            if (!measured)
                c.presetLocks.insert(key);
        }
        if (!l.value.isEmpty())
            c.locks << l;
    }

    const opt::OptimizerRunner::Hooks hooks = m_optimizerHooks;
    auto planner = [inputs, hooks](const OptimizerSetup &s) {
        OptimizerPreview p;
        const opt::OptimizerRequest request = inputs->build(s);
        opt::OptimizerRunner runner(request, hooks);
        p.plan = runner.plan();
        for (const auto &b : request.builds)
            p.buildLabels.insert(b.id, b.label);
        if (p.plan.conflicts.isEmpty())
            if (const auto old = opt::OptimizerStore::resumable(runner.identityKey()))
                p.resumableSince = QDateTime::fromString(str(*old, "started_at"), Qt::ISODate)
                                       .toString(QStringLiteral("yyyy-MM-dd HH:mm"));
        QMutexLocker lock(&inputs->mutex);
        inputs->request = request;
        return p;
    };
    auto describer = [inputs](const PerformanceRuntimeOption &o) {
        const opt::BuildSpec b = inputs->spec(o);
        if (!b.incompatible.isEmpty())
            return trFormatted(QStringLiteral("incompatible: %1").arg(b.incompatible));
        QStringList parts;
        for (const QString &v : {b.version, b.backend})
            if (!v.isEmpty())
                parts << v;
        const auto text = llama::probeHelpText(b.options.runtimeBinary);
        const QSet<QString> flags = text ? llama::parseHelpFlags(*text) : QSet<QString>{};
        if (llama::moeCacheCapabilitiesFromFlags(flags).deviceCache)
            parts << QStringLiteral("MoE cache");
        if (llama::moeCacheCapabilitiesFromFlags(flags).cacheFit)
            parts << QStringLiteral("--moe-cache-fit");
        if (flags.contains(QStringLiteral("--spec-type")))
            parts << QStringLiteral("MTP / draft");
        return parts.join(QStringLiteral(", "));
    };
    OptimizerSetupDialog setup(c, planner, describer, this);
    if (presetTargetSpeed) {
        setup.targetCheck->setChecked(true);
        setup.targetSpin->setFocus();
        setup.targetSpin->selectAll();
    }
    if (setup.exec() != QDialog::Accepted)
        return;
    std::optional<opt::OptimizerRequest> request;
    {
        QMutexLocker lock(&inputs->mutex);
        request = inputs->request;
    }
    if (!request)
        return;
    runAdvancedOptimization(std::make_shared<opt::OptimizerRunner>(*request, hooks), setup.resumeRequested());
}

void MainWindow::runAdvancedOptimization(const std::shared_ptr<opt::OptimizerRunner> &runner, bool resume)
{
    const QString modelName = runner->request().builds.first().options.model.name;
    auto *dialog = new OptimizerProgressDialog(modelName, this);
    connect(dialog, &OptimizerProgressDialog::cancelRequested, this, &MainWindow::cancelAdvancedOptimization);
    m_optimizer = runner;
    m_optimizerDialog = dialog;
    QPointer<MainWindow> self(this);
    runner->setProgress([self](const opt::OptimizerProgress &p) {
        QMetaObject::invokeMethod(qApp, [self, p] {
            if (!self)
                return;
            if (self->m_optimizerDialog)
                self->m_optimizerDialog->updateProgress(p);
            self->m_status->showMessage(trFormatted(p.message));
        }, Qt::QueuedConnection);
    });
    // Worker thread: the file is replaced atomically, no widget is touched.
    runner->setCheckpoint([](const Json &record) { opt::OptimizerStore::save(record); });
    QThread *thread = QThread::create([self, runner, resume] {
        Json record;
        QString error;
        try {
            if (resume)
                if (const auto old = opt::OptimizerStore::resumable(runner->identityKey()))
                    runner->resumeFrom(*old);
            record = runner->run();
            QString saveError;
            if (!opt::OptimizerStore::save(record, &saveError))
                QMetaObject::invokeMethod(qApp, [self, saveError] {
                    if (self)
                        self->log(QStringLiteral("[Warning] Optimization result not stored: ") + saveError);
                }, Qt::QueuedConnection);
            opt::OptimizerStore::prune();
        } catch (const std::exception &exc) {
            error = QString::fromUtf8(exc.what());
        }
        QMetaObject::invokeMethod(qApp, [self, runner, record, error] {
            if (self)
                self->onAdvancedOptimizationFinished(runner, record, error);
        }, Qt::QueuedConnection);
    });
    thread->setObjectName(QStringLiteral("advanced-optimization"));
    connect(thread, &QThread::finished, this, &MainWindow::onPerformanceTuningThreadFinished);
    m_benchmarkThread = thread;
    setBenchmarkControlsLocked(true);
    log(QStringLiteral("[Optimization] Started for %1 (%2, %3 build(s), %4 min).")
            .arg(modelName, opt::searchModeName(runner->request().mode))
            .arg(runner->request().builds.size())
            .arg(tuning::pyFixed(runner->request().budgetS / 60.0, 0)));
    dialog->show();
    thread->start();
}

void MainWindow::cancelAdvancedOptimization()
{
    if (m_optimizer)
        m_optimizer->cancel();
}

void MainWindow::closeOptimizerProgress()
{
    if (OptimizerProgressDialog *dialog = m_optimizerDialog) {
        m_optimizerDialog = nullptr;
        dialog->markFinished();
        dialog->close();
        dialog->deleteLater();
    }
}

void MainWindow::onAdvancedOptimizationFinished(const std::shared_ptr<opt::OptimizerRunner> &runner, const Json &record,
                                                const QString &error)
{
    if (runner != m_optimizer)
        return; // the application is closing
    closeOptimizerProgress();
    m_optimizer.reset();
    setBenchmarkControlsLocked(false);
    if (!error.isEmpty()) {
        log(QStringLiteral("[Optimization] Failed: %1").arg(error));
        QMessageBox::warning(this, t("Advanced optimization"), trFormatted(error));
        return;
    }
    const QString status = str(record, "status");
    log(QStringLiteral("[Optimization] Finished (%1). %2").arg(status, str(record, "recommended_reason")));
    m_status->showMessage(status == QLatin1String("cancelled") ? trFormatted(str(record, "status_reason"))
                                                               : t("The advanced optimization has finished."));
    showOptimizerResult(record, runner->configOf(report::optimizerRecommendedId(record)));
}

// ---------------------------------------------------------------------------
// Result

void MainWindow::showOptimizerResult(const Json &record, std::optional<tuning::TunedConfig> config)
{
    QString problem;
    const Json *best = report::optimizerCandidate(record, report::optimizerRecommendedId(record));
    if (best != nullptr && !config) {
        // A stored run: credentials were never written to the file.
        config = opt::relaunchConfigFromJson(member(*best, "config"));
        if (config->extraCliFlags.join(QLatin1Char(' ')).contains(QLatin1String("<redacted>"))) {
            config.reset();
            problem = QStringLiteral("The stored run does not contain the removed credentials. Run the optimization again to "
                                     "start or save this result.");
        }
    }
    auto *dialog = new OptimizerResultDialog(record, problem, this);
    dialog->setAttribute(Qt::WA_DeleteOnClose);
    dialog->setModal(false);
    connect(dialog, &OptimizerResultDialog::saveRequested, this, [this, dialog, config] {
        if (config && saveOptimizedProfile(dialog->record(), *config, dialog))
            dialog->saveButton->setEnabled(false);
    });
    connect(dialog, &OptimizerResultDialog::launchRequested, this, [this, dialog, config] {
        if (!config)
            return;
        const auto meta = optimizedLaunchData(dialog->record(), *config, dialog);
        if (!meta)
            return;
        m_launchOnce = *meta;
        launchServer();
        m_launchOnce.reset();
    });
    connect(dialog, &OptimizerResultDialog::copyRequested, this, [this, dialog] {
        const Json *c = report::optimizerCandidate(dialog->record(), report::optimizerRecommendedId(dialog->record()));
        QStringList command;
        for (const auto &a : member(*c, "command"))
            command << qs(a.get<std::string>());
        auto replace = [&command](const QStringList &flags, const QString &value) {
            for (qsizetype i = 0; i + 1 < command.size(); ++i)
                if (flags.contains(command[i]))
                    command[i + 1] = value;
        };
        replace({QStringLiteral("--port")}, QString::number(m_basePort));
        replace({QStringLiteral("-a"), QStringLiteral("--alias")}, cleanModelName(str(dialog->record(), "model_name")));
        QApplication::clipboard()->setText(opt::quotedCommand(opt::redactedArguments(command)));
        m_status->showMessage(t("Command copied. Credentials are replaced by placeholders."), 6000);
    });
    connect(dialog, &OptimizerResultDialog::exportRequested, this, [this, dialog] {
        const QString suggested = appDataDir() + QStringLiteral("/reports/optimization-%1.html").arg(str(dialog->record(), "run_id"));
        const QString path = QFileDialog::getSaveFileName(dialog, t("Export report"), suggested, QStringLiteral("HTML (*.html)"));
        if (path.isEmpty())
            return;
        QString error;
        const QString written = report::writeOptimizerReport(dialog->record(), path,
                                                             [](const QString &s) { return trFormatted(s); }, &error);
        if (written.isEmpty()) {
            QMessageBox::warning(dialog, t("Export report"), trFormatted(error));
            return;
        }
        log(QStringLiteral("[Optimization] Report: ") + QDir::toNativeSeparators(written));
        m_status->showMessage(t("Report saved."), 6000);
    });
    connect(dialog, &OptimizerResultDialog::discardRequested, this, [dialog] {
        if (QMessageBox::question(dialog, t("Discard"), t("Delete this result and its measurements? Your profiles stay unchanged."),
                                  QMessageBox::Yes | QMessageBox::No, QMessageBox::No)
            != QMessageBox::Yes)
            return;
        opt::OptimizerStore::remove(str(dialog->record(), "run_id"));
        dialog->close();
    });
    dialog->show();
}

// What a later launch needs: the configuration, the build and the identity of
// everything that was measured. nullopt: not usable now (already explained).
std::optional<Json> MainWindow::optimizedLaunchData(const Json &record, const tuning::TunedConfig &config, QWidget *parent)
{
    const Json *best = report::optimizerCandidate(record, report::optimizerRecommendedId(record));
    if (best == nullptr || str(*best, "state") != QLatin1String("confirmed"))
        return std::nullopt;
    if (!m_currentEntry || !m_system || m_currentEntry->path != str(record, "model_path")) {
        QMessageBox::information(parent, t("Advanced optimization"),
                                 t("Select the measured model in the main window first."));
        return std::nullopt;
    }
    if (benchmarkRunning()) {
        QMessageBox::information(parent, t("Advanced optimization"), t("A performance test is still running."));
        return std::nullopt;
    }
    const QString buildId = str(*best, "build");
    QString binary, label;
    for (const auto &b : member(member(record, "request"), "builds"))
        if (str(b, "id") == buildId) {
            binary = str(b, "binary");
            label = str(b, "label");
        }
    Json meta = Json::object();
    meta["run_id"] = str(record, "run_id").toStdString();
    meta["candidate"] = str(*best, "id").toStdString();
    meta["binary"] = binary.toStdString();
    meta["build"] = buildId.toStdString();
    meta["build_label"] = label.toStdString();
    meta["effective"] = member(*best, "effective");
    meta["memory"] = member(*best, "memory");
    if (const Json &fit = member(*best, "moe_fit"); fit.is_object())
        meta["moe_fit"] = fit; // what llama.cpp picked in the confirmed test
    meta["config"] = opt::relaunchConfig(config).toJson();
    meta["identity"] = member(record, "identity");

    QApplication::setOverrideCursor(Qt::WaitCursor);
    const QStringList changed = optimizedChanges(meta, *m_currentEntry, binary);
    QApplication::restoreOverrideCursor();
    if (!changed.isEmpty()) {
        QStringList names;
        for (const QString &c : changed)
            names << trFormatted(c);
        QMessageBox::warning(parent, t("Advanced optimization"),
                             t("This result is no longer confirmed. Changed since the measurement: %1. Run the optimization "
                               "again.")
                                 .arg(names.join(QStringLiteral(", "))));
        return std::nullopt;
    }
    QStringList points;
    const Json &comparison = member(record, "comparison");
    if (member(comparison, "kv_changed") == true)
        points << t("The KV cache type changes. This can affect the answer quality, which was not measured.");
    if (member(comparison, "build_changed") == true)
        points << t("The result uses another llama-server build: %1").arg(label);
    if (!points.isEmpty()
        && QMessageBox::question(parent, t("Advanced optimization"),
                                 points.join(QLatin1Char('\n')) + QStringLiteral("\n\n") + t("Continue?"),
                                 QMessageBox::Yes | QMessageBox::No, QMessageBox::No)
               != QMessageBox::Yes)
        return std::nullopt;
    return meta;
}

bool MainWindow::saveOptimizedProfile(const Json &record, const tuning::TunedConfig &config, QWidget *parent)
{
    const auto meta = optimizedLaunchData(record, config, parent);
    if (!meta)
        return false;
    const gguf::ModelEntry entry = *m_currentEntry;
    const QString target = currentPerformanceTargetName();
    const QString drafter = currentDrafterProfileKey();
    const Json bank = settings::getSettingProfileBank(entry.name, entry.path, target);
    const Json &names = member(bank, "names");
    QString slot;
    QStringList occupied;
    for (const QString &s : settings::customProfileSlots()) {
        if (!settings::hasSettingProfileSnapshot(entry.name, entry.path, target, s, drafter)) {
            slot = s;
            break;
        }
        occupied << str(names, s.toUtf8().constData(), s);
    }
    bool ok = false;
    if (slot.isEmpty()) {
        const QString choice = QInputDialog::getItem(parent, t("Save as new profile"),
                                                     t("All custom profiles are in use. Replace which one?"), occupied, 0, false, &ok);
        if (!ok)
            return false;
        slot = settings::customProfileSlots()[occupied.indexOf(choice)];
    }
    const QString name = QInputDialog::getText(parent, t("Save as new profile"), t("Profile name:"), QLineEdit::Normal,
                                               t("Optimized") + QLatin1Char(' ')
                                                   + QDate::currentDate().toString(Qt::ISODate),
                                               &ok)
                             .trimmed();
    if (!ok)
        return false;

    tuning::TunedConfig editable = opt::relaunchConfig(config);
    if (editable.pleResidentInRam) { // decided again when a user edits the profile
        editable.pleResidentInRam = false;
        editable.loadMode = QStringLiteral("auto");
        editable.noMmap = false;
    }
    Json snapshot = Json::object();
    snapshot["mode"] = "manual";
    snapshot["pins"] = Json::object();
    snapshot["values"] = expertValuesFromCfg(editable);
    snapshot["source"] = "optimizer-confirmed";
    snapshot["saved_at"] = QDateTime::currentDateTime().toString(Qt::ISODate).toStdString();
    snapshot["optimizer"] = *meta;
    if (!settings::setSettingProfileSnapshot(entry.name, entry.path, target, slot, snapshot, drafter, true,
                                             currentPerformanceBackend())) {
        QMessageBox::warning(parent, t("Save as new profile"), t("The profile could not be saved."));
        return false;
    }
    if (!name.isEmpty())
        settings::renameCustomSettingProfile(entry.name, entry.path, target, slot, name);
    refreshSettingProfileSelector();
    if (expertOpen())
        loadExpertPanel(entry, profileFor(entry));
    else
        refreshConfigPreview();
    log(QStringLiteral("[Optimization] Saved as profile \"%1\" for %2 [%3].").arg(name, entry.name, target));
    m_status->showMessage(t("Profile saved and selected."), 6000);
    return true;
}

// ---------------------------------------------------------------------------
// Launch

std::optional<Json> MainWindow::optimizedProfile(const gguf::ModelEntry &entry) const
{
    const auto snapshot = settings::getSettingProfileSnapshot(entry.name, entry.path, currentPerformanceTargetName(),
                                                              currentSettingProfileSlot(), currentDrafterProfileKey());
    if (!snapshot)
        return std::nullopt;
    const Json &meta = member(*snapshot, "optimizer");
    return member(meta, "config").is_object() ? std::optional<Json>(meta) : std::nullopt;
}

// Differences between the measured and the present model files, build and
// hardware (English source texts, empty = still confirmed).
QStringList MainWindow::optimizedChanges(const Json &meta, const gguf::ModelEntry &entry, const QString &binary) const
{
    const QString buildId = str(meta, "build");
    if (binary.isEmpty() || !QFileInfo::exists(binary)
        || settings::normcase(settings::pyResolve(binary)) != settings::normcase(settings::pyResolve(str(meta, "binary"))))
        return {QStringLiteral("llama-server build")};
    const auto options =
        optimizerLaunchOptions(entry, profileFor(entry), opt::relaunchConfigFromJson(member(meta, "config")));
    Json now = Json::object();
    now["model"] = opt::modelIdentity(options);
    now["builds"] = Json::object();
    now["builds"][buildId.toStdString()] =
        m_optimizerHooks.buildFingerprint ? m_optimizerHooks.buildFingerprint(binary) : opt::buildFingerprint(binary);
    now["hardware"] = opt::hardwareIdentity(*m_system, m_optimizerHooks.driver ? m_optimizerHooks.driver()
                                                                               : hardware::gpuDriverVersion());
    QStringList changed = opt::identityDifferences(member(meta, "identity"), now, buildId);
    // Another backend may name the same cards differently; the build itself is checked above.
    if (changed.contains(QStringLiteral("hardware or driver"))) {
        const Json &was = member(member(meta, "identity"), "hardware");
        bool same = true;
        for (const char *key : {"os", "cpu", "physical_cores", "logical_cores", "ram_gb", "driver"})
            same = same && member(was, key) == member(now["hardware"], key);
        const Json &a = member(was, "gpus"), &b = member(now["hardware"], "gpus");
        same = same && a.is_array() && b.is_array() && a.size() == b.size();
        for (size_t i = 0; same && i < a.size(); ++i)
            same = std::abs(num(a[i], "vram_mb") - num(b[i], "vram_mb")) <= 0.03 * num(a[i], "vram_mb");
        if (same)
            changed.removeAll(QStringLiteral("hardware or driver"));
    }
    return changed;
}

// "" when the memory that the measured run needed is free again.
QString MainWindow::optimizedMemoryProblem(const Json &meta) const
{
    if (!m_system)
        return {};
    const Json &memory = member(meta, "memory");
    const Json &devices = member(memory, "devices");
    if (devices.is_array())
        for (size_t i = 0; i < devices.size() && qsizetype(i) < m_system->gpus.size(); ++i) {
            const double needed = num(devices[i], "start_free_mb") - num(devices[i], "min_free_mb");
            const double freeNow = double(m_system->gpus[qsizetype(i)].freeVramMb);
            if (devices.size() == size_t(m_system->gpus.size()) && needed > 0 && freeNow > 0 && freeNow < needed)
                return t("%1: the confirmed run needed %2 MiB VRAM, only %3 MiB are free now.")
                    .arg(str(devices[i], "name"))
                    .arg((long long)needed)
                    .arg((long long)freeNow);
        }
    return {};
}

} // namespace autotuner::gui
