// Port of qt_launcher.MainWindow: multi-server registry — launch (llama-server,
// DiffusionGemma server, single-shot diffusion CLI), GPU balancing, port
// assignment, stop / stop all, switcher combo, crash polling, /health and
// /slots probes.

#include "gui/MainWindow.h"

#include "control/ControlCatalogue.h"
#include "gguf/LoraAdapters.h"
#include "gui/ExpertPanel.h"
#include "gui/GuiCommon.h"
#include "gui/LanguageUi.h"
#include "gui/TerminalProcess.h"
#include "launcher/ArgParse.h"
#include "hardware/HostProbes.h"
#include "core/AppPaths.h"
#include "llama/LlamaRuntime.h"
#include "tuning/CommandAdapt.h"
#include "tuning/CommandBuilder.h"
#include "tuning/KvCacheTypes.h"
#include "tuning/MoeDiskCache.h"
#include "tuning/Placement.h"
#include "tuning/Preflight.h"

#include <QCheckBox>
#include <QComboBox>
#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QHostAddress>
#include <QHostInfo>
#include <QInputDialog>
#include <QLineEdit>
#include <QMessageBox>
#include <QPushButton>
#include <QSpinBox>
#include <QSplitter>
#include <QStackedWidget>
#include <QStandardPaths>
#include <QStatusBar>
#include <QTcpServer>
#include <QTimer>

#include <algorithm>
#include <numeric>

namespace autotuner::gui {

namespace {

constexpr double kSafetyGb = 1.0;

double gpuFootprintGb(const tuning::TunedConfig &cfg)
{
    return cfg.estimatedModelVramGb + cfg.kvVramGb + cfg.visionVramGb + cfg.draftVramGb + cfg.loraVramGb
           + cfg.runtimeVramOverheadGb + cfg.computeVramGb + cfg.batchVramOverheadGb + cfg.recurrentStateVramGb;
}

QString f1(double v)
{
    return tuning::pyFixed(v, 1);
}

// _redacted_command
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

QString pyBool(bool b)
{
    return b ? QStringLiteral("True") : QStringLiteral("False");
}

QString pyReprStr(const QString &s)
{
    return launcher::pyStrRepr(s);
}

bool binaryAvailable(const QString &binary)
{
#ifdef Q_OS_WIN
    const bool windows = true;
#else
    const bool windows = false;
#endif
    return launcher::isRunnableBinary(binary, windows) || !QStandardPaths::findExecutable(binary).isEmpty();
}

} // namespace

void MainWindow::enableLaunchWhenIdle()
{
    // _enable_launch_when_ocr_idle: an exclusive benchmark or OCR job keeps Launch off.
    const bool active = ocrActive() || benchmarkRunning() || !m_benchmarkLockedStates.isEmpty();
    m_btnLaunch->setEnabled(!active);
    updateBenchmarkButton();
}

void MainWindow::pruneDeadServers()
{
    QList<std::shared_ptr<ServerRecord>> live, dead;
    for (const auto &s : m_servers) {
        if (s->proc && s->proc->isRunning())
            live << s;
        else
            dead << s;
    }
    m_servers = live;
    for (const auto &s : dead) {
        const auto code = s->proc ? s->proc->returnCode() : std::nullopt;
        const QString shown = code ? QString::number(*code) : QStringLiteral("None");
        failControlRecord(*s, QStringLiteral("llama-server exited while loading the requested model (code %1).").arg(shown));
        if (s == m_ocrServerRecord) {
            if (s->ocrStarted && m_ocrWorkerRunner)
                m_ocrWorkerRunner->cancel();
            else
                failPendingOcr(s, QStringLiteral("llama-server exited while loading the OCR model (code %1).").arg(shown));
        }
    }
}

int MainWindow::nextFreePort(const QString &host, int base) const
{
    QSet<int> used;
    for (const auto &s : m_servers)
        used.insert(s->port);
    const QString probeHost = (host == QLatin1String("0.0.0.0") || host.isEmpty()) ? QStringLiteral("127.0.0.1") : host;
    QHostAddress address(probeHost);
    bool resolvable = !address.isNull();
    if (!resolvable) {
        const QHostInfo info = QHostInfo::fromName(probeHost);
        for (const QHostAddress &a : info.addresses())
            if (a.protocol() == QAbstractSocket::IPv4Protocol) {
                address = a;
                resolvable = true;
                break;
            }
    }
    auto busy = [&](int p) {
        if (used.contains(p))
            return true;
        if (!resolvable || p < 0 || p > 65535)
            return true;
        QTcpServer probe;
        // Qt binds Windows listeners with SO_EXCLUSIVEADDRUSE, matching
        // Python's exclusive probe (a taken port is reported busy).
        const bool ok = probe.listen(address, quint16(p));
        probe.close();
        return !ok;
    };
    int port = base;
    for (int i = 0; i < 64; ++i) {
        if (!busy(port))
            return port;
        ++port;
    }
    return base;
}

std::pair<std::optional<hardware::GpuInfo>, std::optional<QString>>
MainWindow::chooseGpuForLaunch(const tuning::TunedConfig &cfg, const QString &runtimeBinary)
{
    try {
        const hardware::SystemInfo fresh =
            hardware::detectSystem(runtimeBinary.isEmpty() ? activeLlamaBinary().value_or(QString()) : runtimeBinary);
        if (!fresh.gpus.isEmpty())
            m_system = fresh;
    } catch (const std::exception &exc) {
        log(QStringLiteral("[Balance] Live GPU re-detect failed (%1); using cached info.").arg(QString::fromStdString(exc.what())));
    }
    if (!m_system || m_system->gpus.isEmpty())
        return {std::nullopt, std::nullopt};
    const double footprint = gpuFootprintGb(cfg);
    const double need = footprint + kSafetyGb;
    const auto &gpus = m_system->gpus;
    if (gpus.size() == 1) {
        const auto &g = gpus.first();
        if (cfg.fullOffload && g.freeVramGb() < need) {
            if (g.freeVramGb() >= footprint) {
                log(QString::fromUtf8("[Balance] %1: full-offload footprint %2 GB fits in %3 GB free (compute-buffer margin "
                                      "%4 GB tight) — proceeding.")
                        .arg(g.name, f1(footprint), f1(g.freeVramGb()), f1(kSafetyGb)));
                return {std::nullopt, std::nullopt};
            }
            return {std::nullopt,
                    QString::fromUtf8("Not enough free VRAM on %1: needs ≈%2 GB (model %3 fully on GPU + %4 GB "
                                      "headroom), only %5 GB free.\n\nStop a running server to free memory, or pick a "
                                      "smaller model / lower context, or lower the context in Expert mode so some layers "
                                      "spill to CPU.")
                        .arg(g.name, f1(need), f1(footprint), tuning::pyFixed(kSafetyGb, 0), f1(g.freeVramGb()))};
        }
        return {std::nullopt, std::nullopt};
    }
    QList<hardware::GpuInfo> ranked = gpus;
    std::stable_sort(ranked.begin(), ranked.end(),
                     [](const hardware::GpuInfo &a, const hardware::GpuInfo &b) { return a.freeVramMb > b.freeVramMb; });
    for (const auto &g : ranked)
        if (g.freeVramGb() >= need) {
            log(QString::fromUtf8("[Balance] Targeting %1 (%2 GB free ≥ %3 GB needed).").arg(g.name, f1(g.freeVramGb()), f1(need)));
            return {g, std::nullopt};
        }
    QStringList usage;
    for (const auto &g : gpus)
        usage << QString::fromUtf8("  • %1: %2 / %3 GB free").arg(g.name, f1(g.freeVramGb()), f1(g.totalVramGb()));
    return {std::nullopt,
            QString::fromUtf8("No GPU has enough free VRAM for this model.\nNeeds ≈%1 GB on one card (model %2 + %3 GB "
                              "headroom).\n\nCurrent GPU usage:\n%4\n\nStop one of the running servers to free memory, or "
                              "choose a smaller model / lower context. (Splitting one model across both cards is handled "
                              "automatically by the AutoTuner, but a second concurrent model still needs room on a single "
                              "card.)")
                .arg(f1(need), f1(footprint), tuning::pyFixed(kSafetyGb, 0), usage.join(QLatin1Char('\n')))};
}

void MainWindow::pinCfgToGpu(tuning::TunedConfig &cfg, const hardware::GpuInfo &gpu)
{
    if (!gpu.hipIndex) {
        log(QStringLiteral("[Balance] %1 has no resolved runtime device index; cannot hard-pin safely.").arg(gpu.name));
        return;
    }
    const auto [selectors, remapped] = tuning::visibilityEnvForGpus({gpu}, {*gpu.hipIndex});
    if (!remapped || selectors.isEmpty()) {
        log(QStringLiteral("[Balance] %1 backend %2 has no safe visibility remap; keeping computed placement.")
                .arg(gpu.name, gpu.runtimeBackend && !gpu.runtimeBackend->isEmpty() ? *gpu.runtimeBackend
                                                                                    : QStringLiteral("unknown")));
        return;
    }
    static const QStringList stale{QStringLiteral("CUDA_VISIBLE_DEVICES"), QStringLiteral("HIP_VISIBLE_DEVICES"),
                                   QStringLiteral("GGML_VK_VISIBLE_DEVICES"), QStringLiteral("ONEAPI_DEVICE_SELECTOR")};
    QList<std::pair<QString, QString>> env;
    for (const auto &kv : cfg.envOverrides)
        if (!stale.contains(kv.first))
            env << kv;
    QStringList rendered;
    for (const auto &[k, v] : selectors) {
        bool replaced = false;
        for (auto &kv : env)
            if (kv.first == k) {
                kv.second = v;
                replaced = true;
            }
        if (!replaced)
            env << std::pair{k, v};
        rendered << k + QLatin1Char('=') + v;
    }
    cfg.envOverrides = env;
    cfg.mainGpu = 0;
    cfg.tensorSplit.reset();
    m_lastPinnedGpu = gpu.name;
    log(QStringLiteral("[Balance] Pinned to %1 (%2).").arg(gpu.name, rendered.join(QStringLiteral(", "))));
}

void MainWindow::launchServer()
{
    launchServerImpl(true);
}

std::shared_ptr<ServerRecord> MainWindow::launchServerImpl(bool interactive)
{
    m_lastLaunchError.clear();
    auto launchWarning = [this, interactive](const QString &title, const QString &message) {
        m_lastLaunchError = message.isEmpty() ? title : message;
        log(QStringLiteral("[Launch] %1: %2").arg(title, message));
        if (interactive)
            QMessageBox::warning(this, title, message);
    };
    pruneDeadServers();
    if (!m_currentEntry) {
        launchWarning(QStringLiteral("No model selected"), QStringLiteral("Click a model in the list first."));
        return nullptr;
    }
    if (!m_system) {
        launchWarning(QStringLiteral("System info unavailable"),
                      QStringLiteral("Hardware detection has not completed yet. Please wait a moment and try again."));
        return nullptr;
    }
    bool useVision = visionEnabled();
    bool useDraft = draftEnabled();
    const bool useThinking = m_chkThinking->isChecked() && m_chkThinking->isEnabled();
    bool useNgram = m_chkNgram->isChecked() && m_chkNgram->isEnabled();
    bool usePromptCache = m_chkPromptCache->isChecked() && m_chkPromptCache->isEnabled();

    gguf::ModelEntry entry = *m_currentEntry;
    applySavedEngram(entry); // the background scan may not have finished yet
    applySavedLoras(entry);
    if (!useVision)
        entry.mmproj.reset();
    // 5.7.7: fail fast when a model file (split shard or paired PLE shard) was
    // deleted or moved since the last scan, instead of letting llama-server
    // exit at once with code 1. A missing projector or drafter is dropped.
    {
        QStringList missing;
        for (const QString &p : entry.partPaths.isEmpty() ? QStringList{entry.path} : entry.partPaths)
            if (!QFileInfo(p).isFile())
                missing << QDir::toNativeSeparators(p);
        if (!missing.isEmpty()) {
            launchWarning(QStringLiteral("Model file not found on disk"),
                          QStringLiteral("Model file no longer exists on disk: %1. Refresh the model list in AutoTuner "
                                         "to remove stale entries.")
                              .arg(missing.mid(0, 3).join(QStringLiteral(", "))));
            return nullptr;
        }
        if (entry.pleShard && !entry.ple && !QFileInfo(*entry.pleShard).isFile()) {
            launchWarning(QStringLiteral("Paired PLE shard not found on disk"),
                          QStringLiteral("External PLE/n-gram shard no longer exists on disk: %1. Refresh the model "
                                         "list in AutoTuner.")
                              .arg(QDir::toNativeSeparators(*entry.pleShard)));
            return nullptr;
        }
        if (const QStringList loras = gguf::missingLoraFiles(entry); !loras.isEmpty()) {
            launchWarning(QStringLiteral("LoRA adapter file not found on disk"),
                          QStringLiteral("Selected LoRA adapter no longer exists on disk: %1. Update the LoRA "
                                         "configuration in Launch options.")
                              .arg(loras.mid(0, 3).join(QStringLiteral(", "))));
            return nullptr;
        }
        if (entry.mmproj && !QFileInfo(*entry.mmproj).isFile()) {
            log(QStringLiteral("[Warning] Paired mmproj file no longer exists on disk: %1; launching without vision.")
                    .arg(QDir::toNativeSeparators(*entry.mmproj)));
            entry.mmproj.reset();
            useVision = false;
        }
        if (useDraft && m_currentDraft && !QFileInfo(m_currentDraft->path).isFile()) {
            log(QStringLiteral("[Warning] Paired draft model no longer exists on disk: %1; launching without external "
                               "draft.")
                    .arg(QDir::toNativeSeparators(m_currentDraft->path)));
            useDraft = false;
        }
    }
    const profiles::ModelProfile profile = profiles::matchProfile(entry.name, m_profiles, entry.architecture());
    const bool isDiffusionCli = profile.runner == QLatin1String("llama-diffusion-cli")
                                || (entry.isDiffusion() && profile.runner != QLatin1String("llama-diffusion-gemma-server"));
    const bool isGemmaServer = profile.runner == QLatin1String("llama-diffusion-gemma-server");
    const QString arch = entry.metadata.contains("general.architecture")
                             ? QString::fromStdString(py::strOrEmpty(entry.metadata["general.architecture"]))
                             : QString();
    // A confirmed result of the advanced optimization brings its own build.
    std::optional<Json> optimized = m_launchOnce ? m_launchOnce : optimizedProfile(entry);
    m_launchOnce.reset();
    const QString optimizedBinary = optimized && (*optimized).contains("binary")
                                        ? QString::fromStdString(py::strOrEmpty((*optimized)["binary"]))
                                        : QString();
    const bool useOptimizedBinary =
        optimized && launcher::isRunnableBinary(optimizedBinary, launcher::ResolverContext::native().windows);
    QString runtimeBinary;
    try {
        if (isDiffusionCli || isGemmaServer) {
            const QString request = isDiffusionCli ? (profile.serverBinary && !profile.serverBinary->isEmpty()
                                                          ? *profile.serverBinary
                                                          : QStringLiteral("llama-diffusion-cli"))
                                                   : QStringLiteral("llama-diffusion-gemma-server");
            runtimeBinary = launcher::resolveDiffusionBinary(request, arch, resolverContext());
        } else {
            runtimeBinary = useOptimizedBinary ? optimizedBinary : resolveBinary(profile, useDraft, entry.name);
        }
        const hardware::SystemInfo fresh = hardware::detectSystem(runtimeBinary);
        updateSysinfoLabels(fresh);
        const QStringList backends = fresh.runtimeBackends();
        QStringList quoted;
        for (const QString &b : backends.isEmpty() ? QStringList{QStringLiteral("CPU")} : backends)
            quoted << pyReprStr(b);
        log(QStringLiteral("[SysInfo] Launch runtime probe: %1 → backends=(%2%3)")
                .arg(runtimeBinary, quoted.join(QStringLiteral(", ")), quoted.size() == 1 ? QStringLiteral(",") : QString()));
    } catch (const std::exception &exc) {
        log(QStringLiteral("[Warning] Exact launch-runtime hardware probe failed (%1); using the latest cached system "
                           "information.")
                .arg(QString::fromStdString(exc.what())));
        if (isDiffusionCli)
            runtimeBinary = profile.serverBinary && !profile.serverBinary->isEmpty() ? *profile.serverBinary
                                                                                      : QStringLiteral("llama-diffusion-cli");
        else if (isGemmaServer)
            runtimeBinary = QStringLiteral("llama-diffusion-gemma-server");
        else
            runtimeBinary = resolveBinary(profile, useDraft, entry.name);
    }

    if (!isDiffusionCli && !isGemmaServer) {
        // The selected build cannot run this model: use a compatible sibling build for this launch.
        std::optional<QString> compatibleModelBinary;
        try {
            compatibleModelBinary = launcher::findCompatibleModelServer(entry, &profile, runtimeBinary, resolverContext());
        } catch (const std::exception &exc) {
            log(QStringLiteral("[Model compatibility] Build search failed: %1").arg(QString::fromStdString(exc.what())));
        }
        if (compatibleModelBinary && settings::normcase(*compatibleModelBinary) != settings::normcase(runtimeBinary)) {
            log(QStringLiteral("[Model compatibility] Selected build is incompatible with this model; using %1 for this "
                               "launch only.")
                    .arg(*compatibleModelBinary));
            runtimeBinary = *compatibleModelBinary;
            try {
                updateSysinfoLabels(hardware::detectSystem(runtimeBinary));
            } catch (const std::exception &exc) {
                log(QStringLiteral("[Warning] Fallback runtime hardware probe failed (%1); using the latest cached system "
                                   "information.")
                        .arg(QString::fromStdString(exc.what())));
            }
        }
    }

    std::optional<gguf::ModelEntry> draftForLaunch = useDraft ? m_currentDraft : std::nullopt;
    std::optional<QString> compatibleDraftBinary;
    try {
        compatibleDraftBinary = launcher::findCompatibleDraftServer(draftForLaunch ? &*draftForLaunch : nullptr,
                                                                    runtimeBinary, resolverContext());
    } catch (const std::exception &exc) {
        log(QStringLiteral("[Draft compatibility] Build search failed: %1").arg(QString::fromStdString(exc.what())));
    }
    if (compatibleDraftBinary && settings::normcase(*compatibleDraftBinary) != settings::normcase(runtimeBinary)) {
        log(QStringLiteral("[Draft compatibility] Selected stock build lacks DFlash2; using %1 for this launch only.")
                .arg(*compatibleDraftBinary));
        runtimeBinary = *compatibleDraftBinary;
        try {
            updateSysinfoLabels(hardware::detectSystem(runtimeBinary));
        } catch (const std::exception &exc) {
            log(QStringLiteral("[Warning] DFlash2 runtime hardware probe failed (%1); using the latest cached system "
                               "information.")
                    .arg(QString::fromStdString(exc.what())));
        }
    }
    const auto draftCheck = tuning::checkDraftModelBuild(draftForLaunch ? &*draftForLaunch : nullptr, runtimeBinary, &entry);
    if (!draftCheck.message.isEmpty())
        log(QStringLiteral("[Draft compatibility] %1").arg(draftCheck.message));
    if (!draftCheck.allowed) {
        launchWarning(QStringLiteral("Compatible llama.cpp draft runtime required"), draftCheck.message);
        return nullptr;
    }
    const auto modelCheck = tuning::checkModelBuild(entry, runtimeBinary);
    if (!modelCheck.message.isEmpty())
        log(QStringLiteral("[Model compatibility] %1").arg(modelCheck.message));
    if (!modelCheck.allowed) {
        launchWarning(QStringLiteral("Compatible llama.cpp build required"), modelCheck.message);
        return nullptr;
    }

    if (expertOpen())
        m_expertPanel->flushPendingSave();
    std::optional<tuning::TunedConfig> cfgOpt;
    bool optimizedFits = false;
    if (optimized) {
        QStringList problems = optimizedChanges(*optimized, entry, runtimeBinary);
        for (QString &p : problems)
            p = trFormatted(p);
        const bool changed = !problems.isEmpty();
        if (const QString memory = optimizedMemoryProblem(*optimized); !memory.isEmpty())
            problems << memory;
        optimizedFits = problems.isEmpty();
        if (!problems.isEmpty()) {
            log(QStringLiteral("[Optimization] The confirmed result does not apply as measured: %1")
                    .arg(problems.join(QStringLiteral("; "))));
            if (interactive) {
                const QString text =
                    (changed ? gui::tr(QStringLiteral("This result is no longer confirmed. Changed since the measurement:"))
                             : gui::tr(QStringLiteral("The confirmed result may not fit at the moment:")))
                    + QLatin1Char('\n') + problems.join(QLatin1Char('\n')) + QStringLiteral("\n\n")
                    + gui::tr(QStringLiteral("Start with these settings anyway?"));
                if (QMessageBox::question(this, gui::tr(QStringLiteral("Advanced optimization")), text,
                                          QMessageBox::Yes | QMessageBox::No, QMessageBox::No)
                    != QMessageBox::Yes) {
                    m_lastLaunchError = problems.join(QStringLiteral("; "));
                    return nullptr;
                }
            } else if (changed) {
                // Same rule as for stale measured profiles: the automatic plan.
                optimized.reset();
                log(QStringLiteral("[Optimization] Using the automatic configuration for this launch."));
                cfgOpt = buildAutoConfig(entry, profile, Json::object());
            }
        }
        if (optimized)
            cfgOpt = tuning::opt::relaunchConfigFromJson((*optimized)["config"]);
    } else {
        cfgOpt = effectiveConfig(entry, profile);
    }
    if (!cfgOpt) {
        launchWarning(QStringLiteral("Cannot fit model"),
                      m_configError.isEmpty() ? QStringLiteral("No safe automatic configuration.") : m_configError);
        return nullptr;
    }
    tuning::TunedConfig cfg = *cfgOpt;
    if (cfg.adaptiveMemory) {
        if (cfg.memoryDisableVision) {
            entry.mmproj.reset();
            useVision = false;
        }
        if (cfg.memoryDisableDraft) {
            useDraft = useNgram = false;
            draftForLaunch.reset();
        }
        usePromptCache = usePromptCache && cfg.promptCacheRamMib != 0;
        log(QStringLiteral("[Adaptive memory] ") + cfg.memoryAdjustments.join(QStringLiteral("; ")));
    }
    if (isDiffusionCli) {
        launchDiffusion(entry, cfg, profile);
        return nullptr;
    }

    const std::optional<QString> forcedToken = settings::getForcedGpu();
    std::optional<hardware::GpuInfo> forcedHere;
    if (forcedToken && !forcedToken->isEmpty() && m_system) {
        if (const auto idx = tuning::matchGpuByToken(*forcedToken, m_system->gpus))
            forcedHere = m_system->gpus[*idx];
        else
            log(QString::fromUtf8("[Balance] GPU-Pin '%1' matcht keine der erkannten Karten — falle auf Auto-Placement "
                                  "zurück. Pin im GPU-Dropdown neu setzen.")
                    .arg(*forcedToken));
    }
    if (forcedHere) {
        const double need = gpuFootprintGb(cfg);
        if (forcedHere->freeVramGb() < need)
            log(QString::fromUtf8("[Balance] User pin → %1 kept, but only %2 GB free for ≈%3 GB footprint — "
                                  "expect CPU spill or OOM.")
                    .arg(forcedHere->name, f1(forcedHere->freeVramGb()), f1(need)));
        else
            log(QString::fromUtf8("[Balance] User pin → %1 (%2 GB free); skipping auto-balance.")
                    .arg(forcedHere->name, f1(forcedHere->freeVramGb())));
    } else if (!m_servers.isEmpty()) {
        const auto [chosen, refusal] = chooseGpuForLaunch(cfg, runtimeBinary);
        if (refusal) {
            log(QString::fromUtf8("[Balance] Launch refused — %1").arg(refusal->section(QLatin1Char('\n'), 0, 0)));
            launchWarning(QStringLiteral("Not enough free VRAM"), *refusal);
            return nullptr;
        }
        if (chosen)
            pinCfgToGpu(cfg, *chosen);
    } else {
        const auto [gpu, refusal] = chooseGpuForLaunch(cfg, runtimeBinary);
        if (refusal && optimizedFits) {
            log(QStringLiteral("[Balance] The estimate is above the free VRAM, but the confirmed run fitted with the measured "
                               "reserve."));
        } else if (refusal) {
            if (m_system && m_system->gpus.size() <= 1) {
                log(QString::fromUtf8("[Balance] Launch refused — %1").arg(refusal->section(QLatin1Char('\n'), 0, 0)));
                launchWarning(QStringLiteral("Not enough free VRAM"), *refusal);
                return nullptr;
            }
            log(QStringLiteral("[Balance] First model may not fit on a single card; letting the AutoTuner split it across "
                               "GPUs."));
        }
    }

    const QString host = m_hostEdit->text().trimmed().isEmpty() ? QStringLiteral("127.0.0.1") : m_hostEdit->text().trimmed();
    bool ok = false;
    const int typedPort = m_portEdit->text().trimmed().toInt(&ok);
    const int basePort = ok ? typedPort : m_basePort;
    m_basePort = basePort;
    settings::setBasePort(basePort);
    const int typedOffset = m_portOffsetCombo->currentText().toInt(&ok);
    const int offset = ok ? typedOffset : 0;
    settings::setPortOffset(offset);
    const int startPort = basePort + offset;
    const int port = nextFreePort(host, startPort);
    const QString alias = cleanModelName(entry.name);

    QStringList cmd;
    if (isGemmaServer) {
        log(QStringLiteral("[Diffusion-Server] binary: 'llama-diffusion-gemma-server' → %1 (arch=%2)")
                .arg(runtimeBinary, arch.isEmpty() ? QStringLiteral("None") : pyReprStr(arch)));
        if (!binaryAvailable(runtimeBinary)) {
            log(QStringLiteral("[Diffusion-Server] Binary nicht gefunden: %1").arg(runtimeBinary));
            launchWarning(gui::tr(QStringLiteral("llama-diffusion-gemma-server not found")),
                          gui::tr(QStringLiteral("DiffusionGemma needs llama-diffusion-gemma-server from a DiffusionGemma-capable "
                                            "build (PR #24427)."))
                              + QStringLiteral("\n\n")
                              + gui::tr(QStringLiteral("Select the build that contains llama-diffusion-gemma-server in the Fork "
                                                  "dropdown (for example d_bXXXX_vulkan_llama.cpp / "
                                                  "d_bXXXX_hip_llama.cpp).")));
            return nullptr;
        }
        cmd = tuning::buildDiffusionServerCommand(entry, cfg, profile, runtimeBinary, host, port, alias);
    } else {
        if (m_system && tuning::vetoUnsafeMlock(cfg, *m_system, false, runtimeBinary))
            log(QStringLiteral("[Compat] Locking load mode disabled: the selected GPU build is older than b10151 or its "
                               "version could not be probed safely."));
        {
            const QStringList backends = m_system ? m_system->runtimeBackends() : QStringList{};
            const auto help = llama::probeHelpText(runtimeBinary);
            const auto kvCaps = help ? llama::parseKvCacheCapabilities(*help) : llama::KvCacheCapabilities{};
            for (const QString &note : tuning::resolveKvCacheTypesForLaunch(cfg, kvCaps, backends))
                log(QStringLiteral("[KV cache] Warning: %1").arg(note));
            if (m_system) {
                for (const QString &line : tuning::consolidateExpertsForDeviceCache(cfg, *m_system, entry, runtimeBinary))
                    log(line);
                for (const QString &line : tuning::resolveMoeCacheForLaunch(cfg, *m_system, entry.path, runtimeBinary))
                    log(line);
            }
        }
        try {
            tuning::BuildCommandOptions o;
            if (useDraft && m_currentDraft)
                o.draftModel = m_currentDraft;
            o.serverBinary = runtimeBinary;
            o.host = host;
            o.port = port;
            o.extraArgs = QStringList{QStringLiteral("-a"), alias};
            o.useThinking = useThinking;
            o.enableSpeculative = useDraft;
            o.enableNgram = useNgram;
            o.enablePromptCache = usePromptCache;
            cmd = tuning::buildCommand(entry, cfg, profile, o);
        } catch (const std::invalid_argument &exc) {
            log(QStringLiteral("[Memory plan] %1").arg(QString::fromStdString(exc.what())));
            launchWarning(QStringLiteral("Incompatible settings"), QString::fromStdString(exc.what()));
            return nullptr;
        }
    }
    const auto buildCheck = tuning::checkProfileBuild(profile, cmd.first());
    if (!buildCheck.message.isEmpty())
        log(QStringLiteral("[Compat] %1").arg(buildCheck.message));
    if (!buildCheck.allowed) {
        launchWarning(QStringLiteral("llama.cpp build too old"), buildCheck.message);
        return nullptr;
    }
    QStringList removed;
    std::tie(cmd, removed) = tuning::prepareCommandForBinary(cmd);
    for (const QString &adj : removed)
        log(QStringLiteral("[Compat] Selected llama.cpp binary required an argument adjustment/removal: %1").arg(adj));
    if (optimized) {
        QMap<QString, QString> confirmed;
        if (const Json *e = py::get(*optimized, "effective"); e != nullptr && e->is_object())
            for (auto it = e->begin(); it != e->end(); ++it)
                confirmed.insert(QString::fromStdString(it.key()), QString::fromStdString(py::str(it.value())));
        const QStringList changes = tuning::opt::effectiveDifferences(confirmed, tuning::opt::effectiveSettings(cmd));
        if (!changes.isEmpty()) {
            log(QStringLiteral("[Optimization] This start differs from the confirmed run: %1")
                    .arg(changes.join(QStringLiteral("; "))));
            if (interactive
                && QMessageBox::question(
                       this, gui::tr(QStringLiteral("Advanced optimization")),
                       gui::tr(QStringLiteral("This start would differ from the confirmed run:")) + QLatin1Char('\n')
                           + changes.join(QLatin1Char('\n')) + QStringLiteral("\n\n")
                           + gui::tr(QStringLiteral("Start with these settings anyway?")),
                       QMessageBox::Yes | QMessageBox::No, QMessageBox::No)
                       != QMessageBox::Yes) {
                m_lastLaunchError = changes.join(QStringLiteral("; "));
                return nullptr;
            }
        }
    }
    if (usePromptCache && useVision) {
        const qsizetype ci = cmd.indexOf(QStringLiteral("--cache-ram"));
        if (ci >= 0 && ci + 1 < cmd.size() && cmd[ci + 1] == QLatin1String("0"))
            log(QStringLiteral("[Prompt cache] Vision cache disabled: selected llama.cpp build is older than b10045 or its "
                               "version could not be probed safely."));
    }
    if (useDraft && m_currentDraft && !cmd.contains(QStringLiteral("-md")) && !cmd.contains(QStringLiteral("--model-draft")))
        log(QStringLiteral("[Draft] Externer Drafter ist NICHT aktiv: der gewählte Build kombiniert -md nicht mit "
                           "Vision/--mmproj (pre-b9190) oder kennt das Argument nicht. Vision-Checkbox deaktivieren oder "
                           "einen aktuellen mainline-Build (--spec-type) wählen."));

    log(QStringLiteral("\n") + QString(60, QChar(0x2500)));
    log(QStringLiteral("Starting: %1").arg(redactedCommand(cmd)));
    const bool metricsActive = cmd.contains(QStringLiteral("--metrics"));
    const bool slotsActive = cmd.contains(QStringLiteral("--slots"));
    log(QStringLiteral("Options : vision=%1 draft=%2 thinking=%3 ngram=%4 prompt_cache=%5 metrics=%6 slots_api=%7 mode=%8")
            .arg(pyBool(useVision), pyBool(useDraft), pyBool(useThinking), pyBool(useNgram), pyBool(usePromptCache),
                 pyBool(metricsActive), pyBool(slotsActive), currentMode()));
    log(QStringLiteral("Server  : #%1  requested port %2 → assigned port %3  (%4 already running)")
            .arg(m_servers.size() + 1)
            .arg(startPort)
            .arg(port)
            .arg(m_servers.size()));
    for (const auto &[k, v] : cfg.envOverrides)
        log(QStringLiteral("Env     : %1=%2").arg(k, v));

    auto env = cfg.envOverrides;
    QString fitLog;
    if (cmd.contains(QStringLiteral("--moe-cache-fit")) && !cmd.contains(QStringLiteral("--log-file"))
        && llama::probeHelpFlags(cmd.first()).contains(QStringLiteral("--log-file"))) {
        const QString dir = appDataDir() + QStringLiteral("/logs");
        QDir().mkpath(dir);
        fitLog = QDir::toNativeSeparators(
            dir + QStringLiteral("/moe-fit-%1.log").arg(QDateTime::currentDateTime().toString(QStringLiteral("yyyyMMdd-HHmmss-zzz"))));
        env.append({QStringLiteral("LLAMA_ARG_LOG_FILE"), fitLog}); // --log-file; deleted when the server ends
    }
    auto *proc = new TerminalProcess(cmd, env, this);
    connect(proc, &TerminalProcess::outputLine, this, &MainWindow::log);
    if (!fitLog.isEmpty())
        watchMoeFit(proc, fitLog);
    try {
        proc->start();
    } catch (const std::exception &exc) {
        const QString err = QString::fromStdString(exc.what());
        const bool missing = !QFileInfo::exists(cmd.first()) && QStandardPaths::findExecutable(cmd.first()).isEmpty();
        proc->deleteLater();
        if (missing) {
            log(QStringLiteral("[Error] Binary not found: %1").arg(cmd.first()));
            log(QStringLiteral("  → Check fork selection or set LLAMA_CPP_DIR / LLAMA_SERVER"));
            m_lastLaunchError = QStringLiteral("Binary not found: %1").arg(cmd.first());
            return nullptr;
        }
        log(QStringLiteral("[Error] Could not start binary: %1 (%2)").arg(cmd.first(), err));
        log(QStringLiteral("  → Check that the selected llama.cpp build matches this OS/CPU and is executable."));
        launchWarning(gui::tr(QStringLiteral("llama-server could not start")),
                      QStringLiteral("%1\n\n%2\n\n").arg(cmd.first(), err)
                          + gui::tr(QStringLiteral("Check that the selected llama.cpp build matches this operating system and "
                                              "is executable.")));
        return nullptr;
    }
    const qint64 pid = proc->pid();
    const QString baseUrl = QStringLiteral("http://%1:%2").arg(host).arg(port);
    log(QStringLiteral("[AutoTuner] Server started — PID: %1").arg(pid));
    if (!cfg.processPriority.isEmpty()) {
        const QString granted = hardware::setProcessPriority(pid, cfg.processPriority);
        log(QStringLiteral("[AutoTuner] Process priority: %1")
                .arg(granted.isEmpty() ? QStringLiteral("unchanged (not available here)") : granted));
    }
    if (const auto lp = proc->logPath())
        log(QStringLiteral("[AutoTuner] Server output → live below + terminal, log file: %1").arg(*lp));
    else
        log(QStringLiteral("[AutoTuner] Server output → separate terminal window"));
    log(QStringLiteral("[AutoTuner] Web UI → %1").arg(baseUrl));

    auto record = std::make_shared<ServerRecord>();
    record->proc = proc;
    record->id = m_nextServerId++;
    record->port = port;
    record->baseUrl = baseUrl;
    record->clientBaseUrl = clientBaseUrl(host, port);
    record->model = entry.name;
    record->alias = alias;
    record->command = cmd;
    record->llamaBuild = llama::probeBuildNumber(cmd.first());
    record->gpu = m_lastPinnedGpu;
    record->vramGb = gpuFootprintGb(cfg);
    record->metricsEnabled = metricsActive;
    record->slotsApiEnabled = slotsActive;
    record->cfg = cfg;
    record->entry = entry;
    record->runtimeBinary = cmd.first();
    record->profileName = profile.displayName;
    record->profileFile = profile.sourceFile.value_or(QString());
    record->forkLabel = m_forkCombo->currentText().trimmed();
    record->performanceTarget = currentPerformanceTargetName();
    record->mode = currentMode();
    record->thinking = useThinking;
    if (cmd.contains(QStringLiteral("--lora"))) {
        record->configuredLoras = gguf::configuredLoras(entry);
        record->startupLoraScales =
            tuning::resolveLoraLaunchPlan(entry.loraAdapters, entry.loraInitWithoutApply).startupScales;
    }
    m_servers << record;
    // Deferred: the control API / OCR callers claim their record after this returns.
    QTimer::singleShot(0, this, [this] { syncControlApiActiveServer(); });
    m_lastPinnedGpu.reset();
    enableLaunchWhenIdle();
    m_btnStop->setEnabled(true);
    m_btnStopAll->setEnabled(true);
    refreshServerCombo();
    m_status->showMessage(QStringLiteral("Loading model — PID %1 — %2  (%3 server(s) running)")
                              .arg(pid)
                              .arg(baseUrl)
                              .arg(m_servers.size()));
    return record;
}

// Native MoE mode: reads back what llama.cpp picked. Only for display; nothing
// from the log is executed or stored as a setting. The server owns its console
// on Windows, so its log file is read instead of its output.
void MainWindow::watchMoeFit(TerminalProcess *proc, const QString &logFile)
{
    auto *timer = new QTimer(proc);
    auto remove = [logFile] { QFile::remove(logFile); };
    connect(proc, &TerminalProcess::exited, this, remove);
    connect(proc, &TerminalProcess::exited, timer, &QTimer::stop);
    connect(timer, &QTimer::timeout, this, [this, proc, timer, logFile] {
        const auto it = std::find_if(m_servers.cbegin(), m_servers.cend(), [proc](const auto &r) { return r->proc == proc; });
        if (it == m_servers.cend())
            return;
        QFile file(logFile);
        QStringList lines;
        if (file.open(QIODevice::ReadOnly))
            for (const QByteArray &raw : file.read(1 << 20).split('\n'))
                if (const QString line = QString::fromUtf8(raw); tuning::isMoeFitLogLine(line))
                    lines << line;
        const tuning::MoeFitReport report = tuning::parseMoeFitLog(lines, (*it)->command.contains(QStringLiteral("--cpu-moe")));
        if (report.status == tuning::MoeFitReport::Status::Missing && !(*it)->ready)
            return; // still measuring
        timer->stop();
        (*it)->moeFit = report;
        log(QStringLiteral("[MoE Cache] %1").arg(report.summary()));
        m_expertPanel->setMoeFitSummary(trFormatted(report.summary()));
    });
    timer->start(1000);
}

void MainWindow::launchDiffusion(const gguf::ModelEntry &entry, const tuning::TunedConfig &cfg,
                                 const profiles::ModelProfile &profile)
{
    const QString request = profile.serverBinary && !profile.serverBinary->isEmpty() ? *profile.serverBinary
                                                                                      : QStringLiteral("llama-diffusion-cli");
    const QString arch = entry.metadata.contains("general.architecture")
                             ? QString::fromStdString(py::strOrEmpty(entry.metadata["general.architecture"]))
                             : QString();
    const QString diffusionBin = launcher::resolveDiffusionBinary(request, arch, resolverContext());
    log(QStringLiteral("[Diffusion] binary: %1 → %2 (arch=%3)")
            .arg(pyReprStr(request), diffusionBin, arch.isEmpty() ? QStringLiteral("None") : pyReprStr(arch)));
    if (!binaryAvailable(diffusionBin)) {
        log(QStringLiteral("[Diffusion] Binary not found: %1").arg(diffusionBin));
        QMessageBox::warning(this, QStringLiteral("llama-diffusion-cli not found"),
                             QStringLiteral("Diffusion models need llama-diffusion-cli, which is not in the selected "
                                            "build.\n\nPick a diffusion-capable fork in the toolbar dropdown (the one "
                                            "containing llama-diffusion-cli), or set LLAMA_CPP_DIR to it."));
        return;
    }
    bool ok = false;
    const QString prompt = QInputDialog::getMultiLineText(
        this, QStringLiteral("Diffusion prompt"),
        QStringLiteral("Prompt for %1 (llama-diffusion-cli runs once and prints the result):").arg(cleanModelName(entry.name)),
        QString(), &ok);
    if (!ok) {
        log(QStringLiteral("[Diffusion] Launch cancelled (no prompt)."));
        return;
    }
    if (prompt.trimmed().isEmpty()) {
        QMessageBox::information(this, QStringLiteral("Empty prompt"), QStringLiteral("A diffusion run needs a non-empty prompt."));
        return;
    }
    QStringList notes;
    QStringList cmd = tuning::buildDiffusionCommand(entry, cfg, profile, diffusionBin, prompt, std::nullopt, &notes);
    for (const QString &n : notes)
        log(n);
    QStringList removed;
    std::tie(cmd, removed) = tuning::prepareCommandForBinary(cmd);
    for (const QString &adj : removed)
        log(QStringLiteral("[Compat] Selected llama.cpp binary required an argument adjustment/removal: %1").arg(adj));
    log(QStringLiteral("\n") + QString(60, QChar(0x2500)));
    log(QStringLiteral("Diffusion: %1").arg(cmd.join(QLatin1Char(' '))));
    for (const auto &[k, v] : cfg.envOverrides)
        log(QStringLiteral("Env     : %1=%2").arg(k, v));
    auto *proc = new TerminalProcess(cmd, cfg.envOverrides, this);
    connect(proc, &TerminalProcess::outputLine, this, &MainWindow::log);
    connect(proc, &TerminalProcess::exited, proc, &QObject::deleteLater);
    try {
        proc->start();
    } catch (const std::exception &exc) {
        const QString err = QString::fromStdString(exc.what());
        const bool missing = !QFileInfo::exists(cmd.first()) && QStandardPaths::findExecutable(cmd.first()).isEmpty();
        proc->deleteLater();
        if (missing) {
            log(QStringLiteral("[Error] Binary not found: %1").arg(cmd.first()));
            log(QStringLiteral("  → Check fork selection or set LLAMA_CPP_DIR"));
            return;
        }
        log(QStringLiteral("[Error] Could not start binary: %1 (%2)").arg(cmd.first(), err));
        QMessageBox::warning(this, gui::tr(QStringLiteral("Diffusion binary could not start")),
                             QStringLiteral("%1\n\n%2\n\n").arg(cmd.first(), err)
                                 + gui::tr(QStringLiteral("Check that the selected llama.cpp build matches this operating system "
                                                     "and is executable.")));
        return;
    }
    const qint64 pid = proc->pid();
    log(QStringLiteral("[Diffusion] Started — PID: %1").arg(pid));
    if (const auto lp = proc->logPath())
        log(QStringLiteral("[Diffusion] Output → live below + terminal, log file: %1").arg(*lp));
    else
        log(QStringLiteral("[Diffusion] Output → separate terminal window"));
    log(QStringLiteral("[Diffusion] Single-shot run; the process exits when generation completes."));
    m_status->showMessage(QStringLiteral("Diffusion generation running — PID %1 (%2)").arg(pid).arg(cleanModelName(entry.name)));
}

void MainWindow::setServerButtonsAfterChange(const QString &statusIfRunning, const QString &statusIfNone)
{
    const bool any = !m_servers.isEmpty();
    m_btnStop->setEnabled(any);
    m_btnStopAll->setEnabled(any);
    m_status->showMessage(any ? statusIfRunning : statusIfNone);
}

void MainWindow::stopServer()
{
    pruneDeadServers();
    if (m_servers.isEmpty()) {
        m_btnStop->setEnabled(false);
        m_btnStopAll->setEnabled(false);
        enableLaunchWhenIdle();
        refreshServerCombo();
        return;
    }
    const QVariant targetId = m_serverCombo->currentData();
    std::shared_ptr<ServerRecord> record;
    if (targetId.isValid())
        for (const auto &r : m_servers)
            if (r->id == targetId.toInt()) {
                record = r;
                break;
            }
    if (!record)
        record = m_servers.last();
    if (record == m_ocrServerRecord) {
        if (m_ocrWorkerRunner)
            m_ocrWorkerRunner->cancel();
        else if (!record->ocrStarted)
            failPendingOcr(record, QStringLiteral("The OCR server was stopped before it became ready."));
    }
    failControlRecord(*record, QStringLiteral("The API-managed model server was stopped."), 409,
                      QStringLiteral("model_stopped"));
    m_servers.removeOne(record);
    log(QString::fromUtf8("[AutoTuner] Stopping server #%1 on port %2 (%3)…").arg(record->id).arg(record->port).arg(record->model));
    if (record->proc)
        record->proc->stop();
    syncControlApiActiveServer();
    setServerButtonsAfterChange(QStringLiteral("Server stopped — %1 still running.").arg(m_servers.size()),
                                QStringLiteral("Server stopped."));
    enableLaunchWhenIdle();
    refreshServerCombo();
    log(QStringLiteral("[AutoTuner] Stop signal sent."));
}

void MainWindow::stopAllClicked()
{
    pruneDeadServers();
    const auto n = m_servers.size();
    if (n == 0) {
        refreshServerCombo();
        return;
    }
    log(QString::fromUtf8("[AutoTuner] Stopping all %1 server(s)…").arg(n));
    stopAllServers();
    m_btnStop->setEnabled(false);
    m_btnStopAll->setEnabled(false);
    enableLaunchWhenIdle();
    refreshServerCombo();
    m_status->showMessage(QStringLiteral("Stopped all %1 server(s).").arg(n));
}

void MainWindow::refreshServerCombo()
{
    if (!m_serverCombo)
        return;
    const QVariant prevId = m_serverCombo->currentData();
    m_serverCombo->blockSignals(true);
    m_serverCombo->clear();
    for (const auto &r : m_servers) {
        QString label = QStringLiteral("#%1  :%2  %3  %4")
                            .arg(r->id)
                            .arg(r->port)
                            .arg(r->ready ? QString::fromUtf8("✓") : QString::fromUtf8("…"),
                                 cleanModelName(r->model.isEmpty() ? QStringLiteral("?") : r->model));
        if (!r->slotsSummary.isEmpty())
            label += QStringLiteral("  slots ") + r->slotsSummary;
        if (r->liveLoras && !r->liveLoras->empty())
            label += QStringLiteral("  LoRA %1/%2").arg(gguf::activeLoraCount(*r->liveLoras)).arg(r->liveLoras->size());
        if (r->gpu && !r->gpu->isEmpty())
            label += QStringLiteral("  [%1]").arg(*r->gpu);
        m_serverCombo->addItem(label, r->id);
    }
    if (prevId.isValid()) {
        const int idx = m_serverCombo->findData(prevId);
        if (idx >= 0)
            m_serverCombo->setCurrentIndex(idx);
        else if (m_serverCombo->count() > 0)
            m_serverCombo->setCurrentIndex(m_serverCombo->count() - 1);
    } else if (m_serverCombo->count() > 0) {
        m_serverCombo->setCurrentIndex(m_serverCombo->count() - 1);
    }
    m_serverCombo->blockSignals(false);
    updateBenchmarkButton();
    updateLiveLoraButton();
}

void MainWindow::toggleLogPanel()
{
    if (!m_mainSplit)
        return;
    const QList<int> sizes = m_mainSplit->sizes();
    int total = std::accumulate(sizes.begin(), sizes.end(), 0);
    if (total == 0)
        total = 800;
    if (m_btnToggleLog->isChecked()) {
        m_mainSplit->setSizes({int(total * 0.7), int(total * 0.3)});
        m_btnToggleLog->setText(QString::fromUtf8("▾ Log"));
    } else {
        m_mainSplit->setSizes({total, 0});
        m_btnToggleLog->setText(QString::fromUtf8("▸ Log"));
    }
}

void MainWindow::stopAllServers()
{
    cancelOcrForStopAll();
    const auto records = m_servers;
    for (const auto &r : records)
        failControlRecord(*r, QStringLiteral("The API-managed model server was stopped."), 409,
                          QStringLiteral("model_stopped"));
    for (const auto &r : m_servers)
        if (r->proc)
            r->proc->stop();
    m_servers.clear();
    refreshServerCombo();
}

void MainWindow::pollServer()
{
    if (m_servers.isEmpty())
        return;
    QList<std::shared_ptr<ServerRecord>> stillLive;
    for (const auto &r : m_servers) {
        if (r->proc && r->proc->isRunning()) {
            stillLive << r;
        } else {
            const auto code = r->proc ? r->proc->returnCode() : std::nullopt;
            log(QStringLiteral("[AutoTuner] Server on port %1 (%2) exited (code %3).")
                    .arg(r->port)
                    .arg(r->model, code ? QString::number(*code) : QStringLiteral("None")));
            failPendingOcr(r, QStringLiteral("llama-server exited while loading the OCR model (code %1).")
                                  .arg(code ? QString::number(*code) : QStringLiteral("None")));
            failControlRecord(*r, QStringLiteral("llama-server exited while loading the requested model (code %1).")
                                      .arg(code ? QString::number(*code) : QStringLiteral("None")));
        }
    }
    if (stillLive.size() != m_servers.size()) {
        m_servers = stillLive;
        setServerButtonsAfterChange(QStringLiteral("%1 server(s) running.").arg(m_servers.size()),
                                    QStringLiteral("Server exited."));
        enableLaunchWhenIdle();
        refreshServerCombo();
    }
    for (const auto &r : m_servers) {
        if (r->ready)
            continue;
        const QString url = r->clientBaseUrl.isEmpty() ? r->baseUrl : r->clientBaseUrl;
        if (url.isEmpty())
            continue;
        if (r->controlDeadlineMs
            && std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
                       .count()
                   >= r->controlDeadlineMs) {
            failControlRecord(*r, QStringLiteral("llama-server did not become ready before the control API timeout."), 504,
                              QStringLiteral("switch_timeout"));
            QTimer::singleShot(0, this, [this, r] { stopSpecificServer(r); });
            continue;
        }
        if (r->ocrDeadlineMs
            && std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
                       .count()
                   >= r->ocrDeadlineMs) {
            failPendingOcr(r, QStringLiteral("llama-server did not become ready for OCR within 300 seconds."));
            QTimer::singleShot(0, this, [this, r] { stopSpecificServer(r); });
            continue;
        }
        ProbeJob job;
        job.token = probeToken(*r);
        job.kind = QStringLiteral("health");
        job.url = url;
        job.verifyModels = r == m_ocrServerRecord;
        job.hasLoras = r->hasLoras();
        job.startupLoraScales = r->startupLoraScales;
        if (job.hasLoras)
            job.apiKey = control::extractServerApiKey(r->command).value_or(QString());
        m_probe->submit(job);
    }
    for (const auto &r : m_servers)
        if (r->ready && r->slotsApiEnabled)
            pollSlotsEndpoint(*r);
}

qint64 MainWindow::probeToken(ServerRecord &record)
{
    static qint64 next = 1;
    if (record.probeToken == 0)
        record.probeToken = next++;
    return record.probeToken;
}

void MainWindow::onProbeResult(const ProbeResult &result)
{
    std::shared_ptr<ServerRecord> record;
    for (const auto &r : m_servers)
        if (r->probeToken == result.job.token) {
            record = r;
            break;
        }
    if (!record)
        return;
    if (result.job.kind == QLatin1String("slots")) {
        if (applySlotsProbe(*record, result))
            refreshServerCombo();
        return;
    }
    if (record->ready)
        return;
    if (result.ready && record == m_ocrServerRecord) {
        const QString expected = record->alias;
        if (!result.servedIds)
            return; // /health can turn green just before /v1/models answers: retry next poll
        if (expected.isEmpty() || !result.servedIds->contains(expected)) {
            const QString shown = result.servedIds->isEmpty() ? QStringLiteral("none") : result.servedIds->join(QStringLiteral(", "));
            failPendingOcr(record, QStringLiteral("A different service answered on the OCR port (expected %1; served "
                                                  "models: %2).")
                                       .arg(pyReprStr(expected), shown));
            QTimer::singleShot(0, this, [this, record] { stopSpecificServer(record); });
            return;
        }
    }
    if (!result.ready)
        return;
    record->ready = true;
    if (result.liveLoras) {
        record->liveLoras = result.liveLoras;
        log(QStringLiteral("[AutoTuner] LoRA adapters ready: %1/%2 active (%3/lora-adapters)")
                .arg(gguf::activeLoraCount(*result.liveLoras))
                .arg(result.liveLoras->size())
                .arg(record->baseUrl));
    } else if (!result.loraError.isEmpty()) {
        log(QStringLiteral("[AutoTuner] Warning: could not sync /lora-adapters on startup: %1").arg(result.loraError));
    }
    const qint64 pid = record->proc ? record->proc->pid() : 0;
    log(QStringLiteral("[AutoTuner] Server ready (/health → 200) — port %1.").arg(record->port));
    if (record->slotsApiEnabled)
        log(QStringLiteral("[AutoTuner] /slots monitoring enabled — %1/slots").arg(record->baseUrl));
    refreshServerCombo();
    if (record == m_servers.last())
        m_status->showMessage(QStringLiteral("Ready — PID %1 — %2  (%3 server(s) running)")
                                  .arg(pid ? QString::number(pid) : QStringLiteral("?"), record->baseUrl)
                                  .arg(m_servers.size()));
    completeControlRecord(*record);
    syncControlApiActiveServer();
    startPendingOcr(record);
}

bool MainWindow::pollSlotsEndpoint(ServerRecord &record)
{
    const qint64 now = QDateTime::currentMSecsSinceEpoch();
    if (now < record.slotsNextProbeMs)
        return false;
    record.slotsNextProbeMs = now + 2000;
    const QString url = record.clientBaseUrl.isEmpty() ? record.baseUrl : record.clientBaseUrl;
    if (url.isEmpty())
        return false;
    ProbeJob job;
    job.token = probeToken(record);
    job.kind = QStringLiteral("slots");
    job.url = url;
    return m_probe->submit(job);
}

bool MainWindow::applySlotsProbe(ServerRecord &record, const ProbeResult &result)
{
    const QString old = record.slotsSummary;
    if (!result.error.isEmpty()) {
        if (!record.slotsErrorLogged) {
            log(QStringLiteral("[AutoTuner] /slots not reachable on port %1: %2").arg(record.port).arg(result.error));
            record.slotsErrorLogged = true;
        }
        return false;
    }
    if (!result.payload)
        return false;
    const Json &payload = *result.payload;
    const Json *slotsPtr = &payload;
    if (payload.is_object()) {
        if (!payload.contains("slots"))
            return false;
        slotsPtr = &payload["slots"];
    }
    if (!slotsPtr->is_array())
        return false;
    static const QSet<QString> busyStates{QStringLiteral("busy"), QStringLiteral("processing"), QStringLiteral("receiving"),
                                          QStringLiteral("generating"), QStringLiteral("decoding")};
    int busy = 0;
    for (const Json &slot : *slotsPtr) {
        if (!slot.is_object())
            continue;
        QString state;
        if (slot.contains("state"))
            state = QString::fromStdString(py::str(slot["state"])).toLower();
        else if (slot.contains("status"))
            state = QString::fromStdString(py::str(slot["status"])).toLower();
        const bool isProcessing = slot.contains("is_processing") && py::truthy(slot["is_processing"]);
        const bool processing = slot.contains("processing") && py::truthy(slot["processing"]);
        if (isProcessing || processing || busyStates.contains(state))
            ++busy;
    }
    const QString summary = QStringLiteral("%1/%2 busy").arg(busy).arg(slotsPtr->size());
    if (summary != old) {
        record.slotsSummary = summary;
        return true;
    }
    return false;
}

} // namespace autotuner::gui
