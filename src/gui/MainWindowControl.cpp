// Port of qt_launcher.MainWindow control-API integration: start/stop of the
// loopback gateway, discovery file, model/runtime catalogue, and execution of
// HTTP-thread switch/stop requests on the GUI thread.

#include "gui/MainWindow.h"

#include "control/ControlCatalogue.h"
#include "gguf/ModelScanner.h"
#include "gui/TerminalProcess.h"
#include "gguf/ModelMetadata.h"
#include "llama/LlamaRuntime.h"
#include "tuning/CommandAdapt.h"
#include "tuning/ModelOverrides.h"
#include "tuning/TunedConfig.h"

#include <QComboBox>
#include <QCoreApplication>
#include <QDateTime>
#include <QDir>
#include <QFileInfo>
#include <QPointer>
#include <QTimer>

namespace autotuner::gui {

namespace {
qint64 steadyMs()
{
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

Json jsonOrNull(const QString &s)
{
    return s.isEmpty() ? Json(nullptr) : Json(s.toStdString());
}

Json intOrRaw(const QString &raw)
{
    bool ok = false;
    const long long v = raw.toLongLong(&ok);
    return ok ? Json(v) : Json(raw.toStdString());
}

bool windowsHost()
{
#ifdef Q_OS_WIN
    return true;
#else
    return false;
#endif
}
} // namespace

bool MainWindow::configureControlApi()
{
    if (!settings::getControlApiEnabled()) {
        stopControlApi();
        return true;
    }
    QString token;
    int port = 0;
    try {
        token = settings::ensureControlApiToken();
        port = settings::getControlApiPort();
    } catch (const std::exception &exc) {
        log(QStringLiteral("[Control API] Could not prepare credentials: %1").arg(QString::fromStdString(exc.what())));
        return false;
    }
    if (m_controlApi && m_controlApi->running() && m_controlApi->port() == port && m_controlApi->token() == token) {
        refreshControlApiCatalogue();
        return true;
    }
    stopControlApi();
    try {
        control::ControlApiServer::Options o;
        o.host = QStringLiteral("127.0.0.1");
        o.port = port;
        o.token = token;
        QPointer<MainWindow> self(this);
        o.switchCallback = [self](const QString &modelId, double timeoutS, const Json &options) -> Json {
            const QString runtimeId = options.contains("runtime_id") ? QString::fromStdString(py::str(options["runtime_id"]))
                                                                     : QString();
            const Json settingsPayload = options.contains("settings") && options["settings"].is_object()
                                             ? options["settings"]
                                             : Json::object();
            const bool forceRestart = (options.contains("force_restart") && py::truthy(options["force_restart"]))
                                      || !settingsPayload.empty();
            auto request = std::make_shared<control::ControlRequest>(QStringLiteral("switch"), modelId, timeoutS, runtimeId,
                                                                     settingsPayload, forceRestart);
            QMetaObject::invokeMethod(
                qApp, [self, request] {
                    if (self)
                        self->handleControlRequest(request);
                    else
                        request->fail(QStringLiteral("AutoTuner is shutting down."), 503, QStringLiteral("shutting_down"), true);
                },
                Qt::QueuedConnection);
            return request->wait();
        };
        o.stopCallback = [self](double timeoutS) -> Json {
            auto request = std::make_shared<control::ControlRequest>(QStringLiteral("stop"), QString(), timeoutS);
            QMetaObject::invokeMethod(
                qApp, [self, request] {
                    if (self)
                        self->handleControlRequest(request);
                    else
                        request->complete(Json{{"status", "stopped"}});
                },
                Qt::QueuedConnection);
            return request->wait();
        };
        // 5.7.3 settings endpoints: executed on the GUI thread like switch/stop.
        auto settingsCallback = [self](const QString &action) {
            return [self, action](const QString &modelId, const Json &payload) -> Json {
                auto request = std::make_shared<control::ControlRequest>(action, modelId, 30.0, QString(), payload);
                QMetaObject::invokeMethod(
                    qApp, [self, request] {
                        if (self)
                            self->handleControlRequest(request);
                        else
                            request->fail(QStringLiteral("AutoTuner is shutting down."), 503, QStringLiteral("shutting_down"),
                                          true);
                    },
                    Qt::QueuedConnection);
                return request->wait();
            };
        };
        o.getSettingsCallback = settingsCallback(QStringLiteral("get_settings"));
        o.updateSettingsCallback = settingsCallback(QStringLiteral("update_settings"));
        o.resetSettingsCallback = settingsCallback(QStringLiteral("reset_settings"));
        o.loraUpdatedCallback = [self](const Json &adapters) {
            QMetaObject::invokeMethod(
                qApp, [self, adapters] {
                    if (self && self->m_controlApiRecord)
                        self->setLiveLoras(self->m_controlApiRecord, adapters);
                },
                Qt::QueuedConnection);
        };
        o.logCallback = [self](const QString &msg) {
            QMetaObject::invokeMethod(
                qApp, [self, msg] {
                    if (self)
                        self->log(msg);
                },
                Qt::QueuedConnection);
        };
        o.switchTimeoutS = 900.0;
        o.runtimeProbe = [](const control::ApiRuntime &runtime) {
            if (runtime.serverBinary.isEmpty())
                return runtime;
            control::ApiRuntime r = runtime;
            r.build = llama::probeBuildNumber(runtime.serverBinary);
            r.buildInfo = llama::probeBuildInfo(runtime.serverBinary);
            return r;
        };
        m_controlApi = std::make_shared<control::ControlApiServer>(std::move(o));
        refreshControlApiCatalogue();
        const QString endpoint = m_controlApi->start();
        writeControlDiscovery(true);
        log(QStringLiteral("[Control API] OpenAI endpoint ready: %1/v1 (bearer authentication required).").arg(endpoint));
        return true;
    } catch (const std::exception &exc) {
        m_controlApi.reset();
        writeControlDiscovery(false);
        log(QStringLiteral("[Control API] Could not start on port %1: %2").arg(port).arg(QString::fromStdString(exc.what())));
        return false;
    }
}

void MainWindow::stopControlApi()
{
    std::shared_ptr<control::ControlApiServer> api = std::move(m_controlApi);
    m_controlApi.reset();
    if (api)
        api->stop();
    writeControlDiscovery(false);
}

QString MainWindow::controlDiscoveryPath() const
{
    return QDir(QFileInfo(settings::settingsFileLocation()).absolutePath()).filePath(control::kDiscoveryFileName);
}

void MainWindow::writeControlDiscovery(bool enabled)
{
    Json payload;
    if (enabled && m_controlApi && m_controlApi->running())
        payload = control::discoveryPayload(true, m_controlApi->port(), m_controlApi->token(),
                                            QStringLiteral(AUTOTUNER_APP_VERSION), QCoreApplication::applicationPid(),
                                            QDateTime::currentDateTimeUtc().toString(QStringLiteral("yyyy-MM-ddTHH:mm:ss'Z'")),
                                            m_controlApi->host());
    else
        payload = control::discoveryPayload(false, settings::getControlApiPort(), QString(),
                                            QStringLiteral(AUTOTUNER_APP_VERSION), QCoreApplication::applicationPid());
    if (!control::writeDiscoveryFile(controlDiscoveryPath(), payload))
        log(QStringLiteral("[Control API] Could not write the discovery file %1").arg(controlDiscoveryPath()));
}

void MainWindow::refreshControlApiCatalogue()
{
    try {
        QList<control::ApiRuntime> runtimes;
        QHash<QString, QString> runtimePaths;
        QString defaultId;
        QSet<QString> used;
        const int current = m_forkCombo->currentIndex();
        for (int i = 0; i < m_forkCombo->count(); ++i) {
            const QVariant itemValue = m_forkCombo->itemData(i);
            if (!itemValue.isValid())
                continue;
            const QString label = m_forkCombo->itemText(i).trimmed();
            const QString root = itemValue.toString();
            QString id = control::controlRuntimeId(label);
            if (used.contains(id)) {
                int suffix = 2;
                while (used.contains(QStringLiteral("%1-%2").arg(id).arg(suffix)))
                    ++suffix;
                id = QStringLiteral("%1-%2").arg(id).arg(suffix);
            }
            used.insert(id);
            const QString binary = launcher::serverBinaryInFork(root, windowsHost()).value_or(QString());
            control::ApiRuntime r;
            r.id = id;
            r.label = label;
            r.serverBinary = binary;
            r.backend = control::controlRuntimeBackend(label, binary.isEmpty() ? root : binary);
            r.isDefault = i == current;
            r.available = !binary.isEmpty();
            r.unavailableReason = binary.isEmpty() ? QStringLiteral("No runnable llama-server found in this build.") : QString();
            runtimes << r;
            runtimePaths.insert(id, root);
            if (i == current)
                defaultId = id;
        }
        const QList<control::ApiModel> models = control::controlApiCatalogue(m_allEntries, m_profiles, defaultId);
        QHash<QString, QString> modelPaths;
        for (const auto &m : models)
            if (m.runnable)
                modelPaths.insert(m.id, m.path);
        if (m_controlApi) {
            m_controlApi->updateRuntimes(runtimes, defaultId);
            m_controlApi->updateModels(models);
        }
        m_controlModelPaths = modelPaths;
        m_controlRuntimePaths = runtimePaths;
    } catch (const std::exception &exc) {
        log(QStringLiteral("[Control API] Could not refresh model catalogue: %1").arg(QString::fromStdString(exc.what())));
    }
}

void MainWindow::refreshControlRuntimes()
{
    if (m_controlApi)
        refreshControlApiCatalogue();
}

void MainWindow::stopSpecificServer(const std::shared_ptr<ServerRecord> &record)
{
    if (!m_servers.contains(record))
        return;
    const int index = m_serverCombo->findData(record->id);
    if (index >= 0)
        m_serverCombo->setCurrentIndex(index);
    stopServer();
}

void MainWindow::handleControlRequest(const std::shared_ptr<control::ControlRequest> &request)
{
    if (m_controlClosing) {
        request->fail(QStringLiteral("AutoTuner is shutting down."), 503, QStringLiteral("shutting_down"), true);
        return;
    }
    if (request->action == QLatin1String("stop")) {
        auto record = m_controlApiRecord;
        // 5.8.0: a forced stop also reaches a server started by hand.
        if (!record || !m_servers.contains(record))
            record = latestManualServerRecord();
        if (record && m_servers.contains(record)) {
            QPointer<TerminalProcess> process = record->proc;
            stopSpecificServer(record);
            if (process && !process->hasStopped()) {
                // Large multi-GPU / host-offloaded models need time to release their memory.
                waitForControlProcess(request, process, steadyMs() + 45000, [this, request] {
                    syncControlApiActiveServer();
                    request->complete(Json{{"status", "stopped"}});
                });
                return;
            }
        } else {
            m_controlApiRecord.reset();
            if (m_controlApi)
                m_controlApi->clearActive();
        }
        syncControlApiActiveServer();
        request->complete(Json{{"status", "stopped"}});
        return;
    }
    if (request->action == QLatin1String("get_settings") || request->action == QLatin1String("update_settings")
        || request->action == QLatin1String("reset_settings")) {
        handleControlSettingsRequest(request);
        return;
    }
    if (request->action != QLatin1String("switch")) {
        request->fail(QStringLiteral("Unknown control action."), 400, QStringLiteral("invalid_action"));
        return;
    }
    if (benchmarkRunning() || m_ocrThread != nullptr) {
        request->fail(QStringLiteral("AutoTuner is busy with an exclusive benchmark or OCR workflow."), 409,
                      QStringLiteral("autotuner_busy"), true);
        return;
    }
    if (!m_system) {
        request->fail(QStringLiteral("Hardware detection is still running; retry in a moment."), 503,
                      QStringLiteral("hardware_pending"), true);
        return;
    }
    const QString path = m_controlModelPaths.value(request->modelId);
    std::optional<gguf::ModelEntry> entry;
    if (!path.isEmpty())
        for (const auto &e : m_allEntries)
            if (e.path == path) {
                entry = e;
                break;
            }
    if (!entry) {
        request->fail(QStringLiteral("The model '%1' is no longer available.").arg(request->modelId), 404,
                      QStringLiteral("model_not_found"), true);
        return;
    }
    QString requestedRuntime = request->runtimeId;
    if (!requestedRuntime.isEmpty()) {
        const QString root = m_controlRuntimePaths.value(requestedRuntime);
        if (root.isEmpty()) {
            request->fail(QStringLiteral("The llama-server runtime '%1' is not available; read GET /api/v1/runtimes.")
                              .arg(requestedRuntime),
                          409, QStringLiteral("runtime_unavailable"), true);
            return;
        }
        if (!selectControlRuntime(root)) {
            request->fail(QStringLiteral("The llama-server runtime '%1' could not be selected in the toolbar.")
                              .arg(requestedRuntime),
                          409, QStringLiteral("runtime_unavailable"), true);
            return;
        }
    } else {
        requestedRuntime = currentControlRuntimeId();
    }
    // 5.7.3: switch with "settings" persists the patch before the (re)start.
    if (!request->payload.empty()) {
        try {
            controlApplySettingsPatch(request->modelId, *entry, request->payload);
        } catch (const control::ControlApiError &exc) {
            request->fail(QString::fromStdString(exc.what()), exc.status, exc.code, true);
            return;
        } catch (const std::exception &exc) {
            request->fail(QStringLiteral("Invalid switch settings: %1").arg(QString::fromStdString(exc.what())), 400,
                          QStringLiteral("invalid_request"), true);
            return;
        }
    }
    const auto active = m_controlApiRecord;
    if (active && m_servers.contains(active)) {
        if (!request->forceRestart && active->controlModelId == request->modelId
            && (requestedRuntime.isEmpty() || active->controlRuntimeId == requestedRuntime)) {
            if (active->ready)
                request->complete(controlRecordResult(*active));
            else
                active->controlRequests << request;
            return;
        }
        QPointer<TerminalProcess> process = active->proc;
        stopSpecificServer(active);
        m_controlApiRecord.reset();
        if (process && !process->hasStopped()) {
            const gguf::ModelEntry e = *entry;
            // 5.7.7: large multi-GPU / host-offloaded models can take more than
            // 15 s to release their GPU allocations on Windows.
            waitForControlProcess(request, process, steadyMs() + 45000, [this, request, e] { launchControlEntry(request, e); });
            return;
        }
    } else {
        m_controlApiRecord.reset();
        // 5.8.0: a plain switch to the model a manual server already runs reuses it.
        const auto manual = latestManualServerRecord();
        if (manual && !request->forceRestart && request->payload.empty() && !manual->entry.path.isEmpty()
            && QDir::cleanPath(manual->entry.path) == QDir::cleanPath(entry->path)
            && (requestedRuntime.isEmpty() || manual->controlRuntimeId == requestedRuntime)) {
            if (manual->ready)
                request->complete(controlRecordResult(*manual));
            else
                manual->controlRequests << request;
            return;
        }
    }
    launchControlEntry(request, *entry);
}

void MainWindow::waitForControlProcess(const std::shared_ptr<control::ControlRequest> &request,
                                       QPointer<TerminalProcess> process, qint64 deadlineMs, std::function<void()> onStopped)
{
    if (request->done())
        return;
    if (!process || process->hasStopped()) {
        onStopped();
        return;
    }
    if (m_controlClosing) {
        request->fail(QStringLiteral("AutoTuner is shutting down."), 503, QStringLiteral("shutting_down"));
        return;
    }
    if (steadyMs() >= deadlineMs) {
        request->fail(QStringLiteral("The previous llama-server did not exit; the new model was not started."), 504,
                      QStringLiteral("stop_timeout"));
        return;
    }
    QTimer::singleShot(50, this, [this, request, process, deadlineMs, onStopped] {
        waitForControlProcess(request, process, deadlineMs, onStopped);
    });
}

void MainWindow::launchControlEntry(const std::shared_ptr<control::ControlRequest> &request, const gguf::ModelEntry &entry)
{
    if (request->done())
        return;
    // 5.7.7: the preview is rebuilt after launchServerImpl probed fresh
    // VRAM/RAM, so the readings taken while the previous model was still
    // unloading do not produce a spurious memory warning.
    m_deferControlPreview = true;
    showConfig(entry);
    m_deferControlPreview = false;
    selectModelPath(entry.path, m_modelViewMode == QLatin1String("tree"));
    std::shared_ptr<ServerRecord> record;
    try {
        record = launchServerImpl(false);
    } catch (const std::exception &exc) {
        log(QStringLiteral("[Control API] Launch raised %1").arg(QString::fromStdString(exc.what())));
        if (m_currentEntry && m_currentEntry->path == entry.path)
            refreshConfigPreview();
        request->fail(QStringLiteral("AutoTuner could not start the requested model: %1").arg(QString::fromStdString(exc.what())),
                      500, QStringLiteral("launch_exception"));
        return;
    }
    if (m_currentEntry && m_currentEntry->path == entry.path)
        refreshConfigPreview();
    if (!record) {
        request->fail(m_lastLaunchError.isEmpty() ? QStringLiteral("AutoTuner could not start the requested model.")
                                                  : m_lastLaunchError,
                      409, QStringLiteral("launch_failed"));
        return;
    }
    record->controlModelId = request->modelId;
    record->controlRuntimeId = currentControlRuntimeId();
    record->controlRequests = {request};
    const qint64 deadline = std::chrono::duration_cast<std::chrono::milliseconds>(request->deadline().time_since_epoch()).count();
    record->controlDeadlineMs = std::max(steadyMs(), deadline - 500);
    m_controlApiRecord = record;
    if (record->ready)
        completeControlRecord(*record);
}

QString MainWindow::currentControlRuntimeId() const
{
    const QVariant itemValue = m_forkCombo->currentData();
    if (!itemValue.isValid())
        return {};
    const QString current = settings::normcase(settings::pyResolve(itemValue.toString()));
    for (auto it = m_controlRuntimePaths.cbegin(); it != m_controlRuntimePaths.cend(); ++it)
        if (settings::normcase(settings::pyResolve(it.value())) == current)
            return it.key();
    return control::controlRuntimeId(m_forkCombo->currentText());
}

bool MainWindow::selectControlRuntime(const QString &root)
{
    const QString wanted = settings::normcase(settings::pyResolve(root));
    for (int i = 0; i < m_forkCombo->count(); ++i) {
        const QVariant itemValue = m_forkCombo->itemData(i);
        if (!itemValue.isValid() || settings::normcase(settings::pyResolve(itemValue.toString())) != wanted)
            continue;
        if (i != m_forkCombo->currentIndex()) {
            log(QStringLiteral("[Control API] Selecting llama build '%1'").arg(m_forkCombo->itemText(i)));
            m_forkCombo->setCurrentIndex(i);
        }
        return true;
    }
    return false;
}

std::shared_ptr<ServerRecord> MainWindow::latestManualServerRecord() const
{
    for (auto it = m_servers.crbegin(); it != m_servers.crend(); ++it) {
        const auto &rec = *it;
        if (!rec || rec == m_ocrServerRecord || rec == m_controlApiRecord)
            continue;
        return rec;
    }
    return nullptr;
}

void MainWindow::syncControlApiActiveServer()
{
    if (!m_controlApi)
        return;
    if (m_controlApiRecord && m_servers.contains(m_controlApiRecord))
        return;
    const auto rec = latestManualServerRecord();
    if (!rec) {
        m_controlApi->clearExternal();
        return;
    }
    QString modelId = rec->controlModelId;
    if (modelId.isEmpty() && !rec->entry.path.isEmpty()) {
        const QString wanted = QDir::cleanPath(rec->entry.path);
        for (auto it = m_controlModelPaths.cbegin(); it != m_controlModelPaths.cend(); ++it)
            if (QDir::cleanPath(it.value()) == wanted) {
                modelId = it.key();
                break;
            }
    }
    if (modelId.isEmpty())
        modelId = !rec->alias.isEmpty() ? rec->alias : (!rec->model.isEmpty() ? rec->model : QStringLiteral("manual"));
    const QString runtimeId = !rec->controlRuntimeId.isEmpty() ? rec->controlRuntimeId : currentControlRuntimeId();
    m_controlApi->syncExternalServer(modelId, !rec->alias.isEmpty() ? rec->alias : (!rec->model.isEmpty() ? rec->model : modelId),
                                     !rec->clientBaseUrl.isEmpty() ? rec->clientBaseUrl : rec->baseUrl,
                                     control::extractServerApiKey(rec->command), runtimeId,
                                     rec->ready ? controlStatusDetail(*rec) : Json::object(), rec->ready);
}

Json MainWindow::controlRecordResult(const ServerRecord &record) const
{
    const auto key = control::extractServerApiKey(record.command);
    return Json{{"backend_url", (record.clientBaseUrl.isEmpty() ? record.baseUrl : record.clientBaseUrl).toStdString()},
                {"backend_api_key", key ? Json(key->toStdString()) : Json(nullptr)},
                {"alias", (record.alias.isEmpty() ? record.model : record.alias).toStdString()},
                {"detail", controlStatusDetail(record)}};
}

Json MainWindow::controlStatusDetail(const ServerRecord &record) const
{
    const QStringList &command = record.command;
    const QString binary = !record.runtimeBinary.isEmpty() ? record.runtimeBinary : command.value(0);
    QString backend;
    if (m_system && !m_system->gpus.isEmpty()) {
        QSet<QString> backends;
        for (const auto &g : m_system->gpus)
            if (g.runtimeBackend && !g.runtimeBackend->isEmpty())
                backends.insert(settings::normalisePerformanceBackend(*g.runtimeBackend));
        backends.remove(QString());
        if (backends.size() == 1)
            backend = *backends.begin();
    }
    if (backend.isEmpty())
        backend = control::controlRuntimeBackend(record.forkLabel, binary);
    const bool hasBuild = record.llamaBuild && *record.llamaBuild;
    Json runtime{{"id", jsonOrNull(record.controlRuntimeId)},
                 {"label", jsonOrNull(record.forkLabel)},
                 {"server_binary", jsonOrNull(binary)},
                 {"backend", backend.toStdString()},
                 {"build", hasBuild ? Json(QStringLiteral("b%1").arg(*record.llamaBuild).toStdString()) : Json(nullptr)},
                 {"build_number", hasBuild ? Json(*record.llamaBuild) : Json(nullptr)},
                 {"build_info", binary.isEmpty() ? Json(nullptr) : Json(llama::probeBuildInfo(binary).toStdString())}};
    auto cmdValue = [&](const QStringList &flags) {
        const auto v = control::commandValue(command, flags);
        return v ? Json(v->toStdString()) : Json(nullptr);
    };
    const gguf::ModelEntry &entry = record.entry;
    const Json loras = record.liveLoras ? *record.liveLoras : record.configuredLoras;
    const gguf::EngramInfo engram = gguf::engramInfo(entry);
    Json plePath = cmdValue({QStringLiteral("--ple"), QStringLiteral("--shard")});
    if (plePath.is_null() && entry.launchPle())
        plePath = QDir::toNativeSeparators(*entry.launchPle()).toStdString();
    Json model{{"id", jsonOrNull(record.controlModelId)},
               {"name", jsonOrNull(record.model)},
               {"path", nullptr},
               {"quant", nullptr},
               {"ftype", nullptr},
               {"params_b", nullptr},
               {"size_bytes", nullptr},
               {"architecture", nullptr},
               {"draft_model_path", cmdValue({QStringLiteral("-md"), QStringLiteral("--model-draft")})},
               {"mmproj_path", cmdValue({QStringLiteral("--mmproj")})},
               {"ple_shard_path", plePath},
               {"engram_quant", jsonOrNull(engram.quant)},
               {"engram_source", jsonOrNull(engram.source)},
               {"engram_file", jsonOrNull(engram.fileName)},
               {"lora_adapters", loras},
               {"profile", jsonOrNull(record.profileName)},
               {"profile_file", jsonOrNull(record.profileFile)}};
    if (!entry.path.isEmpty()) {
        model["path"] = entry.path.toStdString();
        const QString quant = control::controlQuantLabel(entry.name);
        model["quant"] = jsonOrNull(quant);
        model["ftype"] = model["quant"];
        const double params = tuning::extractParamsBillion(entry.name);
        model["params_b"] = params > 0 ? Json(params) : Json(nullptr);
        model["size_bytes"] = entry.sizeBytes ? Json(entry.sizeBytes) : Json(nullptr);
        model["architecture"] = jsonOrNull(entry.architecture());
    }
    if (model["path"].is_null())
        model["path"] = cmdValue({QStringLiteral("-m"), QStringLiteral("--model")});
    const tuning::TunedConfig &cfg = record.cfg;
    Json launch{{"ctx_size", cfg.ctx},
                {"gpu_layers", cfg.ngl},
                {"threads", cfg.threads},
                {"batch_threads", cfg.batchThreads},
                {"batch", cfg.batch},
                {"ubatch", cfg.ubatch},
                {"kv_type_k", cfg.cacheK.toStdString()},
                {"kv_type_v", cfg.cacheV.toStdString()},
                {"flash_attention", cmdValue({QStringLiteral("-fa"), QStringLiteral("--flash-attn")})},
                {"spec_type", cmdValue({QStringLiteral("--spec-type")})},
                {"draft_n_max", nullptr},
                {"draft_n_min", nullptr},
                {"draft_ngl", nullptr},
                {"draft_p_min", nullptr},
                {"ple_shard", plePath},
                {"lora_adapters", loras},
                {"lora_init_without_apply", command.contains(QStringLiteral("--lora-init-without-apply"))},
                {"main_gpu", cfg.mainGpu ? Json(*cfg.mainGpu) : Json(nullptr)},
                {"tensor_split", cfg.tensorSplit ? Json(cfg.tensorSplit->toStdString()) : Json(nullptr)},
                {"parallel", nullptr},
                {"thinking", record.thinking},
                {"profile", model["profile"]},
                {"performance_target", jsonOrNull(record.performanceTarget)},
                {"mode", jsonOrNull(record.mode)},
                {"load_mode", cfg.loadMode.toStdString()},
                {"n_cpu_moe", cfg.nCpuMoe ? Json(*cfg.nCpuMoe) : Json(nullptr)},
                {"port", record.port}};
    if (const auto v = control::commandValue(command, {QStringLiteral("--spec-draft-n-max"), QStringLiteral("--draft-max")}))
        launch["draft_n_max"] = intOrRaw(*v);
    if (const auto v = control::commandValue(command, {QStringLiteral("--spec-draft-n-min"), QStringLiteral("--draft-min")}))
        launch["draft_n_min"] = intOrRaw(*v);
    if (const auto v = control::commandValue(command, {QStringLiteral("--spec-draft-ngl"), QStringLiteral("-ngld"),
                                                       QStringLiteral("--gpu-layers-draft")}))
        launch["draft_ngl"] = intOrRaw(*v);
    if (const auto v = control::commandValue(command, {QStringLiteral("--spec-draft-p-min"), QStringLiteral("--draft-p-min")})) {
        bool ok = false;
        const double p = v->toDouble(&ok);
        launch["draft_p_min"] = ok ? Json(p) : Json(v->toStdString());
    }
    if (const auto v = control::commandValue(command, {QStringLiteral("-np"), QStringLiteral("--parallel")}))
        launch["parallel"] = intOrRaw(*v);
    if (launch["flash_attention"].is_null())
        launch["flash_attention"] = cfg.flashAttn ? "on" : "off";
    {
        // 5.7.3: modeled overrides, reasoning and the remaining launch values.
        const Json vals = expertValuesFromCfg(cfg);
        auto positive = [](long long v) { return v != 0 ? Json(v) : Json(nullptr); };
        launch["expert_used_count"] = cfg.expertUsedCount ? Json(*cfg.expertUsedCount) : Json(nullptr);
        launch["expert_used_count_default"] = positive(cfg.expertUsedCountDefault);
        launch["indexer_top_k"] = cfg.indexerTopK ? Json(*cfg.indexerTopK) : Json(nullptr);
        launch["indexer_top_k_default"] = positive(cfg.indexerTopKDefault);
        launch["indexer_kpool"] = positive(cfg.indexerKpool);
        launch["yarn_attn_factor"] =
            tuning::normalizeYarnAttnFactor(cfg.yarnAttnFactor) > 0.0 ? Json(cfg.yarnAttnFactor) : Json(nullptr);
        launch["reasoning_effort"] = vals["reasoning"];
        launch["reasoning_format"] = vals["reasoning_format"];
        launch["reasoning_budget"] = vals["think_budget"];
        launch["reasoning_budget_message"] =
            vals["think_budget_message"].get<std::string>().empty() ? Json(nullptr) : vals["think_budget_message"];
        launch["reasoning_preserve"] = vals["reasoning_preserve"];
        launch["moe_cache_mib"] = cfg.moeDeviceCacheMib;
        launch["moe_cache_host_mib"] = cfg.moeHostCacheMib;
        launch["moe_cache_mode"] = vals["moe_cache_mode"];
        if (cfg.isMoe && tuning::isNativeMoeMode(cfg.moeCacheMode)) {
            // Not passed: the values the server reported, or unknown.
            tuning::TunedConfig used = cfg;
            tuning::applyMoeFitReport(used, record.moeFit, gguf::layerCount(entry.metadata));
            const Json picked{{"threads", used.threads},
                              {"batch_threads", used.batchThreads},
                              {"batch", record.moeFit.batch ? Json(used.batch) : Json(nullptr)},
                              {"ubatch", used.ubatch},
                              {"load_mode", used.loadMode.toStdString()},
                              {"n_cpu_moe", used.nCpuMoe ? Json(*used.nCpuMoe) : Json(nullptr)},
                              {"moe_device_cache", record.moeFit.cacheMib}};
            for (const QString &key : tuning::moeFitManagedKeys())
                if (tuning::moeFitPicks(cfg, key))
                    launch[key == QLatin1String("moe_device_cache") ? std::string("moe_cache_mib") : key.toStdString()] =
                        record.moeFit.applied() ? picked[key.toStdString()] : Json(nullptr);
            launch["moe_fit"] = record.moeFit.toJson();
        }
        launch["swa_full"] = vals["swa_full"];
        launch["backend_sampling"] = vals["backend_sampling"];
        launch["kv_unified"] = vals["kv_unified"];
        launch["kv_unified_effective"] = cfg.kvUnifiedEffective;
        launch["effective_ctx_per_slot"] = tuning::effectiveCtxPerSlot(cfg);
        launch["chat_agent"] = vals["chat_agent"];
        launch["no_warmup"] = vals["no_warmup"];
        launch["sleep_idle_seconds"] = vals["sleep_idle_seconds"];
        launch["rope_scaling"] = cfg.ropeScaling;
        launch["rope_scale_factor"] = cfg.ropeScaleFactor != 0.0 ? cfg.ropeScaleFactor : 1.0;
        launch["sampling"] = cfg.sampling.is_object() ? cfg.sampling : Json::object();
    }
    Json devices = Json::array();
    if (m_system)
        for (const auto &g : m_system->gpus) {
            const QString b = g.runtimeBackend ? settings::normalisePerformanceBackend(*g.runtimeBackend) : QString();
            devices.push_back(Json{{"index", g.index},
                                   {"name", g.name.toStdString()},
                                   {"vendor", g.vendor.toStdString()},
                                   {"backend", jsonOrNull(b)},
                                   {"device", g.runtimeDevice ? Json(g.runtimeDevice->toStdString()) : Json(nullptr)},
                                   {"vram_mb", g.totalVramMb},
                                   {"free_vram_mb", g.freeVramMb}});
        }
    Json env = Json::object();
    for (const auto &[k, v] : cfg.envOverrides) {
        const QString upper = k.toUpper();
        if (upper.contains(QLatin1String("KEY")) || upper.contains(QLatin1String("TOKEN"))
            || upper.contains(QLatin1String("SECRET")) || upper.contains(QLatin1String("PASS")))
            continue;
        env[k.toStdString()] = v.toStdString();
    }
    Json commandLine = Json::array();
    for (const QString &a : control::redactedCommandList(command))
        commandLine.push_back(a.toStdString());
    const qint64 pid = record.proc ? record.proc->pid() : 0;
    std::optional<QString> logPath = record.proc ? record.proc->logPath() : std::nullopt;
    return Json{{"pid", pid ? Json(pid) : Json(nullptr)},
                {"log_path", logPath ? Json(logPath->toStdString()) : Json(nullptr)},
                {"runtime", runtime},
                {"model", model},
                {"launch", launch},
                {"memory", tuning::memoryBreakdown(cfg, m_system ? &*m_system : nullptr)},
                {"devices", devices},
                {"env", env},
                {"command_line", commandLine}};
}

void MainWindow::completeControlRecord(ServerRecord &record)
{
    if (record.controlRequests.isEmpty() && record.controlDeadlineMs == 0)
        return;
    const Json result = controlRecordResult(record);
    record.controlDeadlineMs = 0;
    const auto pending = std::exchange(record.controlRequests, {});
    for (const auto &r : pending)
        r->complete(result);
}

void MainWindow::failControlRecord(ServerRecord &record, const QString &message, int status, const QString &code)
{
    record.controlDeadlineMs = 0;
    const auto pending = std::exchange(record.controlRequests, {});
    for (const auto &r : pending)
        r->fail(message, status, code);
    if (m_controlApiRecord && m_controlApiRecord.get() == &record) {
        m_controlApiRecord.reset();
        if (m_controlApi)
            m_controlApi->clearActive(record.controlModelId);
    }
}

} // namespace autotuner::gui
