#include "control/ControlApi.h"

#include "gguf/LoraAdapters.h"

#include <QCryptographicHash>
#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QHostAddress>
#include <QLocale>
#include <QSaveFile>
#include <QTcpServer>
#include <QThreadPool>
#include <QtConcurrent/QtConcurrentMap>
#include <QTcpSocket>
#include <QUrl>
#include <QUrlQuery>

#include <algorithm>
#include <cmath>
#include <thread>

#ifndef AUTOTUNER_APP_VERSION
#define AUTOTUNER_APP_VERSION "0"
#endif

namespace autotuner::control {

namespace {

constexpr qint64 kControlBodyLimit = 1024 * 1024;
constexpr double kMinSwitchTimeoutS = 1.0;
constexpr double kMaxSwitchTimeoutS = 24 * 60 * 60.0;
constexpr qint64 kProxyBodyLimit = 128LL * 1024 * 1024;
constexpr int kUpstreamTimeoutMs = 900 * 1000;
constexpr int kClientReadTimeoutMs = 60 * 1000; // bounded wait for request headers/body
constexpr int kMaxLine = 65536;
constexpr int kMaxHeaders = 100;

const QSet<QString> &hopByHop()
{
    static const QSet<QString> s{QStringLiteral("connection"),        QStringLiteral("keep-alive"),
                                 QStringLiteral("proxy-authenticate"), QStringLiteral("proxy-authorization"),
                                 QStringLiteral("te"),                QStringLiteral("trailer"),
                                 QStringLiteral("transfer-encoding"), QStringLiteral("upgrade")};
    return s;
}

std::string dumpCompact(const Json &j)
{
    return j.dump(-1, ' ', false, Json::error_handler_t::replace);
}

QString reasonPhrase(int status)
{
    switch (status) {
    case 200: return QStringLiteral("OK");
    case 201: return QStringLiteral("Created");
    case 204: return QStringLiteral("No Content");
    case 400: return QStringLiteral("Bad Request");
    case 401: return QStringLiteral("Unauthorized");
    case 403: return QStringLiteral("Forbidden");
    case 404: return QStringLiteral("Not Found");
    case 405: return QStringLiteral("Method Not Allowed");
    case 408: return QStringLiteral("Request Timeout");
    case 409: return QStringLiteral("Conflict");
    case 413: return QStringLiteral("Request Entity Too Large");
    case 431: return QStringLiteral("Request Header Fields Too Large");
    case 500: return QStringLiteral("Internal Server Error");
    case 501: return QStringLiteral("Not Implemented");
    case 502: return QStringLiteral("Bad Gateway");
    case 503: return QStringLiteral("Service Unavailable");
    case 504: return QStringLiteral("Gateway Timeout");
    default: return QString();
    }
}

QString httpDate()
{
    return QLocale::c().toString(QDateTime::currentDateTimeUtc(), QStringLiteral("ddd, dd MMM yyyy hh:mm:ss")) +
           QStringLiteral(" GMT");
}

double nowEpoch()
{
    return double(QDateTime::currentMSecsSinceEpoch()) / 1000.0;
}

[[maybe_unused]] bool isLoopbackHostName(const QString &host, QString *compressed = nullptr)
{
    QHostAddress addr;
    if (!addr.setAddress(host))
        return false;
    if (compressed)
        *compressed = addr.toString();
    return addr.isLoopback();
}

} // namespace

const QStringList &runtimeBackends()
{
    static const QStringList s{QStringLiteral("vulkan"), QStringLiteral("hip"),   QStringLiteral("cuda"),
                               QStringLiteral("sycl"),   QStringLiteral("metal"), QStringLiteral("opencl"),
                               QStringLiteral("cpu"),    QStringLiteral("unknown")};
    return s;
}

ControlApiError::ControlApiError(const QString &message, int status_, QString code_, bool backendUntouched_)
    : std::runtime_error(message.toStdString()), status(status_), code(std::move(code_)), backendUntouched(backendUntouched_)
{
}

// ---------------------------------------------------------------------------

Json ApiModel::openaiDict() const
{
    Json input = Json::array();
    for (const QString &t : inputTypes.isEmpty() ? QStringList{QStringLiteral("text")} : inputTypes)
        input.push_back(t.toStdString());
    return Json{{"id", id.toStdString()},
                {"object", "model"},
                {"created", 0},
                {"owned_by", "autotuner"},
                {"name", name.toStdString()},
                {"context_window", std::max<long long>(1, contextWindow)},
                {"max_tokens", std::max<long long>(1, maxTokens)},
                {"reasoning", reasoning},
                {"input", input}};
}

Json ApiModel::controlDict() const
{
    Json j = openaiDict();
    auto orNull = [](const QString &s) { return s.isEmpty() ? Json(nullptr) : Json(s.toStdString()); };
    j["path"] = path.toStdString();
    j["runnable"] = runnable;
    j["unavailable_reason"] = unavailableReason.toStdString();
    j["size_bytes"] = sizeBytes > 0 ? Json(sizeBytes) : Json(nullptr);
    j["quant"] = orNull(quant);
    j["params_b"] = paramsB > 0 ? Json(paramsB) : Json(nullptr);
    j["family"] = orNull(family);
    j["architecture"] = orNull(architecture);
    j["default_runtime_id"] = orNull(defaultRuntimeId);
    j["is_moe"] = isMoe;
    j["expert_count"] = expertCount > 0 ? Json(expertCount) : Json(nullptr);
    j["expert_used_count_default"] = expertUsedCountDefault > 0 ? Json(expertUsedCountDefault) : Json(nullptr);
    j["expert_used_count_overridable"] = expertUsedCountOverridable;
    j["indexer_top_k_default"] = indexerTopKDefault > 0 ? Json(indexerTopKDefault) : Json(nullptr);
    j["indexer_kpool"] = indexerKpool > 1 ? Json(indexerKpool) : Json(nullptr);
    j["available_loras"] = availableLoras;
    j["lora_count"] = availableLoras.size();
    return j;
}

Json ApiRuntime::runtimeDict() const
{
    QString b = backend.trimmed().toLower();
    if (b.isEmpty() || !runtimeBackends().contains(b))
        b = QStringLiteral("unknown");
    const bool hasBuild = build && *build;
    return Json{{"id", id.toStdString()},
                {"label", label.toStdString()},
                {"server_binary", serverBinary.toStdString()},
                {"backend", b.toStdString()},
                {"build", hasBuild ? Json(QStringLiteral("b%1").arg(*build).toStdString()) : Json(nullptr)},
                {"build_number", hasBuild ? Json(*build) : Json(nullptr)},
                {"build_info", buildInfo.isEmpty() ? Json(nullptr) : Json(buildInfo.toStdString())},
                {"is_default", isDefault},
                {"available", available},
                {"unavailable_reason", unavailableReason.toStdString()}};
}

// ---------------------------------------------------------------------------

ControlRequest::ControlRequest(QString action_, QString modelId_, double timeoutS_, QString runtimeId_, Json payload_,
                               bool forceRestart_)
    : action(std::move(action_)), modelId(std::move(modelId_)), timeoutS(timeoutS_), runtimeId(std::move(runtimeId_)),
      payload(payload_.is_object() ? std::move(payload_) : Json::object()), forceRestart(forceRestart_),
      m_created(std::chrono::steady_clock::now())
{
}

bool ControlRequest::done() const
{
    std::lock_guard lock(m_mutex);
    return m_done;
}

std::chrono::steady_clock::time_point ControlRequest::deadline() const
{
    return m_created + std::chrono::milliseconds(qint64(std::max(0.1, timeoutS) * 1000.0));
}

void ControlRequest::complete(const Json &result)
{
    {
        std::lock_guard lock(m_mutex);
        if (m_done)
            return;
        m_result = result.is_object() ? result : Json::object();
        m_done = true;
    }
    m_cv.notify_all();
}

void ControlRequest::fail(const QString &message, int status, const QString &code, bool backendUntouched)
{
    {
        std::lock_guard lock(m_mutex);
        if (m_done)
            return;
        m_error.emplace(message, status, code, backendUntouched);
        m_done = true;
    }
    m_cv.notify_all();
}

Json ControlRequest::wait()
{
    std::unique_lock lock(m_mutex);
    const auto timeout = std::chrono::milliseconds(qint64(std::max(0.1, timeoutS) * 1000.0));
    if (!m_cv.wait_for(lock, timeout, [this] { return m_done; })) {
        m_error.emplace(QStringLiteral("AutoTuner did not finish the model operation before the timeout."), 504,
                        QStringLiteral("switch_timeout"));
        m_done = true;
        throw *m_error;
    }
    if (m_error)
        throw *m_error;
    return m_result;
}

// ---------------------------------------------------------------------------

ProxyLease::ProxyLease(QString backendUrl_, QString alias_, std::optional<QString> apiKey, QString modelId_,
                       ControlApiServer *api)
    : backendUrl(std::move(backendUrl_)), alias(std::move(alias_)), backendApiKey(std::move(apiKey)),
      modelId(std::move(modelId_)), m_api(api)
{
}

ProxyLease::~ProxyLease()
{
    release();
}

void ProxyLease::release()
{
    if (m_released)
        return;
    m_released = true;
    m_api->releaseProxyLease();
}

// ---------------------------------------------------------------------------

namespace {
class Listener : public QTcpServer {
public:
    std::function<void(qintptr)> onConnection;

protected:
    void incomingConnection(qintptr descriptor) override
    {
        if (onConnection)
            onConnection(descriptor);
    }
};
} // namespace

ControlApiServer::ControlApiServer(Options o)
    : m_host(validatedLoopbackHost(o.host)), m_port(o.port), m_token(o.token),
      m_switch(std::move(o.switchCallback)), m_stop(std::move(o.stopCallback)), m_log(std::move(o.logCallback)),
      m_probe(std::move(o.runtimeProbe)), m_getSettings(std::move(o.getSettingsCallback)),
      m_updateSettings(std::move(o.updateSettingsCallback)), m_resetSettings(std::move(o.resetSettingsCallback)),
      m_loraUpdated(std::move(o.loraUpdatedCallback)),
      m_switchTimeoutS(std::max(1.0, o.switchTimeoutS)),
      m_alive(std::make_shared<std::atomic<bool>>(true))
{
    if (m_port < 0 || m_port > 65535)
        throw std::invalid_argument("API port must be between 0 and 65535");
    if (m_token.size() < 16)
        throw std::invalid_argument("API token must contain at least 16 characters");
}

ControlApiServer::~ControlApiServer()
{
    m_alive->store(false);
    delete m_server; // normally already stopped on the owning thread
}

QString ControlApiServer::baseUrl() const
{
    const QString host = m_host.contains(QLatin1Char(':')) ? QStringLiteral("[%1]").arg(m_host) : m_host;
    return QStringLiteral("http://%1:%2").arg(host).arg(m_port);
}

bool ControlApiServer::running() const
{
    return m_server && m_server->isListening();
}

QString ControlApiServer::start()
{
    if (running())
        return baseUrl();
    auto *listener = new Listener;
    listener->onConnection = [this](qintptr d) { serveConnection(d); };
    if (!listener->listen(QHostAddress(m_host), quint16(m_port))) {
        const QString err = listener->errorString();
        delete listener;
        throw std::runtime_error(err.toStdString());
    }
    m_server = listener;
    m_port = int(listener->serverPort());
    log(QStringLiteral("listening on %1").arg(baseUrl()));
    return baseUrl();
}

void ControlApiServer::stop()
{
    if (m_server) {
        m_server->close();
        delete m_server;
        m_server = nullptr;
    }
    log(QStringLiteral("stopped"));
}

void ControlApiServer::updateModels(const QList<ApiModel> &models)
{
    std::map<QString, ApiModel> catalogue;
    for (const ApiModel &m : models) {
        if (m.id.isEmpty() || catalogue.count(m.id))
            throw std::invalid_argument(("duplicate or empty API model ID: '" + m.id + "'").toStdString());
        catalogue.emplace(m.id, m);
    }
    std::lock_guard lock(m_catalogueLock);
    m_models = std::move(catalogue);
}

void ControlApiServer::updateRuntimes(const QList<ApiRuntime> &runtimes, const QString &defaultRuntimeId)
{
    QSet<QString> seen;
    for (const ApiRuntime &r : runtimes) {
        if (r.id.isEmpty() || seen.contains(r.id))
            throw std::invalid_argument(("duplicate or empty runtime ID: '" + r.id + "'").toStdString());
        seen.insert(r.id);
    }
    QString def = defaultRuntimeId;
    if (!seen.contains(def)) {
        def.clear();
        for (const ApiRuntime &r : runtimes)
            if (r.isDefault) {
                def = r.id;
                break;
            }
    }
    std::lock_guard lock(m_catalogueLock);
    m_runtimes = runtimes;
    m_defaultRuntimeId = def;
}

QList<ApiRuntime> ControlApiServer::runtimes(bool probe) const
{
    QList<ApiRuntime> values;
    {
        std::lock_guard lock(m_catalogueLock);
        values = m_runtimes;
    }
    if (probe && m_probe && !values.isEmpty()) {
        auto probeOne = [this](const ApiRuntime &r) -> ApiRuntime {
            try {
                return m_probe(r);
            } catch (const std::exception &exc) {
                log(QStringLiteral("runtime probe failed for %1: %2").arg(r.id, QString::fromStdString(exc.what())));
                return r;
            }
        };
        if (values.size() == 1) {
            values = {probeOne(values.first())};
        } else {
            // 5.7.7: probe the builds in parallel (up to 8 at a time); a cold
            // probe of many builds otherwise ran into client timeouts.
            QThreadPool pool;
            pool.setMaxThreadCount(int(std::min<qsizetype>(8, values.size())));
            values = QtConcurrent::blockingMapped(&pool, values, probeOne);
        }
    }
    return values;
}

QString ControlApiServer::defaultRuntimeId() const
{
    std::lock_guard lock(m_catalogueLock);
    return m_defaultRuntimeId;
}

QList<ApiModel> ControlApiServer::models(bool includeUnrunnable) const
{
    QList<ApiModel> values;
    {
        std::lock_guard lock(m_catalogueLock);
        for (const auto &[id, m] : m_models)
            if (includeUnrunnable || m.runnable)
                values << m;
    }
    std::stable_sort(values.begin(), values.end(), [](const ApiModel &a, const ApiModel &b) {
        const QString fa = a.name.toCaseFolded(), fb = b.name.toCaseFolded();
        if (fa != fb)
            return fa < fb;
        return a.id < b.id;
    });
    return values;
}

std::optional<ApiModel> ControlApiServer::model(const QString &id) const
{
    std::lock_guard lock(m_catalogueLock);
    const auto it = m_models.find(id);
    if (it == m_models.end())
        return std::nullopt;
    return it->second;
}

Json ControlApiServer::status() const
{
    std::lock_guard lock(m_stateLock);
    const bool ready = !m_activeModelId.isEmpty() && !m_backendUrl.isEmpty() && m_loadingModelId.isEmpty();
    const char *state = !m_loadingModelId.isEmpty() ? "loading" : ready ? "ready" : "idle";
    const Json detail = ready ? m_activeDetail : Json::object();
    auto orNull = [](const QString &s) { return s.isEmpty() ? Json(nullptr) : Json(s.toStdString()); };
    const QString defRt = defaultRuntimeId();
    Json p = Json::object();
    p["status"] = state;
    p["managed_by"] = orNull(!m_loadingModelId.isEmpty() ? m_loadingOrigin : (ready ? m_activeOrigin : QString()));
    p["active_model"] = orNull(m_activeModelId);
    p["loading_model"] = orNull(m_loadingModelId);
    p["active_since"] = m_activeSince != 0.0 ? Json(m_activeSince) : Json(nullptr);
    p["inflight_requests"] = m_inflight;
    p["endpoint"] = baseUrl().toStdString();
    p["ready"] = ready;
    p["backend_url"] = ready ? orNull(m_backendUrl) : Json(nullptr);
    p["alias"] = ready ? orNull(m_backendAlias) : Json(nullptr);
    p["backend_api_key"] = ready && m_backendApiKey ? Json(m_backendApiKey->toStdString()) : Json(nullptr);
    p["active_runtime"] = ready ? orNull(m_activeRuntimeId) : Json(nullptr);
    p["default_runtime_id"] = orNull(defRt);
    for (const char *key : {"pid", "log_path", "runtime", "model", "launch", "memory", "devices", "env", "command_line"})
        p[key] = detail.is_object() && detail.contains(key) ? detail[key] : Json(nullptr);
    return p;
}

// ---- 5.7.3 settings endpoints ------------------------------------------------

namespace {

// body.pop("restart", body.pop("apply_if_active", False)) with the bool check.
bool popRestart(Json &body)
{
    Json restart = false;
    if (body.contains("apply_if_active")) {
        restart = body["apply_if_active"];
        body.erase("apply_if_active");
    }
    if (body.contains("restart")) {
        restart = body["restart"];
        body.erase("restart");
    }
    if (!restart.is_boolean())
        throw ControlApiError(QStringLiteral("restart must be a boolean."), 400, QStringLiteral("invalid_request"));
    return restart.get<bool>();
}

QString bodyModelId(const QString &modelId, const Json &body)
{
    if (!modelId.isEmpty())
        return modelId.trimmed();
    for (const char *key : {"model_id", "model"})
        if (body.contains(key) && py::truthy(body[key]))
            return QString::fromStdString(py::str(body[key])).trimmed();
    return {};
}

} // namespace

Json ControlApiServer::getModelSettings(const QString &modelId, const Json &options)
{
    if (!m_getSettings)
        throw ControlApiError(QStringLiteral("Reading model settings through the control API is unavailable."), 501,
                              QStringLiteral("settings_unavailable"));
    const QString targetId = modelId.trimmed();
    if (!targetId.isEmpty() && !model(targetId))
        throw ControlApiError(QStringLiteral("Unknown AutoTuner model ID: %1").arg(targetId), 404,
                              QStringLiteral("model_not_found"));
    Json opts = options.is_object() ? options : Json::object();
    if (opts.contains("runtime_id") && py::truthy(opts["runtime_id"]))
        opts["runtime_id"] = validatedRuntimeId(opts["runtime_id"]).toStdString();
    const Json data = m_getSettings(targetId, opts);
    if (!data.is_object())
        throw ControlApiError(QStringLiteral("AutoTuner returned an invalid settings snapshot."), 500,
                              QStringLiteral("internal_error"));
    return data;
}

Json ControlApiServer::restartIfActive(Json data, const QString &targetId, bool restart, const Json &runtimeId,
                                       const Json &timeoutS)
{
    const QString resolvedId = data.contains("model_id") && py::truthy(data["model_id"])
                                   ? QString::fromStdString(py::str(data["model_id"]))
                                   : targetId;
    if (!restart || resolvedId.isEmpty())
        return data;
    bool isActive = false;
    bool isManual = false;
    {
        std::lock_guard lock(m_stateLock);
        isActive = m_activeModelId == resolvedId && !m_backendUrl.isEmpty() && m_loadingModelId.isEmpty();
        isManual = isActive && m_activeOrigin == QLatin1String("manual");
    }
    if (isActive && !isManual) {
        data["restarted"] = true;
        data["status"] = ensureModel(resolvedId, runtimeId, timeoutS, Json(), Json(true));
    } else {
        data["restarted"] = false;
        // 5.8.0: a server the user started by hand is never restarted through the API.
        if (isManual)
            data["restart_skipped_reason"] = "manual_server_protected";
    }
    return data;
}

Json ControlApiServer::updateModelSettings(const QString &modelId, const Json &payload)
{
    if (!m_updateSettings)
        throw ControlApiError(QStringLiteral("Updating model settings through the control API is unavailable."), 501,
                              QStringLiteral("settings_unavailable"));
    if (!payload.is_null() && !payload.is_object())
        throw ControlApiError(QStringLiteral("Request body must be a JSON object."), 400, QStringLiteral("invalid_request"));
    Json body = payload.is_object() ? payload : Json::object();
    const QString targetId = bodyModelId(modelId, body);
    if (!targetId.isEmpty() && !model(targetId))
        throw ControlApiError(QStringLiteral("Unknown AutoTuner model ID: %1").arg(targetId), 404,
                              QStringLiteral("model_not_found"));
    const bool restart = popRestart(body);
    Json timeoutS;
    if (body.contains("timeout_s")) {
        timeoutS = body["timeout_s"];
        body.erase("timeout_s");
    }
    const Json runtimeId = body.contains("runtime_id") ? body["runtime_id"]
                           : body.contains("runtime")  ? body["runtime"]
                                                       : Json();
    if (!runtimeId.is_null())
        body["runtime_id"] = validatedRuntimeId(runtimeId).toStdString();
    const Json data = m_updateSettings(targetId, body);
    if (!data.is_object())
        throw ControlApiError(QStringLiteral("AutoTuner returned an invalid settings response."), 500,
                              QStringLiteral("internal_error"));
    return restartIfActive(data, targetId, restart, body.contains("runtime_id") ? body["runtime_id"] : Json(), timeoutS);
}

Json ControlApiServer::resetModelSettings(const QString &modelId, const Json &payload)
{
    if (!m_resetSettings)
        throw ControlApiError(QStringLiteral("Resetting model settings through the control API is unavailable."), 501,
                              QStringLiteral("settings_unavailable"));
    if (!payload.is_null() && !payload.is_object())
        throw ControlApiError(QStringLiteral("Request body must be a JSON object."), 400, QStringLiteral("invalid_request"));
    Json body = payload.is_object() ? payload : Json::object();
    const QString targetId = bodyModelId(modelId, body);
    if (!targetId.isEmpty() && !model(targetId))
        throw ControlApiError(QStringLiteral("Unknown AutoTuner model ID: %1").arg(targetId), 404,
                              QStringLiteral("model_not_found"));
    const bool restart = popRestart(body);
    Json timeoutS;
    if (body.contains("timeout_s")) {
        timeoutS = body["timeout_s"];
        body.erase("timeout_s");
    }
    // 5.8.0: a reset may name the runtime the restart uses.
    const Json runtimeId = body.contains("runtime_id") ? body["runtime_id"] : Json();
    if (!runtimeId.is_null())
        body["runtime_id"] = validatedRuntimeId(runtimeId).toStdString();
    const Json data = m_resetSettings(targetId, body);
    if (!data.is_object())
        throw ControlApiError(QStringLiteral("AutoTuner returned an invalid settings response."), 500,
                              QStringLiteral("internal_error"));
    return restartIfActive(data, targetId, restart, body.contains("runtime_id") ? body["runtime_id"] : Json(), timeoutS);
}

void ControlApiServer::clearActive(const QString &modelId, const QString &onlyOrigin)
{
    std::lock_guard lock(m_stateLock);
    if (!onlyOrigin.isEmpty() && (m_loadingOrigin.isEmpty() ? m_activeOrigin : m_loadingOrigin) != onlyOrigin)
        return;
    if (!modelId.isEmpty()) {
        QSet<QString> owned;
        if (!m_activeModelId.isEmpty())
            owned.insert(m_activeModelId);
        if (!m_loadingModelId.isEmpty())
            owned.insert(m_loadingModelId);
        if (!owned.isEmpty() && !owned.contains(modelId))
            return;
    }
    m_activeModelId.clear();
    m_loadingModelId.clear();
    m_activeOrigin.clear();
    m_loadingOrigin.clear();
    m_activeRuntimeId.clear();
    m_backendUrl.clear();
    m_backendAlias.clear();
    m_backendApiKey.reset();
    m_activeDetail = Json::object();
    m_activeSince = 0.0;
}

void ControlApiServer::syncExternalServer(const QString &modelId, const QString &alias, const QString &backendUrl,
                                          const std::optional<QString> &backendApiKey, const QString &runtimeId,
                                          const Json &detail, bool ready)
{
    std::lock_guard lock(m_stateLock);
    if (m_loadingOrigin == QLatin1String("api")
        || (m_activeOrigin == QLatin1String("api") && !m_activeModelId.isEmpty() && !m_backendUrl.isEmpty()))
        return;
    const bool changedTarget = m_activeModelId != modelId || m_loadingModelId != modelId || m_backendUrl != backendUrl;
    m_activeOrigin = ready ? QStringLiteral("manual") : QString();
    m_loadingOrigin = ready ? QString() : QStringLiteral("manual");
    m_activeModelId = ready ? modelId : QString();
    m_loadingModelId = ready ? QString() : modelId;
    m_activeRuntimeId = runtimeId.isEmpty() ? defaultRuntimeId() : runtimeId;
    m_backendUrl = backendUrl;
    m_backendAlias = alias.isEmpty() ? modelId : alias;
    m_backendApiKey = backendApiKey;
    m_activeDetail = detail.is_object() ? detail : Json::object();
    if (ready) {
        if (changedTarget || m_activeSince == 0.0)
            m_activeSince = nowEpoch();
    } else {
        m_activeSince = 0.0;
    }
}

void ControlApiServer::clearExternal(const QString &backendUrl)
{
    std::lock_guard lock(m_stateLock);
    if (m_activeOrigin != QLatin1String("manual") && m_loadingOrigin != QLatin1String("manual"))
        return;
    if (!backendUrl.isEmpty() && !m_backendUrl.isEmpty() && m_backendUrl != backendUrl)
        return;
    clearActive();
}

ApiModel ControlApiServer::runnableModel(const QString &modelId) const
{
    const auto m = model(modelId);
    if (!m)
        throw ControlApiError(QStringLiteral("Unknown AutoTuner model ID: %1").arg(modelId), 404,
                              QStringLiteral("model_not_found"));
    if (!m->runnable)
        throw ControlApiError(m->unavailableReason.isEmpty()
                                  ? QStringLiteral("Model %1 cannot run as a server.").arg(modelId)
                                  : m->unavailableReason,
                              409, QStringLiteral("model_not_runnable"));
    return *m;
}

QString ControlApiServer::validatedRuntimeId(const Json &runtimeId) const
{
    if (runtimeId.is_null())
        return {};
    if (!runtimeId.is_string())
        throw ControlApiError(QStringLiteral("runtime_id must be a string."), 400, QStringLiteral("invalid_request"));
    const QString value = QString::fromStdString(runtimeId.get<std::string>()).trimmed();
    if (value.isEmpty())
        return {};
    std::optional<ApiRuntime> known;
    bool published = false;
    {
        std::lock_guard lock(m_catalogueLock);
        published = !m_runtimes.isEmpty();
        for (const ApiRuntime &r : m_runtimes)
            if (r.id == value)
                known = r;
    }
    if (published && !known)
        throw ControlApiError(QStringLiteral("Unknown llama-server runtime ID: %1. Read GET /api/v1/runtimes for the "
                                             "selectable builds.")
                                  .arg(value),
                              409, QStringLiteral("runtime_unavailable"));
    if (known && !known->available)
        throw ControlApiError(known->unavailableReason.isEmpty() ? QStringLiteral("Runtime %1 is not available.").arg(value)
                                                                 : known->unavailableReason,
                              409, QStringLiteral("runtime_unavailable"));
    return value;
}

double ControlApiServer::validatedTimeout(const Json &timeoutS, double dflt) const
{
    if (timeoutS.is_null())
        return dflt;
    if (timeoutS.is_boolean() || !timeoutS.is_number())
        throw ControlApiError(QStringLiteral("timeout_s must be a number of seconds."), 400, QStringLiteral("invalid_request"));
    const double v = timeoutS.get<double>();
    if (std::isnan(v) || v <= 0)
        throw ControlApiError(QStringLiteral("timeout_s must be a positive number of seconds."), 400,
                              QStringLiteral("invalid_request"));
    return std::min(kMaxSwitchTimeoutS, std::max(kMinSwitchTimeoutS, v));
}

Json ControlApiServer::ensureModel(const QString &modelId, const Json &runtimeId, const Json &timeoutS,
                                   const Json &settings, const Json &forceRestart)
{
    const ApiModel m = runnableModel(modelId);
    const QString runtime = validatedRuntimeId(runtimeId);
    const double timeout = validatedTimeout(timeoutS, m_switchTimeoutS);
    if (!settings.is_null() && !settings.is_object())
        throw ControlApiError(QStringLiteral("settings must be a JSON object."), 400, QStringLiteral("invalid_request"));
    if (!forceRestart.is_boolean())
        throw ControlApiError(QStringLiteral("force_restart must be a boolean."), 400, QStringLiteral("invalid_request"));
    const Json cleanSettings = settings.is_object() && !settings.empty() ? settings : Json();
    std::lock_guard lock(m_switchLock);
    return ensureModelLocked(modelId, m, runtime, timeout, cleanSettings, forceRestart.get<bool>());
}

Json ControlApiServer::ensureModelLocked(const QString &modelId, const ApiModel &m, const QString &runtimeId,
                                         double timeoutS, const Json &settings, bool forceRestart)
{
    const bool hasSettings = settings.is_object() && !settings.empty();
    const bool mustRestart = forceRestart || hasSettings;
    struct Previous {
        QString active, origin, runtime, url, alias;
        std::optional<QString> key;
        Json detail;
        double since;
    } previous;
    {
        std::lock_guard lock(m_stateLock);
        if (!mustRestart && m_activeModelId == modelId && !m_backendUrl.isEmpty() && m_loadingModelId.isEmpty()
            && (runtimeId.isEmpty() || runtimeId == m_activeRuntimeId))
            return status();
        if (m_inflight)
            throw ControlApiError(QStringLiteral("The active model has in-flight requests; retry the model switch after "
                                                 "they finish."),
                                  409, QStringLiteral("model_busy"));
        previous = {m_activeModelId, m_activeOrigin, m_activeRuntimeId, m_backendUrl, m_backendAlias, m_backendApiKey,
                    m_activeDetail, m_activeSince};
        m_activeModelId.clear();
        m_activeOrigin.clear();
        m_activeRuntimeId.clear();
        m_backendUrl.clear();
        m_backendAlias.clear();
        m_backendApiKey.reset();
        m_activeDetail = Json::object();
        m_activeSince = 0.0;
        m_loadingModelId = modelId;
        m_loadingOrigin = QStringLiteral("api");
    }
    log(QStringLiteral("switch requested: %1").arg(modelId)
        + (runtimeId.isEmpty() ? QString() : QStringLiteral(" on runtime %1").arg(runtimeId)));
    try {
        Json cbOptions{{"runtime_id", runtimeId.toStdString()}, {"timeout_s", timeoutS}};
        if (hasSettings)
            cbOptions["settings"] = settings;
        if (mustRestart)
            cbOptions["force_restart"] = true;
        const Json result = m_switch(modelId, timeoutS, cbOptions);
        const QString backendUrl = validatedBackendUrl(
            result.contains("backend_url") ? QString::fromStdString(py::str(result["backend_url"])) : QString());
        QString alias = result.contains("alias") && py::truthy(result["alias"])
                            ? QString::fromStdString(py::str(result["alias"]))
                            : m.name;
        std::optional<QString> key;
        if (result.contains("backend_api_key") && !result["backend_api_key"].is_null()) {
            if (!result["backend_api_key"].is_string())
                throw ControlApiError(QStringLiteral("AutoTuner returned an invalid backend API key."), 500,
                                      QStringLiteral("invalid_backend"));
            key = QString::fromStdString(result["backend_api_key"].get<std::string>());
        }
        Json detail = result.contains("detail") && result["detail"].is_object() ? result["detail"] : Json::object();
        QString activeRuntime;
        if (detail.contains("runtime") && detail["runtime"].is_object() && detail["runtime"].contains("id")
            && py::truthy(detail["runtime"]["id"]))
            activeRuntime = QString::fromStdString(py::str(detail["runtime"]["id"]));
        if (activeRuntime.isEmpty())
            activeRuntime = runtimeId.isEmpty() ? defaultRuntimeId() : runtimeId;
        {
            std::lock_guard lock(m_stateLock);
            m_activeModelId = modelId;
            m_loadingModelId.clear();
            m_activeOrigin = QStringLiteral("api");
            m_loadingOrigin.clear();
            m_activeRuntimeId = activeRuntime;
            m_backendUrl = backendUrl;
            m_backendAlias = alias;
            m_backendApiKey = key;
            m_activeDetail = detail;
            m_activeSince = nowEpoch();
        }
        log(QStringLiteral("model ready: %1 -> %2").arg(modelId, backendUrl));
        return status();
    } catch (const ControlApiError &exc) {
        {
            std::lock_guard lock(m_stateLock);
            const bool restore = exc.backendUntouched && !previous.active.isEmpty() && m_activeModelId.isEmpty()
                                 && m_loadingModelId == modelId;
            m_loadingModelId.clear();
            m_loadingOrigin.clear();
            if (restore) {
                m_activeModelId = previous.active;
                m_activeOrigin = previous.origin;
                m_activeRuntimeId = previous.runtime;
                m_backendUrl = previous.url;
                m_backendAlias = previous.alias;
                m_backendApiKey = previous.key;
                m_activeDetail = previous.detail;
                m_activeSince = previous.since;
            }
        }
        if (exc.backendUntouched)
            log(QStringLiteral("switch to %1 rejected before touching the backend (%2); the previous model stays active")
                    .arg(modelId, exc.code));
        throw;
    } catch (...) {
        std::lock_guard lock(m_stateLock);
        m_loadingModelId.clear();
        m_loadingOrigin.clear();
        throw;
    }
}

std::unique_ptr<ProxyLease> ControlApiServer::acquireProxyLease(const QString &modelId)
{
    std::optional<ApiModel> m;
    if (!modelId.isEmpty())
        m = runnableModel(modelId);
    std::lock_guard lock(m_switchLock);
    if (m)
        ensureModelLocked(modelId, *m, QString(), m_switchTimeoutS, Json(), false);
    std::lock_guard state(m_stateLock);
    if (m_activeModelId.isEmpty() || m_backendUrl.isEmpty())
        throw ControlApiError(QStringLiteral("No AutoTuner model is active. Include a model ID in the request or call "
                                             "/api/v1/switch first."),
                              409, QStringLiteral("no_active_model"));
    ++m_inflight;
    return std::make_unique<ProxyLease>(m_backendUrl, m_backendAlias, m_backendApiKey, m_activeModelId, this);
}

void ControlApiServer::releaseProxyLease()
{
    std::lock_guard lock(m_stateLock);
    m_inflight = std::max(0, m_inflight - 1);
}

// ---------------------------------------------------------------------------
// LoRA hot-swap (5.7.9)

namespace {

ControlApiError loraError(const QString &message, int status, const char *code)
{
    return ControlApiError(message, status, QString::fromLatin1(code), true);
}

// One bounded request to the backend's /lora-adapters. The body is parsed JSON,
// the raw text as a JSON string when it is not JSON, or null when empty.
std::pair<int, Json> backendLoraRequest(const QString &backendUrl, const std::optional<QString> &apiKey,
                                        const QByteArray &method, const QByteArray &body = {})
{
    constexpr int timeoutMs = 10000;
    const QUrl url(ControlApiServer::validatedBackendUrl(backendUrl));
    QByteArray head = method + " /lora-adapters HTTP/1.1\r\nHost: " + url.host().toLatin1() + ":"
                      + QByteArray::number(url.port()) + "\r\nAccept: application/json\r\nConnection: close\r\n";
    if (apiKey && !apiKey->isEmpty())
        head += "Authorization: Bearer " + apiKey->toUtf8() + "\r\n";
    if (method != "GET")
        head += "Content-Type: application/json\r\nContent-Length: " + QByteArray::number(body.size()) + "\r\n";
    QTcpSocket sock;
    sock.connectToHost(url.host(), quint16(url.port()));
    auto unreachable = [&] {
        return loraError(QStringLiteral("Backend /lora-adapters request failed: %1").arg(sock.errorString()), 502,
                         "backend_unreachable");
    };
    if (!sock.waitForConnected(timeoutMs))
        throw unreachable();
    sock.write(head + "\r\n" + body);
    while (sock.bytesToWrite() > 0)
        if (!sock.waitForBytesWritten(timeoutMs))
            throw unreachable();

    QByteArray raw;
    qsizetype split = -1;
    qint64 length = -1;
    bool chunked = false;
    for (;;) {
        if (split < 0 && (split = raw.indexOf("\r\n\r\n")) >= 0) {
            for (const QByteArray &line : raw.left(split).split('\n')) {
                const QByteArray low = line.trimmed().toLower();
                if (low.startsWith("content-length:"))
                    length = low.mid(15).trimmed().toLongLong();
                else if (low.startsWith("transfer-encoding:") && low.contains("chunked"))
                    chunked = true;
            }
        }
        if (split >= 0
            && ((!chunked && length >= 0 && raw.size() >= split + 4 + length)
                || (chunked && raw.indexOf("0\r\n\r\n", split + 4) >= 0 && raw.endsWith("0\r\n\r\n"))))
            break;
        if (raw.size() > kControlBodyLimit + kMaxLine)
            throw loraError(QStringLiteral("Backend /lora-adapters response exceeded size limit."), 502,
                            "backend_invalid_response");
        if (!sock.bytesAvailable() && !sock.waitForReadyRead(timeoutMs) && !sock.bytesAvailable()) {
            if (split >= 0 && length < 0 && !chunked && sock.state() != QAbstractSocket::ConnectedState)
                break; // body delimited by the end of the connection
            throw unreachable();
        }
        raw += sock.readAll();
    }
    const int status = raw.left(raw.indexOf('\r')).split(' ').value(1).toInt();
    QByteArray payload = raw.mid(split + 4, chunked ? -1 : length);
    if (chunked) {
        QByteArray plain;
        qsizetype pos = 0;
        for (;;) {
            const qsizetype eol = payload.indexOf("\r\n", pos);
            bool ok = false;
            const qsizetype size = eol < 0 ? 0 : payload.mid(pos, eol - pos).split(';').value(0).trimmed().toLongLong(&ok, 16);
            if (!ok || size <= 0)
                break;
            plain += payload.mid(eol + 2, size);
            pos = eol + 2 + size + 2;
        }
        payload = plain;
    }
    payload = payload.trimmed();
    if (payload.isEmpty())
        return {status, Json()};
    Json parsed = Json::parse(payload.constData(), payload.constData() + payload.size(), nullptr, false);
    return {status, parsed.is_discarded() ? Json(payload.toStdString()) : parsed};
}

// id, path, filename or name of a requested adapter -> id of a loaded one.
long long resolveLoraId(const Json &item, const Json &current)
{
    if (const Json *raw = py::get(item, "id"); raw != nullptr && !raw->is_null()) {
        if (raw->is_boolean())
            throw loraError(QStringLiteral("Adapter id must be an integer."), 400, "invalid_request");
        const auto id = py::toInt(*raw);
        if (!id)
            throw loraError(QStringLiteral("Invalid adapter id: %1.").arg(QString::fromStdString(raw->dump())), 400,
                            "invalid_request");
        for (const Json &a : current)
            if (a["id"].get<long long>() == *id)
                return *id;
        throw loraError(QStringLiteral("Unknown loaded LoRA adapter id: %1.").arg(*id), 404, "lora_not_found");
    }
    QString selector;
    for (const char *key : {"path", "filename", "name"})
        if (const Json *v = py::get(item, key); selector.isEmpty() && v != nullptr && py::truthy(*v))
            selector = QString::fromStdString(py::str(*v)).trimmed();
    if (selector.isEmpty())
        throw loraError(QStringLiteral("Each adapter entry must specify 'id', 'path', 'filename', or 'name'."), 400,
                        "invalid_request");
    const QString wanted = selector.toLower();
    auto field = [](const Json &a, const char *key) { return QString::fromStdString(a[key].get<std::string>()).toLower(); };
    for (const Json &a : current)
        if (wanted == field(a, "path") || wanted == field(a, "filename") || wanted == field(a, "name"))
            return a["id"].get<long long>();
    QList<long long> matches;
    for (const Json &a : current)
        if (field(a, "filename").contains(wanted) || field(a, "name").contains(wanted))
            matches << a["id"].get<long long>();
    if (matches.size() == 1)
        return matches.first();
    if (matches.size() > 1)
        throw loraError(QStringLiteral("Ambiguous LoRA selector '%1'; specify exact filename or id.").arg(selector), 400,
                        "ambiguous_lora");
    throw loraError(QStringLiteral("LoRA adapter '%1' is not loaded on the active server.").arg(selector), 404,
                    "lora_not_found");
}

double requestedLoraScale(const Json &item)
{
    if (item.contains("enabled") && item["enabled"].is_boolean() && !item["enabled"].get<bool>())
        return 0.0;
    const Json raw = item.contains("scale") ? item["scale"] : Json(1.0);
    if (raw.is_boolean())
        throw loraError(QStringLiteral("Adapter scale must be a number."), 400, "invalid_request");
    const auto scale = py::toFloat(raw);
    if (!scale)
        throw loraError(QStringLiteral("Invalid adapter scale: %1.").arg(QString::fromStdString(raw.dump())), 400,
                        "invalid_request");
    if (!std::isfinite(*scale) || *scale < -10.0 || *scale > 10.0)
        throw loraError(QStringLiteral("Adapter scale must be a finite number between -10.0 and 10.0."), 400,
                        "invalid_request");
    return std::round(*scale * 10000.0) / 10000.0;
}

} // namespace

ControlApiServer::Backend ControlApiServer::activeBackend() const
{
    std::lock_guard lock(m_stateLock);
    if (m_activeModelId.isEmpty() || m_backendUrl.isEmpty() || !m_loadingModelId.isEmpty())
        throw loraError(QStringLiteral("No active model is running."), 409, "no_active_model");
    return {m_activeModelId, m_backendUrl, m_backendApiKey};
}

Json ControlApiServer::liveLoras(const Backend &backend) const
{
    const auto [status, payload] = backendLoraRequest(backend.url, backend.apiKey, "GET");
    if (status == 404 || status == 501)
        throw loraError(QStringLiteral("Active llama-server build does not expose /lora-adapters."), 501, "lora_unsupported");
    if (status >= 400 || status < 200)
        throw loraError(QStringLiteral("Backend returned HTTP %1 for GET /lora-adapters.").arg(status), 502, "backend_error");
    return gguf::normaliseLiveLoras(payload);
}

void ControlApiServer::syncLiveLoras(const Json &adapters)
{
    std::lock_guard lock(m_stateLock);
    for (const char *section : {"model", "launch"})
        if (m_activeDetail.is_object() && m_activeDetail.contains(section) && m_activeDetail[section].is_object())
            m_activeDetail[section]["lora_adapters"] = adapters;
}

Json ControlApiServer::getLoraAdapters()
{
    const Backend backend = activeBackend();
    const Json adapters = liveLoras(backend);
    {
        // The model may have been switched while the backend answered.
        std::lock_guard lock(m_stateLock);
        if (m_activeModelId == backend.modelId && m_backendUrl == backend.url) {
            syncLiveLoras(adapters);
            if (m_loraUpdated)
                m_loraUpdated(adapters);
        }
    }
    return Json{{"model_id", backend.modelId.toStdString()},
                {"backend_url", backend.url.toStdString()},
                {"adapters", adapters},
                {"count", adapters.size()},
                {"active_count", gguf::activeLoraCount(adapters)}};
}

Json ControlApiServer::setLoraAdapters(const Json &payload)
{
    const Backend backend = activeBackend();
    const Json current = liveLoras(backend);
    if (current.empty())
        throw loraError(QStringLiteral("No LoRA adapters were preloaded on the active model. Configure LoRA adapters in "
                                       "AutoTuner (with or without --lora-init-without-apply) and relaunch first."),
                        409, "no_loras_loaded");
    Json requested = Json::array();
    bool merge = false;
    if (payload.is_array()) {
        requested = payload;
    } else if (payload.is_object()) {
        auto flag = [&](const char *key) { return payload.contains(key) && py::truthy(payload[key]); };
        merge = flag("merge");
        if (flag("disable_all") || flag("reset"))
            merge = false;
        else if (payload.contains("adapters") && payload["adapters"].is_array())
            requested = payload["adapters"];
        else
            throw loraError(QStringLiteral("Payload must be a JSON array or an object with 'adapters' or 'disable_all': true."),
                            400, "invalid_request");
    } else {
        throw loraError(QStringLiteral("Payload must be a JSON array or object."), 400, "invalid_request");
    }
    std::map<long long, double> scales;
    for (const Json &a : current)
        scales[a["id"].get<long long>()] = merge ? a["scale"].get<double>() : 0.0;
    for (const Json &item : requested) {
        if (!item.is_object())
            throw loraError(QStringLiteral("Each adapter entry must be a JSON object."), 400, "invalid_request");
        const long long id = resolveLoraId(item, current);
        scales[id] = requestedLoraScale(item);
    }
    Json body = Json::array();
    for (const auto &[id, scale] : scales)
        body.push_back(Json{{"id", id}, {"scale", scale}});
    const auto [status, answer] =
        backendLoraRequest(backend.url, backend.apiKey, "POST", QByteArray::fromStdString(body.dump()));
    if (status >= 400 || status < 200)
        throw loraError(QStringLiteral("Backend rejected POST /lora-adapters (HTTP %1): %2")
                            .arg(QString::number(status), QString::fromStdString(dumpCompact(answer))),
                        502, "lora_apply_failed");
    // Read back: the response reflects what llama-server really uses.
    const Json refreshed = getLoraAdapters();
    log(QStringLiteral("hot-swapped LoRA adapters on %1: %2/%3 active")
            .arg(backend.modelId)
            .arg(refreshed["active_count"].get<int>())
            .arg(refreshed["count"].get<int>()));
    return refreshed;
}

Json ControlApiServer::stopActive(bool force)
{
    if (!m_stop)
        throw ControlApiError(QStringLiteral("Stopping through the control API is unavailable."), 501,
                              QStringLiteral("stop_unavailable"));
    std::lock_guard lock(m_switchLock);
    {
        std::lock_guard state(m_stateLock);
        if (m_inflight)
            throw ControlApiError(QStringLiteral("The active model has in-flight requests; retry stop after they finish."),
                                  409, QStringLiteral("model_busy"));
        if ((m_activeOrigin == QLatin1String("manual") || m_loadingOrigin == QLatin1String("manual")) && !force)
            throw ControlApiError(QStringLiteral("A manually started AutoTuner server is running; pass force=true to stop "
                                                 "it via Control API."),
                                  409, QStringLiteral("manual_server_protected"), true);
    }
    const Json result = m_stop(m_switchTimeoutS);
    clearActive();
    return result;
}

bool ControlApiServer::authorised(const std::optional<QString> &authorization, const std::optional<QString> &xApiKey) const
{
    QString candidate;
    if (authorization && authorization->toLower().startsWith(QLatin1String("bearer ")))
        candidate = authorization->mid(7).trimmed();
    else if (xApiKey)
        candidate = xApiKey->trimmed();
    if (candidate.isEmpty())
        return false;
    // constant-time comparison (hmac.compare_digest)
    const QByteArray a = candidate.toUtf8(), b = m_token.toUtf8();
    unsigned char diff = a.size() == b.size() ? 0 : 1;
    const qsizetype n = std::max(a.size(), b.size());
    for (qsizetype i = 0; i < n; ++i) {
        const unsigned char ca = i < a.size() ? uchar(a[i]) : 0;
        const unsigned char cb = i < b.size() ? uchar(b[i]) : 0;
        diff |= ca ^ cb;
    }
    return diff == 0;
}

void ControlApiServer::log(const QString &message) const
{
    if (m_log) {
        try {
            m_log(QStringLiteral("[Control API] ") + message);
        } catch (...) {
        }
    }
}

QString ControlApiServer::validatedLoopbackHost(const QString &host)
{
    const QString value = host.trimmed();
    QString compressed;
    QHostAddress addr;
    if (!addr.setAddress(value)) {
        if (value.toCaseFolded() == QLatin1String("localhost"))
            return QStringLiteral("127.0.0.1");
        throw std::invalid_argument("control API host must be a loopback address");
    }
    if (!addr.isLoopback())
        throw std::invalid_argument("control API host must be a loopback address");
    return addr.toString();
}

QString ControlApiServer::validatedBackendUrl(const QString &value)
{
    const QUrl url(value, QUrl::StrictMode);
    const auto invalid = [] {
        return ControlApiError(QStringLiteral("AutoTuner returned an invalid llama-server URL."), 500,
                               QStringLiteral("invalid_backend"));
    };
    if (!url.isValid() || url.scheme() != QLatin1String("http") || url.host().isEmpty() || url.hasQuery()
        || url.hasFragment())
        throw invalid();
    const QString host = url.host();
    if (host.toCaseFolded() != QLatin1String("localhost")) {
        QHostAddress addr;
        if (!addr.setAddress(host) || !addr.isLoopback())
            throw ControlApiError(QStringLiteral("The llama-server proxy target must be loopback-only."), 500,
                                  QStringLiteral("invalid_backend"));
    }
    if (url.port() < 0)
        throw ControlApiError(QStringLiteral("AutoTuner returned a llama-server URL without a port."), 500,
                              QStringLiteral("invalid_backend"));
    QString path = url.path();
    while (path.endsWith(QLatin1Char('/')))
        path.chop(1);
    const QString h = host.contains(QLatin1Char(':')) ? QStringLiteral("[%1]").arg(host) : host;
    return QStringLiteral("http://%1:%2%3").arg(h).arg(url.port()).arg(path);
}

// ---------------------------------------------------------------------------
// HTTP connection handling (one request per connection, like the Python
// handler which closes after every response).

struct HttpConnection {
    ControlApiServer *api;
    QTcpSocket &sock;
    QString command;
    QString path;
    QList<std::pair<QString, QString>> headers;

    std::optional<QString> header(const QString &name) const
    {
        for (const auto &[k, v] : headers)
            if (k.compare(name, Qt::CaseInsensitive) == 0)
                return v;
        return std::nullopt;
    }

    bool writeAll(const QByteArray &data)
    {
        qint64 off = 0;
        while (off < data.size()) {
            const qint64 n = sock.write(data.constData() + off, data.size() - off);
            if (n < 0)
                return false;
            off += n;
            if (!sock.waitForBytesWritten(30000) && sock.bytesToWrite() > 0)
                return false;
        }
        return true;
    }

    void sendHead(int status, const QString &reason, const QList<std::pair<QString, QString>> &extra)
    {
        QByteArray head = QStringLiteral("HTTP/1.1 %1 %2\r\n").arg(status).arg(reason.isEmpty() ? reasonPhrase(status) : reason).toUtf8();
        head += "Server: AutoTuner/" AUTOTUNER_APP_VERSION "\r\n";
        head += "Date: " + httpDate().toUtf8() + "\r\n";
        for (const auto &[k, v] : extra)
            head += k.toUtf8() + ": " + v.toUtf8() + "\r\n";
        head += "\r\n";
        writeAll(head);
    }

    void sendJson(int status, const Json &payload)
    {
        const QByteArray body = QByteArray::fromStdString(dumpCompact(payload));
        sendHead(status, {},
                 {{QStringLiteral("Content-Type"), QStringLiteral("application/json; charset=utf-8")},
                  {QStringLiteral("Content-Length"), QString::number(body.size())},
                  {QStringLiteral("Cache-Control"), QStringLiteral("no-store")},
                  {QStringLiteral("Connection"), QStringLiteral("close")}});
        if (command != QLatin1String("HEAD"))
            writeAll(body);
    }

    void sendError(int status, const QString &message, const QString &code, bool authenticate = false)
    {
        const Json payload{{"error",
                            {{"message", message.toStdString()},
                             {"type", "autotuner_control_error"},
                             {"code", code.toStdString()}}}};
        const QByteArray body = QByteArray::fromStdString(dumpCompact(payload));
        QList<std::pair<QString, QString>> h;
        if (authenticate)
            h.append({QStringLiteral("WWW-Authenticate"), QStringLiteral("Bearer realm=\"AutoTuner\"")});
        h.append({QStringLiteral("Content-Type"), QStringLiteral("application/json; charset=utf-8")});
        h.append({QStringLiteral("Content-Length"), QString::number(body.size())});
        h.append({QStringLiteral("Cache-Control"), QStringLiteral("no-store")});
        h.append({QStringLiteral("Connection"), QStringLiteral("close")});
        sendHead(status, {}, h);
        writeAll(body);
    }

    // BaseHTTPRequestHandler.send_error (HTML body) for protocol-level errors.
    void sendHtmlError(int status, const QString &message, const QString &explain)
    {
        const QString html = QStringLiteral("<!DOCTYPE HTML>\n<html lang=\"en\">\n    <head>\n        <meta charset=\"utf-8\">\n"
                                            "        <title>Error response</title>\n    </head>\n    <body>\n"
                                            "        <h1>Error response</h1>\n        <p>Error code: %1</p>\n"
                                            "        <p>Message: %2.</p>\n        <p>Error code explanation: %1 - %3.</p>\n"
                                            "    </body>\n</html>\n")
                                 .arg(status)
                                 .arg(message.toHtmlEscaped(), explain);
        const QByteArray body = html.toUtf8();
        sendHead(status, {},
                 {{QStringLiteral("Connection"), QStringLiteral("close")},
                  {QStringLiteral("Content-Type"), QStringLiteral("text/html;charset=utf-8")},
                  {QStringLiteral("Content-Length"), QString::number(body.size())}});
        writeAll(body);
    }
};

namespace {

std::optional<QByteArray> readLine(QTcpSocket &s, int timeoutMs, int maxLen = kMaxLine + 1)
{
    while (!s.canReadLine()) {
        if (s.bytesAvailable() > maxLen)
            return std::nullopt;
        if (!s.waitForReadyRead(timeoutMs))
            return s.bytesAvailable() ? std::optional<QByteArray>(s.readAll()) : std::nullopt;
    }
    return s.readLine(maxLen);
}

std::optional<QByteArray> readExactly(QTcpSocket &s, qint64 n, int timeoutMs)
{
    QByteArray out;
    while (out.size() < n) {
        if (s.bytesAvailable() == 0 && !s.waitForReadyRead(timeoutMs))
            return std::nullopt;
        out += s.read(n - out.size());
    }
    return out;
}

QByteArray chomp(QByteArray line)
{
    while (line.endsWith('\n') || line.endsWith('\r'))
        line.chop(1);
    return line;
}

} // namespace

namespace {

QByteArray readBody(HttpConnection &c, qint64 limit)
{
    if (c.header(QStringLiteral("Transfer-Encoding")))
        throw ControlApiError(QStringLiteral("Transfer-Encoding request bodies are not supported."), 400,
                              QStringLiteral("invalid_request"));
    const auto raw = c.header(QStringLiteral("Content-Length"));
    if (!raw)
        return {};
    bool ok = false;
    const qint64 length = raw->trimmed().toLongLong(&ok);
    if (!ok)
        throw ControlApiError(QStringLiteral("Invalid Content-Length."), 400, QStringLiteral("invalid_request"));
    if (length < 0 || length > limit)
        throw ControlApiError(QStringLiteral("Request body is too large."), 413, QStringLiteral("request_too_large"));
    const auto body = readExactly(c.sock, length, kClientReadTimeoutMs);
    if (!body)
        throw ControlApiError(QStringLiteral("Request body is incomplete."), 400, QStringLiteral("invalid_request"));
    return *body;
}

Json readJsonAny(HttpConnection &c, qint64 limit)
{
    const QByteArray body = readBody(c, limit);
    Json payload = Json::parse(body.isEmpty() ? std::string("{}") : body.toStdString(), nullptr, false);
    if (payload.is_discarded())
        throw ControlApiError(QStringLiteral("Request body must be valid UTF-8 JSON."), 400, QStringLiteral("invalid_json"));
    return payload;
}

Json readJson(HttpConnection &c, qint64 limit)
{
    const Json payload = readJsonAny(c, limit);
    if (!payload.is_object())
        throw ControlApiError(QStringLiteral("JSON request body must be an object."), 400, QStringLiteral("invalid_request"));
    return payload;
}

void proxyOpenAiRequest(HttpConnection &c)
{
    QByteArray body = readBody(c, kProxyBodyLimit);
    const QString contentType = c.header(QStringLiteral("Content-Type")).value_or(QString());
    QString requestedModel;
    std::optional<Json> payload;
    if (!body.isEmpty() && contentType.toCaseFolded().contains(QLatin1String("json"))) {
        Json parsed = Json::parse(body.toStdString(), nullptr, false);
        if (parsed.is_discarded())
            throw ControlApiError(QStringLiteral("OpenAI request body must be valid UTF-8 JSON."), 400,
                                  QStringLiteral("invalid_json"));
        if (!parsed.is_object())
            throw ControlApiError(QStringLiteral("OpenAI request body must be a JSON object."), 400,
                                  QStringLiteral("invalid_request"));
        if (parsed.contains("model") && !parsed["model"].is_null() && !parsed["model"].is_string())
            throw ControlApiError(QStringLiteral("model must be a string."), 400, QStringLiteral("invalid_request"));
        if (parsed.contains("model") && parsed["model"].is_string())
            requestedModel = QString::fromStdString(parsed["model"].get<std::string>());
        payload = parsed;
    }
    std::unique_ptr<ProxyLease> lease = c.api->acquireProxyLease(requestedModel);
    if (payload) {
        (*payload)["model"] = lease->alias.toStdString();
        body = QByteArray::fromStdString(dumpCompact(*payload));
    }
    const QUrl target(lease->backendUrl);
    QTcpSocket up;
    bool responseStarted = false;
    auto unavailable = [](const QString &why) {
        return ControlApiError(QStringLiteral("The active llama server is unavailable: %1").arg(why), 502,
                               QStringLiteral("backend_unavailable"));
    };
    up.connectToHost(target.host(), quint16(target.port()));
    if (!up.waitForConnected(kUpstreamTimeoutMs))
        throw unavailable(up.errorString());
    QString upstreamPath = c.path;
    const QString tpath = target.path();
    if (!tpath.isEmpty() && tpath != QLatin1String("/")) {
        QString base = tpath;
        while (base.endsWith(QLatin1Char('/')))
            base.chop(1);
        QString rest = c.path;
        while (rest.startsWith(QLatin1Char('/')))
            rest.remove(0, 1);
        upstreamPath = base + QLatin1Char('/') + rest;
    }
    const QString hostHeader = target.host().contains(QLatin1Char(':'))
                                   ? QStringLiteral("[%1]:%2").arg(target.host()).arg(target.port())
                                   : QStringLiteral("%1:%2").arg(target.host()).arg(target.port());
    QByteArray req = (c.command + QLatin1Char(' ') + upstreamPath + QStringLiteral(" HTTP/1.1\r\n")).toUtf8();
    req += "Host: " + hostHeader.toUtf8() + "\r\n";
    bool hasAcceptEncoding = false;
    for (const auto &[k, v] : c.headers) {
        const QString lower = k.toCaseFolded();
        if (hopByHop().contains(lower) || lower == QLatin1String("host") || lower == QLatin1String("content-length")
            || lower == QLatin1String("authorization") || lower == QLatin1String("x-api-key"))
            continue;
        if (lower == QLatin1String("accept-encoding"))
            hasAcceptEncoding = true;
        req += k.toUtf8() + ": " + v.toUtf8() + "\r\n";
    }
    if (!hasAcceptEncoding)
        req += "Accept-Encoding: identity\r\n";
    req += "Content-Length: " + QByteArray::number(body.size()) + "\r\n";
    req += "Connection: close\r\n";
    if (lease->backendApiKey && !lease->backendApiKey->isEmpty())
        req += "Authorization: Bearer " + lease->backendApiKey->toUtf8() + "\r\n";
    req += "\r\n";
    req += body;
    try {
        qint64 off = 0;
        while (off < req.size()) {
            const qint64 n = up.write(req.constData() + off, req.size() - off);
            if (n < 0 || (!up.waitForBytesWritten(kUpstreamTimeoutMs) && up.bytesToWrite() > 0))
                throw unavailable(up.errorString());
            off += n;
        }
        const auto statusLine = readLine(up, kUpstreamTimeoutMs);
        if (!statusLine)
            throw unavailable(QStringLiteral("Remote end closed connection without response"));
        const QList<QByteArray> parts = chomp(*statusLine).split(' ');
        if (parts.size() < 2 || !parts[0].startsWith("HTTP/"))
            throw unavailable(QStringLiteral("bad status line"));
        bool ok = false;
        const int status = parts[1].toInt(&ok);
        if (!ok)
            throw unavailable(QStringLiteral("bad status line"));
        const QString reason = parts.size() > 2 ? QString::fromLatin1(chomp(*statusLine).mid(parts[0].size() + parts[1].size() + 2))
                                                : QString();
        QList<std::pair<QString, QString>> upHeaders;
        bool chunked = false;
        std::optional<qint64> contentLength;
        for (int i = 0; i < kMaxHeaders + 1; ++i) {
            const auto line = readLine(up, kUpstreamTimeoutMs);
            if (!line)
                throw unavailable(QStringLiteral("incomplete headers"));
            const QByteArray l = chomp(*line);
            if (l.isEmpty())
                break;
            const qsizetype colon = l.indexOf(':');
            if (colon <= 0)
                continue;
            const QString k = QString::fromLatin1(l.left(colon)).trimmed();
            const QString v = QString::fromLatin1(l.mid(colon + 1)).trimmed();
            const QString lower = k.toCaseFolded();
            if (lower == QLatin1String("transfer-encoding") && v.toLower().contains(QLatin1String("chunked")))
                chunked = true;
            if (lower == QLatin1String("content-length"))
                contentLength = v.toLongLong();
            upHeaders.append({k, v});
        }
        QList<std::pair<QString, QString>> out;
        for (const auto &[k, v] : upHeaders) {
            const QString lower = k.toCaseFolded();
            if (hopByHop().contains(lower) || lower == QLatin1String("content-length") || lower == QLatin1String("server")
                || lower == QLatin1String("date"))
                continue;
            out.append({k, v});
        }
        out.append({QStringLiteral("Connection"), QStringLiteral("close")});
        c.sendHead(status, reason, out);
        responseStarted = true;
        auto forward = [&](const QByteArray &block) { return c.writeAll(block); };
        if (chunked) {
            while (true) {
                const auto sizeLine = readLine(up, kUpstreamTimeoutMs);
                if (!sizeLine)
                    return;
                const QByteArray hex = chomp(*sizeLine).split(';').first().trimmed();
                const qint64 size = hex.toLongLong(&ok, 16);
                if (!ok)
                    return;
                if (size == 0)
                    return;
                qint64 remaining = size;
                while (remaining > 0) {
                    if (up.bytesAvailable() == 0 && !up.waitForReadyRead(kUpstreamTimeoutMs))
                        return;
                    const QByteArray block = up.read(std::min<qint64>(remaining, 64 * 1024));
                    remaining -= block.size();
                    if (!forward(block))
                        return;
                }
                if (!readLine(up, kUpstreamTimeoutMs)) // CRLF after chunk
                    return;
            }
        } else {
            qint64 remaining = contentLength.value_or(-1);
            while (remaining != 0) {
                if (up.bytesAvailable() == 0 && !up.waitForReadyRead(kUpstreamTimeoutMs))
                    return; // EOF / timeout
                const QByteArray block =
                    up.read(remaining < 0 ? 64 * 1024 : std::min<qint64>(remaining, 64 * 1024));
                if (remaining > 0)
                    remaining -= block.size();
                if (!forward(block))
                    return;
            }
        }
    } catch (const ControlApiError &) {
        if (responseStarted)
            return;
        throw;
    }
}

void dispatch(HttpConnection &c)
{
    ControlApiServer *api = c.api;
    const QUrl requestUrl(c.path);
    const QString route = requestUrl.path();
    if (route == QLatin1String("/health")) {
        c.sendJson(200, Json{{"status", "ok"}, {"service", "autotuner-control-api"}, {"version", AUTOTUNER_APP_VERSION}});
        return;
    }
    if (!api->authorised(c.header(QStringLiteral("Authorization")), c.header(QStringLiteral("X-API-Key")))) {
        c.sendError(401, QStringLiteral("A valid AutoTuner bearer token is required."), QStringLiteral("unauthorised"), true);
        return;
    }
    const bool get = c.command == QLatin1String("GET");
    const bool post = c.command == QLatin1String("POST");
    const bool write = post || c.command == QLatin1String("PUT") || c.command == QLatin1String("PATCH");
    // parse_qs(..., keep_blank_values=False): the first non-blank value per key.
    const QUrlQuery query(requestUrl.query(QUrl::FullyEncoded));
    auto queryValue = [&](const QString &key) {
        for (const QString &v : query.allQueryItemValues(key, QUrl::FullyDecoded))
            if (!v.isEmpty())
                return QString(v).replace(QLatin1Char('+'), QLatin1Char(' '));
        return QString();
    };
    auto queryOptions = [&] {
        Json opts = Json::object();
        for (const char *key : {"runtime_id", "performance_target", "profile_slot"}) {
            const QString v = queryValue(QString::fromLatin1(key));
            if (!v.isEmpty())
                opts[key] = v.toStdString();
        }
        return opts;
    };
    auto hasBody = [&] {
        return c.header(QStringLiteral("Content-Length")).value_or(QStringLiteral("0")).trimmed().toLongLong() != 0;
    };
    // GET reads, POST/PUT/PATCH update ({"reset": true} resets instead).
    auto settingsEndpoint = [&](const QString &modelId) {
        if (get) {
            QString target = modelId;
            if (target.isEmpty())
                target = queryValue(QStringLiteral("model_id"));
            if (target.isEmpty())
                target = queryValue(QStringLiteral("model"));
            c.sendJson(200, api->getModelSettings(target, queryOptions()));
            return true;
        }
        if (write) {
            const Json payload = readJson(c, kControlBodyLimit);
            if (payload.contains("reset") && payload["reset"].is_boolean() && payload["reset"].get<bool>())
                c.sendJson(200, api->resetModelSettings(modelId, payload));
            else
                c.sendJson(200, api->updateModelSettings(modelId, payload));
            return true;
        }
        return false;
    };
    if (route == QLatin1String("/v1/models") && get) {
        Json data = Json::array();
        for (const ApiModel &m : api->models())
            data.push_back(m.openaiDict());
        c.sendJson(200, Json{{"object", "list"}, {"data", data}});
        return;
    }
    if (route == QLatin1String("/api/v1/models") && get) {
        Json models = Json::array();
        for (const ApiModel &m : api->models(true))
            models.push_back(m.controlDict());
        Json payload = Json::object();
        payload["models"] = models;
        const Json status = api->status();
        for (auto it = status.begin(); it != status.end(); ++it)
            payload[it.key()] = it.value();
        c.sendJson(200, payload);
        return;
    }
    if (route == QLatin1String("/api/v1/status") && get) {
        c.sendJson(200, api->status());
        return;
    }
    if (route == QLatin1String("/api/v1/runtimes") && get) {
        Json list = Json::array();
        for (const ApiRuntime &r : api->runtimes(true))
            list.push_back(r.runtimeDict());
        const QString def = api->defaultRuntimeId();
        c.sendJson(200, Json{{"runtimes", list},
                             {"default_runtime_id", def.isEmpty() ? Json(nullptr) : Json(def.toStdString())},
                             {"active_runtime", api->status()["active_runtime"]}});
        return;
    }
    if (route == QLatin1String("/api/v1/switch") && post) {
        const Json payload = readJson(c, kControlBodyLimit);
        const Json modelId = payload.contains("model_id") ? payload["model_id"]
                             : payload.contains("model") ? payload["model"]
                                                         : Json();
        if (!modelId.is_string() || modelId.get<std::string>().empty())
            throw ControlApiError(QStringLiteral("model_id must be a non-empty string."), 400, QStringLiteral("invalid_request"));
        const Json runtime = payload.contains("runtime_id") ? payload["runtime_id"]
                             : payload.contains("runtime")  ? payload["runtime"]
                                                            : Json();
        const Json rawSettings = payload.contains("settings") ? payload["settings"]
                                 : payload.contains("overrides") ? payload["overrides"]
                                                                 : Json();
        c.sendJson(200, api->ensureModel(QString::fromStdString(modelId.get<std::string>()), runtime,
                                         payload.contains("timeout_s") ? payload["timeout_s"] : Json(), rawSettings,
                                         payload.contains("force_restart") ? payload["force_restart"] : Json(false)));
        return;
    }
    if (route == QLatin1String("/api/v1/settings") && settingsEndpoint(QString()))
        return;
    if (route == QLatin1String("/api/v1/settings/reset") && post) {
        c.sendJson(200, api->resetModelSettings(QString(), hasBody() ? readJson(c, kControlBodyLimit) : Json::object()));
        return;
    }
    if (route.startsWith(QLatin1String("/api/v1/models/"))) {
        // The model ID is percent-decoded after splitting, so an encoded "/" stays part of it.
        const QString rawPath = requestUrl.path(QUrl::FullyEncoded);
        const QStringList parts = rawPath.mid(int(qstrlen("/api/v1/models/"))).split(QLatin1Char('/'), Qt::SkipEmptyParts);
        if (parts.size() >= 2 && parts[1] == QLatin1String("settings")) {
            const QString mid = QUrl::fromPercentEncoding(parts[0].toUtf8());
            if (parts.size() == 2 && settingsEndpoint(mid))
                return;
            if (parts.size() == 3 && parts[2] == QLatin1String("reset") && post) {
                c.sendJson(200, api->resetModelSettings(mid, hasBody() ? readJson(c, kControlBodyLimit) : Json::object()));
                return;
            }
        }
    }
    if (route == QLatin1String("/api/v1/lora-adapters") && (get || write)) {
        c.sendJson(200, get ? api->getLoraAdapters() : api->setLoraAdapters(readJsonAny(c, kControlBodyLimit)));
        return;
    }
    if (route == QLatin1String("/api/v1/stop") && post) {
        Json body = Json::object();
        if (c.header(QStringLiteral("Content-Length")).value_or(QStringLiteral("0")).trimmed().toLongLong() != 0)
            body = readJson(c, kControlBodyLimit);
        const bool force = body.is_object() && !body.empty() && body.contains("force") && py::truthy(body["force"]);
        c.sendJson(200, api->stopActive(force));
        return;
    }
    if (route.startsWith(QLatin1String("/v1/"))) {
        proxyOpenAiRequest(c);
        return;
    }
    c.sendError(404, QStringLiteral("Endpoint not found."), QStringLiteral("not_found"));
}

} // namespace

void ControlApiServer::serveConnection(qintptr descriptor)
{
    std::thread([self = shared_from_this(), descriptor, alive = m_alive] {
        ControlApiServer *const api = self.get();
        QTcpSocket sock;
        if (!sock.setSocketDescriptor(descriptor))
            return;
        HttpConnection c{api, sock, {}, {}, {}};
        const auto requestLine = readLine(sock, kClientReadTimeoutMs);
        if (!requestLine || chomp(*requestLine).isEmpty()) {
            sock.disconnectFromHost();
            return;
        }
        if (requestLine->size() > kMaxLine) {
            c.sendHtmlError(414, QStringLiteral("Request-URI Too Long"), QStringLiteral("URI is too long"));
            sock.disconnectFromHost();
            return;
        }
        const QList<QByteArray> parts = chomp(*requestLine).split(' ');
        if (parts.size() != 3 || !parts[2].startsWith("HTTP/")) {
            c.sendHtmlError(400, QStringLiteral("Bad request syntax (%1)").arg(QString::fromLatin1(chomp(*requestLine))),
                            QStringLiteral("Bad request syntax or unsupported method"));
            sock.disconnectFromHost();
            return;
        }
        c.command = QString::fromLatin1(parts[0]);
        c.path = QString::fromLatin1(parts[1]);
        for (int i = 0;; ++i) {
            const auto line = readLine(sock, kClientReadTimeoutMs);
            if (!line) {
                sock.disconnectFromHost();
                return;
            }
            const QByteArray l = chomp(*line);
            if (l.isEmpty())
                break;
            if (i >= kMaxHeaders || line->size() > kMaxLine) {
                c.sendHtmlError(431, QStringLiteral("Too many headers"),
                                QStringLiteral("The server is unwilling to process the request because its header fields "
                                               "are too large"));
                sock.disconnectFromHost();
                return;
            }
            const qsizetype colon = l.indexOf(':');
            if (colon <= 0)
                continue;
            c.headers.append({QString::fromLatin1(l.left(colon)).trimmed(), QString::fromUtf8(l.mid(colon + 1)).trimmed()});
        }
        if (!alive->load())
            return;
        if (c.command == QLatin1String("OPTIONS")) {
            c.sendHead(204, {},
                       {{QStringLiteral("Allow"), QStringLiteral("GET, POST, PUT, PATCH, OPTIONS")},
                        {QStringLiteral("Content-Length"), QStringLiteral("0")},
                        {QStringLiteral("Connection"), QStringLiteral("close")}});
        } else if (c.command == QLatin1String("GET") || c.command == QLatin1String("POST")
                   || c.command == QLatin1String("PUT") || c.command == QLatin1String("PATCH")) {
            try {
                dispatch(c);
            } catch (const ControlApiError &exc) {
                c.sendError(exc.status, QString::fromStdString(exc.what()), exc.code);
            } catch (const std::exception &exc) {
                api->log(QStringLiteral("request failed: %1").arg(QString::fromStdString(exc.what())));
                c.sendError(500, QStringLiteral("Internal control API error."), QStringLiteral("internal_error"));
            }
        } else {
            c.sendHtmlError(501, QStringLiteral("Unsupported method ('%1')").arg(c.command),
                            QStringLiteral("Server does not support this operation"));
        }
        sock.flush();
        sock.disconnectFromHost();
        if (sock.state() != QAbstractSocket::UnconnectedState)
            sock.waitForDisconnected(2000);
    }).detach();
}

// ---------------------------------------------------------------------------

Json discoveryPayload(bool enabled, int port, const QString &token, const QString &version, std::optional<qint64> pid,
                      const QString &startedAt, const QString &host)
{
    Json p = Json::object();
    p["schema"] = kDiscoverySchema;
    p["enabled"] = enabled;
    p["base_url"] = QStringLiteral("http://%1:%2").arg(host).arg(port).toStdString();
    p["port"] = port;
    p["version"] = (version.isEmpty() ? QStringLiteral(AUTOTUNER_APP_VERSION) : version).toStdString();
    p["pid"] = pid && *pid ? Json(*pid) : Json(nullptr);
    p["started_at"] = startedAt.toStdString();
    if (enabled && !token.isEmpty())
        p["token"] = token.toStdString();
    return p;
}

bool writeDiscoveryFile(const QString &path, const Json &payload)
{
    QDir().mkpath(QFileInfo(path).absolutePath());
    QSaveFile f(path);
    if (!f.open(QIODevice::WriteOnly))
        return false;
    f.setPermissions(QFileDevice::ReadOwner | QFileDevice::WriteOwner);
    std::string text;
    try {
        text = payload.dump(2, ' ', false) + "\n";
    } catch (...) {
        f.cancelWriting();
        return false;
    }
    if (f.write(text.data(), qint64(text.size())) != qint64(text.size())) {
        f.cancelWriting();
        return false;
    }
    return f.commit();
}

Json readDiscoveryFile(const QString &path)
{
    QFile f(path);
    if (!f.exists() || f.size() > 64 * 1024 || !f.open(QIODevice::ReadOnly))
        return Json::object();
    const QByteArray b = f.readAll();
    Json j = Json::parse(b.toStdString(), nullptr, false);
    return j.is_object() ? j : Json::object();
}

} // namespace autotuner::control
