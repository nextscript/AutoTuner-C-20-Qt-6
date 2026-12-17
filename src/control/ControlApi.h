#pragma once
// Port of control_api.py: authenticated loopback model-control and OpenAI
// proxy API. Each connection is served on its own worker thread (like
// ThreadingHTTPServer); the switch/stop callbacks are invoked on that worker
// thread and must hand the work to the GUI thread themselves.

#include "core/PyCompat.h"

#include <QString>
#include <QStringList>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>

class QTcpServer;

namespace autotuner::control {

inline constexpr int kDiscoverySchema = 1;
inline const QString kDiscoveryFileName = QStringLiteral("control_api.json");
const QStringList &runtimeBackends();

struct ControlApiError : std::runtime_error {
    ControlApiError(const QString &message, int status = 500, QString code = QStringLiteral("api_error"),
                    bool backendUntouched = false);
    int status;
    QString code;
    bool backendUntouched;
};

struct ApiModel {
    QString id;
    QString name;
    QString path;
    long long contextWindow = 0;
    long long maxTokens = 16384;
    bool reasoning = false;
    QStringList inputTypes{QStringLiteral("text")};
    bool runnable = true;
    QString unavailableReason;
    long long sizeBytes = 0;
    QString quant;
    double paramsB = 0.0;
    QString family;
    QString architecture;
    QString defaultRuntimeId;
    // 5.7.3: what the model's GGUF offers for the modeled overrides
    bool isMoe = false;
    long long expertCount = 0;
    long long expertUsedCountDefault = 0;
    bool expertUsedCountOverridable = false;
    long long indexerTopKDefault = 0;
    long long indexerKpool = 0;
    Json availableLoras = Json::array(); // 5.7.9: gguf::loraMetadataSummary of each compatible adapter
    Json openaiDict() const;
    Json controlDict() const;
};

struct ApiRuntime {
    QString id;
    QString label;
    QString serverBinary;
    QString backend = QStringLiteral("unknown");
    std::optional<int> build;
    QString buildInfo;
    bool isDefault = false;
    bool available = true;
    QString unavailableReason;
    Json runtimeDict() const;
};

class ControlRequest {
public:
    ControlRequest(QString action, QString modelId = {}, double timeoutS = 300.0, QString runtimeId = {},
                   Json payload = Json::object(), bool forceRestart = false);
    const QString action;
    const QString modelId;
    const double timeoutS;
    const QString runtimeId;
    const Json payload;      // settings patch / query options (5.7.3)
    const bool forceRestart; // restart even when the model is already active
    bool done() const;
    std::chrono::steady_clock::time_point deadline() const;
    void complete(const Json &result = Json::object());
    void fail(const QString &message, int status = 500, const QString &code = QStringLiteral("switch_failed"),
              bool backendUntouched = false);
    Json wait(); // throws ControlApiError

private:
    std::chrono::steady_clock::time_point m_created;
    mutable std::mutex m_mutex;
    std::condition_variable m_cv;
    bool m_done = false;
    Json m_result;
    std::optional<ControlApiError> m_error;
};

using SwitchCallback = std::function<Json(const QString &modelId, double timeoutS, const Json &options)>;
using StopCallback = std::function<Json(double timeoutS)>;
// get / update / reset of a model's persisted launch settings (5.7.3).
using SettingsCallback = std::function<Json(const QString &modelId, const Json &payload)>;
// Live adapter list after a read or change through the API (worker thread).
using LoraUpdatedCallback = std::function<void(const Json &adapters)>;
using LogCallback = std::function<void(const QString &)>;
using RuntimeProbe = std::function<ApiRuntime(const ApiRuntime &)>;

class ControlApiServer;

class ProxyLease {
public:
    ProxyLease(QString backendUrl, QString alias, std::optional<QString> apiKey, QString modelId, ControlApiServer *api);
    ~ProxyLease();
    ProxyLease(const ProxyLease &) = delete;
    ProxyLease &operator=(const ProxyLease &) = delete;
    void release();
    const QString backendUrl;
    const QString alias;
    const std::optional<QString> backendApiKey;
    const QString modelId;

private:
    ControlApiServer *m_api;
    bool m_released = false;
};

class ControlApiServer : public std::enable_shared_from_this<ControlApiServer> {
public:
    struct Options {
        QString host = QStringLiteral("127.0.0.1");
        int port = 1233;
        QString token;
        SwitchCallback switchCallback;
        StopCallback stopCallback;
        LogCallback logCallback;
        double switchTimeoutS = 300.0;
        RuntimeProbe runtimeProbe;
        SettingsCallback getSettingsCallback;
        SettingsCallback updateSettingsCallback;
        SettingsCallback resetSettingsCallback;
        LoraUpdatedCallback loraUpdatedCallback;
    };
    // Create with std::make_shared: connection threads keep the server alive.
    explicit ControlApiServer(Options options); // throws std::invalid_argument
    ~ControlApiServer();

    QString token() const { return m_token; }
    QString host() const { return m_host; }
    int port() const { return m_port; }
    QString baseUrl() const;
    bool running() const;
    QString start(); // throws std::runtime_error (OSError) when the port cannot be bound
    void stop();

    void updateModels(const QList<ApiModel> &models);
    void updateRuntimes(const QList<ApiRuntime> &runtimes, const QString &defaultRuntimeId = {});
    QList<ApiRuntime> runtimes(bool probe = false) const;
    QString defaultRuntimeId() const;
    QList<ApiModel> models(bool includeUnrunnable = false) const;
    std::optional<ApiModel> model(const QString &id) const;
    Json status() const;
    // onlyOrigin (5.8.0): clear only when the active/loading server has this origin ("api" / "manual").
    void clearActive(const QString &modelId = {}, const QString &onlyOrigin = {});
    // 5.8.0 sync_external_server / clear_external: mirror a server the GUI launched by hand
    // into status() (managed_by "manual"); an API-managed server always wins.
    void syncExternalServer(const QString &modelId, const QString &alias = {}, const QString &backendUrl = {},
                            const std::optional<QString> &backendApiKey = std::nullopt, const QString &runtimeId = {},
                            const Json &detail = Json::object(), bool ready = true);
    void clearExternal(const QString &backendUrl = {});
    // settings: JSON object or null; forceRestart: JSON boolean (both validated).
    Json ensureModel(const QString &modelId, const Json &runtimeId = Json(), const Json &timeoutS = Json(),
                     const Json &settings = Json(), const Json &forceRestart = Json(false));
    // 5.7.3 settings endpoints; throw ControlApiError.
    Json getModelSettings(const QString &modelId = {}, const Json &options = Json::object());
    Json updateModelSettings(const QString &modelId = {}, const Json &payload = Json::object());
    Json resetModelSettings(const QString &modelId = {}, const Json &payload = Json::object());
    // 5.7.9: LoRA adapters of the running llama-server; payload is a JSON array
    // or {"adapters": [...], "merge"} / {"disable_all": true}.
    Json getLoraAdapters();
    Json setLoraAdapters(const Json &payload);
    // Copies a live adapter list into the status of the active model.
    void syncLiveLoras(const Json &adapters);
    std::unique_ptr<ProxyLease> acquireProxyLease(const QString &modelId = {});
    // force (5.8.0): a manually started server is only stopped with force=true.
    Json stopActive(bool force = false);
    bool authorised(const std::optional<QString> &authorization, const std::optional<QString> &xApiKey) const;
    void log(const QString &message) const;

    // exposed for tests
    static QString validatedLoopbackHost(const QString &host); // throws std::invalid_argument
    static QString validatedBackendUrl(const QString &value);  // throws ControlApiError

private:
    friend class ProxyLease;
    friend struct HttpConnection;
    void releaseProxyLease();
    ApiModel runnableModel(const QString &modelId) const;
    QString validatedRuntimeId(const Json &runtimeId) const;
    double validatedTimeout(const Json &timeoutS, double dflt) const;
    Json ensureModelLocked(const QString &modelId, const ApiModel &model, const QString &runtimeId, double timeoutS,
                           const Json &settings, bool forceRestart);
    Json restartIfActive(Json data, const QString &targetId, bool restart, const Json &runtimeId, const Json &timeoutS);
    void serveConnection(qintptr descriptor);
    struct Backend {
        QString modelId, url;
        std::optional<QString> apiKey;
    };
    Backend activeBackend() const;
    Json liveLoras(const Backend &backend) const;

    QString m_host;
    int m_port;
    QString m_token;
    SwitchCallback m_switch;
    StopCallback m_stop;
    LogCallback m_log;
    RuntimeProbe m_probe;
    SettingsCallback m_getSettings;
    SettingsCallback m_updateSettings;
    SettingsCallback m_resetSettings;
    LoraUpdatedCallback m_loraUpdated;
    double m_switchTimeoutS;

    mutable std::recursive_mutex m_catalogueLock;
    std::map<QString, ApiModel> m_models;
    QStringList m_modelOrder;
    QList<ApiRuntime> m_runtimes;
    QString m_defaultRuntimeId;

    mutable std::recursive_mutex m_stateLock;
    QString m_activeModelId;
    QString m_loadingModelId;
    QString m_activeOrigin;  // "" | "api" | "manual"
    QString m_loadingOrigin; // "" | "api" | "manual"
    QString m_activeRuntimeId;
    QString m_backendUrl;
    QString m_backendAlias;
    std::optional<QString> m_backendApiKey;
    Json m_activeDetail = Json::object();
    double m_activeSince = 0.0;
    std::mutex m_switchLock;
    int m_inflight = 0;

    QTcpServer *m_server = nullptr;
    std::shared_ptr<std::atomic<bool>> m_alive;
};

// discovery_payload / write_discovery_file / read_discovery_file
Json discoveryPayload(bool enabled, int port, const QString &token = {}, const QString &version = {},
                      std::optional<qint64> pid = std::nullopt, const QString &startedAt = {},
                      const QString &host = QStringLiteral("127.0.0.1"));
bool writeDiscoveryFile(const QString &path, const Json &payload);
Json readDiscoveryFile(const QString &path);

} // namespace autotuner::control
