#pragma once
// Port of qt_launcher._ServerProbeWorker: readiness (/health, optional
// /v1/models identity check) and /slots probes without blocking the GUI.
// Implemented with asynchronous QNetworkAccessManager requests and the same
// timeouts (0.3 s health/models, 0.4 s slots); one job per (token, kind) is
// in flight at a time.

#include "core/PyCompat.h"

#include <QObject>
#include <QSet>
#include <QString>
#include <QStringList>

#include <optional>

class QNetworkAccessManager;

namespace autotuner::gui {

struct ProbeJob {
    qint64 token = 0;
    QString kind = QStringLiteral("health"); // "health" | "slots"
    QString url;
    bool verifyModels = false;
    // LoRA (5.7.9): scales to set before the server counts as ready
    bool hasLoras = false;
    Json startupLoraScales = Json::array();
    QString apiKey;
};

struct ProbeResult {
    ProbeJob job;
    bool ready = false;
    std::optional<QStringList> servedIds; // nullopt = /v1/models unavailable
    std::optional<Json> payload;          // /slots
    QString error;
    std::optional<Json> liveLoras;        // /lora-adapters
    QString loraError;
};

class ServerProbe : public QObject {
    Q_OBJECT
public:
    explicit ServerProbe(QObject *parent = nullptr);
    bool submit(const ProbeJob &job);

signals:
    void result(const autotuner::gui::ProbeResult &result);

private:
    void finish(const ProbeResult &r);
    void finishReady(const ProbeResult &r); // LoRA step, then finish
    QNetworkAccessManager *m_net;
    QSet<QString> m_pending;
};

// ocr_workflow.client_base_url
QString clientBaseUrl(const QString &host, int port);

} // namespace autotuner::gui

Q_DECLARE_METATYPE(autotuner::gui::ProbeResult)
