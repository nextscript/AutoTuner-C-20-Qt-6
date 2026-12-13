#include "gui/ServerProbe.h"

#include "gui/LoraDialogs.h"

#include <QNetworkAccessManager>
#include <QNetworkReply>
#include <QNetworkRequest>
#include <QUrl>

namespace autotuner::gui {

namespace {
QString pendingKey(const ProbeJob &job)
{
    return QString::number(job.token) + QLatin1Char('|') + job.kind;
}

QString trimSlash(QString url)
{
    while (url.endsWith(QLatin1Char('/')))
        url.chop(1);
    return url;
}

QNetworkRequest request(const QString &url, int timeoutMs)
{
    QNetworkRequest req{QUrl(url)};
    req.setTransferTimeout(timeoutMs);
    req.setAttribute(QNetworkRequest::RedirectPolicyAttribute, QNetworkRequest::ManualRedirectPolicy);
    return req;
}
} // namespace

QString clientBaseUrl(const QString &hostIn, int port)
{
    QString clean = hostIn.trimmed();
    if (clean.isEmpty() || clean == QLatin1String("0.0.0.0") || clean == QLatin1String("::")
        || clean == QLatin1String("[::]"))
        clean = QStringLiteral("127.0.0.1");
    if (clean.contains(QLatin1Char(':')) && !clean.startsWith(QLatin1Char('[')))
        clean = QLatin1Char('[') + clean + QLatin1Char(']');
    return QStringLiteral("http://%1:%2").arg(clean).arg(port);
}

ServerProbe::ServerProbe(QObject *parent) : QObject(parent), m_net(new QNetworkAccessManager(this))
{
    qRegisterMetaType<ProbeResult>();
}

bool ServerProbe::submit(const ProbeJob &job)
{
    const QString key = pendingKey(job);
    if (m_pending.contains(key))
        return false;
    m_pending.insert(key);
    const QString base = trimSlash(job.url);
    if (job.kind == QLatin1String("slots")) {
        QNetworkReply *reply = m_net->get(request(base + QStringLiteral("/slots"), 400));
        connect(reply, &QNetworkReply::finished, this, [this, reply, job] {
            ProbeResult r;
            r.job = job;
            if (reply->error() == QNetworkReply::NoError) {
                QByteArray body = reply->readAll();
                if (body.isEmpty())
                    body = "[]";
                const Json j = Json::parse(body.constData(), body.constData() + body.size(), nullptr, false);
                if (j.is_discarded())
                    r.error = QStringLiteral("invalid JSON");
                else
                    r.payload = j;
            } else {
                r.error = reply->errorString();
            }
            reply->deleteLater();
            finish(r);
        });
        return true;
    }
    QNetworkReply *reply = m_net->get(request(base + QStringLiteral("/health"), 300));
    connect(reply, &QNetworkReply::finished, this, [this, reply, job, base] {
        ProbeResult r;
        r.job = job;
        r.ready = reply->error() == QNetworkReply::NoError
                  && reply->attribute(QNetworkRequest::HttpStatusCodeAttribute).toInt() == 200;
        reply->deleteLater();
        if (!r.ready || !job.verifyModels) {
            finishReady(r);
            return;
        }
        QNetworkReply *models = m_net->get(request(base + QStringLiteral("/v1/models"), 300));
        connect(models, &QNetworkReply::finished, this, [this, models, r]() mutable {
            if (models->error() == QNetworkReply::NoError
                && models->attribute(QNetworkRequest::HttpStatusCodeAttribute).toInt() == 200) {
                const QByteArray body = models->readAll();
                const Json j = Json::parse(body.constData(), body.constData() + body.size(), nullptr, false);
                if (!j.is_discarded()) {
                    const Json data = j.is_object() ? j.value("data", Json::array()) : Json::array();
                    if (data.is_array()) {
                        QStringList ids;
                        for (const auto &item : data)
                            if (item.is_object() && item.contains("id") && !item["id"].is_null())
                                ids << QString::fromStdString(py::str(item["id"]));
                        r.servedIds = ids;
                    }
                }
            }
            models->deleteLater();
            finishReady(r);
        });
    });
    return true;
}

void ServerProbe::finishReady(const ProbeResult &r)
{
    const bool post = !r.job.startupLoraScales.empty();
    if (!r.ready || (!post && !r.job.hasLoras)) {
        finish(r);
        return;
    }
    requestLoraAdapters(m_net, this, r.job.url, r.job.apiKey, r.job.startupLoraScales, post ? 5000 : 3000,
                        [this, r](const std::optional<Json> &adapters, const QString &error) {
                            ProbeResult done = r;
                            done.liveLoras = adapters;
                            done.loraError = error;
                            finish(done);
                        });
}

void ServerProbe::finish(const ProbeResult &r)
{
    m_pending.remove(pendingKey(r.job));
    emit result(r);
}

} // namespace autotuner::gui
