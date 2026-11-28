#include "gui/UpdateChecker.h"

#include <QNetworkAccessManager>
#include <QNetworkReply>
#include <QNetworkRequest>
#include <QRegularExpression>
#include <QSet>

#include <algorithm>

namespace autotuner::gui {

UpdateChecker::UpdateChecker(QString currentVersion, QObject *parent)
    : QObject(parent), m_current(std::move(currentVersion)),
      m_repoBase(QStringLiteral("https://github.com/%1").arg(QLatin1String(kRepository))),
      m_rawBase(QStringLiteral("https://raw.githubusercontent.com/%1").arg(QLatin1String(kRepository))),
      m_net(new QNetworkAccessManager(this))
{
    qRegisterMetaType<UpdateCheckResult>();
}

QString UpdateChecker::repositoryUrl() const
{
    return m_repoBase;
}

QString UpdateChecker::releasesUrl() const
{
    return m_repoBase + QStringLiteral("/releases");
}

void UpdateChecker::setBaseUrls(const QString &repositoryBase, const QString &rawBase)
{
    m_repoBase = repositoryBase;
    m_rawBase = rawBase;
}

QStringList UpdateChecker::parseTagVersions(const QByteArray &advertisement)
{
    static const QRegularExpression tag(QStringLiteral(R"(refs/tags/v(\d+(?:\.\d+)*)(\^\{\})?(?=[\s\x00]|$))"));
    QStringList out;
    QSet<QString> seen;
    for (auto it = tag.globalMatch(QString::fromLatin1(advertisement)); it.hasNext();) {
        const auto m = it.next();
        if (!m.captured(2).isEmpty() || seen.contains(m.captured(1)))
            continue;
        seen.insert(m.captured(1));
        out << m.captured(1);
    }
    std::sort(out.begin(), out.end(), [](const QString &a, const QString &b) { return compareVersions(a, b) > 0; });
    return out;
}

int UpdateChecker::compareVersions(const QString &a, const QString &b)
{
    const QStringList pa = a.split(QLatin1Char('.'));
    const QStringList pb = b.split(QLatin1Char('.'));
    for (qsizetype i = 0; i < std::max(pa.size(), pb.size()); ++i) {
        const long long x = i < pa.size() ? pa[i].toLongLong() : 0;
        const long long y = i < pb.size() ? pb[i].toLongLong() : 0;
        if (x != y)
            return x < y ? -1 : 1;
    }
    return 0;
}

QStringList UpdateChecker::parseSha256Sums(const QByteArray &text)
{
    QStringList names;
    static const QRegularExpression line(QStringLiteral(R"(^[0-9a-fA-F]{64}\s+\*?(\S.*?)\s*$)"));
    for (const QString &l : QString::fromUtf8(text).split(QLatin1Char('\n'))) {
        const auto m = line.match(l);
        if (m.hasMatch())
            names << m.captured(1);
    }
    return names;
}

std::optional<QString> UpdateChecker::changelogEntry(const QString &readme, const QString &version)
{
    const qsizetype start = readme.indexOf(QStringLiteral("\n## Changelog"));
    if (start < 0)
        return std::nullopt;
    const QString changelog = readme.mid(start);
    static const QRegularExpression heading(QStringLiteral(R"(^### \[?v?(\d+(?:\.\d+)*)\]?.*$)"),
                                            QRegularExpression::MultilineOption);
    QList<QRegularExpressionMatch> matches;
    for (auto it = heading.globalMatch(changelog); it.hasNext();)
        matches << it.next();
    for (qsizetype i = 0; i < matches.size(); ++i) {
        if (matches[i].captured(1) != version)
            continue;
        const qsizetype end = i + 1 < matches.size() ? matches[i + 1].capturedStart() : changelog.size();
        QString body = changelog.mid(matches[i].capturedEnd(), end - matches[i].capturedEnd());
        static const QRegularExpression nextSection(QStringLiteral(R"(^## )"), QRegularExpression::MultilineOption);
        if (const auto m = nextSection.match(body); m.hasMatch())
            body = body.left(m.capturedStart());
        return body.trimmed();
    }
    return std::nullopt;
}

void UpdateChecker::get(const QUrl &url, Done done)
{
    QNetworkRequest request(url);
    request.setTransferTimeout(kTimeoutMs);
    request.setHeader(QNetworkRequest::UserAgentHeader, QStringLiteral("AutoTuner/%1").arg(m_current));
    request.setAttribute(QNetworkRequest::RedirectPolicyAttribute, QNetworkRequest::NoLessSafeRedirectPolicy);
    QNetworkReply *reply = m_net->get(request);
    connect(reply, &QNetworkReply::finished, this, [reply, done = std::move(done)] {
        reply->deleteLater();
        const int status = reply->attribute(QNetworkRequest::HttpStatusCodeAttribute).toInt();
        const QByteArray body = reply->readAll();
        const bool ok = reply->error() == QNetworkReply::NoError && status >= 200 && status < 300;
        QString error;
        if (reply->error() != QNetworkReply::NoError && status == 0)
            error = reply->error() == QNetworkReply::OperationCanceledError || reply->error() == QNetworkReply::TimeoutError
                        ? QStringLiteral("GitHub did not answer within %1 s").arg(kTimeoutMs / 1000)
                        : reply->errorString();
        done(ok, status, body, error);
    });
}

void UpdateChecker::check()
{
    if (m_busy)
        return;
    m_busy = true;
    m_candidates.clear();
    get(QUrl(m_repoBase + QStringLiteral(".git/info/refs?service=git-upload-pack")),
        [this](bool ok, int status, const QByteArray &body, const QString &error) {
            if (!ok) {
                UpdateCheckResult r;
                r.state = UpdateCheckResult::State::Error;
                r.error = !error.isEmpty() ? QStringLiteral("Could not reach GitHub: %1").arg(error)
                                           : QStringLiteral("GitHub answered with HTTP %1").arg(status);
                finish(r);
                return;
            }
            for (const QString &v : parseTagVersions(body))
                if (compareVersions(v, m_current) > 0)
                    m_candidates << v;
            if (m_candidates.isEmpty()) {
                finish(UpdateCheckResult{});
                return;
            }
            probe(0);
        });
}

void UpdateChecker::probe(int index)
{
    if (index >= m_candidates.size()) {
        // Newer tags exist, but none has published packages yet (release still building).
        UpdateCheckResult r;
        r.state = UpdateCheckResult::State::Pending;
        r.latestVersion = m_candidates.front();
        r.releaseUrl = releasesUrl();
        finish(r);
        return;
    }
    const QString version = m_candidates[index];
    get(QUrl(m_repoBase + QStringLiteral("/releases/download/v%1/SHA256SUMS.txt").arg(version)),
        [this, index, version](bool ok, int status, const QByteArray &body, const QString &error) {
            if (!ok && status == 404) {
                probe(index + 1);
                return;
            }
            if (!ok) {
                UpdateCheckResult r;
                r.state = UpdateCheckResult::State::Error;
                r.error = !error.isEmpty() ? QStringLiteral("Could not read the release v%1: %2").arg(version, error)
                                           : QStringLiteral("GitHub answered with HTTP %1 for release v%2").arg(status).arg(version);
                finish(r);
                return;
            }
            UpdateCheckResult r;
            r.state = UpdateCheckResult::State::Update;
            r.latestVersion = version;
            r.newerVersions = m_candidates.mid(index);
            r.assets = parseSha256Sums(body);
            r.releaseUrl = m_repoBase + QStringLiteral("/releases/tag/v%1").arg(version);
            get(QUrl(m_rawBase + QStringLiteral("/v%1/README.md").arg(version)),
                [this, r](bool readmeOk, int, const QByteArray &readme, const QString &) mutable {
                    if (readmeOk) {
                        const QString text = QString::fromUtf8(readme);
                        QStringList parts;
                        for (const QString &v : r.newerVersions)
                            if (const auto entry = changelogEntry(text, v))
                                parts << QStringLiteral("### %1\n\n%2").arg(v, *entry);
                        r.releaseNotes = parts.join(QStringLiteral("\n\n"));
                    }
                    finish(r);
                });
        });
}

void UpdateChecker::finish(UpdateCheckResult result)
{
    result.currentVersion = m_current;
    if (result.releaseUrl.isEmpty())
        result.releaseUrl = releasesUrl();
    m_busy = false;
    emit finished(result);
}

} // namespace autotuner::gui
