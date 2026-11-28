#include "gui/UpdateChecker.h"

#include <QCoreApplication>
#include <QDir>
#include <QFileInfo>
#include <QNetworkAccessManager>
#include <QNetworkReply>
#include <QNetworkRequest>
#include <QRegularExpression>
#include <QSet>

#include <algorithm>

namespace autotuner::gui {

UpdateChecker::UpdateChecker(QString currentVersion, QObject *parent)
    : QObject(parent), m_current(std::move(currentVersion)),
      m_kind(detectInstallKind(QCoreApplication::applicationDirPath())),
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

QString UpdateChecker::detectInstallKind(const QString &appDir)
{
    const QDir dir(appDir);
#if defined(Q_OS_WIN)
    if (QFileInfo::exists(dir.filePath(QStringLiteral("Uninstall.exe"))))
        return QStringLiteral("win-setup");
    if (QFileInfo(dir.filePath(QStringLiteral("settings"))).isDir() && QFileInfo(dir.filePath(QStringLiteral("assets"))).isDir()
        && QFileInfo::exists(dir.filePath(QStringLiteral("Qt6Core.dll"))))
        return QStringLiteral("win-portable");
#elif defined(Q_OS_MACOS)
    if (QDir::cleanPath(appDir).endsWith(QLatin1String(".app/Contents/MacOS")))
        return QStringLiteral("macos-app");
#else
    const QString clean = QDir::cleanPath(appDir);
    if (clean == QLatin1String("/opt/autotuner/usr/bin"))
        return QStringLiteral("linux-deb");
    if (clean.endsWith(QLatin1String("/usr/bin")) && !clean.startsWith(QLatin1String("/usr/"))
        && QFileInfo(dir.filePath(QStringLiteral("../share/autotuner"))).isDir())
        return QStringLiteral("linux-portable");
#endif
    Q_UNUSED(dir);
    return QStringLiteral("manual");
}

QString UpdateChecker::assetName(const QString &kind, const QString &version)
{
    const QString base = QStringLiteral("AutoTuner-") + version;
    if (kind == QLatin1String("win-setup"))
        return base + QStringLiteral("-win64-Setup.exe");
    if (kind == QLatin1String("win-portable"))
        return base + QStringLiteral("-win64-Portable.zip");
    if (kind == QLatin1String("linux-deb"))
        return base + QStringLiteral("-linux-x86_64-Setup.deb");
    if (kind == QLatin1String("linux-portable"))
        return base + QStringLiteral("-linux-x86_64-Portable.tar.gz");
    if (kind == QLatin1String("macos-app"))
        return base + QStringLiteral("-macos-universal-Portable.zip"); // the bundle itself, replaced in place
    return {};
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

QHash<QString, QString> UpdateChecker::parseSha256Map(const QByteArray &text)
{
    QHash<QString, QString> sums;
    static const QRegularExpression line(QStringLiteral(R"(^([0-9a-fA-F]{64})\s+\*?(\S.*?)\s*$)"));
    for (const QString &l : QString::fromUtf8(text).split(QLatin1Char('\n'))) {
        const auto m = line.match(l);
        if (m.hasMatch())
            sums.insert(m.captured(2), m.captured(1).toLower());
    }
    return sums;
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

void UpdateChecker::get(const QUrl &url, Done done, bool head)
{
    QNetworkRequest request(url);
    request.setTransferTimeout(kTimeoutMs);
    request.setHeader(QNetworkRequest::UserAgentHeader, QStringLiteral("AutoTuner/%1").arg(m_current));
    request.setAttribute(QNetworkRequest::RedirectPolicyAttribute, QNetworkRequest::NoLessSafeRedirectPolicy);
    QNetworkReply *reply = head ? m_net->head(request) : m_net->get(request);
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
        // Newer tags exist, but none has a published package for this system
        // (e.g. the release workflow is still building): no update yet.
        finish(UpdateCheckResult{});
        return;
    }
    const QString version = m_candidates[index];
    const QString download = m_repoBase + QStringLiteral("/releases/download/v%1/").arg(version);
    get(QUrl(download + QStringLiteral("SHA256SUMS.txt")),
        [this, index, version, download](bool ok, int status, const QByteArray &body, const QString &error) {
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
            r.installKind = m_kind;
            const QString asset = assetName(m_kind, version);
            if (asset.isEmpty()) { // not an installed package: offer the release page only
                found(r);
                return;
            }
            const QString sha = parseSha256Map(body).value(asset);
            if (sha.isEmpty()) { // the release has no package for this system
                probe(index + 1);
                return;
            }
            // The package must be downloadable, not only listed (upload still running).
            get(
                QUrl(download + asset),
                [this, index, r, asset, sha, download](bool headOk, int headStatus, const QByteArray &,
                                                       const QString &headError) mutable {
                    if (!headOk && headStatus == 404) {
                        probe(index + 1);
                        return;
                    }
                    if (!headOk) {
                        UpdateCheckResult e;
                        e.state = UpdateCheckResult::State::Error;
                        e.error = !headError.isEmpty()
                                      ? QStringLiteral("Could not read %1: %2").arg(asset, headError)
                                      : QStringLiteral("GitHub answered with HTTP %1 for %2").arg(headStatus).arg(asset);
                        finish(e);
                        return;
                    }
                    r.assetName = asset;
                    r.assetSha256 = sha;
                    r.assetUrl = download + asset;
                    found(r);
                },
                true);
        });
}

void UpdateChecker::found(UpdateCheckResult r)
{
    get(QUrl(m_rawBase + QStringLiteral("/v%1/README.md").arg(r.latestVersion)),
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
