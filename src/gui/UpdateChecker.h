#pragma once
// Manual update check for the About window (no update installation).
//
// Like the UVE Player's AppUpdater it avoids api.github.com and its limit of
// 60 requests per hour and IP:
//   tags:          <repo>.git/info/refs?service=git-upload-pack  (refs/tags/v<version>)
//   packages:      <repo>/releases/download/v<version>/SHA256SUMS.txt
//                  (a version counts only when its release has packages)
//   release notes: the "## Changelog" section of README.md at that tag
//                  (raw.githubusercontent.com), the same text the release
//                  workflow publishes as the release description.
// Every request has a timeout; nothing is sent besides the plain GET requests.

#include <QList>
#include <QObject>
#include <QPointer>
#include <QString>
#include <QStringList>
#include <QUrl>

#include <functional>
#include <optional>

class QNetworkAccessManager;
class QNetworkReply;

namespace autotuner::gui {

struct UpdateCheckResult {
    enum class State { Current, Update, Pending, Error };
    State state = State::Current;
    QString currentVersion;
    QString latestVersion;    // newest released version (Update) / newest tag (Pending)
    QStringList newerVersions; // released versions newer than the running one, newest first
    QString releaseNotes;     // Markdown: changelog entries of all newer versions
    QStringList assets;       // file names listed in SHA256SUMS.txt of latestVersion
    QString releaseUrl;       // release page of latestVersion (or the releases list)
    QString error;            // State::Error
};

class UpdateChecker : public QObject {
    Q_OBJECT
public:
    static constexpr const char *kRepository = "nextscript/AutoTuner-C-20-Qt-6";
    static constexpr int kTimeoutMs = 15000;

    explicit UpdateChecker(QString currentVersion, QObject *parent = nullptr);

    QString repositoryUrl() const;
    QString releasesUrl() const;
    bool busy() const { return m_busy; }

    void check();

    // Tests: point the checker at a local server.
    void setBaseUrls(const QString &repositoryBase, const QString &rawBase);

    // --- pure helpers (tested) ---
    // "git-upload-pack" pkt-line advertisement -> tag versions "5.6.4" (no peeled ^{} entries).
    static QStringList parseTagVersions(const QByteArray &advertisement);
    // Numeric comparison of dotted versions: <0, 0, >0.
    static int compareVersions(const QString &a, const QString &b);
    // File names from a SHA256SUMS.txt ("<hash>  <name>" or "<hash> *<name>").
    static QStringList parseSha256Sums(const QByteArray &text);
    // Changelog entries ("### <version> ...") of README.md, version -> body; scripts/release_notes.py.
    static std::optional<QString> changelogEntry(const QString &readme, const QString &version);

signals:
    void finished(const autotuner::gui::UpdateCheckResult &result);

private:
    using Done = std::function<void(bool ok, int status, const QByteArray &body, const QString &error)>;
    void get(const QUrl &url, Done done);
    void probe(int index);
    void finish(UpdateCheckResult result);

    QString m_current;
    QString m_repoBase;  // https://github.com/<owner>/<repo>
    QString m_rawBase;   // https://raw.githubusercontent.com/<owner>/<repo>
    QNetworkAccessManager *m_net = nullptr;
    bool m_busy = false;
    QStringList m_candidates; // tag versions newer than the running one, newest first
};

} // namespace autotuner::gui

Q_DECLARE_METATYPE(autotuner::gui::UpdateCheckResult)
