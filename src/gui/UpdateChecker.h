#pragma once
// Update check for the About window; the installation is gui/UpdateInstaller.
//
// Like the UVE Player's AppUpdater it avoids api.github.com and its limit of
// 60 requests per hour and IP:
//   tags:          <repo>.git/info/refs?service=git-upload-pack  (refs/tags/v<version>)
//   packages:      <repo>/releases/download/v<version>/SHA256SUMS.txt
//                  and a HEAD request for this system's package
//   release notes: the "## Changelog" section of README.md at that tag
//                  (raw.githubusercontent.com), the same text the release
//                  workflow publishes as the release description.
// A tag alone is never an update: while the release workflow runs the tag
// exists but the packages do not. A version counts only when SHA256SUMS.txt
// lists the package of this installation and that package can be fetched;
// otherwise the next older tag is tried. Every request has a timeout.

#include <QHash>
#include <QList>
#include <QObject>
#include <QString>
#include <QStringList>
#include <QUrl>

#include <functional>
#include <optional>

class QNetworkAccessManager;

namespace autotuner::gui {

struct UpdateCheckResult {
    enum class State { Current, Update, Error };
    State state = State::Current;
    QString currentVersion;
    QString latestVersion;     // newest released version (Update)
    QStringList newerVersions; // released versions newer than the running one, newest first
    QString releaseNotes;      // Markdown: changelog entries of all newer versions
    QStringList assets;        // file names listed in SHA256SUMS.txt of latestVersion
    QString releaseUrl;        // release page of latestVersion (or the releases list)
    QString error;             // State::Error
    // The package of this installation (empty for kind "manual").
    QString installKind;
    QString assetName;
    QString assetSha256;
    QString assetUrl;
    qint64 assetSize = -1;

    bool canInstall() const { return state == State::Update && !assetName.isEmpty() && !assetSha256.isEmpty(); }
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
    QString installKind() const { return m_kind; }

    void check();

    // Tests: point the checker at a local server / pretend an installation kind.
    void setBaseUrls(const QString &repositoryBase, const QString &rawBase);
    void setInstallKind(const QString &kind) { m_kind = kind; }

    // --- pure helpers (tested) ---
    // How this copy was installed, from the folder of the executable:
    //   win-setup      Windows installer (Uninstall.exe next to AutoTuner.exe)
    //   win-portable   Windows portable folder (settings/, assets/, Qt6Core.dll next to it)
    //   linux-deb      Debian package (/opt/autotuner/usr/bin)
    //   linux-portable Linux portable folder (<folder>/usr/bin with <folder>/usr/share/autotuner)
    //   macos-app      AutoTuner.app (Contents/MacOS)
    //   manual         anything else (e.g. a build folder): only the release page is offered
    static QString detectInstallKind(const QString &appDir);
    // The release file that updates an installation of that kind.
    static QString assetName(const QString &kind, const QString &version);
    // "git-upload-pack" pkt-line advertisement -> tag versions "5.6.4" (no peeled ^{} entries).
    static QStringList parseTagVersions(const QByteArray &advertisement);
    // Numeric comparison of dotted versions: <0, 0, >0.
    static int compareVersions(const QString &a, const QString &b);
    // File names from a SHA256SUMS.txt ("<hash>  <name>" or "<hash> *<name>").
    static QStringList parseSha256Sums(const QByteArray &text);
    // The same as name -> lower-case hash.
    static QHash<QString, QString> parseSha256Map(const QByteArray &text);
    // Changelog entries ("### <version> ...") of README.md, version -> body; scripts/release_notes.py.
    static std::optional<QString> changelogEntry(const QString &readme, const QString &version);

signals:
    void finished(const autotuner::gui::UpdateCheckResult &result);

private:
    using Done = std::function<void(bool ok, int status, const QByteArray &body, const QString &error)>;
    void get(const QUrl &url, Done done, bool head = false);
    void probe(int index);
    void found(UpdateCheckResult r);
    void finish(UpdateCheckResult result);

    QString m_current;
    QString m_kind;
    QString m_repoBase; // https://github.com/<owner>/<repo>
    QString m_rawBase;  // https://raw.githubusercontent.com/<owner>/<repo>
    QNetworkAccessManager *m_net = nullptr;
    bool m_busy = false;
    QStringList m_candidates; // tag versions newer than the running one, newest first
};

} // namespace autotuner::gui

Q_DECLARE_METATYPE(autotuner::gui::UpdateCheckResult)
