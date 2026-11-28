#pragma once
// Downloads the package of this installation (gui/UpdateChecker), verifies
// it against SHA256SUMS.txt and hands the installation to a small helper
// script that waits for AutoTuner to exit, installs and starts it again:
//   win-setup       Setup.exe /S /D=<install folder> (Windows asks for elevation
//                   itself; if the silent run fails the wizard is shown)
//   win-portable    Portable.zip extracted over the portable folder
//   linux-portable  Portable.tar.gz extracted over the portable folder
//   linux-deb       pkexec apt-get install <deb> (fallback: open the .deb)
//   macos-app       Portable.zip: AutoTuner.app replaced in place
// The package lives in <data dir>/updates; install-update.log there records
// the last run. Paths are passed as arguments, never pasted into the script.

#include "gui/UpdateChecker.h"

#include <QObject>
#include <QPointer>
#include <QString>

class QFile;
class QNetworkAccessManager;
class QNetworkReply;

namespace autotuner::gui {

class UpdateInstaller : public QObject {
    Q_OBJECT
public:
    explicit UpdateInstaller(QString updateDir, QObject *parent = nullptr);

    bool busy() const { return !m_reply.isNull(); }
    QString updateDir() const { return m_dir; }

    // Downloads (or reuses a verified earlier download) and emits packageReady.
    void download(const UpdateCheckResult &release);
    void cancel();

    // Writes and starts the helper; AutoTuner must quit right after a true result.
    bool launch(const QString &package, const QString &kind, QString *error);

    static QString sha256File(const QString &file);
    // The helper script for a kind ("win-*": PowerShell, others: POSIX sh).
    static QByteArray helperScript(const QString &kind);

signals:
    void progress(qint64 received, qint64 total);
    void packageReady(const QString &file);
    void failed(const QString &message);

private:
    void start(bool retryAfterMismatch);

    QString m_dir;
    QNetworkAccessManager *m_net = nullptr;
    QPointer<QNetworkReply> m_reply;
    QFile *m_part = nullptr;
    UpdateCheckResult m_release;
};

} // namespace autotuner::gui
