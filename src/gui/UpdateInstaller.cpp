#include "gui/UpdateInstaller.h"

#include <QCoreApplication>
#include <QCryptographicHash>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QNetworkAccessManager>
#include <QNetworkReply>
#include <QNetworkRequest>
#include <QProcess>
#include <QSaveFile>

#ifdef Q_OS_WIN
#include <qt_windows.h>
#endif

namespace autotuner::gui {

namespace {

// Waits outside AutoTuner for its exit, installs, logs and restarts it (no own elevation).
const char kWindowsScript[] = R"PS(
param([int]$WaitPid, [string]$Mode, [string]$Package, [string]$Target, [string]$Restart, [string]$Log)
$ErrorActionPreference = 'Stop'
function Write-Log([string]$m) { try { Add-Content -LiteralPath $Log -Value ("{0} {1}" -f (Get-Date -Format s), $m) } catch {} }
Write-Log "start mode=$Mode package=$Package target=$Target"
try {
    $p = Get-Process -Id $WaitPid -ErrorAction SilentlyContinue
    if ($p) { if (-not $p.WaitForExit(60000)) { Stop-Process -Id $WaitPid -Force; [void]$p.WaitForExit(10000) } }
    Start-Sleep -Milliseconds 500
    switch ($Mode) {
        'win-setup' {
            # ShellExecute honours the installer manifest (Windows asks for elevation).
            # /D= must come last and unquoted (NSIS rule).
            $r = $null
            try { $r = Start-Process -FilePath $Package -ArgumentList @('/S', "/D=$Target") -Wait -PassThru }
            catch { Write-Log "installer not started (elevation declined?): $_" }
            if ($r) {
                Write-Log "installer exit code $($r.ExitCode)"
                if ($r.ExitCode -eq 0) { Remove-Item -LiteralPath $Package -Force -ErrorAction SilentlyContinue }
                else { Start-Process -FilePath $Package; exit 0 }  # visible wizard; it offers to start AutoTuner
            }
        }
        'win-portable' {
            $tmp = Join-Path (Split-Path -Parent $Package) 'extract'
            if (Test-Path -LiteralPath $tmp) { Remove-Item -LiteralPath $tmp -Recurse -Force }
            Expand-Archive -LiteralPath $Package -DestinationPath $tmp -Force
            $src = $tmp
            $items = @(Get-ChildItem -LiteralPath $tmp -Force)
            if ($items.Count -eq 1 -and $items[0].PSIsContainer) { $src = $items[0].FullName }  # top-level folder of the zip
            Get-ChildItem -LiteralPath $src -Force | Copy-Item -Destination $Target -Recurse -Force
            Remove-Item -LiteralPath $tmp -Recurse -Force
            Remove-Item -LiteralPath $Package -Force -ErrorAction SilentlyContinue
        }
    }
    Write-Log 'done'
} catch {
    Write-Log "error: $_"
}
Start-Process -FilePath $Restart -WorkingDirectory (Split-Path -Parent $Restart)
)PS";

// Same for Linux and macOS: sh install-update.sh <pid> <mode> <package> <target> <restart> <log>
const char kPosixScript[] = R"SH(#!/bin/sh
pid="$1"; mode="$2"; pkg="$3"; target="$4"; restart="$5"; log="$6"
exec >>"$log" 2>&1
echo "$(date '+%Y-%m-%dT%H:%M:%S') start mode=$mode package=$pkg target=$target"
i=0
while kill -0 "$pid" 2>/dev/null && [ "$i" -lt 120 ]; do sleep 0.5; i=$((i + 1)); done
kill -0 "$pid" 2>/dev/null && kill -9 "$pid"
sleep 1
tmp="$(dirname "$pkg")/extract"
rm -rf "$tmp" && mkdir -p "$tmp"
ok=1
case "$mode" in
linux-portable)
    if tar -xzf "$pkg" -C "$tmp"; then
        src="$(find "$tmp" -mindepth 1 -maxdepth 1 -type d | head -n 1)"
        [ -n "$src" ] && cp -a "$src"/. "$target"/ && ok=0
    fi ;;
linux-deb)
    if command -v pkexec >/dev/null 2>&1; then
        pkexec apt-get install -y "$pkg" && ok=0
    fi
    if [ "$ok" -ne 0 ]; then
        echo "pkexec/apt-get failed, opening the package"
        xdg-open "$pkg" >/dev/null 2>&1 &
        echo "$(date '+%Y-%m-%dT%H:%M:%S') handed off"
        exit 0
    fi ;;
macos-app)
    if ditto -x -k "$pkg" "$tmp" && [ -d "$tmp/AutoTuner.app" ]; then
        rm -rf "$target.new"
        if ditto "$tmp/AutoTuner.app" "$target.new"; then
            rm -rf "$target" && mv "$target.new" "$target" && ok=0
        fi
        xattr -dr com.apple.quarantine "$target" 2>/dev/null
    fi ;;
esac
rm -rf "$tmp"
[ "$ok" -eq 0 ] && rm -f "$pkg"
echo "$(date '+%Y-%m-%dT%H:%M:%S') done ok=$ok"
if [ "$mode" = macos-app ]; then open "$target"; else nohup "$restart" >/dev/null 2>&1 & fi
)SH";

} // namespace

UpdateInstaller::UpdateInstaller(QString updateDir, QObject *parent)
    : QObject(parent), m_dir(std::move(updateDir)), m_net(new QNetworkAccessManager(this))
{
}

QString UpdateInstaller::sha256File(const QString &file)
{
    QFile f(file);
    if (!f.open(QIODevice::ReadOnly))
        return {};
    QCryptographicHash h(QCryptographicHash::Sha256);
    h.addData(&f);
    return QString::fromLatin1(h.result().toHex());
}

QByteArray UpdateInstaller::helperScript(const QString &kind)
{
    return kind.startsWith(QLatin1String("win-")) ? QByteArray(kWindowsScript) : QByteArray(kPosixScript);
}

void UpdateInstaller::download(const UpdateCheckResult &release)
{
    if (busy())
        return;
    if (!release.canInstall()) {
        emit failed(QStringLiteral("No package for this system in the release - check again."));
        return;
    }
    m_release = release;
    if (!QDir().mkpath(m_dir)) {
        emit failed(QStringLiteral("Could not create %1").arg(QDir::toNativeSeparators(m_dir)));
        return;
    }
    // Packages of other versions are not needed any more; the log stays.
    QDir dir(m_dir);
    for (const QString &name : dir.entryList(QDir::Files))
        if (name != release.assetName && name != QLatin1String("install-update.log"))
            dir.remove(name);
    const QString file = dir.filePath(release.assetName);
    if (QFileInfo::exists(file) && sha256File(file) == release.assetSha256) { // e.g. after a declined elevation
        emit packageReady(file);
        return;
    }
    QFile::remove(file);
    start(true);
}

void UpdateInstaller::start(bool retryAfterMismatch)
{
    const QString file = QDir(m_dir).filePath(m_release.assetName);
    m_part = new QFile(file + QStringLiteral(".part"), this);
    if (!m_part->open(QIODevice::WriteOnly | QIODevice::Truncate)) {
        emit failed(QStringLiteral("Could not write %1").arg(QDir::toNativeSeparators(m_part->fileName())));
        m_part->deleteLater();
        m_part = nullptr;
        return;
    }
    QNetworkRequest request{QUrl(m_release.assetUrl)};
    request.setTransferTimeout(60000); // without data for a minute
    request.setHeader(QNetworkRequest::UserAgentHeader, QStringLiteral("AutoTuner/%1").arg(m_release.currentVersion));
    request.setAttribute(QNetworkRequest::RedirectPolicyAttribute, QNetworkRequest::NoLessSafeRedirectPolicy);
    QNetworkReply *reply = m_net->get(request);
    m_reply = reply;
    QFile *part = m_part;
    connect(reply, &QNetworkReply::readyRead, this, [reply, part] { part->write(reply->readAll()); });
    connect(reply, &QNetworkReply::downloadProgress, this, [this](qint64 received, qint64 total) {
        emit progress(received, total > 0 ? total : m_release.assetSize);
    });
    connect(reply, &QNetworkReply::finished, this, [this, reply, part, file, retryAfterMismatch] {
        reply->deleteLater();
        part->write(reply->readAll());
        part->close();
        part->deleteLater();
        m_part = nullptr;
        const int status = reply->attribute(QNetworkRequest::HttpStatusCodeAttribute).toInt();
        const QNetworkReply::NetworkError error = reply->error();
        const QString errorText = reply->errorString();
        m_reply.clear();
        if (error != QNetworkReply::NoError || status < 200 || status >= 300) {
            QFile::remove(part->fileName());
            emit failed(error == QNetworkReply::OperationCanceledError
                            ? QStringLiteral("Download cancelled.")
                            : QStringLiteral("Download failed: %1").arg(status != 0 && error == QNetworkReply::NoError
                                                                            ? QStringLiteral("HTTP %1").arg(status)
                                                                            : errorText));
            return;
        }
        if (sha256File(part->fileName()) != m_release.assetSha256) {
            QFile::remove(part->fileName());
            if (retryAfterMismatch) {
                start(false);
                return;
            }
            emit failed(QStringLiteral("The download does not match SHA256SUMS.txt and was discarded."));
            return;
        }
        if (!QFile::rename(part->fileName(), file)) {
            emit failed(QStringLiteral("Could not write %1").arg(QDir::toNativeSeparators(file)));
            return;
        }
        emit packageReady(file);
    });
}

void UpdateInstaller::cancel()
{
    if (m_reply)
        m_reply->abort();
}

bool UpdateInstaller::launch(const QString &package, const QString &kind, QString *error)
{
    const QString appDir = QCoreApplication::applicationDirPath();
    const bool windows = kind.startsWith(QLatin1String("win-"));
    QString target;
    QString restart = QCoreApplication::applicationFilePath();
    if (kind == QLatin1String("win-setup") || kind == QLatin1String("win-portable"))
        target = appDir;
    else if (kind == QLatin1String("linux-portable"))
        target = QDir::cleanPath(appDir + QStringLiteral("/../.."));
    else if (kind == QLatin1String("linux-deb"))
        target = QStringLiteral("/opt/autotuner");
    else if (kind == QLatin1String("macos-app"))
        target = QDir::cleanPath(appDir + QStringLiteral("/../.."));
    else {
        *error = QStringLiteral("This copy of AutoTuner cannot be updated automatically; use the release page.");
        return false;
    }

    const QString script = QDir(m_dir).filePath(windows ? QStringLiteral("install-update.ps1") : QStringLiteral("install-update.sh"));
    QSaveFile out(script);
    if (!out.open(QIODevice::WriteOnly) || out.write(helperScript(kind)) < 0 || !out.commit()) {
        *error = QStringLiteral("Could not write %1").arg(QDir::toNativeSeparators(script));
        return false;
    }
    const QString log = QDir(m_dir).filePath(QStringLiteral("install-update.log"));
    QProcess p;
    p.setWorkingDirectory(m_dir);
    if (windows) {
        p.setProgram(qEnvironmentVariable("SystemRoot", QStringLiteral("C:\\Windows"))
                     + QStringLiteral("\\System32\\WindowsPowerShell\\v1.0\\powershell.exe"));
        p.setArguments({QStringLiteral("-NoProfile"), QStringLiteral("-NonInteractive"), QStringLiteral("-ExecutionPolicy"),
                        QStringLiteral("Bypass"), QStringLiteral("-File"), QDir::toNativeSeparators(script),
                        QStringLiteral("-WaitPid"), QString::number(QCoreApplication::applicationPid()), QStringLiteral("-Mode"),
                        kind, QStringLiteral("-Package"), QDir::toNativeSeparators(package), QStringLiteral("-Target"),
                        QDir::toNativeSeparators(target), QStringLiteral("-Restart"), QDir::toNativeSeparators(restart),
                        QStringLiteral("-Log"), QDir::toNativeSeparators(log)});
#ifdef Q_OS_WIN
        p.setCreateProcessArgumentsModifier([](QProcess::CreateProcessArguments *a) { a->flags |= CREATE_NO_WINDOW; });
#endif
    } else {
        if (kind == QLatin1String("linux-portable"))
            restart = QDir(target).filePath(QStringLiteral("usr/bin/AutoTuner"));
        p.setProgram(QStringLiteral("/bin/sh"));
        p.setArguments({script, QString::number(QCoreApplication::applicationPid()), kind, package, target, restart, log});
    }
    if (!p.startDetached()) {
        *error = QStringLiteral("The update could not be started: %1").arg(p.errorString());
        return false;
    }
    return true;
}

} // namespace autotuner::gui
