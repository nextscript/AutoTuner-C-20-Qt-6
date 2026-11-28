// About window, update check and update download (gui/AboutDialog,
// gui/UpdateChecker, gui/UpdateInstaller) against a local fake of the
// GitHub endpoints. The helper scripts are never started here.

#include "gui/AboutDialog.h"
#include "gui/UpdateChecker.h"
#include "gui/UpdateInstaller.h"

#include <QApplication>
#include <QCryptographicHash>
#include <QDir>
#include <QFile>
#include <QHash>
#include <QLabel>
#include <QProgressBar>
#include <QPushButton>
#include <QSignalSpy>
#include <QTcpServer>
#include <QTcpSocket>
#include <QTemporaryDir>
#include <QTest>
#include <QTextBrowser>

using namespace autotuner::gui;

namespace {

// Minimal HTTP/1.1 server: path -> (status, body); counts requests per path.
class FakeGitHub : public QObject {
public:
    FakeGitHub()
    {
        server.listen(QHostAddress::LocalHost, 0);
        connect(&server, &QTcpServer::newConnection, this, [this] {
            while (QTcpSocket *s = server.nextPendingConnection()) {
                connect(s, &QTcpSocket::readyRead, s, [this, s] {
                    buffer[s] += s->readAll();
                    if (!buffer[s].contains("\r\n\r\n"))
                        return;
                    const QByteArray line = buffer[s].left(buffer[s].indexOf("\r\n"));
                    const bool head = line.startsWith("HEAD ");
                    const QString path = QString::fromLatin1(line.split(' ').value(1));
                    hits[path] += 1;
                    agents << QString::fromLatin1(buffer[s]).section(QStringLiteral("User-Agent: "), 1).section(QStringLiteral("\r\n"), 0, 0);
                    const auto it = routes.constFind(path);
                    const int status = it == routes.cend() ? 404 : it->first;
                    const QByteArray body = it == routes.cend() ? QByteArray("Not Found") : it->second;
                    s->write("HTTP/1.1 " + QByteArray::number(status) + (status == 200 ? " OK" : " Error")
                             + "\r\nContent-Length: " + QByteArray::number(body.size()) + "\r\nConnection: close\r\n\r\n"
                             + (head ? QByteArray() : body));
                    s->disconnectFromHost();
                });
                connect(s, &QTcpSocket::disconnected, s, [this, s] {
                    buffer.remove(s);
                    s->deleteLater();
                });
            }
        });
    }
    QString base() const { return QStringLiteral("http://127.0.0.1:%1").arg(server.serverPort()); }

    QTcpServer server;
    QHash<QTcpSocket *, QByteArray> buffer;
    QHash<QString, std::pair<int, QByteArray>> routes;
    QHash<QString, int> hits;
    QStringList agents;
};

QByteArray pkt(const QByteArray &payload)
{
    return QByteArray::number(payload.size() + 4, 16).rightJustified(4, '0') + payload;
}

QByteArray advertisement(const QStringList &tags)
{
    QByteArray out = pkt("# service=git-upload-pack\n") + "0000";
    out += pkt("1111111111111111111111111111111111111111 HEAD\0multi_ack side-band-64k\n");
    out += pkt("2222222222222222222222222222222222222222 refs/heads/main\n");
    for (const QString &t : tags) {
        out += pkt("3333333333333333333333333333333333333333 refs/tags/" + t.toLatin1() + "\n");
        out += pkt("4444444444444444444444444444444444444444 refs/tags/" + t.toLatin1() + "^{}\n");
    }
    return out + "0000";
}

const QByteArray kReadme = "# AutoTuner\n\nText\n\n## Changelog\n\nNew entries go on top.\n\n"
                           "### 9.9.0 - 2027-01-02\n\n- **Big:** new thing\n- fix\n\n"
                           "### 9.8.0 - 2027-01-01\n\nSmaller release.\n\n"
                           "### 5.6.4 - 2026-11-28\n\nFirst release.\n";

QByteArray sumLine(const QByteArray &content, const QByteArray &name)
{
    return QCryptographicHash::hash(content, QCryptographicHash::Sha256).toHex() + "  " + name + "\n";
}

UpdateCheckResult runCheck(UpdateChecker &checker)
{
    QSignalSpy spy(&checker, &UpdateChecker::finished);
    checker.check();
    if (!spy.wait(20000)) {
        UpdateCheckResult r;
        r.state = UpdateCheckResult::State::Error;
        r.error = QStringLiteral("no result");
        return r;
    }
    return spy.takeFirst().at(0).value<UpdateCheckResult>();
}

} // namespace

class AboutDialogTest : public QObject {
    Q_OBJECT

private slots:
    void parseTags()
    {
        const QByteArray adv = advertisement({QStringLiteral("v5.6.4"), QStringLiteral("v5.6.10"), QStringLiteral("v5.6.9"),
                                              QStringLiteral("uve-player-v1.2.0"), QStringLiteral("v6.0.0-rc1"),
                                              QStringLiteral("v5.7")});
        QCOMPARE(UpdateChecker::parseTagVersions(adv),
                 (QStringList{QStringLiteral("5.7"), QStringLiteral("5.6.10"), QStringLiteral("5.6.9"), QStringLiteral("5.6.4")}));
        QVERIFY(UpdateChecker::parseTagVersions("garbage").isEmpty());
    }

    void versions()
    {
        QVERIFY(UpdateChecker::compareVersions(QStringLiteral("5.6.10"), QStringLiteral("5.6.9")) > 0);
        QVERIFY(UpdateChecker::compareVersions(QStringLiteral("5.6"), QStringLiteral("5.6.0")) == 0);
        QVERIFY(UpdateChecker::compareVersions(QStringLiteral("5.6.4"), QStringLiteral("5.7")) < 0);
    }

    void sums()
    {
        const QByteArray text = QByteArray(64, 'a') + "  AutoTuner-1-win64-Setup.exe\n" + QByteArray(64, 'b')
                                + " *AutoTuner-1-linux-x86_64-Setup.deb\r\nnot a line\n";
        QCOMPARE(UpdateChecker::parseSha256Sums(text),
                 (QStringList{QStringLiteral("AutoTuner-1-win64-Setup.exe"), QStringLiteral("AutoTuner-1-linux-x86_64-Setup.deb")}));
    }

    void changelog()
    {
        const QString readme = QString::fromUtf8(kReadme);
        QCOMPARE(UpdateChecker::changelogEntry(readme, QStringLiteral("9.9.0")).value_or(QString()),
                 QStringLiteral("- **Big:** new thing\n- fix"));
        QCOMPARE(UpdateChecker::changelogEntry(readme, QStringLiteral("5.6.4")).value_or(QString()), QStringLiteral("First release."));
        QVERIFY(!UpdateChecker::changelogEntry(readme, QStringLiteral("1.0")).has_value());
        QVERIFY(!UpdateChecker::changelogEntry(QStringLiteral("no changelog"), QStringLiteral("9.9.0")).has_value());
        // A following "## " section ends the changelog (scripts/release_notes.py).
        QCOMPARE(UpdateChecker::changelogEntry(QStringLiteral("x\n## Changelog\n### 1.0 - d\n\nA\n\n## License\nMIT"), QStringLiteral("1.0"))
                     .value_or(QString()),
                 QStringLiteral("A"));
    }

    void installKindsAndAssets()
    {
        QCOMPARE(UpdateChecker::assetName(QStringLiteral("win-setup"), QStringLiteral("5.6.7")), QStringLiteral("AutoTuner-5.6.7-win64-Setup.exe"));
        QCOMPARE(UpdateChecker::assetName(QStringLiteral("win-portable"), QStringLiteral("5.6.7")), QStringLiteral("AutoTuner-5.6.7-win64-Portable.zip"));
        QCOMPARE(UpdateChecker::assetName(QStringLiteral("linux-deb"), QStringLiteral("5.6.7")), QStringLiteral("AutoTuner-5.6.7-linux-x86_64-Setup.deb"));
        QCOMPARE(UpdateChecker::assetName(QStringLiteral("linux-portable"), QStringLiteral("5.6.7")),
                 QStringLiteral("AutoTuner-5.6.7-linux-x86_64-Portable.tar.gz"));
        QCOMPARE(UpdateChecker::assetName(QStringLiteral("macos-app"), QStringLiteral("5.6.7")),
                 QStringLiteral("AutoTuner-5.6.7-macos-universal-Portable.zip"));
        QVERIFY(UpdateChecker::assetName(QStringLiteral("manual"), QStringLiteral("5.6.7")).isEmpty());

        QTemporaryDir tmp;
        QDir d(tmp.path());
        QCOMPARE(UpdateChecker::detectInstallKind(tmp.path()), QStringLiteral("manual")); // e.g. a build folder
#if defined(Q_OS_WIN)
        QVERIFY(d.mkpath(QStringLiteral("settings")) && d.mkpath(QStringLiteral("assets")));
        QVERIFY(QFile(d.filePath(QStringLiteral("Qt6Core.dll"))).open(QIODevice::WriteOnly));
        QCOMPARE(UpdateChecker::detectInstallKind(tmp.path()), QStringLiteral("win-portable"));
        QVERIFY(QFile(d.filePath(QStringLiteral("Uninstall.exe"))).open(QIODevice::WriteOnly));
        QCOMPARE(UpdateChecker::detectInstallKind(tmp.path()), QStringLiteral("win-setup"));
#elif defined(Q_OS_MACOS)
        QCOMPARE(UpdateChecker::detectInstallKind(QStringLiteral("/Applications/AutoTuner.app/Contents/MacOS")),
                 QStringLiteral("macos-app"));
#else
        QCOMPARE(UpdateChecker::detectInstallKind(QStringLiteral("/opt/autotuner/usr/bin")), QStringLiteral("linux-deb"));
        QVERIFY(d.mkpath(QStringLiteral("AutoTuner-1-linux-x86_64/usr/bin")) && d.mkpath(QStringLiteral("AutoTuner-1-linux-x86_64/usr/share/autotuner")));
        QCOMPARE(UpdateChecker::detectInstallKind(d.filePath(QStringLiteral("AutoTuner-1-linux-x86_64/usr/bin"))),
                 QStringLiteral("linux-portable"));
        QCOMPARE(UpdateChecker::detectInstallKind(QStringLiteral("/usr/bin")), QStringLiteral("manual"));
#endif

        const QByteArray text = QByteArray(64, 'A') + "  x.zip\n" + QByteArray(64, 'b') + " *y.deb\n";
        const auto map = UpdateChecker::parseSha256Map(text);
        QCOMPARE(map.value(QStringLiteral("x.zip")), QString(64, QLatin1Char('a')));
        QCOMPARE(map.value(QStringLiteral("y.deb")), QString(64, QLatin1Char('b')));

        QVERIFY(UpdateInstaller::helperScript(QStringLiteral("win-setup")).contains("'win-portable'"));
        const QByteArray sh = UpdateInstaller::helperScript(QStringLiteral("linux-deb"));
        QVERIFY(sh.startsWith("#!/bin/sh") && sh.contains("linux-portable)") && sh.contains("macos-app)"));
    }

    void updateAvailableSkipsTagsWithoutPackages()
    {
        FakeGitHub gh;
        gh.routes[QStringLiteral("/o/r.git/info/refs?service=git-upload-pack")] =
            {200, advertisement({QStringLiteral("v5.6.4"), QStringLiteral("v9.8.0"), QStringLiteral("v9.9.0"), QStringLiteral("v9.10.0"),
                                 QStringLiteral("v9.11.0"), QStringLiteral("v9.12.0")})};
        // 9.12.0: tag only (release still building); 9.11.0: no Windows setup;
        // 9.10.0: listed but not downloadable yet; 9.9.0: complete.
        gh.routes[QStringLiteral("/o/r/releases/download/v9.11.0/SHA256SUMS.txt")] =
            {200, QByteArray(64, 'e') + "  AutoTuner-9.11.0-linux-x86_64-Setup.deb\n"};
        gh.routes[QStringLiteral("/o/r/releases/download/v9.10.0/SHA256SUMS.txt")] =
            {200, QByteArray(64, 'f') + "  AutoTuner-9.10.0-win64-Setup.exe\n"};
        gh.routes[QStringLiteral("/o/r/releases/download/v9.9.0/SHA256SUMS.txt")] =
            {200, QByteArray(64, 'c') + "  AutoTuner-9.9.0-win64-Setup.exe\n"};
        gh.routes[QStringLiteral("/o/r/releases/download/v9.9.0/AutoTuner-9.9.0-win64-Setup.exe")] = {200, "exe"};
        gh.routes[QStringLiteral("/raw/v9.9.0/README.md")] = {200, kReadme};
        UpdateChecker checker(QStringLiteral("9.7.1"));
        checker.setInstallKind(QStringLiteral("win-setup"));
        checker.setBaseUrls(gh.base() + QStringLiteral("/o/r"), gh.base() + QStringLiteral("/raw"));
        const UpdateCheckResult r = runCheck(checker);
        QCOMPARE(int(r.state), int(UpdateCheckResult::State::Update));
        QCOMPARE(r.latestVersion, QStringLiteral("9.9.0"));
        QCOMPARE(r.newerVersions, (QStringList{QStringLiteral("9.9.0"), QStringLiteral("9.8.0")}));
        QCOMPARE(r.assets, QStringList{QStringLiteral("AutoTuner-9.9.0-win64-Setup.exe")});
        QCOMPARE(r.installKind, QStringLiteral("win-setup"));
        QCOMPARE(r.assetName, QStringLiteral("AutoTuner-9.9.0-win64-Setup.exe"));
        QCOMPARE(r.assetSha256, QString(64, QLatin1Char('c')));
        QCOMPARE(r.assetUrl, gh.base() + QStringLiteral("/o/r/releases/download/v9.9.0/AutoTuner-9.9.0-win64-Setup.exe"));
        QVERIFY(r.canInstall());
        QCOMPARE(r.releaseUrl, gh.base() + QStringLiteral("/o/r/releases/tag/v9.9.0"));
        QVERIFY(r.releaseNotes.contains(QStringLiteral("### 9.9.0\n\n- **Big:** new thing")));
        QVERIFY(r.releaseNotes.contains(QStringLiteral("### 9.8.0\n\nSmaller release.")));
        QVERIFY(!r.releaseNotes.contains(QStringLiteral("First release.")));
        QCOMPARE(gh.hits.value(QStringLiteral("/o/r/releases/download/v9.12.0/SHA256SUMS.txt")), 1); // tried first
        QCOMPARE(gh.hits.value(QStringLiteral("/o/r/releases/download/v9.11.0/SHA256SUMS.txt")), 1);
        QCOMPARE(gh.hits.value(QStringLiteral("/o/r/releases/download/v9.10.0/AutoTuner-9.10.0-win64-Setup.exe")), 1);
        QVERIFY(gh.agents.front().startsWith(QStringLiteral("AutoTuner/9.7.1")));
        QVERIFY(!checker.busy());
    }

    void upToDateWithoutReleaseAndErrors()
    {
        FakeGitHub gh;
        const QString refs = QStringLiteral("/o/r.git/info/refs?service=git-upload-pack");
        UpdateChecker checker(QStringLiteral("5.6.5"));
        checker.setBaseUrls(gh.base() + QStringLiteral("/o/r"), gh.base() + QStringLiteral("/raw"));

        gh.routes[refs] = {200, advertisement({QStringLiteral("v5.6.4"), QStringLiteral("v5.6.5")})};
        UpdateCheckResult r = runCheck(checker);
        QCOMPARE(int(r.state), int(UpdateCheckResult::State::Current));
        QCOMPARE(r.currentVersion, QStringLiteral("5.6.5"));

        // A tag whose release has no packages yet is not an update.
        gh.routes[refs] = {200, advertisement({QStringLiteral("v5.6.5"), QStringLiteral("v5.6.6")})};
        r = runCheck(checker);
        QCOMPARE(int(r.state), int(UpdateCheckResult::State::Current));
        QVERIFY(r.latestVersion.isEmpty());

        gh.routes[refs] = {500, "oops"};
        r = runCheck(checker);
        QCOMPARE(int(r.state), int(UpdateCheckResult::State::Error));
        QCOMPARE(r.error, QStringLiteral("GitHub answered with HTTP 500"));

        // Unreachable host: a connection error, reported as such.
        QTcpServer closed;
        closed.listen(QHostAddress::LocalHost, 0);
        const quint16 port = closed.serverPort();
        closed.close();
        checker.setBaseUrls(QStringLiteral("http://127.0.0.1:%1/o/r").arg(port), QStringLiteral("http://127.0.0.1:%1/raw").arg(port));
        r = runCheck(checker);
        QCOMPARE(int(r.state), int(UpdateCheckResult::State::Error));
        QVERIFY2(r.error.startsWith(QStringLiteral("Could not reach GitHub: ")), qPrintable(r.error));
    }

    void dialogShowsUpdateAndFollowsTheme()
    {
        FakeGitHub gh;
        gh.routes[QStringLiteral("/o/r.git/info/refs?service=git-upload-pack")] = {200, advertisement({QStringLiteral("v9.9.0")})};
        gh.routes[QStringLiteral("/o/r/releases/download/v9.9.0/SHA256SUMS.txt")] = {200, QByteArray(64, 'd') + "  a.zip\n"};
        gh.routes[QStringLiteral("/raw/v9.9.0/README.md")] = {200, kReadme};

        AboutDialog dialog;
        dialog.checker()->setBaseUrls(gh.base() + QStringLiteral("/o/r"), gh.base() + QStringLiteral("/raw"));
        QVERIFY(dialog.isModal());
        QCOMPARE(dialog.windowTitle(), QStringLiteral("About AutoTuner"));
        QCOMPARE(dialog.state(), QStringLiteral("idle")); // manual check only, no request on open
        QVERIFY(gh.hits.isEmpty());
        QVERIFY(dialog.m_version->text().contains(QStringLiteral(AUTOTUNER_APP_VERSION)));
        QVERIFY(dialog.m_projectText->text().contains(QStringLiteral("https://github.com/DaWasteh/Auto-Tuner")));
        QVERIFY(dialog.m_projectText->text().contains(QStringLiteral("https://github.com/nextscript/AutoTuner-C-20-Qt-6")));
        QVERIFY(dialog.m_notes->isHidden());
        QVERIFY(dialog.m_releaseButton->isHidden());

        dialog.show();
        dialog.m_checkButton->click();
        QCOMPARE(dialog.state(), QStringLiteral("checking"));
        QVERIFY(dialog.m_progress->isVisible());
        QVERIFY(!dialog.m_checkButton->isEnabled());
        QTRY_COMPARE_WITH_TIMEOUT(dialog.state(), QStringLiteral("update"), 20000);
        QCOMPARE(dialog.m_statusTitle->text(), QStringLiteral("Update available: AutoTuner 9.9.0"));
        QVERIFY(dialog.m_notes->isVisible());
        QVERIFY(dialog.m_notes->toPlainText().contains(QStringLiteral("new thing")));
        QVERIFY(dialog.m_releaseButton->isVisible());
        QVERIFY(dialog.m_installButton->isHidden()); // a build folder is not a release package
        QVERIFY(!dialog.m_progress->isVisible());
        QCOMPARE(dialog.m_checkButton->text(), QStringLiteral("Check again"));

        // Theme integration: no own stylesheet or fixed colours; the application
        // theme (stylesheet, palette, font) applies while the window is open.
        QVERIFY(dialog.styleSheet().isEmpty());
        for (QWidget *w : dialog.findChildren<QWidget *>())
            QVERIFY2(w->styleSheet().isEmpty(), qPrintable(w->objectName()));
        QCOMPARE(dialog.m_version->property("themeRole").toString(), QStringLiteral("muted"));
        const QString previousSheet = qApp->styleSheet();
        const QFont previousFont = QApplication::font();
        qApp->setStyleSheet(QStringLiteral("QLabel[themeRole=\"muted\"] { color: rgb(1, 2, 3); }"));
        QTRY_COMPARE(dialog.m_version->palette().color(QPalette::WindowText), QColor(1, 2, 3));
        QFont bigger = previousFont;
        bigger.setPointSizeF(previousFont.pointSizeF() + 6);
        QApplication::setFont(bigger);
        QTRY_VERIFY(qAbs(dialog.m_title->font().pointSizeF() - bigger.pointSizeF() * 1.6) < 0.01);
        qApp->setStyleSheet(previousSheet);
        QApplication::setFont(previousFont);
    }
    void installDownloadsAndVerifies()
    {
        QTemporaryDir data;
        qputenv("AUTOTUNER_DATA_DIR", data.path().toUtf8());
        const QByteArray package = QByteArray(200000, 'p');
        const QByteArray name = "AutoTuner-9.9.0-win64-Portable.zip";
        FakeGitHub gh;
        gh.routes[QStringLiteral("/o/r.git/info/refs?service=git-upload-pack")] = {200, advertisement({QStringLiteral("v9.9.0")})};
        gh.routes[QStringLiteral("/o/r/releases/download/v9.9.0/SHA256SUMS.txt")] = {200, sumLine(package, name)};
        gh.routes[QStringLiteral("/o/r/releases/download/v9.9.0/") + QString::fromLatin1(name)] = {200, package};
        gh.routes[QStringLiteral("/raw/v9.9.0/README.md")] = {200, kReadme};

        AboutDialog dialog;
        dialog.checker()->setBaseUrls(gh.base() + QStringLiteral("/o/r"), gh.base() + QStringLiteral("/raw"));
        dialog.checker()->setInstallKind(QStringLiteral("win-portable"));
        dialog.show();
        dialog.m_checkButton->click();
        QTRY_COMPARE_WITH_TIMEOUT(dialog.state(), QStringLiteral("update"), 20000);
        QVERIFY(dialog.m_installButton->isVisible());
        QVERIFY(dialog.m_statusDetail->text().contains(QString::fromLatin1(name)));
        dialog.m_installButton->click();
        QCOMPARE(dialog.state(), QStringLiteral("downloading"));
        QCOMPARE(dialog.m_installButton->text(), QStringLiteral("Cancel download"));
        QTRY_COMPARE_WITH_TIMEOUT(dialog.state(), QStringLiteral("ready"), 20000);
        QCOMPARE(dialog.result(), int(QDialog::Accepted));
        QCOMPARE(dialog.readyKind(), QStringLiteral("win-portable"));
        const QString file = QDir(data.path()).filePath(QStringLiteral("updates/") + QString::fromLatin1(name));
        QCOMPARE(QDir::cleanPath(dialog.readyPackage()), QDir::cleanPath(file));
        QFile f(file);
        QVERIFY(f.open(QIODevice::ReadOnly));
        QCOMPARE(f.readAll(), package);
        f.close(); // Windows cannot remove an open file
        QVERIFY(!QFile::exists(file + QStringLiteral(".part")));

        // A verified earlier download is reused without a request.
        UpdateCheckResult release;
        release.state = UpdateCheckResult::State::Update;
        release.assetName = QString::fromLatin1(name);
        release.assetSha256 = UpdateInstaller::sha256File(file);
        release.assetUrl = gh.base() + QStringLiteral("/o/r/releases/download/v9.9.0/") + QString::fromLatin1(name);
        UpdateInstaller installer(QDir(data.path()).filePath(QStringLiteral("updates")));
        QSignalSpy ready(&installer, &UpdateInstaller::packageReady);
        QSignalSpy failed(&installer, &UpdateInstaller::failed);
        const int hits = gh.hits.value(QStringLiteral("/o/r/releases/download/v9.9.0/") + QString::fromLatin1(name));
        installer.download(release);
        QCOMPARE(ready.size(), 1);
        QCOMPARE(gh.hits.value(QStringLiteral("/o/r/releases/download/v9.9.0/") + QString::fromLatin1(name)), hits);

        // A checksum mismatch is retried once, then refused, and nothing stays behind.
        QFile::remove(file);
        release.assetSha256 = QString(64, QLatin1Char('0'));
        installer.download(release);
        QVERIFY(failed.wait(20000));
        QCOMPARE(failed.takeFirst().at(0).toString(), QStringLiteral("The download does not match SHA256SUMS.txt and was discarded."));
        QCOMPARE(gh.hits.value(QStringLiteral("/o/r/releases/download/v9.9.0/") + QString::fromLatin1(name)), hits + 2);
        QVERIFY(!QFile::exists(file) && !QFile::exists(file + QStringLiteral(".part")));

        // A missing file is a failed download.
        release.assetUrl = gh.base() + QStringLiteral("/o/r/missing.zip");
        installer.download(release);
        QVERIFY(failed.wait(20000));
        QVERIFY2(failed.takeFirst().at(0).toString().startsWith(QStringLiteral("Download failed: ")), "404");

        // A build folder cannot be updated in place.
        QString error;
        QVERIFY(!installer.launch(file, QStringLiteral("manual"), &error));
        QVERIFY(error.contains(QStringLiteral("release page")));
        qunsetenv("AUTOTUNER_DATA_DIR");
    }
};

int main(int argc, char **argv)
{
    QCoreApplication::setAttribute(Qt::AA_DontUseNativeDialogs);
#ifndef Q_OS_WIN
    if (qEnvironmentVariableIsEmpty("QT_QPA_PLATFORM"))
        qputenv("QT_QPA_PLATFORM", "offscreen");
#endif
    QApplication app(argc, argv);
    AboutDialogTest t;
    return QTest::qExec(&t, argc, argv);
}

#include "test_about.moc"
