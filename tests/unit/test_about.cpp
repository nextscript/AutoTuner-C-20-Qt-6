// About window and update check (gui/AboutDialog, gui/UpdateChecker) against
// a local fake of the three GitHub endpoints the checker reads.

#include "gui/AboutDialog.h"
#include "gui/UpdateChecker.h"

#include <QApplication>
#include <QHash>
#include <QLabel>
#include <QProgressBar>
#include <QPushButton>
#include <QSignalSpy>
#include <QTcpServer>
#include <QTcpSocket>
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
                    const QString path = QString::fromLatin1(line.split(' ').value(1));
                    hits[path] += 1;
                    agents << QString::fromLatin1(buffer[s]).section(QStringLiteral("User-Agent: "), 1).section(QStringLiteral("\r\n"), 0, 0);
                    const auto it = routes.constFind(path);
                    const int status = it == routes.cend() ? 404 : it->first;
                    const QByteArray body = it == routes.cend() ? QByteArray("Not Found") : it->second;
                    s->write("HTTP/1.1 " + QByteArray::number(status) + (status == 200 ? " OK" : " Error")
                             + "\r\nContent-Length: " + QByteArray::number(body.size()) + "\r\nConnection: close\r\n\r\n" + body);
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

UpdateCheckResult runCheck(UpdateChecker &checker)
{
    QSignalSpy spy(&checker, &UpdateChecker::finished);
    checker.check();
    if (!spy.wait(20000))
        return {UpdateCheckResult::State::Error, {}, {}, {}, {}, {}, {}, QStringLiteral("no result")};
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

    void updateAvailableSkipsTagsWithoutPackages()
    {
        FakeGitHub gh;
        gh.routes[QStringLiteral("/o/r.git/info/refs?service=git-upload-pack")] =
            {200, advertisement({QStringLiteral("v5.6.4"), QStringLiteral("v9.8.0"), QStringLiteral("v9.9.0"), QStringLiteral("v9.10.0")})};
        gh.routes[QStringLiteral("/o/r/releases/download/v9.9.0/SHA256SUMS.txt")] =
            {200, QByteArray(64, 'c') + "  AutoTuner-9.9.0-win64-Setup.exe\n"};
        gh.routes[QStringLiteral("/raw/v9.9.0/README.md")] = {200, kReadme};
        UpdateChecker checker(QStringLiteral("9.7.1"));
        checker.setBaseUrls(gh.base() + QStringLiteral("/o/r"), gh.base() + QStringLiteral("/raw"));
        const UpdateCheckResult r = runCheck(checker);
        QCOMPARE(int(r.state), int(UpdateCheckResult::State::Update));
        QCOMPARE(r.latestVersion, QStringLiteral("9.9.0"));
        QCOMPARE(r.newerVersions, (QStringList{QStringLiteral("9.9.0"), QStringLiteral("9.8.0")}));
        QCOMPARE(r.assets, QStringList{QStringLiteral("AutoTuner-9.9.0-win64-Setup.exe")});
        QCOMPARE(r.releaseUrl, gh.base() + QStringLiteral("/o/r/releases/tag/v9.9.0"));
        QVERIFY(r.releaseNotes.contains(QStringLiteral("### 9.9.0\n\n- **Big:** new thing")));
        QVERIFY(r.releaseNotes.contains(QStringLiteral("### 9.8.0\n\nSmaller release.")));
        QVERIFY(!r.releaseNotes.contains(QStringLiteral("First release.")));
        QCOMPARE(gh.hits.value(QStringLiteral("/o/r/releases/download/v9.10.0/SHA256SUMS.txt")), 1); // tried first
        QVERIFY(gh.agents.front().startsWith(QStringLiteral("AutoTuner/9.7.1")));
        QVERIFY(!checker.busy());
    }

    void upToDatePendingAndErrors()
    {
        FakeGitHub gh;
        const QString refs = QStringLiteral("/o/r.git/info/refs?service=git-upload-pack");
        UpdateChecker checker(QStringLiteral("5.6.5"));
        checker.setBaseUrls(gh.base() + QStringLiteral("/o/r"), gh.base() + QStringLiteral("/raw"));

        gh.routes[refs] = {200, advertisement({QStringLiteral("v5.6.4"), QStringLiteral("v5.6.5")})};
        UpdateCheckResult r = runCheck(checker);
        QCOMPARE(int(r.state), int(UpdateCheckResult::State::Current));
        QCOMPARE(r.currentVersion, QStringLiteral("5.6.5"));

        gh.routes[refs] = {200, advertisement({QStringLiteral("v5.6.5"), QStringLiteral("v5.6.6")})}; // no packages yet
        r = runCheck(checker);
        QCOMPARE(int(r.state), int(UpdateCheckResult::State::Pending));
        QCOMPARE(r.latestVersion, QStringLiteral("5.6.6"));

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
