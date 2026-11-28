// qt_log_viewer.LogViewerWindow port (gui/LogViewerWindow): window setup,
// streaming of a real child's merged output (fake_llama_server), tail
// following, "Stop Server" / "Quit" / close, and the --gui argv detection of
// autotuner-cli.

#include "gui/LogViewerWindow.h"
#include "launcher/AutoTunerApp.h"
#include "llama/ServerProcess.h"

#include <QAction>
#include <QApplication>
#include <QCloseEvent>
#include <QElapsedTimer>
#include <QMenu>
#include <QScrollBar>
#include <QSystemTrayIcon>
#include <QTcpServer>
#include <QTest>
#include <QTextEdit>
#include <QTimer>

using namespace autotuner;

namespace {

int freePort()
{
    QTcpServer s;
    s.listen(QHostAddress::LocalHost, 0);
    return s.serverPort();
}

QStringList fakeCommand()
{
    return {QStringLiteral(AUTOTUNER_FAKE_SERVER), QStringLiteral("--port"), QString::number(freePort())};
}

} // namespace

class LogViewerTest : public QObject {
    Q_OBJECT

private slots:
    void guiArgvDetection()
    {
        using launcher::guiRequested;
        QVERIFY(guiRequested({QStringLiteral("--model"), QStringLiteral("x"), QStringLiteral("--gui")}));
        QVERIFY(guiRequested({QStringLiteral("--gu")}));
        QVERIFY(guiRequested({QStringLiteral("--gui=1")})); // argparse then reports the error
        QVERIFY(!guiRequested({QStringLiteral("--g")}));     // ambiguous with --gpu
        QVERIFY(!guiRequested({QStringLiteral("--gpu"), QStringLiteral("0")}));
        QVERIFY(!guiRequested({QStringLiteral("--"), QStringLiteral("--gui")})); // passthrough to llama-server
        QVERIFY(!guiRequested({}));
    }

    void windowSetup()
    {
        llama::ServerProcess srv(fakeCommand());
        gui::LogViewerWindow w(srv);
        QCOMPARE(w.windowTitle(), QString::fromUtf8("AutoTuner — llama-server log"));
        QCOMPARE(w.size(), QSize(900, 600));
        QVERIFY(w.m_logEdit->isReadOnly());
        QCOMPARE(w.m_logEdit->lineWrapMode(), QTextEdit::NoWrap);
        QCOMPARE(w.m_logEdit->document()->maximumBlockCount(), 20000);
        QCOMPARE(w.m_timer->interval(), 200);
        QVERIFY(w.m_timer->isActive());
        QCOMPARE(w.m_trayIcon->contextMenu(), w.m_trayMenu);
        const QList<QAction *> actions = w.m_trayMenu->actions();
        QCOMPARE(actions.size(), 3);
        QCOMPARE(actions[0]->text(), QStringLiteral("Stop Server"));
        QVERIFY(actions[1]->isSeparator());
        QCOMPARE(actions[2]->text(), QStringLiteral("Quit"));
    }

    void streamsAndStops()
    {
        // Lone "\r" ends a line (universal newlines), "\r\n" is one break,
        // HTML-looking text stays plain, UTF-8 is decoded.
        qputenv("FAKE_LOG_TEXT", QByteArray("<think>not html</think>\nprogress 1\rprogress 2\r\nGr\xc3\xbc\xc3\x9f" "e\n"));
        llama::ServerProcess srv(fakeCommand());
        QVERIFY(srv.start());
        qunsetenv("FAKE_LOG_TEXT");
        gui::LogViewerWindow w(srv);
        w.show();
        QTRY_VERIFY_WITH_TIMEOUT(w.m_logEdit->toPlainText().contains(QString::fromUtf8("Grüße")), 10000);
        const QString text = w.m_logEdit->toPlainText();
        QVERIFY2(text.startsWith(QStringLiteral("fake llama-server: loading model\n<think>not html</think>\nprogress 1\n"
                                                "progress 2\n")),
                 qPrintable(text));
        QVERIFY(w.m_logEdit->toHtml().contains(QStringLiteral("&lt;think&gt;")));

        // "Stop Server": graceful stop, the window stays open with the notice.
        w.m_stopAction->trigger();
        QVERIFY(!srv.isRunning());
        QVERIFY(!w.m_timer->isActive());
        QVERIFY(w.isVisible());
        QVERIFY(w.m_logEdit->toPlainText().endsWith(QStringLiteral("\n\n[AutoTuner] Server stopped.")));
    }

    void followsTailOnlyAtBottom()
    {
        QByteArray many;
        for (int i = 0; i < 400; ++i)
            many += "line " + QByteArray::number(i) + "\n";
        qputenv("FAKE_LOG_TEXT", many);
        llama::ServerProcess srv(fakeCommand());
        QVERIFY(srv.start());
        qunsetenv("FAKE_LOG_TEXT");
        gui::LogViewerWindow w(srv);
        w.show();
        QTRY_VERIFY_WITH_TIMEOUT(w.m_logEdit->toPlainText().contains(QStringLiteral("line 399")), 10000);
        QScrollBar *sb = w.m_logEdit->verticalScrollBar();
        QTRY_COMPARE(sb->value(), sb->maximum());
        QVERIFY(sb->maximum() > 0);
        srv.stopAndWait();
    }

    // End to end like autotuner-cli --gui: runLogViewer() shows the window and
    // runs QApplication::exec(); the title-bar close stops the server and
    // quits the event loop with exit code 0.
    void runLogViewerCloseQuits()
    {
        llama::ServerProcess srv(fakeCommand());
        QVERIFY(srv.start());
        QVERIFY(srv.isRunning());
        QString lastText;
        QTimer::singleShot(500, qApp, [&] {
            for (QWidget *w : QApplication::topLevelWidgets())
                if (auto *viewer = qobject_cast<gui::LogViewerWindow *>(w)) {
                    QTRY_VERIFY_WITH_TIMEOUT(viewer->m_logEdit->toPlainText().contains(QStringLiteral("loading model")), 10000);
                    viewer->close();
                    lastText = viewer->m_logEdit->toPlainText();
                }
        });
        QTimer::singleShot(20000, qApp, [] { QApplication::exit(99); }); // safety net only
        QElapsedTimer clock;
        clock.start();
        const int code = gui::runLogViewer(srv);
        QCOMPARE(code, 0);
        QVERIFY(clock.elapsed() < 19000);
        QVERIFY(!srv.isRunning());
        QVERIFY2(lastText.endsWith(QStringLiteral("\n\n[AutoTuner] Server stopped.")), qPrintable(lastText));
    }
};

QTEST_MAIN(LogViewerTest)
#include "test_log_viewer.moc"
