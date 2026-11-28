// Port of qt_log_viewer.py (LogViewerWindow).

#include "gui/LogViewerWindow.h"

#include "core/AppPaths.h"
#include "llama/ServerProcess.h"

#include <QAction>
#include <QApplication>
#include <QCloseEvent>
#include <QDir>
#include <QFileInfo>
#include <QIcon>
#include <QMenu>
#include <QScrollBar>
#include <QSystemTrayIcon>
#include <QTextCursor>
#include <QTextEdit>
#include <QTimer>

namespace autotuner::gui {

namespace {

// Python's ServerProcess reads in text mode with universal newlines, so a
// lone "\r" (progress output) also ends a line; "\r\n" is already one line.
QString joinLines(const QStringList &lines)
{
    QString text;
    for (const QString &line : lines)
        for (const QString &part : line.split(QLatin1Char('\r')))
            text += part + QLatin1Char('\n');
    return text;
}

QIcon viewerIcon()
{
    // Python passes an empty QIcon() ("replace with real icon path if
    // available"), which leaves the tray icon invisible; use AutoTuner's.
    if (!QApplication::windowIcon().isNull())
        return QApplication::windowIcon();
    const QString ico = QDir(resourceDir(QStringLiteral("assets"))).filePath(QStringLiteral("AutoTuner.ico"));
    return QFileInfo(ico).isFile() ? QIcon(ico) : QIcon();
}

} // namespace

LogViewerWindow::LogViewerWindow(llama::ServerProcess &serverProcess, QWidget *parent)
    : QMainWindow(parent), m_server(serverProcess)
{
    setWindowTitle(QString::fromUtf8("AutoTuner — llama-server log"));
    resize(900, 600);
    setWindowIcon(viewerIcon());

    // ── Central log widget
    m_logEdit = new QTextEdit;
    m_logEdit->setReadOnly(true);
    m_logEdit->setLineWrapMode(QTextEdit::NoWrap);
    // A verbose server would otherwise grow the document without bound.
    m_logEdit->document()->setMaximumBlockCount(kMaxBlocks);
    setCentralWidget(m_logEdit);

    // ── System tray
    m_trayIcon = new QSystemTrayIcon(this);
    m_trayIcon->setIcon(windowIcon());
    m_trayMenu = new QMenu(this);
    m_stopAction = new QAction(QStringLiteral("Stop Server"), this);
    connect(m_stopAction, &QAction::triggered, this, &LogViewerWindow::stopServer);
    m_quitAction = new QAction(QStringLiteral("Quit"), this);
    connect(m_quitAction, &QAction::triggered, this, &LogViewerWindow::quit);
    m_trayMenu->addAction(m_stopAction);
    m_trayMenu->addSeparator();
    m_trayMenu->addAction(m_quitAction);
    m_trayIcon->setContextMenu(m_trayMenu);
    connect(m_trayIcon, &QSystemTrayIcon::activated, this, [this](QSystemTrayIcon::ActivationReason reason) {
        // Double-click on the tray icon → show/raise the window.
        if (reason == QSystemTrayIcon::DoubleClick) {
            show();
            raise();
            activateWindow();
        }
    });
    m_trayIcon->show();

    // ── Polling timer
    m_timer = new QTimer(this);
    connect(m_timer, &QTimer::timeout, this, &LogViewerWindow::pollLogs);
    m_timer->start(kPollMs);
}

void LogViewerWindow::pollLogs()
{
    // Append new log lines to the text widget and follow the tail.
    const QStringList lines = m_server.takeLogs();
    if (lines.isEmpty())
        return;
    QScrollBar *sb = m_logEdit->verticalScrollBar();
    const bool atBottom = sb == nullptr || sb->value() >= sb->maximum() - 4;
    QTextCursor cursor = m_logEdit->textCursor();
    cursor.movePosition(QTextCursor::End);
    // One plain-text insert per tick: append() would relayout per line and
    // auto-detect lines such as "<think>" as HTML.
    cursor.insertText(joinLines(lines));
    // Only follow the tail while the user has not scrolled up to read.
    if (atBottom && sb != nullptr)
        sb->setValue(sb->maximum());
}

void LogViewerWindow::stopServer()
{
    // Gracefully stop the server (the window stays open to read the log).
    m_timer->stop();
    m_server.stopAndWait();
    m_logEdit->append(QStringLiteral("\n[AutoTuner] Server stopped."));
}

void LogViewerWindow::quit()
{
    // Stop the server and exit the application.
    stopServer();
    QApplication::quit();
}

void LogViewerWindow::closeEvent(QCloseEvent *event)
{
    // Window X button → stop the server and quit cleanly.
    stopServer();
    event->accept();
    QApplication::quit();
}

int runLogViewer(llama::ServerProcess &serverProcess)
{
    LogViewerWindow window(serverProcess);
    window.show();
    return QApplication::exec();
}

} // namespace autotuner::gui
