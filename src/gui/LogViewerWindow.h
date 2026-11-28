#pragma once
// Port of qt_log_viewer.py: LogViewerWindow streams a running llama-server's
// merged stdout/stderr into a read-only text view (autotuner-cli --gui).
// A notification-area icon offers "Stop Server" and "Quit".

#include <QMainWindow>

class LogViewerTest;
class QAction;
class QMenu;
class QSystemTrayIcon;
class QTextEdit;
class QTimer;

namespace autotuner::llama {
class ServerProcess;
}

namespace autotuner::gui {

class LogViewerWindow : public QMainWindow {
    Q_OBJECT
    friend class ::LogViewerTest; // tests/unit/test_log_viewer.cpp

public:
    explicit LogViewerWindow(llama::ServerProcess &serverProcess, QWidget *parent = nullptr);

    static constexpr int kMaxBlocks = 20000;
    static constexpr int kPollMs = 200;

protected:
    void closeEvent(QCloseEvent *event) override;

private:
    void pollLogs();
    void stopServer();
    void quit();

    llama::ServerProcess &m_server;
    QTextEdit *m_logEdit = nullptr;
    QSystemTrayIcon *m_trayIcon = nullptr;
    QMenu *m_trayMenu = nullptr;
    QAction *m_stopAction = nullptr;
    QAction *m_quitAction = nullptr;
    QTimer *m_timer = nullptr;
};

// autotuner-cli --gui: show the window for a started server and run the event
// loop (Python: app.exec()). Requires a QApplication.
int runLogViewer(llama::ServerProcess &serverProcess);

} // namespace autotuner::gui
