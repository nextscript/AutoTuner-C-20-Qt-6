#pragma once
// "About" window (toolbar "··· → ℹ About", Settings → About AutoTuner, the
// Windows system menu): name, version, project and upstream information,
// links, and a manual, asynchronous update check against this repository's
// releases (gui/UpdateChecker). "Install update" downloads the package of
// this installation, verifies it and closes the window with readyPackage()
// set; MainWindow then quits and gui/UpdateInstaller installs and restarts.
//
// Appearance comes entirely from the active AutoTuner theme: standard widgets,
// the theme's label roles ("muted", "section") and group boxes, palette link
// colours and style icons; no own stylesheet and no fixed colours. Theme,
// palette and font changes are applied while the window is open.

#include "gui/UpdateChecker.h"
#include "gui/UpdateInstaller.h"

#include <QDialog>

class QDialogButtonBox;
class QGroupBox;
class QLabel;
class QProgressBar;
class QPushButton;
class QTextBrowser;
class BenchmarkGuiTest;
class AboutDialogTest;

namespace autotuner::gui {

class AboutDialog : public QDialog {
    Q_OBJECT
    friend class ::BenchmarkGuiTest;
    friend class ::AboutDialogTest;

public:
    explicit AboutDialog(QWidget *parent = nullptr);

    UpdateChecker *checker() const { return m_checker; }
    UpdateInstaller *installer() const { return m_installer; }
    // idle | checking | current | update | downloading | ready | error
    QString state() const { return m_state; }

    void startCheck();
    void startInstall();
    // Verified package to install after the window closed (empty: none).
    QString readyPackage() const { return m_readyPackage; }
    QString readyKind() const { return m_last.installKind; }

protected:
    void changeEvent(QEvent *event) override;

private:
    void showResult(const UpdateCheckResult &result);
    void setState(const QString &state, const QString &title, const QString &detail);
    void refreshAppearance();

    UpdateChecker *m_checker = nullptr;
    UpdateInstaller *m_installer = nullptr;
    QString m_readyPackage;
    QString m_state;
    UpdateCheckResult m_last;

    QLabel *m_icon = nullptr;
    QLabel *m_title = nullptr;
    QLabel *m_version = nullptr;
    QLabel *m_description = nullptr;
    QGroupBox *m_updateBox = nullptr;
    QLabel *m_statusIcon = nullptr;
    QLabel *m_statusTitle = nullptr;
    QLabel *m_statusDetail = nullptr;
    QProgressBar *m_progress = nullptr;
    QPushButton *m_checkButton = nullptr;
    QPushButton *m_releaseButton = nullptr;
    QPushButton *m_installButton = nullptr;
    QLabel *m_notesHeading = nullptr;
    QTextBrowser *m_notes = nullptr;
    QLabel *m_projectText = nullptr;
    QPushButton *m_repoButton = nullptr;
    QPushButton *m_releasesButton = nullptr;
    QDialogButtonBox *m_buttons = nullptr;
};

} // namespace autotuner::gui
