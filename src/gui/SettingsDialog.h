#pragma once
// Port of qt_launcher._ApplicationSettingsDialog: appearance (theme
// selection, Reload, Customise…, Open folder, About), login start, start
// minimized, hide on close, debug mode, the loopback control API (enable,
// port, key copy/regenerate, Pi setup) and performance-profile export /
// import. The dialog only collects choices; MainWindow wires the buttons
// and persists everything on OK (MainWindow::openApplicationSettings).

#include <QDialog>

class QCheckBox;
class QComboBox;
class QLabel;
class QLineEdit;
class QPushButton;
class QSpinBox;

namespace autotuner::gui {

// qt_launcher._system_tray_supported
bool systemTraySupported();

class ApplicationSettingsDialog : public QDialog {
    Q_OBJECT
public:
    explicit ApplicationSettingsDialog(QWidget *parent);

    QSize sizeHint() const override;
    QSize minimumSizeHint() const override;

    QComboBox *themeCombo = nullptr;
    QPushButton *reloadThemesButton = nullptr;
    QPushButton *customizeThemeButton = nullptr;
    QPushButton *openThemesButton = nullptr;
    QPushButton *aboutButton = nullptr;
    QCheckBox *autostartCheckbox = nullptr;
    bool autostartWasEnabled = false;
    QCheckBox *startMinimizedCheckbox = nullptr;
    bool startMinimizedExplicit = false;
    bool startMinimizedTouched = false;
    QCheckBox *minimizeCheckbox = nullptr;
    QCheckBox *debugCheckbox = nullptr;
    QCheckBox *controlApiCheckbox = nullptr;
    QSpinBox *controlApiPort = nullptr;
    QLabel *controlApiEndpoint = nullptr;
    QLineEdit *controlApiToken = nullptr;
    QPushButton *controlApiCopyKeyButton = nullptr;
    QPushButton *controlApiRegenerateButton = nullptr;
    QPushButton *controlApiCopyPiButton = nullptr;
    QPushButton *exportProfilesButton = nullptr;
    QPushButton *importProfilesButton = nullptr;

    // Refill the theme selector from the catalogue and select `selected`.
    void populateThemes(const QString &selected);

private:
    void followHideOnClose(bool checked);
    void updateApiEndpoint();
    void copyApiKey();
    void regenerateApiKey();
    void copyPiSetup();
};

} // namespace autotuner::gui
