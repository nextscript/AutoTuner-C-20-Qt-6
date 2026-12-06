#include "gui/SettingsDialog.h"

#include "gui/GuiCommon.h"
#include "gui/StartupManager.h"
#include "gui/ThemeUi.h"
#include "gui/Widgets.h"
#include "settings/AppSettings.h"

#include <QApplication>
#include <QCheckBox>
#include <QClipboard>
#include <QComboBox>
#include <QDialogButtonBox>
#include <QGridLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QPushButton>
#include <QSizePolicy>
#include <QSpinBox>
#include <QSystemTrayIcon>
#include <QVBoxLayout>

#include <algorithm>

namespace autotuner::gui {

bool systemTraySupported()
{
#if defined(Q_OS_WIN) || defined(Q_OS_MACOS)
    // Windows and macOS always provide the native host; Qt may briefly
    // report false while Explorer/Finder restarts.
    return true;
#else
    return QSystemTrayIcon::isSystemTrayAvailable();
#endif
}

ApplicationSettingsDialog::ApplicationSettingsDialog(QWidget *parent) : QDialog(parent)
{
    setWindowTitle(QStringLiteral("Settings"));
    setModal(true);
    setMaximumWidth(800);

    auto *layout = new QVBoxLayout(this);
    auto *intro = new QLabel(QStringLiteral("Appearance and application behaviour for this installation. Startup and "
                                            "notification-area options are disabled by default."));
    intro->setWordWrap(true);
    intro->setMaximumWidth(760);
    layout->addWidget(intro);

    // ── Appearance
    auto *appearance = new QGroupBox(QStringLiteral("Appearance"));
    appearance->setMaximumWidth(760);
    auto *appearanceLayout = new QGridLayout(appearance);
    auto *themeLabel = new QLabel(QStringLiteral("Theme:"));
    themeCombo = new QComboBox;
    themeCombo->setMinimumWidth(160);
    themeCombo->setMaximumWidth(500);
    themeCombo->setSizeAdjustPolicy(QComboBox::AdjustToContents);
    themeCombo->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Fixed);
    themeCombo->setAccessibleName(QStringLiteral("Theme"));
    themeLabel->setBuddy(themeCombo);
    themeCombo->setToolTip(settingTooltip(
        QStringLiteral("Previews and selects the application's color and font theme."),
        QStringLiteral("Built-ins stay read-only; edited built-ins are saved as new '-user' themes, while selected user "
                       "themes can be updated in the per-installation theme folder.")));
    if (ThemeManager *manager = ThemeManager::instance())
        populateThemes(manager->currentId());
    reloadThemesButton = new QPushButton(QStringLiteral("Reload"));
    customizeThemeButton = new QPushButton(QString::fromUtf8("Customise…"));
    openThemesButton = new QPushButton(QStringLiteral("Open folder"));
    aboutButton = new QPushButton(QStringLiteral("About AutoTuner"));
    aboutButton->setAccessibleName(QStringLiteral("About AutoTuner"));
    aboutButton->setToolTip(settingTooltip(
        QStringLiteral("Shows the running AutoTuner version and GitHub project page."),
        QStringLiteral("The dialog is local and does not contact GitHub; use Update to check for newer source or release "
                       "versions.")));
    reloadThemesButton->setToolTip(settingTooltip(
        QStringLiteral("Reloads JSON files copied into the user theme folder."),
        QStringLiteral("Invalid files are ignored and listed in a warning; the selected valid theme is reapplied.")));
    customizeThemeButton->setToolTip(settingTooltip(
        QStringLiteral("Opens the selected theme in the safe color and font editor."),
        QStringLiteral("Built-ins are copied to a draft with '-user' appended to the ID and name; Save validates it. Saving "
                       "an existing user theme with the same ID atomically updates it.")));
    openThemesButton->setToolTip(settingTooltip(
        QStringLiteral("Opens the folder used for your own themes."),
        QStringLiteral("Files in this persistent folder survive source updates and compiled-binary swaps; click Reload "
                       "after copying a JSON file.")));
    appearanceLayout->addWidget(themeLabel, 0, 0);
    appearanceLayout->addWidget(themeCombo, 0, 1);
    appearanceLayout->addWidget(reloadThemesButton, 1, 0, 1, 2);
    appearanceLayout->addWidget(customizeThemeButton, 2, 0, 1, 2);
    appearanceLayout->addWidget(openThemesButton, 3, 0, 1, 2);
    appearanceLayout->addWidget(aboutButton, 4, 0, 1, 2);
    layout->addWidget(appearance);

    // ── Login start
    autostartCheckbox = new ToggleSwitch(QStringLiteral("Start after login"));
    autostartWasEnabled = startup::isAutostartEnabled();
    autostartCheckbox->setChecked(autostartWasEnabled);
    autostartCheckbox->setToolTip(settingTooltip(
        QStringLiteral("Opens AutoTuner automatically after you sign in, so it is ready without a manual launch."),
        QStringLiteral("This creates a per-user startup entry only; it does not install a service and needs no "
                       "administrator rights. Windows uses HKCU Run, Linux an XDG autostart file, and macOS a user "
                       "LaunchAgent. Turning the option off removes that entry.")));
    layout->addWidget(autostartCheckbox);

    startMinimizedCheckbox = new ToggleSwitch(QStringLiteral("Start minimized after login"));
    startMinimizedCheckbox->setChecked(settings::getStartMinimizedAtLogin());
    // Until the user saves an explicit choice, the option mirrors "Hide on
    // close" so both login options together start in the tray.
    startMinimizedExplicit = settings::startMinimizedAtLoginIsExplicit();
    connect(startMinimizedCheckbox, &QCheckBox::clicked, this, [this] { startMinimizedTouched = true; });
    startMinimizedCheckbox->setEnabled(autostartWasEnabled);
    connect(autostartCheckbox, &QCheckBox::toggled, startMinimizedCheckbox, &QCheckBox::setEnabled);
    startMinimizedCheckbox->setToolTip(settingTooltip(
        QStringLiteral("When AutoTuner starts because you signed in, it opens without a window: in the notification "
                       "area if Hide on close is on, otherwise minimized on the taskbar."),
        QStringLiteral("Applies only to the login entry, which passes --autostart; manual starts always show the window. "
                       "Until you save a choice here it follows Hide on close. Servers, the control API and background "
                       "scans start as usual; restore the window from the tray icon, the taskbar, or by launching "
                       "AutoTuner again.")));
    auto *startMinimizedRow = new QHBoxLayout;
    startMinimizedRow->setContentsMargins(24, 0, 0, 0);
    startMinimizedRow->addWidget(startMinimizedCheckbox);
    startMinimizedRow->addStretch(1);
    layout->addLayout(startMinimizedRow);

    // ── Hide on close
    minimizeCheckbox = new ToggleSwitch(QStringLiteral("Hide on close"));
    const bool trayAvailable = systemTraySupported();
    minimizeCheckbox->setChecked(settings::getMinimizeOnClose() && trayAvailable);
    minimizeCheckbox->setEnabled(trayAvailable);
    if (trayAvailable) {
        minimizeCheckbox->setToolTip(settingTooltip(
            QStringLiteral("The window disappears when you click X, but AutoTuner and its servers keep running in the "
                           "notification area."),
            QStringLiteral("The close event is redirected to QSystemTrayIcon.hide() instead of ending the process. "
                           "Restore the window from the tray icon; use its Quit action or AutoTuner's Quit button for a "
                           "full, graceful shutdown of managed servers.")));
    } else {
        minimizeCheckbox->setText(QStringLiteral("Hide on close (unavailable)"));
        minimizeCheckbox->setToolTip(settingTooltip(
            QStringLiteral("This option cannot be used because no notification area was detected on this desktop."),
            QStringLiteral("Qt reports that QSystemTrayIcon is unavailable, so hiding the window would leave no reliable "
                           "way to restore it. AutoTuner therefore disables the setting and keeps normal X-to-close "
                           "behaviour.")));
    }
    layout->addWidget(minimizeCheckbox);
    connect(minimizeCheckbox, &QCheckBox::toggled, this, &ApplicationSettingsDialog::followHideOnClose);

    // ── Debug mode
    debugCheckbox = new ToggleSwitch(QStringLiteral("Debug mode (verbose AutoTuner log)"));
    debugCheckbox->setChecked(settings::getDebugMode());
    debugCheckbox->setToolTip(settingTooltip(
        QStringLiteral("Records extra AutoTuner discovery and configuration details for support."),
        QStringLiteral("This affects AutoTuner's own debug categories and rotating application log only. It does not "
                       "enable llama-server --verbose, capture prompts or API payloads, or include credentials. A "
                       "restart is not required.")));
    layout->addWidget(debugCheckbox);

    // ── External control API
    auto *controlApi = new QGroupBox(QStringLiteral("External control API"));
    controlApi->setMaximumWidth(760);
    auto *apiLayout = new QGridLayout(controlApi);
    auto *apiHelp = new QLabel(QStringLiteral("Use this loopback API to list AutoTuner models, switch the active model "
                                              "with saved settings, and proxy OpenAI-compatible requests."));
    apiHelp->setWordWrap(true);
    apiLayout->addWidget(apiHelp, 0, 0, 1, 3);

    controlApiCheckbox = new ToggleSwitch(QStringLiteral("Enable local OpenAI-compatible control API"));
    controlApiCheckbox->setChecked(settings::getControlApiEnabled());
    controlApiCheckbox->setToolTip(settingTooltip(
        QStringLiteral("Lets trusted programs on this computer select and use your AutoTuner models through one stable "
                       "OpenAI-compatible address."),
        QStringLiteral("The gateway binds only to 127.0.0.1, requires a cryptographically random bearer token, "
                       "serializes model switches, reuses saved launch settings, and stops only the previous "
                       "API-managed model.")));
    apiLayout->addWidget(controlApiCheckbox, 1, 0, 1, 3);

    auto *apiPortLabel = new QLabel(QStringLiteral("Port:"));
    controlApiPort = new QSpinBox;
    controlApiPort->setRange(1024, 65535);
    controlApiPort->setValue(settings::getControlApiPort());
    controlApiPort->setToolTip(settingTooltip(
        QStringLiteral("Chooses the local port used by external clients."),
        QStringLiteral("The listener is always loopback-only. The default is 1233 so it does not collide with "
                       "llama-server's default base port 1234.")));
    apiPortLabel->setBuddy(controlApiPort);
    apiLayout->addWidget(apiPortLabel, 2, 0);
    apiLayout->addWidget(controlApiPort, 2, 1);

    controlApiEndpoint = new QLabel;
    controlApiEndpoint->setTextInteractionFlags(Qt::TextSelectableByMouse);
    apiLayout->addWidget(controlApiEndpoint, 2, 2);

    auto *apiKeyLabel = new QLabel(QStringLiteral("API key:"));
    QString initialToken = settings::getControlApiToken();
    if (initialToken.isEmpty())
        initialToken = settings::newControlApiToken();
    controlApiToken = new QLineEdit(initialToken);
    controlApiToken->setReadOnly(true);
    controlApiToken->setEchoMode(QLineEdit::Password);
    controlApiToken->setAccessibleName(QStringLiteral("API key"));
    controlApiToken->setToolTip(settingTooltip(
        QStringLiteral("The secret that authorised local clients must send as a bearer token."),
        QStringLiteral("It contains at least 256 bits of random material and is stored in the per-user settings file. "
                       "Regenerating it immediately invalidates old client configurations after you accept this "
                       "dialog.")));
    apiKeyLabel->setBuddy(controlApiToken);
    apiLayout->addWidget(apiKeyLabel, 3, 0);
    apiLayout->addWidget(controlApiToken, 3, 1, 1, 2);

    auto *apiButtons = new QHBoxLayout;
    controlApiCopyKeyButton = new QPushButton(QStringLiteral("Copy"));
    controlApiRegenerateButton = new QPushButton(QStringLiteral("Regenerate"));
    controlApiCopyPiButton = new QPushButton(QStringLiteral("Copy Pi setup"));
    controlApiCopyKeyButton->setToolTip(settingTooltip(
        QStringLiteral("Copies only the current API key to the clipboard."),
        QStringLiteral("The clipboard contains a credential until another application replaces it; paste it only into a "
                       "trusted local client.")));
    controlApiRegenerateButton->setToolTip(settingTooltip(
        QStringLiteral("Creates a new random API key in this dialog."),
        QStringLiteral("The old key remains active until OK is clicked. Environment-owned keys cannot be regenerated "
                       "here.")));
    controlApiCopyPiButton->setToolTip(settingTooltip(
        QStringLiteral("Copies the endpoint and key names used by AutoTuner's Pi extension."),
        QStringLiteral("The two newline-separated environment assignments are AUTOTUNER_API_URL and AUTOTUNER_API_KEY; "
                       "the copied key is a secret.")));
    connect(controlApiCopyKeyButton, &QPushButton::clicked, this, &ApplicationSettingsDialog::copyApiKey);
    connect(controlApiRegenerateButton, &QPushButton::clicked, this, &ApplicationSettingsDialog::regenerateApiKey);
    connect(controlApiCopyPiButton, &QPushButton::clicked, this, &ApplicationSettingsDialog::copyPiSetup);
    apiButtons->addWidget(controlApiCopyKeyButton);
    apiButtons->addWidget(controlApiRegenerateButton);
    apiButtons->addWidget(controlApiCopyPiButton);
    apiLayout->addLayout(apiButtons, 4, 0, 1, 3);
    if (settings::controlApiTokenIsOverridden()) {
        controlApiRegenerateButton->setEnabled(false);
        controlApiToken->setToolTip(controlApiToken->toolTip()
                                    + QStringLiteral("<br><br>AUTOTUNER_CONTROL_API_KEY currently overrides this value."));
    }
    connect(controlApiPort, &QSpinBox::valueChanged, this, &ApplicationSettingsDialog::updateApiEndpoint);
    updateApiEndpoint();
    layout->addWidget(controlApi);

    // ── Performance profiles
    auto *profiles = new QGroupBox(QStringLiteral("Performance profiles"));
    profiles->setMaximumWidth(760);
    auto *profileLayout = new QVBoxLayout(profiles);
    auto *profileHelp = new QLabel(QStringLiteral(
        "Export or import measured per-model/performance-mode profiles. The portable bundle matches moved models by "
        "GGUF filename and file size; appearance, paths, ports, and unrelated application settings are excluded."));
    profileHelp->setWordWrap(true);
    profileLayout->addWidget(profileHelp);
    auto *profileButtons = new QHBoxLayout;
    exportProfilesButton = new QPushButton(QString::fromUtf8("Export profiles…"));
    importProfilesButton = new QPushButton(QString::fromUtf8("Import profiles…"));
    exportProfilesButton->setToolTip(settingTooltip(
        QStringLiteral("Saves measured tuning profiles to a portable JSON backup."),
        QStringLiteral("Exports validated Expert snapshots and benchmark evidence for all four performance targets. "
                       "Atomic writing prevents partial bundles.")));
    importProfilesButton->setToolTip(settingTooltip(
        QStringLiteral("Restores performance profiles from an AutoTuner JSON backup."),
        QStringLiteral("Strictly validates the bundle schema, merges valid target profiles, and maps local GGUFs by "
                       "exact filename plus byte size.")));
    profileButtons->addWidget(exportProfilesButton);
    profileButtons->addWidget(importProfilesButton);
    profileLayout->addLayout(profileButtons);
    layout->addWidget(profiles);

    auto *buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
    connect(buttons, &QDialogButtonBox::accepted, this, &QDialog::accept);
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
    layout->addWidget(buttons);
}

void ApplicationSettingsDialog::populateThemes(const QString &selected)
{
    ThemeManager *manager = ThemeManager::instance();
    if (!manager)
        return;
    themeCombo->blockSignals(true);
    themeCombo->clear();
    int widest = 0;
    for (const auto &theme : manager->catalog().available()) {
        const QString text = QStringLiteral("%1 (%2)").arg(theme.name, theme.source);
        themeCombo->addItem(text, theme.qualifiedId());
        themeCombo->setItemData(themeCombo->count() - 1, text, Qt::ToolTipRole);
        widest = std::max(widest, themeCombo->fontMetrics().horizontalAdvance(text));
    }
    themeCombo->setMinimumWidth(std::min(500, std::max(160, widest + 48)));
    themeCombo->setCurrentIndex(std::max(0, themeCombo->findData(selected)));
    themeCombo->blockSignals(false);
}

void ApplicationSettingsDialog::followHideOnClose(bool checked)
{
    if (!(startMinimizedExplicit || startMinimizedTouched))
        startMinimizedCheckbox->setChecked(checked);
}

void ApplicationSettingsDialog::updateApiEndpoint()
{
    controlApiEndpoint->setText(QStringLiteral("http://127.0.0.1:%1/v1").arg(controlApiPort->value()));
}

void ApplicationSettingsDialog::copyApiKey()
{
    if (QClipboard *clipboard = QApplication::clipboard())
        clipboard->setText(controlApiToken->text());
}

void ApplicationSettingsDialog::regenerateApiKey()
{
    if (settings::controlApiTokenIsOverridden())
        return;
    controlApiToken->setText(settings::newControlApiToken());
}

void ApplicationSettingsDialog::copyPiSetup()
{
    if (QClipboard *clipboard = QApplication::clipboard())
        clipboard->setText(QStringLiteral("AUTOTUNER_API_URL=http://127.0.0.1:%1\nAUTOTUNER_API_KEY=%2")
                               .arg(controlApiPort->value())
                               .arg(controlApiToken->text()));
}

QSize ApplicationSettingsDialog::sizeHint() const
{
    // Keep the dialog bounded across platform font metrics.
    const QSize hint = QDialog::sizeHint();
    return {std::min(hint.width(), 800), hint.height()};
}

QSize ApplicationSettingsDialog::minimumSizeHint() const
{
    const QSize hint = QDialog::minimumSizeHint();
    return {std::min(hint.width(), 800), hint.height()};
}

} // namespace autotuner::gui
