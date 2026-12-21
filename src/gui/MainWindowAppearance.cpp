// MainWindow parts of the application settings dialog:
// _open_application_settings (live theme preview with rollback, Reload,
// Customise… via the theme editor, Open folder, About, profile export /
// import, persistence on OK), _apply_theme_definition, _show_about,
// _set_internal_debug_mode, and the Windows window extras
// (_finish_native_window_setup: explicit HWND icons and the Info / Settings
// entries in the title-bar system menu, handled in nativeEvent).

#include "gui/MainWindow.h"

#include "gui/AboutDialog.h"

#include "core/AppPaths.h"
#include "gui/GuiCommon.h"
#include "gui/SettingsDialog.h"
#include "gui/StartupManager.h"
#include "gui/ThemeEditorDialog.h"
#include "gui/ThemeUi.h"

#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QDir>
#include <QFileDialog>
#include <QFileInfo>
#include <QLineEdit>
#include <QListWidget>
#include <QLayout>
#include <QMessageBox>
#include <QPointer>
#include <QPushButton>
#include <QShowEvent>
#include <QSpinBox>
#include <QSplitter>
#include <QStatusBar>
#include <QTextEdit>
#include <QTimer>
#include <QTreeWidget>

#ifdef Q_OS_WIN
#include <qt_windows.h>
#endif

namespace autotuner::gui {

namespace {
[[maybe_unused]] constexpr unsigned kWinSettingsCommandId = 0x1FFE; // Windows system menu only
[[maybe_unused]] constexpr unsigned kWinAboutCommandId = 0x1FFD;
} // namespace

void MainWindow::showAbout(QWidget *parent)
{
    // Toolbar "ℹ About", Settings → "About AutoTuner" and the Windows system
    // menu all open the same themed window with the manual update check.
    AboutDialog dialog(parent ? parent : this);
    dialog.exec();
    if (dialog.readyPackage().isEmpty())
        return;
    // Install a verified update: quit through the normal path first (it may
    // ask about running servers and can be declined), then hand off.
    if (parent != nullptr && parent != this)
        if (auto *owner = qobject_cast<QDialog *>(parent))
            owner->reject();
    m_forceQuit = true;
    if (!close()) {
        m_forceQuit = false;
        return;
    }
    QString error;
    if (!dialog.installer()->launch(dialog.readyPackage(), dialog.readyKind(), &error)) {
        QMessageBox::warning(nullptr, QStringLiteral("Update not installed"), error);
        show();
        return;
    }
    QApplication::quit();
}

void MainWindow::applyThemeDefinition(const themes::ThemeDefinition &theme)
{
    auto *app = qobject_cast<QApplication *>(QCoreApplication::instance());
    if (!app)
        return;
    const QSize windowSize = size();
    QList<std::pair<QPointer<QSplitter>, QList<int>>> splitterSizes;
    for (QSplitter *s : m_splitters)
        splitterSizes.append({QPointer<QSplitter>(s), s->sizes()});
    m_theme->applyDefinition(app, theme, m_fontSize);
    m_configPreview->refreshTheme();
    applyMonoFont(m_logPanel);
    for (QWidget *view : {static_cast<QWidget *>(m_modelList), static_cast<QWidget *>(m_modelTree)})
        if (auto *area = qobject_cast<QAbstractScrollArea *>(view))
            area->viewport()->update();
    // 5.8.8 (upstream 5.8.5): restore at once after the pending polish and layout events, so the
    // splitters do not jump for one frame, and once more after the event loop has settled.
    auto restoreLayout = [this, windowSize, splitterSizes] {
        if (!isMaximized())
            resize(windowSize);
        QLayout *layout = centralWidget() ? centralWidget()->layout() : nullptr;
        for (int pass = 0; pass < 2; ++pass) {
            if (layout)
                layout->activate();
            for (const auto &[s, sz] : splitterSizes)
                if (s)
                    s->setSizes(sz);
        }
    };
    QCoreApplication::sendPostedEvents(nullptr, QEvent::PolishRequest);
    QCoreApplication::sendPostedEvents(nullptr, QEvent::LayoutRequest);
    restoreLayout();
    QTimer::singleShot(0, this, restoreLayout);
}

void MainWindow::setInternalDebugMode(bool enabled)
{
    m_debugMode = enabled;
    // Inherited by terminal launches, exactly like os.environ in Python.
    if (m_debugMode)
        qputenv("AUTOTUNER_DEBUG", "1");
    else
        qunsetenv("AUTOTUNER_DEBUG");
    if (m_logPanel)
        log(QStringLiteral("[Debug] AutoTuner internal logging %1.")
                .arg(m_debugMode ? QStringLiteral("enabled") : QStringLiteral("disabled")));
}

void MainWindow::openApplicationSettings()
{
    ApplicationSettingsDialog dialog(this);
    themes::ThemeCatalog &catalog = m_theme->catalog();
    const themes::ThemeDefinition original = m_theme->current();
    QComboBox *themeCombo = dialog.themeCombo;
    auto applySelected = [&] { applyThemeDefinition(catalog.get(themeCombo->currentData().toString())); };
    auto rollback = [&] { applyThemeDefinition(original); };
    auto knownTheme = [&](const QString &id) {
        for (const auto &t : catalog.available())
            if (t.qualifiedId() == id)
                return true;
        return false;
    };

    connect(themeCombo, &QComboBox::currentIndexChanged, &dialog, [&] { applySelected(); });
    connect(dialog.reloadThemesButton, &QPushButton::clicked, &dialog, [&] {
        catalog.reload();
        QString selected = themeCombo->currentData().toString();
        if (!knownTheme(selected))
            selected = themes::kSystemThemeId;
        dialog.populateThemes(selected);
        applySelected();
        if (!catalog.errors().isEmpty())
            QMessageBox::warning(&dialog, QStringLiteral("Theme files ignored"),
                                 catalog.errors().mid(0, 8).join(QLatin1Char('\n')));
    });
    connect(dialog.customizeThemeButton, &QPushButton::clicked, &dialog, [&] {
        const themes::ThemeDefinition theme = catalog.get(themeCombo->currentData().toString());
        ThemeEditorDialog editor(theme, &dialog,
                                 [this](const themes::ThemeDefinition &edited) { applyThemeDefinition(edited); });
        if (editor.exec() != QDialog::Accepted) {
            applySelected();
            return;
        }
        themes::ThemeDefinition saved = editor.theme();
        try {
            catalog.saveUserTheme(saved, themeReplaceId(theme, saved));
        } catch (const themes::ThemeLoadError &exc) {
            const QString msg = QString::fromStdString(exc.what());
            if (msg.contains(QLatin1String("exists")))
                QMessageBox::warning(&dialog, QStringLiteral("Theme exists"),
                                     QStringLiteral("Choose a different ID. Only the selected user theme can be overwritten."));
            else
                QMessageBox::warning(&dialog, QStringLiteral("Could not save theme"), msg);
            applySelected();
            return;
        }
        dialog.populateThemes(saved.qualifiedId());
        applySelected();
    });
    connect(dialog.openThemesButton, &QPushButton::clicked, &dialog, [&] {
        if (!QDir().mkpath(catalog.userDir())) {
            QMessageBox::warning(&dialog, QStringLiteral("Theme folder"),
                                 QStringLiteral("Could not create %1").arg(QDir::toNativeSeparators(catalog.userDir())));
            return;
        }
        openLocalFolder(catalog.userDir());
    });
    connect(dialog.aboutButton, &QPushButton::clicked, &dialog, [&] { showAbout(&dialog); });

    connect(dialog.exportProfilesButton, &QPushButton::clicked, &dialog, [&] {
        const QString defaultPath = QDir(appDataDir()).filePath(QStringLiteral("AutoTuner-performance-profiles.json"));
        const QString selected =
            QFileDialog::getSaveFileName(&dialog, QStringLiteral("Export performance profiles"),
                                         QDir::toNativeSeparators(defaultPath),
                                         QStringLiteral("AutoTuner profiles (*.json);;All files (*)"));
        if (selected.isEmpty())
            return;
        QString destination = selected;
        if (QFileInfo(destination).suffix().isEmpty())
            destination += QStringLiteral(".json");
        const auto result = settings::exportPerformanceProfiles(destination);
        if (result.ok) {
            QMessageBox::information(&dialog, QStringLiteral("Profiles exported"), result.message);
            log(QString::fromUtf8("[Profiles] %1 → %2").arg(result.message, QDir::toNativeSeparators(destination)));
        } else {
            QMessageBox::warning(&dialog, QStringLiteral("Profile export failed"), result.message);
        }
    });
    connect(dialog.importProfilesButton, &QPushButton::clicked, &dialog, [&] {
        const QString selected = QFileDialog::getOpenFileName(&dialog, QStringLiteral("Import performance profiles"),
                                                              QDir::toNativeSeparators(appDataDir()),
                                                              QStringLiteral("AutoTuner profiles (*.json);;All files (*)"));
        if (selected.isEmpty())
            return;
        QStringList available;
        for (const auto &entry : m_allEntries)
            available << entry.path;
        const auto result = settings::importPerformanceProfiles(selected, available);
        if (result.ok) {
            refreshConfigPreview();
            QMessageBox::information(&dialog, QStringLiteral("Profiles imported"), result.message);
            log(QString::fromUtf8("[Profiles] %1 ← %2").arg(result.message, QDir::toNativeSeparators(selected)));
        } else {
            QMessageBox::warning(&dialog, QStringLiteral("Profile import failed"), result.message);
        }
    });

    if (dialog.exec() != QDialog::Accepted) {
        rollback();
        return;
    }

    try {
        const bool autostartEnabled = dialog.autostartCheckbox->isChecked();
        if (autostartEnabled != dialog.autostartWasEnabled)
            startup::setAutostartEnabled(autostartEnabled);
    } catch (const startup::AutostartError &exc) {
        rollback();
        QMessageBox::critical(this, QStringLiteral("Autostart"), QString::fromUtf8(exc.what()));
        return;
    }

    const bool minimizeToTray = dialog.minimizeCheckbox->isChecked();
    settings::setMinimizeOnClose(minimizeToTray);
    if (dialog.startMinimizedExplicit || dialog.startMinimizedTouched)
        settings::setStartMinimizedAtLogin(dialog.startMinimizedCheckbox->isChecked());
    const bool debugEnabled = dialog.debugCheckbox->isChecked();
    settings::setDebugMode(debugEnabled);
    setInternalDebugMode(debugEnabled);

    const bool apiEnabled = dialog.controlApiCheckbox->isChecked();
    QString apiSaveError;
    bool apiConfigured = false;
    try {
        const std::optional<QString> storedToken =
            settings::controlApiTokenIsOverridden() ? std::nullopt : std::optional<QString>(dialog.controlApiToken->text());
        settings::setControlApiConfig(apiEnabled, dialog.controlApiPort->value(), storedToken);
        apiConfigured = configureControlApi();
    } catch (const std::exception &exc) { // SettingsValueError / SettingsIoError
        apiConfigured = false;
        apiSaveError = QString::fromUtf8(exc.what());
        log(QStringLiteral("[Control API] Could not save settings: %1").arg(apiSaveError));
    }
    if (!apiSaveError.isEmpty()) {
        QMessageBox::warning(this, QStringLiteral("External control API"),
                             QStringLiteral("The control API settings were not saved; the previous configuration is "
                                            "still active.\n\n%1")
                                 .arg(apiSaveError));
    } else if (apiEnabled && !apiConfigured) {
        QMessageBox::warning(this, QStringLiteral("External control API"),
                             QStringLiteral("The loopback control API could not start. Check whether the selected port "
                                            "is already in use; details are in the AutoTuner log."));
    }

    const QString selectedTheme = themeCombo->currentData().toString();
    if (knownTheme(selectedTheme)) {
        // The preview already shows it; apply() also records it as current.
        if (auto *app = qobject_cast<QApplication *>(QCoreApplication::instance()))
            m_theme->apply(app, selectedTheme, m_fontSize);
        applyThemeDefinition(catalog.get(selectedTheme));
        settings::setThemeId(selectedTheme);
    }
    if (!minimizeToTray)
        destroyTrayIcon();
    m_status->showMessage(apiSaveError.isEmpty() ? QStringLiteral("Settings saved")
                                                 : QStringLiteral("Settings saved; control API settings unchanged"),
                          3000);
}

// ---------------------------------------------------------------------------
// Native window extras (Windows)

void MainWindow::showEvent(QShowEvent *event)
{
    QMainWindow::showEvent(event);
    // A tray-only login start has no HWND until the first real show.
    if (!m_nativeWindowSetupDone)
        QTimer::singleShot(0, this, &MainWindow::finishNativeWindowSetup);
}

void MainWindow::finishNativeWindowSetup()
{
    if (m_nativeWindowSetupDone)
        return;
    m_nativeWindowSetupDone = true;
    setWindowsNativeWindowIcon();
    installWindowsSystemMenu();
}

void MainWindow::setWindowsNativeWindowIcon()
{
#ifdef Q_OS_WIN
    // _set_windows_native_window_icon: set the HWND's big and small icons
    // explicitly from AutoTuner.ico so the taskbar/Alt-Tab get the crisp
    // 32/16 px frames. If the asset is missing the icon embedded in the
    // executable (IDI_ICON1) is used instead.
    const QString ico = QDir(resourceDir(QStringLiteral("assets"))).filePath(QStringLiteral("AutoTuner.ico"));
    const bool haveFile = QFileInfo(ico).isFile();
    const std::wstring icoPath = QDir::toNativeSeparators(ico).toStdWString();
    auto hwnd = reinterpret_cast<HWND>(winId());
    for (const auto &[kind, px] : {std::pair{ICON_BIG, 32}, std::pair{ICON_SMALL, 16}}) {
        HANDLE handle = haveFile ? LoadImageW(nullptr, icoPath.c_str(), IMAGE_ICON, px, px, LR_LOADFROMFILE)
                                 : LoadImageW(GetModuleHandleW(nullptr), L"IDI_ICON1", IMAGE_ICON, px, px, 0);
        if (handle) {
            SendMessageW(hwnd, WM_SETICON, WPARAM(kind), reinterpret_cast<LPARAM>(handle));
            m_nativeIconHandles.append({quintptr(hwnd), quintptr(kind), quintptr(handle)});
        }
    }
#endif
}

void MainWindow::releaseWindowsNativeIcons()
{
#ifdef Q_OS_WIN
    for (const NativeIconHandle &h : std::as_const(m_nativeIconHandles)) {
        SendMessageW(reinterpret_cast<HWND>(h.hwnd), WM_SETICON, WPARAM(h.kind), 0);
        DestroyIcon(reinterpret_cast<HICON>(h.handle));
    }
#endif
    m_nativeIconHandles.clear();
}

void MainWindow::installWindowsSystemMenu()
{
#ifdef Q_OS_WIN
    // Add Info and Settings above Close in the title-bar system menu.
    auto hwnd = reinterpret_cast<HWND>(winId());
    HMENU menu = GetSystemMenu(hwnd, FALSE);
    if (!menu)
        return; // the toolbar Settings button remains available
    const int count = GetMenuItemCount(menu);
    // Standard order ends in: Maximize, separator, Close. Insert both entries
    // just before that separator.
    const UINT position = UINT(std::max(0, count - 2));
    InsertMenuW(menu, position, MF_BYPOSITION | MF_STRING, kWinSettingsCommandId, L"Settings…");
    InsertMenuW(menu, position, MF_BYPOSITION | MF_STRING, kWinAboutCommandId, L"About AutoTuner");
    DrawMenuBar(hwnd);
#endif
}

bool MainWindow::nativeEvent(const QByteArray &eventType, void *message, qintptr *result)
{
#ifdef Q_OS_WIN
    if (eventType == "windows_generic_MSG" && message) {
        const MSG *msg = static_cast<const MSG *>(message);
        if (msg->message == WM_SYSCOMMAND) {
            const auto command = static_cast<unsigned>(msg->wParam);
            if (command == kWinSettingsCommandId) {
                QTimer::singleShot(0, this, &MainWindow::openApplicationSettings);
                *result = 0;
                return true;
            }
            if (command == kWinAboutCommandId) {
                QTimer::singleShot(0, this, [this] { showAbout(); });
                *result = 0;
                return true;
            }
        }
    }
#endif
    return QMainWindow::nativeEvent(eventType, message, result);
}

} // namespace autotuner::gui
