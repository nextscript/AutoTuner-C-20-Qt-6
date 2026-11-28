// Behaviour test of gui::ApplicationSettingsDialog (port of
// qt_launcher._ApplicationSettingsDialog): initial values from the settings
// file, "Start minimized" mirroring "Hide on close" until touched, the
// autostart dependency, endpoint label, key regeneration (and its lock when
// AUTOTUNER_CONTROL_API_KEY owns the key), theme list and the 800 px bound.
// The dialog is never shown and the clipboard is not touched.

#include "gui/LanguageUi.h"
#include "gui/MainWindow.h"
#include "gui/SettingsDialog.h"
#include "gui/ThemeUi.h"
#include "core/AppPaths.h"
#include "settings/AppSettings.h"

#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QDir>
#include <QLabel>
#include <QLineEdit>
#include <QPushButton>
#include <QSpinBox>
#include <QStatusBar>
#include <QTimer>
#include <QTemporaryDir>
#include <QSystemTrayIcon>
#include <QTest>

#include <cstdio>
#include <functional>
#include <cstdlib>
#include <exception>

using namespace autotuner;
using namespace autotuner::gui;

class SettingsDialogTest : public QObject {
    Q_OBJECT
    QTemporaryDir m_dir;

private slots:
    void initTestCase()
    {
        QVERIFY(m_dir.isValid());
        qputenv("AUTOTUNER_DATA_DIR", QDir::toNativeSeparators(m_dir.path()).toUtf8());
        for (const char *k : {"AUTOTUNER_CONTROL_API_ENABLED", "AUTOTUNER_CONTROL_API_PORT", "AUTOTUNER_CONTROL_API_KEY"})
            qunsetenv(k);
        settings::resetForTests();
    }

    void init() { settings::resetForTests(); }

    void initialValuesAndEndpoint()
    {
        settings::setControlApiConfig(true, 2345, QStringLiteral("k").repeated(43));
        settings::setDebugMode(true);
        ApplicationSettingsDialog d(nullptr);
        QCOMPARE(d.windowTitle(), QStringLiteral("Settings"));
        QVERIFY(d.controlApiCheckbox->isChecked());
        QCOMPARE(d.controlApiPort->value(), 2345);
        QCOMPARE(d.controlApiEndpoint->text(), QStringLiteral("http://127.0.0.1:2345/v1"));
        d.controlApiPort->setValue(4000);
        QCOMPARE(d.controlApiEndpoint->text(), QStringLiteral("http://127.0.0.1:4000/v1"));
        QCOMPARE(d.controlApiToken->text(), QStringLiteral("k").repeated(43));
        QCOMPARE(d.controlApiToken->echoMode(), QLineEdit::Password);
        QVERIFY(d.controlApiToken->isReadOnly());
        QVERIFY(d.debugCheckbox->isChecked());
        QVERIFY(d.sizeHint().width() <= 800);
        QVERIFY(d.minimumSizeHint().width() <= 800);
        settings::setDebugMode(false);
    }

    void regenerateKeyStaysInDialog()
    {
        settings::setControlApiConfig(false, 1233, QStringLiteral("a").repeated(43));
        ApplicationSettingsDialog d(nullptr);
        QVERIFY(d.controlApiRegenerateButton->isEnabled());
        d.controlApiRegenerateButton->click();
        const QString fresh = d.controlApiToken->text();
        QCOMPARE(fresh.size(), 43); // secrets.token_urlsafe(32)
        QVERIFY(fresh != QStringLiteral("a").repeated(43));
        // Not persisted until the caller saves on OK.
        QCOMPARE(settings::getControlApiToken(), QStringLiteral("a").repeated(43));
    }

    void missingTokenGetsDraft()
    {
        Json s = settings::loadSettings();
        s.erase("control_api_token");
        QVERIFY(settings::saveSettings(s));
        ApplicationSettingsDialog d(nullptr);
        QCOMPARE(d.controlApiToken->text().size(), 43);
    }

    void environmentKeyLocksRegenerate()
    {
        qputenv("AUTOTUNER_CONTROL_API_KEY", QByteArray(48, 'e'));
        {
            ApplicationSettingsDialog d(nullptr);
            QVERIFY(!d.controlApiRegenerateButton->isEnabled());
            QVERIFY(d.controlApiToken->toolTip().contains(QStringLiteral("AUTOTUNER_CONTROL_API_KEY currently overrides")));
        }
        qunsetenv("AUTOTUNER_CONTROL_API_KEY");
    }

    void startMinimizedFollowsHideOnCloseUntilTouched()
    {
        Json s = settings::loadSettings();
        s.erase("start_minimized_at_login");
        s["minimize_on_close"] = false;
        QVERIFY(settings::saveSettings(s));
        QVERIFY(!settings::startMinimizedAtLoginIsExplicit());
        ApplicationSettingsDialog d(nullptr);
        QVERIFY(!d.startMinimizedExplicit);
        if (!QSystemTrayIcon::isSystemTrayAvailable())
            QSKIP("no notification area (headless/offscreen): hide-on-close is disabled by design");
        QVERIFY(d.minimizeCheckbox->isEnabled()); // Windows/macOS always host a tray
        d.minimizeCheckbox->setChecked(true);
        QVERIFY(d.startMinimizedCheckbox->isChecked());
        d.minimizeCheckbox->setChecked(false);
        QVERIFY(!d.startMinimizedCheckbox->isChecked());
        // A direct click on the login option ends the mirroring.
        d.autostartCheckbox->setChecked(true);
        QVERIFY(d.startMinimizedCheckbox->isEnabled());
        d.startMinimizedCheckbox->click();
        QVERIFY(d.startMinimizedTouched);
        QVERIFY(d.startMinimizedCheckbox->isChecked());
        d.minimizeCheckbox->setChecked(true);
        d.minimizeCheckbox->setChecked(false);
        QVERIFY(d.startMinimizedCheckbox->isChecked());
        d.autostartCheckbox->setChecked(false);
        QVERIFY(!d.startMinimizedCheckbox->isEnabled());
    }

    void explicitStartMinimizedIsNotMirrored()
    {
        settings::setStartMinimizedAtLogin(false);
        ApplicationSettingsDialog d(nullptr);
        QVERIFY(d.startMinimizedExplicit);
        d.minimizeCheckbox->setChecked(!d.minimizeCheckbox->isChecked());
        d.minimizeCheckbox->setChecked(true);
        QVERIFY(!d.startMinimizedCheckbox->isChecked());
    }

    void themeListAndPopulate()
    {
        ThemeManager theme(resourceDir(QStringLiteral("assets/themes")),
                           QStringLiteral(AUTOTUNER_TEST_FIXTURES "/empty-user-themes"));
        ThemeManager::setInstance(&theme);
        ApplicationSettingsDialog d(nullptr);
        QVERIFY(d.themeCombo->count() >= 2);
        QCOMPARE(d.themeCombo->currentData().toString(), theme.currentId());
        const QString last = d.themeCombo->itemData(d.themeCombo->count() - 1).toString();
        d.populateThemes(last);
        QCOMPARE(d.themeCombo->currentData().toString(), last);
        d.populateThemes(QStringLiteral("user:does-not-exist"));
        QCOMPARE(d.themeCombo->currentIndex(), 0);
        QVERIFY(d.themeCombo->itemText(0).endsWith(QLatin1Char(')'))); // "Name (source)"
        ThemeManager::setInstance(nullptr);
    }

    // Integration with the real main window (no background jobs): Cancel
    // rolls the theme preview back and stores nothing, OK persists the
    // behaviour options. The modal dialog is driven programmatically.
    void mainWindowCancelAndOk()
    {
        ThemeManager theme(resourceDir(QStringLiteral("assets/themes")),
                           QStringLiteral(AUTOTUNER_TEST_FIXTURES "/empty-user-themes"));
        ThemeManager::setInstance(&theme);
        auto *app = qobject_cast<QApplication *>(QCoreApplication::instance());
        theme.apply(app, settings::getThemeId());
        LanguageManager language(resourceDir(QStringLiteral("assets/languages")),
                                 QStringLiteral(AUTOTUNER_TEST_FIXTURES "/empty-user-languages"));
        settings::setDebugMode(false);
        settings::setMinimizeOnClose(false);
        settings::setControlApiConfig(false, 1233, QStringLiteral("z").repeated(43));
        Json raw = settings::loadSettings();
        raw.erase("start_minimized_at_login");
        QVERIFY(settings::saveSettings(raw));
        const QString themeBefore = settings::getThemeId();
        MainWindow window(m_dir.path(), m_dir.path(), &language, &theme, false);
        QPushButton *settingsButton = nullptr;
        for (QPushButton *b : window.findChildren<QPushButton *>())
            if (b->text() == QString::fromUtf8("⚙ Settings"))
                settingsButton = b;
        QVERIFY(settingsButton);
        for (QPushButton *b : window.findChildren<QPushButton *>())
            QVERIFY2(!b->text().contains(QString::fromUtf8("Theme…")), "interim theme button still present");

        auto drive = [](std::function<void(ApplicationSettingsDialog *)> step) {
            auto *timer = new QTimer;
            timer->setInterval(10);
            QObject::connect(timer, &QTimer::timeout, timer, [timer, step] {
                if (auto *d = qobject_cast<ApplicationSettingsDialog *>(QApplication::activeModalWidget())) {
                    timer->stop();
                    timer->deleteLater();
                    step(d);
                }
            });
            timer->start();
        };

        QString previewed;
        drive([&](ApplicationSettingsDialog *d) {
            const int other = d->themeCombo->currentIndex() == 0 ? 1 : 0;
            d->themeCombo->setCurrentIndex(other); // live preview
            previewed = d->themeCombo->currentData().toString();
            d->debugCheckbox->setChecked(true);
            d->reject();
        });
        settingsButton->click();
        QVERIFY(!previewed.isEmpty());
        QCOMPARE(settings::getThemeId(), themeBefore);
        QVERIFY(!settings::getDebugMode());

        drive([](ApplicationSettingsDialog *d) {
            d->debugCheckbox->setChecked(true);
            d->minimizeCheckbox->setChecked(true);
            d->controlApiPort->setValue(3456);
            d->controlApiRegenerateButton->click();
            d->accept();
        });
        settingsButton->click();
        QVERIFY(settings::getDebugMode());
        QCOMPARE(qgetenv("AUTOTUNER_DEBUG"), QByteArray("1"));
        QVERIFY(settings::getMinimizeOnClose());
        QVERIFY(settings::getStartMinimizedAtLogin()); // mirrored, not explicit
        QVERIFY(!settings::startMinimizedAtLoginIsExplicit());
        QCOMPARE(settings::getControlApiPort(), 3456);
        QVERIFY(!settings::getControlApiEnabled());
        QCOMPARE(settings::getControlApiToken().size(), 43);
        QVERIFY(settings::getControlApiToken() != QStringLiteral("z").repeated(43));
        QCOMPARE(window.statusBar()->currentMessage(), QStringLiteral("Settings saved"));

        settings::setDebugMode(false);
        qunsetenv("AUTOTUNER_DEBUG");
        ThemeManager::setInstance(nullptr);
    }

    void profileButtonsPresent()
    {
        ApplicationSettingsDialog d(nullptr);
        QCOMPARE(d.exportProfilesButton->text(), QString::fromUtf8("Export profiles…"));
        QCOMPARE(d.importProfilesButton->text(), QString::fromUtf8("Import profiles…"));
        QCOMPARE(d.aboutButton->accessibleName(), QStringLiteral("About AutoTuner"));
    }
};

int main(int argc, char **argv)
{
    // Report an escaped exception as a test failure instead of letting
    // std::terminate raise the Windows crash dialog.
    std::set_terminate([] {
        try {
            if (auto e = std::current_exception())
                std::rethrow_exception(e);
        } catch (const std::exception &exc) {
            std::fprintf(stderr, "FATAL: uncaught exception: %s\n", exc.what());
        } catch (...) {
            std::fprintf(stderr, "FATAL: uncaught non-std exception\n");
        }
        std::fflush(stderr);
        std::_Exit(3);
    });
#ifndef Q_OS_WIN
    if (qEnvironmentVariableIsEmpty("QT_QPA_PLATFORM"))
        qputenv("QT_QPA_PLATFORM", "offscreen");
#endif
    QApplication app(argc, argv);
    SettingsDialogTest t;
    return QTest::qExec(&t, argc, argv);
}

#include "test_settings_dialog.moc"
