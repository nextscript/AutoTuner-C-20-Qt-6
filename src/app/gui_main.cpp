// AutoTuner (GUI): native replacement for `python qt_launcher.py`.

#include "core/AppPaths.h"
#include "gui/LanguageUi.h"
#include "gui/MainWindow.h"
#include "gui/SingleInstance.h"
#include "gui/StartupManager.h"
#include "gui/TerminalProcess.h"
#include "gui/ThemeUi.h"
#include "profiles/ModelProfile.h"
#include "settings/AppSettings.h"

#include <QApplication>
#include <QCommandLineParser>
#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QIcon>
#include <QPointer>
#include <QTextStream>
#include <QTimer>

#include <csignal>
#include <cstdio>

#ifdef Q_OS_WIN
#include <windows.h>
#include <shobjidl.h>
#endif

using namespace autotuner;

namespace {

QPointer<gui::MainWindow> g_window;
volatile std::sig_atomic_t g_signalled = 0;

void onSignal(int)
{
    g_signalled = 1;
}

// The GUI is a WIN32 subsystem program: stdout/stderr go nowhere, so (like
// the frozen Python build) diagnostics are appended to autotuner_console.log.
FILE *g_consoleLog = nullptr;

void openConsoleLog()
{
    const QString dir = appDataDir();
    const QString path = QDir(dir).filePath(QStringLiteral("autotuner_console.log"));
    const QString prev = path + QStringLiteral(".1");
    if (QFileInfo::exists(path)) {
        QFile::remove(prev);
        QFile::rename(path, prev);
    }
#ifdef Q_OS_WIN
    if (_wfopen_s(&g_consoleLog, reinterpret_cast<const wchar_t *>(path.utf16()), L"a") != 0)
        g_consoleLog = nullptr;
#else
    g_consoleLog = std::fopen(QFile::encodeName(path).constData(), "a");
#endif
    if (g_consoleLog)
        std::fprintf(g_consoleLog, "\n=== AutoTuner v%s console log %s ===\n", AUTOTUNER_APP_VERSION,
                     QDateTime::currentDateTime().toString(Qt::ISODate).toUtf8().constData());
}

void say(const QString &line)
{
    FILE *out = g_consoleLog ? g_consoleLog : stdout;
    std::fprintf(out, "%s\n", line.toUtf8().constData());
    std::fflush(out);
}

QString defaultModelsPath()
{
    if (const auto saved = settings::getModelsPath())
        return *saved;
    const QString env = qEnvironmentVariable("AUTOTUNER_MODELS");
    if (!env.isEmpty()) {
        const QString p = expandUser(env);
        if (QFileInfo::exists(p))
            return p;
    }
    const QString scriptDir = QCoreApplication::applicationDirPath();
    for (const QString &c : {QDir(scriptDir).filePath(QStringLiteral("models")),
                             QDir(QFileInfo(scriptDir).path()).filePath(QStringLiteral("models"))})
        if (QFileInfo::exists(c))
            return QDir::toNativeSeparators(c);
    return QDir::toNativeSeparators(QDir(scriptDir).filePath(QStringLiteral("models")));
}

} // namespace

int main(int argc, char *argv[])
{
#ifdef Q_OS_WIN
    SetCurrentProcessExplicitAppUserModelID(L"DaWasteh.AutoTuner");
    const bool hasConsole = GetConsoleWindow() != nullptr;
#else
    const bool hasConsole = true;
#endif
    QApplication app(argc, argv);
    QApplication::setApplicationName(QStringLiteral("AutoTuner"));
    QApplication::setApplicationVersion(QStringLiteral(AUTOTUNER_APP_VERSION));
    if (!hasConsole)
        openConsoleLog();

    QCommandLineParser parser;
    parser.setApplicationDescription(QStringLiteral("AutoTuner Qt GUI launcher"));
    parser.addHelpOption();
    QCommandLineOption modelsOpt(QStringLiteral("models-path"), QStringLiteral("Models folder."), QStringLiteral("path"));
    QCommandLineOption settingsOpt(QStringLiteral("settings-path"), QStringLiteral("Profile (YAML) folder."),
                                   QStringLiteral("path"));
    QCommandLineOption smokeOpt(QStringLiteral("smoke-test"));
    smokeOpt.setFlags(QCommandLineOption::HiddenFromHelp);
    QCommandLineOption autostartOpt(gui::startup::kAutostartArgument.mid(2),
                                    QStringLiteral("launched by the login entry; honours 'Start minimized after login'"));
    parser.addOptions({modelsOpt, settingsOpt, smokeOpt, autostartOpt});
    parser.process(app);
    const QString modelsPath = parser.isSet(modelsOpt) ? parser.value(modelsOpt) : defaultModelsPath();
    const QString settingsPath = parser.isSet(settingsOpt) ? parser.value(settingsOpt) : resourceDir(QStringLiteral("settings"));
    const bool autostart = parser.isSet(autostartOpt);

    if (parser.isSet(smokeOpt)) {
        const auto loaded = profiles::loadProfiles(settingsPath).profiles;
        if (loaded.isEmpty()) {
            say(QStringLiteral("smoke test found no bundled profiles"));
            return 1;
        }
        if (!QFileInfo(resourceDir(QStringLiteral("assets/themes"))).isDir()) {
            say(QStringLiteral("smoke test found no bundled themes"));
            return 1;
        }
        const auto langs = QDir(resourceDir(QStringLiteral("assets/languages"))).entryList({QStringLiteral("*.json")}, QDir::Files);
        if (langs.size() < 8) {
            say(QStringLiteral("smoke test found incomplete bundled languages"));
            return 1;
        }
        say(QStringLiteral("AutoTuner v%1 smoke test OK (%2 profiles)").arg(QStringLiteral(AUTOTUNER_APP_VERSION)).arg(loaded.size()));
        return 0;
    }

    gui::SingleInstanceGuard guard(gui::instanceKey(appDataDir()));
    if (gui::multipleInstancesAllowed()) {
        say(QStringLiteral("[AutoTuner] %1 is set — single-instance guard disabled.").arg(gui::kAllowMultipleEnv));
    } else if (!guard.tryAcquire()) {
        if (autostart) {
            say(QStringLiteral("[AutoTuner] AutoTuner is already running; login start ignored."));
            return 0;
        }
        if (guard.notifyRunningInstance())
            say(QStringLiteral("[AutoTuner] AutoTuner is already running — its window was brought to the front "
                               "instead of starting a second instance."));
        else
            say(QStringLiteral("[AutoTuner] AutoTuner is already running but did not answer; not starting a second "
                               "instance."));
        return 0;
    }

    gui::ThemeManager theme(resourceDir(QStringLiteral("assets/themes")),
                            QDir(appDataDir()).filePath(QStringLiteral("autotuner_themes")));
    gui::ThemeManager::setInstance(&theme);
    const QString selectedTheme = settings::getThemeId();
    const QString appliedTheme = theme.apply(&app, selectedTheme, settings::getFontSize());
    if (selectedTheme != appliedTheme)
        settings::setThemeId(appliedTheme);
    for (const QString &w : theme.catalog().errors())
        say(QStringLiteral("[Warning] Theme ignored: %1").arg(w));
    const QString iconPath = QDir(resourceDir(QStringLiteral("assets"))).filePath(QStringLiteral("AutoTuner.png"));
    if (QFileInfo(iconPath).isFile()) {
        const QIcon icon(iconPath);
        if (!icon.isNull())
            QApplication::setWindowIcon(icon);
    }
    QFont baseFont = QApplication::font();
    baseFont.setPointSize(settings::getFontSize());
    QApplication::setFont(baseFont);

    gui::LanguageManager language(resourceDir(QStringLiteral("assets/languages")),
                                  QDir(appDataDir()).filePath(QStringLiteral("languages")));
    const QString selectedLanguage = language.select(settings::getLanguageId());
    if (selectedLanguage != settings::getLanguageId())
        settings::setLanguageId(selectedLanguage);
    language.install(&app);

    auto *window = new gui::MainWindow(modelsPath, settingsPath, &language, &theme);
    window->setAttribute(Qt::WA_DeleteOnClose, false);
    g_window = window;
    if (!QApplication::windowIcon().isNull())
        window->setWindowIcon(QApplication::windowIcon());
    if (gui::startup::refreshAutostartRegistration())
        window->log(QStringLiteral("[Autostart] Login entry updated with the --autostart marker."));
    // _show_initial_window: a login start may wait in the notification area.
    const bool minimized = autostart && settings::getStartMinimizedAtLogin();
    if (minimized && settings::getMinimizeOnClose() && window->startInNotificationArea()) {
        // tray start: window stays hidden
    } else if (minimized) {
        window->showMinimized();
    } else {
        window->show();
    }
    language.applyAll();
    QObject::connect(&guard, &gui::SingleInstanceGuard::activateRequested, window,
                     &gui::MainWindow::activateFromOtherInstance);
    QObject::connect(&app, &QApplication::aboutToQuit, &guard, &gui::SingleInstanceGuard::release);

    std::signal(SIGINT, onSignal);
    std::signal(SIGTERM, onSignal);
    QTimer signalTimer;
    QObject::connect(&signalTimer, &QTimer::timeout, [&] {
        if (!g_signalled || !g_window)
            return;
        g_signalled = 0;
        g_window->setControlClosing();
        g_window->stopControlApi();
        g_window->stopAllServers();
        g_window->requestQuit();
    });
    signalTimer.start(250);

    const int exitCode = QApplication::exec();
    guard.release();
    const auto still = gui::TerminalProcess::waitPendingStops(13000);
    if (!still.isEmpty())
        say(QStringLiteral("[AutoTuner] %1 server process(es) did not stop within the shutdown grace period.").arg(still.size()));
    delete window;
    language.uninstall();
    if (g_consoleLog)
        std::fclose(g_consoleLog);
    return exitCode;
}
