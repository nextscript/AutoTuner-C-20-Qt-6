#include "gui/StartupManager.h"

#include "core/AppPaths.h"

#include <QCoreApplication>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QSaveFile>
#include <QSettings>
#include <QXmlStreamReader>

namespace autotuner::gui::startup {

namespace {

const QString kRunKey = QStringLiteral("HKEY_CURRENT_USER\\Software\\Microsoft\\Windows\\CurrentVersion\\Run");
const QString kMacLabel = QStringLiteral("com.dawasteh.autotuner");

[[maybe_unused]] QString linuxAutostartPath()
{
    const QString configHome = qEnvironmentVariable("XDG_CONFIG_HOME").trimmed();
    const QString base = configHome.isEmpty() ? pyHome() + QStringLiteral("/.config") : expandUser(configHome);
    return base + QStringLiteral("/autostart/") + kAppName + QStringLiteral(".desktop");
}

[[maybe_unused]] QString macAgentPath()
{
    return pyHome() + QStringLiteral("/Library/LaunchAgents/") + kMacLabel + QStringLiteral(".plist");
}

[[maybe_unused]] QString windowsRegisteredCommand()
{
    QSettings run(kRunKey, QSettings::NativeFormat);
    return run.value(kAppName).toString();
}

[[maybe_unused]] bool writeFile(const QString &path, const QByteArray &content)
{
    QDir().mkpath(QFileInfo(path).path());
    QSaveFile f(path);
    if (!f.open(QIODevice::WriteOnly))
        return false;
    f.write(content);
    return f.commit();
}

[[maybe_unused]] QString xmlEscape(QString s)
{
    s.replace(QLatin1Char('&'), QStringLiteral("&amp;"));
    s.replace(QLatin1Char('<'), QStringLiteral("&lt;"));
    s.replace(QLatin1Char('>'), QStringLiteral("&gt;"));
    return s;
}

// plistlib.dump(payload, sort_keys=True) for {Label, ProgramArguments, RunAtLoad}
[[maybe_unused]] QByteArray macPlist(const QStringList &arguments)
{
    QString out = QStringLiteral(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
        "<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n"
        "<plist version=\"1.0\">\n<dict>\n\t<key>Label</key>\n\t<string>%1</string>\n\t<key>ProgramArguments</key>\n"
        "\t<array>\n")
                      .arg(kMacLabel);
    for (const QString &a : arguments)
        out += QStringLiteral("\t\t<string>%1</string>\n").arg(xmlEscape(a));
    out += QStringLiteral("\t</array>\n\t<key>RunAtLoad</key>\n\t<true/>\n</dict>\n</plist>\n");
    return out.toUtf8();
}

[[maybe_unused]] QStringList macProgramArguments(const QString &path)
{
    QFile f(path);
    if (!f.open(QIODevice::ReadOnly))
        return {};
    QXmlStreamReader xml(&f);
    QStringList args;
    bool inArgs = false;
    QString lastKey;
    while (!xml.atEnd()) {
        xml.readNext();
        if (xml.isStartElement()) {
            if (xml.name() == QLatin1String("key")) {
                lastKey = xml.readElementText();
            } else if (xml.name() == QLatin1String("array") && lastKey == QLatin1String("ProgramArguments")) {
                inArgs = true;
            } else if (inArgs && xml.name() == QLatin1String("string")) {
                args << xml.readElementText();
            }
        } else if (xml.isEndElement() && xml.name() == QLatin1String("array")) {
            inArgs = false;
        }
    }
    return args;
}

[[maybe_unused]] void setWindows(bool enabled)
{
    QSettings run(kRunKey, QSettings::NativeFormat);
    if (enabled)
        run.setValue(kAppName, list2cmdline(registrationArguments()));
    else
        run.remove(kAppName);
    run.sync();
    if (run.status() != QSettings::NoError)
        throw AutostartError("registry write failed");
}

[[maybe_unused]] void setLinux(bool enabled)
{
    const QString path = linuxAutostartPath();
    if (!enabled) {
        QFile::remove(path);
        return;
    }
    const QString content = QStringLiteral("[Desktop Entry]\nType=Application\nVersion=1.0\nName=%1\n"
                                           "Comment=Start AutoTuner automatically after login\nExec=%2\nTerminal=false\n"
                                           "X-GNOME-Autostart-enabled=true\n")
                                .arg(kAppName, linuxExecLine(registrationArguments()));
    if (!writeFile(path, content.toUtf8()))
        throw AutostartError(("could not write " + path).toStdString());
}

[[maybe_unused]] void setMac(bool enabled)
{
    const QString path = macAgentPath();
    if (!enabled) {
        QFile::remove(path);
        return;
    }
    if (!writeFile(path, macPlist(registrationArguments())))
        throw AutostartError(("could not write " + path).toStdString());
}

} // namespace

QString platformName()
{
#if defined(Q_OS_WIN)
    return QStringLiteral("Windows");
#elif defined(Q_OS_LINUX)
    return QStringLiteral("Linux");
#elif defined(Q_OS_MACOS)
    return QStringLiteral("macOS");
#else
    return QStringLiteral("Unknown OS");
#endif
}

QStringList launchArguments()
{
    return {QDir::toNativeSeparators(QFileInfo(QCoreApplication::applicationFilePath()).canonicalFilePath())};
}

QStringList registrationArguments()
{
    return launchArguments() << kAutostartArgument;
}

bool isAutostartEnabled()
{
#if defined(Q_OS_WIN)
    QSettings run(kRunKey, QSettings::NativeFormat);
    return run.contains(kAppName);
#elif defined(Q_OS_LINUX)
    return QFileInfo(linuxAutostartPath()).isFile();
#elif defined(Q_OS_MACOS)
    return QFileInfo(macAgentPath()).isFile();
#else
    return false;
#endif
}

void setAutostartEnabled(bool enabled)
{
    try {
#if defined(Q_OS_WIN)
        setWindows(enabled);
#elif defined(Q_OS_LINUX)
        setLinux(enabled);
#elif defined(Q_OS_MACOS)
        setMac(enabled);
#else
        throw AutostartError(("Autostart is not supported on " + platformName()).toStdString());
#endif
    } catch (const AutostartError &exc) {
        throw AutostartError(QStringLiteral("Could not %1 autostart on %2: %3")
                                 .arg(enabled ? QStringLiteral("enable") : QStringLiteral("disable"), platformName(),
                                      QString::fromStdString(exc.what()))
                                 .toStdString());
    }
}

bool refreshAutostartRegistration()
{
    const QStringList legacy = launchArguments();
    try {
#if defined(Q_OS_WIN)
        if (windowsRegisteredCommand() == list2cmdline(legacy)) {
            setWindows(true);
            return true;
        }
#elif defined(Q_OS_LINUX)
        QFile f(linuxAutostartPath());
        if (f.open(QIODevice::ReadOnly)) {
            const QString text = QString::fromUtf8(f.readAll());
            if (text.contains(QStringLiteral("Exec=") + linuxExecLine(legacy) + QLatin1Char('\n'))) {
                setLinux(true);
                return true;
            }
        }
#elif defined(Q_OS_MACOS)
        if (QFileInfo(macAgentPath()).isFile() && macProgramArguments(macAgentPath()) == legacy) {
            setMac(true);
            return true;
        }
#endif
    } catch (const AutostartError &) {
        return false;
    }
    Q_UNUSED(legacy);
    return false;
}

QString list2cmdline(const QStringList &args)
{
    // CPython subprocess.list2cmdline (MS C runtime quoting rules).
    QStringList out;
    for (const QString &arg : args) {
        QString result;
        QString bs;
        const bool needQuote = arg.isEmpty() || arg.contains(QLatin1Char(' ')) || arg.contains(QLatin1Char('\t'));
        if (needQuote)
            result += QLatin1Char('"');
        for (const QChar c : arg) {
            if (c == QLatin1Char('\\')) {
                bs += c;
            } else if (c == QLatin1Char('"')) {
                result += QString(bs.size() * 2, QLatin1Char('\\'));
                bs.clear();
                result += QStringLiteral("\\\"");
            } else {
                if (!bs.isEmpty()) {
                    result += bs;
                    bs.clear();
                }
                result += c;
            }
        }
        if (!bs.isEmpty())
            result += bs;
        if (needQuote) {
            result += bs;
            result += QLatin1Char('"');
        }
        out << result;
    }
    return out.join(QLatin1Char(' '));
}

QString desktopExecQuote(const QString &value)
{
    QString escaped = value;
    escaped.replace(QLatin1Char('\\'), QStringLiteral("\\\\"));
    escaped.replace(QLatin1Char('"'), QStringLiteral("\\\""));
    escaped.replace(QLatin1Char('`'), QStringLiteral("\\`"));
    escaped.replace(QLatin1Char('$'), QStringLiteral("\\$"));
    escaped.replace(QLatin1Char('%'), QStringLiteral("%%"));
    return QLatin1Char('"') + escaped + QLatin1Char('"');
}

QString linuxExecLine(const QStringList &arguments)
{
    QStringList parts;
    for (const QString &a : arguments)
        parts << desktopExecQuote(a);
    return parts.join(QLatin1Char(' '));
}

} // namespace autotuner::gui::startup
