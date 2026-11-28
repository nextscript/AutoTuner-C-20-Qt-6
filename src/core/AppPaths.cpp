#include "core/AppPaths.h"

#include <QCoreApplication>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QSaveFile>
#include <QStandardPaths>

#ifndef AUTOTUNER_RESOURCE_ROOT_DIR
#define AUTOTUNER_RESOURCE_ROOT_DIR ""
#endif

namespace autotuner {

QString pyHome()
{
#ifdef Q_OS_WIN
    QString home = qEnvironmentVariable("USERPROFILE");
    if (home.isEmpty()) {
        const QString drive = qEnvironmentVariable("HOMEDRIVE");
        const QString path = qEnvironmentVariable("HOMEPATH");
        if (!path.isEmpty())
            home = drive + path;
    }
#else
    QString home = qEnvironmentVariable("HOME");
#endif
    return home.isEmpty() ? QDir::homePath() : QDir::fromNativeSeparators(home);
}

QString expandUser(const QString &pathIn)
{
    QString path = pathIn;
    if (path == QStringLiteral("~") || path.startsWith(QStringLiteral("~/")) || path.startsWith(QStringLiteral("~\\")))
        path = pyHome() + path.mid(1);
    return path;
}

QString appDataDir(bool create)
{
    const QString override = qEnvironmentVariable("AUTOTUNER_DATA_DIR").trimmed();
    const QString base = override.isEmpty() ? pyHome() + QStringLiteral("/.autotuner")
                                            : expandUser(override);
    if (create)
        QDir().mkpath(base);
    return QDir::cleanPath(base);
}

QString resourceDir(const QString &relative)
{
    QStringList roots;
    const QString env = qEnvironmentVariable("AUTOTUNER_RESOURCE_DIR").trimmed();
    if (!env.isEmpty())
        roots << env;
    if (QCoreApplication::instance() != nullptr) {
        const QString exeDir = QCoreApplication::applicationDirPath();
        roots << exeDir << exeDir + QStringLiteral("/..") << exeDir + QStringLiteral("/../..")
              << exeDir + QStringLiteral("/../../..")
              << exeDir + QStringLiteral("/../Resources")         // macOS bundle
              << exeDir + QStringLiteral("/../share/autotuner"); // Linux: bin/ + share/autotuner/
    }
    roots << QStringLiteral(AUTOTUNER_RESOURCE_ROOT_DIR);
    for (const QString &root : roots) {
        if (root.isEmpty())
            continue;
        const QString candidate = QDir::cleanPath(root + QLatin1Char('/') + relative);
        if (QFileInfo(candidate).isDir())
            return candidate;
    }
    return QDir::cleanPath(QStringLiteral(AUTOTUNER_RESOURCE_ROOT_DIR "/") + relative);
}

bool writeFileAtomically(const QString &path, const QByteArray &data, bool backup, QString *error)
{
    const QFileInfo info(path);
    if (!QDir().mkpath(info.absolutePath())) {
        if (error)
            *error = QStringLiteral("cannot create directory %1").arg(info.absolutePath());
        return false;
    }
    if (backup && info.exists()) {
        const QString bak = path + QStringLiteral(".bak");
        QFile::remove(bak);
        if (!QFile::copy(path, bak)) {
            if (error)
                *error = QStringLiteral("cannot write backup %1").arg(bak);
            return false;
        }
    }
    QSaveFile file(path);
    if (!file.open(QIODevice::WriteOnly)) {
        if (error)
            *error = file.errorString();
        return false;
    }
    if (file.write(data) != data.size()) {
        if (error)
            *error = file.errorString();
        file.cancelWriting();
        return false;
    }
    if (!file.commit()) {
        if (error)
            *error = file.errorString();
        return false;
    }
    return true;
}

} // namespace autotuner
