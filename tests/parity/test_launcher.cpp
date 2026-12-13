// Transcript parity of the native `autotuner-cli` launcher against the unmodified
// auto_tuner.py (golden/launcher.json): identical argv, stdin, environment
// and SystemInfo; stdout, stderr and exit code are compared.
//
// For argparse errors the error line and the exit code are compared (the
// usage block above it is covered by the --help transcripts).

#include "core/PyCompat.h"
#include "ocr/OcrModels.h"

#include <QDir>
#include <QDirIterator>
#include <QFile>
#include <QFileInfo>
#include <QHostAddress>
#include <QProcess>
#include <QRegularExpression>
#include <QTcpServer>
#include <QTemporaryDir>
#include <QTest>

#include <memory>

#ifdef Q_OS_WIN
#include <qt_windows.h>
#include <shlobj.h>
#endif

// The goldens were recorded without administrator rights. Elevated on
// Windows (GitHub's hosted runners), a forced mlock is honoured, so the
// --force-mlock transcript legitimately differs there.
static bool runningElevated()
{
#ifdef Q_OS_WIN
    return IsUserAnAdmin() != FALSE;
#else
    return false;
#endif
}
using namespace autotuner;

namespace {

const Json &golden()
{
    static Json data = [] {
        QFile f(QStringLiteral(AUTOTUNER_TEST_FIXTURES "/golden/launcher.json"));
        if (!f.open(QIODevice::ReadOnly))
            qFatal("missing launcher.json");
        const QByteArray b = f.readAll();
        return Json::parse(b.constData(), b.constData() + b.size());
    }();
    return data;
}

QString q(const Json &v)
{
    return QString::fromStdString(v.get<std::string>());
}

// The dry-run command preview is wrapped at COLUMNS and contains the models
// path, so the fixtures are copied to a folder whose path has exactly the
// length of the recorded one. Older recordings lack "models_path"; they were
// made in C:\GithubRepo\Auto-Tuner\native-cpp\tests\fixtures\gguf.
QString recordedModelsPath()
{
    return QString::fromStdString(
        golden().value("models_path", std::string("C:\\GithubRepo\\Auto-Tuner\\native-cpp\\tests\\fixtures\\gguf")));
}

// The same for the profile folder ("Loaded N profile(s) from <path>" wraps
// at COLUMNS too). Older recordings: the Python checkout's settings folder.
QString recordedSettingsPath()
{
    return QString::fromStdString(golden().value("settings_path", std::string("C:\\GithubRepo\\Auto-Tuner\\settings")));
}

// Where the preview hard-wraps a path in the middle, the recording still holds
// the literal recorded path (split by '\n'); the <MODELS> replacement cannot
// see it. Substitute it character by character with a path of equal length,
// keeping the line breaks.
QString replaceWrapped(QString text, const QString &from, const QString &to)
{
    Q_ASSERT(from.size() == to.size());
    for (qsizetype start = 0; start < text.size(); ++start) {
        QList<qsizetype> positions;
        qsizetype i = start;
        for (qsizetype k = 0; k < from.size() && i < text.size(); ++i) {
            if (text[i] == QLatin1Char('\n') && k > 0)
                continue;
            if (text[i].toLower() != from[k].toLower())
                break;
            positions << i;
            ++k;
        }
        if (positions.size() != from.size())
            continue;
        for (qsizetype k = 0; k < positions.size(); ++k)
            text[positions[k]] = to[k];
        start = positions.last();
    }
    return text;
}

bool copyTree(const QString &from, const QString &to)
{
    if (!QDir().mkpath(to))
        return false;
    QDirIterator it(from, QDir::Files | QDir::Dirs | QDir::NoDotAndDotDot | QDir::Hidden, QDirIterator::Subdirectories);
    while (it.hasNext()) {
        const QString src = it.next();
        const QString dst = to + QLatin1Char('/') + QDir(from).relativeFilePath(src);
        const bool ok = it.fileInfo().isDir() ? QDir().mkpath(dst) : QFile::copy(src, dst);
        if (!ok)
            return false;
    }
    return true;
}

// The port has its own version; the transcripts show the Python version.
QString withOwnVersion(QString text)
{
    const QString recorded = QString::fromStdString(golden().value("app_version", std::string("5.6.4")));
    return text.replace(QStringLiteral("AutoTuner v") + recorded, QStringLiteral("AutoTuner v" AUTOTUNER_APP_VERSION));
}

QString lastLine(const QString &text)
{
    QStringList lines = text.split(QLatin1Char('\n'), Qt::SkipEmptyParts);
    return lines.isEmpty() ? QString() : lines.last();
}

} // namespace

class LauncherParityTest : public QObject {
    Q_OBJECT
    QTemporaryDir tmp_;
    std::unique_ptr<QTemporaryDir> stage_;
    QString models_;
    QString settings_;
    std::unique_ptr<QTemporaryDir> settingsStage_;
    QString repo_;

private slots:
    void initTestCase()
    {
#ifndef Q_OS_WIN
        QSKIP("launcher transcripts were recorded on Windows (paths, .exe rules)");
#endif
        QVERIFY(tmp_.isValid());
        for (const QString &base : {QDir::tempPath(), QStringLiteral(AUTOTUNER_TEST_BINARY_DIR)}) {
            auto dir = std::make_unique<QTemporaryDir>(QDir(base).filePath(QStringLiteral("mXXXXXX")));
            if (!dir->isValid())
                continue;
            const QString root = QDir::toNativeSeparators(QFileInfo(dir->path()).canonicalFilePath());
            const qsizetype pad = recordedModelsPath().size() - root.size() - 1;
            if (pad < 1)
                continue;
            models_ = root + QLatin1Char('\\') + QString(pad, QLatin1Char('g'));
            stage_ = std::move(dir);
            break;
        }
        QVERIFY2(stage_ != nullptr, "no staging folder short enough for the recorded models path length");
        // Profile folder: a copy of resources/settings with the recorded path length.
        for (const QString &base : {QDir::tempPath(), QStringLiteral(AUTOTUNER_TEST_BINARY_DIR)}) {
            auto dir = std::make_unique<QTemporaryDir>(QDir(base).filePath(QStringLiteral("sXXXXXX")));
            if (!dir->isValid())
                continue;
            const QString root = QDir::toNativeSeparators(QFileInfo(dir->path()).canonicalFilePath());
            const qsizetype pad = recordedSettingsPath().size() - root.size() - 1;
            if (pad < 1)
                continue;
            settings_ = root + QLatin1Char('\\') + QString(pad, QLatin1Char('s'));
            settingsStage_ = std::move(dir);
            break;
        }
        QVERIFY2(settingsStage_ != nullptr, "no staging folder short enough for the recorded settings path length");
        QVERIFY(copyTree(QStringLiteral(AUTOTUNER_RESOURCE_ROOT_DIR "/settings"), settings_));
        QVERIFY(copyTree(QStringLiteral(AUTOTUNER_TEST_FIXTURES "/gguf"), models_));
        repo_ = QDir::toNativeSeparators(QFileInfo(QStringLiteral(AUTOTUNER_RESOURCE_ROOT_DIR)).canonicalFilePath());
        const Json &systems = golden()["systems"];
        for (auto it = systems.begin(); it != systems.end(); ++it) {
            QFile f(tmp_.filePath(QStringLiteral("system-%1.json").arg(QString::fromStdString(it.key()))));
            QVERIFY(f.open(QIODevice::WriteOnly));
            f.write(QByteArray::fromStdString(it.value().dump()));
        }
    }

    void ocrModels()
    {
        for (const auto &c : golden()["ocr"]) {
            gguf::ModelEntry e;
            e.name = q(c["name"]);
            e.path = e.name + QStringLiteral(".gguf");
            e.group = QStringLiteral(".");
            e.sizeBytes = 1;
            e.metadata = c["md"];
            const auto family = ocr::ocrModelFamily(e);
            const Json fj = family ? Json(family->toStdString()) : Json(nullptr);
            QVERIFY2(fj == c["family"], (c.dump() + " got " + fj.dump()).c_str());
            QCOMPARE(ocr::isOcrModel(e), c["is_ocr"].get<bool>());
            const auto &p = ocr::ocrModelPreset(e);
            const Json &w = c["preset"];
            QCOMPARE(p.family, q(w["family"]));
            QCOMPARE(p.label, q(w["label"]));
            QCOMPARE(p.prompt, q(w["prompt"]));
            QCOMPARE(p.maxTokens, w["max_tokens"].get<int>());
            QCOMPARE(p.minLlamaBuild, w["min_llama_build"].get<int>());
            QCOMPARE(p.stripGrounding, w["strip_grounding"].get<bool>());
            QCOMPARE(p.notes, q(w["notes"]));
            QCOMPARE(ocr::ocrProjectorWarning(e), q(c["warning"]));
        }
    }

    void transcripts_data()
    {
        QTest::addColumn<int>("index");
        const Json &cases = golden()["cases"];
        for (int i = 0; i < int(cases.size()); ++i)
            QTest::newRow(cases[size_t(i)]["name"].get<std::string>().c_str()) << i;
    }

    void transcripts()
    {
        QFETCH(int, index);
        const Json &c = golden()["cases"][size_t(index)];
        const QString name = q(c["name"]);
        if (name == QLatin1String("dry-cpu") && runningElevated())
            QSKIP("recorded without administrator rights; an elevated process honours --force-mlock");
#ifndef AUTOTUNER_WITH_LOG_VIEWER
        if (name == QLatin1String("gui-start-fails"))
            QSKIP("built without the GUI: --gui has no log viewer to start");
#endif
        const QString dataDir = tmp_.filePath(QStringLiteral("data-") + name);
        QVERIFY(QDir().mkpath(dataDir));
        const QString sysFile = QDir::toNativeSeparators(
            tmp_.filePath(QStringLiteral("system-%1.json").arg(c.contains("system") ? q(c["system"]) : QStringLiteral("nv16"))));

        const QString ocrModels = QDir::toNativeSeparators(
            QFileInfo(QStringLiteral(AUTOTUNER_TEST_FIXTURES "/gguf-ocr")).canonicalFilePath());
        const QString ocrFix =
            QDir::toNativeSeparators(QFileInfo(QStringLiteral(AUTOTUNER_TEST_FIXTURES "/ocr")).canonicalFilePath());
        const QString fake = QDir::toNativeSeparators(QStringLiteral(AUTOTUNER_FAKE_SERVER));
        QString port;
        {
            QTcpServer probe;
            probe.listen(QHostAddress::LocalHost, 0);
            port = QString::number(probe.serverPort());
        }
        const auto fill = [&](QString s) {
            s.replace(QStringLiteral("<MODELS>"), models_);
            s.replace(QStringLiteral("<SETTINGS>"), settings_);
            s.replace(QStringLiteral("<OCRMODELS>"), ocrModels);
            s.replace(QStringLiteral("<OCRFIX>"), ocrFix);
            s.replace(QStringLiteral("<FAKE>"), fake);
            s.replace(QStringLiteral("<PORT>"), port);
            s.replace(QStringLiteral("<DATA>"), QDir::toNativeSeparators(dataDir));
            return s;
        };
        QStringList argv;
        for (const auto &a : c["argv"])
            argv << fill(q(a));
        QProcessEnvironment env = QProcessEnvironment::systemEnvironment();
        for (const char *k : {"LLAMA_SERVER", "LLAMA_CPP_DIR", "AUTOTUNER_MODELS", "NO_COLOR", "AUTOTUNER_DEBUG",
                              "AUTOTUNER_TEST_STDIN_TTY"})
            env.remove(QString::fromLatin1(k));
        env.insert(QStringLiteral("COLUMNS"), QString::number(c.value("columns", 100)));
        env.insert(QStringLiteral("AUTOTUNER_DATA_DIR"), QDir::toNativeSeparators(dataDir));
        env.insert(QStringLiteral("AUTOTUNER_METADATA_CACHE"), QStringLiteral("off"));
        env.insert(QStringLiteral("AUTOTUNER_SYSTEM_JSON"), sysFile);
        if (c.value("tty", false))
            env.insert(QStringLiteral("AUTOTUNER_TEST_STDIN_TTY"), QStringLiteral("1"));

        QProcess proc;
        proc.setProcessEnvironment(env);
        proc.setWorkingDirectory(repo_);
        proc.start(QStringLiteral(AUTOTUNER_LAUNCHER_EXE), argv);
        QVERIFY2(proc.waitForStarted(), "autotuner did not start");
        proc.write(fill(QString::fromStdString(c.value("stdin", std::string()))).toUtf8());
        proc.closeWriteChannel();
        QVERIFY(proc.waitForFinished(300000));

        auto norm = [&](const QByteArray &raw) {
            QString text = QString::fromUtf8(raw);
            text.replace(QStringLiteral("\r\n"), QStringLiteral("\n"));
            text.replace(ocrModels, QStringLiteral("<OCRMODELS>"), Qt::CaseInsensitive);
            text.replace(models_, QStringLiteral("<MODELS>"), Qt::CaseInsensitive);
            text.replace(settings_, QStringLiteral("<SETTINGS>"), Qt::CaseInsensitive);
            text.replace(ocrFix, QStringLiteral("<OCRFIX>"), Qt::CaseInsensitive);
            text.replace(fake, QStringLiteral("<FAKE>"), Qt::CaseInsensitive);
            text.replace(QDir::toNativeSeparators(dataDir), QStringLiteral("<DATA>"), Qt::CaseInsensitive);
            text.replace(sysFile, QStringLiteral("<SYS>"), Qt::CaseInsensitive);
            text.replace(repo_, QStringLiteral("<CWD>"), Qt::CaseInsensitive);
            if (name.startsWith(QLatin1String("ocr-job")))
                text.replace(port, QStringLiteral("<PORT>"));
            // The OS error text is localised (FormatMessage): compare a placeholder.
            static const QRegularExpression winError2(QStringLiteral(R"(\[WinError 2\][^\n]*)"));
            text.replace(winError2, QStringLiteral("<WINERROR2>"));
            static const QRegularExpression stamp(QStringLiteral(R"(AutoTuner-OCR-\d{8}-\d{6}(-\d+)?)"));
            text.replace(stamp, QStringLiteral("AutoTuner-OCR-<STAMP>"));
            return text;
        };
        const QString out = norm(proc.readAllStandardOutput());
        const QString err = norm(proc.readAllStandardError());
        const QString wantOut = withOwnVersion(replaceWrapped(replaceWrapped(q(c["out"]), recordedModelsPath(), models_),
                                                              recordedSettingsPath(), settings_));
        const QString wantErr = withOwnVersion(replaceWrapped(replaceWrapped(q(c["err"]), recordedModelsPath(), models_),
                                                              recordedSettingsPath(), settings_));
        const int wantCode = c["code"].get<int>();
        // Recording aid: AUTOTUNER_LAUNCHER_DUMP=<dir> writes every transcript in the form of the golden file
        // (placeholders, recorded paths where a path is hard-wrapped).
        if (const QString dump = qEnvironmentVariable("AUTOTUNER_LAUNCHER_DUMP"); !dump.isEmpty()) {
            QDir().mkpath(dump);
            for (const auto &[suffix, text] : {std::pair{QStringLiteral("out"), out}, std::pair{QStringLiteral("err"), err}}) {
                QFile f(QDir(dump).filePath(name + QLatin1Char('.') + suffix));
                if (f.open(QIODevice::WriteOnly))
                    f.write(replaceWrapped(replaceWrapped(text, models_, recordedModelsPath()), settings_,
                                           recordedSettingsPath())
                                .toUtf8());
            }
        }

        const bool argparseError = wantErr.contains(QStringLiteral("auto_tuner: error:"));
        QCOMPARE(proc.exitCode(), wantCode);
        if (argparseError) {
            QCOMPARE(lastLine(err), lastLine(wantErr));
            QCOMPARE(out, wantOut);
            return;
        }
        if (out != wantOut) {
            // Show the first differing line for diagnosis.
            const QStringList a = out.split(QLatin1Char('\n'));
            const QStringList b = wantOut.split(QLatin1Char('\n'));
            for (int i = 0; i < std::max(a.size(), b.size()); ++i) {
                const QString x = i < a.size() ? a[i] : QStringLiteral("<eof>");
                const QString y = i < b.size() ? b[i] : QStringLiteral("<eof>");
                if (x != y) {
                    qWarning().noquote() << "line" << i + 1 << "\n  got : " << x << "\n  want: " << y;
                    break;
                }
            }
        }
        QCOMPARE(out, wantOut);
        QCOMPARE(err, wantErr);
    }
};

QTEST_GUILESS_MAIN(LauncherParityTest)
#include "test_launcher.moc"
