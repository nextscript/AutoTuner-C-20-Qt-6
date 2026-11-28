// Parity of the native support report (diagnostics/SupportReport) and the
// full metadata inventory (diagnostics/MetadataInventory) with the unmodified
// diagnostics.py / get_metadata.py (golden/support.json).
//
// Paths are placeholders in the golden file ({HOME}, {MODELS}, {FORK1},
// {FORK2}, {APP}, {TMP}, {TREE}, {SUPPORT}); this test substitutes its own
// values, so the expected texts never contain machine-specific paths.

#include "core/AppPaths.h"
#include "diagnostics/MetadataInventory.h"
#include "diagnostics/SupportReport.h"
#include "gguf/MetadataCache.h"
#include "gguf/ModelScanner.h"
#include "settings/AppSettings.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QRegularExpression>
#include <QTemporaryDir>
#include <QTest>

using namespace autotuner;
using namespace autotuner::diagnostics;

namespace {

const QString kFixtures = QStringLiteral(AUTOTUNER_TEST_FIXTURES);

const Json &golden()
{
    static Json data = [] {
        QFile f(kFixtures + QStringLiteral("/golden/support.json"));
        if (!f.open(QIODevice::ReadOnly))
            qFatal("missing support.json");
        const QByteArray b = f.readAll();
        return Json::parse(b.constData(), b.constData() + b.size());
    }();
    return data;
}

QString q(const Json &v)
{
    return QString::fromStdString(v.get<std::string>());
}

QByteArray firstDifference(const QString &got, const QString &want)
{
    qsizetype i = 0;
    while (i < got.size() && i < want.size() && got[i] == want[i])
        ++i;
    const qsizetype from = std::max<qsizetype>(0, i - 160);
    return QStringLiteral("at %1 (got %2, want %3 chars)\n  got : %4\n  want: %5")
        .arg(i)
        .arg(got.size())
        .arg(want.size())
        .arg(got.mid(from, 320), want.mid(from, 320))
        .toUtf8();
}

#define COMPARE_TEXT(got, want)                                                                                        \
    do {                                                                                                               \
        const QString g_ = (got), w_ = (want);                                                                         \
        if (g_ != w_)                                                                                                  \
            QFAIL(firstDifference(g_, w_).constData());                                                                \
    } while (false)

QString native(QString path)
{
    return QDir::toNativeSeparators(path.replace(QLatin1Char('\\'), QLatin1Char('/')));
}

// The generator's fill(): {K} -> value, {/K/} -> value with "/", {^K^} -> upper.
QString fill(QString text, const QList<std::pair<QString, QString>> &values)
{
    for (const auto &[key, value] : values) {
        const QString inner = key.mid(1, key.size() - 2);
        text.replace(key, value);
        text.replace(QStringLiteral("{/%1/}").arg(inner), QString(value).replace(QLatin1Char('\\'), QLatin1Char('/')));
        text.replace(QStringLiteral("{^%1^}").arg(inner), value.toUpper());
    }
    return text;
}

// Path templates use "\\" as the separator (recorded on Windows).
QString fillPath(const QString &templ, const QList<std::pair<QString, QString>> &values)
{
    return fill(native(templ), values);
}

hardware::SystemInfo systemOf(const Json &spec)
{
    hardware::SystemInfo s;
    s.osName = q(spec["os_name"]);
    s.cpuName = q(spec["cpu_name"]);
    s.cpuCoresPhysical = spec["cpu_cores_physical"].get<int>();
    s.cpuCoresLogical = spec["cpu_cores_logical"].get<int>();
    s.totalRamGb = spec["total_ram_gb"].get<double>();
    s.freeRamGb = spec["free_ram_gb"].get<double>();
    for (const auto &g : spec["gpus"])
        s.gpus << hardware::GpuInfo::fromJson(g);
    return s;
}

std::optional<hardware::SystemInfo> systemAt(int index)
{
    const Json &spec = golden()["systems"][size_t(index)]["system"];
    if (spec.is_null())
        return std::nullopt;
    return systemOf(spec);
}

SupportReportHeader maskedHeader()
{
    // The golden file masks these lines (see MASK in the generator).
    return {QStringLiteral("<GENERATED>"), QStringLiteral("<VERSION>"), QStringLiteral("<RUNTIME_LINE>"),
            QStringLiteral("<RUNTIME>"),   QStringLiteral("<PLATFORM>"), QStringLiteral("<MACHINE>")};
}

gguf::CacheStats goldenCache()
{
    const Json &c = golden()["cache"];
    return {c["entries"].get<int>(), c["hits"].get<int>(), c["misses"].get<int>(), c["workers"].get<int>()};
}

QByteArray bigLog()
{
    QByteArrayList parts;
    const int n = golden()["big_log_lines"].get<int>();
    for (int i = 0; i < n; ++i)
        parts << QStringLiteral("line %1 \u00e4\u00f6\u00fc\u20ac %2 token=abc%3")
                     .arg(i, 5, 10, QLatin1Char('0'))
                     .arg(QString(i % 37, QLatin1Char('x')))
                     .arg(i)
                     .toUtf8();
    return parts.join('\n') + '\n';
}

bool writeBytes(const QString &path, const QByteArray &bytes)
{
    QDir().mkpath(QFileInfo(path).path());
    QFile f(path);
    return f.open(QIODevice::WriteOnly) && f.write(bytes) == bytes.size();
}

} // namespace

class SupportParityTest : public QObject {
    Q_OBJECT

    QTemporaryDir m_tmp;
    QList<std::pair<QString, QString>> m_values;

private slots:
    void initTestCase()
    {
        qputenv("AUTOTUNER_METADATA_CACHE", "off");
        QVERIFY(m_tmp.isValid());
        qputenv("AUTOTUNER_DATA_DIR", QDir(m_tmp.path()).filePath(QStringLiteral("data")).toUtf8());
        const QString tmp = settings::pyResolve(m_tmp.path());
        m_values = {
            {QStringLiteral("{HOME}"), settings::pyResolve(pyHome())},
            {QStringLiteral("{MODELS}"), settings::pyResolve(kFixtures + QStringLiteral("/gguf"))},
            {QStringLiteral("{FORK1}"), settings::pyResolve(tmp + QStringLiteral("/forks/llama-b9999-vulkan"))},
            {QStringLiteral("{FORK2}"), settings::pyResolve(tmp + QStringLiteral("/forks/ik_llama-cuda"))},
            {QStringLiteral("{APP}"), supportAppRoot()},
            {QStringLiteral("{TMP}"), tmp},
        };
        QVERIFY(!supportAppRoot().isEmpty());
    }

    void renderValues()
    {
        for (const Json &c : golden()["render"])
            QCOMPARE(renderMetadataValue(c["value"]), q(c["text"]));
    }

    void systemLines()
    {
        int index = 0;
        for (const Json &c : golden()["systems"]) {
            QStringList want;
            for (const Json &line : c["lines"])
                want << q(line);
            QCOMPARE(formatSystemSupport(systemAt(index)), want);
            ++index;
        }
    }

    void tailText()
    {
        const QString path = QDir(m_tmp.path()).filePath(QStringLiteral("tail.bin"));
        for (const Json &c : golden()["tail"]) {
            QByteArray bytes;
            for (const Json &b : c["bytes"])
                bytes.append(char(b.get<int>()));
            QVERIFY(writeBytes(path, bytes));
            COMPARE_TEXT(supportTailText(path, c["max_bytes"].get<qint64>()), q(c["text"]));
        }
        QCOMPARE(supportTailText(std::nullopt), QString());
        QCOMPARE(supportTailText(QDir(m_tmp.path()).filePath(QStringLiteral("missing.log"))), QString());
    }

    void redaction()
    {
        int checked = 0;
        for (const Json &c : golden()["redact"]) {
#ifdef Q_OS_WIN
            const QString text = fill(q(c["template"]), m_values);
#else
            // Recorded on Windows: the templates join paths with "\\". With
            // POSIX paths the separators are compared normalised.
            const QString text = fill(native(q(c["template"])), m_values);
#endif
            QStringList roots;
            for (const Json &r : c["roots"])
                roots << fillPath(q(r), m_values);
#ifdef Q_OS_WIN
            const char *key = "nt";
#else
            const char *key = "posix";
#endif
            if (!c.contains(key))
                continue;
#ifdef Q_OS_WIN
            COMPARE_TEXT(redactSupportText(text, roots, supportAppRoot()), q(c[key]));
#else
            COMPARE_TEXT(redactSupportText(text, roots, supportAppRoot()).replace(QLatin1Char('\\'), QLatin1Char('/')),
                         q(c[key]).replace(QLatin1Char('\\'), QLatin1Char('/')));
#endif
            ++checked;
        }
        QVERIFY(checked >= 3);
    }

    void reports_data()
    {
        QTest::addColumn<int>("index");
        const Json &reports = golden()["reports"];
        for (int i = 0; i < int(reports.size()); ++i)
            QTest::newRow(reports[size_t(i)]["name"].get<std::string>().c_str()) << i;
    }

    void reports()
    {
        QFETCH(int, index);
        const Json &c = golden()["reports"][size_t(index)];
#ifndef Q_OS_WIN
        if (c["models"] == "all")
            QSKIP("the model order of the recorded scan follows Windows (case-insensitive) path sorting");
#endif
        const QString logs = QDir(m_tmp.path()).filePath(QStringLiteral("logs"));
        QVERIFY(writeBytes(logs + QStringLiteral("/autotuner.log"), fill(q(golden()["log_template"]), m_values).toUtf8()));
        QVERIFY(writeBytes(logs + QStringLiteral("/big.log"), bigLog()));

        SupportReportInputs in;
        if (c["models"] == "all")
            in.models = gguf::scanModels(kFixtures + QStringLiteral("/gguf"));
        in.system = systemAt(c["system"].get<int>());
        for (const Json &f : c["forks"])
            in.forks.append({q(f[0]), fillPath(q(f[1]), m_values)});
        if (!c["active_fork"].is_null())
            in.activeFork = fillPath(q(c["active_fork"]), m_values);
        for (const Json &r : c["model_roots"])
            in.modelRoots << fillPath(q(r), m_values);
        if (!c["log"].is_null())
            in.appLogPath = logs + QLatin1Char('/') + (c["log"] == "small" ? QStringLiteral("autotuner.log")
                                                       : c["log"] == "big" ? QStringLiteral("big.log")
                                                                           : QStringLiteral("missing.log"));
        in.debugEnabled = c["debug"].get<bool>();
        COMPARE_TEXT(formatSupportReport(in, maskedHeader(), goldenCache(), supportAppRoot()), q(c["text"]));
    }

    void liveHeader()
    {
        const SupportReportHeader h = currentSupportHeader();
        QVERIFY2(QRegularExpression(QStringLiteral(R"(^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\+00:00$)")).match(h.generatedUtc).hasMatch(),
                 qPrintable(h.generatedUtc));
        QCOMPARE(h.appVersion, QStringLiteral(AUTOTUNER_APP_VERSION));
        QVERIFY2(h.runtimeLine.startsWith(QStringLiteral("Qt: 6.")) && h.runtimeLine.contains(QStringLiteral("test_support")),
                 qPrintable(h.runtimeLine));
        QCOMPARE(h.runtimeKind, QStringLiteral("native binary"));
#ifdef Q_OS_WIN
        QVERIFY2(QRegularExpression(QStringLiteral(R"(^Windows-\d+(Server)?-\d+\.\d+\.\d+-SP0$)")).match(h.platform).hasMatch(),
                 qPrintable(h.platform));
        QVERIFY2(h.machine == QLatin1String("AMD64") || h.machine == QLatin1String("ARM64"), qPrintable(h.machine));
#endif
        // The live report uses the same layout with these header values.
        SupportReportInputs in;
        const QStringList lines = formatSupportReport(in).split(QLatin1Char('\n'));
        QCOMPARE(lines.value(2), QStringLiteral("Generated (UTC): ") + lines.value(2).mid(17));
        QCOMPARE(lines.value(3), QStringLiteral("AutoTuner: v" AUTOTUNER_APP_VERSION));
        QCOMPARE(lines.value(4), h.runtimeLine);
        QCOMPARE(lines.value(5), QStringLiteral("Runtime: native binary"));
        QCOMPARE(lines.value(6), QStringLiteral("Platform: ") + h.platform);
        QCOMPARE(lines.value(7), QStringLiteral("Machine: ") + h.machine);
    }

    void writeReport()
    {
        SupportReportInputs in;
        in.debugEnabled = true;
        const QString dir = QDir(m_tmp.path()).filePath(QStringLiteral("out/reports"));
        const QString path = writeSupportReport(in, dir);
        QVERIFY2(QRegularExpression(QStringLiteral(R"(AutoTuner-support-\d{8}-\d{6}-\d{6}\.txt$)")).match(path).hasMatch(),
                 qPrintable(path));
        QCOMPARE(settings::pyResolve(QFileInfo(path).absolutePath()), settings::pyResolve(dir));
        QFile f(path);
        QVERIFY(f.open(QIODevice::ReadOnly));
        const QByteArray bytes = f.readAll();
#ifdef Q_OS_WIN
        QVERIFY(bytes.contains("AutoTuner support report\r\n=====") && !bytes.contains("\n\n"));
#else
        QVERIFY(bytes.contains("AutoTuner support report\n=====") && !bytes.contains('\r'));
#endif
        QVERIFY(bytes.contains("Debug mode: on"));
#ifdef Q_OS_WIN
        const QByteArray eol("\r\n");
#else
        const QByteArray eol("\n");
#endif
        QVERIFY(bytes.endsWith("End of report" + eol));
        // Default folder: <app data>/reports.
        const QString def = writeSupportReport(in);
        QCOMPARE(settings::pyResolve(QFileInfo(def).absolutePath()), settings::pyResolve(appDataDir() + QStringLiteral("/reports")));
        // A file where the folder should be fails with an error, not a crash.
        const QString blocked = QDir(m_tmp.path()).filePath(QStringLiteral("blocked"));
        QVERIFY(writeBytes(blocked, "x"));
        QVERIFY_THROWS_EXCEPTION(SupportReportError, writeSupportReport(in, blocked + QStringLiteral("/reports")));
    }

    void inventories_data()
    {
        QTest::addColumn<int>("index");
        const Json &cases = golden()["inventory"];
        for (int i = 0; i < int(cases.size()); ++i)
            QTest::newRow(QByteArray::number(i).constData()) << i;
    }

    void inventories()
    {
        QFETCH(int, index);
        // The generator's temporary tree.
        const QString tree = QDir(m_tmp.path()).filePath(QStringLiteral("tree"));
        QDir(tree).removeRecursively();
        QDir().mkpath(tree + QStringLiteral("/a"));
        QVERIFY(QFile::copy(kFixtures + QStringLiteral("/gguf/plain/Llama-3-8B-Instruct-Q4_K_M.gguf"), tree + QStringLiteral("/a/Model.gguf")));
        QVERIFY(writeBytes(tree + QStringLiteral("/a/notes.txt"), "not a model"));
        QVERIFY(writeBytes(tree + QStringLiteral("/b/dir.gguf/inner.gguf"), "GGUF"));
        QDir().mkpath(tree + QStringLiteral("/.hidden"));
        QVERIFY(QFile::copy(kFixtures + QStringLiteral("/support/Edge-Model-Q4_K_M.gguf"), tree + QStringLiteral("/.hidden/z-edge.gguf")));

        const QList<std::pair<QString, QString>> values{
            {QStringLiteral("{MODELS}"), settings::pyResolve(kFixtures + QStringLiteral("/gguf"))},
            {QStringLiteral("{SUPPORT}"), settings::pyResolve(kFixtures + QStringLiteral("/support"))},
            {QStringLiteral("{TREE}"), settings::pyResolve(tree)},
            {QStringLiteral("{TMP}"), settings::pyResolve(m_tmp.path())},
        };
        const Json &c = golden()["inventory"][size_t(index)];
        QStringList roots, normalized;
        for (const Json &r : c["roots"]) {
            roots << fillPath(q(r), values);
            normalized << settings::pyResolve(roots.last());
        }
        const QStringList files = discoverGgufFiles(normalized);
        QStringList wantFiles;
        for (const Json &f : c["files"])
            wantFiles << fillPath(q(f), values);
        QCOMPARE(files, wantFiles);

        QString want = q(c["markdown"]);
#ifndef Q_OS_WIN
        // Relative labels use the platform separator.
        static const QRegularExpression label(QStringLiteral("^(\\*\\*Relative path:\\*\\* `)(.*)`$"),
                                              QRegularExpression::MultilineOption);
        QString fixed;
        qsizetype last = 0;
        for (auto it = label.globalMatch(want); it.hasNext();) {
            const auto m = it.next();
            fixed += want.mid(last, m.capturedStart() - last) + m.captured(1) + native(m.captured(2)) + QLatin1Char('`');
            last = m.capturedEnd();
        }
        want = fixed + want.mid(last);
#endif
        const QList<Json> metadata = gguf::MetadataCache::instance().readMany(files);
        COMPARE_TEXT(formatMetadataMarkdown(files, metadata, normalized), want);

        QList<Json> events;
        const QString output = QDir(m_tmp.path()).filePath(QStringLiteral("reports/inventory-%1.md").arg(index));
        const MetadataReportResult result = writeMetadataReport(roots, output, [&](int done, int total, const QString &name) {
            events.push_back(Json::array({done, total, name.toStdString()}));
        });
        QCOMPARE(result.count, int(files.size()));
        QCOMPARE(settings::pyResolve(result.path), settings::pyResolve(output)); // /var -> /private/var on macOS
        QCOMPARE(Json(events).dump(), c["events"].dump());
        QFile f(result.path);
        QVERIFY(f.open(QIODevice::ReadOnly));
        QCOMPARE(f.readAll(), pyTextModeBytes(want));
    }

    void inventoryWriteError()
    {
        const QString blocked = QDir(m_tmp.path()).filePath(QStringLiteral("inv-blocked"));
        QVERIFY(writeBytes(blocked, "x"));
        QVERIFY_THROWS_EXCEPTION(MetadataReportError,
                                 writeMetadataReport({kFixtures + QStringLiteral("/support")}, blocked + QStringLiteral("/x.md")));
    }
};

QTEST_GUILESS_MAIN(SupportParityTest)
#include "test_support.moc"
