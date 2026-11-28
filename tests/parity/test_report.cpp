// Parity of the native HTML performance report (report/PerformanceReport)
// with the unmodified performance_report.py (golden/report.json), plus the
// record filter of the performance analysis dialog.
//
// The Python report prints its own version (autotuner_version.py); the port
// has its own version line, so "AutoTuner v<python>" is mapped to ours.

#include "report/PerformanceReport.h"

#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QRegularExpression>
#include <QTemporaryDir>
#include <QTest>

using namespace autotuner;

namespace {

const Json &golden()
{
    static Json data = [] {
        QFile f(QStringLiteral(AUTOTUNER_TEST_FIXTURES "/golden/report.json"));
        if (!f.open(QIODevice::ReadOnly))
            qFatal("missing report.json");
        const QByteArray b = f.readAll();
        return Json::parse(b.constData(), b.constData() + b.size());
    }();
    return data;
}

QString q(const Json &v)
{
    return QString::fromStdString(v.get<std::string>());
}

QString withOwnVersion(QString html)
{
    const QString recorded = QStringLiteral("AutoTuner v") + q(golden()["app_version"]);
    return html.replace(recorded, QStringLiteral("AutoTuner v" AUTOTUNER_APP_VERSION));
}

QDateTime parseIso(const Json &v)
{
    // Python keeps microseconds and isoformat(timespec="seconds") truncates;
    // Qt would round .999999 up to the next second, so cut to milliseconds.
    QString text = q(v);
    text.replace(QRegularExpression(QStringLiteral(R"((\.\d{3})\d+)")), QStringLiteral("\\1"));
    const QDateTime dt = QDateTime::fromString(text, Qt::ISODateWithMs);
    Q_ASSERT(dt.isValid());
    return dt;
}

// First differing position with some context, for readable failures.
QByteArray firstDifference(const QString &got, const QString &want)
{
    qsizetype i = 0;
    while (i < got.size() && i < want.size() && got[i] == want[i])
        ++i;
    const qsizetype from = std::max<qsizetype>(0, i - 120);
    return QStringLiteral("at %1 (got %2, want %3 chars)\n  got : %4\n  want: %5")
        .arg(i)
        .arg(got.size())
        .arg(want.size())
        .arg(got.mid(from, 240), want.mid(from, 240))
        .toUtf8();
}

} // namespace

class ReportParityTest : public QObject {
    Q_OBJECT

private slots:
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
        QString error;
        const auto html = report::buildPerformanceReportHtml(c["records"], parseIso(golden()["generated_at"]),
                                                             c["public"].get<bool>(), &error);
        if (c.contains("error")) {
            QVERIFY(!html.has_value());
            QCOMPARE(error, q(c["error"]));
            return;
        }
        QVERIFY2(html.has_value(), error.toUtf8().constData());
        const QString want = withOwnVersion(q(c["html"]));
        QVERIFY2(*html == want, firstDifference(*html, want).constData());
        if (c["public"].get<bool>())
            QVERIFY(!report::validatePublicReportHtml(*html).has_value());
    }

    void otherTimeZone()
    {
        const Json &c = golden()["other_zone"];
        const auto html = report::buildPerformanceReportHtml(c["records"], parseIso(c["generated_at"]));
        QVERIFY(html.has_value());
        const QString want = withOwnVersion(q(c["html"]));
        QVERIFY2(*html == want, firstDifference(*html, want).constData());
    }

    void redaction()
    {
        int n = 0;
        for (const auto &c : golden()["redact"]) {
            QCOMPARE(report::redactLocalPaths(q(c["in"])), q(c["out"]));
            ++n;
        }
        QVERIFY(n > 20);
    }

    void validation()
    {
        for (const auto &c : golden()["validate"]) {
            const auto got = report::validatePublicReportHtml(q(c["html"]));
            if (c["error"].is_null())
                QVERIFY2(!got.has_value(), q(c["html"]).toUtf8().constData());
            else
                QVERIFY2(got.has_value() && *got == q(c["error"]), q(c["html"]).toUtf8().constData());
        }
    }

    void recordsForModel()
    {
#ifndef Q_OS_WIN
        QSKIP("golden filter uses Windows path normalisation (normcase)");
#endif
        const Json &g = golden()["records_for_model"];
        for (const auto &c : g["cases"]) {
            const Json &e = c["entry"];
            const Json got = report::performanceRecordsForModel(g["records"], q(e["path"]), e["size_bytes"].get<long long>(),
                                                                q(e["name"]));
            QVERIFY2(got == c["out"], (e.dump() + "\n  got  " + got.dump() + "\n  want " + c["out"].dump()).c_str());
        }
    }

    void writerUsesSharedReportFolder()
    {
        QTemporaryDir tmp;
        QVERIFY(tmp.isValid());
        qputenv("AUTOTUNER_DATA_DIR", QDir::toNativeSeparators(tmp.path()).toUtf8());
        const Json records = {{"fast", Json::array()}, {"quick", golden()["reports"][0]["records"]["quick"]},
                              {"custom", Json::array()}};
        QString error;
        const QString path = report::writePerformanceReport(records, QString(), &error);
        qunsetenv("AUTOTUNER_DATA_DIR");
        QVERIFY2(!path.isEmpty(), error.toUtf8().constData());
        const QFileInfo info(path);
        QCOMPARE(QDir::cleanPath(info.absolutePath()), QDir::cleanPath(QDir(tmp.path()).filePath(QStringLiteral("reports"))));
        QVERIFY(info.fileName().startsWith(QLatin1String("performance-report-")));
        QFile written(path);
        QVERIFY(written.open(QIODevice::ReadOnly));
        const QByteArray bytes = written.readAll();
        QVERIFY(bytes.startsWith("<!doctype html>"));
        QFile latest(QDir(info.absolutePath()).filePath(QStringLiteral("performance-report-latest.html")));
        QVERIFY(latest.open(QIODevice::ReadOnly));
        QCOMPARE(latest.readAll(), bytes);
    }

    void publicWriterRefusesNothingAndWritesAtomically()
    {
        QTemporaryDir tmp;
        QVERIFY(tmp.isValid());
        const QString dest = QDir(tmp.path()).filePath(QStringLiteral("site/index.html"));
        QString error;
        const Json records = golden()["reports"][2]["records"]; // redaction-public
        QCOMPARE(report::writePublicPerformanceReport(records, dest, QDateTime(), &error), dest);
        QFile f(dest);
        QVERIFY(f.open(QIODevice::ReadOnly));
        const QString html = QString::fromUtf8(f.readAll());
        QVERIFY(html.contains(QLatin1String("Public benchmark snapshot")));
        QVERIFY(!html.contains(QLatin1String("/home/example")));
        QVERIFY(!QFile::exists(dest + QStringLiteral(".tmp")));
    }
};

QTEST_GUILESS_MAIN(ReportParityTest)
#include "test_report.moc"
