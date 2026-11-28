#include "profiles/ModelProfile.h"
#include "profiles/YamlJson.h"

#include <QFile>
#include <QTemporaryDir>
#include <QTest>

using namespace autotuner;

namespace {
void writeText(const QString &path, const QByteArray &text)
{
    QFile f(path);
    QVERIFY(f.open(QIODevice::WriteOnly));
    f.write(text);
}
} // namespace

class ProfilesTest : public QObject {
    Q_OBJECT
private slots:
    void pyyaml11Scalars()
    {
        using profiles::resolvePlainScalar;
        QVERIFY(resolvePlainScalar("off") == Json(false));
        QVERIFY(resolvePlainScalar("Yes") == Json(true));
        QVERIFY(resolvePlainScalar("~").is_null());
        QVERIFY(resolvePlainScalar("0x1F") == Json(31));
        QVERIFY(resolvePlainScalar("010") == Json(8));
        QVERIFY(resolvePlainScalar("1_000") == Json(1000));
        QVERIFY(resolvePlainScalar("1:30") == Json(90));
        QVERIFY(resolvePlainScalar("1e5") == Json("1e5")); // PyYAML: no dot -> str
        QVERIFY(resolvePlainScalar("1.0e+5").is_number_float());
        QVERIFY(resolvePlainScalar("q8_0") == Json("q8_0"));
        auto doc = profiles::parseYaml("a: 'off'\nb: off\n");
        QVERIFY(doc && (*doc)["a"] == Json("off") && (*doc)["b"] == Json(false));
    }

    void brokenProfileDoesNotTakeOthersDown()
    {
        QTemporaryDir dir;
        writeText(dir.filePath(QStringLiteral("a.yaml")), "display_name: A\npatterns: alpha\nmax_context:\n");
        writeText(dir.filePath(QStringLiteral("b.yaml")), "display_name: B\npatterns: [beta]\nflash_attn: off\n");
        writeText(dir.filePath(QStringLiteral("c.yml")), "- not a mapping\n");
        writeText(dir.filePath(QStringLiteral("d.yaml")), "display_name: D\nngram_method: bogus\n");
        const auto r = profiles::loadProfiles(dir.path());
        QCOMPARE(r.profiles.size(), qsizetype(2));
        QCOMPARE(r.profiles[0].displayName, QStringLiteral("B"));
        QCOMPARE(r.profiles[0].flashAttn.value(), false);
        QCOMPARE(r.profiles[1].ngramMethod, QStringLiteral("ngram-mod"));
        QVERIFY(r.warnings.size() >= 3);
    }

    void stringPatternIsWrapped()
    {
        QTemporaryDir dir;
        writeText(dir.filePath(QStringLiteral("q.yaml")), "display_name: Q\npatterns: qwen\n");
        const auto r = profiles::loadProfiles(dir.path());
        QCOMPARE(r.profiles[0].patterns, QStringList{QStringLiteral("qwen")});
        QCOMPARE(profiles::matchProfile(QStringLiteral("Llama.gguf"), r.profiles).displayName,
                 QStringLiteral("builtin-default"));
    }
};

QTEST_GUILESS_MAIN(ProfilesTest)
#include "test_profiles.moc"
