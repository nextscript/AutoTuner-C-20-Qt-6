#include "localization/LanguagePack.h"

#include <QFile>
#include <QTemporaryDir>
#include <QTest>

using namespace autotuner;

namespace {
const QString kBuiltin = QStringLiteral(AUTOTUNER_RESOURCE_ROOT_DIR "/assets/languages");

QString writePack(const QTemporaryDir &dir, const QString &name, const QByteArray &text)
{
    const QString path = dir.filePath(name);
    QFile f(path);
    if (f.open(QIODevice::WriteOnly))
        f.write(text);
    return path;
}
} // namespace

class LocalizationTest : public QObject {
    Q_OBJECT
private slots:
    void builtinsLoad()
    {
        QTemporaryDir user;
        l10n::LanguageCatalog c(kBuiltin, user.path());
        QVERIFY2(c.errors().isEmpty(), qPrintable(c.errors().join(QLatin1Char('\n'))));
        QVERIFY(c.packs().contains(QStringLiteral("builtin:de-DE")));
        c.select(QStringLiteral("builtin:de-DE"));
        QCOMPARE(c.translate(QStringLiteral("Mode:")), QStringLiteral("Modus:"));
        QCOMPARE(c.translate(QStringLiteral("no such key")), QStringLiteral("no such key"));
        c.select(QStringLiteral("user:missing"));
        QCOMPARE(c.currentId(), l10n::kDefaultLanguageId);
    }

    void invalidPacksAreRejected()
    {
        QTemporaryDir dir;
        auto expectError = [&](const QByteArray &json) {
            const QString p = writePack(dir, QStringLiteral("x.json"), json);
            bool threw = false;
            try {
                l10n::readLanguagePack(p, QStringLiteral("user"));
            } catch (const l10n::LanguagePackError &) {
                threw = true;
            }
            return threw;
        };
        QVERIFY(expectError("[]"));
        QVERIFY(expectError(R"({"schema_version":2,"id":"x","name":"X","strings":{}})"));
        QVERIFY(expectError(R"({"schema_version":1,"id":"-bad","name":"X","strings":{}})"));
        QVERIFY(expectError(R"({"schema_version":1,"id":"x","name":"X","strings":{"a":""}})"));
        QVERIFY(expectError(R"({"schema_version":1,"id":"x","name":"X","strings":{},"profile_notes":{"../x.yaml":"n"}})"));
        QVERIFY(!expectError(R"({"schema_version":1,"id":"x","name":"X","strings":{"a":"b"}})"));
    }

    void importAndTooltip()
    {
        QTemporaryDir src;
        QTemporaryDir user;
        l10n::LanguageCatalog c(kBuiltin, user.path());
        const QString p = writePack(src, QStringLiteral("pack.json"),
                                    R"({"schema_version":1,"id":"xx","name":"Xx","strings":{"In short:":"Kurz:","Hello":"Hallo"}})");
        const auto pack = c.importPack(p);
        QCOMPARE(pack.qualifiedId(), QStringLiteral("user:xx"));
        c.select(pack.qualifiedId());
        const QString tip = l10n::settingTooltipHtml(QStringLiteral("Hello"), QStringLiteral("a < b"));
        const QString translated = c.translateTooltip(tip);
        QVERIFY(translated.contains(QStringLiteral("<b>Kurz:</b> Hallo")));
        QVERIFY(translated.contains(QStringLiteral("a &lt; b")));
        bool threw = false;
        try {
            c.importPack(p);
        } catch (const l10n::LanguagePackError &) {
            threw = true;
        }
        QVERIFY(threw); // exists and replace=false
        QVERIFY(QFile::exists(c.ensureCustomTemplate()));
    }
};

QTEST_GUILESS_MAIN(LocalizationTest)
#include "test_localization.moc"
