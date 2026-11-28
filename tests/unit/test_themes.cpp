#include "themes/Theme.h"

#include <QFile>
#include <QTemporaryDir>
#include <QTest>

using namespace autotuner;

class ThemesTest : public QObject {
    Q_OBJECT
private slots:
    void builtinSetIsValid()
    {
        QTemporaryDir user;
        themes::ThemeCatalog c(QStringLiteral(AUTOTUNER_RESOURCE_ROOT_DIR "/assets/themes"), user.path());
        QVERIFY2(c.isValidBuiltinSet(), qPrintable(c.errors().join(QLatin1Char('\n'))));
    }

    void strictParser()
    {
        auto rejects = [](const QByteArray &text) {
            try {
                themes::parseTheme(text, QStringLiteral("user"));
            } catch (const themes::ThemeLoadError &) {
                return true;
            }
            return false;
        };
        QVERIFY(rejects(R"({"id":"a","id":"b"})"));
        QVERIFY(rejects("[1]"));
        QVERIFY(rejects(R"({"schema_version":true,"id":"a","name":"","description":"","colors":{},"font":{}})"));
    }

    void saveUserThemeRoundTrip()
    {
        QTemporaryDir user;
        themes::ThemeCatalog c(QStringLiteral(AUTOTUNER_RESOURCE_ROOT_DIR "/assets/themes"), user.path());
        themes::ThemeDefinition t = c.get(QStringLiteral("builtin:dark"));
        t.source = QStringLiteral("user");
        t.id = QStringLiteral("my-dark");
        t.name = QStringLiteral("My dark");
        const QString path = c.saveUserTheme(t);
        QVERIFY(QFile::exists(path));
        QCOMPARE(c.get(QStringLiteral("user:my-dark")).name, QStringLiteral("My dark"));
        bool threw = false;
        try {
            c.saveUserTheme(t); // duplicate id without replace
        } catch (const themes::ThemeLoadError &) {
            threw = true;
        }
        QVERIFY(threw);
        t.name = QStringLiteral("Renamed");
        c.saveUserTheme(t, QStringLiteral("my-dark"));
        QCOMPARE(c.get(QStringLiteral("user:my-dark")).name, QStringLiteral("Renamed"));
    }
};

QTEST_GUILESS_MAIN(ThemesTest)
#include "test_themes.moc"
