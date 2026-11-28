#pragma once
// Port of theme_manager.py: declarative JSON themes (never raw QSS).

#include <QList>
#include <QMap>
#include <QString>
#include <QStringList>

#include <stdexcept>

namespace autotuner::themes {

inline constexpr int kSchemaVersion = 1;
inline const QString kSystemThemeId = QStringLiteral("builtin:system");

struct ThemeLoadError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

extern const QStringList kColorRoles;
extern const QStringList kRequiredBuiltinIds;

struct ThemeDefinition {
    QString id;
    QString name;
    QString description;
    QMap<QString, QString> colors;
    QString uiFamily;
    QString monoFamily;
    QString source = QStringLiteral("builtin");
    QString qualifiedId() const { return source + QLatin1Char(':') + id; }
};

ThemeDefinition emergencySystemTheme();
ThemeDefinition parseTheme(const QByteArray &text, const QString &source); // throws ThemeLoadError
QByteArray themeToJson(const ThemeDefinition &theme);
QString themeStylesheet(const ThemeDefinition &theme);

class ThemeCatalog {
public:
    ThemeCatalog(QString builtinDir, QString userDir);
    void reload();
    QList<ThemeDefinition> available() const;
    ThemeDefinition get(const QString &qualifiedId) const;
    bool isValidBuiltinSet() const;
    QStringList errors() const { return m_errors; }
    QString userDir() const { return m_userDir; }
    // Atomically create/replace a user theme (see theme_manager.save_user_theme).
    QString saveUserTheme(const ThemeDefinition &theme, const QString &replaceId = {});

private:
    QList<ThemeDefinition> discover(const QString &dir, const QString &source);

    QString m_builtinDir;
    QString m_userDir;
    QMap<QString, ThemeDefinition> m_themes;
    QStringList m_builtinIds;
    QStringList m_errors;
};

} // namespace autotuner::themes
