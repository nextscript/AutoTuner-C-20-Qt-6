#pragma once
// Widget layer of theme_manager.ThemeManager: applies a declarative theme to
// the QApplication (palette, generated stylesheet, UI font) and exposes the
// monospace font and favourite-star colours.

#include "themes/Theme.h"

#include <QFont>
#include <QPalette>

#include <optional>

class QApplication;

namespace autotuner::gui {

class ThemeManager {
public:
    ThemeManager(const QString &builtinDir, const QString &userDir);

    themes::ThemeCatalog &catalog() { return m_catalog; }
    QString apply(QApplication *app, const QString &qualifiedId, std::optional<int> fontSize = std::nullopt);
    QString applyDefinition(QApplication *app, const themes::ThemeDefinition &theme,
                            std::optional<int> fontSize = std::nullopt);
    QFont monoFont(int pointSize) const;
    QString favoriteColor(bool favorite) const;
    QString currentId() const { return m_currentId; }
    const themes::ThemeDefinition &current() const { return m_current; }

    // The process-wide manager (the Python app.theme_manager attribute).
    static ThemeManager *instance();
    static void setInstance(ThemeManager *manager);

private:
    themes::ThemeCatalog m_catalog;
    QString m_currentId = themes::kSystemThemeId;
    themes::ThemeDefinition m_current = themes::emergencySystemTheme();
    std::optional<QPalette> m_basePalette;
    std::optional<QFont> m_baseFont;
};

} // namespace autotuner::gui
