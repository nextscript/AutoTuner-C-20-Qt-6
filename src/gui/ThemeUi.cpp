#include "gui/ThemeUi.h"

#include <QApplication>
#include <QColor>
#include <QFontDatabase>

namespace autotuner::gui {

namespace {
ThemeManager *g_instance = nullptr;
}

ThemeManager::ThemeManager(const QString &builtinDir, const QString &userDir) : m_catalog(builtinDir, userDir) {}

ThemeManager *ThemeManager::instance()
{
    return g_instance;
}

void ThemeManager::setInstance(ThemeManager *manager)
{
    g_instance = manager;
}

QString ThemeManager::apply(QApplication *app, const QString &qualifiedId, std::optional<int> fontSize)
{
    return applyDefinition(app, m_catalog.get(qualifiedId), fontSize);
}

QString ThemeManager::applyDefinition(QApplication *app, const themes::ThemeDefinition &theme, std::optional<int> fontSize)
{
    if (!m_basePalette) {
        m_basePalette = QApplication::palette();
        m_baseFont = QApplication::font();
    }
    QFont font = *m_baseFont;
    if (theme.qualifiedId() == themes::kSystemThemeId) {
        QApplication::setPalette(*m_basePalette);
    } else {
        const auto &c = theme.colors;
        QPalette palette = *m_basePalette;
        const std::pair<QPalette::ColorRole, const char *> roles[] = {
            {QPalette::Window, "window_bg"},         {QPalette::Base, "panel_bg"},
            {QPalette::Button, "control_bg"},        {QPalette::Text, "text"},
            {QPalette::WindowText, "text"},          {QPalette::ButtonText, "text"},
            {QPalette::Highlight, "selection_bg"},   {QPalette::HighlightedText, "selection_text"}};
        for (const auto &[role, key] : roles)
            palette.setColor(role, QColor(c.value(QString::fromLatin1(key))));
        palette.setColor(QPalette::Disabled, QPalette::Text, QColor(c.value(QStringLiteral("disabled_text"))));
        palette.setColor(QPalette::Disabled, QPalette::WindowText, QColor(c.value(QStringLiteral("disabled_text"))));
        QApplication::setPalette(palette);
        if (!theme.uiFamily.isEmpty())
            font.setFamily(theme.uiFamily);
    }
    if (fontSize)
        font.setPointSize(*fontSize);
    app->setStyleSheet(themes::themeStylesheet(theme));
    QApplication::setFont(font);
    m_currentId = theme.qualifiedId();
    m_current = theme;
    return m_currentId;
}

QFont ThemeManager::monoFont(int pointSize) const
{
    QFont font = m_current.monoFamily.isEmpty() ? QFontDatabase::systemFont(QFontDatabase::FixedFont)
                                                : QFont(m_current.monoFamily);
    font.setPointSize(pointSize);
    return font;
}

QString ThemeManager::favoriteColor(bool favorite) const
{
    return m_current.colors.value(favorite ? QStringLiteral("favorite_active") : QStringLiteral("favorite_inactive"));
}

} // namespace autotuner::gui
