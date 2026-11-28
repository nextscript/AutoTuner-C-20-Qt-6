#pragma once
// Port of theme_dialog.py: declarative color/font editor for a theme copy.

#include "themes/Theme.h"

#include <QDialog>
#include <QMap>

#include <functional>

class QCheckBox;
class QFontComboBox;
class QLineEdit;
class QPushButton;

namespace autotuner::gui {

QString themeRoleLabel(const QString &role);       // _label
double relativeLuminance(const QColor &color);     // _relative_luminance
QString swatchTextColor(const QColor &color);      // _swatch_text_color
themes::ThemeDefinition editableThemeCopy(const themes::ThemeDefinition &theme); // editable_theme_copy
// qt_launcher._theme_replace_id
QString themeReplaceId(const themes::ThemeDefinition &original, const themes::ThemeDefinition &edited);

class ThemeEditorDialog : public QDialog {
    Q_OBJECT
public:
    using Preview = std::function<void(const themes::ThemeDefinition &)>;
    ThemeEditorDialog(const themes::ThemeDefinition &theme, QWidget *parent = nullptr, Preview preview = {});
    themes::ThemeDefinition theme() const;
    QSize sizeHint() const override;
    QSize minimumSizeHint() const override;

private:
    void limitHeightToScreen();
    void setSwatch(const QString &role);
    void pick(const QString &role);
    void validateAndAccept();
    void emitPreview();

    themes::ThemeDefinition m_theme;
    Preview m_preview;
    QLineEdit *m_nameEdit = nullptr;
    QLineEdit *m_idEdit = nullptr;
    QLineEdit *m_descriptionEdit = nullptr;
    QCheckBox *m_uiDefault = nullptr;
    QCheckBox *m_monoDefault = nullptr;
    QFontComboBox *m_uiFont = nullptr;
    QFontComboBox *m_monoFont = nullptr;
    QMap<QString, QPushButton *> m_colorButtons;
};

} // namespace autotuner::gui
