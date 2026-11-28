#include "gui/ThemeEditorDialog.h"

#include <QApplication>
#include <QCheckBox>
#include <QColorDialog>
#include <QDialogButtonBox>
#include <QFontComboBox>
#include <QFontDatabase>
#include <QFormLayout>
#include <QLineEdit>
#include <QMessageBox>
#include <QPushButton>
#include <QRegularExpression>
#include <QScreen>
#include <QScrollArea>
#include <QTimer>
#include <QVBoxLayout>

#include <cmath>

namespace autotuner::gui {

QString themeRoleLabel(const QString &role)
{
    // str.replace("_", " ").title()
    QString s = role;
    s.replace(QLatin1Char('_'), QLatin1Char(' '));
    bool startOfWord = true;
    for (QChar &ch : s) {
        if (ch.isLetter()) {
            ch = startOfWord ? ch.toUpper() : ch.toLower();
            startOfWord = false;
        } else {
            startOfWord = true;
        }
    }
    return s;
}

double relativeLuminance(const QColor &color)
{
    const double channels[] = {color.redF(), color.greenF(), color.blueF()};
    double linear[3];
    for (int i = 0; i < 3; ++i)
        linear[i] = channels[i] <= 0.04045 ? channels[i] / 12.92 : std::pow((channels[i] + 0.055) / 1.055, 2.4);
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2];
}

QString swatchTextColor(const QColor &color)
{
    const double l = relativeLuminance(color);
    const double black = (l + 0.05) / 0.05;
    const double white = 1.05 / (l + 0.05);
    return black >= white ? QStringLiteral("#000000") : QStringLiteral("#ffffff");
}

themes::ThemeDefinition editableThemeCopy(const themes::ThemeDefinition &theme)
{
    themes::ThemeDefinition t = theme;
    if (theme.source == QLatin1String("builtin")) {
        t.id = theme.id + QStringLiteral("-user");
        t.name = theme.name + QStringLiteral("-user");
    }
    t.source = QStringLiteral("user");
    return t;
}

QString themeReplaceId(const themes::ThemeDefinition &original, const themes::ThemeDefinition &edited)
{
    if (original.source == QLatin1String("user") && edited.id.toCaseFolded() == original.id.toCaseFolded())
        return original.id;
    return {};
}

ThemeEditorDialog::ThemeEditorDialog(const themes::ThemeDefinition &theme, QWidget *parent, Preview preview)
    : QDialog(parent), m_theme(editableThemeCopy(theme)), m_preview(std::move(preview))
{
    setWindowTitle(QStringLiteral("Customize theme"));
    setMaximumWidth(800);
    auto *layout = new QVBoxLayout(this);
    auto *form = new QFormLayout;
    form->setRowWrapPolicy(QFormLayout::WrapLongRows);
    m_nameEdit = new QLineEdit(m_theme.name);
    m_idEdit = new QLineEdit(m_theme.id);
    m_descriptionEdit = new QLineEdit(m_theme.description);
    for (QLineEdit *e : {m_nameEdit, m_idEdit, m_descriptionEdit})
        e->setMaximumWidth(400);
    m_uiDefault = new QCheckBox(QStringLiteral("Use system font"));
    m_monoDefault = new QCheckBox(QStringLiteral("Use fixed-width font"));
    m_uiFont = new QFontComboBox;
    m_monoFont = new QFontComboBox;
    for (QFontComboBox *combo : {m_uiFont, m_monoFont}) {
        combo->setMinimumWidth(160);
        combo->setMaximumWidth(500);
        combo->setSizeAdjustPolicy(QComboBox::AdjustToContents);
        combo->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Fixed);
        connect(combo, &QFontComboBox::currentFontChanged, combo, [combo](const QFont &f) { combo->setToolTip(f.family()); });
    }
    m_monoFont->setFontFilters(QFontComboBox::MonospacedFonts);
    m_uiDefault->setChecked(theme.uiFamily.isEmpty());
    m_monoDefault->setChecked(theme.monoFamily.isEmpty());
    if (!theme.uiFamily.isEmpty())
        m_uiFont->setCurrentFont(QFont(theme.uiFamily));
    if (!theme.monoFamily.isEmpty())
        m_monoFont->setCurrentFont(QFont(theme.monoFamily));
    else
        m_monoFont->setCurrentFont(QFontDatabase::systemFont(QFontDatabase::FixedFont));
    m_uiFont->setToolTip(m_uiFont->currentFont().family());
    m_monoFont->setToolTip(m_monoFont->currentFont().family());
    m_uiFont->setEnabled(!m_uiDefault->isChecked());
    m_monoFont->setEnabled(!m_monoDefault->isChecked());
    form->addRow(QStringLiteral("Name"), m_nameEdit);
    form->addRow(QStringLiteral("ID"), m_idEdit);
    form->addRow(QStringLiteral("Description"), m_descriptionEdit);
    form->addRow(QStringLiteral("UI font"), m_uiFont);
    form->addRow(QString(), m_uiDefault);
    form->addRow(QStringLiteral("Monospace font"), m_monoFont);
    form->addRow(QString(), m_monoDefault);
    layout->addLayout(form);

    auto *scroll = new QScrollArea;
    scroll->setWidgetResizable(true);
    scroll->setMaximumWidth(760);
    auto *holder = new QWidget;
    holder->setMaximumWidth(720);
    auto *colors = new QFormLayout(holder);
    colors->setRowWrapPolicy(QFormLayout::WrapLongRows);
    for (const QString &role : themes::kColorRoles) {
        auto *button = new QPushButton(m_theme.colors.value(role));
        button->setMaximumWidth(240);
        connect(button, &QPushButton::clicked, this, [this, role] { pick(role); });
        colors->addRow(themeRoleLabel(role), button);
        m_colorButtons.insert(role, button);
        setSwatch(role);
    }
    scroll->setWidget(holder);
    layout->addWidget(scroll, 1);
    connect(m_uiDefault, &QCheckBox::toggled, m_uiFont, &QWidget::setDisabled);
    connect(m_monoDefault, &QCheckBox::toggled, m_monoFont, &QWidget::setDisabled);
    connect(m_uiDefault, &QCheckBox::toggled, this, [this] { emitPreview(); });
    connect(m_monoDefault, &QCheckBox::toggled, this, [this] { emitPreview(); });
    connect(m_uiFont, &QFontComboBox::currentFontChanged, this, [this] { emitPreview(); });
    connect(m_monoFont, &QFontComboBox::currentFontChanged, this, [this] { emitPreview(); });
    auto *buttons = new QDialogButtonBox(QDialogButtonBox::Save | QDialogButtonBox::Cancel);
    connect(buttons, &QDialogButtonBox::accepted, this, &ThemeEditorDialog::validateAndAccept);
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
    layout->addWidget(buttons);
    QTimer::singleShot(0, this, &ThemeEditorDialog::limitHeightToScreen);
}

void ThemeEditorDialog::limitHeightToScreen()
{
    QScreen *s = screen() ? screen() : QGuiApplication::primaryScreen();
    if (!s)
        return;
    const int h = s->availableGeometry().height();
    if (h > 0)
        setMaximumHeight(std::max(240, h - 80));
}

QSize ThemeEditorDialog::sizeHint() const
{
    const QSize hint = QDialog::sizeHint();
    return {std::min(hint.width(), 800), hint.height()};
}

QSize ThemeEditorDialog::minimumSizeHint() const
{
    const QSize hint = QDialog::minimumSizeHint();
    return {std::min(hint.width(), 800), hint.height()};
}

void ThemeEditorDialog::setSwatch(const QString &role)
{
    const QColor color(m_theme.colors.value(role));
    m_colorButtons[role]->setStyleSheet(QStringLiteral("background:%1; color:%2").arg(color.name(), swatchTextColor(color)));
}

void ThemeEditorDialog::pick(const QString &role)
{
    const QColor color =
        QColorDialog::getColor(QColor(m_theme.colors.value(role)), this, QStringLiteral("Choose %1").arg(themeRoleLabel(role)));
    if (color.isValid() && color.alpha() == 255) {
        m_theme.colors[role] = color.name(QColor::HexRgb);
        setSwatch(role);
        emitPreview();
    }
}

themes::ThemeDefinition ThemeEditorDialog::theme() const
{
    static const QRegularExpression invalid(QStringLiteral("[^a-z0-9_-]"));
    QString rawId = m_idEdit->text().trimmed().toLower().replace(QLatin1Char(' '), QLatin1Char('-'));
    rawId.replace(invalid, QStringLiteral("-"));
    while (rawId.startsWith(QLatin1Char('-')))
        rawId.remove(0, 1);
    while (rawId.endsWith(QLatin1Char('-')))
        rawId.chop(1);
    themes::ThemeDefinition t = m_theme;
    t.id = rawId;
    t.name = m_nameEdit->text().trimmed();
    t.description = m_descriptionEdit->text().trimmed();
    t.uiFamily = m_uiDefault->isChecked() ? QString() : m_uiFont->currentFont().family();
    t.monoFamily = m_monoDefault->isChecked() ? QString() : m_monoFont->currentFont().family();
    t.source = QStringLiteral("user");
    return t;
}

void ThemeEditorDialog::validateAndAccept()
{
    try {
        themes::parseTheme(themes::themeToJson(theme()), QStringLiteral("user"));
    } catch (const themes::ThemeLoadError &exc) {
        QMessageBox::warning(this, QStringLiteral("Invalid theme"), QString::fromStdString(exc.what()));
        return;
    }
    accept();
}

void ThemeEditorDialog::emitPreview()
{
    if (m_preview)
        m_preview(theme());
}

} // namespace autotuner::gui
