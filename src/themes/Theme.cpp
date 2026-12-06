#include "themes/Theme.h"

#include "core/AppPaths.h"
#include "core/PyCompat.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QRegularExpression>
#include <QSet>

#include <algorithm>
#include <set>
#include <vector>

namespace autotuner::themes {

const QStringList kColorRoles = {
    QStringLiteral("window_bg"),       QStringLiteral("panel_bg"),        QStringLiteral("control_bg"),
    QStringLiteral("control_hover"),   QStringLiteral("control_pressed"), QStringLiteral("text"),
    QStringLiteral("muted_text"),      QStringLiteral("accent"),          QStringLiteral("accent_text"),
    QStringLiteral("border"),          QStringLiteral("selection_bg"),    QStringLiteral("selection_text"),
    QStringLiteral("disabled_text"),   QStringLiteral("success"),         QStringLiteral("warning"),
    QStringLiteral("error"),           QStringLiteral("favorite_active"), QStringLiteral("favorite_inactive"),
    QStringLiteral("sysbar_bg"),       QStringLiteral("sysbar_text"),     QStringLiteral("section_text"),
};

const QStringList kRequiredBuiltinIds = {
    QStringLiteral("system"), QStringLiteral("dark"),          QStringLiteral("dark-gray"),
    QStringLiteral("light"),  QStringLiteral("high-contrast"), QStringLiteral("midnight-rose"),
};

namespace {

constexpr qint64 kMaxThemeBytes = 64 * 1024;
constexpr int kMaxThemes = 128;

const QRegularExpression &idRe()
{
    static const QRegularExpression re(QStringLiteral("^[a-z0-9][a-z0-9_-]{0,63}$"));
    return re;
}

const QRegularExpression &colorRe()
{
    static const QRegularExpression re(QStringLiteral("^#[0-9a-fA-F]{6}$"));
    return re;
}

qsizetype pyLen(const QString &s)
{
    return qsizetype(s.toUcs4().size());
}

// json.loads with object_pairs_hook rejecting duplicate keys and
// parse_constant rejecting NaN/Infinity (nlohmann rejects those already).
Json parseStrict(const QByteArray &text)
{
    std::vector<std::set<std::string>> stack;
    bool duplicate = false;
    std::string duplicateKey;
    auto cb = [&](int /*depth*/, Json::parse_event_t event, Json &parsed) {
        switch (event) {
        case Json::parse_event_t::object_start:
            stack.emplace_back();
            break;
        case Json::parse_event_t::object_end:
            if (!stack.empty())
                stack.pop_back();
            break;
        case Json::parse_event_t::key:
            if (!stack.empty()) {
                const std::string k = parsed.get<std::string>();
                if (!stack.back().insert(k).second && !duplicate) {
                    duplicate = true;
                    duplicateKey = k;
                }
            }
            break;
        default:
            break;
        }
        return true;
    };
    Json value;
    try {
        value = Json::parse(text.constData(), text.constData() + text.size(), cb, true);
    } catch (const Json::exception &e) {
        throw ThemeLoadError(std::string("Invalid JSON: ") + e.what());
    }
    if (duplicate)
        throw ThemeLoadError("Duplicate key: " + duplicateKey);
    if (!value.is_object())
        throw ThemeLoadError("Theme root must be a JSON object");
    return value;
}

QMap<QString, QString> emergencyColors()
{
    return {
        {QStringLiteral("window_bg"), QStringLiteral("#202124")},
        {QStringLiteral("panel_bg"), QStringLiteral("#292a2d")},
        {QStringLiteral("control_bg"), QStringLiteral("#35363a")},
        {QStringLiteral("control_hover"), QStringLiteral("#44464d")},
        {QStringLiteral("control_pressed"), QStringLiteral("#55575e")},
        {QStringLiteral("text"), QStringLiteral("#f1f3f4")},
        {QStringLiteral("muted_text"), QStringLiteral("#b8bcc2")},
        {QStringLiteral("accent"), QStringLiteral("#8ab4f8")},
        {QStringLiteral("accent_text"), QStringLiteral("#101214")},
        {QStringLiteral("border"), QStringLiteral("#5f6368")},
        {QStringLiteral("selection_bg"), QStringLiteral("#3c6eae")},
        {QStringLiteral("selection_text"), QStringLiteral("#ffffff")},
        {QStringLiteral("disabled_text"), QStringLiteral("#8a8d91")},
        {QStringLiteral("success"), QStringLiteral("#66cc88")},
        {QStringLiteral("warning"), QStringLiteral("#f0c75e")},
        {QStringLiteral("error"), QStringLiteral("#f07878")},
        {QStringLiteral("favorite_active"), QStringLiteral("#ffd54f")},
        {QStringLiteral("favorite_inactive"), QStringLiteral("#777777")},
        {QStringLiteral("sysbar_bg"), QStringLiteral("#161625")},
        {QStringLiteral("sysbar_text"), QStringLiteral("#88bbee")},
        {QStringLiteral("section_text"), QStringLiteral("#88bbee")},
    };
}

bool sameTheme(const ThemeDefinition &a, const ThemeDefinition &b)
{
    return a.id == b.id && a.name == b.name && a.description == b.description && a.colors == b.colors
           && a.uiFamily == b.uiFamily && a.monoFamily == b.monoFamily && a.source == b.source;
}

} // namespace

ThemeDefinition emergencySystemTheme()
{
    ThemeDefinition t;
    t.id = QStringLiteral("system");
    t.name = QStringLiteral("System");
    t.description = QStringLiteral("Native system palette and font");
    t.colors = emergencyColors();
    return t;
}

ThemeDefinition parseTheme(const QByteArray &text, const QString &source)
{
    const Json raw = parseStrict(text);
    static const std::set<std::string> required = {"schema_version", "id", "name", "description", "colors", "font"};
    std::set<std::string> keys;
    for (auto it = raw.begin(); it != raw.end(); ++it)
        keys.insert(it.key());
    if (keys != required)
        throw ThemeLoadError("Theme must contain exactly schema_version, id, name, description, colors and font");
    const Json &schema = raw["schema_version"];
    const bool schemaOk = !schema.is_boolean() && schema.is_number()
                          && py::toFloat(schema).value_or(0.0) == double(kSchemaVersion);
    if (!schemaOk)
        throw ThemeLoadError("Only schema_version 1 is supported");
    const Json &id = raw["id"];
    if (!id.is_string() || !idRe().match(py::q(id.get<std::string>())).hasMatch())
        throw ThemeLoadError("id must match [a-z0-9][a-z0-9_-]{0,63}");
    for (const char *key : {"name", "description"}) {
        const Json &v = raw[key];
        if (!v.is_string() || pyLen(py::q(v.get<std::string>())) > 160)
            throw ThemeLoadError(std::string(key) + " must be text no longer than 160 characters");
    }
    const Json &colors = raw["colors"];
    if (!colors.is_object())
        throw ThemeLoadError("colors must contain every documented color role and no others");
    QSet<QString> colorKeys;
    for (auto it = colors.begin(); it != colors.end(); ++it)
        colorKeys.insert(py::q(it.key()));
    if (colorKeys != QSet<QString>(kColorRoles.begin(), kColorRoles.end()))
        throw ThemeLoadError("colors must contain every documented color role and no others");
    ThemeDefinition t;
    for (auto it = colors.begin(); it != colors.end(); ++it) {
        if (!it.value().is_string())
            throw ThemeLoadError(it.key() + " must be an opaque #RRGGBB color");
        const QString c = py::q(it.value().get<std::string>());
        if (!colorRe().match(c).hasMatch())
            throw ThemeLoadError(it.key() + " must be an opaque #RRGGBB color");
        t.colors.insert(py::q(it.key()), c);
    }
    const Json &font = raw["font"];
    std::set<std::string> fontKeys;
    if (font.is_object())
        for (auto it = font.begin(); it != font.end(); ++it)
            fontKeys.insert(it.key());
    if (!font.is_object() || fontKeys != std::set<std::string>{"ui_family", "mono_family"})
        throw ThemeLoadError("font must contain ui_family and mono_family");
    for (auto it = font.begin(); it != font.end(); ++it) {
        if (!it.value().is_string())
            throw ThemeLoadError("font families must be short text");
        const QString v = py::q(it.value().get<std::string>());
        if (pyLen(v) > 120 || v.contains(QChar(0)))
            throw ThemeLoadError("font families must be short text");
    }
    t.id = py::q(id.get<std::string>());
    t.name = py::q(raw["name"].get<std::string>());
    t.description = py::q(raw["description"].get<std::string>());
    t.uiFamily = py::q(font["ui_family"].get<std::string>());
    t.monoFamily = py::q(font["mono_family"].get<std::string>());
    t.source = source;
    return t;
}

QByteArray themeToJson(const ThemeDefinition &theme)
{
    Json o = Json::object();
    o["schema_version"] = kSchemaVersion;
    o["id"] = py::s(theme.id);
    o["name"] = py::s(theme.name);
    o["description"] = py::s(theme.description);
    Json colors = Json::object();
    for (const QString &role : kColorRoles)
        if (theme.colors.contains(role))
            colors[py::s(role)] = py::s(theme.colors.value(role));
    for (auto it = theme.colors.begin(); it != theme.colors.end(); ++it)
        if (!kColorRoles.contains(it.key()))
            colors[py::s(it.key())] = py::s(it.value());
    o["colors"] = colors;
    Json font = Json::object();
    font["ui_family"] = py::s(theme.uiFamily);
    font["mono_family"] = py::s(theme.monoFamily);
    o["font"] = font;
    return QByteArray::fromStdString(o.dump(2, ' ', false) + "\n");
}

QString themeStylesheet(const ThemeDefinition &theme)
{
    // The two f-string templates of theme_manager.ThemeManager.stylesheet
    // (upstream 5.7.3); @role@ is replaced by the theme colour of that role.
    static const char *const kSystemTemplate =
        "QLabel[themeRole=\"saved\"] { color: @success@; font-style: italic; }\n"
        "QLabel[themeRole=\"muted\"] { color: @muted_text@; }\n"
        "QLabel[themeRole=\"section\"] { color: @section_text@; font-weight: 600; padding-top: 4px; }\n"
        "QLabel[themeRole=\"cardTitle\"] { color: @section_text@; font-weight: 600; background: "
        "transparent; }\n"
        "QLabel[themeRole=\"badge\"] { color: @muted_text@; border: 1px solid @border@; border-radius: "
        "8px; padding: 1px 6px; font-size: 10px; }\n"
        "QFrame[themeRole=\"card\"] { border: 1px solid @border@; border-radius: 7px; }\n"
        "QFrame[themeRole=\"card\"] QLabel { background: transparent; }\n"
        "QPushButton[themeRole=\"infToggle\"] { border-radius: 9px; padding: 1px 7px; font-size: 11px; "
        "font-weight: 600; }\n"
        "QSlider::groove:horizontal { height: 6px; border-radius: 3px; background: @border@; }\n"
        "QSlider::sub-page:horizontal { height: 6px; border-radius: 3px; background: @accent@; }\n"
        "QSlider::handle:horizontal { width: 14px; height: 14px; margin: -4px 0; border-radius: 7px; "
        "background: @accent@; border: 1px solid @border@; }\n"
        "QSlider::handle:horizontal:disabled { background: @disabled_text@; }\n"
        "QSlider::sub-page:horizontal:disabled { background: @disabled_text@; }\n"
        "QWidget[themeRole=\"sysbar\"] { background: @sysbar_bg@; }\n"
        "QLabel[themeRole=\"sysbar\"] { color: @sysbar_text@; padding: 0 12px; }";
    static const char *const kFullTemplate =
        "QWidget { background: @window_bg@; color: @text@; }\n"
        "QToolBar, QStatusBar, QMenuBar, QMenu { background: @panel_bg@; border: 1px solid @border@; }\n"
        "QGroupBox { background: @panel_bg@; border: 1px solid @border@; border-radius: 6px; margin-top: "
        "0.85em; padding-top: 0.45em; }\n"
        "QGroupBox::title { subcontrol-origin: margin; subcontrol-position: top left; left: 10px; "
        "padding: 0 5px; color: @section_text@; font-weight: 600; }\n"
        "QGroupBox QLabel { background: transparent; }\n"
        "QFrame[themeRole=\"card\"] { background: @panel_bg@; border: 1px solid @border@; border-radius: "
        "7px; }\n"
        "QFrame[themeRole=\"card\"] QLabel, QFrame[themeRole=\"card\"] QCheckBox, "
        "QFrame[themeRole=\"card\"] QSlider, QFrame[themeRole=\"card\"] QWidget[transparentBg=\"true\"] "
        "{ background: transparent; }\n"
        "QFrame[themeRole=\"card\"] QLineEdit, QFrame[themeRole=\"card\"] QComboBox, "
        "QFrame[themeRole=\"card\"] QSpinBox, QFrame[themeRole=\"card\"] QDoubleSpinBox { background: "
        "@control_bg@; }\n"
        "QTextEdit, QListWidget, QTreeWidget, QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox { "
        "background: @panel_bg@; border: 1px solid @border@; border-radius: 4px; padding: 2px 5px; }\n"
        "QComboBox QAbstractItemView { background: @panel_bg@; color: @text@; border: 1px solid "
        "@border@; selection-background-color: @selection_bg@; selection-color: @selection_text@; }\n"
        "QPushButton { background: @control_bg@; border: 1px solid @border@; padding: 4px 8px; "
        "border-radius: 4px; }\n"
        "QPushButton:hover { background: @control_hover@; }\n"
        "QPushButton:pressed { background: @control_pressed@; }\n"
        "QPushButton:checked, QPushButton:default { background: @accent@; color: @accent_text@; "
        "border-color: @accent@; }\n"
        "QPushButton:checked:disabled { background: @control_bg@; color: @disabled_text@; border-color: "
        "@border@; }\n"
        "QPushButton[themeRole=\"infToggle\"] { background: @control_bg@; color: @text@; border: 1px "
        "solid @border@; border-radius: 9px; padding: 1px 7px; font-size: 11px; font-weight: 600; }\n"
        "QPushButton[themeRole=\"infToggle\"]:hover { background: @control_hover@; }\n"
        "QPushButton[themeRole=\"infToggle\"]:checked { background: @accent@; color: @accent_text@; "
        "border-color: @accent@; }\n"
        "QPushButton[themeRole=\"infToggle\"]:disabled, "
        "QPushButton[themeRole=\"infToggle\"]:checked:disabled { background: @control_bg@; color: "
        "@disabled_text@; border-color: @border@; }\n"
        "QSlider { background: transparent; min-height: 20px; }\n"
        "QSlider::groove:horizontal { height: 6px; border-radius: 3px; background: @control_pressed@; }\n"
        "QSlider::sub-page:horizontal { height: 6px; border-radius: 3px; background: @accent@; }\n"
        "QSlider::add-page:horizontal { height: 6px; border-radius: 3px; background: @control_pressed@; "
        "}\n"
        "QSlider::handle:horizontal { width: 14px; height: 14px; margin: -4px 0; border-radius: 7px; "
        "background: @accent@; border: 2px solid @panel_bg@; }\n"
        "QSlider::handle:horizontal:hover { background: @text@; border: 2px solid @accent@; }\n"
        "QSlider::handle:horizontal:pressed { background: @accent@; border: 2px solid @text@; }\n"
        "QSlider::handle:horizontal:disabled { background: @disabled_text@; border-color: @panel_bg@; }\n"
        "QSlider::sub-page:horizontal:disabled { background: @disabled_text@; }\n"
        "QWidget:disabled { color: @disabled_text@; }\n"
        "QListWidget::item:selected, QTreeWidget::item:selected, QComboBox "
        "QAbstractItemView::item:selected, QMenu::item:selected { background: @selection_bg@; color: "
        "@selection_text@; }\n"
        "QPushButton:focus, QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, "
        "QListWidget:focus, QTreeWidget:focus, QTextEdit:focus { border: 2px solid @accent@; }\n"
        "QToolTip { background: @panel_bg@; color: @text@; border: 1px solid @border@; padding: 4px 6px; "
        "}\n"
        "QScrollBar:vertical { background: @panel_bg@; width: 10px; border-radius: 5px; }\n"
        "QScrollBar::handle:vertical { background: @control_hover@; min-height: 24px; border-radius: "
        "4px; border: 1px solid @border@; }\n"
        "QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }\n"
        "QLabel[themeRole=\"saved\"] { color: @success@; font-style: italic; }\n"
        "QLabel[themeRole=\"muted\"] { color: @muted_text@; }\n"
        "QLabel[themeRole=\"section\"] { color: @section_text@; font-weight: 600; padding-top: 4px; }\n"
        "QLabel[themeRole=\"cardTitle\"] { color: @section_text@; font-weight: 600; background: "
        "transparent; }\n"
        "QLabel[themeRole=\"badge\"] { color: @muted_text@; background: @control_bg@; border: 1px solid "
        "@border@; border-radius: 8px; padding: 1px 6px; font-size: 10px; }\n"
        "QWidget[themeRole=\"sysbar\"] { background: @sysbar_bg@; }\n"
        "QLabel[themeRole=\"sysbar\"] { color: @sysbar_text@; padding: 0 12px; }";
    const QString tmpl =
        QString::fromLatin1(theme.qualifiedId() == kSystemThemeId ? kSystemTemplate : kFullTemplate);
    QString css;
    css.reserve(tmpl.size() + 512);
    qsizetype pos = 0;
    while (true) {
        const qsizetype open = tmpl.indexOf(QLatin1Char('@'), pos);
        if (open < 0)
            break;
        const qsizetype close = tmpl.indexOf(QLatin1Char('@'), open + 1);
        css += QStringView(tmpl).mid(pos, open - pos);
        css += theme.colors.value(tmpl.mid(open + 1, close - open - 1));
        pos = close + 1;
    }
    css += QStringView(tmpl).mid(pos);
    return css;
}

ThemeCatalog::ThemeCatalog(QString builtinDir, QString userDir)
    : m_builtinDir(std::move(builtinDir)), m_userDir(std::move(userDir))
{
    reload();
}

QList<ThemeDefinition> ThemeCatalog::discover(const QString &dir, const QString &source)
{
    QList<QFileInfo> files = QDir(dir).entryInfoList({QStringLiteral("*.json")}, QDir::Files | QDir::Hidden);
    std::stable_sort(files.begin(), files.end(), [](const QFileInfo &a, const QFileInfo &b) {
        return a.fileName().toCaseFolded() < b.fileName().toCaseFolded();
    });
    if (files.size() > kMaxThemes)
        files = files.mid(0, kMaxThemes);
    QList<ThemeDefinition> result;
    QSet<QString> seen;
    for (const QFileInfo &fi : files) {
        try {
            if (fi.size() > kMaxThemeBytes)
                throw ThemeLoadError("file is larger than 64 KiB");
            QFile f(fi.absoluteFilePath());
            if (!f.open(QIODevice::ReadOnly))
                throw ThemeLoadError(f.errorString().toStdString());
            ThemeDefinition t = parseTheme(f.readAll(), source);
            if (seen.contains(t.id.toCaseFolded()))
                throw ThemeLoadError("duplicate id in theme directory");
            seen.insert(t.id.toCaseFolded());
            result << t;
        } catch (const ThemeLoadError &e) {
            m_errors << QStringLiteral("%1: %2").arg(fi.fileName(), QString::fromStdString(e.what()));
        }
    }
    return result;
}

void ThemeCatalog::reload()
{
    m_errors.clear();
    m_builtinIds.clear();
    QMap<QString, ThemeDefinition> themes;
    themes.insert(kSystemThemeId, emergencySystemTheme());
    for (const auto &t : discover(m_builtinDir, QStringLiteral("builtin"))) {
        m_builtinIds << t.id;
        themes.insert(t.qualifiedId(), t);
    }
    for (const auto &t : discover(m_userDir, QStringLiteral("user")))
        themes.insert(t.qualifiedId(), t);
    m_themes = themes;
}

QList<ThemeDefinition> ThemeCatalog::available() const
{
    QList<ThemeDefinition> list = m_themes.values();
    std::stable_sort(list.begin(), list.end(), [](const ThemeDefinition &a, const ThemeDefinition &b) {
        const bool ua = a.source != QLatin1String("builtin");
        const bool ub = b.source != QLatin1String("builtin");
        if (ua != ub)
            return !ua;
        return a.name.toCaseFolded() < b.name.toCaseFolded();
    });
    return list;
}

ThemeDefinition ThemeCatalog::get(const QString &qualifiedId) const
{
    return m_themes.value(qualifiedId, m_themes.value(kSystemThemeId));
}

bool ThemeCatalog::isValidBuiltinSet() const
{
    const QSet<QString> have(m_builtinIds.begin(), m_builtinIds.end());
    return have == QSet<QString>(kRequiredBuiltinIds.begin(), kRequiredBuiltinIds.end()) && m_errors.isEmpty();
}

QString ThemeCatalog::saveUserTheme(const ThemeDefinition &theme, const QString &replaceId)
{
    if (theme.source != QLatin1String("user"))
        throw ThemeLoadError("Only a user theme can be saved");
    const ThemeDefinition validated = parseTheme(themeToJson(theme), QStringLiteral("user"));
    if (!replaceId.isEmpty() && !idRe().match(replaceId).hasMatch())
        throw ThemeLoadError("Invalid replacement theme id");
    QDir().mkpath(m_userDir);
    const QString root = QFileInfo(m_userDir).canonicalFilePath();
    const QString canonicalTarget = root + QLatin1Char('/') + validated.id + QStringLiteral(".json");

    const QList<QFileInfo> files = QDir(root).entryInfoList({QStringLiteral("*.json")}, QDir::Files | QDir::Hidden);
    std::vector<std::pair<QString, ThemeDefinition>> existing;
    for (const QFileInfo &fi : files) {
        if (fi.isSymLink() || QFileInfo(fi.canonicalFilePath()).path() != root || fi.size() > kMaxThemeBytes)
            continue;
        QFile f(fi.absoluteFilePath());
        if (!f.open(QIODevice::ReadOnly))
            continue;
        try {
            existing.emplace_back(fi.absoluteFilePath(), parseTheme(f.readAll(), QStringLiteral("user")));
        } catch (const ThemeLoadError &) {
        }
    }
    QString replacement;
    if (!replaceId.isEmpty()) {
        for (const auto &[path, current] : existing)
            if (current.id.toCaseFolded() == replaceId.toCaseFolded()) {
                replacement = path;
                break;
            }
        if (replacement.isEmpty())
            throw ThemeLoadError("The user theme being edited no longer exists; reload themes");
    }
    for (const auto &[path, current] : existing) {
        if (current.id.toCaseFolded() != validated.id.toCaseFolded())
            continue;
        if (replacement.isEmpty() || path != replacement)
            throw ThemeLoadError("A user theme with id '" + validated.id.toStdString() + "' exists");
    }
    const QString target = replacement.isEmpty() ? canonicalTarget : replacement;
    if (replacement.isEmpty()) {
        if (QFileInfo::exists(target))
            throw ThemeLoadError("Theme file exists: " + target.toStdString());
        if (files.size() >= kMaxThemes)
            throw ThemeLoadError("Theme folder is limited to 128 files");
    }
    QString error;
    if (!writeFileAtomically(target, themeToJson(validated), !replacement.isEmpty(), &error))
        throw ThemeLoadError("Could not save theme: " + error.toStdString());
    reload();
    if (!m_themes.contains(validated.qualifiedId()) || !sameTheme(m_themes.value(validated.qualifiedId()), validated)) {
        // Roll back: restore the backup (replace) or remove the new file.
        if (!replacement.isEmpty() && QFileInfo::exists(target + QStringLiteral(".bak"))) {
            QFile::remove(target);
            QFile::rename(target + QStringLiteral(".bak"), target);
        } else if (replacement.isEmpty()) {
            QFile::remove(target);
        }
        reload();
        throw ThemeLoadError("Saved theme could not be loaded");
    }
    QFile::remove(target + QStringLiteral(".bak"));
    return target;
}

} // namespace autotuner::themes
