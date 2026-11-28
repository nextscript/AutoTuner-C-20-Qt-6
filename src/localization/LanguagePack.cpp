#include "localization/LanguagePack.h"

#include "core/AppPaths.h"
#include "core/PyCompat.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QRegularExpression>
#include <QTemporaryFile>

#include <algorithm>

namespace autotuner::l10n {

namespace {

constexpr qint64 kMaxPackBytes = 2 * 1024 * 1024;
constexpr int kMaxStrings = 2000;
constexpr int kMaxProfileNotes = 500;
constexpr int kMaxNoteChars = 20000;

const QRegularExpression &idRe()
{
    static const QRegularExpression re(QStringLiteral("^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$"));
    return re;
}
const QRegularExpression &profileNoteKeyRe()
{
    static const QRegularExpression re(QStringLiteral("^[A-Za-z0-9_][A-Za-z0-9._-]{0,127}\\.ya?ml$"));
    return re;
}

bool equalsOne(const Json *v)
{
    if (v == nullptr)
        return false;
    if (v->is_boolean())
        return v->get<bool>();
    if (v->is_number_integer() || v->is_number_unsigned())
        return py::toInt(*v).value_or(0) == 1;
    if (v->is_number_float())
        return v->get<double>() == 1.0;
    return false;
}

// Python len(str) counts code points.
qsizetype pyLen(const QString &s)
{
    qsizetype n = 0;
    for (qsizetype i = 0; i < s.size(); ++i) {
        if (s.at(i).isHighSurrogate() && i + 1 < s.size() && s.at(i + 1).isLowSurrogate())
            ++i;
        ++n;
    }
    return n;
}

QString htmlEscape(const QString &s)
{
    QString out;
    out.reserve(s.size());
    for (const QChar c : s) {
        switch (c.unicode()) {
        case '&': out += QStringLiteral("&amp;"); break;
        case '<': out += QStringLiteral("&lt;"); break;
        case '>': out += QStringLiteral("&gt;"); break;
        case '"': out += QStringLiteral("&quot;"); break;
        case '\'': out += QStringLiteral("&#x27;"); break;
        default: out += c;
        }
    }
    return out;
}

QString htmlUnescape(const QString &s)
{
    static const QRegularExpression entity(QStringLiteral("&(#[0-9]+|#[xX][0-9a-fA-F]+|amp|lt|gt|quot|apos|nbsp);"));
    QString out;
    qsizetype last = 0;
    auto it = entity.globalMatch(s);
    while (it.hasNext()) {
        const auto m = it.next();
        out += s.mid(last, m.capturedStart() - last);
        const QString e = m.captured(1);
        if (e == QLatin1String("amp")) out += QLatin1Char('&');
        else if (e == QLatin1String("lt")) out += QLatin1Char('<');
        else if (e == QLatin1String("gt")) out += QLatin1Char('>');
        else if (e == QLatin1String("quot")) out += QLatin1Char('"');
        else if (e == QLatin1String("apos")) out += QLatin1Char('\'');
        else if (e == QLatin1String("nbsp")) out += QChar(0xA0);
        else {
            bool ok = false;
            const uint cp = (e.size() > 1 && (e.at(1) == QLatin1Char('x') || e.at(1) == QLatin1Char('X')))
                                ? e.mid(2).toUInt(&ok, 16)
                                : e.mid(1).toUInt(&ok, 10);
            if (ok && cp > 0 && cp <= 0x10FFFF) {
                const char32_t c32 = char32_t(cp);
                out += QString::fromUcs4(&c32, 1);
            } else {
                out += m.captured(0);
            }
        }
        last = m.capturedEnd();
    }
    out += s.mid(last);
    return out;
}

QString tooltipHtmlToText(const QString &fragment)
{
    QString t = fragment;
    t.replace(QStringLiteral("<br>"), QStringLiteral("\n"));
    return htmlUnescape(t);
}

QList<QFileInfo> jsonFilesSorted(const QString &dir)
{
    QList<QFileInfo> files = QDir(dir).entryInfoList({QStringLiteral("*.json")}, QDir::Files | QDir::Hidden);
    std::stable_sort(files.begin(), files.end(), [](const QFileInfo &a, const QFileInfo &b) {
        return a.fileName().toCaseFolded() < b.fileName().toCaseFolded();
    });
    return files;
}

} // namespace

QString settingTooltipHtml(const QString &summary, const QString &technical, const QString &summaryLabel,
                           const QString &technicalLabel)
{
    QString summaryHtml = htmlEscape(summary);
    summaryHtml.replace(QLatin1Char('\n'), QStringLiteral("<br>"));
    QString technicalHtml = htmlEscape(technical);
    technicalHtml.replace(QLatin1Char('\n'), QStringLiteral("<br>"));
    return QStringLiteral("<html><body style='max-width:520px'>") + QStringLiteral("<p><b>") + htmlEscape(summaryLabel)
           + QStringLiteral("</b> ") + summaryHtml + QStringLiteral("</p>") + QStringLiteral("<p><b>")
           + htmlEscape(technicalLabel) + QStringLiteral("</b> ") + technicalHtml + QStringLiteral("</p>")
           + QStringLiteral("</body></html>");
}

LanguagePack readLanguagePack(const QString &path, const QString &source)
{
    QFile file(path);
    if (!file.exists() || !file.open(QIODevice::ReadOnly))
        throw LanguagePackError("could not read JSON: " + file.errorString().toStdString());
    if (file.size() > kMaxPackBytes)
        throw LanguagePackError("language pack is larger than 2 MiB");
    const QByteArray bytes = file.readAll();
    // Python reads with encoding="utf-8" (a BOM would be a JSON error there).
    Json payload = Json::parse(bytes.constData(), bytes.constData() + bytes.size(), nullptr, false);
    if (payload.is_discarded())
        throw LanguagePackError("could not read JSON: invalid JSON");
    if (!payload.is_object())
        throw LanguagePackError("top-level value must be an object");
    if (!equalsOne(py::get(payload, "schema_version")))
        throw LanguagePackError("schema_version must be 1");

    const Json *id = py::get(payload, "id");
    if (id == nullptr || !id->is_string() || !idRe().match(py::q(id->get<std::string>())).hasMatch())
        throw LanguagePackError("id must start with a letter or digit and contain only letters, digits, dots, "
                                "underscores, or hyphens");
    const Json *name = py::get(payload, "name");
    if (name == nullptr || !name->is_string() || py::q(name->get<std::string>()).trimmed().isEmpty()
        || pyLen(py::q(name->get<std::string>()).trimmed()) > 80)
        throw LanguagePackError("name must be a non-empty string up to 80 characters");
    const Json *localeV = py::get(payload, "locale");
    const Json locale = localeV == nullptr ? *id : *localeV;
    if (!locale.is_string() || py::q(locale.get<std::string>()).trimmed().isEmpty()
        || pyLen(py::q(locale.get<std::string>()).trimmed()) > 40)
        throw LanguagePackError("locale must be a non-empty string up to 40 characters");

    const Json *rawStrings = py::get(payload, "strings");
    if (rawStrings == nullptr || !rawStrings->is_object())
        throw LanguagePackError("strings must be an object");
    if (rawStrings->size() > size_t(kMaxStrings))
        throw LanguagePackError("strings may contain at most 2000 entries");

    LanguagePack pack;
    for (auto it = rawStrings->begin(); it != rawStrings->end(); ++it) {
        const QString key = py::q(it.key());
        if (key.isEmpty() || pyLen(key) > 10000)
            throw LanguagePackError("every translation key must be a non-empty string");
        if (!it.value().is_string() || it.value().get_ref<const std::string &>().empty()
            || pyLen(py::q(it.value().get<std::string>())) > 10000)
            throw LanguagePackError("translation for '" + it.key() + "' must be a non-empty string");
        pack.strings.insert(key, py::q(it.value().get<std::string>()));
    }

    const Json *rawNotes = py::get(payload, "profile_notes");
    if (rawNotes != nullptr && !rawNotes->is_null()) {
        if (!rawNotes->is_object())
            throw LanguagePackError("profile_notes must be an object");
        if (rawNotes->size() > size_t(kMaxProfileNotes))
            throw LanguagePackError("profile_notes may contain at most 500 entries");
        for (auto it = rawNotes->begin(); it != rawNotes->end(); ++it) {
            const QString key = py::q(it.key());
            if (!profileNoteKeyRe().match(key).hasMatch())
                throw LanguagePackError("every profile_notes key must be a profile file name such as 'gemma-4.yaml'");
            if (!it.value().is_string() || py::q(it.value().get<std::string>()).trimmed().isEmpty())
                throw LanguagePackError("profile note for '" + it.key() + "' must be a non-empty string");
            const QString value = py::q(it.value().get<std::string>());
            if (pyLen(value) > kMaxNoteChars)
                throw LanguagePackError("profile note for '" + it.key() + "' exceeds 20000 characters");
            pack.profileNotes.insert(key, value.trimmed());
        }
    }

    pack.id = py::q(id->get<std::string>());
    pack.name = py::q(name->get<std::string>()).trimmed();
    pack.locale = py::q(locale.get<std::string>()).trimmed();
    pack.source = source;
    pack.path = path;
    return pack;
}

LanguageCatalog::LanguageCatalog(QString builtinDir, QString userDir)
    : m_builtinDir(std::move(builtinDir)), m_userDir(std::move(userDir))
{
    reload();
}

void LanguageCatalog::reload()
{
    QMap<QString, LanguagePack> packs;
    QStringList errors;
    for (const auto &[source, root] : {std::pair{QStringLiteral("builtin"), m_builtinDir},
                                       std::pair{QStringLiteral("user"), m_userDir}}) {
        for (const QFileInfo &fi : jsonFilesSorted(root)) {
            try {
                LanguagePack pack = readLanguagePack(fi.absoluteFilePath(), source);
                const QString qualified = pack.qualifiedId();
                if (packs.contains(qualified)) {
                    errors << QStringLiteral("%1: duplicate language id %2").arg(fi.fileName(), qualified);
                    continue;
                }
                packs.insert(qualified, pack);
            } catch (const LanguagePackError &e) {
                errors << QStringLiteral("%1: %2").arg(fi.fileName(), QString::fromStdString(e.what()));
            }
        }
    }
    if (!packs.contains(kDefaultLanguageId)) {
        errors << QStringLiteral("required default pack '%1' is missing or invalid; falling back to built-in English "
                                 "source text")
                      .arg(kDefaultLanguageId);
        LanguagePack fallback;
        fallback.id = QStringLiteral("en-GB");
        fallback.name = QStringLiteral("English (UK)");
        fallback.locale = QStringLiteral("en-GB");
        fallback.source = QStringLiteral("builtin");
        fallback.path = m_builtinDir + QStringLiteral("/01-en-GB.json");
        packs.insert(kDefaultLanguageId, fallback);
    }
    m_packs = packs;
    m_errors = errors;
    if (!m_packs.contains(m_currentId))
        m_currentId = kDefaultLanguageId;
}

QList<LanguagePack> LanguageCatalog::available() const
{
    QList<LanguagePack> builtins;
    QList<LanguagePack> users;
    for (const auto &p : m_packs)
        (p.source == QLatin1String("builtin") ? builtins : users).append(p);
    std::stable_sort(builtins.begin(), builtins.end(), [](const LanguagePack &a, const LanguagePack &b) {
        return QFileInfo(a.path).fileName().toCaseFolded() < QFileInfo(b.path).fileName().toCaseFolded();
    });
    std::stable_sort(users.begin(), users.end(), [](const LanguagePack &a, const LanguagePack &b) {
        return a.name.toCaseFolded() < b.name.toCaseFolded();
    });
    return builtins + users;
}

const LanguagePack &LanguageCatalog::current() const
{
    auto it = m_packs.constFind(m_currentId);
    return it != m_packs.constEnd() ? *it : *m_packs.constFind(kDefaultLanguageId);
}

QString LanguageCatalog::select(const QString &qualifiedId)
{
    m_currentId = m_packs.contains(qualifiedId) ? qualifiedId : kDefaultLanguageId;
    return m_currentId;
}

QString LanguageCatalog::translate(const QString &source) const
{
    if (source.isEmpty())
        return source;
    return current().strings.value(source, source);
}

QString LanguageCatalog::translateLine(const QString &line, const QHash<QString, QString> &strings)
{
    if (line.isEmpty())
        return line;
    if (auto it = strings.constFind(line); it != strings.constEnd())
        return *it;
    const QString stripped = line.trimmed();
    if (auto it = strings.constFind(stripped); it != strings.constEnd()) {
        QString out = line;
        const qsizetype idx = out.indexOf(stripped);
        if (idx >= 0)
            out.replace(idx, stripped.size(), *it);
        return out;
    }
    static const QRegularExpression bullet(QStringLiteral("^(?<prefix>\\s*[•\\-\\*]\\s+[^:]{1,40}:\\s+)(?<rest>.+)$"));
    if (const auto m = bullet.match(line); m.hasMatch()) {
        if (auto it = strings.constFind(m.captured(QStringLiteral("rest"))); it != strings.constEnd())
            return m.captured(QStringLiteral("prefix")) + *it;
    }
    static const QRegularExpression prefixed(QStringLiteral("^(?<prefix>[^:\\n]{1,60}:)\\s+(?<rest>.+)$"));
    if (const auto m = prefixed.match(line); m.hasMatch()) {
        const QString prefix = m.captured(QStringLiteral("prefix"));
        const QString rest = m.captured(QStringLiteral("rest"));
        const auto tp = strings.constFind(prefix);
        const auto tr = strings.constFind(rest);
        if (tp != strings.constEnd() || tr != strings.constEnd())
            return (tp != strings.constEnd() ? *tp : prefix) + QLatin1Char(' ')
                   + (tr != strings.constEnd() ? *tr : rest);
    }
    return line;
}

QString LanguageCatalog::translateText(const QString &text) const
{
    if (text.isEmpty())
        return text;
    const auto &strings = current().strings;
    if (auto it = strings.constFind(text); it != strings.constEnd())
        return *it;
    if (!text.contains(QLatin1Char('\n')))
        return translateLine(text, strings);
    QStringList lines = text.split(QLatin1Char('\n'));
    for (QString &l : lines)
        l = translateLine(l, strings);
    return lines.join(QLatin1Char('\n'));
}

QString LanguageCatalog::translateTooltip(const QString &text) const
{
    if (text.isEmpty())
        return text;
    static const QRegularExpression re(QStringLiteral("^<html><body style='max-width:520px'>"
                                                      "<p><b>(?<summary_label>[^<]*)</b> (?<summary>.*?)</p>"
                                                      "<p><b>(?<technical_label>[^<]*)</b> (?<technical>.*?)</p>"
                                                      "</body></html>(?<suffix>.*)$"),
                                       QRegularExpression::DotMatchesEverythingOption);
    const auto m = re.match(text);
    if (!m.hasMatch())
        return translateText(text);
    const QString summary = translateText(tooltipHtmlToText(m.captured(QStringLiteral("summary"))));
    const QString technical = translateText(tooltipHtmlToText(m.captured(QStringLiteral("technical"))));
    QString rebuilt = settingTooltipHtml(summary, technical, translate(m.captured(QStringLiteral("summary_label"))),
                                         translate(m.captured(QStringLiteral("technical_label"))));
    const QString suffix = m.captured(QStringLiteral("suffix"));
    if (!suffix.isEmpty()) {
        QStringList parts = suffix.split(QStringLiteral("<br>"));
        for (QString &p : parts)
            p = p.isEmpty() ? QString() : htmlEscape(translateText(htmlUnescape(p)));
        rebuilt += parts.join(QStringLiteral("<br>"));
    }
    return rebuilt;
}

QString LanguageCatalog::profileNotes(const QString &sourceFile, const QString &fallback) const
{
    if (!sourceFile.isEmpty()) {
        const QString t = current().profileNotes.value(sourceFile);
        if (!t.isEmpty())
            return t;
        auto en = m_packs.constFind(kDefaultLanguageId);
        if (en != m_packs.constEnd()) {
            const QString e = en->profileNotes.value(sourceFile);
            if (!e.isEmpty())
                return e;
        }
    }
    return fallback;
}

LanguagePack LanguageCatalog::importPack(const QString &sourcePath, bool replace)
{
    const LanguagePack pack = readLanguagePack(sourcePath, QStringLiteral("user"));
    const QString destination = m_userDir + QLatin1Char('/') + pack.id + QStringLiteral(".json");
    const bool samePath = QFileInfo(sourcePath).absoluteFilePath() == QFileInfo(destination).absoluteFilePath();
    if (QFileInfo::exists(destination) && !samePath && !replace)
        throw LanguagePackExists("destination exists: " + destination.toStdString());
    QDir().mkpath(m_userDir);
    if (!samePath) {
        QFile src(sourcePath);
        if (!src.open(QIODevice::ReadOnly))
            throw LanguagePackError("could not read source pack");
        const QByteArray bytes = src.readAll();
        // Validate the exact staged bytes before replacing an existing pack.
        QTemporaryFile staged(m_userDir + QStringLiteral("/.%1.XXXXXX.tmp").arg(pack.id));
        if (!staged.open() || staged.write(bytes) != bytes.size())
            throw LanguagePackError("could not stage language pack");
        staged.flush();
        readLanguagePack(staged.fileName(), QStringLiteral("user"));
        staged.close();
        QString error;
        if (!writeFileAtomically(destination, bytes, false, &error))
            throw LanguagePackError(error.toStdString());
    }
    reload();
    const QString qualified = QStringLiteral("user:") + pack.id;
    if (!m_packs.contains(qualified))
        throw LanguagePackError("imported pack could not be reloaded");
    return m_packs.value(qualified);
}

QString LanguageCatalog::ensureCustomTemplate()
{
    QDir().mkpath(m_userDir);
    const QString destination = m_userDir + QStringLiteral("/custom-language-template.json");
    if (QFileInfo::exists(destination))
        return destination;
    const LanguagePack &english = m_packs[kDefaultLanguageId];
    // Preserve the English file's key order by re-reading it as ordered JSON.
    Json strings = Json::object();
    Json notes = Json::object();
    QFile f(english.path);
    if (f.open(QIODevice::ReadOnly)) {
        const QByteArray bytes = f.readAll();
        Json src = Json::parse(bytes.constData(), bytes.constData() + bytes.size(), nullptr, false);
        if (src.is_object()) {
            if (const Json *s = py::get(src, "strings"); s && s->is_object())
                strings = *s;
            if (const Json *n = py::get(src, "profile_notes"); n && n->is_object())
                for (auto it = n->begin(); it != n->end(); ++it)
                    notes[it.key()] = py::s(py::q(it.value().get<std::string>()).trimmed());
        }
    }
    Json payload = Json::object();
    payload["schema_version"] = kLanguagePackSchema;
    payload["id"] = "my-language";
    payload["name"] = "My language";
    payload["locale"] = "xx-XX";
    payload["strings"] = strings;
    payload["profile_notes"] = notes;
    const std::string text = payload.dump(2, ' ', false) + "\n";
    writeFileAtomically(destination, QByteArray::fromStdString(text));
    return destination;
}

} // namespace autotuner::l10n
