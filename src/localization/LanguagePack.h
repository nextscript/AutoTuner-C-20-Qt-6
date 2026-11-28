#pragma once
// Port of localization.py (widget-independent part): JSON language packs,
// strict validation, English fallback and line-level translation.

#include <QHash>
#include <QList>
#include <QMap>
#include <QString>
#include <QStringList>

#include <optional>
#include <stdexcept>

namespace autotuner::l10n {

inline constexpr int kLanguagePackSchema = 1;
inline const QString kDefaultLanguageId = QStringLiteral("builtin:en-GB");

struct LanguagePackError : std::runtime_error {
    using std::runtime_error::runtime_error;
};
// Python FileExistsError from import_pack(replace=False).
struct LanguagePackExists : LanguagePackError {
    using LanguagePackError::LanguagePackError;
};

struct LanguagePack {
    QString id;
    QString name;
    QString locale;
    QHash<QString, QString> strings;
    QString source; // "builtin" or "user"
    QString path;
    QHash<QString, QString> profileNotes;
    QString qualifiedId() const { return source + QLatin1Char(':') + id; }
};

LanguagePack readLanguagePack(const QString &path, const QString &source); // throws LanguagePackError

QString settingTooltipHtml(const QString &summary, const QString &technical,
                           const QString &summaryLabel = QStringLiteral("In short:"),
                           const QString &technicalLabel = QStringLiteral("Technical details:"));

class LanguageCatalog {
public:
    LanguageCatalog(QString builtinDir, QString userDir);

    void reload();
    QList<LanguagePack> available() const;
    const LanguagePack &current() const;
    QString currentId() const { return m_currentId; }
    QString select(const QString &qualifiedId);
    QStringList errors() const { return m_errors; }
    const QMap<QString, LanguagePack> &packs() const { return m_packs; }

    QString translate(const QString &source) const;
    QString translateText(const QString &text) const;
    QString translateTooltip(const QString &text) const;
    QString profileNotes(const QString &sourceFile, const QString &fallback = {}) const;

    LanguagePack importPack(const QString &sourcePath, bool replace = false); // throws
    QString ensureCustomTemplate();
    QString userDir() const { return m_userDir; }

private:
    static QString translateLine(const QString &line, const QHash<QString, QString> &strings);

    QString m_builtinDir;
    QString m_userDir;
    QMap<QString, LanguagePack> m_packs;
    QStringList m_errors;
    QString m_currentId = kDefaultLanguageId;
};

} // namespace autotuner::l10n
