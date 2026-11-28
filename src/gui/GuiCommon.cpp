#include "gui/GuiCommon.h"

#include "core/AppPaths.h"
#include "gguf/MetadataCache.h"
#include "gguf/ModelScanner.h"
#include "gui/LanguageUi.h"
#include "gui/ThemeUi.h"
#include "localization/LanguagePack.h"
#include "settings/AppSettings.h"
#include "tuning/Placement.h"

#include <QApplication>
#include <QColor>
#include <QDateTime>
#include <QDesktopServices>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QMouseEvent>
#include <QPainter>
#include <QRegularExpression>
#include <QUrl>

#include <algorithm>

#ifndef AUTOTUNER_APP_VERSION
#  define AUTOTUNER_APP_VERSION "0.0.0"
#endif

namespace autotuner::gui {

QString settingTooltip(const QString &summary, const QString &technical)
{
    return l10n::settingTooltipHtml(summary, technical);
}

QString capabilityMarkers(const gguf::ModelEntry &entry)
{
    QStringList syms;
    if (entry.hasVision())
        syms << QString::fromUcs4(U"\U0001F441");
    if (entry.hasSpeculativeDraft())
        syms << QString::fromUcs4(U"⚡");
    if (entry.supportsThinking())
        syms << QString::fromUcs4(U"\U0001F9E0");
    if (entry.supportsToolUse())
        syms << QString::fromUcs4(U"\U0001F6E0");
    return syms.join(QLatin1Char(' '));
}

QString modelDisplayText(const gguf::ModelEntry &entry)
{
    const QString marks = capabilityMarkers(entry);
    const QString tail = QStringLiteral("  (%1 GB)").arg(tuning::pyFixed(entry.sizeGb(), 1));
    return marks.isEmpty() ? entry.name + tail : entry.name + QStringLiteral("  ") + marks + tail;
}

QString modelTooltip(const gguf::ModelEntry &entry, bool favorite, const std::function<QString(const QString &)> &translate)
{
    auto t = [&](const QString &s) { return translate ? translate(s) : s; };
    const QString state = favorite ? t(QStringLiteral("Favourite: click the star to remove it"))
                                   : t(QStringLiteral("Not a favourite: click the star to mark it"));
    QStringList lines{entry.name, QDir::toNativeSeparators(entry.path), QString(), QString::fromUtf8("★  ") + state};
    if (entry.mmproj)
        lines << QString::fromUcs4(U"\U0001F441  ") + t(QStringLiteral("Vision:")) + QLatin1Char(' ')
                     + QFileInfo(*entry.mmproj).fileName();
    if (entry.draft)
        lines << QString::fromUcs4(U"⚡  ") + t(QStringLiteral("Draft:")) + QLatin1Char(' ')
                     + QFileInfo(*entry.draft).fileName();
    if (entry.supportsThinking())
        lines << QString::fromUcs4(U"\U0001F9E0  ") + t(QStringLiteral("Thinking: the chat template emits <think>"));
    if (entry.supportsToolUse())
        lines << QString::fromUcs4(U"\U0001F6E0  ") + t(QStringLiteral("Tool use: the chat template supports tool_calls"));
    return lines.join(QLatin1Char('\n'));
}

QList<gguf::ModelEntry> sortModelEntries(const QList<gguf::ModelEntry> &entries, const QSet<QString> &favorites)
{
    const auto groups = gguf::groupEntries(entries);
    QStringList names = groups.keys();
    std::sort(names.begin(), names.end());
    QList<gguf::ModelEntry> ordered;
    for (const QString &g : names) {
        QList<gguf::ModelEntry> members = groups.value(g);
        std::stable_sort(members.begin(), members.end(), [](const gguf::ModelEntry &a, const gguf::ModelEntry &b) {
            return a.name.toLower() < b.name.toLower();
        });
        ordered << members;
    }
    std::stable_sort(ordered.begin(), ordered.end(), [&](const gguf::ModelEntry &a, const gguf::ModelEntry &b) {
        const bool fa = favorites.contains(settings::favoriteModelKey(a.path));
        const bool fb = favorites.contains(settings::favoriteModelKey(b.path));
        return fa && !fb;
    });
    return ordered;
}

QStringList modelFolderParts(const gguf::ModelEntry &entry, const QStringList &roots)
{
    const QString parent = settings::pyResolve(QFileInfo(entry.path).path());
    QStringList normalized;
    for (const QString &r : roots)
        normalized << settings::pyResolve(r);
    const QString parentKey = settings::normcase(parent);
    for (const QString &root : normalized) {
        const QString rootKey = settings::normcase(root);
        QString relative;
        if (parentKey == rootKey) {
            relative.clear();
        } else {
            QString prefix = rootKey;
            if (!prefix.endsWith(QLatin1Char('\\')) && !prefix.endsWith(QLatin1Char('/')))
                prefix += QDir::separator();
            if (!settings::normcase(parent + QDir::separator()).startsWith(settings::normcase(prefix)))
                continue;
            relative = parent.mid(prefix.size());
        }
        QStringList parts = relative.split(QRegularExpression(QStringLiteral("[\\\\/]")), Qt::SkipEmptyParts);
        if (normalized.size() > 1) {
            const QString label = QFileInfo(root).fileName().isEmpty() ? root : QFileInfo(root).fileName();
            int same = 0;
            for (const QString &c : normalized) {
                const QString l = QFileInfo(c).fileName().isEmpty() ? c : QFileInfo(c).fileName();
                if (l == label)
                    ++same;
            }
            parts.prepend(same > 1 ? root : label);
        }
        QStringList out;
        for (const QString &p : parts)
            if (!p.isEmpty() && p != QLatin1String("."))
                out << p;
        return out;
    }
    QStringList out;
    for (const QString &p : entry.group.split(QRegularExpression(QStringLiteral("[\\\\/]")), Qt::SkipEmptyParts))
        if (p != QLatin1String("."))
            out << p;
    return out;
}

QString cleanModelName(const QString &name)
{
    static const QRegularExpression quant(
        QStringLiteral("[-_]?(?:iq\\d+(?:_+[a-z\\d]+)*(?:[-_]\\d+[.\\d]*bpw)?|q\\d+(?:_+[a-z\\d]+)*|tf\\d+|bf16|f16|f32)$"),
        QRegularExpression::CaseInsensitiveOption);
    static const QRegularExpression distributor(QStringLiteral("[-_](?:ud|unsloth)$"),
                                                QRegularExpression::CaseInsensitiveOption);
    auto strip = [](QString s) {
        while (!s.isEmpty() && (s.front() == QLatin1Char('-') || s.front() == QLatin1Char('_')))
            s.remove(0, 1);
        while (!s.isEmpty() && (s.back() == QLatin1Char('-') || s.back() == QLatin1Char('_')))
            s.chop(1);
        return s;
    };
    QString clean = name;
    clean.replace(quant, QString());
    clean = strip(clean);
    clean.replace(distributor, QString());
    return strip(clean);
}

QString gpuShortLabel(const QString &name)
{
    // str.split(): any whitespace run
    static const QRegularExpression ws(QStringLiteral("\\s+"));
    const QStringList words = name.split(ws, Qt::SkipEmptyParts);
    for (auto it = words.crbegin(); it != words.crend(); ++it) {
        QString cleaned = *it;
        while (!cleaned.isEmpty() && QStringLiteral("()[]").contains(cleaned.front()))
            cleaned.remove(0, 1);
        while (!cleaned.isEmpty() && QStringLiteral("()[]").contains(cleaned.back()))
            cleaned.chop(1);
        bool digit = false;
        for (const QChar c : cleaned)
            if (c.isDigit())
                digit = true;
        if (!cleaned.isEmpty() && digit)
            return cleaned;
    }
    if (!words.isEmpty())
        return words.last();
    return name.trimmed();
}

std::optional<gguf::ModelEntry> makeDraftEntry(const QString &path, const QString &group)
{
    const QFileInfo fi(path);
    if (!fi.exists())
        return std::nullopt;
    gguf::ModelEntry e;
    e.path = path;
    const QString name = fi.fileName();
    const qsizetype dot = name.lastIndexOf(QLatin1Char('.'));
    e.name = dot > 0 ? name.left(dot) : name;
    e.group = group;
    e.sizeBytes = fi.size();
    e.metadata = gguf::MetadataCache::instance().read(path);
    return e;
}

std::optional<gguf::ModelEntry> findDraftModel(const gguf::ModelEntry &entry)
{
    if (!entry.draft)
        return std::nullopt;
    return makeDraftEntry(*entry.draft, entry.group);
}

QString drafterProfileKey(const std::optional<QString> &value)
{
    if (!value)
        return settings::kNoDrafterKey;
    const QString text = value->trimmed();
    if (text.isEmpty() || text == settings::kDraftNoneSentinel)
        return settings::kNoDrafterKey;
    if (text == settings::kDraftEmbeddedSentinel)
        return settings::kEmbeddedDrafterKey;
    const QFileInfo fi(text);
    const qint64 size = fi.exists() ? fi.size() : 0;
    return QStringLiteral("external:%1|%2").arg(fi.fileName().toCaseFolded()).arg(std::max<qint64>(0, size));
}

bool openLocalFolder(const QString &path)
{
    return QDesktopServices::openUrl(QUrl::fromLocalFile(settings::pyResolve(path)));
}

std::optional<QString> prepareApplicationLog()
{
    const QString dir = settings::pyResolve(appDataDir() + QStringLiteral("/logs"));
    const QString path = dir + QStringLiteral("/autotuner-app.log");
    if (!QDir().mkpath(dir))
        return std::nullopt;
    QFileInfo fi(path);
    if (fi.exists() && fi.size() > 4 * 1024 * 1024) {
        QFile::remove(path + QStringLiteral(".1"));
        QFile::rename(path, path + QStringLiteral(".1"));
    }
    QFile f(path);
    if (!f.open(QIODevice::Append | QIODevice::Text))
        return std::nullopt;
    f.write(QStringLiteral("\n=== AutoTuner v%1 GUI %2 ===\n")
                .arg(QStringLiteral(AUTOTUNER_APP_VERSION),
                     QDateTime::currentDateTime().toString(Qt::ISODate))
                .toUtf8());
    return QDir::toNativeSeparators(path);
}

QRect FavoriteStarDelegate::starRect(const QStyleOptionViewItem &option)
{
    return QRect(option.rect.left() + 3, option.rect.top(), 24, option.rect.height());
}

QRect FavoriteStarDelegate::textRect(const QStyleOptionViewItem &option)
{
    return option.rect.adjusted(31, 0, 0, 0);
}

void FavoriteStarDelegate::paint(QPainter *painter, const QStyleOptionViewItem &option, const QModelIndex &index) const
{
    if (!index.data(Qt::UserRole).isValid()) {
        QStyledItemDelegate::paint(painter, option, index);
        return;
    }
    QStyleOptionViewItem textOption(option);
    textOption.rect = textRect(option);
    if (option.state & QStyle::State_Selected)
        painter->fillRect(option.rect, option.palette.highlight());
    QStyledItemDelegate::paint(painter, textOption, index);
    const bool favorite = index.data(kFavoriteRole).toBool();
    painter->save();
    QFont font = painter->font();
    font.setBold(favorite);
    if (font.pointSizeF() > 0)
        font.setPointSizeF(std::max(13.0, font.pointSizeF()));
    painter->setFont(font);
    const ThemeManager *manager = ThemeManager::instance();
    painter->setPen(QColor(manager ? manager->favoriteColor(favorite) : QStringLiteral("#777777")));
    painter->drawText(starRect(option), Qt::AlignCenter, QString::fromUtf8("★"));
    painter->restore();
}

bool FavoriteStarDelegate::editorEvent(QEvent *event, QAbstractItemModel *model, const QStyleOptionViewItem &option,
                                       const QModelIndex &index)
{
    if (event->type() == QEvent::MouseButtonRelease) {
        auto *me = static_cast<QMouseEvent *>(event);
        if (me->button() == Qt::LeftButton && starRect(option).contains(me->position().toPoint())) {
            const QVariant v = index.data(Qt::UserRole);
            if (v.isValid()) {
                emit favoriteToggled(v.value<gguf::ModelEntry>(), !index.data(kFavoriteRole).toBool());
                return true;
            }
        }
    }
    return QStyledItemDelegate::editorEvent(event, model, option, index);
}

} // namespace autotuner::gui
