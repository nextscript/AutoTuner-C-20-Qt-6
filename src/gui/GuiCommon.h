#pragma once
// Shared GUI helpers ported from qt_launcher.py: setting tooltips, model row
// text/tooltip/markers, ordering, folder hierarchy, draft helpers, the
// favourite-star delegate and small file-system helpers.

#include "gguf/ModelEntry.h"

#include <QMetaType>
#include <QSet>
#include <QString>
#include <QStringList>
#include <QStyledItemDelegate>

#include <functional>
#include <optional>

Q_DECLARE_METATYPE(autotuner::gguf::ModelEntry)

namespace autotuner::gui {

inline constexpr int kFavoriteRole = Qt::UserRole + 1;
inline constexpr int kTreePathRole = Qt::UserRole + 2;

// _setting_tooltip
QString settingTooltip(const QString &summary, const QString &technical);

// _capability_markers (GUI symbols)
QString capabilityMarkers(const gguf::ModelEntry &entry);
// _model_display_text
QString modelDisplayText(const gguf::ModelEntry &entry);
// _model_tooltip
QString modelTooltip(const gguf::ModelEntry &entry, bool favorite,
                     const std::function<QString(const QString &)> &translate = {});
// _sort_model_entries
QList<gguf::ModelEntry> sortModelEntries(const QList<gguf::ModelEntry> &entries, const QSet<QString> &favorites);
// _model_folder_parts
QStringList modelFolderParts(const gguf::ModelEntry &entry, const QStringList &roots);
// _clean_model_name
QString cleanModelName(const QString &name);
// MainWindow._gpu_short_label
QString gpuShortLabel(const QString &name);
// _make_draft_entry / _find_draft_model
std::optional<gguf::ModelEntry> makeDraftEntry(const QString &path, const QString &group);
std::optional<gguf::ModelEntry> findDraftModel(const gguf::ModelEntry &entry);
// _drafter_profile_key (value: none / sentinel string / path string)
QString drafterProfileKey(const std::optional<QString> &value);
// _open_local_folder
bool openLocalFolder(const QString &path);
// _prepare_application_log
std::optional<QString> prepareApplicationLog();

class FavoriteStarDelegate : public QStyledItemDelegate {
    Q_OBJECT
public:
    using QStyledItemDelegate::QStyledItemDelegate;
    void paint(QPainter *painter, const QStyleOptionViewItem &option, const QModelIndex &index) const override;
    bool editorEvent(QEvent *event, QAbstractItemModel *model, const QStyleOptionViewItem &option,
                     const QModelIndex &index) override;

signals:
    void favoriteToggled(const autotuner::gguf::ModelEntry &entry, bool favorite);

private:
    static QRect starRect(const QStyleOptionViewItem &option);
    static QRect textRect(const QStyleOptionViewItem &option);
};

} // namespace autotuner::gui
