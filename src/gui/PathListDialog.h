#pragma once
// Port of qt_launcher._PathListDialog: manage several folder roots, each
// enabled or disabled, with Add/Edit/Remove and an "Enable all" master box.

#include "settings/AppSettings.h"

#include <QDialog>

class QCheckBox;
class QListWidget;
class QPushButton;

namespace autotuner::gui {

class PathListDialog : public QDialog {
    Q_OBJECT
public:
    PathListDialog(QWidget *parent, const QString &title, const QList<settings::PathEnabled> &paths,
                   const QString &pickTitle);
    QList<settings::PathEnabled> paths() const;

private:
    void appendItem(const QString &path, bool enabled = true);
    std::optional<QString> pickDirectory(const std::optional<QString> &start);
    void addPath();
    void editPath();
    void removePath();
    void toggleAll(bool checked);
    void syncMaster();
    void dedupeItems();

    QString m_pickTitle;
    bool m_updatingMaster = false;
    QCheckBox *m_master = nullptr;
    QListWidget *m_list = nullptr;
};

} // namespace autotuner::gui
