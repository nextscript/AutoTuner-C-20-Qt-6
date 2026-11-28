#include "gui/PathListDialog.h"

#include "core/AppPaths.h"
#include "gui/GuiCommon.h"
#include "gui/LanguageUi.h"

#include <QCheckBox>
#include <QDialogButtonBox>
#include <QDir>
#include <QFileDialog>
#include <QHBoxLayout>
#include <QListWidget>
#include <QPushButton>
#include <QSet>
#include <QVBoxLayout>

namespace autotuner::gui {

PathListDialog::PathListDialog(QWidget *parent, const QString &title, const QList<settings::PathEnabled> &paths,
                               const QString &pickTitle)
    : QDialog(parent), m_pickTitle(pickTitle)
{
    setWindowTitle(title);
    resize(720, 420);
    auto *layout = new QVBoxLayout(this);
    m_master = new QCheckBox(QStringLiteral("Enable all"));
    m_master->setToolTip(settingTooltip(
        QStringLiteral("Includes or excludes every saved folder from scanning in one step."),
        QStringLiteral("This toggles each list item's enabled state without deleting its path. Only enabled roots are "
                       "searched; pressing Cancel discards the dialog changes, while OK persists the resulting path/state "
                       "pairs.")));
    connect(m_master, &QCheckBox::toggled, this, &PathListDialog::toggleAll);
    layout->addWidget(m_master);

    m_list = new QListWidget;
    m_list->setToolTip(settingTooltip(
        QStringLiteral("Lists saved folders. Check a folder to scan it, or uncheck it to keep the path saved but "
                       "temporarily ignore it."),
        QStringLiteral("Paths are normalized and duplicate roots are removed. Model folders are scanned recursively for "
                       "GGUF files; llama-build roots are scanned for runnable platform-compatible server binaries.")));
    connect(m_list, &QListWidget::itemChanged, this, [this] { syncMaster(); });
    layout->addWidget(m_list, 1);

    auto *row = new QHBoxLayout;
    auto *add = new QPushButton(QStringLiteral("Add…"));
    auto *edit = new QPushButton(QStringLiteral("Edit…"));
    auto *remove = new QPushButton(QStringLiteral("Remove"));
    add->setToolTip(settingTooltip(
        QStringLiteral("Adds another folder to this list and enables it immediately."),
        QStringLiteral("The selected directory is resolved to an absolute path, deduplicated against existing entries, "
                       "and persisted only after OK is pressed.")));
    edit->setToolTip(settingTooltip(
        QStringLiteral("Replaces the selected entry with a different folder."),
        QStringLiteral("The replacement keeps the item's enabled state, stores a resolved absolute path, and removes any "
                       "duplicate created by the change.")));
    remove->setToolTip(settingTooltip(
        QStringLiteral("Removes the selected folder from the saved list."),
        QStringLiteral("This removes only AutoTuner's path entry; it never deletes the folder, models, llama.cpp build, "
                       "or any files on disk.")));
    connect(add, &QPushButton::clicked, this, &PathListDialog::addPath);
    connect(edit, &QPushButton::clicked, this, &PathListDialog::editPath);
    connect(remove, &QPushButton::clicked, this, &PathListDialog::removePath);
    row->addWidget(add);
    row->addWidget(edit);
    row->addWidget(remove);
    row->addStretch();
    layout->addLayout(row);

    auto *box = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
    connect(box, &QDialogButtonBox::accepted, this, &QDialog::accept);
    connect(box, &QDialogButtonBox::rejected, this, &QDialog::reject);
    layout->addWidget(box);

    for (const auto &[path, enabled] : paths)
        appendItem(path, enabled);
    syncMaster();
}

void PathListDialog::appendItem(const QString &path, bool enabled)
{
    auto *item = new QListWidgetItem(settings::pathStr(path));
    item->setFlags(item->flags() | Qt::ItemIsUserCheckable);
    item->setCheckState(enabled ? Qt::Checked : Qt::Unchecked);
    item->setData(Qt::UserRole, path);
    m_list->addItem(item);
}

std::optional<QString> PathListDialog::pickDirectory(const std::optional<QString> &start)
{
    const QString dir = start ? *start : pyHome();
    const QString folder = QFileDialog::getExistingDirectory(this, m_pickTitle, dir);
    if (folder.isEmpty())
        return std::nullopt;
    return settings::pyResolve(folder);
}

void PathListDialog::addPath()
{
    if (const auto selected = pickDirectory(std::nullopt)) {
        appendItem(*selected, true);
        dedupeItems();
        syncMaster();
    }
}

void PathListDialog::editPath()
{
    QListWidgetItem *item = m_list->currentItem();
    if (!item)
        return;
    const QVariant current = item->data(Qt::UserRole);
    const QString start = current.isValid() ? current.toString() : item->text();
    const auto selected = pickDirectory(start);
    if (!selected)
        return;
    item->setText(settings::pathStr(*selected));
    item->setData(Qt::UserRole, *selected);
    dedupeItems();
    syncMaster();
}

void PathListDialog::removePath()
{
    const int row = m_list->currentRow();
    if (row >= 0) {
        delete m_list->takeItem(row);
        syncMaster();
    }
}

void PathListDialog::toggleAll(bool checked)
{
    if (m_updatingMaster)
        return;
    for (int i = 0; i < m_list->count(); ++i)
        m_list->item(i)->setCheckState(checked ? Qt::Checked : Qt::Unchecked);
}

void PathListDialog::syncMaster()
{
    const int total = m_list->count();
    int enabled = 0;
    for (int i = 0; i < total; ++i)
        if (m_list->item(i)->checkState() == Qt::Checked)
            ++enabled;
    m_updatingMaster = true;
    m_master->setChecked(total > 0 && enabled == total);
    if (total == 0)
        m_master->setText(gui::tr(QStringLiteral("Enable all")));
    else if (enabled == total)
        m_master->setText(QStringLiteral("%1 (%2/%3)").arg(gui::tr(QStringLiteral("All enabled"))).arg(enabled).arg(total));
    else if (enabled == 0)
        m_master->setText(QStringLiteral("%1 (0/%2)").arg(gui::tr(QStringLiteral("All disabled"))).arg(total));
    else
        m_master->setText(
            QStringLiteral("%1 (%2/%3)").arg(gui::tr(QStringLiteral("Partially enabled"))).arg(enabled).arg(total));
    m_updatingMaster = false;
}

void PathListDialog::dedupeItems()
{
    QSet<QString> seen;
    for (int i = m_list->count() - 1; i >= 0; --i) {
        QListWidgetItem *item = m_list->item(i);
        const QString key = settings::normcase(settings::pyResolve(item->data(Qt::UserRole).toString()));
        if (seen.contains(key))
            delete m_list->takeItem(i);
        else
            seen.insert(key);
    }
}

QList<settings::PathEnabled> PathListDialog::paths() const
{
    QList<settings::PathEnabled> out;
    for (int i = 0; i < m_list->count(); ++i) {
        const QListWidgetItem *item = m_list->item(i);
        const QVariant p = item->data(Qt::UserRole);
        out.append({p.isValid() ? p.toString() : item->text(), item->checkState() == Qt::Checked});
    }
    return out;
}

} // namespace autotuner::gui
