#include "gui/Widgets.h"

#include <QGridLayout>
#include <QLabel>
#include <QResizeEvent>

#include <algorithm>

namespace autotuner::gui {

ResponsiveSystemBar::ResponsiveSystemBar(const QList<QLabel *> &labels, QWidget *parent)
    : QWidget(parent), m_labels(labels), m_grid(new QGridLayout(this))
{
    m_grid->setContentsMargins(6, 2, 6, 2);
    m_grid->setHorizontalSpacing(12);
    m_grid->setVerticalSpacing(2);
    setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Preferred);
    for (QLabel *label : m_labels) {
        label->setWordWrap(true);
        label->setMinimumWidth(0);
        label->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Preferred);
    }
    reflow(int(m_labels.size()));
    setMinimumHeight(minimumSizeHint().height());
}

int ResponsiveSystemBar::singleRowWidth() const
{
    const QMargins m = m_grid->contentsMargins();
    const int spacing = std::max(0, m_grid->horizontalSpacing());
    int text = 0;
    for (const QLabel *label : m_labels)
        text += label->fontMetrics().horizontalAdvance(label->text());
    return m.left() + m.right() + text + spacing * std::max(0, int(m_labels.size()) - 1);
}

int ResponsiveSystemBar::columnsForWidth(int width) const
{
    const int n = std::max(1, int(m_labels.size()));
    if (width >= singleRowWidth())
        return n;
    if (width >= kCompactMinWidth)
        return std::min(2, n);
    return 1;
}

void ResponsiveSystemBar::reflow(int columns)
{
    const int n = std::max(1, int(m_labels.size()));
    columns = std::max(1, std::min(columns, n));
    if (columns == m_columns)
        return;
    for (QLabel *label : m_labels)
        m_grid->removeWidget(label);
    for (int i = 0; i < m_labels.size(); ++i)
        m_grid->addWidget(m_labels[i], i / columns, i % columns);
    for (int c = 0; c < n; ++c)
        m_grid->setColumnStretch(c, c < columns ? 1 : 0);
    m_columns = columns;
    m_grid->invalidate();
    updateGeometry();
}

int ResponsiveSystemBar::wrappedHeight(int width, int columns) const
{
    if (columns <= 0)
        columns = columnsForWidth(width);
    const QMargins m = m_grid->contentsMargins();
    const int hs = std::max(0, m_grid->horizontalSpacing());
    const int vs = std::max(0, m_grid->verticalSpacing());
    const int cell = std::max(1, (width - m.left() - m.right() - hs * std::max(0, columns - 1)) / columns);
    QList<int> rows;
    for (int start = 0; start < m_labels.size(); start += columns) {
        int h = 0;
        for (int i = start; i < std::min<int>(int(m_labels.size()), start + columns); ++i) {
            const QLabel *l = m_labels[i];
            h = std::max(h, l->hasHeightForWidth() ? l->heightForWidth(cell) : l->sizeHint().height());
        }
        rows << h;
    }
    int total = 0;
    for (int h : rows)
        total += h;
    return m.top() + m.bottom() + total + vs * std::max(0, int(rows.size()) - 1);
}

int ResponsiveSystemBar::heightForWidth(int width) const
{
    return wrappedHeight(std::max(1, width));
}

QSize ResponsiveSystemBar::sizeHint() const
{
    const int width = std::max(1, this->width());
    return QSize(0, wrappedHeight(width, columnsForWidth(width)));
}

QSize ResponsiveSystemBar::minimumSizeHint() const
{
    const QMargins m = m_grid->contentsMargins();
    int line = 0;
    for (const QLabel *l : m_labels)
        line = std::max(line, l->fontMetrics().height());
    return QSize(0, m.top() + m.bottom() + line);
}

void ResponsiveSystemBar::refreshLayout()
{
    reflow(columnsForWidth(std::max(0, width())));
    updateGeometry();
}

void ResponsiveSystemBar::resizeEvent(QResizeEvent *event)
{
    reflow(columnsForWidth(event->size().width()));
    QWidget::resizeEvent(event);
}

} // namespace autotuner::gui
