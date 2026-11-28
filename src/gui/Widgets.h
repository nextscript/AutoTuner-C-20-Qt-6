#pragma once
// Small custom widgets from qt_launcher.py: _ResponsiveSystemBar.

#include <QList>
#include <QWidget>

class QGridLayout;
class QLabel;

namespace autotuner::gui {

// Wraps hardware details without imposing their full text width on the window.
class ResponsiveSystemBar : public QWidget {
    Q_OBJECT
public:
    static constexpr int kCompactMinWidth = 640;

    explicit ResponsiveSystemBar(const QList<QLabel *> &labels, QWidget *parent = nullptr);
    int columnCount() const { return m_columns; }
    void refreshLayout();

    bool hasHeightForWidth() const override { return true; }
    int heightForWidth(int width) const override;
    QSize sizeHint() const override;
    QSize minimumSizeHint() const override;

protected:
    void resizeEvent(QResizeEvent *event) override;

private:
    int singleRowWidth() const;
    int columnsForWidth(int width) const;
    void reflow(int columns);
    int wrappedHeight(int width, int columns = 0) const;

    QList<QLabel *> m_labels;
    QGridLayout *m_grid = nullptr;
    int m_columns = 0;
};

} // namespace autotuner::gui
