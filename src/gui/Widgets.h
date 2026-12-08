#pragma once
// Small custom widgets from qt_launcher.py: _ResponsiveSystemBar, _ToggleSwitch,
// _SegmentedBar, _MemoryBreakdownWidget.

#include "hardware/HardwareTypes.h"
#include "tuning/TunedConfig.h"

#include <QAbstractSpinBox>
#include <QCheckBox>
#include <QFrame>
#include <QHash>
#include <QList>
#include <QWidget>

#include <optional>

class QGridLayout;
class QLabel;
class QPushButton;
class QSlider;

namespace autotuner::gui {

// _active_theme_colors: the colour roles of the active theme, derived from the
// palette for the system theme.
QHash<QString, QString> activeThemeColors(const QWidget *widget = nullptr);

// Pill ON/OFF switch; a QCheckBox in every other respect.
class ToggleSwitch : public QCheckBox {
    Q_OBJECT
public:
    explicit ToggleSwitch(const QString &text = QString(), QWidget *parent = nullptr);
    QSize sizeHint() const override;
    QSize minimumSizeHint() const override;

protected:
    bool hitButton(const QPoint &pos) const override;
    void enterEvent(QEnterEvent *event) override;
    void leaveEvent(QEvent *event) override;
    void paintEvent(QPaintEvent *event) override;

private:
    bool m_hovered = false;
};

// One rounded stacked-segment capacity bar with per-segment hover tips.
class SegmentedBar : public QWidget {
    Q_OBJECT
public:
    struct Segment {
        QString label;
        double gb = 0.0;
        QString color;
        QString detail;
    };
    explicit SegmentedBar(QWidget *parent = nullptr);
    void setData(const QList<Segment> &segments, double capacityGb, bool overflow = false);
    const QList<Segment> &segments() const { return m_segments; }
    double capacityGb() const { return m_capacityGb; }

protected:
    void paintEvent(QPaintEvent *event) override;
    void mouseMoveEvent(QMouseEvent *event) override;

private:
    struct Hit {
        double x0 = 0.0;
        double x1 = 0.0;
        QString tip;
    };
    QList<Segment> m_segments;
    double m_capacityGb = 0.0;
    bool m_overflow = false;
    QList<Hit> m_hits;
};

// Compact live VRAM / system RAM (or unified memory) usage card.
class MemoryBreakdownWidget : public QFrame {
    Q_OBJECT
public:
    explicit MemoryBreakdownWidget(QWidget *parent = nullptr);
    void clearDisplay();
    void updateMemory(const std::optional<tuning::TunedConfig> &cfg, const std::optional<hardware::SystemInfo> &system);
    SegmentedBar *vramBar() const { return m_barVram; }
    SegmentedBar *ramBar() const { return m_barRam; }

protected:
    void changeEvent(QEvent *event) override;

private:
    QLabel *m_lblVramTitle = nullptr;
    QLabel *m_lblVramVal = nullptr;
    QLabel *m_lblVramStatus = nullptr;
    SegmentedBar *m_barVram = nullptr;
    QWidget *m_ramWrap = nullptr;
    QLabel *m_lblRamTitle = nullptr;
    QLabel *m_lblRamVal = nullptr;
    QLabel *m_lblRamStatus = nullptr;
    SegmentedBar *m_barRam = nullptr;
    QLabel *m_lblLegend = nullptr;
    std::optional<tuning::TunedConfig> m_lastCfg;
    std::optional<hardware::SystemInfo> m_lastSys;
    bool m_updating = false;
};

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

// Horizontal slider paired with an existing QSpinBox / QDoubleSpinBox (upstream
// _SliderSpinRow). Linear integer ranges (large ones scaled to 1000 ticks),
// linear floating-point ranges, or a non-linear tick list (context sizes, batch
// sizes, think budget ...), plus an optional toggle pill for the special value
// ("All", "Auto", "Off", unlimited) that remembers the last finite value. The
// spin box stays the source of truth; the row follows its value, range and
// enabled state.
class SliderSpinRow : public QWidget {
    Q_OBJECT
public:
    struct Options {
        QList<int> steps;                    // empty: linear
        std::optional<double> specialValue;
        QString specialLabel;
        QString specialTooltip;
        bool specialAtEnd = false;
        std::optional<double> defaultRestore;
        int spinWidth = 112;
        int stepAlign = 1;
    };

    explicit SliderSpinRow(QAbstractSpinBox *spin, const Options &options, QWidget *parent = nullptr);
    explicit SliderSpinRow(QAbstractSpinBox *spin, int spinWidth = 92, QWidget *parent = nullptr);

    QSlider *slider() const { return m_slider; }
    QAbstractSpinBox *spinBox() const { return m_spin; }
    QPushButton *specialButton() const { return m_specialBtn; }
    bool isDragging() const;
    // Re-read the spin box range (after setRange / setSingleStep) and value.
    void refreshRange();
    void syncFromSpin();
    void setRowToolTip(const QString &tip);

protected:
    bool eventFilter(QObject *obj, QEvent *event) override;

private:
    void init(const Options &options);
    void bounds(double &lo, double &hi, double &step) const;
    double spinValue() const;
    void setSpinValue(double value);
    void syncEnabledFromSpin();
    void onSliderChanged(int pos);
    void onSpecialToggled(bool checked);
    bool isSpecial(double value) const;

    QAbstractSpinBox *m_spin = nullptr;
    QSlider *m_slider = nullptr;
    QPushButton *m_specialBtn = nullptr;
    bool m_isDouble = false;
    bool m_hasSteps = false;
    QList<int> m_baseSteps;
    QList<int> m_activeSteps;
    std::optional<double> m_specialValue;
    bool m_specialAtEnd = false;
    int m_stepAlign = 1;
    bool m_syncing = false;
    double m_lastFinite = 1.0;
    int m_sliderMaxLinear = 1000;
    double m_seenLo = 0.0, m_seenHi = 0.0, m_seenStep = 0.0;
};

} // namespace autotuner::gui
