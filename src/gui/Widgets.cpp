#include "gui/Widgets.h"

#include "gui/LanguageUi.h"
#include "gui/ThemeUi.h"
#include "tuning/ModelOverrides.h"

#include <QApplication>
#include <QGridLayout>
#include <QHBoxLayout>
#include <QLabel>
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QResizeEvent>
#include <QToolTip>
#include <QVBoxLayout>

#include <algorithm>

namespace autotuner::gui {

namespace {

bool colorIsLight(const QColor &c)
{
    return (0.299 * c.red() + 0.587 * c.green() + 0.114 * c.blue()) > 140.0;
}

QString gbText(double v, int decimals)
{
    return QString::number(v, 'f', decimals);
}

} // namespace

QHash<QString, QString> activeThemeColors(const QWidget *widget)
{
    if (const ThemeManager *manager = ThemeManager::instance())
        if (manager->currentId() != themes::kSystemThemeId) {
            QHash<QString, QString> out;
            const auto &colors = manager->current().colors;
            for (auto it = colors.begin(); it != colors.end(); ++it)
                out.insert(it.key(), it.value());
            return out;
        }
    const QPalette pal = widget ? widget->palette() : QApplication::palette();
    const QColor win = pal.color(QPalette::Window);
    const bool light = win.lightness() > 128;
    const QColor button = pal.color(QPalette::Button);
    return {{QStringLiteral("window_bg"), win.name()},
            {QStringLiteral("panel_bg"), pal.color(QPalette::Base).name()},
            {QStringLiteral("control_bg"), button.name()},
            {QStringLiteral("control_hover"), (light ? button.darker(108) : button.lighter(118)).name()},
            {QStringLiteral("control_pressed"), pal.color(QPalette::Mid).name()},
            {QStringLiteral("text"), pal.color(QPalette::WindowText).name()},
            {QStringLiteral("muted_text"), light ? QStringLiteral("#586674") : QStringLiteral("#b4c1ce")},
            {QStringLiteral("accent"), pal.color(QPalette::Highlight).name()},
            {QStringLiteral("accent_text"), pal.color(QPalette::HighlightedText).name()},
            {QStringLiteral("border"), light ? QStringLiteral("#aab8c6") : QStringLiteral("#536577")},
            {QStringLiteral("disabled_text"), pal.color(QPalette::Disabled, QPalette::Text).name()},
            {QStringLiteral("success"), light ? QStringLiteral("#237a45") : QStringLiteral("#67cb91")},
            {QStringLiteral("warning"), light ? QStringLiteral("#9a6800") : QStringLiteral("#efc75e")},
            {QStringLiteral("error"), light ? QStringLiteral("#b42929") : QStringLiteral("#ef8080")},
            {QStringLiteral("section_text"), light ? QStringLiteral("#1769aa") : QStringLiteral("#9bd0ff")}};
}

// ── ToggleSwitch ────────────────────────────────────────────────────────

namespace {
constexpr int kTrackW = 34;
constexpr int kTrackH = 18;
constexpr int kGap = 8;
} // namespace

ToggleSwitch::ToggleSwitch(const QString &text, QWidget *parent) : QCheckBox(text, parent)
{
    setCursor(Qt::PointingHandCursor);
    setAttribute(Qt::WA_Hover, true);
    setSizePolicy(QSizePolicy::Preferred, QSizePolicy::Fixed);
}

QSize ToggleSwitch::sizeHint() const
{
    const QFontMetrics fm = fontMetrics();
    const int textW = text().isEmpty() ? 0 : fm.horizontalAdvance(text()) + kGap;
    return {kTrackW + textW + 6, std::max(kTrackH + 6, fm.height() + 6)};
}

QSize ToggleSwitch::minimumSizeHint() const
{
    const QFontMetrics fm = fontMetrics();
    const int minText = text().isEmpty() ? 0 : kGap + std::min(fm.horizontalAdvance(text()), 48);
    return {kTrackW + minText + 6, std::max(kTrackH + 6, fm.height() + 6)};
}

bool ToggleSwitch::hitButton(const QPoint &pos) const
{
    return rect().contains(pos);
}

void ToggleSwitch::enterEvent(QEnterEvent *event)
{
    m_hovered = true;
    update();
    QCheckBox::enterEvent(event);
}

void ToggleSwitch::leaveEvent(QEvent *event)
{
    m_hovered = false;
    update();
    QCheckBox::leaveEvent(event);
}

void ToggleSwitch::paintEvent(QPaintEvent *)
{
    QPainter p(this);
    p.setRenderHint(QPainter::Antialiasing, true);
    const auto colors = activeThemeColors(this);
    auto col = [&](const char *role) { return QColor(colors.value(QLatin1String(role))); };
    const bool enabled = isEnabled();
    const bool checked = isChecked();

    const double tw = kTrackW;
    const double th = kTrackH;
    const double ty = (height() - th) / 2.0;
    const double tx = 2.0;
    const QRectF track(tx, ty, tw, th);
    const double radius = th / 2.0;

    const QColor accent = col("accent");
    const QColor disabled = col("disabled_text");
    QColor trackFill, trackBorder, thumbFill, textColor;
    if (!enabled) {
        trackFill = col("control_bg");
        trackBorder = disabled;
        thumbFill = disabled;
        textColor = disabled;
    } else if (checked) {
        trackFill = m_hovered ? accent.lighter(108) : accent;
        trackBorder = trackFill;
        thumbFill = colorIsLight(trackFill) ? QColor(QStringLiteral("#0b121a")) : QColor(QStringLiteral("#ffffff"));
        textColor = col("text");
    } else {
        trackFill = col(m_hovered ? "control_hover" : "control_bg");
        trackBorder = m_hovered ? accent : col("border");
        thumbFill = col(m_hovered ? "text" : "muted_text");
        textColor = col("text");
    }

    if (hasFocus() && enabled) {
        p.setPen(QPen(accent, 1.5));
        p.setBrush(Qt::NoBrush);
        p.drawRoundedRect(track.adjusted(-1.5, -1.5, 1.5, 1.5), radius + 1.5, radius + 1.5);
    }
    p.setPen(QPen(trackBorder, 1.2));
    p.setBrush(trackFill);
    p.drawRoundedRect(track, radius, radius);

    const double margin = 2.5;
    const double thumbD = th - 2.0 * margin;
    const double thumbX = checked ? tx + tw - margin - thumbD : tx + margin;
    p.setPen(Qt::NoPen);
    p.setBrush(thumbFill);
    p.drawEllipse(QRectF(thumbX, ty + margin, thumbD, thumbD));

    if (!text().isEmpty()) {
        const int textX = int(tx + tw + kGap);
        const int avail = std::max(0, width() - textX);
        p.setPen(textColor);
        p.setFont(font());
        const QString shown = avail > 0 ? p.fontMetrics().elidedText(text(), Qt::ElideRight, avail) : QString();
        p.drawText(QRect(textX, 0, avail, height()), int(Qt::AlignVCenter | Qt::AlignLeft), shown);
    }
}

// ── SegmentedBar ────────────────────────────────────────────────────────

SegmentedBar::SegmentedBar(QWidget *parent) : QWidget(parent)
{
    setFixedHeight(14);
    setMouseTracking(true);
    setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Fixed);
}

void SegmentedBar::setData(const QList<Segment> &segments, double capacityGb, bool overflow)
{
    m_segments.clear();
    for (const Segment &s : segments)
        if (s.gb > 0.005)
            m_segments << s;
    m_capacityGb = std::max(0.0, capacityGb);
    m_overflow = overflow;
    update();
}

void SegmentedBar::paintEvent(QPaintEvent *)
{
    QPainter p(this);
    p.setRenderHint(QPainter::Antialiasing, true);
    const auto colors = activeThemeColors(this);
    const double w = width();
    const double h = height();
    const QRectF rect(0.5, 0.5, std::max(1.0, w - 1.0), std::max(1.0, h - 1.0));
    const double r = std::min(5.0, (h - 1.0) / 2.0);

    const QColor border(colors.value(m_overflow ? QStringLiteral("error") : QStringLiteral("border")));
    p.setPen(Qt::NoPen);
    p.setBrush(QColor(colors.value(QStringLiteral("control_bg"))));
    p.drawRoundedRect(rect, r, r);

    double totalUsed = 0.0;
    for (const Segment &s : m_segments)
        totalUsed += s.gb;
    const double denom = std::max({m_capacityGb, totalUsed, 1e-6});
    QPainterPath clip;
    clip.addRoundedRect(rect.adjusted(0.5, 0.5, -0.5, -0.5), std::max(1.0, r - 0.5), std::max(1.0, r - 0.5));
    p.save();
    p.setClipPath(clip);

    m_hits.clear();
    const double innerX = 1.0;
    const double innerW = std::max(0.0, w - 2.0);
    double cursor = innerX;
    for (const Segment &s : m_segments) {
        double segW = std::max(s.gb > 0.02 ? 2.0 : 1.0, innerW * (s.gb / denom));
        if (cursor + segW > innerX + innerW)
            segW = std::max(0.0, innerX + innerW - cursor);
        if (segW <= 0.0)
            continue;
        p.setBrush(QColor(s.color));
        p.drawRect(QRectF(cursor, 1.0, segW, std::max(1.0, h - 2.0)));
        QString tip = QStringLiteral("%1: ~%2 GB").arg(s.label, gbText(s.gb, 2));
        if (m_capacityGb > 0)
            tip += QStringLiteral(" (%1%)").arg(gbText(s.gb / m_capacityGb * 100.0, 1));
        if (!s.detail.isEmpty())
            tip += QString::fromUtf8(" \xe2\x80\x94 ") + s.detail;
        m_hits.append({cursor, cursor + segW, tip});
        cursor += segW;
    }

    // Capacity marker when over the free capacity, else a hover tip for the headroom.
    if (m_overflow && m_capacityGb > 0 && totalUsed > m_capacityGb) {
        const double capX = innerX + innerW * (m_capacityGb / totalUsed);
        p.setPen(QPen(QColor(QStringLiteral("#ffffff")), 2.0));
        p.drawLine(QPointF(capX, 0.0), QPointF(capX, h));
    } else if (m_capacityGb > totalUsed && cursor < innerX + innerW) {
        const double freeRem = m_capacityGb - totalUsed;
        m_hits.append({cursor, innerX + innerW,
                       QStringLiteral("%1: ~%2 GB (%3%)")
                           .arg(gui::tr(QStringLiteral("Free headroom")), gbText(freeRem, 2),
                                gbText(freeRem / m_capacityGb * 100.0, 1))});
    }
    p.restore();

    p.setPen(QPen(border, m_overflow ? 1.3 : 1.0));
    p.setBrush(Qt::NoBrush);
    p.drawRoundedRect(rect, r, r);
}

void SegmentedBar::mouseMoveEvent(QMouseEvent *event)
{
    const double x = event->position().x();
    for (const Hit &hit : m_hits)
        if (hit.x0 <= x && x <= hit.x1) {
            QToolTip::showText(event->globalPosition().toPoint(), hit.tip, this);
            return;
        }
    QToolTip::hideText();
    QWidget::mouseMoveEvent(event);
}

// ── MemoryBreakdownWidget ───────────────────────────────────────────────

MemoryBreakdownWidget::MemoryBreakdownWidget(QWidget *parent) : QFrame(parent)
{
    setProperty("themeRole", QStringLiteral("card"));
    setFrameShape(QFrame::StyledPanel);
    setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Fixed);

    auto *root = new QVBoxLayout(this);
    root->setContentsMargins(10, 7, 10, 7);
    root->setSpacing(4);

    auto header = [](QHBoxLayout *row, const QString &title, QLabel *&lblTitle, QLabel *&lblVal, QLabel *&lblStatus) {
        row->setContentsMargins(0, 0, 0, 0);
        row->setSpacing(6);
        lblTitle = new QLabel(title);
        lblTitle->setProperty("themeRole", QStringLiteral("cardTitle"));
        lblTitle->setStyleSheet(QStringLiteral("font-size: 11px;"));
        lblVal = new QLabel(QString::fromUtf8("\xe2\x80\x94"));
        lblVal->setProperty("themeRole", QStringLiteral("muted"));
        lblVal->setStyleSheet(QStringLiteral("font-size: 11px;"));
        lblStatus = new QLabel;
        lblStatus->setProperty("themeRole", QStringLiteral("badge"));
        lblStatus->setVisible(false);
        row->addWidget(lblTitle);
        row->addStretch(1);
        row->addWidget(lblVal);
        row->addWidget(lblStatus);
    };

    auto *vramHdr = new QHBoxLayout;
    header(vramHdr, QStringLiteral("VRAM"), m_lblVramTitle, m_lblVramVal, m_lblVramStatus);
    root->addLayout(vramHdr);
    m_barVram = new SegmentedBar(this);
    root->addWidget(m_barVram);

    // System RAM row (hidden on unified memory).
    m_ramWrap = new QWidget(this);
    m_ramWrap->setProperty("transparentBg", true);
    auto *ramCol = new QVBoxLayout(m_ramWrap);
    ramCol->setContentsMargins(0, 2, 0, 0);
    ramCol->setSpacing(3);
    auto *ramHdr = new QHBoxLayout;
    header(ramHdr, QStringLiteral("RAM"), m_lblRamTitle, m_lblRamVal, m_lblRamStatus);
    ramCol->addLayout(ramHdr);
    m_barRam = new SegmentedBar(m_ramWrap);
    ramCol->addWidget(m_barRam);
    root->addWidget(m_ramWrap);

    m_lblLegend = new QLabel;
    m_lblLegend->setTextFormat(Qt::RichText);
    m_lblLegend->setWordWrap(true);
    m_lblLegend->setProperty("themeRole", QStringLiteral("muted"));
    m_lblLegend->setStyleSheet(QStringLiteral("font-size: 10px; padding-top: 1px;"));
    root->addWidget(m_lblLegend);

    setVisible(false);
}

void MemoryBreakdownWidget::clearDisplay()
{
    m_lastCfg.reset();
    m_lastSys.reset();
    setVisible(false);
}

void MemoryBreakdownWidget::updateMemory(const std::optional<tuning::TunedConfig> &cfg,
                                         const std::optional<hardware::SystemInfo> &system)
{
    m_lastCfg = cfg;
    m_lastSys = system;
    if (!cfg || !system) {
        setVisible(false);
        return;
    }
    m_updating = true;
    setVisible(true);
    const Json bd = tuning::memoryBreakdown(*cfg, &*system);
    const auto colors = activeThemeColors(this);
    const bool light = colorIsLight(QColor(colors.value(QStringLiteral("panel_bg"))));
    const QString cModel = light ? QStringLiteral("#1d70b8") : QStringLiteral("#5ea8f5");
    const QString cKv = light ? QStringLiteral("#00897b") : QStringLiteral("#3bc9b4");
    const QString cMoe = light ? QStringLiteral("#7b43b8") : QStringLiteral("#b388ff");
    const QString cVision = light ? QStringLiteral("#c77700") : QStringLiteral("#f4b942");
    const QString cCompute = light ? QStringLiteral("#c62828") : QStringLiteral("#ef7a7a");
    const QString cLazy = light ? QStringLiteral("#456990") : QStringLiteral("#7ea8be");
    const QString cPrompt = light ? QStringLiteral("#2e7d32") : QStringLiteral("#68d391");
    const Json &v = bd["vram"];
    const Json &r = bd["ram"];
    auto num = [](const Json &obj, const char *key) { return obj.value(key, 0.0); };
    auto t = [](const char *text) { return gui::tr(QString::fromLatin1(text)); };
    const bool unified = bd.value("unified_memory", false);

    struct Legend {
        QString color;
        QString name;
        double gb;
    };
    QList<Legend> legend;

    auto status = [&](QLabel *lbl, double used, double cap, bool overflow) {
        if (cap <= 0) {
            lbl->setVisible(false);
            return;
        }
        const double pct = used / cap * 100.0;
        QString color = colors.value(QStringLiteral("success"));
        QString borderColor = colors.value(QStringLiteral("border"));
        if (overflow) {
            lbl->setText(QStringLiteral("+%1 GB").arg(gbText(used - cap, 1)));
            color = borderColor = colors.value(QStringLiteral("error"));
        } else {
            lbl->setText(QStringLiteral("%1%").arg(gbText(pct, 0)));
            if (pct >= 88.0)
                color = borderColor = colors.value(QStringLiteral("warning"));
        }
        lbl->setStyleSheet(QStringLiteral("color: %1; border: 1px solid %2; border-radius: 8px; padding: 0px 5px; "
                                          "font-size: 10px; font-weight: 600;")
                               .arg(color, borderColor));
        lbl->setVisible(true);
    };
    const double lazyVirtual = num(r, "lazy_virtual_gb");

    if (unified) {
        m_lblVramTitle->setText(t("Unified Memory"));
        const double used = num(bd, "unified_total_used_gb");
        const double cap = num(bd, "unified_capacity_gb");
        const bool over = cap > 0 && used > cap;
        m_lblVramVal->setText(QStringLiteral("~%1 / %2 GB").arg(gbText(used, 1), gbText(cap, 1)));
        status(m_lblVramStatus, used, cap, over);
        const QList<SegmentedBar::Segment> segs{
            {t("Weights"), num(v, "model_gb") + num(r, "model_gb"), cModel, {}},
            {t("KV cache"), num(v, "kv_gb") + num(v, "recurrent_gb") + num(r, "kv_gb") + num(r, "recurrent_gb"), cKv, {}},
            {t("MoE cache"), num(v, "moe_cache_gb") + num(r, "moe_cache_gb"), cMoe, {}},
            {t("Vision / Draft"),
             num(v, "vision_gb") + num(r, "vision_gb") + num(v, "draft_gb") + num(v, "draft_kv_gb"), cVision, {}},
            {t("Lazy mmap"), num(r, "lazy_resident_gb"), cLazy,
             lazyVirtual > 0.05 ? QStringLiteral("%1 GB virtual").arg(gbText(lazyVirtual, 1)) : QString()},
            {t("Prompt cache"), num(r, "prompt_cache_gb"), cPrompt, {}},
            {t("Compute"), num(v, "compute_gb") + num(r, "compute_gb"), cCompute, {}}};
        m_barVram->setData(segs, cap, over);
        m_barVram->setVisible(true);
        m_ramWrap->setVisible(false);
        for (const auto &s : segs)
            if (s.gb > 0.03)
                legend.append({s.color, s.label, s.gb});
    } else {
        m_lblVramTitle->setText(QStringLiteral("VRAM"));
        const double vUsed = num(v, "total_used_gb");
        const double vCap = num(v, "free_capacity_gb");
        const bool vOver = v.value("overflow", false);
        if (vCap > 0)
            m_lblVramVal->setText(QStringLiteral("~%1 / %2 GB (%3)").arg(gbText(vUsed, 1), gbText(vCap, 1), t("free")));
        else
            m_lblVramVal->setText(QStringLiteral("~%1 GB (CPU)").arg(gbText(vUsed, 1)));
        status(m_lblVramStatus, vUsed, vCap, vOver);
        const double recurrent = num(v, "recurrent_gb");
        m_barVram->setData({{t("Model GPU"), num(v, "model_gb"), cModel, {}},
                            {t("KV GPU"), num(v, "kv_gb") + recurrent, cKv,
                             recurrent > 0.02 ? QStringLiteral("%1 GB recurrent").arg(gbText(recurrent, 2)) : QString()},
                            {t("MoE GPU"), num(v, "moe_cache_gb"), cMoe, {}},
                            {t("Vision / Draft"), num(v, "vision_gb") + num(v, "draft_gb") + num(v, "draft_kv_gb"),
                             cVision, {}},
                            {t("Compute GPU"), num(v, "compute_gb"), cCompute, {}}},
                           vCap, vOver);
        m_barVram->setVisible(vCap > 0 || vUsed > 0.01);

        m_ramWrap->setVisible(true);
        m_lblRamTitle->setText(QStringLiteral("RAM"));
        const double rUsed = num(r, "total_used_gb");
        const double rCap = num(r, "free_capacity_gb");
        const bool rOver = r.value("overflow", false);
        m_lblRamVal->setText(QStringLiteral("~%1 / %2 GB (%3)").arg(gbText(rUsed, 1), gbText(rCap, 1), t("free")));
        status(m_lblRamStatus, rUsed, rCap, rOver);
        m_barRam->setData({{t("Model CPU"), num(r, "model_gb"), cModel, {}},
                           {t("Lazy mmap"), num(r, "lazy_resident_gb"), cLazy,
                            lazyVirtual > 0.05 ? QStringLiteral("%1 GB file-backed").arg(gbText(lazyVirtual, 1))
                                               : QString()},
                           {t("KV RAM"), num(r, "kv_gb") + num(r, "recurrent_gb"), cKv, {}},
                           {t("MoE RAM"), num(r, "moe_cache_gb"), cMoe, {}},
                           {t("Prompt cache"), num(r, "prompt_cache_gb"), cPrompt, {}},
                           {t("Vision RAM"), num(r, "vision_gb"), cVision, {}},
                           {t("Compute RAM"), num(r, "compute_gb"), cCompute, {}}},
                          rCap, rOver);

        const QList<Legend> totals{
            {cModel, t("Weights"), num(v, "model_gb") + num(r, "model_gb")},
            {cKv, t("KV"), num(v, "kv_gb") + num(v, "recurrent_gb") + num(r, "kv_gb") + num(r, "recurrent_gb")},
            {cMoe, t("MoE cache"), num(v, "moe_cache_gb") + num(r, "moe_cache_gb")},
            {cVision, t("Vis/Draft"),
             num(v, "vision_gb") + num(r, "vision_gb") + num(v, "draft_gb") + num(v, "draft_kv_gb")},
            {cLazy, t("Lazy"), num(r, "lazy_resident_gb")},
            {cPrompt, t("Prompt cache"), num(r, "prompt_cache_gb")},
            {cCompute, t("Compute"), num(v, "compute_gb") + num(r, "compute_gb")}};
        for (const Legend &l : totals)
            if (l.gb > 0.04)
                legend.append(l);
    }

    QStringList chips;
    for (const Legend &l : legend)
        chips << QString::fromUtf8("<span style='color:%1; font-weight:700;'>\xe2\x97\x8f</span> <span>%2 %3G</span>")
                     .arg(l.color, l.name.toHtmlEscaped(), gbText(l.gb, 1));
    if (lazyVirtual > 0.1)
        chips << QStringLiteral("<span><i>(%1G mmap)</i></span>").arg(gbText(lazyVirtual, 1));
    const double diskMoe = num(bd, "disk_backed_moe_gb");
    if (diskMoe > 0.1)
        chips << QStringLiteral("<span><i>(%1G SSD MoE)</i></span>").arg(gbText(diskMoe, 1));
    m_lblLegend->setText(chips.join(QStringLiteral("&nbsp;&nbsp;")));
    m_updating = false;
}

void MemoryBreakdownWidget::changeEvent(QEvent *event)
{
    QFrame::changeEvent(event);
    // Recolour on theme changes; setStyleSheet() below raises StyleChange itself.
    if (m_updating || !m_lastCfg || !m_lastSys)
        return;
    if (event->type() == QEvent::PaletteChange || event->type() == QEvent::StyleChange
        || event->type() == QEvent::ApplicationPaletteChange) {
        const auto cfg = m_lastCfg;
        const auto sys = m_lastSys;
        updateMemory(cfg, sys);
    }
}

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
