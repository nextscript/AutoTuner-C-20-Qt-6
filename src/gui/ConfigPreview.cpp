#include "gui/ConfigPreview.h"

#include "gui/FlowLayout.h"
#include "gui/LanguageUi.h"
#include "gui/Widgets.h"

#include <QApplication>
#include <QClipboard>
#include <QColor>
#include <QFrame>
#include <QGridLayout>
#include <QHBoxLayout>
#include <QLabel>
#include <QPushButton>
#include <QTimer>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>

namespace autotuner::gui {

namespace {

bool isLight(const QString &hex)
{
    const QColor c(hex);
    return (0.299 * c.red() + 0.587 * c.green() + 0.114 * c.blue()) > 140.0;
}

QHash<QString, QString> memoryPalette(const QHash<QString, QString> &colors)
{
    if (isLight(colors.value(QStringLiteral("panel_bg"))))
        return {{QStringLiteral("model"), QStringLiteral("#1d70b8")},
                {QStringLiteral("kv"), QStringLiteral("#00897b")},
                {QStringLiteral("moe"), QStringLiteral("#7b43b8")},
                {QStringLiteral("vision_draft"), QStringLiteral("#c77700")},
                {QStringLiteral("compute"), QStringLiteral("#c62828")},
                {QStringLiteral("lazy"), QStringLiteral("#456990")},
                {QStringLiteral("prompt"), QStringLiteral("#2e7d32")}};
    return {{QStringLiteral("model"), QStringLiteral("#5ea8f5")},
            {QStringLiteral("kv"), QStringLiteral("#3bc9b4")},
            {QStringLiteral("moe"), QStringLiteral("#b388ff")},
            {QStringLiteral("vision_draft"), QStringLiteral("#f4b942")},
            {QStringLiteral("compute"), QStringLiteral("#ef7a7a")},
            {QStringLiteral("lazy"), QStringLiteral("#7ea8be")},
            {QStringLiteral("prompt"), QStringLiteral("#68d391")}};
}

QString shortText(const QString &s, int limit)
{
    return s.size() <= limit ? s : s.left(limit - 1) + QChar(0x2026);
}

QWidget *transparentHost(QWidget *parent)
{
    auto *w = new QWidget(parent);
    w->setProperty("transparentBg", true);
    return w;
}

QFrame *separator(QWidget *parent, const QString &color)
{
    auto *sep = new QFrame(parent);
    sep->setFixedHeight(1);
    sep->setStyleSheet(QStringLiteral("background: %1; border: none;").arg(color));
    return sep;
}

} // namespace

QString blendHex(const QString &fgHex, const QString &bgHex, double alpha)
{
    const QColor fg(fgHex), bg(bgHex);
    const double a = std::clamp(alpha, 0.0, 1.0);
    auto mix = [a](int f, int b) { return int(std::lround(f * a + b * (1.0 - a))); };
    return QColor(mix(fg.red(), bg.red()), mix(fg.green(), bg.green()), mix(fg.blue(), bg.blue())).name();
}

ConfigPreviewWidget::ConfigPreviewWidget(QWidget *parent) : QScrollArea(parent)
{
    setWidgetResizable(true);
    setFrameShape(QFrame::NoFrame);
    setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    setVerticalScrollBarPolicy(Qt::ScrollBarAsNeeded);
    setProperty("transparentBg", true);

    m_copyResetTimer = new QTimer(this);
    m_copyResetTimer->setSingleShot(true);
    m_copyResetTimer->setInterval(1500);
    connect(m_copyResetTimer, &QTimer::timeout, this, &ConfigPreviewWidget::resetCopyButton);

    m_container = new QWidget(this);
    m_container->setProperty("transparentBg", true);
    m_root = new QVBoxLayout(m_container);
    m_root->setContentsMargins(2, 2, 4, 6);
    m_root->setSpacing(8);
    setWidget(m_container);
}

void ConfigPreviewWidget::setPlaceholderText(const QString &text)
{
    m_placeholderText = text;
    if (!m_lastData && m_plainText.isEmpty())
        renderStatusCard(m_placeholderText, QStringLiteral("muted"));
}

void ConfigPreviewWidget::setPlainText(const QString &text)
{
    m_plainText = text;
    m_lastData.reset();
    const QString trimmed = m_plainText.trimmed();
    const QString display = trimmed.isEmpty() ? m_placeholderText : trimmed;
    const QString low = display.toLower();
    QString tone = QStringLiteral("muted");
    if (low.contains(QLatin1String("no safe automatic configuration")) || low.contains(QLatin1String("insufficient")))
        tone = QStringLiteral("error");
    else if (low.contains(QLatin1String("not found")) || low.contains(QLatin1String("no models"))
             || low.contains(QLatin1String("warning")))
        tone = QStringLiteral("warning");
    renderStatusCard(display, tone);
}

void ConfigPreviewWidget::setConfigSummary(const ConfigSummary &sum, const QString &plainText)
{
    if (sum.modelName != m_lastModelKey) {
        m_notesExpanded = false;
        m_lastModelKey = sum.modelName;
    }
    m_lastData = sum;
    m_plainText = plainText;
    renderSummaryCards(*m_lastData);
}

void ConfigPreviewWidget::refreshTheme()
{
    if (m_lastData)
        renderSummaryCards(*m_lastData);
    else
        setPlainText(m_plainText);
}

void ConfigPreviewWidget::clearCards()
{
    m_copyBtn = nullptr;
    while (QLayoutItem *item = m_root->takeAt(0)) {
        if (QWidget *w = item->widget()) {
            // 5.7.6: no setParent(nullptr): a parentless dying card could
            // surface as a top-level window during a live theme repolish.
            w->hide();
            w->deleteLater();
        }
        delete item;
    }
}

void ConfigPreviewWidget::copySummary()
{
    if (m_plainText.isEmpty())
        return;
    if (QClipboard *cb = QApplication::clipboard())
        cb->setText(m_plainText);
    if (m_copyBtn) {
        m_copyBtn->setText(QString::fromUtf8("✓ %1").arg(gui::tr(QStringLiteral("Copied"))));
        m_copyResetTimer->start();
    }
}

void ConfigPreviewWidget::resetCopyButton()
{
    if (m_copyBtn)
        m_copyBtn->setText(QString::fromUcs4(U"\U0001F4CB %1").arg(gui::tr(QStringLiteral("Copy"))));
}

QFrame *ConfigPreviewWidget::makeCard(QVBoxLayout *&layout)
{
    auto *card = new QFrame(m_container);
    card->setProperty("themeRole", QStringLiteral("card"));
    card->setFrameShape(QFrame::StyledPanel);
    layout = new QVBoxLayout(card);
    layout->setContentsMargins(11, 9, 11, 10);
    layout->setSpacing(6);
    return card;
}

QLabel *ConfigPreviewWidget::makePill(const QString &text, const QString &bg, const QString &fg, const QString &border,
                                      bool bold, const QString &tooltip, bool mono)
{
    auto *lbl = new QLabel(text);
    lbl->setTextFormat(Qt::PlainText);
    lbl->setTextInteractionFlags(Qt::TextSelectableByMouse);
    lbl->setStyleSheet(QStringLiteral("background: %1; color: %2; border: 1px solid %3; border-radius: 9px; "
                                      "padding: 2px 8px; font-weight: %4; %5")
                           .arg(bg, fg, border, bold ? QStringLiteral("600") : QStringLiteral("500"),
                                mono ? QStringLiteral("font-family: \"Consolas\", \"Cascadia Mono\", monospace;")
                                     : QString()));
    if (!tooltip.isEmpty())
        lbl->setToolTip(tooltip);
    return lbl;
}

void ConfigPreviewWidget::renderStatusCard(const QString &text, const QString &tone)
{
    clearCards();
    const QHash<QString, QString> colors = activeThemeColors(this);
    QVBoxLayout *lay = nullptr;
    QFrame *card = makeCard(lay);
    card->setObjectName(QStringLiteral("statusCard"));
    QString fg = colors.value(QStringLiteral("muted_text"));
    if (tone == QLatin1String("error") || tone == QLatin1String("warning")) {
        const QString accent = colors.value(tone);
        card->setStyleSheet(QStringLiteral("QFrame#statusCard { background: %1; border: 1px solid %2; border-radius: 7px; }")
                                .arg(blendHex(accent, colors.value(QStringLiteral("panel_bg")), 0.12), accent));
        fg = colors.value(QStringLiteral("text"));
    }
    auto *lbl = new QLabel(text.isEmpty() ? m_placeholderText : text);
    lbl->setTextFormat(Qt::PlainText);
    lbl->setWordWrap(true);
    lbl->setTextInteractionFlags(Qt::TextSelectableByMouse);
    lbl->setStyleSheet(QStringLiteral("color: %1; background: transparent; padding: 8px 4px;").arg(fg));
    lay->addWidget(lbl);
    m_root->addWidget(card);
    m_root->addStretch(1);
}

void ConfigPreviewWidget::renderSummaryCards(const ConfigSummary &sum)
{
    clearCards();
    const QHash<QString, QString> colors = activeThemeColors(this);
    const QString panelBg = colors.value(QStringLiteral("panel_bg"));
    const QString controlBg = colors.value(QStringLiteral("control_bg"));
    const QString border = colors.value(QStringLiteral("border"));
    const QString textFg = colors.value(QStringLiteral("text"));
    const QString mutedFg = colors.value(QStringLiteral("muted_text"));
    const QString accent = colors.value(QStringLiteral("accent"));
    const QString success = colors.value(QStringLiteral("success"));
    const QString warning = colors.value(QStringLiteral("warning"));
    const QString error = colors.value(QStringLiteral("error"));
    const QString sectionFg = colors.value(QStringLiteral("section_text"));
    const int basePt = std::max(8, QApplication::font().pointSize());
    const QString softBorder = blendHex(border, panelBg, 0.55);
    const QString tileBg = blendHex(controlBg, panelBg, 0.65);
    const QString accentTint = blendHex(accent, panelBg, 0.14);
    const QString accentBorder = blendHex(accent, border, 0.65);
    const QString successTint = blendHex(success, panelBg, 0.14);
    const QString successBorder = blendHex(success, border, 0.55);
    const QString warnTint = blendHex(warning, panelBg, 0.15);
    const QString warnBorder = blendHex(warning, border, 0.65);
    const QString errTint = blendHex(error, panelBg, 0.15);
    const QString transparent = QStringLiteral("background: transparent;");

    // ── Card 1: model identity, badges and capability chips ──────────────
    QVBoxLayout *hdrLay = nullptr;
    QFrame *hdrCard = makeCard(hdrLay);
    auto *topRow = new QHBoxLayout;
    topRow->setContentsMargins(0, 0, 0, 0);
    topRow->setSpacing(8);
    auto *modelLbl = new QLabel(sum.modelName);
    modelLbl->setObjectName(QStringLiteral("previewModelName"));
    modelLbl->setTextFormat(Qt::PlainText);
    modelLbl->setWordWrap(true);
    modelLbl->setTextInteractionFlags(Qt::TextSelectableByMouse);
    modelLbl->setStyleSheet(
        QStringLiteral("color: %1; font-size: %2pt; font-weight: 700; background: transparent;").arg(textFg).arg(basePt + 2));
    topRow->addWidget(modelLbl, 1);

    auto *copyBtn = new QPushButton(QString::fromUcs4(U"\U0001F4CB %1").arg(gui::tr(QStringLiteral("Copy"))));
    copyBtn->setObjectName(QStringLiteral("previewCopy"));
    copyBtn->setCursor(Qt::PointingHandCursor);
    copyBtn->setToolTip(gui::tr(QStringLiteral("Copy configuration summary as plain text")));
    copyBtn->setStyleSheet(QStringLiteral("QPushButton { background: %1; color: %2; border: 1px solid %3; border-radius: 6px; "
                                          "padding: 2px 8px; font-size: %4pt; }"
                                          "QPushButton:hover { color: %5; border-color: %6; }")
                               .arg(controlBg, mutedFg, softBorder)
                               .arg(std::max(8, basePt - 1))
                               .arg(textFg, accent));
    connect(copyBtn, &QPushButton::clicked, this, &ConfigPreviewWidget::copySummary);
    m_copyBtn = copyBtn;
    topRow->addWidget(copyBtn, 0, Qt::AlignTop);
    hdrLay->addLayout(topRow);

    QWidget *badgesHost = transparentHost(hdrCard);
    auto *badgesFlow = new FlowLayout(badgesHost, 6, 5);
    const bool customProfile = sum.settingsProfile.toLower() != QLatin1String("auto");
    badgesFlow->addWidget(makePill(sum.settingsProfile, customProfile ? accentTint : tileBg, customProfile ? accent : textFg,
                                   customProfile ? accentBorder : softBorder, true));
    if (!sum.perfTarget.isEmpty())
        badgesFlow->addWidget(makePill(sum.perfTarget, accentTint, sectionFg, accentBorder, true));
    if (!sum.mode.isEmpty())
        badgesFlow->addWidget(makePill(sum.mode, tileBg, mutedFg, softBorder));
    if (!sum.profileName.isEmpty())
        badgesFlow->addWidget(makePill(sum.profileFile.isEmpty()
                                           ? sum.profileName
                                           : QString::fromUtf8("%1 · %2").arg(sum.profileName, sum.profileFile),
                                       tileBg, mutedFg, softBorder));
    if (!sum.requiresBinary.isEmpty())
        badgesFlow->addWidget(
            makePill(QString::fromUtf8("⚠ %1").arg(sum.requiresBinary), warnTint, warning, warnBorder, true));
    hdrLay->addWidget(badgesHost);

    if (!sum.featureChips.isEmpty()) {
        QWidget *chipsHost = transparentHost(hdrCard);
        auto *chipsFlow = new FlowLayout(chipsHost, 6, 5);
        for (const ConfigSummary::Chip &chip : sum.featureChips)
            chipsFlow->addWidget(makePill(shortText(chip.label, 42), chip.active ? successTint : tileBg,
                                          chip.active ? success : mutedFg, chip.active ? successBorder : softBorder,
                                          chip.active, chip.tooltip));
        hdrLay->addWidget(chipsHost);
    }
    m_root->addWidget(hdrCard);

    // ── Card 2: metric tiles ─────────────────────────────────────────────
    QWidget *heroWrap = transparentHost(m_container);
    auto *heroGrid = new QGridLayout(heroWrap);
    heroGrid->setContentsMargins(0, 0, 0, 0);
    heroGrid->setHorizontalSpacing(7);
    heroGrid->setVerticalSpacing(7);
    for (int idx = 0; idx < sum.heroMetrics.size(); ++idx) {
        const ConfigSummary::Metric &metric = sum.heroMetrics.at(idx);
        auto *tile = new QFrame(heroWrap);
        tile->setObjectName(QStringLiteral("heroTile"));
        tile->setStyleSheet(
            QStringLiteral("QFrame#heroTile { background: %1; border: 1px solid %2; border-radius: 7px; }").arg(panelBg, softBorder));
        auto *tl = new QVBoxLayout(tile);
        tl->setContentsMargins(9, 7, 9, 7);
        tl->setSpacing(2);
        auto *kLbl = new QLabel(metric.title.toUpper());
        kLbl->setStyleSheet(QStringLiteral("color: %1; font-size: %2pt; font-weight: 600; letter-spacing: 0.4px; %3")
                                .arg(mutedFg)
                                .arg(std::max(7, basePt - 2))
                                .arg(transparent));
        auto *vLbl = new QLabel(metric.value.isEmpty() ? QString(QChar(0x2014)) : metric.value);
        vLbl->setObjectName(QStringLiteral("heroValue"));
        vLbl->setTextFormat(Qt::PlainText);
        vLbl->setWordWrap(true);
        vLbl->setTextInteractionFlags(Qt::TextSelectableByMouse);
        vLbl->setStyleSheet(QStringLiteral("color: %1; font-size: %2pt; font-weight: 700; %3")
                                .arg(idx == 0 ? sectionFg : textFg)
                                .arg(basePt + 1)
                                .arg(transparent));
        tl->addWidget(kLbl);
        tl->addWidget(vLbl);
        if (!metric.sub.isEmpty()) {
            auto *sLbl = new QLabel(metric.sub);
            sLbl->setTextFormat(Qt::PlainText);
            sLbl->setWordWrap(true);
            sLbl->setStyleSheet(
                QStringLiteral("color: %1; font-size: %2pt; %3").arg(mutedFg).arg(std::max(7, basePt - 2)).arg(transparent));
            tl->addWidget(sLbl);
        }
        tl->addStretch(1);
        heroGrid->addWidget(tile, 0, idx);
        heroGrid->setColumnStretch(idx, 1);
    }
    m_root->addWidget(heroWrap);

    // ── Profile notes (collapsible when long) ────────────────────────────
    const QString notes = sum.profileNotes.trimmed();
    if (!notes.isEmpty()) {
        auto *noteFrame = new QFrame(m_container);
        noteFrame->setObjectName(QStringLiteral("notesCard"));
        noteFrame->setStyleSheet(QStringLiteral("QFrame#notesCard { background: %1; border: 1px solid %2; border-left: 3px "
                                                "solid %3; border-radius: 6px; }")
                                     .arg(blendHex(accent, panelBg, 0.08), softBorder, accent));
        auto *nl = new QVBoxLayout(noteFrame);
        nl->setContentsMargins(10, 7, 10, 7);
        nl->setSpacing(4);
        const bool isLong = notes.size() > 220;
        QString shown = notes;
        if (isLong && !m_notesExpanded) {
            shown = notes.left(215);
            if (const qsizetype cut = shown.lastIndexOf(QLatin1Char(' ')); cut > 0)
                shown.truncate(cut);
            while (!shown.isEmpty() && QStringLiteral(".,;:").contains(shown.back()))
                shown.chop(1);
            shown += QChar(0x2026);
        }
        auto *nLbl = new QLabel(shown);
        nLbl->setTextFormat(Qt::PlainText);
        nLbl->setWordWrap(true);
        nLbl->setTextInteractionFlags(Qt::TextSelectableByMouse);
        nLbl->setStyleSheet(QStringLiteral("color: %1; %2").arg(textFg, transparent));
        nl->addWidget(nLbl);
        if (isLong) {
            auto *toggleRow = new QHBoxLayout;
            toggleRow->setContentsMargins(0, 0, 0, 0);
            auto *toggleBtn =
                new QPushButton(m_notesExpanded ? QString::fromUtf8("▴ %1").arg(gui::tr(QStringLiteral("Show less")))
                                                : QString::fromUtf8("▾ %1").arg(gui::tr(QStringLiteral("Show full notes"))));
            toggleBtn->setObjectName(QStringLiteral("previewNotesToggle"));
            toggleBtn->setCursor(Qt::PointingHandCursor);
            toggleBtn->setStyleSheet(QStringLiteral("QPushButton { background: transparent; color: %1; border: none; padding: "
                                                    "0px; font-weight: 600; font-size: %2pt; }"
                                                    "QPushButton:hover { text-decoration: underline; }")
                                         .arg(accent)
                                         .arg(std::max(8, basePt - 1)));
            // Queued: the handler rebuilds the cards and with them this button.
            connect(
                toggleBtn, &QPushButton::clicked, this,
                [this] {
                    m_notesExpanded = !m_notesExpanded;
                    if (m_lastData)
                        renderSummaryCards(*m_lastData);
                },
                Qt::QueuedConnection);
            toggleRow->addWidget(toggleBtn);
            toggleRow->addStretch(1);
            nl->addLayout(toggleRow);
        }
        m_root->addWidget(noteFrame);
    }

    // ── Card 3: runtime & tuning ─────────────────────────────────────────
    QVBoxLayout *rtLay = nullptr;
    QFrame *rtCard = makeCard(rtLay);
    auto *rtHdr = new QLabel(gui::tr(QStringLiteral("Runtime & Tuning")));
    rtHdr->setProperty("themeRole", QStringLiteral("cardTitle"));
    rtHdr->setStyleSheet(QStringLiteral("color: %1; font-weight: 600; %2").arg(sectionFg, transparent));
    rtLay->addWidget(rtHdr);
    auto *rtGrid = new QGridLayout;
    rtGrid->setContentsMargins(0, 2, 0, 2);
    rtGrid->setHorizontalSpacing(12);
    rtGrid->setVerticalSpacing(5);
    rtGrid->setColumnMinimumWidth(0, 128);
    rtGrid->setColumnStretch(1, 1);
    for (int r = 0; r < sum.runtimeRows.size(); ++r) {
        const ConfigSummary::Row &row = sum.runtimeRows.at(r);
        auto *kl = new QLabel(row.key);
        kl->setStyleSheet(QStringLiteral("color: %1; %2").arg(mutedFg, transparent));
        kl->setAlignment(Qt::AlignLeft | Qt::AlignTop);
        auto *vl = new QLabel(row.value);
        vl->setTextFormat(Qt::PlainText);
        vl->setWordWrap(true);
        vl->setTextInteractionFlags(Qt::TextSelectableByMouse);
        const QString vcolor =
            row.tone == QLatin1String("success") ? success : (row.tone == QLatin1String("warning") ? warning : textFg);
        vl->setStyleSheet(QStringLiteral("color: %1; font-weight: %2; %3")
                              .arg(vcolor, row.tone.isEmpty() ? QStringLiteral("500") : QStringLiteral("600"), transparent));
        rtGrid->addWidget(kl, r, 0);
        rtGrid->addWidget(vl, r, 1);
    }
    rtLay->addLayout(rtGrid);
    if (!sum.samplingPills.isEmpty()) {
        rtLay->addWidget(separator(rtCard, softBorder));
        auto *sampRow = new QHBoxLayout;
        sampRow->setContentsMargins(0, 2, 0, 0);
        sampRow->setSpacing(8);
        auto *sampLbl = new QLabel(gui::tr(QStringLiteral("Sampling")));
        sampLbl->setMinimumWidth(120);
        sampLbl->setStyleSheet(QStringLiteral("color: %1; %2").arg(mutedFg, transparent));
        sampRow->addWidget(sampLbl, 0, Qt::AlignTop);
        QWidget *sampHost = transparentHost(rtCard);
        auto *sampFlow = new FlowLayout(sampHost, 5, 4);
        for (const auto &[key, value] : sum.samplingPills)
            sampFlow->addWidget(makePill(QStringLiteral("%1=%2").arg(key, value), tileBg, textFg, softBorder, false, QString(), true));
        sampRow->addWidget(sampHost, 1);
        rtLay->addLayout(sampRow);
    }
    m_root->addWidget(rtCard);

    // ── Card 4: memory estimate ──────────────────────────────────────────
    QVBoxLayout *memLay = nullptr;
    QFrame *memCard = makeCard(memLay);
    auto *memHdrRow = new QHBoxLayout;
    memHdrRow->setContentsMargins(0, 0, 0, 0);
    memHdrRow->setSpacing(6);
    auto *memTitle = new QLabel(gui::tr(QStringLiteral("Memory Estimate")));
    memTitle->setProperty("themeRole", QStringLiteral("cardTitle"));
    memTitle->setStyleSheet(QStringLiteral("color: %1; font-weight: 600; %2").arg(sectionFg, transparent));
    memHdrRow->addWidget(memTitle);
    memHdrRow->addStretch(1);
    if (!sum.memorySummaryBadge.isEmpty()) {
        const bool isErr = sum.memorySummaryTone == QLatin1String("error");
        const bool isWarn = sum.memorySummaryTone == QLatin1String("warning");
        const QString fg = isErr ? error : (isWarn ? warning : success);
        QLabel *badge = makePill(sum.memorySummaryBadge, isErr ? errTint : (isWarn ? warnTint : successTint), fg, fg, true);
        badge->setObjectName(QStringLiteral("previewMemoryBadge"));
        memHdrRow->addWidget(badge);
    }
    memLay->addLayout(memHdrRow);

    const QHash<QString, QString> pal = memoryPalette(colors);
    auto *memGrid = new QGridLayout;
    memGrid->setContentsMargins(0, 2, 0, 2);
    memGrid->setHorizontalSpacing(10);
    memGrid->setVerticalSpacing(4);
    memGrid->setColumnStretch(1, 1);
    for (int m = 0; m < sum.memoryRows.size(); ++m) {
        const ConfigSummary::MemoryRow &row = sum.memoryRows.at(m);
        auto *dot = new QLabel(QString(QChar(0x25cf)));
        dot->setStyleSheet(QStringLiteral("color: %1; font-size: 9px; %2").arg(pal.value(row.paletteKey, mutedFg), transparent));
        auto *kl = new QLabel(row.detail.isEmpty() ? row.label : QStringLiteral("%1  (%2)").arg(row.label, row.detail));
        kl->setTextFormat(Qt::PlainText);
        kl->setWordWrap(true);
        kl->setStyleSheet(QStringLiteral("color: %1; %2").arg(mutedFg, transparent));
        auto *vl = new QLabel(row.value);
        vl->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
        vl->setTextInteractionFlags(Qt::TextSelectableByMouse);
        vl->setStyleSheet(QStringLiteral("color: %1; font-weight: 600; %2").arg(textFg, transparent));
        memGrid->addWidget(dot, m, 0);
        memGrid->addWidget(kl, m, 1);
        memGrid->addWidget(vl, m, 2);
    }
    memLay->addLayout(memGrid);

    if (!sum.memoryTotals.isEmpty()) {
        memLay->addWidget(separator(memCard, softBorder));
        auto *totGrid = new QGridLayout;
        totGrid->setContentsMargins(0, 2, 0, 0);
        totGrid->setHorizontalSpacing(10);
        totGrid->setVerticalSpacing(3);
        totGrid->setColumnStretch(0, 1);
        for (int t = 0; t < sum.memoryTotals.size(); ++t) {
            const ConfigSummary::Row &row = sum.memoryTotals.at(t);
            QString html = QStringLiteral("<b>%1</b>").arg(row.key.toHtmlEscaped());
            if (!row.tone.isEmpty())
                html += QStringLiteral("  <span style='color:%1; font-weight:400;'>(%2)</span>").arg(mutedFg, row.tone.toHtmlEscaped());
            auto *kl = new QLabel(html);
            kl->setTextFormat(Qt::RichText);
            kl->setWordWrap(true);
            kl->setStyleSheet(QStringLiteral("color: %1; %2").arg(textFg, transparent));
            auto *vl = new QLabel(row.value);
            vl->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
            vl->setTextInteractionFlags(Qt::TextSelectableByMouse);
            vl->setStyleSheet(QStringLiteral("color: %1; font-weight: 700; %2").arg(t == 0 ? sectionFg : textFg, transparent));
            totGrid->addWidget(kl, t, 0);
            totGrid->addWidget(vl, t, 1);
        }
        memLay->addLayout(totGrid);
    }
    if (const QString footnote = sum.memoryFootnote.trimmed(); !footnote.isEmpty()) {
        auto *fn = new QLabel(footnote);
        fn->setWordWrap(true);
        fn->setStyleSheet(QStringLiteral("color: %1; font-size: %2pt; font-style: italic; %3")
                              .arg(mutedFg)
                              .arg(std::max(7, basePt - 1))
                              .arg(transparent));
        memLay->addWidget(fn);
    }
    m_root->addWidget(memCard);

    // ── Callouts ─────────────────────────────────────────────────────────
    for (const auto &[tone, text] : sum.callouts) {
        const QString cAccent = tone == QLatin1String("warning") ? warning : (tone == QLatin1String("error") ? error : accent);
        auto *banner = new QFrame(m_container);
        banner->setObjectName(QStringLiteral("calloutCard"));
        banner->setStyleSheet(QStringLiteral("QFrame#calloutCard { background: %1; border: 1px solid %2; border-left: 3px solid "
                                             "%3; border-radius: 6px; }")
                                  .arg(blendHex(cAccent, panelBg, 0.12), blendHex(cAccent, border, 0.5), cAccent));
        auto *bl = new QVBoxLayout(banner);
        bl->setContentsMargins(10, 7, 10, 7);
        bl->setSpacing(0);
        auto *clbl = new QLabel(text);
        clbl->setTextFormat(Qt::PlainText);
        clbl->setWordWrap(true);
        clbl->setTextInteractionFlags(Qt::TextSelectableByMouse);
        clbl->setStyleSheet(QStringLiteral("color: %1; %2").arg(textFg, transparent));
        bl->addWidget(clbl);
        m_root->addWidget(banner);
    }
    m_root->addStretch(1);
}

} // namespace autotuner::gui
