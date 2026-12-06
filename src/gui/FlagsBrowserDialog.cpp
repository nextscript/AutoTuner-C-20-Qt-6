#include "gui/FlagsBrowserDialog.h"

#include "gui/FlowLayout.h"
#include "gui/LanguageUi.h"

#include <QCheckBox>
#include <QComboBox>
#include <QDialogButtonBox>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QRegularExpression>
#include <QSignalBlocker>
#include <QVBoxLayout>

#include <algorithm>

namespace autotuner::gui {

const char *const kPillButtonQss = "QPushButton { border-radius: 10px; padding: 2px 9px; font-size: 11px; }";

namespace {

const char *const kChipMainQss =
    "QPushButton { border-top-left-radius: 10px; border-bottom-left-radius: 10px; "
    "border-top-right-radius: 0px; border-bottom-right-radius: 0px; padding: 2px 7px; font-size: 11px; }";
const char *const kChipCloseQss =
    "QPushButton { border-top-left-radius: 0px; border-bottom-left-radius: 0px; "
    "border-top-right-radius: 10px; border-bottom-right-radius: 10px; "
    "border-left: 0px; padding: 2px 6px; font-size: 11px; font-weight: bold; }";

bool isTwoValueFlag(const QString &flag)
{
    return flag == QLatin1String("--control-vector-layer-range");
}

const QSet<QString> &genericChoicePlaceholders()
{
    static const QSet<QString> s = {
        "N",    "F",     "S",      "V",      "M",     "K",      "STR",  "STRING", "INT",  "FLOAT", "NUM",
        "VALUE", "VAL",  "PATH",   "FILE",   "FNAME", "DIR",    "URL",  "HOST",   "PORT", "NAME",  "MODEL",
        "PROMPT", "TEXT", "JSON",  "TYPE",   "MODE",  "KEY",    "TOKEN", "DEVICE", "DEVS", "REGEX", "START",
        "END",  "SEED",  "SCALE",  "FORMAT", "FMT",   "LANG",   "VOICE", "PRESET", "ID",  "TAG",   "LIST"};
    return s;
}

// Python str.strip(chars)
QString stripChars(const QString &s, const QString &chars)
{
    qsizetype b = 0, e = s.size();
    while (b < e && chars.contains(s[b]))
        ++b;
    while (e > b && chars.contains(s[e - 1]))
        --e;
    return s.mid(b, e - b);
}

QPushButton *makePill(const QString &text, bool checkable = true)
{
    auto *btn = new QPushButton(text);
    btn->setCheckable(checkable);
    btn->setStyleSheet(QString::fromLatin1(kPillButtonQss));
    btn->setCursor(Qt::PointingHandCursor);
    return btn;
}

QString sectionShortName(const QString &section)
{
    // Python: sec.replace(" params", "").strip().title()
    QString s = QString(section).replace(QStringLiteral(" params"), QString()).trimmed();
    bool start = true;
    for (QChar &c : s) {
        if (c.isLetter()) {
            c = start ? c.toUpper() : c.toLower();
            start = false;
        } else {
            start = true;
        }
    }
    return s;
}

} // namespace

QList<FlagEntry> groupExtraCliFlagEntries(const QStringList &tokens, const QList<tuning::ServerHelpOption> &options)
{
    QHash<QString, bool> takesVal;
    for (const auto &opt : options)
        for (const QString &alias : opt.flags)
            takesVal.insert(alias, opt.takesValue());
    QList<FlagEntry> entries;
    const qsizetype n = tokens.size();
    qsizetype i = 0;
    while (i < n) {
        const QString tok = tokens[i];
        if (tok.isEmpty()) {
            ++i;
            continue;
        }
        if (tok.startsWith(QLatin1Char('-')) && tok.contains(QLatin1Char('=')) && !tok.startsWith(QLatin1String("-="))) {
            const qsizetype eq = tok.indexOf(QLatin1Char('='));
            const QString val = tok.mid(eq + 1);
            entries.append({tok.left(eq), val.isEmpty() ? QStringList{} : QStringList{val}});
            ++i;
            continue;
        }
        if (tok.startsWith(QLatin1Char('-')) && tok != QLatin1String("-")) {
            if (isTwoValueFlag(tok)) {
                QStringList vals;
                while (vals.size() < 2 && i + 1 < n) {
                    vals << tokens[i + 1];
                    ++i;
                }
                entries.append({tok, vals});
                ++i;
                continue;
            }
            const bool expects = takesVal.contains(tok) ? takesVal.value(tok) : tuning::argFlagsWithValues().contains(tok);
            if (expects && i + 1 < n) {
                entries.append({tok, {tokens[i + 1]}});
                i += 2;
                continue;
            }
            if (!takesVal.contains(tok) && i + 1 < n && !tokens[i + 1].startsWith(QLatin1Char('-'))) {
                entries.append({tok, {tokens[i + 1]}});
                i += 2;
                continue;
            }
            entries.append({tok, {}});
            ++i;
            continue;
        }
        entries.append({QString(), {tok}});
        ++i;
    }
    return entries;
}

QStringList flattenExtraCliFlagEntries(const QList<FlagEntry> &entries)
{
    QStringList out;
    for (const auto &[flag, vals] : entries) {
        if (!flag.isEmpty())
            out << flag;
        for (const QString &v : vals)
            if (!v.isEmpty())
                out << v;
    }
    return out;
}

QStringList extractOptionChoices(const tuning::ServerHelpOption &opt)
{
    if (!opt.takesValue())
        return {};
    QStringList raw;
    const QString hint = opt.valueHint.trimmed();
    if (!hint.isEmpty()) {
        const QString cleaned = stripChars(hint, QStringLiteral("[](){}<>"));
        if (cleaned.contains(QLatin1Char('|')))
            raw << cleaned.split(QLatin1Char('|'));
        else if (cleaned.contains(QLatin1Char(','))
                 && ((hint.startsWith(QLatin1Char('{')) && hint.endsWith(QLatin1Char('}')))
                     || (hint.startsWith(QLatin1Char('[')) && hint.endsWith(QLatin1Char(']')))))
            raw << cleaned.split(QLatin1Char(','));
    }
    const QString desc = opt.description;
    if (raw.isEmpty() && !desc.isEmpty()) {
        static const QRegularExpression allowed(
            QStringLiteral("(?:allowed\\s+values|valid\\s+values|supported\\s+values|choices)\\s*:\\s*([^()\\n.;]+)"),
            QRegularExpression::CaseInsensitiveOption);
        static const QRegularExpression brace(QStringLiteral("\\{([a-zA-Z0-9_.,|\\- ]{3,80})\\}"));
        static const QRegularExpression sep(QStringLiteral("[,|]"));
        if (const auto m = allowed.match(desc); m.hasMatch()) {
            raw << m.captured(1).split(sep);
        } else if (const auto mb = brace.match(desc);
                   mb.hasMatch() && (mb.captured(1).contains(QLatin1Char(',')) || mb.captured(1).contains(QLatin1Char('|')))) {
            raw << mb.captured(1).split(sep);
        }
    }
    QStringList seen;
    for (const QString &part : raw) {
        const QString tok = stripChars(part.trimmed(), QStringLiteral("'\"`[](){}<>"));
        if (tok.isEmpty() || tok.size() > 28)
            continue;
        if (std::any_of(tok.begin(), tok.end(), [](QChar c) { return c.isSpace(); }))
            continue;
        if (genericChoicePlaceholders().contains(tok.toUpper()))
            continue;
        if (!seen.contains(tok))
            seen << tok;
    }
    if (seen.size() < 2 || seen.size() > 14)
        return {};
    return seen;
}

const QList<ExtraFlagQuickPreset> &extraFlagQuickPresets()
{
    static const QList<ExtraFlagQuickPreset> presets = {
        {QStringLiteral("--no-reasoning-preserve"), {QStringLiteral("--no-reasoning-preserve")},
         QStringLiteral("Disable preserved thinking traces across conversation turns.")},
        {QStringLiteral("--reasoning off"), {QStringLiteral("--reasoning"), QStringLiteral("off")},
         QStringLiteral("Disable reasoning / thinking output on supported chat templates.")},
        {QStringLiteral("--spec-draft-p-min 0"), {QStringLiteral("--spec-draft-p-min"), QStringLiteral("0")},
         QStringLiteral("Disable the speculative draft confidence gate (required for DSpark heads without a confidence "
                        "head).")},
        {QStringLiteral("--webui-mcp-proxy"), {QStringLiteral("--webui-mcp-proxy")},
         QStringLiteral("Enable the built-in WebUI MCP proxy endpoint.")},
        {QStringLiteral("--no-webui"), {QStringLiteral("--no-webui")},
         QStringLiteral("Run the OpenAI-compatible HTTP API only without serving the browser WebUI.")},
        {QStringLiteral("--image-min-tokens 1024"), {QStringLiteral("--image-min-tokens"), QStringLiteral("1024")},
         QStringLiteral("Raise minimum vision token budget for sharper image detail (multimodal models).")},
    };
    return presets;
}

QWidget *makeFlagChip(const QString &text, const std::function<void()> &onRemove, const std::function<void()> &onClick,
                      const QString &tooltip)
{
    auto *chip = new QWidget;
    chip->setObjectName(QStringLiteral("flagChip"));
    chip->setSizePolicy(QSizePolicy::Maximum, QSizePolicy::Fixed);
    auto *row = new QHBoxLayout(chip);
    row->setContentsMargins(0, 0, 0, 0);
    row->setSpacing(0);

    auto *main = new QPushButton(text);
    main->setObjectName(QStringLiteral("flagChipLabel"));
    main->setStyleSheet(QString::fromLatin1(kChipMainQss));
    main->setCheckable(true);
    main->setChecked(true);
    main->setCursor(Qt::PointingHandCursor);
    if (!tooltip.isEmpty())
        main->setToolTip(tooltip);
    QObject::connect(main, &QPushButton::clicked, main, [main, onClick] {
        main->setChecked(true);
        if (onClick)
            onClick();
    });
    row->addWidget(main);

    auto *close = new QPushButton(QString::fromUtf8("×"));
    close->setObjectName(QStringLiteral("flagChipRemove"));
    close->setStyleSheet(QString::fromLatin1(kChipCloseQss));
    close->setCheckable(true);
    close->setChecked(true);
    close->setCursor(Qt::PointingHandCursor);
    close->setToolTip(gui::tr(QStringLiteral("Remove flag")));
    close->setFixedWidth(22);
    QObject::connect(close, &QPushButton::clicked, close, [onRemove] {
        if (onRemove)
            onRemove();
    });
    row->addWidget(close);
    return chip;
}

FlagsBrowserDialog::FlagsBrowserDialog(const QList<tuning::ServerHelpOption> &options, const QString &binaryLabel,
                                       QWidget *parent, std::optional<QStringList> initialTokens, const QString &focusFlag)
    : QDialog(parent), m_all(options), m_multiMode(initialTokens.has_value()), m_focusFlag(focusFlag.trimmed())
{
    setWindowTitle(QStringLiteral("Browse llama-server flags"));
    resize(820, 610);

    for (int i = 0; i < m_all.size(); ++i) {
        const QString pf = m_all[i].primaryFlag();
        if (!pf.isEmpty() && !m_optByPrimary.contains(pf))
            m_optByPrimary.insert(pf, i);
        for (const QString &alias : m_all[i].flags)
            if (!m_aliasToPrimary.contains(alias))
                m_aliasToPrimary.insert(alias, pf);
    }
    if (initialTokens) {
        for (const auto &[flag, vals] : groupExtraCliFlagEntries(*initialTokens, m_all)) {
            const QString pf = m_aliasToPrimary.value(flag);
            const tuning::ServerHelpOption *opt = pf.isEmpty() ? nullptr : optionByPrimary(pf);
            if (opt != nullptr && !opt->isRemoved) {
                if (isChecked(pf)) {
                    m_preservedTokens << flag << vals; // repeated flag stays intact
                } else {
                    m_checked.append({pf, vals.join(QLatin1Char(' '))});
                }
            } else {
                if (!flag.isEmpty())
                    m_preservedTokens << flag;
                m_preservedTokens << vals;
            }
        }
    }

    auto *layout = new QVBoxLayout(this);
    layout->setSpacing(6);

    auto *header = new QLabel(binaryLabel.isEmpty()
                                  ? QStringLiteral("Flags advertised by the currently selected llama-server binary.")
                                  : binaryLabel);
    header->setWordWrap(true);
    header->setProperty("themeRole", QStringLiteral("muted"));
    layout->addWidget(header);

    auto *searchRow = new QHBoxLayout;
    m_search = new QLineEdit;
    m_search->setPlaceholderText(
        QString::fromUtf8("Filter flags by name or description (e.g. tools, mcp, yarn, cors, video)…"));
    m_search->setClearButtonEnabled(true);
    connect(m_search, &QLineEdit::textChanged, this, &FlagsBrowserDialog::refreshList);
    searchRow->addWidget(m_search, 1);
    // Kept in sync with the clickable category pills (hidden, for compatibility).
    m_section = new QComboBox;
    m_section->addItem(QStringLiteral("All sections"), QString());
    QStringList seen;
    QHash<QString, int> sectionCounts;
    int totalCount = 0;
    for (const auto &opt : m_all) {
        if (!opt.section.isEmpty() && !opt.isRemoved) {
            ++sectionCounts[opt.section];
            ++totalCount;
        }
        if (!opt.section.isEmpty() && !seen.contains(opt.section)) {
            seen << opt.section;
            m_section->addItem(opt.section, opt.section);
        }
    }
    connect(m_section, &QComboBox::currentIndexChanged, this, [this] {
        const QString sec = m_section->currentData().toString();
        for (const auto &[s, btn] : m_sectionPills) {
            const QSignalBlocker b(btn);
            btn->setChecked(s == sec);
        }
        refreshList();
    });
    m_section->setVisible(false);
    searchRow->addWidget(m_section);
    m_hideRemoved = new QCheckBox(QStringLiteral("Hide removed"));
    m_hideRemoved->setChecked(true);
    connect(m_hideRemoved, &QCheckBox::toggled, this, &FlagsBrowserDialog::refreshList);
    searchRow->addWidget(m_hideRemoved);
    layout->addLayout(searchRow);

    // Clickable category filter pills + "Active (N)" toggle pill.
    auto *pillsWrap = new QWidget;
    auto *categoryFlow = new FlowLayout(pillsWrap);
    auto *allBtn = makePill(QStringLiteral("%1 (%2)").arg(gui::tr(QStringLiteral("All"))).arg(totalCount));
    allBtn->setChecked(true);
    connect(allBtn, &QPushButton::clicked, this, [this] { selectSectionPill(QString()); });
    categoryFlow->addWidget(allBtn);
    m_sectionPills.append({QString(), allBtn});
    for (const QString &sec : seen) {
        auto *btn = makePill(QStringLiteral("%1 (%2)").arg(sectionShortName(sec)).arg(sectionCounts.value(sec)));
        btn->setToolTip(sec);
        connect(btn, &QPushButton::clicked, this, [this, sec] { selectSectionPill(sec); });
        categoryFlow->addWidget(btn);
        m_sectionPills.append({sec, btn});
    }
    m_activePill = makePill(QStringLiteral("%1 (%2)").arg(gui::tr(QStringLiteral("Active"))).arg(m_checked.size()));
    m_activePill->setToolTip(QStringLiteral("Show only currently selected flags"));
    connect(m_activePill, &QPushButton::toggled, this, [this](bool on) {
        m_activeOnly = on;
        refreshList();
    });
    categoryFlow->addWidget(m_activePill);
    layout->addWidget(pillsWrap);

    auto *hint = new QLabel(
        QStringLiteral("Tick checkboxes to toggle multiple flags, or click a flag to choose its value below."));
    hint->setProperty("themeRole", QStringLiteral("muted"));
    hint->setStyleSheet(QStringLiteral("font-size: 11px;"));
    layout->addWidget(hint);

    m_list = new QListWidget;
    connect(m_list, &QListWidget::currentRowChanged, this, &FlagsBrowserDialog::onRowChanged);
    connect(m_list, &QListWidget::itemChanged, this, &FlagsBrowserDialog::onItemChanged);
    connect(m_list, &QListWidget::itemDoubleClicked, this, &FlagsBrowserDialog::onItemDoubleClicked);
    layout->addWidget(m_list, 1);

    // Detail card: enable toggle, description, enum value pills, value edit.
    auto *detailBox = new QGroupBox(QStringLiteral("Selected flag"));
    auto *detailLay = new QVBoxLayout(detailBox);
    detailLay->setContentsMargins(8, 6, 8, 6);
    detailLay->setSpacing(5);
    auto *detailTop = new QHBoxLayout;
    m_detailEnable = new QCheckBox(QStringLiteral("Enable flag"));
    connect(m_detailEnable, &QCheckBox::toggled, this, &FlagsBrowserDialog::onDetailEnableToggled);
    detailTop->addWidget(m_detailEnable);
    detailTop->addStretch(1);
    m_detailSection = new QLabel;
    m_detailSection->setProperty("themeRole", QStringLiteral("muted"));
    detailTop->addWidget(m_detailSection);
    detailLay->addLayout(detailTop);

    m_desc = new QPlainTextEdit;
    m_desc->setReadOnly(true);
    m_desc->setMaximumHeight(96);
    detailLay->addWidget(m_desc);

    m_choicesWrap = new QWidget;
    m_choicesFlow = new FlowLayout(m_choicesWrap);
    m_choicesWrap->setVisible(false);
    detailLay->addWidget(m_choicesWrap);

    auto *valRow = new QHBoxLayout;
    valRow->addWidget(new QLabel(QStringLiteral("Value (if required):")));
    m_value = new QLineEdit;
    m_value->setPlaceholderText(QStringLiteral("Leave blank for boolean switch"));
    connect(m_value, &QLineEdit::textEdited, this, &FlagsBrowserDialog::onValueEdited);
    connect(m_value, &QLineEdit::returnPressed, this, &FlagsBrowserDialog::acceptPrimaryAction);
    valRow->addWidget(m_value, 1);
    // Ready-made values for pattern flags such as --override-tensor.
    m_presets = new QComboBox;
    m_presets->setToolTip(QStringLiteral("Examples for this flag; picking one fills in the value"));
    connect(m_presets, &QComboBox::activated, this, [this](int i) {
        const QString v = m_presets->itemData(i).toString();
        if (v.isEmpty())
            return;
        m_value->setText(v);
        onValueEdited(v); // like a quick value: selects the flag with this value
    });
    valRow->addWidget(m_presets);
    detailLay->addLayout(valRow);
    layout->addWidget(detailBox);

    // Bottom live chip bar of the active selection.
    auto *selHeader = new QHBoxLayout;
    m_selLabel = new QLabel;
    m_selLabel->setProperty("themeRole", QStringLiteral("muted"));
    selHeader->addWidget(m_selLabel, 1);
    m_btnClearSel = makePill(QStringLiteral("Clear all"), false);
    connect(m_btnClearSel, &QPushButton::clicked, this, &FlagsBrowserDialog::clearAllSelections);
    selHeader->addWidget(m_btnClearSel);
    layout->addLayout(selHeader);
    m_selChipsWrap = new QWidget;
    m_selChipsFlow = new FlowLayout(m_selChipsWrap);
    layout->addWidget(m_selChipsWrap);

    auto *buttons = new QDialogButtonBox;
    m_addBtn = buttons->addButton(m_multiMode ? QStringLiteral("Apply flags") : QStringLiteral("Insert flag"),
                                  QDialogButtonBox::AcceptRole);
    buttons->addButton(QDialogButtonBox::Cancel);
    connect(buttons, &QDialogButtonBox::accepted, this, &FlagsBrowserDialog::acceptPrimaryAction);
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
    layout->addWidget(buttons);

    refreshList();
    rebuildSelectionChips();
    if (!m_focusFlag.isEmpty())
        focusOptionByFlag(m_focusFlag);
}

const tuning::ServerHelpOption *FlagsBrowserDialog::optionByPrimary(const QString &primaryFlag) const
{
    const auto it = m_optByPrimary.constFind(primaryFlag);
    return it == m_optByPrimary.cend() ? nullptr : &m_all[*it];
}

bool FlagsBrowserDialog::isChecked(const QString &primaryFlag) const
{
    for (const auto &[pf, v] : m_checked)
        if (pf == primaryFlag)
            return true;
    return false;
}

QString FlagsBrowserDialog::checkedValue(const QString &primaryFlag) const
{
    for (const auto &[pf, v] : m_checked)
        if (pf == primaryFlag)
            return v;
    return {};
}

void FlagsBrowserDialog::selectSectionPill(const QString &section)
{
    for (const auto &[sec, btn] : m_sectionPills) {
        const QSignalBlocker b(btn);
        btn->setChecked(sec == section);
    }
    const int idx = m_section->findData(section);
    if (idx >= 0 && m_section->currentIndex() != idx) {
        const QSignalBlocker b(m_section);
        m_section->setCurrentIndex(idx);
    }
    refreshList();
}

QString FlagsBrowserDialog::formatItemLabel(const tuning::ServerHelpOption &opt) const
{
    QString label = opt.flags.join(QStringLiteral(", "));
    if (!opt.valueHint.isEmpty())
        label += QLatin1Char(' ') + opt.valueHint;
    const QString pf = opt.primaryFlag();
    if (isChecked(pf) && !checkedValue(pf).isEmpty())
        label += QStringLiteral("   [= %1]").arg(checkedValue(pf));
    if (!opt.section.isEmpty())
        label += QStringLiteral("   [%1]").arg(opt.section);
    return label;
}

void FlagsBrowserDialog::focusOptionByFlag(const QString &flag)
{
    const QString target = m_aliasToPrimary.value(flag, flag);
    auto tryFocus = [&] {
        for (int i = 0; i < m_filtered.size(); ++i)
            if (m_filtered[i].primaryFlag() == target || m_filtered[i].flags.contains(flag)) {
                m_list->setCurrentRow(i);
                return true;
            }
        return false;
    };
    if (tryFocus())
        return;
    // Hidden behind a search/section/active filter: reset the filters.
    m_search->clear();
    m_activePill->setChecked(false);
    selectSectionPill(QString());
    tryFocus();
}

void FlagsBrowserDialog::refreshList()
{
    QString prevPrimary;
    const int curRow = m_list->currentRow();
    if (curRow >= 0 && curRow < m_filtered.size())
        prevPrimary = m_filtered[curRow].primaryFlag();
    const QString query = m_search->text().trimmed().toLower();
    const QString secFilter = m_section->currentData().toString();
    const bool hideRemoved = m_hideRemoved->isChecked();
    int restoreRow = 0;
    {
        m_updatingItem = true;
        const QSignalBlocker block(m_list);
        m_list->clear();
        m_filtered.clear();
        for (const auto &opt : m_all) {
            if (hideRemoved && opt.isRemoved)
                continue;
            if (!secFilter.isEmpty() && opt.section != secFilter)
                continue;
            if (m_activeOnly && !isChecked(opt.primaryFlag()))
                continue;
            QString haystack = opt.flags.join(QLatin1Char(' ')).toLower() + QLatin1Char(' ') + opt.valueHint.toLower()
                               + QLatin1Char(' ') + opt.description.toLower();
            for (const auto &preset : tuning::flagValuePresets(opt.primaryFlag()))
                haystack += QLatin1Char(' ') + preset.value.toLower() + QLatin1Char(' ') + preset.note.toLower();
            if (!query.isEmpty() && !haystack.contains(query))
                continue;
            if (opt.primaryFlag() == prevPrimary)
                restoreRow = int(m_filtered.size());
            m_filtered << opt;
            auto *item = new QListWidgetItem(formatItemLabel(opt));
            if (!opt.isRemoved) {
                item->setFlags(item->flags() | Qt::ItemIsUserCheckable);
                item->setCheckState(isChecked(opt.primaryFlag()) ? Qt::Checked : Qt::Unchecked);
            }
            m_list->addItem(item);
        }
        m_updatingItem = false;
    }
    if (!m_filtered.isEmpty()) {
        m_list->setCurrentRow(restoreRow);
        onRowChanged(restoreRow);
    } else {
        onRowChanged(-1);
    }
}

void FlagsBrowserDialog::rebuildChoicePills(const tuning::ServerHelpOption *opt, const QString &currentVal)
{
    m_choicesFlow->clearWidgets();
    m_choiceButtons.clear();
    if (opt == nullptr || opt->isRemoved) {
        m_choicesWrap->setVisible(false);
        return;
    }
    const QStringList choices = extractOptionChoices(*opt);
    if (choices.isEmpty()) {
        m_choicesWrap->setVisible(false);
        return;
    }
    auto *lbl = new QLabel(gui::tr(QStringLiteral("Quick values:")));
    lbl->setProperty("themeRole", QStringLiteral("muted"));
    lbl->setStyleSheet(QStringLiteral("font-size: 11px; padding-right: 2px;"));
    m_choicesFlow->addWidget(lbl);
    const QString cur = currentVal.trimmed().toLower();
    for (const QString &choice : choices) {
        auto *btn = makePill(choice);
        btn->setChecked(cur == choice.toLower() && isChecked(opt->primaryFlag()));
        connect(btn, &QPushButton::clicked, this, [this, choice] { pickChoiceValue(choice); });
        m_choicesFlow->addWidget(btn);
        m_choiceButtons << btn;
    }
    m_choicesWrap->setVisible(true);
}

void FlagsBrowserDialog::pickChoiceValue(const QString &choice)
{
    const int idx = m_list->currentRow();
    if (idx < 0 || idx >= m_filtered.size())
        return;
    const auto opt = m_filtered[idx];
    if (opt.isRemoved)
        return;
    m_updatingVal = true;
    m_value->setText(choice);
    m_updatingVal = false;
    setOptionChecked(opt, true, choice);
    for (QPushButton *btn : m_choiceButtons) {
        const QSignalBlocker b(btn);
        btn->setChecked(btn->text().toLower() == choice.toLower());
    }
}

void FlagsBrowserDialog::setOptionChecked(const tuning::ServerHelpOption &opt, bool checked, std::optional<QString> value)
{
    const QString pf = opt.primaryFlag();
    if (checked) {
        const QString val = value ? value->trimmed() : checkedValue(pf);
        const QString stored = opt.takesValue() ? val : QString();
        bool found = false;
        for (auto &entry : m_checked)
            if (entry.first == pf) {
                entry.second = stored;
                found = true;
            }
        if (!found)
            m_checked.append({pf, stored});
    } else {
        m_checked.removeIf([&](const QPair<QString, QString> &e) { return e.first == pf; });
    }
    m_updatingItem = true;
    for (int i = 0; i < m_filtered.size(); ++i)
        if (m_filtered[i].primaryFlag() == pf) {
            if (QListWidgetItem *item = m_list->item(i)) {
                item->setCheckState(checked ? Qt::Checked : Qt::Unchecked);
                item->setText(formatItemLabel(m_filtered[i]));
            }
            break;
        }
    m_updatingItem = false;
    const int cur = m_list->currentRow();
    if (cur >= 0 && cur < m_filtered.size() && m_filtered[cur].primaryFlag() == pf) {
        const QSignalBlocker b(m_detailEnable);
        m_detailEnable->setChecked(checked);
    }
    rebuildSelectionChips();
}

void FlagsBrowserDialog::onItemChanged(QListWidgetItem *item)
{
    if (m_updatingItem)
        return;
    const int row = m_list->row(item);
    if (row < 0 || row >= m_filtered.size())
        return;
    const auto opt = m_filtered[row];
    if (opt.isRemoved)
        return;
    const bool checked = item->checkState() == Qt::Checked;
    const QString curVal = (row == m_list->currentRow() && opt.takesValue()) ? m_value->text().trimmed()
                                                                            : checkedValue(opt.primaryFlag());
    setOptionChecked(opt, checked, curVal);
    if (m_activeOnly && !checked)
        refreshList();
}

void FlagsBrowserDialog::onItemDoubleClicked(QListWidgetItem *item)
{
    const int row = m_list->row(item);
    if (row < 0 || row >= m_filtered.size())
        return;
    const auto opt = m_filtered[row];
    if (opt.isRemoved)
        return;
    if (m_multiMode)
        setOptionChecked(opt, !isChecked(opt.primaryFlag()));
    else
        acceptCurrent();
}

void FlagsBrowserDialog::onDetailEnableToggled(bool checked)
{
    const int idx = m_list->currentRow();
    if (idx < 0 || idx >= m_filtered.size())
        return;
    const auto opt = m_filtered[idx];
    if (opt.isRemoved)
        return;
    setOptionChecked(opt, checked, opt.takesValue() ? m_value->text().trimmed() : QString());
    if (m_activeOnly && !checked)
        refreshList();
}

void FlagsBrowserDialog::onValueEdited(const QString &text)
{
    if (m_updatingVal)
        return;
    const int idx = m_list->currentRow();
    if (idx < 0 || idx >= m_filtered.size())
        return;
    const auto opt = m_filtered[idx];
    if (opt.isRemoved || !opt.takesValue())
        return;
    const QString val = text.trimmed();
    if (!val.isEmpty() || isChecked(opt.primaryFlag()))
        setOptionChecked(opt, true, val);
    const QString low = val.toLower();
    for (QPushButton *btn : m_choiceButtons) {
        const QSignalBlocker b(btn);
        btn->setChecked(!low.isEmpty() && btn->text().toLower() == low);
    }
}

void FlagsBrowserDialog::onRowChanged(int idx)
{
    if (idx < 0 || idx >= m_filtered.size()) {
        m_desc->setPlainText(QString());
        m_detailSection->setText(QString());
        {
            const QSignalBlocker b(m_detailEnable);
            m_detailEnable->setChecked(false);
            m_detailEnable->setEnabled(false);
        }
        m_presets->clear();
        m_presets->setVisible(false);
        m_value->setEnabled(false);
        m_value->clear();
        rebuildChoicePills(nullptr, QString());
        updateAcceptButton();
        return;
    }
    const auto opt = m_filtered[idx];
    const bool checked = isChecked(opt.primaryFlag());
    const QString curVal = checkedValue(opt.primaryFlag());
    m_detailSection->setText(opt.section.isEmpty() ? QString() : QStringLiteral("[%1]").arg(opt.section));
    {
        const QSignalBlocker b(m_detailEnable);
        m_detailEnable->setEnabled(!opt.isRemoved);
        m_detailEnable->setChecked(checked);
    }
    QStringList lines{opt.flags.join(QStringLiteral(", "))
                      + (opt.valueHint.isEmpty() ? QString() : QLatin1Char(' ') + opt.valueHint)};
    if (!opt.description.isEmpty())
        lines << opt.description;
    const auto presets = tuning::flagValuePresets(opt.primaryFlag());
    m_presets->clear();
    if (!presets.isEmpty()) {
        lines << QString() << QStringLiteral("Examples:");
        m_presets->addItem(QString::fromUtf8("Examples…"), QString());
        for (const auto &preset : presets) {
            lines << QStringLiteral("  %1   (%2)").arg(preset.value, preset.note);
            m_presets->addItem(preset.value, preset.value);
            m_presets->setItemData(m_presets->count() - 1, preset.note, Qt::ToolTipRole);
        }
    }
    m_presets->setVisible(!presets.isEmpty() && opt.takesValue());
    m_desc->setPlainText(lines.join(QLatin1Char('\n')).trimmed());
    m_updatingVal = true;
    m_value->setEnabled(opt.takesValue() && !opt.isRemoved);
    if (opt.takesValue()) {
        m_value->setText(curVal);
        m_value->setPlaceholderText(opt.valueHint);
        // Searched for a preset value (e.g. "per_layer_token_embd"): fill it in.
        const QString query = m_search->text().trimmed().toLower();
        if (!query.isEmpty() && m_value->text().trimmed().isEmpty())
            for (const auto &preset : presets)
                if (preset.value.toLower().contains(query)) {
                    m_value->setText(preset.value);
                    break;
                }
    } else {
        m_value->clear();
        m_value->setPlaceholderText(QStringLiteral("Boolean switch (no value needed)"));
    }
    m_updatingVal = false;
    rebuildChoicePills(&opt, curVal);
    updateAcceptButton();
}

void FlagsBrowserDialog::rebuildSelectionChips()
{
    m_selChipsFlow->clearWidgets();
    int total = int(m_checked.size());
    m_activePill->setText(QStringLiteral("%1 (%2)").arg(gui::tr(QStringLiteral("Active"))).arg(total));
    for (const auto &[pf, val] : m_checked) {
        const tuning::ServerHelpOption *opt = optionByPrimary(pf);
        const QString label = val.isEmpty() ? pf : QStringLiteral("%1 = %2").arg(pf, val);
        const QString flag = pf;
        m_selChipsFlow->addWidget(makeFlagChip(
            label, [this, flag] { removeCheckedFlag(flag); }, [this, flag] { focusOptionByFlag(flag); },
            opt != nullptr ? opt->description : pf));
    }
    const auto preserved = groupExtraCliFlagEntries(m_preservedTokens);
    for (int i = 0; i < preserved.size(); ++i) {
        const auto &[flag, vals] = preserved[i];
        const QString label = (!flag.isEmpty() && !vals.isEmpty())
                                  ? QStringLiteral("%1 = %2").arg(flag, vals.join(QLatin1Char(' ')))
                                  : (!flag.isEmpty() ? flag : vals.join(QLatin1Char(' ')));
        m_selChipsFlow->addWidget(makeFlagChip(label, [this, i] { removePreservedEntry(i); }, {},
                                               gui::tr(QStringLiteral("Custom / repeated CLI flag preserved as-is"))));
        ++total;
    }
    if (total == 0) {
        m_selLabel->setText(gui::tr(QStringLiteral("Selected flags: none")));
        m_selChipsWrap->setVisible(false);
        m_btnClearSel->setEnabled(false);
    } else {
        m_selLabel->setText(QStringLiteral("%1 (%2):").arg(gui::tr(QStringLiteral("Selected flags"))).arg(total));
        m_selChipsWrap->setVisible(true);
        m_btnClearSel->setEnabled(true);
    }
    updateAcceptButton();
}

void FlagsBrowserDialog::removeCheckedFlag(const QString &primaryFlag)
{
    if (const tuning::ServerHelpOption *opt = optionByPrimary(primaryFlag)) {
        const auto copy = *opt;
        setOptionChecked(copy, false);
    } else {
        m_checked.removeIf([&](const QPair<QString, QString> &e) { return e.first == primaryFlag; });
        rebuildSelectionChips();
    }
    if (m_activeOnly)
        refreshList();
}

void FlagsBrowserDialog::removePreservedEntry(int entryIndex)
{
    auto entries = groupExtraCliFlagEntries(m_preservedTokens);
    if (entryIndex >= 0 && entryIndex < entries.size()) {
        entries.removeAt(entryIndex);
        m_preservedTokens = flattenExtraCliFlagEntries(entries);
        rebuildSelectionChips();
    }
}

void FlagsBrowserDialog::clearAllSelections()
{
    m_checked.clear();
    m_preservedTokens.clear();
    refreshList();
    rebuildSelectionChips();
}

QStringList FlagsBrowserDialog::buildCheckedTokens() const
{
    QStringList tokens = m_preservedTokens;
    for (const auto &[pf, val] : m_checked) {
        const tuning::ServerHelpOption *opt = optionByPrimary(pf);
        tokens << pf;
        if (opt != nullptr && opt->takesValue() && !val.trimmed().isEmpty()) {
            if (isTwoValueFlag(pf))
                tokens << val.trimmed().split(QRegularExpression(QStringLiteral("\\s+")), Qt::SkipEmptyParts).mid(0, 2);
            else
                tokens << val.trimmed();
        }
    }
    return tokens;
}

void FlagsBrowserDialog::updateAcceptButton()
{
    if (m_addBtn == nullptr)
        return;
    const int count = int(m_checked.size() + groupExtraCliFlagEntries(m_preservedTokens).size());
    if (m_multiMode) {
        m_addBtn->setText(count ? QStringLiteral("%1 (%2)").arg(gui::tr(QStringLiteral("Apply flags"))).arg(count)
                                : gui::tr(QStringLiteral("Apply flags")));
        m_addBtn->setEnabled(true);
        return;
    }
    if (count > 0) {
        m_addBtn->setText(QStringLiteral("%1 (%2)").arg(gui::tr(QStringLiteral("Insert selected"))).arg(count));
        m_addBtn->setEnabled(true);
        return;
    }
    m_addBtn->setText(gui::tr(QStringLiteral("Insert flag")));
    const int idx = m_list->currentRow();
    m_addBtn->setEnabled(idx >= 0 && idx < m_filtered.size() && !m_filtered[idx].isRemoved);
}

void FlagsBrowserDialog::acceptPrimaryAction()
{
    if (m_multiMode || !m_checked.isEmpty() || !m_preservedTokens.isEmpty()) {
        m_selectedTokens = buildCheckedTokens();
        accept();
        return;
    }
    acceptCurrent();
}

void FlagsBrowserDialog::acceptCurrent()
{
    const int idx = m_list->currentRow();
    if (idx < 0 || idx >= m_filtered.size())
        return;
    const auto &opt = m_filtered[idx];
    if (opt.isRemoved)
        return;
    QStringList tokens{opt.primaryFlag()};
    if (opt.takesValue()) {
        const QString val = m_value->text().trimmed();
        if (!val.isEmpty()) {
            if (isTwoValueFlag(opt.primaryFlag()))
                tokens << val.split(QRegularExpression(QStringLiteral("\\s+")), Qt::SkipEmptyParts).mid(0, 2);
            else
                tokens << val;
        }
    }
    m_selectedTokens = tokens;
    accept();
}

} // namespace autotuner::gui
