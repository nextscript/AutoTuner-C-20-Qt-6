#include "gui/FlagsBrowserDialog.h"

#include <QCheckBox>
#include <QComboBox>
#include <QDialogButtonBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QRegularExpression>
#include <QVBoxLayout>

namespace autotuner::gui {

FlagsBrowserDialog::FlagsBrowserDialog(const QList<tuning::ServerHelpOption> &options, const QString &binaryLabel,
                                       QWidget *parent)
    : QDialog(parent), m_all(options)
{
    setWindowTitle(QStringLiteral("Browse llama-server flags"));
    resize(760, 520);
    auto *layout = new QVBoxLayout(this);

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
    connect(m_search, &QLineEdit::textChanged, this, &FlagsBrowserDialog::refreshList);
    searchRow->addWidget(m_search, 1);
    m_section = new QComboBox;
    m_section->addItem(QStringLiteral("All sections"), QString());
    QStringList seen;
    for (const auto &opt : m_all)
        if (!opt.section.isEmpty() && !seen.contains(opt.section)) {
            seen << opt.section;
            m_section->addItem(opt.section, opt.section);
        }
    connect(m_section, &QComboBox::currentIndexChanged, this, &FlagsBrowserDialog::refreshList);
    searchRow->addWidget(m_section);
    m_hideRemoved = new QCheckBox(QStringLiteral("Hide removed"));
    m_hideRemoved->setChecked(true);
    connect(m_hideRemoved, &QCheckBox::toggled, this, &FlagsBrowserDialog::refreshList);
    searchRow->addWidget(m_hideRemoved);
    layout->addLayout(searchRow);

    m_list = new QListWidget;
    connect(m_list, &QListWidget::currentRowChanged, this, &FlagsBrowserDialog::onRowChanged);
    connect(m_list, &QListWidget::itemDoubleClicked, this, [this] { acceptCurrent(); });
    layout->addWidget(m_list, 1);

    m_desc = new QPlainTextEdit;
    m_desc->setReadOnly(true);
    m_desc->setMaximumHeight(110);
    layout->addWidget(m_desc);

    auto *valRow = new QHBoxLayout;
    valRow->addWidget(new QLabel(QStringLiteral("Value (if required):")));
    m_value = new QLineEdit;
    m_value->setPlaceholderText(QStringLiteral("Leave blank for boolean switch"));
    connect(m_value, &QLineEdit::returnPressed, this, &FlagsBrowserDialog::acceptCurrent);
    valRow->addWidget(m_value, 1);
    // Ready-made values for pattern flags such as --override-tensor.
    m_presets = new QComboBox;
    m_presets->setToolTip(QStringLiteral("Examples for this flag; picking one fills in the value"));
    connect(m_presets, &QComboBox::activated, this, [this](int i) {
        const QString v = m_presets->itemData(i).toString();
        if (!v.isEmpty())
            m_value->setText(v);
    });
    valRow->addWidget(m_presets);
    layout->addLayout(valRow);

    auto *buttons = new QDialogButtonBox;
    m_addBtn = buttons->addButton(QStringLiteral("Insert flag"), QDialogButtonBox::AcceptRole);
    buttons->addButton(QDialogButtonBox::Cancel);
    connect(buttons, &QDialogButtonBox::accepted, this, &FlagsBrowserDialog::acceptCurrent);
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
    layout->addWidget(buttons);

    refreshList();
}

void FlagsBrowserDialog::refreshList()
{
    const QString query = m_search->text().trimmed().toLower();
    const QString secFilter = m_section->currentData().toString();
    const bool hideRemoved = m_hideRemoved->isChecked();
    const QSignalBlocker block(m_list);
    m_list->clear();
    m_filtered.clear();
    for (const auto &opt : m_all) {
        if (hideRemoved && opt.isRemoved)
            continue;
        if (!secFilter.isEmpty() && opt.section != secFilter)
            continue;
        QString haystack = opt.flags.join(QLatin1Char(' ')).toLower() + QLatin1Char(' ') + opt.valueHint.toLower()
                           + QLatin1Char(' ') + opt.description.toLower();
        for (const auto &preset : tuning::flagValuePresets(opt.primaryFlag()))
            haystack += QLatin1Char(' ') + preset.value.toLower() + QLatin1Char(' ') + preset.note.toLower();
        if (!query.isEmpty() && !haystack.contains(query))
            continue;
        m_filtered << opt;
        QString label = opt.flags.join(QStringLiteral(", "));
        if (!opt.valueHint.isEmpty())
            label += QLatin1Char(' ') + opt.valueHint;
        if (!opt.section.isEmpty())
            label += QStringLiteral("   [%1]").arg(opt.section);
        m_list->addItem(label);
    }
    if (!m_filtered.isEmpty()) {
        m_list->setCurrentRow(0);
        onRowChanged(0);
    } else {
        onRowChanged(-1);
    }
}

void FlagsBrowserDialog::onRowChanged(int idx)
{
    if (idx < 0 || idx >= m_filtered.size()) {
        m_desc->setPlainText(QString());
        m_presets->clear();
        m_presets->setVisible(false);
        m_value->setEnabled(false);
        m_addBtn->setEnabled(false);
        return;
    }
    const auto &opt = m_filtered[idx];
    QStringList lines{opt.flags.join(QStringLiteral(", "))
                          + (opt.valueHint.isEmpty() ? QString() : QLatin1Char(' ') + opt.valueHint),
                      QStringLiteral("[%1]").arg(opt.section), QString(), opt.description};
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
    m_value->setEnabled(opt.takesValue());
    if (opt.takesValue()) {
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
    m_addBtn->setEnabled(!opt.isRemoved);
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
            if (opt.primaryFlag() == QLatin1String("--control-vector-layer-range"))
                tokens << val.split(QRegularExpression(QStringLiteral("\\s+")), Qt::SkipEmptyParts).mid(0, 2);
            else
                tokens << val;
        }
    }
    m_selectedTokens = tokens;
    accept();
}

} // namespace autotuner::gui
