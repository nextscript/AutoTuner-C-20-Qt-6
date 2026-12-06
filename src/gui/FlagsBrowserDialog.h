#pragma once
// Port of qt_launcher.LlamaFlagsBrowserDialog: searchable picker for every CLI
// flag advertised by the selected llama-server's --help (Expert panel,
// "Browse flags…" next to Extra CLI flags). Since 5.7.2 a multi-select picker
// with checkboxes, category pills, an "Active (N)" filter, clickable enum
// value pills and a live chip bar; without initial tokens it keeps the legacy
// single-flag "Insert flag" behaviour.

#include "tuning/CommandFlags.h"

#include <QDialog>
#include <QHash>
#include <QPair>

#include <functional>
#include <optional>

class QCheckBox;
class QComboBox;
class QGroupBox;
class QLabel;
class QLineEdit;
class QListWidget;
class QListWidgetItem;
class QPlainTextEdit;
class QPushButton;

namespace autotuner::gui {

class FlowLayout;

// _group_extra_cli_flag_entries: flat CLI tokens -> (flag, values) entries.
using FlagEntry = QPair<QString, QStringList>;
QList<FlagEntry> groupExtraCliFlagEntries(const QStringList &tokens,
                                          const QList<tuning::ServerHelpOption> &options = {});
// _flatten_extra_cli_flag_entries
QStringList flattenExtraCliFlagEntries(const QList<FlagEntry> &entries);
// _extract_option_choices: clickable enum choices of a value flag (2..14 or none).
QStringList extractOptionChoices(const tuning::ServerHelpOption &opt);

struct ExtraFlagQuickPreset {
    QString label;
    QStringList tokens;
    QString tooltip;
};
// _EXTRA_FLAG_QUICK_PRESETS
const QList<ExtraFlagQuickPreset> &extraFlagQuickPresets();

// _make_flag_chip: rounded pill with a label button and an "×" remove button.
QWidget *makeFlagChip(const QString &text, const std::function<void()> &onRemove,
                      const std::function<void()> &onClick = {}, const QString &tooltip = {});

extern const char *const kPillButtonQss;

class FlagsBrowserDialog : public QDialog {
    Q_OBJECT
public:
    explicit FlagsBrowserDialog(const QList<tuning::ServerHelpOption> &options, const QString &binaryLabel = {},
                                QWidget *parent = nullptr, std::optional<QStringList> initialTokens = std::nullopt,
                                const QString &focusFlag = {});
    // Flag plus value token(s) chosen by the user (empty when cancelled). In
    // multi-select mode: the complete new Extra CLI flag token list.
    QStringList selectedTokens() const { return m_selectedTokens; }

private:
    void refreshList();
    void onRowChanged(int idx);
    void acceptCurrent();
    void acceptPrimaryAction();
    void selectSectionPill(const QString &section);
    QString formatItemLabel(const tuning::ServerHelpOption &opt) const;
    void focusOptionByFlag(const QString &flag);
    void rebuildChoicePills(const tuning::ServerHelpOption *opt, const QString &currentVal);
    void pickChoiceValue(const QString &choice);
    void setOptionChecked(const tuning::ServerHelpOption &opt, bool checked, std::optional<QString> value = std::nullopt);
    void onItemChanged(QListWidgetItem *item);
    void onItemDoubleClicked(QListWidgetItem *item);
    void onDetailEnableToggled(bool checked);
    void onValueEdited(const QString &text);
    void rebuildSelectionChips();
    void removeCheckedFlag(const QString &primaryFlag);
    void removePreservedEntry(int entryIndex);
    void clearAllSelections();
    QStringList buildCheckedTokens() const;
    void updateAcceptButton();
    bool isChecked(const QString &primaryFlag) const;
    QString checkedValue(const QString &primaryFlag) const;
    const tuning::ServerHelpOption *optionByPrimary(const QString &primaryFlag) const;

    QList<tuning::ServerHelpOption> m_all;
    QList<tuning::ServerHelpOption> m_filtered;
    QStringList m_selectedTokens;
    bool m_multiMode = false;
    bool m_activeOnly = false;
    bool m_updatingItem = false;
    bool m_updatingVal = false;
    QString m_focusFlag;
    QHash<QString, int> m_optByPrimary; // primary flag -> index into m_all
    QHash<QString, QString> m_aliasToPrimary;
    QList<QPair<QString, QString>> m_checked; // insertion-ordered primary flag -> value
    QStringList m_preservedTokens;

    QLineEdit *m_search = nullptr;
    QComboBox *m_section = nullptr;
    QCheckBox *m_hideRemoved = nullptr;
    QList<QPair<QString, QPushButton *>> m_sectionPills;
    QPushButton *m_activePill = nullptr;
    QListWidget *m_list = nullptr;
    QCheckBox *m_detailEnable = nullptr;
    QLabel *m_detailSection = nullptr;
    QPlainTextEdit *m_desc = nullptr;
    QWidget *m_choicesWrap = nullptr;
    FlowLayout *m_choicesFlow = nullptr;
    QList<QPushButton *> m_choiceButtons;
    QLineEdit *m_value = nullptr;
    QComboBox *m_presets = nullptr;
    QLabel *m_selLabel = nullptr;
    QPushButton *m_btnClearSel = nullptr;
    QWidget *m_selChipsWrap = nullptr;
    FlowLayout *m_selChipsFlow = nullptr;
    QPushButton *m_addBtn = nullptr;
};

} // namespace autotuner::gui
