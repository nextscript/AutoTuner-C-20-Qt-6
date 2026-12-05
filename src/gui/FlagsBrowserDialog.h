#pragma once
// Port of qt_launcher.LlamaFlagsBrowserDialog: searchable picker for every CLI
// flag advertised by the selected llama-server's --help (Expert panel,
// "Browse flags…" next to Extra CLI flags).

#include "tuning/CommandFlags.h"

#include <QDialog>

class QCheckBox;
class QComboBox;
class QLineEdit;
class QListWidget;
class QPlainTextEdit;
class QPushButton;

namespace autotuner::gui {

class FlagsBrowserDialog : public QDialog {
    Q_OBJECT
public:
    explicit FlagsBrowserDialog(const QList<tuning::ServerHelpOption> &options, const QString &binaryLabel = {},
                                QWidget *parent = nullptr);
    // Flag plus value token(s) chosen by the user (empty when cancelled).
    QStringList selectedTokens() const { return m_selectedTokens; }

private:
    void refreshList();
    void onRowChanged(int idx);
    void acceptCurrent();

    QList<tuning::ServerHelpOption> m_all;
    QList<tuning::ServerHelpOption> m_filtered;
    QStringList m_selectedTokens;
    QLineEdit *m_search = nullptr;
    QComboBox *m_section = nullptr;
    QCheckBox *m_hideRemoved = nullptr;
    QListWidget *m_list = nullptr;
    QPlainTextEdit *m_desc = nullptr;
    QLineEdit *m_value = nullptr;
    QComboBox *m_presets = nullptr;
    QPushButton *m_addBtn = nullptr;
};

} // namespace autotuner::gui
