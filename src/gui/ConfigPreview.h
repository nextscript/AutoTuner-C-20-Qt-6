// Card-based Auto Settings preview (upstream 5.7.4 _ConfigPreviewWidget).
// Model identity with profile / mode badges and capability chips, four metric
// tiles (Context, Placement, KV cache, Compute), collapsible profile notes,
// Runtime & Tuning rows with sampling pills, a colour-coded memory estimate and
// info / warning callouts. setPlainText / toPlainText / setPlaceholderText keep
// the text-box contract for status messages and for copying the summary.
#pragma once

#include <QList>
#include <QScrollArea>
#include <QString>

#include <optional>
#include <utility>

class QFrame;
class QLabel;
class QPushButton;
class QTimer;
class QVBoxLayout;

namespace autotuner::gui {

// _blend_hex: alpha-blend two opaque #RRGGBB colours into an opaque #rrggbb.
QString blendHex(const QString &fgHex, const QString &bgHex, double alpha);

struct ConfigSummary {
    struct Chip {
        bool active = false;
        QString label;
        QString tooltip;
    };
    struct Metric {
        QString title;
        QString value;
        QString sub;
    };
    // Runtime rows: tone "" / "success" / "warning". Totals: `tone` holds the detail text.
    struct Row {
        QString key;
        QString value;
        QString tone;
    };
    struct MemoryRow {
        QString paletteKey; // model, kv, moe, vision_draft, compute, lazy, prompt
        QString label;
        QString value;
        QString detail;
    };

    QString modelName;
    QString settingsProfile = QStringLiteral("Auto");
    QString perfTarget;
    QString mode;
    QString profileName;
    QString profileFile;
    QString requiresBinary;
    QString profileNotes;
    QList<Chip> featureChips;
    QList<Metric> heroMetrics;
    QList<Row> runtimeRows;
    QList<std::pair<QString, QString>> samplingPills;
    QList<MemoryRow> memoryRows;
    QList<Row> memoryTotals;
    QString memoryFootnote;
    QString memorySummaryBadge;
    QString memorySummaryTone = QStringLiteral("success"); // success / warning / error
    QList<std::pair<QString, QString>> callouts;           // (info / warning / error, text)
};

class ConfigPreviewWidget : public QScrollArea {
    Q_OBJECT
public:
    explicit ConfigPreviewWidget(QWidget *parent = nullptr);

    void setPlaceholderText(const QString &text);
    QString toPlainText() const { return m_plainText; }
    // A status message (no configuration): one card, toned by its content.
    void setPlainText(const QString &text);
    void setConfigSummary(const ConfigSummary &sum, const QString &plainText);
    // Re-render with the current theme colours and application font size.
    void refreshTheme();

    const std::optional<ConfigSummary> &summary() const { return m_lastData; }

private:
    void clearCards();
    void copySummary();
    void resetCopyButton();
    QFrame *makeCard(QVBoxLayout *&layout);
    QLabel *makePill(const QString &text, const QString &bg, const QString &fg, const QString &border, bool bold = false,
                     const QString &tooltip = QString(), bool mono = false);
    void renderStatusCard(const QString &text, const QString &tone);
    void renderSummaryCards(const ConfigSummary &sum);

    QString m_plainText;
    QString m_placeholderText;
    std::optional<ConfigSummary> m_lastData;
    bool m_notesExpanded = false;
    QString m_lastModelKey;
    QTimer *m_copyResetTimer = nullptr;
    QPushButton *m_copyBtn = nullptr;
    QWidget *m_container = nullptr;
    QVBoxLayout *m_root = nullptr;
};

} // namespace autotuner::gui
