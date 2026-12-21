#pragma once
// Port of qt_launcher.ExpertPanel: editable replacement for the read-only
// configuration preview. Auto mode pins the edited value and re-runs
// compute_config around it; Manual mode assembles the TunedConfig straight
// from the widgets. Edits are autosaved (debounced) as per-model snapshots.

#include "core/PyCompat.h"
#include "hardware/HardwareTypes.h"
#include "llama/LlamaRuntime.h"
#include "tuning/MoeFit.h"
#include "tuning/ModelOverrides.h"
#include "tuning/TunedConfig.h"

#include <QHash>
#include <QList>
#include <QSet>
#include <QWidget>

#include <functional>
#include <optional>

class QCheckBox;
class QComboBox;
class QDoubleSpinBox;
class QLabel;
class QLineEdit;
class QPushButton;
class QSpinBox;
class QTimer;

namespace autotuner::gui {

class SliderSpinRow;

// ExpertPanel._KV_QUANT_OPTIONS / _NUMA_OPTIONS (also used by the control API).
const QStringList &expertKvQuantOptions();
const QStringList &expertNumaOptions();

// _show_turbo_kv_fork_warning; true when the dialog was shown.
bool showTurboKvForkWarning(QWidget *parent);

struct ParsedReasoning {
    QString reasoning = QStringLiteral("auto");
    int budget = -1;
    QStringList leftover;
};
// ExpertPanel._parse_reasoning_from_extras
ParsedReasoning parseReasoningFromExtras(const QStringList &extras);

struct ParsedModeledValues {
    QString reasoningFormat = QStringLiteral("auto");
    int sleepIdleSeconds = -1;
    QString specDraftSampling = QStringLiteral("auto");
    int specDraftNUbatch = 0;
    QStringList leftover;
};
// ExpertPanel._parse_modeled_value_extras
ParsedModeledValues parseModeledValueExtras(const QStringList &extras);

struct ParsedReasoningBudget {
    QString message;
    int budgetMin = -1;
    QStringList leftover;
};
// ExpertPanel._parse_reasoning_budget_extras: --reasoning-budget-message and
// the fork-only --reasoning-budget-min.
ParsedReasoningBudget parseReasoningBudgetExtras(const QStringList &extras);

class ExpertPanel : public QWidget {
    Q_OBJECT
public:
    using RecomputeFn = std::function<std::optional<tuning::TunedConfig>(const Json &forceOverrides)>;

    explicit ExpertPanel(QWidget *parent = nullptr);

    QString mode() const { return m_mode; }
    void configureForModel(const tuning::TunedConfig &cfg, const hardware::SystemInfo &system, long long nativeCtx,
                           long long profileMax, RecomputeFn recompute);
    std::optional<tuning::TunedConfig> currentConfig();
    Json makeSnapshot() const;
    void flushPendingSave();
    void stopPendingSave();
    void restoreFromSnapshot(const Json &snap);
    void resetToAuto();
    // Capabilities of the selected llama.cpp binary/backend: MoE cache tiers
    // and the KV types for the K/V selectors (base list + supported
    // experimental types such as q2_1). known=false: not probed.
    void setRuntimeCapabilities(bool known, const llama::MoeCacheCapabilities &moe,
                                const llama::KvCacheCapabilities &kv, const QStringList &runtimeBackends);
    // What llama.cpp picked at the last start in native MoE mode ("" = unknown).
    void setMoeFitSummary(const QString &summary);
    // 5.7.3: what the selected model's GGUF allows for the two modeled
    // --override-kv entries (active experts, sparse-attention top-k).
    void setModelOverrideInfo(const tuning::ExpertOverrideInfo &expert, const tuning::IndexerTopKInfo &indexer);
    // 5.7.3: --override-kv / --yarn-attn-factor / --reasoning-budget-min
    // support of the selected binary (known=false: not probed).
    void setOverrideCapabilities(const llama::OverrideCapabilities &caps);
    // llama-server used by "Browse flags…" (empty: none selected).
    void setServerBinary(const QString &binary, std::optional<int> buildNumber);

signals:
    void configChanged(const autotuner::tuning::TunedConfig &cfg);
    void modeChanged(const QString &mode);
    void closeRequested();
    void stateChanged(const QString &snapshotJson);
    void resetRequested();
    // 5.8.8: "Optimize for a target speed..." in the MoE section.
    void targetSpeedRequested();

private:
    void buildWidgets();
    void setMode(const QString &mode);
    void populateFromCfg(const tuning::TunedConfig &cfg);
    void updateCtxStatusLabels(const tuning::TunedConfig &cfg);
    static void setCombo(QComboBox *combo, const QString &value);
    void onKvQuantChanged(const QString &kind, const QString &value);
    void onEdit(const QString &kind, bool forceImmediate = false);
    void onSliderReleased(const QString &kind);
    void flushDragRecompute();
    void refreshSliders();
    void recompute(const Json &forceOverrides, bool overlayWidgets = true);
    std::optional<tuning::TunedConfig> buildManualConfig() const;
    int suggestedParallelCount() const;
    Json widgetsToValues() const;
    void scheduleSave();
    void emitStateChanged();
    void updateMoeCacheWidgets();
    QStringList moeFitOverrides() const; // values the user keeps in native mode
    void keepMoeValue(const QString &key); // an edit in native mode is an override
    void updateOverrideWidgets();
    void onIndexerTopKChanged(int value);
    static void setComboItems(QComboBox *combo, const QStringList &items);
    void browseServerFlags(const QString &focusFlag = {});
    // 5.7.2: active Extra CLI flag chips, count badge, Clear button, quick pills.
    void syncExtraFlagChips();
    void removeExtraFlagEntry(int entryIndex);
    void toggleExtraFlagPreset(const QStringList &presetTokens, bool checked);

    RecomputeFn m_recompute;
    Json m_keptValues = Json::object(); // profile values without a control
    int m_keptDraftNMax = 0;
    Json m_userPins = Json::object();
    // 5.8.0 _noncascading_edits: threads / batch / ubatch / load-mode values the user
    // changed in Auto mode; only these overlay the recomputed plan.
    QSet<QString> m_noncascadingEdits;
    std::optional<tuning::TunedConfig> m_lastCfg;
    std::optional<hardware::SystemInfo> m_system;
    long long m_nativeCtx = 0;
    long long m_profileMax = 8192;
    bool m_populating = false;
    bool m_turboWarningShown = false;
    QString m_mode = QStringLiteral("auto");
    QTimer *m_saveTimer = nullptr;
    QTimer *m_hideSavedTimer = nullptr;
    // Slider rows of the spin boxes; the ones that pin an Auto-mode value by kind.
    QList<SliderSpinRow *> m_sliderRows;
    QHash<QString, SliderSpinRow *> m_dragRows;
    QString m_pendingDragKind;
    QTimer *m_dragTimer = nullptr;

    QPushButton *m_btnAuto = nullptr;
    QPushButton *m_btnManual = nullptr;
    QPushButton *m_btnReset = nullptr;
    QPushButton *m_btnClose = nullptr;
    QLabel *m_savedLbl = nullptr;
    QWidget *m_inner = nullptr;
    QSpinBox *m_spCtx = nullptr;
    QComboBox *m_cbCacheK = nullptr;
    QComboBox *m_cbCacheV = nullptr;
    QSpinBox *m_spNgl = nullptr;
    QSpinBox *m_spNcpumoe = nullptr;
    QSpinBox *m_spExpertUsed = nullptr;
    QLabel *m_lblExpertUsedStatus = nullptr;
    QSpinBox *m_spIndexerTopK = nullptr;
    QLabel *m_lblIndexerStatus = nullptr;
    QDoubleSpinBox *m_spYarnAttn = nullptr;
    std::optional<tuning::ExpertOverrideInfo> m_expertOvInfo;
    std::optional<tuning::IndexerTopKInfo> m_indexerOvInfo;
    llama::OverrideCapabilities m_overrideCaps;
    QComboBox *m_cbMoeCacheMode = nullptr;
    QSpinBox *m_spMoeDeviceMib = nullptr;
    QSpinBox *m_spMoeHostMib = nullptr;
    QLabel *m_lblMoeStatus = nullptr;
    QWidget *m_moeKeepBox = nullptr;
    QMap<QString, QCheckBox *> m_moeKeep; // key of moeFitManagedKeys() -> "keep my value"
    QString m_moeFitSummary;
    QPushButton *m_btnMoeTarget = nullptr;
    QString m_moeFitBinaryNote; // why a restored native setup may now pick other values
    QLabel *m_lblCtxParallelInfo = nullptr; // 5.8.0: unified / split pool summary
    QLabel *m_lblPleModeStatus = nullptr;   // 5.8.1: resident / auto lazy / lazy PLE table
    bool m_capsKnown = false;
    llama::MoeCacheCapabilities m_moeCaps;
    QSpinBox *m_spThreads = nullptr;
    QSpinBox *m_spBatchThreads = nullptr;
    QSpinBox *m_spBatch = nullptr;
    QSpinBox *m_spUbatch = nullptr;
    QSpinBox *m_spParallel = nullptr;
    QCheckBox *m_chkParallel = nullptr;
    QCheckBox *m_chkFa = nullptr;
    QComboBox *m_cbLoadMode = nullptr;
    QCheckBox *m_chkJinja = nullptr;
    QCheckBox *m_chkVerbose = nullptr;
    QCheckBox *m_chkMetrics = nullptr;
    QCheckBox *m_chkSlotsApi = nullptr;
    QComboBox *m_cbChatAgent = nullptr;
    QComboBox *m_cbKvUnified = nullptr;
    QCheckBox *m_chkBackendSampling = nullptr;
    QCheckBox *m_chkSwaFull = nullptr;
    QCheckBox *m_chkNoWarmup = nullptr;
    QCheckBox *m_chkConnect = nullptr;
    QSpinBox *m_spSleepIdle = nullptr;
    QComboBox *m_cbNuma = nullptr;
    QCheckBox *m_chkRope = nullptr;
    QDoubleSpinBox *m_spRopeFactor = nullptr;
    QDoubleSpinBox *m_spTemp = nullptr;
    QSpinBox *m_spTopK = nullptr;
    QDoubleSpinBox *m_spTopP = nullptr;
    QDoubleSpinBox *m_spMinP = nullptr;
    QDoubleSpinBox *m_spRep = nullptr;
    QDoubleSpinBox *m_spPresence = nullptr;
    QSpinBox *m_spDraftNMax = nullptr;
    QComboBox *m_cbSpecDraftSampling = nullptr;
    QSpinBox *m_spSpecDraftUbatch = nullptr;
    QComboBox *m_cbReasoning = nullptr;
    QComboBox *m_cbReasoningFormat = nullptr;
    QSpinBox *m_spThinkBudget = nullptr;
    QSpinBox *m_spThinkBudgetMin = nullptr;
    QLineEdit *m_leThinkBudgetMsg = nullptr;
    QLabel *m_lblReasoningStatus = nullptr;
    QCheckBox *m_chkReasoningPreserve = nullptr;
    QLineEdit *m_leExtra = nullptr;
    QPushButton *m_btnBrowseFlags = nullptr;
    QPushButton *m_btnClearFlags = nullptr;
    QLabel *m_extraChipsEmpty = nullptr;
    QWidget *m_extraChipsWrap = nullptr;
    class FlowLayout *m_extraChipsFlow = nullptr;
    QList<QPair<QStringList, QPushButton *>> m_extraPresetButtons;
    bool m_syncingExtraChips = false;
    QString m_serverBinary;
    std::optional<int> m_serverBuild;
};

} // namespace autotuner::gui
