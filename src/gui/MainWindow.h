#pragma once
// Port of qt_launcher.MainWindow (core): toolbar, system bar, model list and
// folder tree with favourites, configuration preview, launch options, the
// multi-server registry (launch / stop / stop all / health and slots probes),
// log panel, layout persistence, language and font controls, quit flow.

#include "control/ControlApi.h"
#include "gui/BenchmarkPlan.h"
#include "gui/ConfigPreview.h"
#include "gguf/EngramScanner.h"
#include "gguf/ModelEntry.h"
#include "gui/ServerProbe.h"
#include "ocr/OcrWorkflow.h"
#include "hardware/HardwareTypes.h"
#include "launcher/BinaryResolver.h"
#include "profiles/ModelProfile.h"
#include "settings/AppSettings.h"
#include "themes/Theme.h"
#include "tuning/Benchmark.h"
#include "tuning/Optimizer.h"
#include "tuning/ComputeConfig.h"
#include "tuning/MoeFit.h"
#include "tuning/TunedConfig.h"

#include <QFutureWatcher>
#include <QHash>
#include <QMessageBox>
#include <QMainWindow>
#include <QPointer>
#include <QSet>

#include <memory>
#include <optional>

class QCheckBox;
class QComboBox;
class QGroupBox;
class QHBoxLayout;
class QLabel;
class QVBoxLayout;
class QLineEdit;
class QListWidget;
class QMenu;
class QSystemTrayIcon;
class QListWidgetItem;
class QPushButton;
class QShowEvent;
class QSpinBox;
class QSplitter;
class QStackedWidget;
class QStatusBar;
class QTextEdit;
class QThread;
class QToolBar;
class QTreeWidget;
class QTreeWidgetItem;
class QWidget;

class BenchmarkGuiTest;

namespace autotuner::gui {

class ExpertPanel;
class FavoriteStarDelegate;
class LanguageManager;
class ResponsiveSystemBar;
class MemoryBreakdownWidget;
class PerformanceTuneDialog;
class OptimizerProgressDialog;
class OcrProgressDialog;
class TerminalProcess;
class ThemeManager;

struct ServerRecord {
    QPointer<TerminalProcess> proc;
    int id = 0;
    int port = 0;
    QString baseUrl;
    QString clientBaseUrl;
    bool ready = false;
    QString model;
    QString alias;
    QStringList command;
    std::optional<int> llamaBuild;
    std::optional<QString> gpu;
    double vramGb = 0.0;
    bool metricsEnabled = false;
    bool slotsApiEnabled = false;
    QString slotsSummary;
    qint64 slotsNextProbeMs = 0;
    bool slotsErrorLogged = false;
    qint64 probeToken = 0;
    tuning::TunedConfig cfg;
    tuning::MoeFitReport moeFit; // native MoE mode: what llama.cpp picked
    gguf::ModelEntry entry;
    QString runtimeBinary;
    QString profileName;
    QString profileFile;
    QString forkLabel;
    QString performanceTarget;
    QString mode;
    bool thinking = false;
    // LoRA adapters (5.7.9): as started, scales to set once ready, live state
    Json configuredLoras = Json::array();
    Json startupLoraScales = Json::array();
    std::optional<Json> liveLoras;
    bool hasLoras() const { return !configuredLoras.empty() || (liveLoras && !liveLoras->empty()) || command.contains(QStringLiteral("--lora")); }
    // control API bookkeeping
    QString controlModelId;
    QString controlRuntimeId;
    QList<std::shared_ptr<control::ControlRequest>> controlRequests;
    qint64 controlDeadlineMs = 0; // steady clock; 0 = none
    // OCR job bookkeeping (ocr_prepared_runner / ocr_deadline / ocr_started)
    std::shared_ptr<ocr::OcrJobRunner> ocrPreparedRunner;
    qint64 ocrDeadlineMs = 0; // steady clock; 0 = none
    bool ocrStarted = false;
};

class MainWindow : public QMainWindow {
    Q_OBJECT
    friend class ::BenchmarkGuiTest; // tests/unit/test_benchmark_gui.cpp
public:
    MainWindow(const QString &modelsPath, const QString &settingsPath, LanguageManager *language, ThemeManager *theme,
               bool startBackground = true);
    ~MainWindow() override;

    void log(const QString &msg);
    void requestQuit();
    void activateFromOtherInstance();
    void stopAllServers();
    bool startInNotificationArea();
    void stopControlApi();
    void setControlClosing() { m_controlClosing = true; }

protected:
    void closeEvent(QCloseEvent *event) override;
    void showEvent(QShowEvent *event) override;
    bool nativeEvent(const QByteArray &eventType, void *message, qintptr *result) override;

private:
    // ---- construction
    void buildUi();
    void populateLanguageCombo();
    void restoreLanguageCombo();
    void activateLanguage(const QString &languageId);
    void onLanguageChanged(int index);
    void importCustomLanguage();
    void openLanguageFolder();
    void restoreWindowGeometry();
    void persistWindowGeometry();
    void persistSplitterStates();
    void restoreSplitterStates();
    void persistBasePort();
    void applyMonoFont(QTextEdit *w);
    void changeFont(int delta);

    // ---- forks / runtime
    QList<launcher::Fork> scanLlamaRoots(const QStringList &roots) const;
    QList<launcher::Fork> expandForkContainer(const QString &path) const;
    QStringList activeLlamaRoots() const;
    void populateForkCombo(const QList<launcher::Fork> &forks, const std::optional<QString> &preferred);
    std::optional<QString> activeLlamaBinary() const;
    void refreshForkComboWidth();
    void onForkChanged(int index);
    void applyFork(int index);
    void browseForkFolder();
    void reloadLlamaBuilds();
    // 5.8.8 (upstream 5.8.5): the Refresh button also reloads profiles and llama-server builds.
    void onRefreshClicked();
    void refreshLlamaServers();
    void autoSelectFork(const profiles::ModelProfile &profile);
    launcher::ResolverContext resolverContext() const;
    QString resolveBinary(const profiles::ModelProfile &profile, bool useDraft, const QString &modelName);

    // ---- toolbar selectors
    void onPerfChanged(int index);
    QString currentMode() const;
    void onModeChanged(int index);
    void populateGpuCombo(const hardware::SystemInfo &s);
    void onGpuChanged(int index);
    QString currentPerformanceTargetName() const;
    QString currentPerformanceBackend() const;
    QString currentDrafterProfileKey() const;
    QString currentSettingProfileSlot() const;
    void refreshSettingProfileSelector();
    void onSettingProfileChanged(int index);
    void renameSettingProfile();
    tuning::PerformanceTarget resolvePerfTargetForProfile(const profiles::ModelProfile &profile,
                                                          const QString &performanceTarget = {}) const;

    // ---- startup, hardware, scan
    void startupLoad();
    void startHardwareDetection();
    void hwDetectDone(const std::optional<hardware::SystemInfo> &s, const QString &err);
    void sysinfoAsync();
    void updateSysinfoLabels(const hardware::SystemInfo &s);
    QStringList activeModelPaths() const;
    QString modelsLabel(const QStringList &paths) const;
    void startScan();
    void onScanDone(const QList<gguf::ModelEntry> &entries, double elapsed);
    void browseModels();

    // ---- model views
    static std::optional<gguf::ModelEntry> entryFromItem(QListWidgetItem *item);
    static std::optional<gguf::ModelEntry> entryFromItem(QTreeWidgetItem *item);
    std::optional<QString> selectedModelPath() const;
    void setModelView(const QString &mode, bool persist = true, bool repopulate = true);
    void rememberTreeExpansion(QTreeWidgetItem *item, bool expanded);
    void onTreeExpansionChanged(QTreeWidgetItem *item, bool expanded);
    void onTreeItemClicked(QTreeWidgetItem *item);
    QTreeWidgetItem *addTreeModelItem(QTreeWidgetItem *parent, const gguf::ModelEntry &entry);
    QTreeWidgetItem *populateTree(const QList<gguf::ModelEntry> &entries, const std::optional<QString> &selected,
                                  bool filtering);
    void selectModelPath(const QString &path, bool tree);
    void populateList(const QList<gguf::ModelEntry> &entries);
    void setModelFavorite(const gguf::ModelEntry &entry, bool favorite);
    void applyFilter(const QString &text);
    void showModelContextMenu(const QPoint &pos, bool tree);

    // ---- selection / preview
    void onSelectionChanged(const std::optional<gguf::ModelEntry> &entry);
    void showConfig(const gguf::ModelEntry &entry);
    void updateCheckboxes(gguf::ModelEntry &entry);
    bool visionEnabled() const;
    bool draftEnabled() const;
    void populateMmprojCombo(gguf::ModelEntry &entry, const Json &ov);
    void populateDraftCombo(gguf::ModelEntry &entry, const Json &ov);
    void applyDraftSelection(const gguf::ModelEntry &entry, const QString &selection);
    void recordOverride(const QString &key, bool checked);
    void onMmprojChanged(int index);
    void onDraftComboChanged(int index);
    // ---- Engram / per-layer embeddings (MainWindowEngram.cpp)
    void buildEngramRow(QVBoxLayout *layout);
    void startEngramScan();
    void populateEngramCombo(const gguf::EngramScan &scan, int runtimeSupport, const QString &runtimeNote);
    void onEngramChanged(int index);
    // Applies the saved Engram selection synchronously (benchmark candidates).
    void applySavedEngram(gguf::ModelEntry &entry) const;
    // ---- LoRA adapters (MainWindowLora.cpp)
    void buildLoraRow(QVBoxLayout *layout);
    void buildLiveLoraButton(QHBoxLayout *layout);
    void applySavedLoras(gguf::ModelEntry &entry) const;
    void openLoraConfig();
    void openLiveLoraDialog();
    void updateLiveLoraButton();
    void setLiveLoras(const std::shared_ptr<ServerRecord> &record, const Json &adapters);
    std::shared_ptr<ServerRecord> selectedServerRecord() const;
    void refreshConfigPreview();
    profiles::ModelProfile profileFor(const gguf::ModelEntry &entry) const;
    tuning::ComputeArgs autoComputeArgs(const gguf::ModelEntry &entry, const profiles::ModelProfile &profile,
                                        const Json &forceOverrides, const QString &performanceTarget) const;
    std::optional<tuning::TunedConfig> buildAutoConfig(const gguf::ModelEntry &entry,
                                                       const profiles::ModelProfile &profile, const Json &forceOverrides,
                                                       const QString &performanceTarget = {});
    bool measuredSnapshotMatchesEnvironment(const Json &snapshot, const tuning::TunedConfig &baseline) const;
    std::optional<tuning::TunedConfig> effectiveConfig(const gguf::ModelEntry &entry,
                                                       const profiles::ModelProfile &profile,
                                                       const QString &performanceTarget = {});
    void updateConfigText(const gguf::ModelEntry &entry, const profiles::ModelProfile &profile);
    void renderCfgToPreview(const gguf::ModelEntry &entry, const profiles::ModelProfile &profile,
                            const tuning::TunedConfig &cfg);
    void showDiagnosticReport();
    // Diagnose dialog actions: redacted support report, full metadata inventory.
    void saveSupportReport();
    bool startMetadataDiagnosticExport();
    void onMetadataDiagnosticProgress(int completed, int total, const QString &name);
    void onMetadataDiagnosticFinished(const QString &path, int count);
    void onMetadataDiagnosticError(const QString &message);

    // ---- control API
    bool configureControlApi();
    QString controlDiscoveryPath() const;
    void writeControlDiscovery(bool enabled);
    void refreshControlApiCatalogue();
    void refreshControlRuntimes();
    void stopSpecificServer(const std::shared_ptr<ServerRecord> &record);
    void handleControlRequest(const std::shared_ptr<control::ControlRequest> &request);
    void waitForControlProcess(const std::shared_ptr<control::ControlRequest> &request, QPointer<TerminalProcess> process,
                               qint64 deadlineMs, std::function<void()> onStopped);
    void launchControlEntry(const std::shared_ptr<control::ControlRequest> &request, const gguf::ModelEntry &entry);
    QString currentControlRuntimeId() const;
    bool selectControlRuntime(const QString &root);
    // 5.7.3 settings endpoints (MainWindowControlSettings.cpp)
    static Json expertValuesFromCfg(const tuning::TunedConfig &cfg);
    std::pair<QString, std::optional<gguf::ModelEntry>> controlResolveEntry(const QString &modelId) const;
    QString controlDrafterKeyForEntry(const gguf::ModelEntry &entry) const;
    Json controlBuildSettingsResponse(const QString &modelId, const gguf::ModelEntry &entry,
                                      const QString &performanceTarget, const QString &profileSlot,
                                      const QString &runtimeId = {});
    Json controlApplySettingsPatch(const QString &modelId, const gguf::ModelEntry &entry, const Json &patch);
    Json controlResetSettingsForEntry(const QString &modelId, const gguf::ModelEntry &entry, const Json &patch);
    void handleControlSettingsRequest(const std::shared_ptr<control::ControlRequest> &request);
    Json controlRecordResult(const ServerRecord &record) const;
    Json controlStatusDetail(const ServerRecord &record) const;
    // 5.8.0: newest server the user started by hand (not OCR, not API-managed), mirrored
    // into the control API status as managed_by "manual".
    std::shared_ptr<ServerRecord> latestManualServerRecord() const;
    void syncControlApiActiveServer();
    void completeControlRecord(ServerRecord &record);
    void failControlRecord(ServerRecord &record, const QString &message, int status = 502,
                           const QString &code = QStringLiteral("backend_exited"));

    // ---- application settings (appearance, login start, tray, debug,
    //      control API, profile export/import), About, native window extras
    void openApplicationSettings();
    void applyThemeDefinition(const themes::ThemeDefinition &theme);
    void showAbout(QWidget *parent = nullptr);
    void setInternalDebugMode(bool enabled);
    void finishNativeWindowSetup();
    void setWindowsNativeWindowIcon();
    void releaseWindowsNativeIcons();
    void installWindowsSystemMenu();

    // ---- performance test (MainWindowBenchmark.cpp)
    struct BenchmarkModelOptions {
        gguf::ModelEntry model;
        std::optional<gguf::ModelEntry> draftModel;
        QString drafterKey;
        QString drafterLabel;
        bool enableSpeculative = false;
        bool useThinking = false;
        bool enableNgram = true;
        bool enablePromptCache = true;
        long long promptCacheRamMib = 0;
        bool noMmprojOffload = false;
    };
    struct BenchmarkTargetConfig {
        tuning::TunedConfig baseline;
        long long safeContext = 0;
        bool exactTrial = false;
    };
    // _save_performance_job_outcome payload
    struct BenchmarkCheckpoint {
        QString key;
        tuning::bench::BenchmarkSuiteJob job;
        bool saved = false;
        bool failed = false;
        QString error;
        std::optional<tuning::bench::BenchmarkResult> measured;
        gguf::ModelEntry entry;
        QString modelKey;
        QString modelPath;
        QString modelName;
        QString performanceTarget;
        QString benchmarkBackend;
        QString runtimeKey;
        QString runtimeLabel;
        double promptTps = 0.0;
        double decodeTps = 0.0;
        double overallTps = 0.0;
        long long desiredContext = 0;
        Json workloadSignature = Json::object();
        double improvement = 0.0;
    };
    static bool isBenchmarkableEntry(const gguf::ModelEntry &entry, const profiles::ModelProfile &profile);
    bool benchmarkRunning() const;
    void updateBenchmarkButton(const std::optional<profiles::ModelProfile> &profile = std::nullopt);
    void setBenchmarkControlsLocked(bool locked);
    QList<PerformanceRuntimeOption> performanceRuntimeOptions() const;
    std::pair<std::optional<QString>, QString> resolveSelectedBenchmarkRuntime(const PerformanceRuntimeOption &option,
                                                                               const profiles::ModelProfile &profile) const;
    BenchmarkModelOptions benchmarkModelOptions(const gguf::ModelEntry &entry, bool tuneMtp,
                                                const std::optional<QString> &drafterSelection = std::nullopt) const;
    QList<BenchmarkModelOptions> benchmarkOptionVariants(const gguf::ModelEntry &entry, bool tuneMtp,
                                                         bool includeExternalDrafters) const;
    tuning::TunedConfig benchmarkComputeConfig(const gguf::ModelEntry &entry, const profiles::ModelProfile &profile,
                                               const hardware::SystemInfo &system, const QString &performanceTarget,
                                               const BenchmarkModelOptions &options,
                                               const QString &runtimeBinary,
                                               const Json &overrides = Json::object()) const;
    BenchmarkTargetConfig benchmarkConfigForTarget(const gguf::ModelEntry &entry, const profiles::ModelProfile &profile,
                                                   const hardware::SystemInfo &system, const QString &performanceTarget,
                                                   const BenchmarkModelOptions &options, long long desiredContext,
                                                   bool enableYarn, bool realValidation, const QString &benchmarkBackend,
                                                   const QString &runtimeBinary, bool ignoreSavedProfile) const;
    static bool completedBenchmarkMatches(const std::optional<Json> &record, const gguf::ModelEntry &entry,
                                          const tuning::TunedConfig &baseline, const QString &benchmarkType,
                                          double promptFraction, const QString &runtimeBinary,
                                          const hardware::SystemInfo &system);
    QList<tuning::bench::BenchmarkCandidate> shortlistForFullBenchmark(const gguf::ModelEntry &entry,
                                                                       const QString &performanceTarget,
                                                                       const QString &drafterKey,
                                                                       const tuning::TunedConfig &baseline,
                                                                       const QString &runtimeBinary,
                                                                       const hardware::SystemInfo &system,
                                                                       const QString &benchmarkBackend) const;
    void startPerformanceTuning();
    // 5.8.8: from the MoE section of the Expert panel; the same checks, then the
    // advanced optimization with the target speed switched on.
    void startTargetSpeedOptimization();
    void showPerformanceAnalysis();
    void cancelPerformanceTuning();
    void stopPerformanceTuningAfterModel();
    void stopPerformanceTuningAfterMode();
    static BenchmarkCheckpoint saveJobOutcome(const tuning::bench::BenchmarkSuiteJobResult &outcome);
    void onPerformanceTuningCheckpointed(const BenchmarkCheckpoint &value);
    void onPerformanceTuningProgress(int completed, int total, const QString &message);
    void finishPerformanceTuningUi();
    void onPerformanceTuningFinished(const tuning::bench::BenchmarkSuiteResult &result);
    void onPerformanceTuningFailed(const QString &message);
    void onPerformanceTuningCancelled();
    void onPerformanceTuningThreadFinished();
    bool stopBenchmarkForQuit(); // false: the user kept it running / it is still stopping

    // ---- advanced optimization (MainWindowOptimizer.cpp)
    tuning::bench::BenchmarkRunnerOptions optimizerLaunchOptions(const gguf::ModelEntry &entry,
                                                                 const profiles::ModelProfile &profile,
                                                                 const tuning::TunedConfig &cfg) const;
    void startAdvancedOptimization(bool presetTargetSpeed = false);
    void watchMoeFit(TerminalProcess *proc, const QString &logFile);
    void runAdvancedOptimization(const std::shared_ptr<tuning::opt::OptimizerRunner> &runner, bool resume);
    void cancelAdvancedOptimization();
    void closeOptimizerProgress();
    void onAdvancedOptimizationFinished(const std::shared_ptr<tuning::opt::OptimizerRunner> &runner, const Json &record,
                                        const QString &error);
    void showOptimizerResult(const Json &record, std::optional<tuning::TunedConfig> config);
    std::optional<Json> optimizedLaunchData(const Json &record, const tuning::TunedConfig &config, QWidget *parent);
    bool saveOptimizedProfile(const Json &record, const tuning::TunedConfig &config, QWidget *parent);
    // "optimizer" block of the selected settings profile (config, build, identity).
    std::optional<Json> optimizedProfile(const gguf::ModelEntry &entry) const;
    QStringList optimizedChanges(const Json &meta, const gguf::ModelEntry &entry, const QString &binary) const;
    QString optimizedMemoryProblem(const Json &meta) const;

    // ---- OCR workflow (MainWindowOcr.cpp)
    void openOcrWorkflow();
    void onModelActivated(const std::optional<gguf::ModelEntry> &entry);
    void setOcrControlsLocked(bool locked);
    bool ocrActive() const;
    void updateOcrButton(const gguf::ModelEntry &entry);
    void onOcrPrepared(const std::shared_ptr<ocr::OcrJobRunner> &runner);
    void onOcrPrepareThreadFinished();
    void startPendingOcr(const std::shared_ptr<ServerRecord> &record);
    void onOcrProgress(const QString &stage, int current, int total, const QString &message);
    void cancelOcrJob();
    void onOcrFinished(const ocr::OcrJobResult &result);
    void onOcrFailed(const QString &message);
    void onOcrThreadFinished();
    void finishOcrUi();
    void failPendingOcr(const std::shared_ptr<ServerRecord> &record, const QString &message);
    void cancelOcrForStopAll();
    bool stopOcrForQuit(); // false: the worker is still stopping
    void showLongMessage(const QString &title, const QString &message, QMessageBox::Icon icon = QMessageBox::Information);
    static void applyForceOverrides(tuning::ComputeArgs &args, const Json &forceOverrides);

    // ---- tray
    bool ensureTrayIcon();
    bool hideToTray();
    void restoreFromTray();
    void destroyTrayIcon();

    // ---- expert panel
    void loadExpertPanel(const gguf::ModelEntry &entry, const profiles::ModelProfile &profile);
    void enterExpertMode();
    void exitExpertMode();
    void onExpertCfgChanged(const tuning::TunedConfig &cfg);
    void onExpertStateChanged(const QString &snapshotJson);
    void onExpertReset();
    void copyExpertSettings(const gguf::ModelEntry &entry);
    void pasteExpertSettings(const gguf::ModelEntry &entry);
    bool expertOpen() const;

    // ---- servers
    void enableLaunchWhenIdle();
    void pruneDeadServers();
    int nextFreePort(const QString &host, int base) const;
    std::pair<std::optional<hardware::GpuInfo>, std::optional<QString>>
    chooseGpuForLaunch(const tuning::TunedConfig &cfg, const QString &runtimeBinary);
    void pinCfgToGpu(tuning::TunedConfig &cfg, const hardware::GpuInfo &gpu);
    void launchServer();
    std::shared_ptr<ServerRecord> launchServerImpl(bool interactive);
    void launchDiffusion(const gguf::ModelEntry &entry, const tuning::TunedConfig &cfg,
                         const profiles::ModelProfile &profile);
    void stopServer();
    void stopAllClicked();
    void refreshServerCombo();
    void toggleLogPanel();
    void pollServer();
    qint64 probeToken(ServerRecord &record);
    void onProbeResult(const ProbeResult &result);
    bool pollSlotsEndpoint(ServerRecord &record);
    bool applySlotsProbe(ServerRecord &record, const ProbeResult &result);
    void setServerButtonsAfterChange(const QString &statusIfRunning, const QString &statusIfNone);

    // ---- state
    LanguageManager *m_language = nullptr;
    ThemeManager *m_theme = nullptr;
    QString m_modelsPath;
    QList<settings::PathEnabled> m_modelPaths;
    QString m_settingsPath;
    QList<std::shared_ptr<ServerRecord>> m_servers;
    int m_nextServerId = 1;
    std::optional<QString> m_lastPinnedGpu;
    int m_basePort = 1234;
    QList<gguf::ModelEntry> m_allEntries;
    std::optional<hardware::SystemInfo> m_system;
    QList<profiles::ModelProfile> m_profiles;
    QList<launcher::Fork> m_forks;
    QList<settings::PathEnabled> m_forkRoots;
    std::optional<QString> m_forkPath;
    std::optional<QString> m_forkContainer;
    bool m_forkManualOverride = false;
    bool m_targetSpeedRequested = false; // startTargetSpeedOptimization() -> startPerformanceTuning()
    std::optional<gguf::ModelEntry> m_currentEntry;
    std::optional<gguf::ModelEntry> m_currentDraft;
    QMap<QString, QMap<QString, bool>> m_optionOverrides;
    QSet<QString> m_favoriteModels;
    QString m_modelViewMode = QStringLiteral("list");
    QSet<QString> m_treeCollapsedPaths;
    QTreeWidgetItem *m_treeNativeToggleItem = nullptr;
    bool m_treeManualToggle = false;
    bool m_favoriteRefreshPending = false;
    QStringList m_lastScanRoots;
    bool m_scanRunning = false;
    bool m_hwDetectRunning = false;
    bool m_sysinfoBusy = false;
    // 5.7.6: a fork change while a probe runs queues another one; the preview
    // follows the new backend once the probe of the selected build is done.
    bool m_sysinfoRequeue = false;
    bool m_sysinfoRefreshPreviewPending = false;
    // 5.7.7: Control API switch: the preview is rebuilt after the launch's fresh memory probe.
    bool m_deferControlPreview = false;
    bool m_settingProfileRefreshing = false;
    QString m_configError;
    int m_fontSize = 10;
    bool m_debugMode = false;
    std::optional<QString> m_appLogPath;
    bool m_forceQuit = false;
    std::shared_ptr<control::ControlApiServer> m_controlApi;
    QHash<QString, QString> m_controlModelPaths;
    QHash<QString, QString> m_controlRuntimePaths;
    std::shared_ptr<ServerRecord> m_controlApiRecord;
    bool m_controlClosing = false;
    QString m_lastLaunchError;
    QSystemTrayIcon *m_trayIcon = nullptr;
    QMenu *m_trayMenu = nullptr;
    bool m_trayRestoreMaximized = false;
    bool m_trayHintShown = false;
    QString m_expertLoadedTarget;
    QString m_expertLoadedSlot;
    QString m_expertLoadedDrafter;
    QString m_expertLoadedBackend;
    std::optional<Json> m_expertClipboard;
    bool m_closing = false;
    QThread *m_benchmarkThread = nullptr;
    std::shared_ptr<tuning::bench::BenchmarkSuiteRunner> m_benchmarkSuite;
    PerformanceTuneDialog *m_benchmarkDialog = nullptr;
    std::shared_ptr<tuning::opt::OptimizerRunner> m_optimizer; // runs on m_benchmarkThread
    OptimizerProgressDialog *m_optimizerDialog = nullptr;
    tuning::opt::OptimizerRunner::Hooks m_optimizerHooks; // replaced in tests only
    std::optional<Json> m_launchOnce; // confirmed result for exactly the next launch
    QHash<QString, BenchmarkCheckpoint> m_benchmarkCheckpoints;
    QHash<QWidget *, bool> m_benchmarkLockedStates;
    QPushButton *m_btnOcr = nullptr;
    QThread *m_ocrThread = nullptr;
    QThread *m_diagnosticThread = nullptr; // full metadata scan (_MetadataDiagnosticWorker)
    std::shared_ptr<ocr::OcrJobRunner> m_ocrWorkerRunner; // runner of the active prepare/run worker
    bool m_ocrWorkerIsRun = false;
    std::shared_ptr<ocr::OcrJobRunner> m_ocrPreparedRunner;
    QString m_ocrPrepareError;
    QPointer<OcrProgressDialog> m_ocrProgressDialog;
    std::shared_ptr<ServerRecord> m_ocrServerRecord;
    QHash<QWidget *, bool> m_ocrLockedStates;
    bool m_benchmarkRerunReset = false;
    bool m_nativeWindowSetupDone = false;
    struct NativeIconHandle {
        quintptr hwnd = 0;
        quintptr kind = 0;
        quintptr handle = 0;
    };
    QList<NativeIconHandle> m_nativeIconHandles;

    // ---- widgets
    QToolBar *m_mainToolbar = nullptr;
    QToolBar *m_moreToolbar = nullptr;
    QPushButton *m_btnModelsFolder = nullptr;
    QPushButton *m_btnRefresh = nullptr;
    QComboBox *m_forkCombo = nullptr;
    QPushButton *m_btnForkFolder = nullptr;
    QComboBox *m_perfCombo = nullptr;
    QComboBox *m_modeCombo = nullptr;
    QComboBox *m_gpuCombo = nullptr;
    QPushButton *m_btnMore = nullptr;
    QPushButton *m_btnSettings = nullptr;
    QPushButton *m_btnAbout = nullptr;
    QPushButton *m_btnBenchmark = nullptr;
    QPushButton *m_btnPerformanceAnalysis = nullptr;
    QComboBox *m_languageCombo = nullptr;
    QPushButton *m_btnLanguageFolder = nullptr;
    QLabel *m_cpuLbl = nullptr;
    QLabel *m_vramLbl = nullptr;
    QLabel *m_ramLbl = nullptr;
    QLabel *m_gpuLbl = nullptr;
    ResponsiveSystemBar *m_sysbar = nullptr;
    QLineEdit *m_search = nullptr;
    QPushButton *m_btnListView = nullptr;
    QPushButton *m_btnTreeView = nullptr;
    QListWidget *m_modelList = nullptr;
    QTreeWidget *m_modelTree = nullptr;
    QStackedWidget *m_modelViewStack = nullptr;
    ConfigPreviewWidget *m_configPreview = nullptr;
    QStackedWidget *m_configStack = nullptr;
    MemoryBreakdownWidget *m_memoryBar = nullptr;
    QWidget *m_settingProfileRow = nullptr;
    QComboBox *m_settingProfileCombo = nullptr;
    QPushButton *m_btnRenameSettingProfile = nullptr;
    QPushButton *m_btnDiagnose = nullptr;
    QWidget *m_btnExpertRow = nullptr;
    QPushButton *m_btnExpert = nullptr;
    ExpertPanel *m_expertPanel = nullptr;
    QGroupBox *m_launchOptionsGroup = nullptr;
    QWidget *m_mmprojRow = nullptr;
    QComboBox *m_cbMmproj = nullptr;
    QWidget *m_draftRow = nullptr;
    QWidget *m_engramRow = nullptr;
    QComboBox *m_cbEngram = nullptr;
    QPushButton *m_btnEngramRefresh = nullptr;
    QLabel *m_engramStatus = nullptr;
    quint64 m_engramGeneration = 0;
    std::optional<gguf::EngramScan> m_engramScan;
    int m_engramRuntimeSupport = -1;
    QString m_engramRuntimeNote;
    QComboBox *m_cbDraft = nullptr;
    QCheckBox *m_chkMmprojCpu = nullptr;
    QCheckBox *m_chkNgram = nullptr;
    QCheckBox *m_chkPromptCache = nullptr;
    QSpinBox *m_spPromptCacheMib = nullptr;
    QCheckBox *m_chkThinking = nullptr;
    QTextEdit *m_logPanel = nullptr;
    QSplitter *m_mainSplit = nullptr;
    QList<QSplitter *> m_splitters;
    QLineEdit *m_hostEdit = nullptr;
    QLineEdit *m_portEdit = nullptr;
    QComboBox *m_portOffsetCombo = nullptr;
    QComboBox *m_serverCombo = nullptr;
    QPushButton *m_btnLiveLora = nullptr;
    QLabel *m_lblLora = nullptr;
    QPushButton *m_btnToggleLog = nullptr;
    QPushButton *m_btnLaunch = nullptr;
    QPushButton *m_btnStop = nullptr;
    QPushButton *m_btnStopAll = nullptr;
    QPushButton *m_btnQuit = nullptr;
    QStatusBar *m_status = nullptr;
    QTimer *m_pollTimer = nullptr;
    QTimer *m_sysinfoTimer = nullptr;
    ServerProbe *m_probe = nullptr;
};

} // namespace autotuner::gui
