// Port of qt_launcher.MainWindow: construction (_build_ui), layout and font
// persistence, language controls, log helper and the close/quit flow.

#include "gui/MainWindow.h"

#include "gui/ExpertPanel.h"
#include "core/AppPaths.h"
#include <QDir>
#include <QFileInfo>
#include <QIcon>
#include <QMenu>
#include <QSystemTrayIcon>

#include "gui/GuiCommon.h"
#include "gui/LanguageUi.h"
#include "gui/SettingsDialog.h"
#include "gui/TerminalProcess.h"
#include "gui/ThemeUi.h"
#include "gui/Widgets.h"
#include "tuning/PerformanceTarget.h"

#include <QApplication>
#include <QCheckBox>
#include <QCloseEvent>
#include <QComboBox>
#include <QDateTime>
#include <QFile>
#include <QFileDialog>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QMessageBox>
#include <QPushButton>
#include <QScrollBar>
#include <QSpinBox>
#include <QSplitter>
#include <QStackedWidget>
#include <QStatusBar>
#include <QTextEdit>
#include <QThread>
#include <QTimer>
#include <QToolBar>
#include <QTreeWidget>
#include <QVBoxLayout>

#ifndef AUTOTUNER_APP_VERSION
#  define AUTOTUNER_APP_VERSION "0.0.0"
#endif

namespace autotuner::gui {

namespace {
const QString kCustomLanguageAction = QStringLiteral("__custom_language_pack__");
const QString kForkTooltipSummary =
    QStringLiteral("Selects which llama.cpp build starts the server. AutoTuner can choose a more compatible build for a "
                   "specific model when needed.");
const QString kForkTooltipTechnical =
    QStringLiteral("The selected directory supplies llama-server or the matching diffusion binary. Model YAML profiles "
                   "may override this default for required forks or features. Build discovery scans the enabled "
                   "llama.cpp roots configured with the adjacent llama Builds button.");
constexpr int kForkComboMinWidth = 220;
} // namespace

MainWindow::MainWindow(const QString &modelsPath, const QString &settingsPath, LanguageManager *language,
                       ThemeManager *theme, bool startBackground)
    : m_language(language), m_theme(theme), m_modelsPath(modelsPath), m_settingsPath(settingsPath)
{
    qRegisterMetaType<gguf::ModelEntry>();
    setWindowTitle(QStringLiteral("AutoTuner v%1").arg(QStringLiteral(AUTOTUNER_APP_VERSION)));
    resize(1320, 840);
    restoreWindowGeometry();

    const auto configured = settings::getModelPaths();
    m_modelPaths = configured.isEmpty() ? QList<settings::PathEnabled>{{modelsPath, true}} : configured;
    m_basePort = settings::getBasePort();
    m_forkRoots = settings::getLlamaBuildPaths();
    m_favoriteModels = settings::getFavoriteModels();
    m_modelViewMode = settings::getModelViewMode();
    m_treeCollapsedPaths = settings::getModelTreeCollapsedPaths();
    m_fontSize = settings::getFontSize();
    m_debugMode = settings::getDebugMode();
    m_appLogPath = prepareApplicationLog();

    buildUi();
    m_probe = new ServerProbe(this);
    connect(m_probe, &ServerProbe::result, this, &MainWindow::onProbeResult);
    if (startBackground) {
        configureControlApi();
        QTimer::singleShot(0, this, &MainWindow::startupLoad);
    }

    m_pollTimer = new QTimer(this);
    connect(m_pollTimer, &QTimer::timeout, this, &MainWindow::pollServer);
    m_sysinfoTimer = new QTimer(this);
    connect(m_sysinfoTimer, &QTimer::timeout, this, &MainWindow::sysinfoAsync);
    if (startBackground) {
        m_pollTimer->start(500);
        m_sysinfoTimer->start(6000);
    }
    setInternalDebugMode(m_debugMode);
}

MainWindow::~MainWindow()
{
    // closeEvent refuses to close during the metadata scan; a window destroyed
    // without closing (tests, shutdown) still must not delete a live thread.
    if (m_diagnosticThread != nullptr) {
        m_diagnosticThread->wait();
        delete m_diagnosticThread;
        m_diagnosticThread = nullptr;
    }
    releaseWindowsNativeIcons();
}

void MainWindow::buildUi()
{
    // ── Primary toolbar
    auto *tb = new QToolBar(QStringLiteral("Main"));
    tb->setObjectName(QStringLiteral("mainToolbar"));
    tb->setMovable(false);
    tb->setContextMenuPolicy(Qt::NoContextMenu);
    m_mainToolbar = tb;
    addToolBar(tb);

    m_btnModelsFolder = new QPushButton(QString::fromUcs4(U"\U0001F4C2 Models folder"));
    m_btnModelsFolder->setToolTip(settingTooltip(
        QStringLiteral("Choose one or more folders that contain your GGUF models."),
        QStringLiteral("Opens the model-path manager. Enabled paths are persisted per operating system and scanned "
                       "recursively; disabling a path keeps it saved but excludes it from discovery.")));
    connect(m_btnModelsFolder, &QPushButton::clicked, this, &MainWindow::browseModels);
    tb->addWidget(m_btnModelsFolder);
    m_btnRefresh = new QPushButton(QString::fromUcs4(U"\U0001F504 Refresh"));
    m_btnRefresh->setToolTip(settingTooltip(
        QStringLiteral("Scans the configured model folders and llama-server builds again and refreshes both lists."),
        QStringLiteral("Clears cached llama-server capability probes, re-discovers runnable llama.cpp builds and active "
                       "servers, and rescans GGUF models, mmproj, draft/MTP, and profile associations in the background "
                       "without freezing the interface.")));
    connect(m_btnRefresh, &QPushButton::clicked, this, &MainWindow::onRefreshClicked);
    tb->addWidget(m_btnRefresh);

    tb->addSeparator();
    tb->addWidget(new QLabel(QStringLiteral("Fork:")));
    m_forkCombo = new QComboBox;
    m_forkCombo->setMinimumWidth(kForkComboMinWidth);
    m_forkCombo->setSizeAdjustPolicy(QComboBox::AdjustToContents);
    m_forkCombo->setToolTip(settingTooltip(kForkTooltipSummary, kForkTooltipTechnical));
    connect(m_forkCombo, &QComboBox::currentIndexChanged, this, &MainWindow::onForkChanged);
    tb->addWidget(m_forkCombo);
    m_btnForkFolder = new QPushButton(QStringLiteral("llama Builds"));
    m_btnForkFolder->setToolTip(settingTooltip(
        QStringLiteral("Adds, removes, or temporarily disables folders containing llama.cpp builds."),
        QStringLiteral("AutoTuner scans enabled roots for runnable llama-server binaries and compatible sibling fork "
                       "directories. Paths are stored per operating system so one settings file can be shared across "
                       "dual-boot installs.")));
    connect(m_btnForkFolder, &QPushButton::clicked, this, &MainWindow::browseForkFolder);
    tb->addWidget(m_btnForkFolder);

    tb->addSeparator();
    tb->addWidget(new QLabel(QStringLiteral("Performance:")));
    m_perfCombo = new QComboBox;
    m_perfCombo->setMinimumWidth(120);
    QStringList tipLines;
    for (const QString &name : tuning::listTargetNames())
        tipLines << QString::fromUtf8("• %1: %2").arg(name, tuning::getTarget(name)->description);
    m_perfCombo->setToolTip(settingTooltip(
        QStringLiteral("Chooses the balance between speed, context capacity, and memory headroom. Balanced is the best "
                       "starting point for most users."),
        QStringLiteral("The preset changes VRAM/RAM safety reserves, KV placement, context fitting, and default parallel "
                       "slots before model-specific tuning:\n")
            + tipLines.join(QLatin1Char('\n'))));
    for (const QString &name : tuning::listTargetNames())
        m_perfCombo->addItem(name);
    {
        const QString initial = settings::getPerformanceTarget().value_or(tuning::kDefaultTargetName);
        int idx = m_perfCombo->findText(initial);
        if (idx < 0)
            idx = m_perfCombo->findText(tuning::kDefaultTargetName);
        m_perfCombo->setCurrentIndex(std::max(0, idx));
    }
    connect(m_perfCombo, &QComboBox::currentIndexChanged, this, &MainWindow::onPerfChanged);
    tb->addWidget(m_perfCombo);

    tb->addSeparator();
    tb->addWidget(new QLabel(QStringLiteral("Mode:")));
    m_modeCombo = new QComboBox;
    m_modeCombo->setMinimumWidth(90);
    m_modeCombo->setToolTip(settingTooltip(
        QStringLiteral("Selects conversational or code-focused generation behaviour. Chat is more varied; Coding is "
                       "usually more deterministic."),
        QStringLiteral("The matched model profile supplies mode-specific temperature, top-k, top-p, min-p, repetition, "
                       "and presence settings. Profiles without a coding block fall back to chat values; model placement "
                       "and memory planning are unchanged.")));
    m_modeCombo->addItems({QStringLiteral("chat"), QStringLiteral("coding")});
    m_modeCombo->setCurrentIndex(std::max(0, m_modeCombo->findText(settings::getMode().value_or(QStringLiteral("chat")))));
    connect(m_modeCombo, &QComboBox::currentIndexChanged, this, &MainWindow::onModeChanged);
    tb->addWidget(m_modeCombo);

    tb->addSeparator();
    tb->addWidget(new QLabel(QStringLiteral("GPU:")));
    m_gpuCombo = new QComboBox;
    m_gpuCombo->setMinimumWidth(110);
    m_gpuCombo->setToolTip(settingTooltip(
        QStringLiteral("Auto chooses a GPU from current free memory. Selecting a card forces the next server onto only "
                       "that GPU, which is useful for running a second model on another card."),
        QStringLiteral("A card selection persists as forced_gpu and mirrors CLI --gpu. The launch environment hides the "
                       "other devices and sets the matching backend/main-GPU index. Auto keeps all eligible cards visible "
                       "and uses live VRAM-aware placement.")));
    m_gpuCombo->addItem(QStringLiteral("Auto"), QVariant());
    connect(m_gpuCombo, &QComboBox::currentIndexChanged, this, &MainWindow::onGpuChanged);
    tb->addWidget(m_gpuCombo);

    tb->addSeparator();
    m_btnMore = new QPushButton(QString::fromUtf8("⋯"));
    m_btnMore->setObjectName(QStringLiteral("moreToolbarButton"));
    m_btnMore->setAccessibleName(QStringLiteral("More controls"));
    m_btnMore->setCheckable(true);
    m_btnMore->setFixedWidth(38);
    m_btnMore->setToolTip(settingTooltip(
        QStringLiteral("Shows or hides language, font, update, and application settings."),
        QStringLiteral("The secondary toolbar is click-persistent: it remains open while the pointer moves elsewhere and "
                       "closes only when this ellipsis is clicked again.")));
    connect(m_btnMore, &QPushButton::toggled, this, [this](bool on) { m_moreToolbar->setVisible(on); });
    tb->addWidget(m_btnMore);

    // ── Secondary toolbar
    auto *more = new QToolBar(QStringLiteral("More controls"));
    more->setObjectName(QStringLiteral("moreToolbar"));
    more->setMovable(false);
    more->setContextMenuPolicy(Qt::NoContextMenu);
    m_moreToolbar = more;
    addToolBarBreak(Qt::TopToolBarArea);
    addToolBar(Qt::TopToolBarArea, more);
    more->addWidget(new QLabel(QStringLiteral("Language:")));
    m_languageCombo = new QComboBox;
    m_languageCombo->setObjectName(QStringLiteral("languageSelector"));
    m_languageCombo->setMinimumWidth(180);
    m_languageCombo->setToolTip(settingTooltip(
        QStringLiteral("Changes AutoTuner's interface language immediately."),
        QStringLiteral("Built-in JSON packs fall back to English (UK) for unknown strings. Custom packs are validated and "
                       "copied into ~/.autotuner/languages.")));
    populateLanguageCombo();
    connect(m_languageCombo, &QComboBox::currentIndexChanged, this, &MainWindow::onLanguageChanged);
    more->addWidget(m_languageCombo);
    m_btnLanguageFolder = new QPushButton(QStringLiteral("Open language folder"));
    m_btnLanguageFolder->setToolTip(settingTooltip(
        QStringLiteral("Opens the folder for your own JSON language packs."),
        QString::fromUtf8("AutoTuner creates an English-based custom-language-template.json there once. Edit its ID, "
                          "name, locale, and translations, then choose Custom language pack… to validate and "
                          "activate it.")));
    connect(m_btnLanguageFolder, &QPushButton::clicked, this, &MainWindow::openLanguageFolder);
    more->addWidget(m_btnLanguageFolder);
    more->addSeparator();
    more->addWidget(new QLabel(QStringLiteral("Font:")));
    for (const auto &[delta, label] : {std::pair{-1, QString::fromUtf8("A−")}, std::pair{+1, QStringLiteral("A+")}}) {
        auto *button = new QPushButton(label);
        button->setFixedWidth(36);
        const int amount = delta;
        connect(button, &QPushButton::clicked, this, [this, amount] { changeFont(amount); });
        button->setToolTip(settingTooltip(
            QStringLiteral("Makes all interface text smaller or larger."),
            QString::fromUtf8("Changes the QApplication font size by one point within the 7–22 point range, "
                              "reapplies it to the monospace preview/log widgets, and persists the result for the next "
                              "launch.")));
        more->addWidget(button);
    }
    auto *settingsButton = new QPushButton(QString::fromUtf8("⚙ Settings"));
    m_btnSettings = settingsButton;
    connect(settingsButton, &QPushButton::clicked, this, &MainWindow::openApplicationSettings);
    settingsButton->setToolTip(settingTooltip(
        QStringLiteral("Opens application-wide startup and window behaviour options."),
        QStringLiteral("These opt-in preferences are shared by source and frozen builds through ~/.autotuner. They do "
                       "not change model tuning, generated llama-server arguments, or per-model Expert overrides.")));
    more->addWidget(settingsButton);
    auto *aboutButton = new QPushButton(QString::fromUtf8("ℹ About"));
    m_btnAbout = aboutButton;
    aboutButton->setObjectName(QStringLiteral("aboutToolbarButton"));
    connect(aboutButton, &QPushButton::clicked, this, [this] { showAbout(); });
    aboutButton->setToolTip(settingTooltip(
        QStringLiteral("Shows the version, project links and a manual update check."),
        QStringLiteral("The update check reads only the releases of nextscript/AutoTuner-C-20-Qt-6 on GitHub "
                       "and runs only when you click it. Install update downloads the package for this system, verifies it and restarts AutoTuner.")));
    more->addWidget(aboutButton);
    more->hide();

    // ── Sysinfo bar
    m_cpuLbl = new QLabel(QString::fromUtf8("CPU: —"));
    m_vramLbl = new QLabel(QString::fromUtf8("VRAM: —"));
    m_ramLbl = new QLabel(QString::fromUtf8("RAM: —"));
    m_gpuLbl = new QLabel(QString::fromUtf8("GPU: —"));
    const QList<QLabel *> hw{m_cpuLbl, m_vramLbl, m_ramLbl, m_gpuLbl};
    for (QLabel *l : hw)
        l->setProperty("themeRole", QStringLiteral("sysbar"));
    m_sysbar = new ResponsiveSystemBar(hw);
    m_sysbar->setProperty("themeRole", QStringLiteral("sysbar"));

    // ── Filter + model views
    auto *fr = new QWidget;
    auto *frl = new QHBoxLayout(fr);
    frl->setContentsMargins(2, 2, 2, 2);
    frl->addWidget(new QLabel(QStringLiteral("Filter:")));
    m_search = new QLineEdit;
    m_search->setPlaceholderText(QString::fromUtf8("type to filter…"));
    m_search->setToolTip(settingTooltip(
        QStringLiteral("Filters the model list while you type so large collections are easier to navigate."),
        QStringLiteral("The case-insensitive text filter changes only which already-scanned model entries are visible. "
                       "It does not rescan folders, modify files, or change the currently selected model's saved "
                       "settings.")));
    connect(m_search, &QLineEdit::textChanged, this, &MainWindow::applyFilter);
    frl->addWidget(m_search, 1);
    m_btnListView = new QPushButton(QString::fromUtf8("☷ List"));
    m_btnListView->setCheckable(true);
    m_btnListView->setToolTip(settingTooltip(
        QStringLiteral("Shows every model in the familiar flat list."),
        QStringLiteral("Favorites stay sorted first. Switching views keeps the active filter and selected model and does "
                       "not rescan or move any files.")));
    connect(m_btnListView, &QPushButton::clicked, this, [this] { setModelView(QStringLiteral("list")); });
    frl->addWidget(m_btnListView);
    m_btnTreeView = new QPushButton(QString::fromUcs4(U"\U0001F333 Folders"));
    m_btnTreeView->setCheckable(true);
    m_btnTreeView->setToolTip(settingTooltip(
        QStringLiteral("Groups models by their real folder and subfolder hierarchy."),
        QStringLiteral("Click folder rows to expand or collapse them. Favorites are also shown in a separate section at "
                       "the top while remaining visible in their original folders.")));
    connect(m_btnTreeView, &QPushButton::clicked, this, [this] { setModelView(QStringLiteral("tree")); });
    frl->addWidget(m_btnTreeView);

    m_modelList = new QListWidget;
    auto *listDelegate = new FavoriteStarDelegate(m_modelList);
    connect(listDelegate, &FavoriteStarDelegate::favoriteToggled, this, &MainWindow::setModelFavorite);
    m_modelList->setItemDelegate(listDelegate);
    connect(m_modelList, &QListWidget::currentItemChanged, this,
            [this](QListWidgetItem *cur, QListWidgetItem *) { onSelectionChanged(entryFromItem(cur)); });
    connect(m_modelList, &QListWidget::itemActivated, this,
            [this](QListWidgetItem *item) { onModelActivated(entryFromItem(item)); });
    m_modelList->setContextMenuPolicy(Qt::CustomContextMenu);
    connect(m_modelList, &QListWidget::customContextMenuRequested, this,
            [this](const QPoint &p) { showModelContextMenu(p, false); });

    m_modelTree = new QTreeWidget;
    m_modelTree->setHeaderHidden(true);
    m_modelTree->setUniformRowHeights(true);
    m_modelTree->setAnimated(true);
    auto *treeDelegate = new FavoriteStarDelegate(m_modelTree);
    connect(treeDelegate, &FavoriteStarDelegate::favoriteToggled, this, &MainWindow::setModelFavorite);
    m_modelTree->setItemDelegate(treeDelegate);
    connect(m_modelTree, &QTreeWidget::currentItemChanged, this,
            [this](QTreeWidgetItem *cur, QTreeWidgetItem *) { onSelectionChanged(entryFromItem(cur)); });
    connect(m_modelTree, &QTreeWidget::itemActivated, this,
            [this](QTreeWidgetItem *item, int) { onModelActivated(entryFromItem(item)); });
    connect(m_modelTree, &QTreeWidget::itemClicked, this, [this](QTreeWidgetItem *item, int) { onTreeItemClicked(item); });
    connect(m_modelTree, &QTreeWidget::itemExpanded, this, [this](QTreeWidgetItem *i) { onTreeExpansionChanged(i, true); });
    connect(m_modelTree, &QTreeWidget::itemCollapsed, this,
            [this](QTreeWidgetItem *i) { onTreeExpansionChanged(i, false); });
    m_modelTree->setContextMenuPolicy(Qt::CustomContextMenu);
    connect(m_modelTree, &QTreeWidget::customContextMenuRequested, this,
            [this](const QPoint &p) { showModelContextMenu(p, true); });

    m_modelViewStack = new QStackedWidget;
    m_modelViewStack->addWidget(m_modelList);
    m_modelViewStack->addWidget(m_modelTree);
    setModelView(m_modelViewMode, false, false);

    auto *left = new QWidget;
    auto *ll = new QVBoxLayout(left);
    ll->setContentsMargins(0, 0, 0, 0);
    ll->setSpacing(2);
    ll->addWidget(fr);
    ll->addWidget(m_modelViewStack);

    // ── Config preview
    m_configPreview = new ConfigPreviewWidget;
    m_configPreview->setObjectName(QStringLiteral("configPreview"));
    m_configPreview->setPlaceholderText(QString::fromUtf8("Select a model to see its config…"));
    m_configStack = new QStackedWidget;
    m_expertPanel = new ExpertPanel;
    connect(m_expertPanel, &ExpertPanel::configChanged, this, &MainWindow::onExpertCfgChanged);
    connect(m_expertPanel, &ExpertPanel::modeChanged, this,
            [this](const QString &mode) { log(QStringLiteral("[Expert] Mode → %1.").arg(mode)); });
    connect(m_expertPanel, &ExpertPanel::closeRequested, this, &MainWindow::exitExpertMode);
    connect(m_expertPanel, &ExpertPanel::stateChanged, this, &MainWindow::onExpertStateChanged);
    connect(m_expertPanel, &ExpertPanel::resetRequested, this, &MainWindow::onExpertReset);
    connect(m_expertPanel, &ExpertPanel::targetSpeedRequested, this, &MainWindow::startTargetSpeedOptimization);
    m_configStack->addWidget(m_configPreview);
    m_configStack->addWidget(m_expertPanel);
    m_configStack->setCurrentIndex(0);

    // ── Setting-profile bank
    m_settingProfileRow = new QWidget;
    auto *profileLayout = new QHBoxLayout(m_settingProfileRow);
    profileLayout->setContentsMargins(4, 2, 4, 2);
    profileLayout->addWidget(new QLabel(QStringLiteral("Settings profile:")));
    m_settingProfileCombo = new QComboBox;
    m_settingProfileCombo->setMinimumWidth(180);
    m_settingProfileCombo->addItem(QStringLiteral("Auto"), settings::kProfileAuto);
    for (const QString &slot : settings::profileSlots()) {
        if (slot == settings::kProfileAuto || slot == settings::kProfilePerform || settings::customProfileSlots().contains(slot))
            continue;
        m_settingProfileCombo->addItem(settings::settingProfileLabel(slot), slot);
    }
    m_settingProfileCombo->addItem(settings::settingProfileLabel(settings::kProfilePerform), settings::kProfilePerform);
    {
        int index = 1;
        for (const QString &slot : settings::customProfileSlots())
            m_settingProfileCombo->addItem(QStringLiteral("Custom %1").arg(index++), slot);
    }
    m_settingProfileCombo->setToolTip(settingTooltip(
        QStringLiteral("Switches instantly between untouched Auto tuning, the measured performance winner, and four "
                       "personal setting profiles."),
        QStringLiteral("Profiles are isolated by model, performance mode, selected draft head, and execution backend. "
                       "Perform Vulkan, Perform HIP, Perform CPU, and other detected backends stay independent and "
                       "disabled until measured. Editing Auto or Perform in Expert settings forks the change into a "
                       "Custom slot instead of overwriting either source.")));
    connect(m_settingProfileCombo, &QComboBox::currentIndexChanged, this, &MainWindow::onSettingProfileChanged);
    profileLayout->addWidget(m_settingProfileCombo, 1);
    m_btnRenameSettingProfile = new QPushButton(QStringLiteral("Rename"));
    m_btnRenameSettingProfile->setEnabled(false);
    m_btnRenameSettingProfile->setToolTip(
        QStringLiteral("Rename the selected Custom profile for this model and performance mode."));
    connect(m_btnRenameSettingProfile, &QPushButton::clicked, this, &MainWindow::renameSettingProfile);
    profileLayout->addWidget(m_btnRenameSettingProfile);
    m_settingProfileRow->setEnabled(false);

    // ── Expert/Diagnose row
    m_btnExpert = new QPushButton(QString::fromUcs4(U"🔧 Expert settings"));
    m_btnExpert->setToolTip(settingTooltip(
        QStringLiteral("Opens detailed controls for context, memory placement, sampling, reasoning, parallel requests, "
                       "and server flags."),
        QStringLiteral("Expert values are stored per model. Auto mode re-fits dependent values around your overrides; "
                       "Manual mode constructs the launch configuration directly and can create unsupported or unsafe "
                       "combinations.")));
    connect(m_btnExpert, &QPushButton::clicked, this, &MainWindow::enterExpertMode);
    m_btnDiagnose = new QPushButton(QString::fromUcs4(U"\U0001F50D Diagnose"));
    m_btnDiagnose->setToolTip(settingTooltip(
        QStringLiteral("Explains what AutoTuner detected about the selected model and why it chose the shown "
                       "configuration."),
        QStringLiteral("The report includes GGUF metadata inputs, architecture and MoE/hybrid classification, KV-size "
                       "math, context and memory capacity estimates, matched profile data, and warnings useful for "
                       "technical debugging.")));
    connect(m_btnDiagnose, &QPushButton::clicked, this, &MainWindow::showDiagnosticReport);
    m_btnDiagnose->setEnabled(false);
    m_btnBenchmark = new QPushButton(QString::fromUcs4(U"\U0001F680 Performance test"));
    m_btnBenchmark->setEnabled(false);
    m_btnBenchmark->setToolTip(settingTooltip(
        QStringLiteral("Measures realistic prompt and generation speed and saves an independent optimized profile for "
                       "every selected performance mode."),
        QString::fromUtf8("Runs fresh private loopback llama-server instances with either the standard 12.5% prompt "
                          "(65,536-token cap) or a custom 0.01–1" "00% uncapped prompt, plus 256 n_decode tokens. It "
                          "can test all four performance targets, all benchmarkable models, optional YaRN, and optional "
                          "MTP/draft depths. CPU threads and batch settings are swept and confirmed; the fastest mode is "
                          "reported, remembered per model, and selected. Exact contexts above the static safe estimate "
                          "are saved only after the real server proves them. No hardware overclock setting is changed.")));
    connect(m_btnBenchmark, &QPushButton::clicked, this, &MainWindow::startPerformanceTuning);
    m_btnPerformanceAnalysis = new QPushButton(QString::fromUcs4(U"📊 Performance report"));
    m_btnPerformanceAnalysis->setToolTip(settingTooltip(
        QStringLiteral("Shows summaries in-app and opens a detailed browser report for every run."),
        QStringLiteral("Quick pass, Standard 12.5%, and Custom evidence is grouped separately; "
                       "legacy 25% records migrate to Custom. The self-contained HTML expands "
                       "every candidate's settings, samples, PP/decode/end-to-end charts, "
                       "drafter variant, and drafted-token acceptance without external assets.")));
    connect(m_btnPerformanceAnalysis, &QPushButton::clicked, this, &MainWindow::showPerformanceAnalysis);
    m_btnExpertRow = new QWidget;
    auto *bex = new QHBoxLayout(m_btnExpertRow);
    bex->setContentsMargins(0, 0, 0, 0);
    bex->addStretch(1);
    bex->addWidget(m_btnExpert);
    bex->addWidget(m_btnDiagnose);
    bex->addWidget(m_btnBenchmark);
    bex->addWidget(m_btnPerformanceAnalysis);
    bex->addStretch(1);

    // ── Launch options
    m_launchOptionsGroup = new QGroupBox(QStringLiteral("Launch options"));
    auto *ol = new QVBoxLayout(m_launchOptionsGroup);
    ol->setSpacing(4);
    m_mmprojRow = new QWidget;
    auto *ml = new QHBoxLayout(m_mmprojRow);
    ml->setContentsMargins(0, 0, 0, 0);
    ml->setSpacing(4);
    ml->addWidget(new QLabel(QStringLiteral("mmproj:")));
    m_cbMmproj = new QComboBox;
    const QString mmprojTip = settingTooltip(
        QStringLiteral("Chooses the vision projector that lets a multimodal model understand images. Choose none for "
                       "text-only use."),
        QString::fromUtf8("Every projector found beside the model is listed. AutoTuner marks metadata or filename "
                          "mismatches with ⚠ but still allows experiments. The per-model selection supplies --mmproj "
                          "and can change VRAM/RAM use depending on projector precision and CPU-offload choice."));
    m_cbMmproj->setToolTip(mmprojTip);
    m_mmprojRow->setToolTip(mmprojTip);
    connect(m_cbMmproj, &QComboBox::currentIndexChanged, this, &MainWindow::onMmprojChanged);
    ml->addWidget(m_cbMmproj, 1);
    ol->addWidget(m_mmprojRow);
    m_draftRow = new QWidget;
    auto *dl = new QHBoxLayout(m_draftRow);
    dl->setContentsMargins(0, 0, 0, 0);
    dl->setSpacing(4);
    dl->addWidget(new QLabel(QStringLiteral("draft:")));
    m_cbDraft = new QComboBox;
    const QString draftTip = settingTooltip(
        QStringLiteral("Chooses a smaller draft or assistant model that may speed up generation by proposing tokens for "
                       "the main model to verify."),
        QString::fromUtf8("Lists external draft, EAGLE-3, DFlash, and supported embedded MTP paths. AutoTuner marks likely "
                          "incompatibilities with ⚠ but keeps them selectable. Selecting a draft enables it "
                          "immediately; selecting no draft disables model-based speculative decoding. The choice is "
                          "remembered per model."));
    m_cbDraft->setToolTip(draftTip);
    m_draftRow->setToolTip(draftTip);
    connect(m_cbDraft, &QComboBox::currentIndexChanged, this, &MainWindow::onDraftComboChanged);
    dl->addWidget(m_cbDraft, 1);
    ol->addWidget(m_draftRow);
    buildEngramRow(ol);
    buildLoraRow(ol);

    m_chkMmprojCpu = new ToggleSwitch(QStringLiteral("Keep mmproj in RAM (--no-mmproj-offload)"));
    m_chkMmprojCpu->setToolTip(settingTooltip(
        QStringLiteral("Keeps the vision projector in system memory. This frees GPU memory for the model or context, but "
                       "image processing becomes slower."),
        QStringLiteral("Emits --no-mmproj-offload. The projector's estimated footprint moves from VRAM to RAM in "
                       "AutoTuner's budget; text-token generation is mostly unaffected after image encoding, while each "
                       "image prefill uses CPU execution.")));
    m_chkNgram = new ToggleSwitch(QStringLiteral("n-gram speculative (ngram-mod)"));
    m_chkNgram->setToolTip(settingTooltip(
        QStringLiteral("Speeds up repetitive text or code by reusing patterns already found in the current context. It "
                       "needs no separate draft model."),
        QStringLiteral("Enables ngram-mod self-speculative decoding, which builds a rolling hash lookup table of roughly "
                       "16 MiB and proposes matching token sequences. Gains are workload-dependent and strongest for code "
                       "edits, summaries, or repeated reasoning patterns.")));
    m_chkPromptCache = new ToggleSwitch(QStringLiteral("Prompt caching (host RAM, -cram)"));
    m_chkPromptCache->setToolTip(settingTooltip(
        QStringLiteral("Keeps reusable prompt beginnings in system RAM so repeated long instructions can reach the first "
                       "generated token faster."),
        QStringLiteral("Enables llama-server --cache-ram. Matching system prompts, RAG scaffolds, or coding-agent "
                       "preambles can skip part of prompt evaluation. The configured MiB limit is included in RAM "
                       "planning; multimodal prompt reuse requires llama.cpp b10045 or newer.")));
    m_spPromptCacheMib = new QSpinBox;
    m_spPromptCacheMib->setRange(-1, 65536);
    m_spPromptCacheMib->setSpecialValueText(QStringLiteral("Unlimited (-1)"));
    m_spPromptCacheMib->setSuffix(QStringLiteral(" MiB cache limit"));
    m_spPromptCacheMib->setSingleStep(256);
    m_spPromptCacheMib->setValue(settings::getPromptCacheRamMib());
    m_spPromptCacheMib->setToolTip(settingTooltip(
        QStringLiteral("Limits how much system memory prompt caching may use. 2048 MiB is a bounded default; 0 disables "
                       "the cache and -1 allows it to grow."),
        QStringLiteral("Passed as --cache-ram / -cram. Positive values cap the host cache in MiB and are added to "
                       "AutoTuner's RAM estimate. Unlimited mode keeps a safety reserve but can still grow until "
                       "llama-server eviction or system memory pressure intervenes.")));
    m_chkThinking = new ToggleSwitch(QStringLiteral("Thinking / Reasoning"));
    m_chkThinking->setToolTip(settingTooltip(
        QStringLiteral("Allows supported reasoning models to use their thinking mode. Turn it off for shorter, direct "
                       "answers when the template supports that."),
        QStringLiteral("This per-model launch option controls whether AutoTuner applies the model/profile reasoning path. "
                       "Exact flags and output separation depend on the selected chat template and llama.cpp build; "
                       "Expert settings can further choose effort, token budget, and history preservation.")));
    for (QCheckBox *chk : {m_chkMmprojCpu, m_chkNgram, m_chkPromptCache, m_chkThinking}) {
        chk->setEnabled(false);
        ol->addWidget(chk);
    }
    ol->addWidget(m_spPromptCacheMib);
    connect(m_chkMmprojCpu, &QCheckBox::toggled, this, [this](bool c) {
        recordOverride(QStringLiteral("mmproj_cpu"), c);
        refreshConfigPreview();
    });
    connect(m_chkNgram, &QCheckBox::toggled, this, [this](bool c) {
        recordOverride(QStringLiteral("ngram"), c);
        refreshConfigPreview();
    });
    connect(m_chkPromptCache, &QCheckBox::toggled, this, [this](bool c) {
        recordOverride(QStringLiteral("prompt_cache"), c);
        m_spPromptCacheMib->setEnabled(c);
        refreshConfigPreview();
    });
    connect(m_spPromptCacheMib, &QSpinBox::valueChanged, this, [this](int v) {
        settings::setPromptCacheRamMib(v);
        refreshConfigPreview();
    });
    connect(m_chkThinking, &QCheckBox::toggled, this, [this](bool c) {
        recordOverride(QStringLiteral("thinking"), c);
        refreshConfigPreview();
    });

    auto *right = new QWidget;
    auto *rl2 = new QVBoxLayout(right);
    rl2->setContentsMargins(0, 0, 0, 0);
    rl2->setSpacing(4);
    m_memoryBar = new MemoryBreakdownWidget;
    m_memoryBar->setObjectName(QStringLiteral("memoryBar"));
    rl2->addWidget(m_settingProfileRow);
    rl2->addWidget(m_memoryBar);
    rl2->addWidget(m_configStack, 1);
    rl2->addWidget(m_btnExpertRow);
    rl2->addWidget(m_launchOptionsGroup);

    auto *topSplit = new QSplitter(Qt::Horizontal);
    topSplit->setObjectName(QStringLiteral("top_split"));
    topSplit->setChildrenCollapsible(false);
    topSplit->addWidget(left);
    topSplit->addWidget(right);
    topSplit->setSizes({370, 650});

    m_logPanel = new QTextEdit;
    m_logPanel->setReadOnly(true);
    m_logPanel->setMinimumHeight(0);
    applyMonoFont(m_logPanel);
    m_logPanel->setPlaceholderText(QStringLiteral("AutoTuner status messages appear here.\nServer output is shown in the "
                                                  "separate terminal window."));
    m_mainSplit = new QSplitter(Qt::Vertical);
    m_mainSplit->setObjectName(QStringLiteral("main_split"));
    m_mainSplit->setChildrenCollapsible(true);
    m_mainSplit->addWidget(topSplit);
    m_mainSplit->addWidget(m_logPanel);
    m_mainSplit->setSizes({560, 240});
    m_logPanel->setMinimumSize(QSize(0, 0));
    topSplit->setMinimumHeight(0);
    m_mainSplit->setCollapsible(0, false);
    m_mainSplit->setCollapsible(1, true);
    m_mainSplit->setHandleWidth(6);
    m_splitters = {topSplit, m_mainSplit};

    // ── Button row
    auto *btnRow = new QWidget;
    auto *bl = new QHBoxLayout(btnRow);
    bl->setContentsMargins(6, 4, 6, 4);
    bl->addWidget(new QLabel(QStringLiteral("Host:")));
    m_hostEdit = new QLineEdit(QStringLiteral("127.0.0.1"));
    m_hostEdit->setFixedWidth(120);
    m_hostEdit->setToolTip(settingTooltip(
        QStringLiteral("Sets which network address the model server listens on. Keep 127.0.0.1 if only programs on this "
                       "computer should connect."),
        QStringLiteral("Passed as llama-server --host. 127.0.0.1 is loopback-only; 0.0.0.0 or a LAN address can expose "
                       "the OpenAI-compatible API, metrics, and slots endpoints to other devices. AutoTuner does not add "
                       "authentication or a firewall rule.")));
    bl->addWidget(m_hostEdit);
    bl->addWidget(new QLabel(QStringLiteral("Base port:")));
    m_portEdit = new QLineEdit(QString::number(m_basePort));
    m_portEdit->setFixedWidth(60);
    m_portEdit->setToolTip(settingTooltip(
        QStringLiteral("Sets the starting network port for model servers. The first server normally uses 1234 and "
                       "additional servers receive the next free port."),
        QString::fromUtf8("The validated value is persisted as base_port and passed as --port after adding the manual "
                          "offset and checking active server collisions. Stopped servers release their port for reuse; "
                          "valid ports are in the 1–65535 range.")));
    connect(m_portEdit, &QLineEdit::editingFinished, this, &MainWindow::persistBasePort);
    bl->addWidget(m_portEdit);
    bl->addWidget(new QLabel(QStringLiteral("Offset:")));
    m_portOffsetCombo = new QComboBox;
    m_portOffsetCombo->setFixedWidth(60);
    m_portOffsetCombo->setToolTip(settingTooltip(
        QString::fromUtf8("Adds 0–10 to the base port, making it easy to keep separate AutoTuner instances or "
                          "environments on predictable ports."),
        QStringLiteral("The persisted offset is added before AutoTuner searches for collisions with its managed servers. "
                       "For example, base 1234 plus offset 2 starts at 1236, then later concurrent servers use subsequent "
                       "free ports.")));
    for (int i = 0; i <= 10; ++i)
        m_portOffsetCombo->addItem(QString::number(i));
    m_portOffsetCombo->setCurrentIndex(std::max(0, std::min(m_portOffsetCombo->count() - 1, settings::getPortOffset())));
    connect(m_portOffsetCombo, &QComboBox::currentIndexChanged, this,
            [this](int) { settings::setPortOffset(m_portOffsetCombo->currentText().toLongLong()); });
    bl->addWidget(m_portOffsetCombo);
    bl->addStretch();
    bl->addWidget(new QLabel(QStringLiteral("Server:")));
    m_serverCombo = new QComboBox;
    m_serverCombo->setMinimumWidth(220);
    m_serverCombo->setToolTip(settingTooltip(
        QStringLiteral("Selects which running model server the status and Stop controls refer to."),
        QStringLiteral("Entries track a managed process, model, port, readiness, slot state, GPU placement, and estimated "
                       "VRAM footprint. Changing the selection does not stop or restart any server.")));
    bl->addWidget(m_serverCombo);
    buildLiveLoraButton(bl);
    m_btnToggleLog = new QPushButton(QString::fromUtf8("▾ Log"));
    m_btnToggleLog->setFixedHeight(32);
    m_btnToggleLog->setCheckable(true);
    m_btnToggleLog->setChecked(true);
    m_btnToggleLog->setToolTip(settingTooltip(
        QStringLiteral("Shows or completely hides AutoTuner's bottom status panel."),
        QStringLiteral("Moves the vertical splitter to restore its previous size or collapse the panel to zero. It "
                       "affects only the interface layout; the separate llama-server terminal and log generation continue "
                       "unchanged.")));
    connect(m_btnToggleLog, &QPushButton::clicked, this, &MainWindow::toggleLogPanel);
    bl->addWidget(m_btnToggleLog);
    m_btnOcr = new QPushButton(QString::fromUcs4(U"\U0001F4C4 OCR\u2026"));
    m_btnOcr->setFixedHeight(32);
    m_btnOcr->setEnabled(false);
    m_btnOcr->setVisible(false);
    m_btnOcr->setToolTip(settingTooltip(
        QStringLiteral("Opens the document workflow for the selected OCR model."),
        QStringLiteral("Accepts images, PDF, Word, OpenDocument, presentation, and spreadsheet inputs. Office files are "
                       "converted with LibreOffice, PDF pages are rendered with Qt PDF, and normalized images are sent "
                       "to the same llama-server chat-completions API used by the terminal workflow.")));
    connect(m_btnOcr, &QPushButton::clicked, this, &MainWindow::openOcrWorkflow);
    bl->addWidget(m_btnOcr);
    m_btnLaunch = new QPushButton(QString::fromUtf8("▶ Launch"));
    m_btnLaunch->setFixedHeight(32);
    m_btnLaunch->setEnabled(false);
    m_btnLaunch->setToolTip(settingTooltip(
        QStringLiteral("Starts the selected model with the shown Auto or Expert configuration. Existing servers can keep "
                       "running."),
        QStringLiteral("AutoTuner resolves a compatible binary, validates memory and flags, builds the llama-server "
                       "command, selects the requested or emptier GPU, assigns the next free port, and tracks the new "
                       "process and health endpoint.")));
    connect(m_btnLaunch, &QPushButton::clicked, this, &MainWindow::launchServer);
    bl->addWidget(m_btnLaunch);
    m_btnStop = new QPushButton(QString::fromUtf8("■ Stop"));
    m_btnStop->setFixedHeight(32);
    m_btnStop->setEnabled(false);
    m_btnStop->setToolTip(settingTooltip(
        QStringLiteral("Stops only the server currently selected in the Server list."),
        QStringLiteral("Requests a graceful termination of the tracked terminal process, then uses the platform-specific "
                       "fallback if needed. Other managed servers remain active and the released port becomes reusable.")));
    connect(m_btnStop, &QPushButton::clicked, this, &MainWindow::stopServer);
    bl->addWidget(m_btnStop);
    m_btnStopAll = new QPushButton(QString::fromUtf8("■ Stop all"));
    m_btnStopAll->setFixedHeight(32);
    m_btnStopAll->setEnabled(false);
    m_btnStopAll->setToolTip(settingTooltip(
        QStringLiteral("Stops every model server that this AutoTuner window launched."),
        QStringLiteral("Iterates over the managed server registry and performs the same graceful, platform-aware process "
                       "shutdown for each entry. Unrelated llama-server processes started elsewhere are not targeted.")));
    connect(m_btnStopAll, &QPushButton::clicked, this, &MainWindow::stopAllClicked);
    bl->addWidget(m_btnStopAll);
    m_btnQuit = new QPushButton(QStringLiteral("Quit"));
    m_btnQuit->setFixedHeight(32);
    m_btnQuit->setToolTip(settingTooltip(
        QStringLiteral("Closes AutoTuner completely instead of hiding it in the notification area."),
        QStringLiteral("Sets the explicit-quit path, asks for confirmation when managed servers are active, shuts them "
                       "down, saves window state, removes the tray icon, and exits the application process.")));
    connect(m_btnQuit, &QPushButton::clicked, this, &MainWindow::requestQuit);
    bl->addWidget(m_btnQuit);

    auto *root = new QWidget;
    auto *rootL = new QVBoxLayout(root);
    rootL->setContentsMargins(4, 0, 4, 0);
    rootL->setSpacing(0);
    rootL->addWidget(m_sysbar);
    rootL->addWidget(m_mainSplit, 1);
    rootL->addWidget(btnRow);
    setCentralWidget(root);
    m_status = new QStatusBar;
    setStatusBar(m_status);
    m_status->showMessage(QString::fromUtf8("Starting…"));

    m_language->applyTo(this);
    for (const QString &error : m_language->catalog().errors())
        log(QStringLiteral("[Language] Ignored pack: %1").arg(error));
    restoreSplitterStates();
}

// ---------------------------------------------------------------------------
// Language

void MainWindow::populateLanguageCombo()
{
    m_languageCombo->blockSignals(true);
    m_languageCombo->clear();
    for (const auto &pack : m_language->catalog().available()) {
        const QString label = pack.source == QLatin1String("builtin") ? pack.name : QString::fromUtf8("★ ") + pack.name;
        m_languageCombo->addItem(label, pack.qualifiedId());
        m_languageCombo->setItemData(m_languageCombo->count() - 1,
                                     QString::fromUtf8("%1 · %2").arg(pack.locale, pack.path), Qt::ToolTipRole);
    }
    m_languageCombo->insertSeparator(m_languageCombo->count());
    m_languageCombo->addItem(m_language->translate(QString::fromUtf8("Custom language pack…")), kCustomLanguageAction);
    m_languageCombo->setCurrentIndex(std::max(0, m_languageCombo->findData(m_language->currentId())));
    m_languageCombo->blockSignals(false);
}

void MainWindow::restoreLanguageCombo()
{
    m_languageCombo->blockSignals(true);
    m_languageCombo->setCurrentIndex(std::max(0, m_languageCombo->findData(m_language->currentId())));
    m_languageCombo->blockSignals(false);
}

void MainWindow::activateLanguage(const QString &languageId)
{
    const QString selected = m_language->select(languageId);
    settings::setLanguageId(selected);
    populateLanguageCombo();
    m_language->applyAll();
    if (m_currentEntry)
        showConfig(*m_currentEntry);
    if (!m_allEntries.isEmpty())
        applyFilter(m_search->text());
    m_status->showMessage(m_language->translate(QStringLiteral("Language changed.")), 3000);
}

void MainWindow::onLanguageChanged(int)
{
    const QString id = m_languageCombo->currentData().toString();
    if (id == kCustomLanguageAction) {
        importCustomLanguage();
        return;
    }
    if (!id.isEmpty())
        activateLanguage(id);
}

void MainWindow::importCustomLanguage()
{
    auto t = [this](const char *s) { return m_language->translate(QString::fromUtf8(s)); };
    const QString selected = QFileDialog::getOpenFileName(this, t("Select a custom AutoTuner language pack"),
                                                          m_language->catalog().userDir(),
                                                          t("AutoTuner language packs (*.json);;All files (*)"));
    if (selected.isEmpty()) {
        restoreLanguageCombo();
        return;
    }
    l10n::LanguagePack imported;
    try {
        imported = m_language->catalog().importPack(selected);
    } catch (const l10n::LanguagePackExists &) {
        if (QMessageBox::question(this, t("Language pack"), t("A language pack with this ID already exists. Replace it?"),
                                  QMessageBox::Yes | QMessageBox::No)
            != QMessageBox::Yes) {
            restoreLanguageCombo();
            return;
        }
        try {
            imported = m_language->catalog().importPack(selected, true);
        } catch (const std::exception &exc) {
            QMessageBox::warning(this, t("Could not load language pack"), QString::fromStdString(exc.what()));
            restoreLanguageCombo();
            return;
        }
    } catch (const std::exception &exc) {
        QMessageBox::warning(this, t("Could not load language pack"), QString::fromStdString(exc.what()));
        restoreLanguageCombo();
        return;
    }
    populateLanguageCombo();
    activateLanguage(imported.qualifiedId());
    log(QStringLiteral("[Language] Imported %1: %2").arg(imported.name, imported.path));
    QMessageBox::information(this, t("Language pack imported"), t("The language pack was imported and activated."));
}

void MainWindow::openLanguageFolder()
{
    try {
        const QString tmpl = m_language->catalog().ensureCustomTemplate();
        openLocalFolder(m_language->catalog().userDir());
        log(QStringLiteral("[Language] Custom-pack template: %1").arg(tmpl));
    } catch (const std::exception &exc) {
        QMessageBox::warning(this, m_language->translate(QStringLiteral("Could not load language pack")),
                             QString::fromStdString(exc.what()));
    }
}

// ---------------------------------------------------------------------------
// Layout / font persistence

void MainWindow::restoreWindowGeometry()
{
    if (const auto g = settings::getWindowGeometry())
        restoreGeometry(QByteArray::fromBase64(g->toLatin1()));
    if (const auto s = settings::getWindowState())
        restoreState(QByteArray::fromBase64(s->toLatin1()));
}

void MainWindow::persistWindowGeometry()
{
    settings::setWindowGeometry(QString::fromLatin1(saveGeometry().toBase64()));
    settings::setWindowState(QString::fromLatin1(saveState().toBase64()));
    persistSplitterStates();
}

void MainWindow::persistSplitterStates()
{
    for (QSplitter *sp : m_splitters)
        if (!sp->objectName().isEmpty())
            settings::setSplitterState(sp->objectName(), QString::fromLatin1(sp->saveState().toBase64()));
}

void MainWindow::restoreSplitterStates()
{
    for (QSplitter *sp : m_splitters) {
        if (sp->objectName().isEmpty())
            continue;
        if (const auto b64 = settings::getSplitterState(sp->objectName()))
            sp->restoreState(QByteArray::fromBase64(b64->toLatin1()));
    }
}

void MainWindow::persistBasePort()
{
    bool ok = false;
    const int port = m_portEdit->text().trimmed().toInt(&ok);
    if (!ok)
        return;
    m_basePort = port;
    settings::setBasePort(port);
}

void MainWindow::applyMonoFont(QTextEdit *w)
{
    w->setFont(m_theme->monoFont(m_fontSize));
}

void MainWindow::changeFont(int delta)
{
    const int newSize = std::max(7, std::min(22, m_fontSize + delta));
    if (newSize == m_fontSize)
        return;
    m_fontSize = newSize;
    QFont f = QApplication::font();
    f.setPointSize(m_fontSize);
    QApplication::setFont(f);
    // The monospace log panel has its own font; the card preview re-renders at the new size.
    QFont lf = m_logPanel->font();
    lf.setPointSize(m_fontSize);
    m_logPanel->setFont(lf);
    m_configPreview->refreshTheme();
    settings::setFontSize(m_fontSize);
}

// ---------------------------------------------------------------------------
// Log

void MainWindow::log(const QString &msg)
{
    QString clean = msg;
    while (clean.endsWith(QLatin1Char('\n')))
        clean.chop(1);
    m_logPanel->append(clean);
    if (m_appLogPath) {
        QFile f(*m_appLogPath);
        if (f.open(QIODevice::Append | QIODevice::Text))
            f.write((QDateTime::currentDateTime().toString(Qt::ISODate) + QLatin1Char(' ') + clean + QLatin1Char('\n')).toUtf8());
        else
            m_appLogPath.reset();
    }
    if (QScrollBar *sb = m_logPanel->verticalScrollBar())
        sb->setValue(sb->maximum());
}

// ---------------------------------------------------------------------------
// Quit / close

void MainWindow::requestQuit()
{
    m_forceQuit = true;
    if (close())
        QApplication::quit();
}

void MainWindow::activateFromOtherInstance()
{
    log(QStringLiteral("A second AutoTuner start was redirected to this running instance."));
    if (isMinimized())
        setWindowState((windowState() & ~Qt::WindowMinimized) | Qt::WindowActive);
    show();
    raise();
    activateWindow();
    QApplication::alert(this);
}

void MainWindow::closeEvent(QCloseEvent *event)
{
    // The confirmed all-model metadata inventory is still being written.
    if (m_diagnosticThread != nullptr && m_diagnosticThread->isRunning()) {
        m_forceQuit = false;
        QMessageBox::information(this, QStringLiteral("Metadata scan in progress"),
                                 QStringLiteral("AutoTuner is still writing the confirmed all-model metadata "
                                                "report. Please wait for it to finish before closing."));
        event->ignore();
        return;
    }
    persistWindowGeometry();
    // Hide-on-close applies only to an ordinary title-bar close; Quit sets m_forceQuit.
    if (settings::getMinimizeOnClose() && !m_forceQuit) {
        if (!hideToTray())
            QMessageBox::warning(this, QStringLiteral("Notification area unavailable"),
                                 QStringLiteral("This desktop does not currently provide a system tray, so AutoTuner "
                                                "cannot be hidden there. Disable the option in Settings or enable tray "
                                                "support in your desktop environment."));
        event->ignore();
        return;
    }
    // A benchmark owns a private llama-server and an active HTTP connection:
    // cancel it and wait for its cleanup before the window can go away.
    if (!stopBenchmarkForQuit()) {
        m_forceQuit = false;
        event->ignore();
        return;
    }
    // Same for a running OCR job (job-owned server, blocking page request).
    if (!stopOcrForQuit()) {
        m_forceQuit = false;
        event->ignore();
        return;
    }
    m_sysinfoTimer->stop();
    m_pollTimer->stop();
    pruneDeadServers();
    if (!m_servers.isEmpty()) {
        const auto reply = QMessageBox::question(this, QStringLiteral("Servers still running"),
                                                 QStringLiteral("Stop %1 running server(s) and quit?").arg(m_servers.size()),
                                                 QMessageBox::Yes | QMessageBox::No);
        if (reply != QMessageBox::Yes) {
            m_forceQuit = false;
            m_pollTimer->start(500);
            m_sysinfoTimer->start(6000);
            event->ignore();
            return;
        }
    }
    // No later user decision can cancel shutdown: stop accepting external
    // model switches before terminating the processes they control.
    m_controlClosing = true;
    stopControlApi();
    if (!m_servers.isEmpty())
        stopAllServers();
    m_closing = true;
    destroyTrayIcon();
    event->accept();
}

// ---------------------------------------------------------------------------
// Notification area (tray)

bool MainWindow::ensureTrayIcon()
{
    if (m_trayIcon) {
        if (!m_trayIcon->isVisible())
            m_trayIcon->show();
        return true;
    }
    if (!systemTraySupported())
        return false;
    QIcon icon = windowIcon();
    if (icon.isNull())
        icon = QApplication::windowIcon();
    if (icon.isNull()) {
        const QString fallback = QDir(resourceDir(QStringLiteral("assets"))).filePath(QStringLiteral("AutoTuner.png"));
        if (QFileInfo(fallback).isFile())
            icon = QIcon(fallback);
    }
    if (icon.isNull())
        return false;
    m_trayIcon = new QSystemTrayIcon(icon, this);
    m_trayIcon->setToolTip(QStringLiteral("AutoTuner"));
    m_trayMenu = new QMenu(this);
    m_trayMenu->addAction(QStringLiteral("Show AutoTuner"), this, &MainWindow::restoreFromTray);
    m_trayMenu->addSeparator();
    m_trayMenu->addAction(QStringLiteral("Quit"), this, &MainWindow::requestQuit);
    m_trayIcon->setContextMenu(m_trayMenu);
    connect(m_trayIcon, &QSystemTrayIcon::activated, this, [this](QSystemTrayIcon::ActivationReason reason) {
        if (reason == QSystemTrayIcon::Trigger || reason == QSystemTrayIcon::DoubleClick)
            restoreFromTray();
    });
    m_trayIcon->show();
    return true;
}

bool MainWindow::hideToTray()
{
    if (!ensureTrayIcon())
        return false;
    m_trayRestoreMaximized = isMaximized();
    hide();
    if (!m_trayHintShown && m_trayIcon) {
        if (QSystemTrayIcon::supportsMessages())
            m_trayIcon->showMessage(QStringLiteral("AutoTuner is still running"),
                                    QStringLiteral("Use the notification-area icon to restore or quit AutoTuner."),
                                    QSystemTrayIcon::Information, 4000);
        m_trayHintShown = true;
    }
    return true;
}

bool MainWindow::startInNotificationArea()
{
    if (!ensureTrayIcon())
        return false;
    m_trayRestoreMaximized = isMaximized();
    log(QStringLiteral("Started from the login entry; AutoTuner is waiting in the notification area."));
    return true;
}

void MainWindow::restoreFromTray()
{
    if (m_trayRestoreMaximized)
        showMaximized();
    else
        showNormal();
    raise();
    activateWindow();
}

void MainWindow::destroyTrayIcon()
{
    if (m_trayIcon) {
        m_trayIcon->hide();
        m_trayIcon->deleteLater();
    }
    m_trayIcon = nullptr;
    if (m_trayMenu)
        m_trayMenu->deleteLater();
    m_trayMenu = nullptr;
}

} // namespace autotuner::gui
