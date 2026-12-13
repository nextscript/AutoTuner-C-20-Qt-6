#pragma once
// Surfaces of the advanced optimization (native-only): the setup with a live
// preview of the planned tests, the non-blocking progress window and the
// result view. They hold no search logic; everything they show comes from
// tuning/Optimizer.h and report/OptimizerReport.h.

#include "gui/BenchmarkPlan.h"
#include "report/OptimizerReport.h"
#include "tuning/Optimizer.h"

#include <QDialog>
#include <QSet>

#include <atomic>
#include <functional>
#include <memory>

class QCheckBox;
class QCloseEvent;
class QComboBox;
class QDoubleSpinBox;
class QLabel;
class QListWidget;
class QProgressBar;
class QPushButton;
class QSpinBox;
class QTableWidget;
class QTimer;
class QToolButton;
class QTreeWidget;
class QVBoxLayout;

namespace autotuner::gui {

// What the setup dialog needs to know; filled on the GUI thread.
struct OptimizerSetupContext {
    QString modelName;
    long long ctx = 0;
    long long parallel = 1;
    QString cacheK;
    QString cacheV;
    QStringList kvTypesK; // selectable types
    QStringList kvTypesV;
    QList<PerformanceRuntimeOption> builds; // the active build first
    QList<tuning::opt::ParameterLock> locks; // lockable parameters with value and origin
    QSet<QString> presetLocks;               // explicit user values
    bool hasGpu = true;
    bool windows = false;
    tuning::opt::SearchDefaults defaults;
};

// The choices of the user.
struct OptimizerSetup {
    tuning::opt::SearchMode mode = tuning::opt::SearchMode::Balanced;
    tuning::opt::SearchGoal goal = tuning::opt::SearchGoal::ResponseTime;
    std::optional<double> targetTps;
    long long minCtxPerSlot = 0;
    double vramReserveMib = 1024;
    double maxRamPercent = 90;
    QStringList allowedCacheK;
    QStringList allowedCacheV;
    QList<tuning::opt::ParameterLock> locks;
    double budgetMinutes = 60;
    QList<tuning::opt::LoadProfile> loads;
    QList<PerformanceRuntimeOption> builds;
    bool testPriority = false;
    bool testLoadModes = false;
};

struct OptimizerPreview {
    tuning::opt::OptimizerPlan plan;
    QHash<QString, QString> buildLabels; // id -> label
    QString error;
    QString resumableSince; // an interrupted run that can be continued
};

class OptimizerSetupDialog : public QDialog {
    Q_OBJECT
public:
    // `planner` runs on a worker thread and must only use captured values.
    using Planner = std::function<OptimizerPreview(const OptimizerSetup &)>;
    // Version, backend and features of a build; also called on a worker.
    using Describer = std::function<QString(const PerformanceRuntimeOption &)>;

    OptimizerSetupDialog(const OptimizerSetupContext &context, Planner planner, Describer describer = {},
                         QWidget *parent = nullptr);
    ~OptimizerSetupDialog() override;

    OptimizerSetup setup() const;
    bool resumeRequested() const;
    void accept() override;

    QComboBox *modeCombo = nullptr;
    QCheckBox *targetCheck = nullptr;
    QDoubleSpinBox *targetSpin = nullptr;
    QSpinBox *minContextSpin = nullptr;
    QSpinBox *budgetSpin = nullptr;
    QListWidget *buildList = nullptr;
    QComboBox *goalCombo = nullptr;
    QSpinBox *reserveSpin = nullptr;
    QSpinBox *ramSpin = nullptr;
    QListWidget *kvListK = nullptr;
    QListWidget *kvListV = nullptr;
    QCheckBox *priorityCheck = nullptr;
    QCheckBox *loadModeCheck = nullptr;
    QListWidget *lockList = nullptr;
    QComboBox *profileCombo = nullptr;
    QTableWidget *loadTable = nullptr;
    QCheckBox *reuseCheck = nullptr;
    QLabel *summaryLabel = nullptr;
    QLabel *problemLabel = nullptr;
    QTreeWidget *planTree = nullptr;
    QCheckBox *resumeCheck = nullptr;
    QPushButton *startButton = nullptr;

signals:
    void previewReady();

private:
    QToolButton *addSection(QVBoxLayout *layout, const QString &title, QWidget *content, bool open = false);
    void resetLoads();
    void addLoadRow(const tuning::opt::LoadProfile &load);
    long long contextPerSlot() const;
    void schedulePreview();
    void startPreview();
    void showPreview(const OptimizerPreview &preview);
    tuning::opt::SearchMode mode() const;

    OptimizerSetupContext m_context;
    Planner m_planner;
    QTimer *m_debounce = nullptr;
    bool m_planning = false;
    bool m_replan = false;
    bool m_budgetEdited = false;
    bool m_goalEdited = false;
    bool m_updating = false;
    int m_nextLoad = 0;
    std::shared_ptr<std::atomic<bool>> m_closed = std::make_shared<std::atomic<bool>>(false);
};

class OptimizerProgressDialog : public QDialog {
    Q_OBJECT
public:
    explicit OptimizerProgressDialog(const QString &modelName, QWidget *parent = nullptr);
    void updateProgress(const tuning::opt::OptimizerProgress &progress);
    void markFinished();

    QLabel *phaseLabel = nullptr;
    QLabel *messageLabel = nullptr;
    QLabel *timeLabel = nullptr;
    QProgressBar *progressBar = nullptr;
    QPushButton *cancelButton = nullptr;

signals:
    void cancelRequested();

protected:
    void closeEvent(QCloseEvent *event) override;
    void reject() override;

private:
    void requestCancel();
    bool m_finished = false;
};

// Line chart of one measure over the measured context fill.
class OptimizerChartWidget : public QWidget {
    Q_OBJECT
public:
    explicit OptimizerChartWidget(const report::OptimizerChart &chart, QWidget *parent = nullptr);
    QSize sizeHint() const override { return {420, 230}; }
    QSize minimumSizeHint() const override { return {280, 190}; }

protected:
    void paintEvent(QPaintEvent *event) override;
    bool event(QEvent *event) override; // tooltip of the nearest point

private:
    QPointF position(const QPointF &value) const;
    QRectF plotRect() const;

    report::OptimizerChart m_chart;
    double m_xMax = 1.0;
    double m_yMax = 1.0;
    double m_yStep = 1.0;
};

class OptimizerResultDialog : public QDialog {
    Q_OBJECT
public:
    // `adoptProblem`: why the result cannot be started or saved ("" = it can).
    OptimizerResultDialog(const Json &record, const QString &adoptProblem = {}, QWidget *parent = nullptr);

    const Json &record() const { return m_record; }

    QLabel *headlineLabel = nullptr;
    QLabel *targetLabel = nullptr;
    QPushButton *saveButton = nullptr;
    QPushButton *launchButton = nullptr;
    QPushButton *copyButton = nullptr;
    QPushButton *exportButton = nullptr;
    QPushButton *discardButton = nullptr;

signals:
    void saveRequested();
    void launchRequested();
    void copyRequested();
    void exportRequested();
    void discardRequested();

private:
    Json m_record;
};

} // namespace autotuner::gui
