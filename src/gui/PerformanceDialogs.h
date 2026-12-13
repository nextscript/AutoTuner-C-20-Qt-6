#pragma once
// Ports of qt_launcher._PerformanceTuneSetupDialog (scope and optional
// expensive axes of a performance suite), _PerformanceTuneDialog
// (non-blocking progress surface with stop/cancel requests) and
// _LongMessageDialog (scrollable replacement for oversized QMessageBox text).

#include "gui/BenchmarkPlan.h"

#include <QDialog>
#include <QMap>
#include <QMessageBox>

class QCheckBox;
class QComboBox;
class QDoubleSpinBox;
class QLabel;
class QListWidget;
class QPlainTextEdit;
class QProgressBar;
class QPushButton;
class QSpinBox;

namespace autotuner::gui {

class PerformanceTuneSetupDialog : public QDialog {
    Q_OBJECT
public:
    PerformanceTuneSetupDialog(const QString &modelName, long long defaultContext, long long maximumContext,
                               int modelCount, QWidget *parent = nullptr,
                               const QList<PerformanceRuntimeOption> &runtimeOptions = {});

    QStringList selectedTargets() const;
    QList<PerformanceRuntimeOption> selectedRuntimeOptions() const;
    QString benchmarkType() const;           // fast | quick | custom
    long long desiredContext() const;        // 0 = adaptive per job
    double promptContextFraction() const;
    void accept() override;

    QComboBox *contextModeCombo = nullptr;
    QSpinBox *contextSpin = nullptr;
    QComboBox *testLengthCombo = nullptr;
    QDoubleSpinBox *customPercentSpin = nullptr;
    QCheckBox *realValidation = nullptr;
    QCheckBox *enableYarn = nullptr;
    QComboBox *runtimeScopeCombo = nullptr;
    QListWidget *runtimeList = nullptr;
    QMap<QString, QCheckBox *> modeChecks; // insertion order follows listTargetNames()
    QStringList modeOrder;
    QCheckBox *tuneMtp = nullptr;
    QCheckBox *testExternalDrafters = nullptr;
    QCheckBox *tryBestSettings = nullptr;
    QCheckBox *allModels = nullptr;
    QCheckBox *rerunAllModels = nullptr;
    QPushButton *advancedButton = nullptr;
    bool advancedRequested = false; // accepted through the button above

private:
    void updateRuntimeOptionStates();
    void updateAllModelsOptions(bool checked);
    void updateTestOptionStates();
    void updateContextOptionStates();

    QList<PerformanceRuntimeOption> m_runtimeOptions;
};

class PerformanceTuneDialog : public QDialog {
    Q_OBJECT
public:
    PerformanceTuneDialog(const QString &summary, int jobCount, QWidget *parent = nullptr, bool allowModelStop = false);

    void updateProgress(int completed, int total, const QString &message);
    void markFinished();

    QLabel *statusLabel = nullptr;
    QProgressBar *progressBar = nullptr;
    QPushButton *stopAfterModelButton = nullptr;
    QPushButton *stopAfterModeButton = nullptr;
    QPushButton *cancelButton = nullptr;

signals:
    void cancelRequested();
    void stopAfterModelRequested();
    void stopAfterModeRequested();

protected:
    void closeEvent(QCloseEvent *event) override;

private:
    void requestStopAfterModel();
    void requestStopAfterMode();
    void requestCancel();

    bool m_finished = false;
};

class LongMessageDialog : public QDialog {
    Q_OBJECT
public:
    LongMessageDialog(const QString &title, const QString &message, QMessageBox::Icon icon = QMessageBox::Information,
                      QWidget *parent = nullptr);
    QPlainTextEdit *text = nullptr;
};

} // namespace autotuner::gui
