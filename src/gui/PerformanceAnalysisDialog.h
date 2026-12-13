#pragma once
// Port of qt_launcher._PerformanceAnalysisDialog: in-app view of the saved
// benchmark evidence of the selected model, one tile per test type (Quick
// pass, Standard 12.5%, Custom) with winner bars and every candidate run,
// including failed settings. The detailed HTML report stays global.

#include "core/PyCompat.h"

#include <QDialog>
#include <QList>
#include <QMap>
#include <QStringList>

#include <functional>

class QFrame;
class QWidget;

namespace autotuner::gui {

class PerformanceAnalysisDialog : public QDialog {
    Q_OBJECT
public:
    // `htmlPath` empty: no "Open detailed HTML report" button.
    PerformanceAnalysisDialog(const Json &recordsByTest, QWidget *parent = nullptr, const QString &htmlPath = QString(),
                              const QString &selectedModelName = QString());

    // Stored runs of the advanced optimization: a list with an Open button.
    void addOptimizationRuns(const QList<Json> &runs, const std::function<void(const Json &)> &open);

    QMap<QString, QFrame *> testTiles;
    QMap<QString, int> recordCountByTest;
    QMap<QString, int> candidateCountByTest;
    QMap<QString, int> failedCandidateCountByTest;
    QMap<QString, QStringList> modelNamesByTest;

private:
    QFrame *buildTestTile(const QString &testType, const QList<const Json *> &records);
};

} // namespace autotuner::gui
