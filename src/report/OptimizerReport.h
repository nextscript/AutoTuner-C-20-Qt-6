#pragma once
// Report of one advanced-optimization run (native-only). The dialog and the
// exported HTML file are built from the same rows, so both always say the same.
// The classic performance report (PerformanceReport.h) is independent of this.

#include "core/PyCompat.h"

#include <QList>
#include <QPointF>
#include <QString>
#include <QStringList>

#include <functional>

namespace autotuner::report {

// Translates a source text or a formatted message; identity when empty.
using Translate = std::function<QString(const QString &)>;

struct OptimizerTable {
    QString title;
    QString note;
    QStringList headers;
    QList<QStringList> rows;
};

struct OptimizerSeries {
    QString name;
    QList<QPointF> points; // x: measured context fill in tokens
};
struct OptimizerChart {
    QString title;
    QString unit;
    QList<OptimizerSeries> series; // always current profile first, best candidate second
};

struct OptimizerReport {
    QString modelName;
    QString headline;
    QString verdict;     // why this one
    QString targetLine;  // "" without a target
    bool targetMissed = false;
    QStringList notices; // KV change, other build, limits, incomplete run ...
    OptimizerTable overview;
    QList<OptimizerChart> charts;
    QList<OptimizerTable> tables;
};

// The candidate object with this id, or null.
const Json *optimizerCandidate(const Json &record, const QString &id);
QString optimizerRecommendedId(const Json &record); // "" = nothing recommended

OptimizerReport buildOptimizerReport(const Json &record, const Translate &translate = {});

// Self-contained page without scripts. Local paths, credentials and prompts are
// left out; all texts are escaped.
QString optimizerReportHtml(const Json &record, const Translate &translate = {});
// Writes the page atomically (default: the reports folder). "" and *error on failure.
QString writeOptimizerReport(const Json &record, const QString &destination = {}, const Translate &translate = {},
                             QString *error = nullptr);

} // namespace autotuner::report
