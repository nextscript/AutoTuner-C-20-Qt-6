#pragma once
// Port of performance_report.py: self-contained, dependency-free HTML report
// of every saved benchmark run (Quick pass, Standard, Custom).
//
// The input is the structure returned by settings::listPerformanceRunResults()
// ({"fast": [...], "quick": [...], "custom": [...]}); records are raw JSON as
// stored in autotuner_settings.json, so every field is coerced exactly like
// Python's float()/int()/str() would.

#include "core/PyCompat.h"

#include <QDateTime>
#include <QString>

#include <optional>

namespace autotuner::report {

// build_performance_report_html(). `publicReport` replaces machine-local
// paths and validates the result; a validation failure returns nullopt and
// the ValueError text in *error.
std::optional<QString> buildPerformanceReportHtml(const Json &recordsByTest, const QDateTime &generatedAt,
                                                  bool publicReport = false, QString *error = nullptr);

// validate_public_report_html(): nullopt when publishable, otherwise the
// ValueError text ("...must not contain scripts" / "...machine-local path").
std::optional<QString> validatePublicReportHtml(const QString &html);

// _redact_local_paths(): every absolute path form -> "[local path omitted]".
QString redactLocalPaths(const QString &text);

// write_performance_report(): writes ~/.autotuner/reports/
// performance-report-YYYYmmdd-HHMMSS.html (or `destination`) and
// performance-report-latest.html next to it, both atomically. Returns the
// written path, or an empty string and *error.
QString writePerformanceReport(const Json &recordsByTest, const QString &destination = QString(),
                               QString *error = nullptr);

// write_public_performance_report(): path-redacted report for static hosting.
QString writePublicPerformanceReport(const Json &recordsByTest, const QString &destination,
                                     const QDateTime &generatedAt = QDateTime(), QString *error = nullptr);

// qt_launcher._performance_records_for_model(): the complete evidence of
// exactly one model ({"fast", "quick", "custom"}), matched by resolved path,
// by file name plus size, or (records without a path) by model name plus size.
Json performanceRecordsForModel(const Json &recordsByTest, const QString &modelPath, long long sizeBytes,
                                const QString &modelName);

// pathlib.PureWindowsPath(path).name on Windows, PurePosixPath elsewhere.
QString pyPathName(const QString &path);

} // namespace autotuner::report
