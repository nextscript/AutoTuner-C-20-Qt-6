#pragma once
// Port of diagnostics.py: metadata audit and the per-model diagnostic report
// used by `--diagnose` (DiagnosticWarning, audit_model_metadata,
// format_diagnostic_report, find_model_by_substring).
//
// The shareable support report (format_support_report / write_support_report)
// is consumed by the GUI and is ported together with it (stage 6).

#include "gguf/ModelEntry.h"

#include <QList>
#include <QString>

namespace autotuner::diagnostics {

struct DiagnosticWarning {
    QString id;
    QString message;
    QString toString() const { return QStringLiteral("[%1] %2").arg(id, message); }
};

QList<DiagnosticWarning> auditModelMetadata(const gguf::ModelEntry &model);
QString formatDiagnosticReport(const gguf::ModelEntry &model);
QList<gguf::ModelEntry> findModelBySubstring(const QList<gguf::ModelEntry> &models, const QString &needle);

} // namespace autotuner::diagnostics
