#pragma once
// Port of get_metadata.py: the bounded Markdown inventory of every GGUF
// header below the active model folders (Diagnose → "Scan all model
// metadata…"). Tensor payloads are never read; paths are root-relative.

#include "core/PyCompat.h"

#include <QList>
#include <QString>
#include <QStringList>

#include <functional>
#include <stdexcept>

namespace autotuner::diagnostics {

// (completed, total, name) like the Python ProgressCallback.
using MetadataProgress = std::function<void(int, int, const QString &)>;

// discover_gguf_files(): unique "*.gguf" entries below the existing roots,
// each root sorted by casefold() of the full path (Path.rglob semantics: no
// symlinked directories are followed, matching is case-insensitive on Windows).
QStringList discoverGgufFiles(const QStringList &roots);

// _relative_label()
QString metadataRelativeLabel(const QString &path, const QStringList &roots);

// _render_value() / _escape_table()
QString renderMetadataValue(const Json &value);
QString escapeMetadataTable(const QString &value);

// format_metadata_markdown(); `metadata[i]` belongs to `files[i]`.
QString formatMetadataMarkdown(const QStringList &files, const QList<Json> &metadata, const QStringList &roots);

struct MetadataReportResult {
    QString path;
    int count = 0;
};

class MetadataReportError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// write_metadata_report(): scan, flush the metadata cache, write atomically
// (UTF-8, text-mode newlines like Python). Throws MetadataReportError.
MetadataReportResult writeMetadataReport(const QStringList &roots, const QString &outputMd,
                                         const MetadataProgress &progress = {});

// Python text-mode write: "\n" becomes os.linesep.
QByteArray pyTextModeBytes(const QString &text);

} // namespace autotuner::diagnostics
