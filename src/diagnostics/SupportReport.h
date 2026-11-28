#pragma once
// Port of the privacy-conscious support report of diagnostics.py
// (_tail_text, _redact_support_text, _format_system_support,
// format_support_report, write_support_report).
//
// Native header lines: "Qt: <version> (<exe>)" replaces Python's
// "Python: …" line and "Runtime: native binary" its frozen/source line;
// everything else is the Python text.

#include "gguf/MetadataCache.h"
#include "gguf/ModelEntry.h"
#include "hardware/HardwareTypes.h"

#include <QList>
#include <QString>
#include <QStringList>

#include <optional>
#include <stdexcept>
#include <utility>

namespace autotuner::diagnostics {

struct SupportReportInputs {
    QList<gguf::ModelEntry> models;
    std::optional<hardware::SystemInfo> system;
    QList<std::pair<QString, QString>> forks; // (display name, path)
    std::optional<QString> activeFork;
    QStringList modelRoots;
    std::optional<QString> appLogPath;
    bool debugEnabled = false;
};

// The header values that differ between processes; tests pin them.
struct SupportReportHeader {
    QString generatedUtc; // datetime.now(timezone.utc).isoformat(timespec="seconds")
    QString appVersion;
    QString runtimeLine;  // "Qt: 6.10.3 (AutoTuner.exe)"
    QString runtimeKind;  // "native binary"
    QString platform;     // platform.platform()
    QString machine;      // platform.machine()
};
SupportReportHeader currentSupportHeader();

// _tail_text(): the last `maxBytes` bytes, decoded as UTF-8 with U+FFFD.
QString supportTailText(const std::optional<QString> &path, qint64 maxBytes = 512 * 1024);

// Directory replaced by "<AUTOTUNER_APP>" (Python: the folder of diagnostics.py;
// native: the folder of the running executable).
QString supportAppRoot();

// _redact_support_text(); path matching is case-insensitive on Windows.
QString redactSupportText(const QString &text, const QStringList &roots, const QString &appRoot,
                          bool caseInsensitive =
#ifdef Q_OS_WIN
                              true
#else
                              false
#endif
);

// _format_system_support()
QStringList formatSystemSupport(const std::optional<hardware::SystemInfo> &system);

// format_support_report(); `header`/`cache`/`appRoot` default to the live values.
QString formatSupportReport(const SupportReportInputs &inputs, const std::optional<SupportReportHeader> &header = {},
                            const std::optional<gguf::CacheStats> &cache = {},
                            const std::optional<QString> &appRoot = {});

class SupportReportError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// write_support_report(): <output>/AutoTuner-support-YYYYmmdd-HHMMSS-ffffff.txt
// (default output: <app data>/reports). Throws SupportReportError.
QString writeSupportReport(const SupportReportInputs &inputs, const std::optional<QString> &outputDir = {});

} // namespace autotuner::diagnostics
