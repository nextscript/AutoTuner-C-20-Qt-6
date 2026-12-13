#pragma once
// External per-layer embedding ("Engram" / PLE) files beside a model.
//
// Layout: <model folder>/engram/*.gguf_file|*.gguf (folder name matched
// case-insensitively), plus the tables the model scanner found beside the
// model, in ngram/ or ple/ and in the family folder above it (5.7.8). llama.cpp loads such a file with `--ple FILE` (alias of
// `--shard`): it is appended as an extra GGUF shard and its
// per_layer_token_embd.weight overrides the table embedded in the model
// ("tensor 'per_layer_token_embd.weight' overridden by ..." on b13011).
//
// Native-only (no Python counterpart). Only GGUF headers are read, with
// bounds checked against the file size; weights are never loaded.

#include "core/PyCompat.h"
#include "gguf/ModelEntry.h"

#include <QList>
#include <QString>
#include <QStringList>

#include <optional>

namespace autotuner::gguf {

inline const QString kPleTensorName = QStringLiteral("per_layer_token_embd.weight");

enum class EngramStatus {
    Compatible,   // tensor width matches the model's per-layer embedding width
    Unverified,   // readable, but the model metadata cannot confirm it
    Incompatible, // proven mismatch (not selectable)
    Unreadable,   // missing, unreadable or damaged (not selectable)
};

struct EngramCandidate {
    QString absolutePath;
    QString relativePath; // relative to the model folder, '/' separators
    QString fileName;
    QString quantLabel;          // e.g. IQ4_NL; "unknown" when nothing identifies it
    bool quantFromTensor = false; // true: from the tensor type, false: from the file name
    qint64 fileSizeBytes = 0;
    qint64 tableBytes = 0; // bytes of per_layer_token_embd.weight (0 = unknown)
    long long tableWidth = 0;
    long long tableRows = 0;
    EngramStatus status = EngramStatus::Unverified;
    QString statusDetail; // English, shown in tooltips/logs
    QString displayName;  // "<quant> – <size>" (+ file name when ambiguous)

    bool selectable() const { return status == EngramStatus::Compatible || status == EngramStatus::Unverified; }
};

struct EngramScan {
    QString modelPath;
    QStringList folders;            // engram folders that were found (canonical)
    QList<EngramCandidate> candidates; // sorted by quant label, then file name
    QStringList notes;              // diagnostics (duplicate folders, unreadable entries)
    bool hasFolder() const { return !folders.isEmpty(); }
};

// Folder that holds the model (the first shard's folder for split models).
QString engramModelFolder(const QString &modelPath);
// True when `path` lies directly in a folder named "engram" (any case): such
// files are never main models, drafters or projectors.
bool isInEngramFolder(const QString &path);

// Quant label from a ggml type id ("Q4_K", "IQ4_NL", ...); empty if unknown.
QString ggmlTypeName(uint32_t type);
// Quant label from a file name ("...-engram-IQ4_NL.gguf_file" -> "IQ4_NL").
QString quantFromFileName(const QString &fileName);

// Reads one candidate (header only) and checks it against the model.
EngramCandidate inspectEngramFile(const QString &path, const QString &modelFolder, const Json &modelMetadata);
// Finds and inspects every candidate beside `modelPath`. `extraFiles` are
// further tables to list (ModelEntry::folderPleShards).
EngramScan scanEngramFiles(const QString &modelPath, const Json &modelMetadata, const QStringList &extraFiles = {});
// The entry's table-only shards, or nothing for a model without such a table.
QStringList engramExtraFiles(const ModelEntry &entry);
// Same file after normalisation (case-insensitive on Windows).
bool sameEngramFile(const QString &a, const QString &b);

// Maps a saved selection onto a scan. No saved file -> None (never an
// automatic pick). A saved file that is gone or whose size changed ->
// Missing (the launch must be corrected explicitly, nothing is substituted).
struct EngramChoice {
    enum Kind { None, Candidate, Missing } kind = None;
    int index = -1;      // into scan.candidates for Candidate
    QString missingName; // file name for Missing
};
EngramChoice resolveEngramChoice(const EngramScan &scan, bool savedNone, const QString &savedRelative,
                                 const QString &savedAbsolute, qint64 savedSize);

// The saved choice applied to an entry. Without one the automatic pairing is
// used; "None" means the model's own table and no --ple.
enum class EngramOutcome { Automatic, None, Selected, Missing };
void selectEngramFile(ModelEntry &entry, const EngramCandidate &candidate);
EngramOutcome applyEngramChoice(ModelEntry &entry, const EngramScan &scan, bool hasSaved, bool savedNone,
                                const QString &savedRelative, const QString &savedAbsolute, qint64 savedSize);

// Human-readable size ("10.73 GiB").
QString formatGiB(qint64 bytes);

// Applies (or with nullptr removes) a selection to the entry: sets
// entry.ple and replaces the read-lazy table size used by the memory planner
// (the selected table overrides the embedded one, it is not added to it).
// Idempotent; the original values are kept in "__ple_base_*__" metadata.
void applyEngramSelection(ModelEntry &entry, const EngramCandidate *candidate);

} // namespace autotuner::gguf
