#pragma once
// Port of scanner.scan_models and the mmproj / draft pairing helpers.

#include "gguf/ModelEntry.h"

#include <QHash>
#include <QList>
#include <QMap>
#include <QSet>
#include <QString>

#include <atomic>
#include <functional>
#include <optional>

namespace autotuner::gguf {

struct ScanOptions {
    bool readMetadata = true;
    // Optional cooperative cancellation (checked between files).
    const std::atomic_bool *cancel = nullptr;
};

QList<ModelEntry> scanModels(const QString &root, const ScanOptions &options = {});
QMap<QString, QList<ModelEntry>> groupEntries(const QList<ModelEntry> &entries);

// Filename helpers (exposed for tests and the GUI).
namespace naming {
QString stripQuant(const QString &filename);
QString canonicalSep(const QString &s);
QString normalizeModel(const QString &filename);
bool isMmprojFilename(const QString &name);
QString normalizeMmproj(const QString &filename);
int mmprojPrecisionScore(const QString &name);
// Generic precision-only projectors (mmproj-F32.gguf) pair through their GGUF general.name
// (read through the metadata cache) against the model filename and modelMetadata's general.name.
int genericMmprojOverlap(const QString &modelPath, const QString &mmprojPath, const Json *modelMetadata = nullptr);
QStringList findMmprojCandidates(const QString &modelPath, const QStringList &candidates,
                                 const Json *modelMetadata = nullptr);
std::optional<QString> findMmproj(const QString &modelPath, const QStringList &candidates,
                                  const Json *modelMetadata = nullptr);
QString stripQuantKeepVariant(const QString &filename);
QString draftMatchBase(const QString &filename);
QSet<QString> sizeLabels(const QString &text);
bool sizeLabelsConflict(const QString &modelName, const QString &draftName);
bool isDraftFilename(const QString &name, std::optional<qint64> sizeBytes = std::nullopt);
std::optional<QString> findDraft(const QString &modelPath, const QStringList &candidates);
bool isMmprojCompatible(const QString &modelPath, const QString &mmprojPath, const Json *modelMetadata = nullptr);
bool isDraftCompatible(const QString &modelPath, const QString &draftPath, const Json *draftMetadata = nullptr);
// "-NNNNN-of-NNNNN.gguf" -> (base, part, total)
struct SplitKey {
    QString base;
    int part = 0;
    int total = 0;
};
std::optional<SplitKey> splitGgufKey(const QString &filename);
// 5.7.6: external PLE / n-gram table shards (_is_ple_shard_filename,
// _ple_shard_base_stem, _find_ple_candidates).
bool isPleShardFilename(const QString &filename);
QString pleShardBaseStem(const QString &filename);
QStringList findPleCandidates(const QString &modelPath, const Json &modelMd, const QStringList &candidates,
                              const QHash<QString, Json> &metadataByPath);
} // namespace naming

} // namespace autotuner::gguf
