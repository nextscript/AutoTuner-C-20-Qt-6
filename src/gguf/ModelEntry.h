#pragma once
// Port of scanner.ModelEntry.

#include "core/PyCompat.h"

#include <QList>
#include <QString>
#include <QStringList>

#include <map>
#include <optional>

namespace autotuner::gguf {

// One configured LoRA adapter (scanner.LoraAdapterSpec, 5.7.9).
struct LoraAdapterSpec {
    QString path;
    double scale = 1.0;
    bool enabled = true; // false: loaded, but at scale 0.0
    double effectiveScale() const { return enabled ? scale : 0.0; }
    bool isActive() const { return enabled && (scale > 1e-9 || scale < -1e-9); }
    Json toJson() const; // to_dict
};

struct ModelEntry {
    QString path;   // shard 1 for split GGUFs
    QString name;   // display name (file stem / split base)
    QString group;  // parent folder relative to scan root, "." for the root
    qint64 sizeBytes = 0;
    std::optional<QString> mmproj;
    QStringList mmprojCandidates;
    std::optional<QString> draft;
    // Native-only: external per-layer embedding file passed as --ple (see
    // EngramScanner.h). Serialised only when set.
    std::optional<QString> ple;
    // 5.7.6 (scanner ple_shard / ple_candidates): an external PLE / n-gram
    // table shard (e.g. Qwen4-35B-A3B-ngram-Q8_0.gguf) paired automatically
    // when the model's own shards lack per_layer_token_embd.weight. Its size
    // is part of sizeBytes and of the read-lazy table. An Engram selection
    // (`ple`) replaces it. Serialised only when set.
    std::optional<QString> pleShard;
    // 5.7.8: every compatible shard, best first, also those that would only
    // override an embedded table; folderPleShards are all shards in reach.
    QStringList pleCandidates;
    QStringList folderPleShards;
    // Size and lazy-table bytes without an external shard (applyPleShardSelection).
    std::optional<qint64> baseSizeBytes;
    std::optional<qint64> baseReadLazyBytes;
    // 5.7.9: configured adapters (--lora), compatible ones found on disk (best
    // first) and all adapters in reach.
    QList<LoraAdapterSpec> loraAdapters;
    bool loraInitWithoutApply = false;
    QStringList loraCandidates;
    QStringList folderLoras;
    QStringList folderMmprojs;
    QStringList folderDrafts;
    Json metadata = Json::object();
    QStringList partPaths;

    double sizeGb() const;
    qint64 readLazySizeBytes() const;
    double readLazySizeGb() const;
    double placementSizeGb() const;
    bool isSplit() const { return partPaths.size() > 1; }
    int partCount() const { return partPaths.isEmpty() ? 1 : int(partPaths.size()); }
    bool hasVision() const { return mmproj.has_value(); }
    bool hasDraft() const { return draft.has_value(); }
    // File passed as --ple: the Engram selection, else the paired shard.
    std::optional<QString> launchPle() const { return ple ? ple : pleShard; }
    long long nLayers() const;
    long long nativeContext() const;
    QString architecture() const;
    bool supportsRopeScale() const;
    bool isHybrid() const;
    bool isDiffusion() const;
    long long nAttentionLayers() const;
    bool supportsThinking() const;
    bool supportsToolUse() const;
    std::map<std::string, double> recommendedSampling() const;
    bool hasEmbeddedMtp() const;
    bool isStandaloneDrafter() const;
    bool isDflash2Drafter() const;
    bool isLilicorrDrafter() const;
    std::optional<QString> drafterSpecType() const;
    bool hasSpeculativeDraft() const { return draft.has_value() || hasEmbeddedMtp(); }

    // Stable JSON representation used by the CLI and the parity tests.
    Json toJson(const QString &relativeTo = {}) const;
};

} // namespace autotuner::gguf
