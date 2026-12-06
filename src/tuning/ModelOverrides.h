#pragma once
// Port of the tuner.py helpers added in upstream 5.7.3:
// model_expert_override_info, align_indexer_top_k, model_indexer_top_k_info,
// normalize_yarn_attn_factor, _format_clean_float, _existing_override_kv_keys,
// model_kv_override_args and memory_breakdown_dict.
//
// They describe and build the two modeled --override-kv entries
//   <arch>.expert_used_count=int:N            (active routed MoE experts)
//   <arch>.attention.indexer.top_k=int:N      (sparse-attention budget)
// plus --yarn-attn-factor and the structured VRAM / RAM breakdown shared by
// the memory bar and the Control API.

#include "core/PyCompat.h"
#include "gguf/ModelEntry.h"
#include "hardware/HardwareTypes.h"
#include "tuning/TunedConfig.h"

#include <QSet>
#include <QString>
#include <QStringList>

#include <optional>

namespace autotuner::tuning {

// model_expert_override_info
struct ExpertOverrideInfo {
    QString arch;
    QString kvKey;
    long long expertCount = 0;
    long long defaultUsed = 0;
    long long min = 0;
    long long max = 0;
    bool overridable = false;
    bool isArray = false;
    QString reason;
    Json toJson() const; // keys and order of the Python dict
};
ExpertOverrideInfo modelExpertOverrideInfo(const Json &metadata);
// For a model entry the expert count falls back to _moe_expert_count.
ExpertOverrideInfo modelExpertOverrideInfo(const gguf::ModelEntry &model);

// align_indexer_top_k: 0 for non-positive input (= keep the model default);
// otherwise the value rounded to a multiple of kpool, at least `minimum`.
long long alignIndexerTopK(long long value, long long kpool = 1, long long minimum = 1,
                           std::optional<long long> maximum = std::nullopt);

// model_indexer_top_k_info
struct IndexerTopKInfo {
    QString arch;
    QString kvKey;
    bool supported = false;
    long long defaultTopK = 0;
    long long kpool = 1;
    bool selectTail = false;
    long long step = 1;
    long long min = 0;
    long long max = 0;
    long long nativeCtx = 0;
    bool isBlockCount = false;
    Json toJson() const;
};
IndexerTopKInfo modelIndexerTopKInfo(const Json &metadata);
inline IndexerTopKInfo modelIndexerTopKInfo(const gguf::ModelEntry &model) { return modelIndexerTopKInfo(model.metadata); }

// normalize_yarn_attn_factor: <= 0, NaN or unparsable -> -1.0 (auto);
// otherwise clamped to 0.1..10.0 and rounded to 4 decimals.
double normalizeYarnAttnFactor(double value);
double normalizeYarnAttnFactor(const Json &value);
// _format_clean_float: "%.4f" without trailing zeros / dot.
QString formatCleanFloat(double value);

// _existing_override_kv_keys: keys already set by --override-kv in any list.
QSet<QString> existingOverrideKvKeys(const QList<const QStringList *> &flagLists);
// model_kv_override_args: ["--override-kv", "<key>=int:<N>", ...]
QStringList modelKvOverrideArgs(const gguf::ModelEntry &model, const TunedConfig &config,
                                const QSet<QString> &existingKeys = {});

// HIP-only qwen4exp scratch for a raised indexer.top_k: 8 B per extra selected
// token, ubatch token and slot, on every GPU (measured 6.43 B on b13030).
inline constexpr double kQwen4expHipIndexerExtraBytesPerGpu = 8.0;
double qwen4expIndexerExtraGb(long long ctx, long long ubatch, long long nParallel, long long indexerTopK,
                              long long indexerTopKDefault, int gpuCount, bool isHip);

// memory_breakdown_dict. `system` may be null (capacities are 0 then).
Json memoryBreakdown(const TunedConfig &cfg, const hardware::SystemInfo *system);

} // namespace autotuner::tuning
