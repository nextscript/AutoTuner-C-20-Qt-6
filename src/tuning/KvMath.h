#pragma once
// Port of tuner.py's KV / recurrent-state / MoE sizing helpers:
// _kv_per_token_for_interleaved_attention, _kv_per_token_total_mb_from_metadata,
// _metadata_is_mla, kv_per_token_parts_mb_from_metadata,
// kv_per_token_mb_from_metadata, recurrent_state_gb_from_metadata,
// _resolve_kv_per_token_mb, _resolve_kv_per_token_parts_mb, kv_quant_factor,
// _moe_expert_count, _is_dense_qwen4exp.

#include "gguf/ModelEntry.h"

#include <QRegularExpression>
#include <QSet>
#include <QStringList>

#include <utility>

namespace autotuner::tuning {

double kvPerTokenForInterleavedAttention(const Json &md, const QString &arch, Json nKvHeadsPerLayer);
double kvPerTokenTotalMbFromMetadata(const Json &md);
bool metadataIsMla(const Json &md, const QString &arch);
// _metadata_is_k_only_kv (5.8.2): llama.cpp allocates only a K cache tensor (MLA, deepseek41 CSA2/HCA).
bool metadataIsKOnlyKv(const Json &md, const QString &arch);
std::pair<double, double> kvPerTokenPartsMbFromMetadata(const Json &md);
double kvPerTokenMbFromMetadata(const Json &md);
// _embedded_mtp_kv_parts_mb (5.7.2): f16 (K, V) MB/token of the embedded nextn layer(s).
std::pair<double, double> embeddedMtpKvPartsMb(const gguf::ModelEntry &model, double baseKMb, double baseVMb);
// swa_kv_cache_gb_from_metadata (5.7.2): fixed sliding-window KV in GiB.
double swaKvCacheGbFromMetadata(const Json &md, const QString &cacheK = QStringLiteral("f16"),
                                const QString &cacheV = QStringLiteral("f16"), long long nParallel = 1,
                                long long ubatch = 512);
double recurrentStateGbFromMetadata(const Json &md, long long nParallel = 1, long long snapshotCount = 0,
                                    bool rsReplay = false);
double resolveKvPerTokenMb(const gguf::ModelEntry &model, double paramsBillion);
std::pair<double, double> resolveKvPerTokenPartsMb(const gguf::ModelEntry &model, double paramsBillion);
double kvQuantFactor(const QString &quant);
long long moeExpertCount(const gguf::ModelEntry &model);
// _is_dense_qwen4exp: qwen4exp metadata declaring a dense FFN (n_expert == 0, Qwen4ForCausalLM).
bool isDenseQwen4exp(const Json &md);
// Tables shared with diagnostics.py: _KV_HEAD_COUNT_SUFFIXES, _MOE_ALT_KEY_SUFFIXES,
// _KNOWN_MOE_ARCHS, _MOE_FILENAME_RE.
const QStringList &kvHeadCountSuffixes();
const QStringList &moeAltKeySuffixes();
const QSet<QString> &knownMoeArchs();
const QRegularExpression &moeFilenameRegex();

} // namespace autotuner::tuning
