#pragma once
// Port of tuner.py's per-binary command adaptation and small model helpers:
// _memlock_limit_gb, _normalize_legacy_load_flags, _adapt_load_mode_for_binary,
// _adapt_lazy_mode_for_binary, _adapt_spec_types_for_binary,
// _adapt_nextn_regression_for_binary, prepare_command_for_binary,
// gemma_draft_needs_ik_fork, match_gpu_by_token, extract_params_billion,
// kv_per_token_mb_f16.

#include "hardware/HardwareTypes.h"
#include "tuning/Preflight.h"

#include <QSet>
#include <QStringList>

#include <optional>
#include <stdexcept>
#include <utility>

namespace autotuner::tuning {

using CommandChanges = std::pair<QStringList, QStringList>; // (command, change notes)

struct LoadFlagError : std::invalid_argument { // Python ValueError
    using std::invalid_argument::invalid_argument;
};

inline constexpr int kQwen35VisionDflash2BrokenSince = 10896;
inline constexpr int kQwen35VisionDflash2FixedSince = 11319;

std::optional<double> memlockLimitGb();
CommandChanges normalizeLegacyLoadFlags(const QStringList &args); // throws LoadFlagError
CommandChanges adaptLoadModeForBinary(const QStringList &cmd, const RuntimeProbe &probe = RuntimeProbe::native());
CommandChanges adaptLazyModeForBinary(const QStringList &cmd, const QSet<QString> &supportedFlags);
CommandChanges adaptSpecTypesForBinary(const QStringList &cmd, const RuntimeProbe &probe = RuntimeProbe::native());
CommandChanges adaptNextnRegressionForBinary(const QStringList &cmd, const RuntimeProbe &probe = RuntimeProbe::native());
CommandChanges prepareCommandForBinary(const QStringList &cmd, const RuntimeProbe &probe = RuntimeProbe::native());
bool gemmaDraftNeedsIkFork(const QString &modelName, bool useDraft, const QString &resolvedBinary,
                           const RuntimeProbe &probe = RuntimeProbe::native());

// Index into `gpus`, or nullopt (auto).
std::optional<int> matchGpuByToken(const QString &token, const QList<hardware::GpuInfo> &gpus);
double extractParamsBillion(const QString &name);
double kvPerTokenMbF16(double paramsBillion);

} // namespace autotuner::tuning
