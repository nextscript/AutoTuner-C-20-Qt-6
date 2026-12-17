#pragma once
// Port of tuner.py's placement helpers: _decide_offload, _decide_moe_offload,
// _gpu_usable_cap_gb, _visibility_env_for_gpus, _split_layers_by_bytes,
// _turbo_quant_for, _auto_kv_requires_f16, _pick_kv_quant,
// _kv_headroom_reserve, _usable_kv_budget_after_headroom,
// _mlock_unsafe_with_gpu, veto_unsafe_mlock, plus Python's round().

#include "gguf/ModelEntry.h"
#include "hardware/HardwareTypes.h"
#include "tuning/Preflight.h"
#include "tuning/TunedConfig.h"

#include <QList>
#include <QString>

#include <optional>
#include <stdexcept>
#include <utility>

namespace autotuner::tuning {

inline constexpr double kFullOffHeadroomGb = 0.5;
inline constexpr long long kMoeMinWorkingCtx = 8192;
inline const QString kDefaultKvCacheType = QStringLiteral("q8_0");
inline const QString kKvCapacityFallbackType = QStringLiteral("q4_0");

struct PlacementMemoryError : std::runtime_error { // Python MemoryError
    using std::runtime_error::runtime_error;
};

// Python round(x, ndigits) (correctly rounded, ties to even on the exact value).
double pyRound(double x, int ndigits);
// Python f"{x:.{n}f}" (same exact rounding).
QString pyFixed(double x, int ndigits);

struct OffloadDecision {
    long long ngl;
    double modelVramGb;
    double modelRamGb;
    bool fullOffload;
};

OffloadDecision decideOffload(double modelSizeGb, double freeVramGb, long long nLayers, bool hasGpu,
                              double vramHeadroomGb = 0.25, double kvReserveGb = 0.0,
                              std::optional<double> freeRamGb = std::nullopt);

struct MoeOffloadDecision {
    long long ngl;
    std::optional<long long> nCpuMoe;
    double modelVramGb;
    double modelRamGb;
    bool fullOffload;
};

struct MoeOffloadInput {
    double modelSizeGb = 0;
    double freeVramGb = 0;
    double freeRamGb = 0;
    long long nLayers = 0;
    long long expertCount = 0;
    double paramsBillion = 0;
    long long targetCtx = 0;
    double baseKvPerTokenMb = 0.0;
    double ramSafetyGb = 1.25;
    double moeVramSafetyGb = 0.25;
    long long moePlacementCtxTarget = 65536;
    double batchVramReserveGb = 0.0;
    long long nParallel = 1;
    bool ropeScaling = false;
    std::optional<double> kvQuantScale;
    bool kvToRam = false;
    std::optional<QList<double>> expertLayerGb;
    double fixedCpuGb = 0.0;
};

MoeOffloadDecision decideMoeOffload(const MoeOffloadInput &in); // throws PlacementMemoryError

double gpuUsableCapGb(const hardware::GpuInfo &gpu, bool isPrimary);
// (env, remaps)
std::pair<QList<std::pair<QString, QString>>, bool> visibilityEnvForGpus(const QList<hardware::GpuInfo> &gpus,
                                                                       const QList<int> &indices);
QList<long long> splitLayersByBytes(const QList<double> &layerBytes, const QList<double> &caps);
QString turboQuantFor(const QString &label);
QString autoKvRequiresF16(const gguf::ModelEntry &model, bool flashAttn);

struct KvQuantPickInput {
    QString profileRecommended;
    long long targetCtx = 0;
    double baseKvPerTokenMb = 0;
    double kvBudgetGb = 0;
    long long modelMaxCtx = 0;
    bool turbo = false;
    bool asymmetric = true;
    std::optional<double> baseKPerTokenMb;
    std::optional<double> baseVPerTokenMb;
    QString forceCacheK;
    QString forceCacheV;
};
std::pair<QString, QString> pickKvQuant(const KvQuantPickInput &in);

std::pair<double, double> kvHeadroomReserve(long long targetCtx, long long nParallel, bool ropeScaling);
double usableKvBudgetAfterHeadroom(double rawBudgetGb, long long targetCtx, long long nParallel, bool ropeScaling);
// 5.8.1 _solve_max_fit_ctx_with_headroom: the largest context c with
// c * perTokMb / 1024 <= usable(c) * 0.995. The reserve grows with c, so evaluating it at an
// unreachable pin would shrink the result; the fixed point keeps it monotonic.
long long solveMaxFitCtxWithHeadroom(double rawBudgetGb, double perTokMb, long long nParallel, bool ropeScaling,
                                     bool applyHeadroom = true);

bool mlockUnsafeWithGpu(const hardware::SystemInfo &system, bool forceMlock, const QString &binary,
                        const RuntimeProbe &probe = RuntimeProbe::native());
bool vetoUnsafeMlock(TunedConfig &config, const hardware::SystemInfo &system, bool forceMlock = false,
                     const QString &binary = {}, const RuntimeProbe &probe = RuntimeProbe::native());

} // namespace autotuner::tuning
