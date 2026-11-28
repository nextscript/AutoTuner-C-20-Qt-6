#pragma once
// Module-level benchmark planning helpers of qt_launcher.py:
// _runtime_identity, _PerformanceRuntimeOption, _benchmark_backend_key,
// _benchmark_environment_fingerprint, _benchmark_limits_for_workload and
// MainWindow._benchmark_snapshot (measured winner -> Expert snapshot).

#include "hardware/HardwareTypes.h"
#include "tuning/Benchmark.h"
#include "tuning/TunedConfig.h"

#include <QString>

#include <optional>

namespace autotuner::gui {

// _runtime_identity: normcase(resolve(which(value) or value))
QString runtimeIdentity(const QString &value);

struct PerformanceRuntimeOption {
    QString displayName;
    QString binary;
    std::optional<QString> root;
    QString backendHint;
    bool active = false;
};

// _benchmark_backend_key
QString benchmarkBackendKey(const QString &runtimeBinary, const hardware::SystemInfo &system,
                            const QString &buildName = {});
// _benchmark_environment_fingerprint
Json benchmarkEnvironmentFingerprint(const QString &runtimeBinary, std::optional<int> runtimeBuild,
                                     const hardware::SystemInfo &system, const tuning::TunedConfig &baseline);
// Python dict equality (key order irrelevant, 1 == 1.0).
bool jsonEqualUnordered(const Json &a, const Json &b);
// _benchmark_limits_for_workload
tuning::bench::BenchmarkLimits benchmarkLimitsForWorkload(const QString &benchmarkType, double promptContextFraction);
// MainWindow._benchmark_snapshot; savedAt empty = now (local, seconds).
// Throws std::invalid_argument where Python's float()/int() would raise.
Json benchmarkSnapshot(const tuning::TunedConfig &cfg, bool validatedExactContext = false, const QString &savedAt = {});

} // namespace autotuner::gui
