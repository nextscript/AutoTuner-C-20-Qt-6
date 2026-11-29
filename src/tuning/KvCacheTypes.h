#pragma once
// Runtime-aware KV cache types (native-only). The canonical storage stays
// TunedConfig::cacheK / cacheV and the command keeps using -ctk / -ctv; this
// module only decides which types the selected llama.cpp binary and backend
// can take, and swaps an unusable saved type for a safe one before launch.
//
// Experimental 2-bit types (Q2_0, and Q2_1 drafted upstream as Q2_0M,
// llama.cpp PR #33243)
// are always selectable; Auto never selects them. At launch they fall back
// only when the selected build's --cache-type-k/-v "allowed values" do not
// list them; on backends other than CPU/Vulkan (the ones upstream implements)
// the choice is kept and a warning is logged.

#include "llama/LlamaRuntime.h"
#include "tuning/TunedConfig.h"

#include <QString>
#include <QStringList>

namespace autotuner::tuning {

// "q2_0", "q2_1", "q2_0m" (lower-case comparison).
bool isExperimentalKvType(const QString &type);
// Backends (lower-case, as in SystemInfo::runtimeBackends) an experimental
// type is implemented for upstream. Empty backend list = CPU-only system.
bool experimentalKvTypeBackendsOk(const QStringList &runtimeBackends);

// Whether `type` can be passed for K (key=true) or V to this binary: true
// when the help lists it or the capabilities are unknown.
bool kvTypeUsable(const QString &type, bool key, const llama::KvCacheCapabilities &caps,
                  const QStringList &runtimeBackends);

// Selector entries, always led by the 2-bit types: q2_0, then q2_1 (or
// q2_0m when the build lists only the draft spelling), then `base`.
QStringList availableKvTypes(const QStringList &base, const llama::KvCacheCapabilities &caps,
                             const QStringList &runtimeBackends, bool key);

// Launch-time revalidation of cacheK / cacheV. A type the build does not
// list falls back along q4_0 -> iq4_nl -> q8_0 -> f16 (first usable); the KV
// estimates are rescaled and each change is recorded in memoryAdjustments.
// Returns those changes plus a backend warning for experimental types.
QStringList resolveKvCacheTypesForLaunch(TunedConfig &config, const llama::KvCacheCapabilities &caps,
                                         const QStringList &runtimeBackends);

} // namespace autotuner::tuning
