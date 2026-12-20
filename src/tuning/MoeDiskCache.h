#pragma once
// MoE expert caches (native-only): one plan for both llama.cpp tiers
//
//   GGUF on storage -> host cache in RAM -> device cache in VRAM -> GPU
//   (--moe-cache-host-mib, PR #33248)     (--moe-cache-mib)
//
// The plan is additive: it never changes ngl, n_cpu_moe, tensor overrides or
// the load mode, and it runs after the KV cache is sized (KV precision
// changes the VRAM/RAM left for the caches). The device tier comes first; the
// disk-backed host tier is a capacity mechanism, used only when the experts
// that stay on the host put real pressure on RAM, the GGUF sits on local
// solid-state storage, and safe RAM is left. No benchmark, no cache files:
// the GGUF itself is the backing store.
//
// Capabilities come from the selected binary's --help, never from a build
// number. The plan is recalculated right before every launch.

#include "gguf/ModelEntry.h"
#include "hardware/HardwareTypes.h"
#include "llama/LlamaRuntime.h"
#include "tuning/TunedConfig.h"

#include <QSet>
#include <QString>
#include <QStringList>

#include <functional>
#include <optional>

namespace autotuner::tuning {

enum class MoeCacheMode { Auto, Manual, Off, Native };

MoeCacheMode moeCacheModeFromString(const QString &mode); // unknown -> Auto
QString moeCacheModeName(MoeCacheMode mode);              // "auto" | "manual" | "off" | "native"

inline constexpr long long kMoeCacheAlignMib = 256;
inline constexpr long long kMinMoeHostCacheMib = 512;
inline constexpr long long kMinMoeDeviceCacheMib = 512;
inline constexpr long long kMaxMoeCacheMib = 1LL << 20; // sanity bound for typed values (1 TiB)
inline constexpr double kMoeHostCacheHardCapGb = 16.0;   // automatic host tier never exceeds this
inline constexpr double kMoeHostCacheRamShare = 0.25;    // ... nor this share of total RAM
inline constexpr double kMoeRamPressureShare = 0.85;     // host residency "approaches" safe free RAM

// OS headroom that no cache may take: max(4 GiB, 10 % of RAM).
double moeHostReserveGb(const hardware::SystemInfo &system);
// VRAM headroom on top of the placement plan: max(1 GiB, 10 % of VRAM).
double moeDeviceReserveGb(const hardware::SystemInfo &system);
// RAM llama.cpp needs besides the (file-backed) expert weights; the same
// fields the configuration preview sums, without estimated_model_ram_gb.
double moeRuntimeRamNeedGb(const TunedConfig &config);
// VRAM the placement plan already uses (the launch footprint).
double moeVramNeedGb(const TunedConfig &config);

// Safe budgets (aligned down to 256 MiB, 0 when nothing is safe).
long long safeMoeHostBudgetMib(const hardware::SystemInfo &system, const TunedConfig &config);
long long safeMoeDeviceBudgetMib(const hardware::SystemInfo &system, const TunedConfig &config);
// Automatic sizes: the budget, capped (host: 16 GiB / 25 % of RAM; device:
// the experts kept on the host), 0 below the 512 MiB minimum.
long long calculateMoeHostCacheMib(const hardware::SystemInfo &system, const TunedConfig &config);
long long calculateMoeDeviceCacheMib(const hardware::SystemInfo &system, const TunedConfig &config);

// MoE model with experts that stay in host memory on a GPU (not unified)
// system: the case the device cache exists for.
bool moeExpertsOnHost(const TunedConfig &config);
// Experts on the host AND their RAM residency approaches safe free RAM.
bool memoryPressureJustifiesDiskMoe(const hardware::SystemInfo &system, const TunedConfig &config);
// NVMe, SATA SSD and unknown local storage qualify; HDD, network and
// removable media do not. `why` receives the refusal.
bool storageEligibleForDiskMoe(const hardware::StorageInfo &storage, QString *why = nullptr);

struct MoeCachePlan {
    MoeCacheMode mode = MoeCacheMode::Auto;
    bool enabled = false; // at least one tier is used
    long long deviceCacheMib = 0;
    long long hostCacheMib = 0;
    bool deviceSupported = false;
    bool hostSupported = false;
    bool diskBacked = false; // host tier active
    QString storageType;
    QString reason;
    QStringList adjustments; // Manual values that were reduced/refused
    QStringList log;         // "[MoE Cache] ..." diagnostics
};

// Joint plan for both tiers. `storage` is only consulted for the host tier.
MoeCachePlan calculateMoeCachePlan(MoeCacheMode mode, const hardware::SystemInfo &system, const TunedConfig &config,
                                   const hardware::StorageInfo &storage, const llama::MoeCacheCapabilities &caps);
void applyMoeCachePlan(TunedConfig &config, const MoeCachePlan &plan);

// Host-tier decision as one record (probes the binary and the storage).
struct MoeDiskCacheDecision {
    bool supported = false;
    bool enabled = false;
    long long hostCacheMib = 0;
    QString storageType;
    QString reason;
};
MoeDiskCacheDecision decideMoeDiskCache(const QString &llamaBinary, const QString &modelPath,
                                        const hardware::SystemInfo &system, const TunedConfig &config);

// What the launch-time revalidation reads from the host (injectable).
struct MoeCacheEnvironment {
    std::function<std::optional<QSet<QString>>(const QString &binary)> supportedFlags;
    std::function<hardware::StorageInfo(const QString &path)> storage;
    std::function<std::optional<double>()> freeRamGb; // fresh reading; nullopt = keep system.freeRamGb
    std::function<std::optional<int>(const QString &binary)> buildNumber; // llama.cpp bNNNN; optional
    static MoeCacheEnvironment native();
};

// llama.cpp b13022+ (PR #33698) uploads an mmap'd MoE device cache through
// pipelined Direct I/O once the mmap'd host experts exceed 1.2x the free RAM.
// The log note for that case, nullopt when it does not apply.
std::optional<QString> moeDirectIoNote(const TunedConfig &config, double freeRamGb, std::optional<int> buildNumber);

// llama.cpp b13042+ (PR #33612) page-locks the mmap'd host experts in place on
// Windows CUDA (not HIP/Linux) under -lm auto when a MoE device cache is used,
// up to half of the total RAM minus 4 GiB. The log note, nullopt otherwise.
std::optional<QString> moeHostPinNote(const TunedConfig &config, const hardware::SystemInfo &system,
                                      std::optional<int> buildNumber);

// Free RAM the resident PLE table must leave after everything else (upstream
// _PLE_RESIDENT_RAM_CUSHION_GB) and the first build it was verified on.
inline constexpr double kPleResidentRamCushionGb = 2.0;
// 5.8.1 _PLE_RESIDENT_TIGHT_VRAM_RAM_CUSHION_GB: cushion when a raised context left RAM/VRAM tight.
inline constexpr double kPleResidentTightRamCushionGb = 6.0;
inline constexpr int kPleResidentMinBuild = 12977;

// Resident PLE table (upstream 5.7.5, measured on Qwen4-35B-A3B / b13011 CUDA:
// about +10 % prompt and +12 % decode speed, +74 % on the first request, for
// about 10 GiB more resident RAM). When the model has a read-lazy PLE table,
// the build is b12977+, the backend is not ROCm/HIP, the load mode is auto, no
// mlock / unified memory / disk-backed expert cache is in use and all host
// weights plus the table, caches, runtime memory and the reserve of
// max(4 GiB, 10 %) fit into the free RAM with 2 GiB to spare, the plan is
// changed to --lazy-mode off --load-mode none -ot per_layer_token_embd=CPU.
// Returns the log note, nullopt when the table stays mapped on demand.
std::optional<QString> planResidentPle(TunedConfig &config, const hardware::SystemInfo &system,
                                       std::optional<int> buildNumber);

// Re-read free RAM, re-check storage and flags, re-plan both tiers and store
// the result in `config` right before the command is built. Returns the log
// lines (diagnostics, warnings, adjustments). Never throws. Native mode plans
// nothing: llama.cpp does, and buildCommand() refuses a build that cannot.
QStringList resolveMoeCacheForLaunch(TunedConfig &config, const hardware::SystemInfo &system, const QString &modelPath,
                                     const QString &binary, const MoeCacheEnvironment &env = MoeCacheEnvironment::native());

// qwen4exp (Qwen4 / Qwen3.8-Flash-Next) with a device MoE cache available:
// keep ALL routed experts on the host (like -cmoe) and hand the VRAM of the
// GPU-resident expert layers to --moe-cache-mib instead. Measured on b13011
// CUDA (RTX 5060 Ti 16 GB, Qwen4-35B-A3B IQ4_XS, 252k ctx): -cmoe + 6 GiB
// cache 240-313 t/s prompt / 30-34 t/s decode versus --n-cpu-moe 26 without
// cache 48-234 / 10-27 t/s. Only in Auto cache mode, only when the user did
// not pin n-cpu-moe, and only with exact per-layer expert sizes. Call it
// right before resolveMoeCacheForLaunch. `flags` overrides the binary probe
// (tests). Returns log lines.
// Native-only: moves the per-layer expert bytes between the model VRAM and RAM
// estimates when nCpuMoe differs from the value they were computed for.
bool syncExpertEstimates(TunedConfig &config, const gguf::ModelEntry &model);

QStringList consolidateExpertsForDeviceCache(TunedConfig &config, const hardware::SystemInfo &system,
                                             const gguf::ModelEntry &model,
                                             const QString &binary,
                                             const std::optional<QSet<QString>> &flags = std::nullopt);

} // namespace autotuner::tuning
