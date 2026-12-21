#pragma once
// Port of tuner._compute_config / compute_config: the auto-tuning engine
// that turns (model, system, profile, options) into a TunedConfig.

#include "gguf/ModelEntry.h"
#include "hardware/HardwareTypes.h"
#include "profiles/ModelProfile.h"
#include "tuning/PerformanceTarget.h"
#include "tuning/Placement.h"
#include "tuning/TunedConfig.h"

#include <QMap>
#include <QString>

#include <optional>

namespace autotuner::tuning {

inline constexpr long long kPromptCacheRamMibDefault = 2048;
inline constexpr double kPromptCacheUnlimitedReserveGb = 2.0;
inline constexpr double kDiffusionGemmaRuntimeVramOverheadGb = 1.5;

// 5.8.2: what the selected llama-server offers for streaming a huge MoE model from the GGUF.
struct MoeStreamingRuntime {
    bool deviceCache = false;       // --moe-cache-mib
    std::optional<int> buildNumber; // pipelined Direct I/O needs b13022+ (PR #33698)
    // Storage behind the GGUF; unset = probed when the plan needs it (tests inject it).
    std::optional<hardware::StorageInfo> storage;
};
inline constexpr int kMoeDirectIoMinBuild = 13022;
inline constexpr double kMoeDirectIoRamFactor = 1.2; // llama.cpp: host experts > 1.2x free RAM
inline constexpr long long kMoeStreamingAutoCtx = 131072;

struct ComputeArgs {
    gguf::ModelEntry model;
    hardware::SystemInfo system;
    profiles::ModelProfile profile;
    std::optional<gguf::ModelEntry> draftModel;
    std::optional<long long> userCtx;
    std::optional<double> ramSafetyGb;
    std::optional<double> vramSafetyGb;
    bool forceMlock = false;
    std::optional<PerformanceTarget> perfTarget;
    QString mode = QStringLiteral("chat");
    // Expert-mode overrides
    bool turboKv = false;
    QString forceCacheK;
    QString forceCacheV;
    std::optional<bool> forceFlashAttn;
    std::optional<long long> forceNgl;
    std::optional<long long> forceNCpuMoe;
    std::optional<long long> forceNParallel;
    // 5.8.0: unified-KV preference for --parallel > 1 ("auto" | "on" | "off").
    QString kvUnified = QStringLiteral("auto");
    std::optional<long long> forceDraftNMax;
    std::optional<bool> forceRopeScale;
    // 5.7.3: --override-kv <arch>.expert_used_count / attention.indexer.top_k
    // and --yarn-attn-factor (<= 0 = auto).
    std::optional<long long> forceExpertUsedCount;
    std::optional<long long> forceIndexerTopK;
    std::optional<double> forceYarnAttnFactor;
    // name -> priority (insertion ordered like the Python dict)
    QList<std::pair<QString, long long>> gpuPriorities;
    QString forceGpu;
    // Unset: no streaming plan (unknown binary, or the user sizes the MoE cache).
    std::optional<MoeStreamingRuntime> moeRuntime;
    // Build number of the llama-server that will run the model (5.8.8, tuner.py _qwen_build).
    // Unset: recurrent state is budgeted with a snapshot per draft token, like Python without
    // runtime caps. See recurrentReplayRuntimeBuild().
    std::optional<int> runtimeBuild;
    bool noMmprojOffload = false;
    long long promptCacheRamMib = kPromptCacheRamMibDefault;
    // Sizes of sidecar files. Python stat()s the mmproj; tests inject it.
    std::optional<double> mmprojSizeGbOverride;
    // noncausal_vision_token_budget(model.mmproj); default reads the mmproj.
    std::optional<long long> visionTokenBudgetOverride;
    // platform.system() == "Windows" / IsUserAnAdmin() or uid 0.
    std::optional<bool> isWindowsOverride;
    std::optional<bool> isAdminOverride;
    // _memlock_limit_gb(); nullopt = unlimited/not applicable.
    std::optional<std::optional<double>> memlockLimitGbOverride;
};

// noncausal_vision_token_budget
long long noncausalVisionTokenBudget(const std::optional<QString> &mmprojPath);
inline constexpr long long kGemma4ImageMaxTokens = 1120;

// _compute_config (throws PlacementMemoryError where Python raises MemoryError)
TunedConfig computeConfigCore(const ComputeArgs &args);

// compute_config: adaptive-memory plan or core + _finalize_runtime_buffers
// with the multi-GPU context back-off. Throws like the core.
TunedConfig computeConfig(const ComputeArgs &args);
// Probes `binary` for the streaming plan; nullopt (without starting it) when the model is not a
// MoE that exceeds the free RAM on a GPU system.
std::optional<MoeStreamingRuntime> probeMoeStreamingRuntime(const QString &binary, const gguf::ModelEntry &model,
                                                            const hardware::SystemInfo &system);
// rs_replay (one committed recurrent state per slot instead of one per draft token):
// b12977+ for the GDN/KDA families, b13518+ for nemochonk (PR #35206, upstream 5.8.4).
bool recurrentStateReplay(const QString &arch, std::optional<int> build);
// The build of `binary` when the model's recurrent-state budget depends on it, otherwise nullopt
// without starting the binary. Reads the probe cache (warmed in the background by the GUI).
std::optional<int> recurrentReplayRuntimeBuild(const QString &binary, const gguf::ModelEntry &model);
// detect_execution_backend: cpu, vulkan, cuda, hip, metal, sycl or unknown.
QString executionBackend(const hardware::SystemInfo &system, long long ngl);

// Scheduler compute buffers (tuner.py, measured on b11371)
inline constexpr double kComputeMaskCopiesVram[2] = {2.0, 10.0};
inline constexpr double kComputeMaskCopiesRam[2] = {1.1, 4.3};
inline constexpr long long kComputeActivationBytes = 46;
inline constexpr long long kComputeDefaultEmbd = 4096;
inline constexpr double kHostRuntimeBaseGb = 0.4;
inline constexpr double kSplitComputeReserveGbPerGpu = 3.0;
inline constexpr long long kMinSplitUbatch = 256;

// compute_buffer_estimate_gb -> (VRAM, host RAM) GiB
std::pair<double, double> computeBufferEstimateGb(long long ctx, long long ubatch, bool splitDevices, bool gpu = true,
                                                  long long nEmbd = kComputeDefaultEmbd);
// _split_device_count
int splitDeviceCount(const TunedConfig &config);
// _finalize_runtime_buffers (in place); returns the remaining overflow GiB.
// visionTokenBudget: noncausal_vision_token_budget(model.mmproj) override.
double finalizeRuntimeBuffers(TunedConfig &config, const gguf::ModelEntry &model, const hardware::SystemInfo &system,
                              std::optional<long long> visionTokenBudget = std::nullopt);

// adaptive_memory.py
namespace adaptive {
bool eligible(const gguf::ModelEntry &model, const hardware::SystemInfo &system);
bool fits(const TunedConfig &cfg, const hardware::SystemInfo &system, const PerformanceTarget &target,
          std::optional<double> ramSafety = std::nullopt, std::optional<double> vramSafety = std::nullopt);
TunedConfig plan(const ComputeArgs &arguments); // throws PlacementMemoryError
} // namespace adaptive

} // namespace autotuner::tuning
