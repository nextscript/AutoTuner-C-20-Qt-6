#pragma once
// Port of tuner.TunedConfig (field order and defaults identical, so toJson()
// equals dataclasses.asdict() of the Python object). The native-only MoE cache
// fields at the end are written only when they differ from their defaults, so
// the parity output is unchanged and older JSON loads without them. The same
// holds for the upstream 5.7.3 override fields (expert_used_count ...).

#include "core/PyCompat.h"

#include <QMap>
#include <QString>
#include <QStringList>

#include <optional>

namespace autotuner::tuning {

struct TunedConfig {
    long long ctx = 0;
    long long ngl = 0;
    long long threads = 0;
    long long batchThreads = 0;
    long long batch = 0;
    long long ubatch = 0;
    QString cacheK;
    QString cacheV;
    bool flashAttn = false;
    Json sampling = Json::object();
    bool adaptiveMemory = false;
    bool memoryDisableVision = false;
    bool memoryDisableDraft = false;
    QStringList memoryAdjustments;
    QString loadMode = QStringLiteral("auto");
    bool mlock = false;
    bool noMmap = false;
    std::optional<QString> numa;
    std::optional<QString> tensorSplit;
    std::optional<long long> mainGpu;
    // Explicit --device list (5.7.2): Windows ROCm ignores HIP_VISIBLE_DEVICES order.
    std::optional<QString> deviceOrder;
    std::optional<QString> mmprojDevice;
    std::optional<QString> draftDevice;
    std::optional<long long> nCpuMoe;
    // Native-only, not serialised (JSON parity with Python): n-cpu-moe was
    // pinned by the user (Expert value or override), so launch-time placement
    // rewrites must keep it. Set again by computeConfig / applyExpertValues.
    bool nCpuMoeForced = false;
    bool nCpuMoeSaved = false; // forced only by the stored Expert values, often an old automatic value; not stored
    // Native-only, not serialised: the n-cpu-moe value the model VRAM/RAM
    // estimates below were computed for (-1 = unknown). Expert values that
    // change nCpuMoe leave the estimates alone; syncExpertEstimates() moves
    // the expert bytes between them before launch-time cache decisions.
    long long estimateNCpuMoe = -1;
    bool isMoe = false;
    long long expertCount = 0;
    // 5.7.3: active routed experts (--override-kv <arch>.expert_used_count=int:N);
    // nullopt keeps the GGUF default. *Default/kpool describe the model.
    std::optional<long long> expertUsedCount;
    long long expertUsedCountDefault = 0;
    // Sparse-attention budget (--override-kv <arch>.attention.indexer.top_k=int:N).
    std::optional<long long> indexerTopK;
    long long indexerTopKDefault = 0;
    long long indexerKpool = 0;
    // --yarn-attn-factor F; <= 0 (-1.0) omits the flag.
    double yarnAttnFactor = -1.0;
    double estimatedModelVramGb = 0.0;
    double estimatedModelRamGb = 0.0;
    double mappedModelRamGb = 0.0;
    double mappedModelResidentGb = 0.0;
    // qwen4exp per-layer embedding (PLE / Engram) table. Eligible: the model has such a read-lazy
    // table. In RAM: decided right before launch (planResidentPle) when the whole table fits into
    // free RAM; the table is then loaded instead of mapped on demand.
    bool pleResidentEligible = false;
    bool pleResidentInRam = false;
    // 5.8.1 (native, serialised only when set): the user raised the context into tight RAM/VRAM
    // (CPU experts, partial offload, KV in RAM, clamped pin or a nearly full GPU), so the resident
    // table needs a larger RAM cushion; pleAutoLazyForCtx: planResidentPle kept the table lazy for it.
    bool pleTightForUserCtx = false;
    bool pleAutoLazyForCtx = false;
    double estimatedKvGb = 0.0;
    bool fullOffload = false;
    bool unifiedMemory = false;
    double visionVramGb = 0.0;
    double visionRamGb = 0.0;
    double draftVramGb = 0.0;
    double loraVramGb = 0.0; // 5.7.9: LoRA adapter files plus 10 %
    bool noMmprojOffload = false;
    long long promptCacheRamMib = 2048;
    double promptCacheRamGb = 0.0;
    double runtimeVramOverheadGb = 0.0;
    double runtimeRamOverheadGb = 0.0;
    double batchVramOverheadGb = 0.0;
    double computeVramGb = 0.0;
    double computeRamGb = 0.0;
    double kvVramGb = 0.0;
    double kvRamGb = 0.0;
    double kvKeyFraction = 0.5;
    double recurrentStateVramGb = 0.0;
    double recurrentStateRamGb = 0.0;
    QString kvQuantStrategy = QStringLiteral("symmetric");
    bool noContextShift = false;
    bool noKvOffload = false;
    bool ropeScaling = false;
    double ropeScaleFactor = 1.0;
    long long draftNMax = 0;
    QStringList extraCliFlags;
    QList<std::pair<QString, QString>> envOverrides; // insertion-ordered dict
    QString performanceTarget = QStringLiteral("balanced");
    long long nParallel = 1;
    bool nParallelForced = false;
    // 5.8.0 (serialised only when they differ from the defaults): the architecture forced
    // --parallel 1 (Kolibri/Bienenelfe 1.1, encoder-decoder); requested unified-KV mode
    // "auto" | "on" | "off" and whether the server runs with one shared KV pool.
    bool nParallelClamped = false;
    QString kvUnified = QStringLiteral("auto");
    bool kvUnifiedEffective = false;
    bool metricsEnabled = true;
    bool slotsApiEnabled = false;
    std::optional<QString> warning;
    // 5.8.0 runtime_capabilities_note parts (native, serialised only when non-empty).
    QStringList runtimeNotes;

    // ---- MoE expert caches (native-only; not in the Python TunedConfig).
    // moeCacheMode: "auto" | "manual" | "off" | "native" (one section for both tiers).
    // "native": llama.cpp picks the MoE arguments itself (--moe-cache-fit, see MoeFit.h).
    // requested*: the user's Manual values (nullopt = calculate).
    // moe*CacheMib: the values used after the safety checks; they are
    // re-planned right before every launch (RAM, storage and the selected
    // binary change), so a saved value is a recommendation only.
    QString moeCacheMode = QStringLiteral("auto");
    std::optional<long long> requestedMoeDeviceCacheMib;
    std::optional<long long> requestedMoeHostCacheMib;
    long long moeDeviceCacheMib = 0;
    long long moeHostCacheMib = 0;
    bool moeDeviceCacheSupported = false;
    bool moeHostCacheSupported = false;
    bool diskMoeCacheEnabled = false;
    // 5.8.2 Direct-I/O streaming plan for huge MoE models: all experts on the host and this much
    // device cache, bounded per GPU. > 0 caps the automatic device cache size at launch.
    long long moeStreamingCacheMib = 0;
    QString moeCacheReason;
    QString moeStorageType;
    // Native mode: the arguments the user keeps (moeFitManagedKeys()) and the
    // free VRAM llama.cpp has to leave (--fit-target; unset = its own default).
    QStringList moeFitOverrides;
    std::optional<long long> moeFitTargetMib;

    // ---- Advanced optimization (native-only, serialised only when set).
    // draftPMin: --spec-draft-p-min instead of the profile value.
    // speculationDisabled: no MTP, drafter or n-gram flags at all.
    // processPriority: "" (unchanged) | "normal" | "above_normal" | "high";
    // applied to the own server process on Windows, never realtime.
    std::optional<double> draftPMin;
    bool speculationDisabled = false;
    QString processPriority;

    void setEnv(const QString &key, const QString &value);
    Json toJson() const;
    static TunedConfig fromJson(const Json &j);
};

// "normal", "above_normal", "high"; everything else (realtime included) -> "".
QString normalizeProcessPriority(const QString &value);

// effective_load_mode
std::optional<QString> effectiveLoadMode(const TunedConfig &config);

// 5.8.0 effective_ctx_per_slot: -c is the total KV pool; without --kv-unified every
// slot gets GGML_PAD(-c / --parallel) tokens, with it every slot may use the whole pool.
long long effectiveCtxPerSlot(const TunedConfig &config);

} // namespace autotuner::tuning
