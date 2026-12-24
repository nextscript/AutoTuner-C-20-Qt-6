#pragma once
// Port of tuner.py's launch preflight: check_profile_build,
// check_model_build, check_draft_model_build and their block-reason helpers
// (unvalidated architectures, PrismML Hadamard, ROCmFPX, Escha W2, Ling-3 VL
// M-RoPE, metadata build floors, decision types, Clef images, NextN loader
// regression, latent-MoE Nemotron MTP, qwen4exp MTP, MTP sidecar root
// tensors, LiLiCorr, Gemma DFlash, MiMo-V2 heads, DFlash2) plus
// resolve_draft_n_max, kolibri_mainline_overrides and decision helpers.

#include "gguf/ModelEntry.h"
#include "profiles/ModelProfile.h"

#include <QSet>
#include <QString>
#include <QStringList>

#include <functional>
#include <optional>

namespace autotuner::tuning {

// Everything the preflight learns from the selected runtime binary or from
// other GGUF headers. The default instance probes the real binary.
struct RuntimeProbe {
    std::function<std::optional<int>(const QString &binary)> buildNumber;     // probe_binary_build_number
    std::function<QString(const QString &binary)> versionOutput;              // _probe_binary_version_output or ""
    std::function<bool(const QString &binary, const QStringList &markers)> hasMarkers; // _runtime_has_required_markers
    std::function<Json(const QString &ggufPath)> readMetadata;                // scanner.read_gguf_metadata
    std::function<std::optional<QSet<QString>>(const QString &binary)> supportedFlags; // _probe_supported_flags
    static RuntimeProbe native();
};

struct PreflightResult {
    bool allowed = true;
    QString message;
    std::optional<int> detected;
};

// _runtime_has_required_markers on the real filesystem.
bool runtimeHasRequiredMarkers(const QString &binary, const QStringList &markers);

PreflightResult checkProfileBuild(const profiles::ModelProfile &profile, const QString &binary,
                                  const RuntimeProbe &probe = RuntimeProbe::native());
PreflightResult checkModelBuild(const gguf::ModelEntry &model, const QString &binary,
                                const RuntimeProbe &probe = RuntimeProbe::native());
PreflightResult checkDraftModelBuild(const gguf::ModelEntry *draftModel, const QString &binary,
                                     const gguf::ModelEntry *target = nullptr,
                                     const RuntimeProbe &probe = RuntimeProbe::native());

QString modelRuntimeBlockReason(const gguf::ModelEntry &model);
bool qwen4expMtpDraftUnusable(const gguf::ModelEntry &model);
// embedded_mtp_draft_unusable: legacy qwen4exp preview MTP or a skip-only NextN architecture.
bool embeddedMtpDraftUnusable(const gguf::ModelEntry &model);
bool isEschaModel(const gguf::ModelEntry *model);
QString decisionModelType(const gguf::ModelEntry &model);
int singleBatchPromptTokens(const gguf::ModelEntry &model);
// 5.8.9 _is_non_generative_model: decision (/v1/systemone) and embedding models never sample tokens,
// so speculation and KV shifting have no effect there.
bool isNonGenerativeModel(const gguf::ModelEntry &model, const QStringList &arguments);
QStringList kolibriMainlineOverrides(const gguf::ModelEntry &model, std::optional<int> build);
// 5.7.7 is_kolibri11_model: Kolibri-1.1 / Bienenelfe-1.1 (PR #32891 runtime, --parallel 1).
bool isKolibri11Model(const gguf::ModelEntry &model);
// 5.8.0 is_enc_dec_model: encoder-decoder models (cohere_asr_v2, t5, t5encoder) run one KV stream.
bool isEncDecModel(const gguf::ModelEntry &model);
// 5.7.6 _is_official_qwen4_model / qwen4_hip_disable_graphs_needed: temporary
// GGML_CUDA_DISABLE_GRAPHS=1 for official Qwen4 on ROCm/HIP (verified through b13604).
bool isOfficialQwen4Model(const gguf::ModelEntry &model);
bool qwen4HipDisableGraphsNeeded(const gguf::ModelEntry &model, const QString &backend, int ngl);
constexpr int kQwen4HipDisableGraphsVerifiedBuild = 13604;
QStringList mtpSidecarMissingRootTensors(const gguf::ModelEntry *target, const gguf::ModelEntry *draftModel,
                                         const RuntimeProbe &probe = RuntimeProbe::native());
bool isGemmaBackboneDflash(const gguf::ModelEntry *draftModel);
bool isMellumMtpSidecar(const gguf::ModelEntry *draftModel);
bool isMimo2MtpSidecar(const gguf::ModelEntry *draftModel);
bool isQwen4expMtpSidecar(const gguf::ModelEntry *draftModel);
double profileDraftPMin(const profiles::ModelProfile &profile);
// dspark_lacks_confidence_head / resolve_draft_p_min (5.7.2)
bool dsparkLacksConfidenceHead(const gguf::ModelEntry *draftModel);
double resolveDraftPMin(const profiles::ModelProfile &profile, const gguf::ModelEntry *draftModel = nullptr);
int resolveDraftNMax(const profiles::ModelProfile &profile, const gguf::ModelEntry *draftModel = nullptr,
                     std::optional<long long> forced = std::nullopt);

// _metadata_arch_value / _metadata_arch_int
const Json *metadataArchValue(const Json &md, const QString &arch, const QStringList &suffixes);
long long metadataArchInt(const Json &md, const QString &arch, const QStringList &suffixes);

inline constexpr int kSingleBatchPromptTokens = 8192;

} // namespace autotuner::tuning
