#pragma once
// Port of tuner.build_command, build_diffusion_command and
// build_diffusion_server_command: TunedConfig -> llama.cpp argv (a list, never
// a shell string).

#include "gguf/ModelEntry.h"
#include "profiles/ModelProfile.h"
#include "tuning/Preflight.h"
#include "tuning/TunedConfig.h"

#include <QString>
#include <QStringList>

#include <optional>
#include <stdexcept>

namespace autotuner::tuning {

inline constexpr long long kPromptCacheReuseMinChunk = 256;
inline constexpr int kMinVisionPromptCacheBuild = 10045;
inline constexpr long long kDraftContextUbatch = 64;

struct CommandBuildError : std::invalid_argument { // Python ValueError raised by build_command
    using std::invalid_argument::invalid_argument;
};

struct BuildCommandOptions {
    std::optional<gguf::ModelEntry> draftModel;
    QString serverBinary = QStringLiteral("llama-server");
    QString host = QStringLiteral("127.0.0.1");
    int port = 1234;
    std::optional<QStringList> extraArgs;
    bool useThinking = false; // accepted for API parity; Python ignores it too
    bool enableSpeculative = true;
    bool enableNgram = false;
    bool enablePromptCache = true;
    std::optional<long long> promptCacheRamMib;
    std::optional<bool> enableMetrics;
    std::optional<bool> enableSlotsApi;
    bool preferPostStartLoraScales = true;
};

// resolve_lora_launch_plan (5.7.9). --lora-scaled splits its value at every
// ':' and so rejects Windows drive paths: unless every adapter starts at scale
// 1.0, the adapters are loaded with --lora-init-without-apply and the caller
// sets `startupScales` ([{"id", "scale", "path"}]) through POST /lora-adapters
// once the server is ready.
struct LoraLaunchPlan {
    QStringList flags;
    Json startupScales = Json::array();
    bool initWithoutApply = false;
};
LoraLaunchPlan resolveLoraLaunchPlan(const QList<gguf::LoraAdapterSpec> &adapters, bool initWithoutApply = false,
                                     bool preferPostStartScales = true);

// build_command. Throws CommandBuildError / LoadFlagError (both ValueError in Python).
QStringList buildCommand(const gguf::ModelEntry &model, const TunedConfig &config, const profiles::ModelProfile &profile,
                         const BuildCommandOptions &options = {}, const RuntimeProbe &probe = RuntimeProbe::native());

// _diffusion_algorithm_value
std::optional<int> diffusionAlgorithmValue(const Json &raw);

// build_diffusion_command. `notes` receives the lines Python prints.
QStringList buildDiffusionCommand(const gguf::ModelEntry &model, const TunedConfig &config,
                                  const profiles::ModelProfile &profile,
                                  const QString &diffusionBinary = QStringLiteral("llama-diffusion-cli"),
                                  const QString &prompt = {}, const std::optional<QStringList> &extraArgs = {},
                                  QStringList *notes = nullptr);

// build_diffusion_server_command
QStringList buildDiffusionServerCommand(const gguf::ModelEntry &model, const TunedConfig &config,
                                        const profiles::ModelProfile &profile,
                                        const QString &serverBinary = QStringLiteral("llama-diffusion-gemma-server"),
                                        const QString &host = QStringLiteral("127.0.0.1"), int port = 8080,
                                        const QString &alias = {}, const std::optional<QStringList> &extraArgs = {},
                                        std::optional<bool> enableMetrics = {},
                                        std::optional<bool> enableSlotsApi = {});

} // namespace autotuner::tuning
