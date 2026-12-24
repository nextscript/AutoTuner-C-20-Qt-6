#pragma once
// Port of settings_loader.ModelProfile / load_profiles / match_profile.

#include "core/PyCompat.h"

#include <QList>
#include <QString>
#include <QStringList>

#include <optional>

namespace autotuner::profiles {

struct ModelProfile {
    QString displayName;
    QStringList patterns;
    QStringList archFallback;
    long long maxContext = 8192;
    // 5.8.9: Auto never plans more than maxContext although the GGUF declares a larger window
    // (validated preview / OCR windows). A manual context still reaches the native limit.
    bool capAutoContext = false;
    Json sampling = Json::object();
    QString recommendedKvQuant = QStringLiteral("q8_0");
    std::optional<bool> flashAttn;
    long long minLlamaBuild = 0;
    QStringList requiredRuntimeMarkers;
    QString runtimeBlockReason;
    bool archAuthoritative = false;
    bool autoDraft = true;
    QStringList extraArgs;
    QString notes;
    std::optional<QString> sourceFile;
    std::optional<QString> serverBinary;
    long long draftMax = 16;
    double draftPMin = 0.75;
    QString ngramMethod = QStringLiteral("ngram-mod");
    long long ngramNMatch = 24;
    long long ngramNMin = 48;
    long long ngramNMax = 64;
    long long ngramK4vSizeN = 16;
    long long ngramK4vSizeM = 24;
    long long ngramK4vMinHits = 1;
    bool ropeScaleEnabled = false;
    long long ropeScaleMaxCtx = 0;
    double ropeScaleFactor = 4.0;
    QString performanceTarget;
    QString runner;
    Json diffusion = Json::object();

    Json toJson() const;
};

struct LoadResult {
    QList<ModelProfile> profiles;
    QStringList warnings; // the "[AutoTuner] ..." messages Python prints
};

LoadResult loadProfiles(const QString &settingsDir);
ModelProfile matchProfile(const QString &modelName, const QList<ModelProfile> &profiles,
                          const QString &arch = {});
ModelProfile builtinDefaultProfile();

extern const QStringList kValidNgramMethods;

} // namespace autotuner::profiles
