#pragma once
// Port of app_settings.py (everything except the performance-result
// recording block, which moves with the benchmark stage; the profile
// export/import bundle is ported here for the settings dialog).
//
// Same file (~/.autotuner/autotuner_settings.json), same keys, same JSON
// layout (indent 2, UTF-8, insertion order), same legacy migration.
// Functions keep the Python names in camelCase. Where Python raises,
// these throw SettingsValueError (ValueError) / SettingsIoError (OSError).

#include "core/PyCompat.h"

#include <QList>
#include <QSet>
#include <QString>
#include <QStringList>

#include <optional>
#include <stdexcept>
#include <utility>

namespace autotuner::settings {

struct SettingsValueError : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};
struct SettingsIoError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

using PathEnabled = std::pair<QString, bool>;

// --- core storage ----------------------------------------------------------
QString settingsFileLocation();          // settings_file_location / _settings_file
Json loadSettings();                     // deep copy, {} when missing/corrupt
bool saveSettings(const Json &data);     // atomic
void resetForTests();                    // drop process cache + migration memo

// --- path helpers (exposed for tests) ---------------------------------------
QString osKeySuffix();                         // windows | macos | linux
QString pyResolve(const QString &path);        // str(Path(p).expanduser().resolve(strict=False))
QString normcase(const QString &path);         // os.path.normcase
QString pathStr(const QString &path);          // str(Path(p)) (separators, '.' parts)
QString favoriteModelKey(const QString &modelPath);
QString portableModelKey(const QString &modelPath, std::optional<qint64> modelSize = std::nullopt);

// --- paths -----------------------------------------------------------------
std::optional<QString> getModelsPath();
void setModelsPath(const QString &path);
QList<PathEnabled> getModelPaths();
void setModelPaths(const QList<PathEnabled> &paths);
std::optional<QString> getForkPath();
void setForkPath(const QString &path);
std::optional<QString> getForkContainerPath();
void setForkContainerPath(const QString &path);
void clearForkContainerPath();
QList<PathEnabled> getLlamaBuildPaths();
void setLlamaBuildPaths(const QList<PathEnabled> &paths);

// --- per-model checkbox overrides -----------------------------------------
Json getModelOverrides(const QString &modelName); // ordered {key: bool}
void setModelOverride(const QString &modelName, const QString &key, bool value);
void clearModelOverrides(const QString &modelName);

// --- favourites --------------------------------------------------------------
QSet<QString> getFavoriteModels();
void setModelFavorite(const QString &modelPath, bool favorite);

// --- performance target / backend helpers ------------------------------------
QString normalisePerformanceTarget(const QString &value);
QString normalisePerformanceBackend(const QString &value);
QString performanceBackendLabel(const QString &value);
QString normaliseBenchmarkType(const QString &value);
QStringList benchmarkStorageKeys(const QString &benchmarkType);
bool validExpertSnapshot(const Json &snapshot);

// --- expert overrides --------------------------------------------------------
std::optional<Json> getExpertOverride(const QString &modelName, const std::optional<QString> &modelPath = std::nullopt,
                                      const QString &performanceTarget = {});
void setExpertOverride(const QString &modelName, const Json &snapshot,
                       const std::optional<QString> &modelPath = std::nullopt, const QString &performanceTarget = {});
void clearExpertOverride(const QString &modelName, const std::optional<QString> &modelPath = std::nullopt,
                         const QString &performanceTarget = {});

// --- setting profile banks ---------------------------------------------------
inline const QString kProfileAuto = QStringLiteral("auto");
inline const QString kProfilePerform = QStringLiteral("perform");
inline const QString kDefaultDrafterKey = QStringLiteral("<default>");
inline const QString kNoDrafterKey = QStringLiteral("<none>");
inline const QString kEmbeddedDrafterKey = QStringLiteral("<embedded-mtp>");
QStringList profileSlots();
QStringList customProfileSlots();
QString performanceProfileSlot(const QString &backend);
QString performanceProfileBackend(const QString &slot);
bool isPerformProfileSlot(const QString &slot);
QString settingProfileLabel(const QString &slot);
QString backendDrafterProfileKey(const QString &drafterKey, const QString &backend, const QString &runtimeKey = {});
std::pair<QString, QString> splitBackendDrafterProfileKey(const QString &value);
QString benchmarkStorageRuntimeKey(const QString &value);

Json getSettingProfileBank(const QString &modelName, const QString &modelPath, const QString &performanceTarget);
QString getSelectedSettingProfile(const QString &modelName, const QString &modelPath, const QString &performanceTarget,
                                  const QString &drafterKey = kNoDrafterKey, const QString &backend = {});
std::optional<Json> getSettingProfileSnapshot(const QString &modelName, const QString &modelPath,
                                              const QString &performanceTarget, const QString &slot,
                                              const QString &drafterKey = kNoDrafterKey);
bool hasSettingProfileSnapshot(const QString &modelName, const QString &modelPath, const QString &performanceTarget,
                               const QString &slot, const QString &drafterKey = kNoDrafterKey);
bool setSelectedSettingProfile(const QString &modelName, const QString &modelPath, const QString &performanceTarget,
                               const QString &slot, const QString &drafterKey = kNoDrafterKey,
                               const QString &backend = {});
bool setSettingProfileSnapshot(const QString &modelName, const QString &modelPath, const QString &performanceTarget,
                               const QString &slot, const Json &snapshot, const QString &drafterKey = kNoDrafterKey,
                               bool select = false, const QString &selectionBackend = {});
bool clearCustomSettingProfile(const QString &modelName, const QString &modelPath, const QString &performanceTarget,
                               const QString &slot, const QString &drafterKey = kNoDrafterKey,
                               const QString &backend = {});
bool renameCustomSettingProfile(const QString &modelName, const QString &modelPath, const QString &performanceTarget,
                                const QString &slot, const QString &name);

// --- measured performance evidence (benchmark results) ------------------------------
// get_performance_tuning_result: drafterKey nullopt = Python None.
std::optional<Json> getPerformanceTuningResult(const QString &modelPath, const QString &performanceTarget = {},
                                               const QString &benchmarkType = {},
                                               const std::optional<QString> &drafterKey = std::nullopt,
                                               const QString &benchmarkBackend = {});
// {"fast": [...], "quick": [...], "custom": [...]}
Json listPerformanceRunResults();
// Throws SettingsValueError where Python's int(model_size) raises.
bool savePerformanceTuningResult(const QString &modelName, const QString &modelPath, const Json &result,
                                 const Json &snapshot, const QString &performanceTarget = {},
                                 const QString &benchmarkType = {}, const QString &drafterKey = {},
                                 const QString &benchmarkBackend = {});
bool savePerformanceFailureResult(const QString &modelPath, const Json &record, const QString &performanceTarget,
                                  const QString &benchmarkType, const QString &drafterKey = kNoDrafterKey,
                                  const QString &benchmarkBackend = {});
struct CampaignModel {
    QString path;
    qint64 size = 0;
    QString name;
};
std::pair<bool, int> clearPerformanceCampaignData(const QList<CampaignModel> &models,
                                                  const QStringList &performanceTargets);

// --- performance-profile bundles (export_/import_performance_profiles) ------------
// Python returns (ok, message, count); the bundle format/schema is identical
// ("autotuner-performance-profiles", schema 3, schemas 1-3 importable).
struct ProfileTransferResult {
    bool ok = false;
    QString message;
    int count = 0;
};
ProfileTransferResult exportPerformanceProfiles(const QString &destination);
ProfileTransferResult importPerformanceProfiles(const QString &source, const QStringList &availableModelPaths = {});

// --- remembered targets / global choices ---------------------------------------
std::optional<QString> getModelPerformanceTarget(const QString &modelPath, const QString &benchmarkBackend = {});
void setModelPerformanceTarget(const QString &modelPath, const QString &performanceTarget,
                               const QString &benchmarkBackend = {});
std::optional<QString> getPerformanceTarget();
void setPerformanceTarget(const QString &name);
std::optional<QString> getMode();
void setMode(const QString &name);
QString getModelViewMode();
void setModelViewMode(const QString &mode);
QSet<QString> getModelTreeCollapsedPaths();
void setModelTreeCollapsedPaths(const QSet<QString> &paths);

// --- window / layout -----------------------------------------------------------
std::optional<QString> getWindowGeometry();
void setWindowGeometry(const QString &b64);
std::optional<QString> getWindowState();
void setWindowState(const QString &b64);
std::optional<QString> getSplitterState(const QString &name);
void setSplitterState(const QString &name, const QString &b64);

// --- per-model selections --------------------------------------------------------
inline const QString kMmprojNoneSentinel = QStringLiteral("<none>");
inline const QString kDraftNoneSentinel = QStringLiteral("<none>");
inline const QString kDraftEmbeddedSentinel = QStringLiteral("<embedded-mtp>");
std::optional<QString> getMmprojSelection(const QString &modelName);
void setMmprojSelection(const QString &modelName, const QString &filename);
std::optional<QString> getDraftSelection(const QString &modelName);
void setDraftSelection(const QString &modelName, const QString &filename);
// Engram / per-layer embedding file (native-only bucket "engram_selection",
// keyed by the model's name like the other selections). `none` is a
// deliberate "None"; otherwise the file is stored relative to the model
// folder plus its absolute path and size as fallback / identity check.
struct EngramSelection {
    bool none = false;
    QString relativePath;
    QString absolutePath;
    qint64 sizeBytes = 0;
};
std::optional<EngramSelection> getEngramSelection(const QString &modelName);
// The same choice as a file name or sentinel (bucket "ple_selection" of the
// Python app, 5.7.8). setEngramSelection keeps it in step; getEngramSelection
// falls back to it.
inline const QString kPleBuiltinSentinel = QStringLiteral("<builtin>");
inline const QString kPleNoneSentinel = QStringLiteral("<none>");
std::optional<QString> getPleSelection(const QString &modelName);
void setPleSelection(const QString &modelName, const QString &filename);
// LoRA adapters of a model (bucket "lora_selection", 5.7.9):
// {"adapters": [{"path", "scale", "enabled"}], "init_without_apply": bool}.
Json getLoraSelection(const QString &modelName);
void setLoraSelection(const QString &modelName, const Json &adapters, bool initWithoutApply = false);
void setEngramSelection(const QString &modelName, const std::optional<EngramSelection> &selection);
std::optional<QString> getReasoningEffort(const QString &modelName);
void setReasoningEffort(const QString &modelName, const QString &value);

// --- numeric / flag preferences -----------------------------------------------------
int getBasePort();
void setBasePort(long long port);
int getPortOffset();
void setPortOffset(long long offset);
int getPromptCacheRamMib();
void setPromptCacheRamMib(long long value);
bool getTurboKvWarningSuppressed();
void setTurboKvWarningSuppressed(bool suppressed);
int getFontSize();
void setFontSize(long long size);
QString getThemeId();
void setThemeId(const QString &themeId);
QString getLanguageId();
void setLanguageId(const QString &languageId);
bool getMinimizeOnClose();
void setMinimizeOnClose(bool enabled);
bool startMinimizedAtLoginIsExplicit();
bool getStartMinimizedAtLogin();
void setStartMinimizedAtLogin(bool enabled);
bool getDebugMode();
void setDebugMode(bool enabled);

// --- control API --------------------------------------------------------------------------
bool getControlApiEnabled();
void setControlApiEnabled(bool enabled);
int getControlApiPort();
void setControlApiPort(long long port);
void setControlApiConfig(bool enabled, long long port, const std::optional<QString> &token = std::nullopt);
bool controlApiTokenIsOverridden();
QString getControlApiToken();
void setControlApiToken(const QString &token);
QString ensureControlApiToken();
QString regenerateControlApiToken();
QString newControlApiToken(); // secrets.token_urlsafe(32), not persisted

// --- GPU preferences --------------------------------------------------------------------------
Json getGpuPriorities(); // ordered {name: int}
int getGpuPriority(const QString &gpuName);
void setGpuPriority(const QString &gpuName, long long priority);
std::optional<QString> getForcedGpu();
void setForcedGpu(const QString &gpuName);

} // namespace autotuner::settings
