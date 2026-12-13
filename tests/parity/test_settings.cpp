// Replays golden/settings.json (a trace of the unmodified app_settings.py)
// against the C++ port: every return value and the complete settings file
// after every step must match.

#include "core/AppPaths.h"
#include "settings/AppSettings.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QDateTime>
#include <QTemporaryDir>
#include <QTest>

#include <algorithm>
#include <atomic>
#include <functional>
#include <thread>
#include <vector>

using namespace autotuner;
using namespace autotuner::settings;

namespace {

QString g_root;

const Json &golden()
{
    static Json data = [] {
        QFile f(QStringLiteral(AUTOTUNER_TEST_FIXTURES "/golden/settings.json"));
        if (!f.open(QIODevice::ReadOnly))
            qFatal("missing settings.json");
        const QByteArray b = f.readAll();
        return Json::parse(b.constData(), b.constData() + b.size());
    }();
    return data;
}

QString nativeRoot()
{
    return QDir::toNativeSeparators(g_root);
}

Json norm(const Json &v)
{
    if (v.is_string()) {
        QString s = py::q(v.get<std::string>());
        QStringList variants = {nativeRoot(), nativeRoot().toLower(), QDir::fromNativeSeparators(nativeRoot()),
                                QDir::fromNativeSeparators(nativeRoot()).toLower()};
        std::sort(variants.begin(), variants.end(), [](const QString &a, const QString &b) { return a.size() > b.size(); });
        for (const QString &var : variants)
            s.replace(var, QStringLiteral("{ROOT}"));
        if (s.contains(QStringLiteral("{ROOT}")))
            s.replace(QLatin1Char('\\'), QLatin1Char('/'));
        return py::s(s);
    }
    if (v.is_object()) {
        Json o = Json::object();
        for (auto it = v.begin(); it != v.end(); ++it)
            o[norm(Json(it.key())).get<std::string>()] = norm(it.value());
        return o;
    }
    if (v.is_array()) {
        Json a = Json::array();
        for (const auto &x : v)
            a.push_back(norm(x));
        return a;
    }
    return v;
}

QString arg(const Json &args, size_t i, const QString &dflt = {})
{
    if (i >= args.size() || args[i].is_null())
        return dflt;
    QString s = py::q(args[i].get<std::string>());
    s.replace(QStringLiteral("{ROOT}"), g_root);
    return s;
}

std::optional<QString> optArg(const Json &args, size_t i)
{
    if (i >= args.size() || args[i].is_null())
        return std::nullopt;
    return arg(args, i);
}

Json opt(const std::optional<QString> &v)
{
    return v ? Json(py::s(*v)) : Json(nullptr);
}

Json optJson(const std::optional<Json> &v)
{
    return v ? *v : Json(nullptr);
}

Json setJson(const QSet<QString> &s)
{
    QStringList l = s.values();
    std::sort(l.begin(), l.end());
    Json a = Json::array();
    for (const QString &x : l)
        a.push_back(py::s(x));
    return a;
}

Json pathList(const QList<PathEnabled> &paths)
{
    Json a = Json::array();
    for (const auto &[p, e] : paths)
        a.push_back(Json::array({py::s(p), e}));
    return a;
}

QList<PathEnabled> pathListArg(const Json &arr)
{
    QList<PathEnabled> out;
    for (const auto &item : arr) {
        QString p = py::q(item[0].get<std::string>());
        p.replace(QStringLiteral("{ROOT}"), g_root);
        out.append({p, item[1].get<bool>()});
    }
    return out;
}

using Fn = std::function<Json(const Json &)>;

QHash<QString, Fn> dispatch()
{
    QHash<QString, Fn> d;
    auto none = [](auto f) { return [f](const Json &a) { f(a); return Json(nullptr); }; };
    d[QStringLiteral("load_settings")] = [](const Json &) { return loadSettings(); };
    d[QStringLiteral("get_mode")] = [](const Json &) { return opt(getMode()); };
    d[QStringLiteral("set_mode")] = none([](const Json &a) { setMode(arg(a, 0)); });
    d[QStringLiteral("get_font_size")] = [](const Json &) { return Json(getFontSize()); };
    d[QStringLiteral("set_font_size")] = none([](const Json &a) { setFontSize(a[0].get<long long>()); });
    d[QStringLiteral("get_base_port")] = [](const Json &) { return Json(getBasePort()); };
    d[QStringLiteral("set_base_port")] = none([](const Json &a) { setBasePort(a[0].get<long long>()); });
    d[QStringLiteral("get_port_offset")] = [](const Json &) { return Json(getPortOffset()); };
    d[QStringLiteral("set_port_offset")] = none([](const Json &a) { setPortOffset(a[0].get<long long>()); });
    d[QStringLiteral("get_prompt_cache_ram_mib")] = [](const Json &) { return Json(getPromptCacheRamMib()); };
    d[QStringLiteral("set_prompt_cache_ram_mib")] = none([](const Json &a) { setPromptCacheRamMib(a[0].get<long long>()); });
    d[QStringLiteral("get_turbo_kv_warning_suppressed")] = [](const Json &) { return Json(getTurboKvWarningSuppressed()); };
    d[QStringLiteral("set_turbo_kv_warning_suppressed")] = none([](const Json &a) { setTurboKvWarningSuppressed(a[0].get<bool>()); });
    d[QStringLiteral("get_gpu_priorities")] = [](const Json &) { return getGpuPriorities(); };
    d[QStringLiteral("get_gpu_priority")] = [](const Json &a) { return Json(getGpuPriority(arg(a, 0))); };
    d[QStringLiteral("set_gpu_priority")] = none([](const Json &a) { setGpuPriority(arg(a, 0), a[1].get<long long>()); });
    d[QStringLiteral("get_forced_gpu")] = [](const Json &) { return opt(getForcedGpu()); };
    d[QStringLiteral("set_forced_gpu")] = none([](const Json &a) { setForcedGpu(arg(a, 0)); });
    d[QStringLiteral("set_models_path")] = none([](const Json &a) { setModelsPath(arg(a, 0)); });
    d[QStringLiteral("get_models_path")] = [](const Json &) { return opt(getModelsPath()); };
    d[QStringLiteral("set_model_paths")] = none([](const Json &a) { setModelPaths(pathListArg(a[0])); });
    d[QStringLiteral("get_model_paths")] = [](const Json &) { return pathList(getModelPaths()); };
    d[QStringLiteral("set_fork_path")] = none([](const Json &a) { setForkPath(arg(a, 0)); });
    d[QStringLiteral("get_fork_path")] = [](const Json &) { return opt(getForkPath()); };
    d[QStringLiteral("set_fork_container_path")] = none([](const Json &a) { setForkContainerPath(arg(a, 0)); });
    d[QStringLiteral("get_fork_container_path")] = [](const Json &) { return opt(getForkContainerPath()); };
    d[QStringLiteral("clear_fork_container_path")] = none([](const Json &) { clearForkContainerPath(); });
    d[QStringLiteral("set_llama_build_paths")] = none([](const Json &a) { setLlamaBuildPaths(pathListArg(a[0])); });
    d[QStringLiteral("get_llama_build_paths")] = [](const Json &) { return pathList(getLlamaBuildPaths()); };
    d[QStringLiteral("set_model_override")] = none([](const Json &a) { setModelOverride(arg(a, 0), arg(a, 1), a[2].get<bool>()); });
    d[QStringLiteral("get_model_overrides")] = [](const Json &a) { return getModelOverrides(arg(a, 0)); };
    d[QStringLiteral("clear_model_overrides")] = none([](const Json &a) { clearModelOverrides(arg(a, 0)); });
    d[QStringLiteral("set_model_favorite")] = none([](const Json &a) { setModelFavorite(arg(a, 0), a[1].get<bool>()); });
    d[QStringLiteral("get_favorite_models")] = [](const Json &) { return setJson(getFavoriteModels()); };
    d[QStringLiteral("favorite_model_key")] = [](const Json &a) { return Json(py::s(favoriteModelKey(arg(a, 0)))); };
    d[QStringLiteral("portable_model_key")] = [](const Json &a) { return Json(py::s(portableModelKey(arg(a, 0)))); };
    d[QStringLiteral("normalise_performance_backend")] = [](const Json &a) { return Json(py::s(normalisePerformanceBackend(arg(a, 0)))); };
    d[QStringLiteral("performance_backend_label")] = [](const Json &a) { return Json(py::s(performanceBackendLabel(arg(a, 0)))); };
    d[QStringLiteral("performance_profile_slot")] = [](const Json &a) { return Json(py::s(performanceProfileSlot(arg(a, 0)))); };
    d[QStringLiteral("performance_profile_backend")] = [](const Json &a) { return Json(py::s(performanceProfileBackend(arg(a, 0)))); };
    d[QStringLiteral("is_perform_profile_slot")] = [](const Json &a) { return Json(isPerformProfileSlot(arg(a, 0))); };
    d[QStringLiteral("setting_profile_label")] = [](const Json &a) { return Json(py::s(settingProfileLabel(arg(a, 0)))); };
    d[QStringLiteral("_backend_drafter_profile_key")] = [](const Json &a) {
        return Json(py::s(backendDrafterProfileKey(arg(a, 0), arg(a, 1), arg(a, 2))));
    };
    d[QStringLiteral("_split_backend_drafter_profile_key")] = [](const Json &a) {
        const auto [b, k] = splitBackendDrafterProfileKey(arg(a, 0));
        return Json::array({py::s(b), py::s(k)});
    };
    d[QStringLiteral("_benchmark_storage_runtime_key")] = [](const Json &a) { return Json(py::s(benchmarkStorageRuntimeKey(arg(a, 0)))); };
    d[QStringLiteral("_normalise_benchmark_type")] = [](const Json &a) { return Json(py::s(normaliseBenchmarkType(arg(a, 0)))); };
    d[QStringLiteral("_benchmark_storage_keys")] = [](const Json &a) {
        Json r = Json::array();
        for (const QString &k : benchmarkStorageKeys(arg(a, 0)))
            r.push_back(py::s(k));
        return r;
    };
    d[QStringLiteral("get_expert_override")] = [](const Json &a) { return optJson(getExpertOverride(arg(a, 0), optArg(a, 1), arg(a, 2))); };
    d[QStringLiteral("set_expert_override")] = none([](const Json &a) { setExpertOverride(arg(a, 0), norm(a[1]), optArg(a, 2), arg(a, 3)); });
    d[QStringLiteral("clear_expert_override")] = none([](const Json &a) { clearExpertOverride(arg(a, 0), optArg(a, 1), arg(a, 2)); });
    d[QStringLiteral("get_setting_profile_bank")] = [](const Json &a) { return getSettingProfileBank(arg(a, 0), arg(a, 1), arg(a, 2)); };
    d[QStringLiteral("get_selected_setting_profile")] = [](const Json &a) {
        return Json(py::s(getSelectedSettingProfile(arg(a, 0), arg(a, 1), arg(a, 2), arg(a, 3, kNoDrafterKey), arg(a, 4))));
    };
    d[QStringLiteral("set_setting_profile_snapshot")] = [](const Json &a) {
        return Json(setSettingProfileSnapshot(arg(a, 0), arg(a, 1), arg(a, 2), arg(a, 3), a[4], arg(a, 5, kNoDrafterKey),
                                              a[6].get<bool>(), arg(a, 7)));
    };
    d[QStringLiteral("has_setting_profile_snapshot")] = [](const Json &a) {
        return Json(hasSettingProfileSnapshot(arg(a, 0), arg(a, 1), arg(a, 2), arg(a, 3), arg(a, 4, kNoDrafterKey)));
    };
    d[QStringLiteral("get_setting_profile_snapshot")] = [](const Json &a) {
        return optJson(getSettingProfileSnapshot(arg(a, 0), arg(a, 1), arg(a, 2), arg(a, 3), arg(a, 4, kNoDrafterKey)));
    };
    d[QStringLiteral("set_selected_setting_profile")] = [](const Json &a) {
        return Json(setSelectedSettingProfile(arg(a, 0), arg(a, 1), arg(a, 2), arg(a, 3), arg(a, 4, kNoDrafterKey), arg(a, 5)));
    };
    d[QStringLiteral("rename_custom_setting_profile")] = [](const Json &a) {
        return Json(renameCustomSettingProfile(arg(a, 0), arg(a, 1), arg(a, 2), arg(a, 3), arg(a, 4)));
    };
    d[QStringLiteral("clear_custom_setting_profile")] = [](const Json &a) {
        return Json(clearCustomSettingProfile(arg(a, 0), arg(a, 1), arg(a, 2), arg(a, 3), arg(a, 4, kNoDrafterKey), arg(a, 5)));
    };
    d[QStringLiteral("set_model_performance_target")] = none([](const Json &a) { setModelPerformanceTarget(arg(a, 0), arg(a, 1), arg(a, 2)); });
    d[QStringLiteral("get_model_performance_target")] = [](const Json &a) { return opt(getModelPerformanceTarget(arg(a, 0), arg(a, 1))); };
    d[QStringLiteral("set_performance_target")] = none([](const Json &a) { setPerformanceTarget(arg(a, 0)); });
    d[QStringLiteral("get_performance_target")] = [](const Json &) { return opt(getPerformanceTarget()); };
    d[QStringLiteral("set_model_view_mode")] = none([](const Json &a) { setModelViewMode(arg(a, 0)); });
    d[QStringLiteral("get_model_view_mode")] = [](const Json &) { return Json(py::s(getModelViewMode())); };
    d[QStringLiteral("set_model_tree_collapsed_paths")] = none([](const Json &a) {
        QSet<QString> s;
        for (const auto &x : a[0])
            s.insert(py::q(x.get<std::string>()));
        setModelTreeCollapsedPaths(s);
    });
    d[QStringLiteral("get_model_tree_collapsed_paths")] = [](const Json &) { return setJson(getModelTreeCollapsedPaths()); };
    d[QStringLiteral("set_window_geometry")] = none([](const Json &a) { setWindowGeometry(arg(a, 0)); });
    d[QStringLiteral("get_window_geometry")] = [](const Json &) { return opt(getWindowGeometry()); };
    d[QStringLiteral("set_window_state")] = none([](const Json &a) { setWindowState(arg(a, 0)); });
    d[QStringLiteral("get_window_state")] = [](const Json &) { return opt(getWindowState()); };
    d[QStringLiteral("set_splitter_state")] = none([](const Json &a) { setSplitterState(arg(a, 0), arg(a, 1)); });
    d[QStringLiteral("get_splitter_state")] = [](const Json &a) { return opt(getSplitterState(arg(a, 0))); };
    d[QStringLiteral("set_mmproj_selection")] = none([](const Json &a) { setMmprojSelection(arg(a, 0), arg(a, 1)); });
    d[QStringLiteral("get_mmproj_selection")] = [](const Json &a) { return opt(getMmprojSelection(arg(a, 0))); };
    d[QStringLiteral("set_draft_selection")] = none([](const Json &a) { setDraftSelection(arg(a, 0), arg(a, 1)); });
    d[QStringLiteral("get_draft_selection")] = [](const Json &a) { return opt(getDraftSelection(arg(a, 0))); };
    d[QStringLiteral("set_ple_selection")] = none([](const Json &a) { setPleSelection(arg(a, 0), arg(a, 1)); });
    d[QStringLiteral("get_ple_selection")] = [](const Json &a) { return opt(getPleSelection(arg(a, 0))); };
    d[QStringLiteral("set_lora_selection")] = none([](const Json &a) { setLoraSelection(arg(a, 0), a[1], a[2].get<bool>()); });
    d[QStringLiteral("get_lora_selection")] = [](const Json &a) { return getLoraSelection(arg(a, 0)); };
    d[QStringLiteral("set_reasoning_effort")] = none([](const Json &a) { setReasoningEffort(arg(a, 0), arg(a, 1)); });
    d[QStringLiteral("get_reasoning_effort")] = [](const Json &a) { return opt(getReasoningEffort(arg(a, 0))); };
    d[QStringLiteral("get_theme_id")] = [](const Json &) { return Json(py::s(getThemeId())); };
    d[QStringLiteral("set_theme_id")] = none([](const Json &a) { setThemeId(arg(a, 0)); });
    d[QStringLiteral("get_language_id")] = [](const Json &) { return Json(py::s(getLanguageId())); };
    d[QStringLiteral("set_language_id")] = none([](const Json &a) { setLanguageId(arg(a, 0)); });
    d[QStringLiteral("get_minimize_on_close")] = [](const Json &) { return Json(getMinimizeOnClose()); };
    d[QStringLiteral("set_minimize_on_close")] = none([](const Json &a) { setMinimizeOnClose(a[0].get<bool>()); });
    d[QStringLiteral("get_start_minimized_at_login")] = [](const Json &) { return Json(getStartMinimizedAtLogin()); };
    d[QStringLiteral("start_minimized_at_login_is_explicit")] = [](const Json &) { return Json(startMinimizedAtLoginIsExplicit()); };
    d[QStringLiteral("set_start_minimized_at_login")] = none([](const Json &a) { setStartMinimizedAtLogin(a[0].get<bool>()); });
    d[QStringLiteral("get_debug_mode")] = [](const Json &) { return Json(getDebugMode()); };
    d[QStringLiteral("set_debug_mode")] = none([](const Json &a) { setDebugMode(a[0].get<bool>()); });
    d[QStringLiteral("get_control_api_enabled")] = [](const Json &) { return Json(getControlApiEnabled()); };
    d[QStringLiteral("set_control_api_enabled")] = none([](const Json &a) { setControlApiEnabled(a[0].get<bool>()); });
    d[QStringLiteral("get_control_api_port")] = [](const Json &) { return Json(getControlApiPort()); };
    d[QStringLiteral("set_control_api_port")] = none([](const Json &a) { setControlApiPort(a[0].get<long long>()); });
    d[QStringLiteral("set_control_api_config")] = none([](const Json &a) {
        setControlApiConfig(a[0].get<bool>(), a[1].get<long long>(), optArg(a, 2));
    });
    d[QStringLiteral("get_control_api_token")] = [](const Json &) { return Json(py::s(getControlApiToken())); };
    d[QStringLiteral("set_control_api_token")] = none([](const Json &a) { setControlApiToken(arg(a, 0)); });
    d[QStringLiteral("control_api_token_is_overridden")] = [](const Json &) { return Json(controlApiTokenIsOverridden()); };
    d[QStringLiteral("regenerate_control_api_token")] = [](const Json &) {
        Json r = Json::object();
        r["len"] = regenerateControlApiToken().size();
        return r;
    };
    d[QStringLiteral("ensure_control_api_token")] = [](const Json &) {
        Json r = Json::object();
        r["len"] = ensureControlApiToken().size();
        return r;
    };
    auto transfer = [](const ProfileTransferResult &r) {
        QString message = r.message;
        for (const QString &prefix : {QStringLiteral("Could not read profile bundle:"),
                                      QStringLiteral("Could not export profiles:")})
            if (message.startsWith(prefix))
                message = prefix;
        return Json::array({r.ok, py::s(message), r.count});
    };
    d[QStringLiteral("get_performance_tuning_result")] = [](const Json &a) {
        return optJson(getPerformanceTuningResult(arg(a, 0), arg(a, 1), arg(a, 2), optArg(a, 3), arg(a, 4)));
    };
    d[QStringLiteral("list_performance_run_results")] = [](const Json &) { return listPerformanceRunResults(); };
    d[QStringLiteral("save_performance_tuning_result")] = [](const Json &a) {
        return Json(savePerformanceTuningResult(arg(a, 0), arg(a, 1), a[2], a[3], arg(a, 4), arg(a, 5), arg(a, 6),
                                                arg(a, 7)));
    };
    d[QStringLiteral("save_performance_failure_result")] = [](const Json &a) {
        return Json(savePerformanceFailureResult(arg(a, 0), a[1], arg(a, 2), arg(a, 3), arg(a, 4), arg(a, 5)));
    };
    d[QStringLiteral("clear_performance_campaign_data")] = [](const Json &a) {
        QList<CampaignModel> models;
        for (const auto &m : a[0]) {
            QString path = py::q(m[0].get<std::string>());
            path.replace(QStringLiteral("{ROOT}"), g_root);
            models.append({path, m[1].get<qint64>(), py::q(m[2].get<std::string>())});
        }
        QStringList targets;
        for (const auto &t : a[1])
            targets << py::q(t.get<std::string>());
        const auto [ok, removed] = clearPerformanceCampaignData(models, targets);
        return Json::array({ok, removed});
    };
    d[QStringLiteral("export_performance_profiles")] = [transfer](const Json &a) {
        return transfer(exportPerformanceProfiles(arg(a, 0)));
    };
    d[QStringLiteral("import_performance_profiles")] = [transfer](const Json &a) {
        QStringList available;
        for (const auto &p : a[1]) {
            QString path = py::q(p.get<std::string>());
            path.replace(QStringLiteral("{ROOT}"), g_root);
            available << path;
        }
        return transfer(importPerformanceProfiles(arg(a, 0), available));
    };
    return d;
}

// Python fills exported "modes" from sets, so bundles are compared with
// sorted keys (nlohmann::json orders object keys).
nlohmann::json canonical(const Json &v)
{
    return nlohmann::json::parse(v.dump());
}

} // namespace

class SettingsParityTest : public QObject {
    Q_OBJECT
private slots:
    void replay()
    {
#ifndef Q_OS_WIN
        QSKIP("trace recorded on Windows (os.path normalisation, backslashes)");
#endif
        QTemporaryDir tmp;
        QVERIFY(tmp.isValid());
        g_root = QFileInfo(tmp.path()).canonicalFilePath();
        for (const auto &step : golden()["setup"]) {
            if (step.contains("dir")) {
                QVERIFY(QDir().mkpath(g_root + QLatin1Char('/') + py::q(step["dir"].get<std::string>())));
            } else if (step.contains("file")) {
                QFile f(g_root + QLatin1Char('/') + py::q(step["file"].get<std::string>()));
                QVERIFY(f.open(QIODevice::WriteOnly));
                f.write(QByteArray(step["bytes"].get<int>(), '\0'));
            } else {
                const QString p = g_root + QLatin1Char('/') + py::q(step["json"].get<std::string>());
                QDir().mkpath(QFileInfo(p).path());
                QFile f(p);
                QVERIFY(f.open(QIODevice::WriteOnly));
                f.write(QByteArray::fromStdString(step["content"].dump(2)));
                f.close();
                QFile t(p);
                QVERIFY(t.open(QIODevice::ReadWrite));
                QVERIFY(t.setFileTime(QDateTime::fromSecsSinceEpoch(step["mtime"].get<qint64>()),
                                      QFileDevice::FileModificationTime));
            }
        }
        qputenv("AUTOTUNER_DATA_DIR", QDir::toNativeSeparators(g_root + QStringLiteral("/data")).toUtf8());
        qputenv("AUTOTUNER_MIGRATE_LEGACY", "1");
        qputenv("USERPROFILE", QDir::toNativeSeparators(g_root + QStringLiteral("/home")).toUtf8());
        qputenv("HOME", QDir::toNativeSeparators(g_root + QStringLiteral("/home")).toUtf8());
        for (const char *k : {"AUTOTUNER_CONTROL_API_ENABLED", "AUTOTUNER_CONTROL_API_PORT", "AUTOTUNER_CONTROL_API_KEY"})
            qunsetenv(k);
        resetForTests();
        QCOMPARE(autotuner::pyHome(), QDir::fromNativeSeparators(g_root + QStringLiteral("/home")));

        const auto fns = dispatch();
        const QString settingsPath = g_root + QStringLiteral("/data/autotuner_settings.json");
        int step = 0;
        for (const auto &entry : golden()["trace"]) {
            const Json &call = entry["call"];
            const QString fn = py::q(call[0].get<std::string>());
            Json args = Json::array();
            for (size_t i = 1; i < call.size(); ++i)
                args.push_back(call[i]);
            QVERIFY2(fns.contains(fn), qPrintable(QStringLiteral("no dispatcher for ") + fn));
            Json got = Json::object();
            try {
                got["result"] = norm(fns.value(fn)(args));
                Json &r = got["result"];
                if (r.is_object() && r.contains("control_api_token") && r["control_api_token"].is_string()
                    && r["control_api_token"].get<std::string>().size() == 43)
                    r["control_api_token"] = "<random:43>";
            } catch (const SettingsValueError &) {
                got = Json::object();
                got["raises"] = "ValueError";
            } catch (const SettingsIoError &) {
                got = Json::object();
                got["raises"] = "OSError";
            }
            const std::string where = "step " + std::to_string(step) + " " + call.dump();
            if (entry.contains("raises")) {
                QVERIFY2(got.contains("raises") && got["raises"] == entry["raises"], (where + " got " + got.dump()).c_str());
            } else {
                QVERIFY2(got.contains("result") && got["result"] == entry["result"],
                         (where + "\nexpected " + entry["result"].dump() + "\nactual   " + got.value("result", Json()).dump()).c_str());
            }
            if (entry.contains("bundle")) {
                QFile bf(arg(call, 1));
                QVERIFY2(bf.open(QIODevice::ReadOnly), (where + " bundle missing").c_str());
                const QByteArray bb = bf.readAll();
                const auto gotBundle = canonical(norm(Json::parse(bb.constData(), bb.constData() + bb.size())));
                const auto want = canonical(entry["bundle"]);
                QVERIFY2(gotBundle == want,
                         (where + "\nexpected bundle " + want.dump() + "\nactual bundle   " + gotBundle.dump()).c_str());
            }
            Json content(nullptr);
            QFile f(settingsPath);
            if (f.open(QIODevice::ReadOnly)) {
                const QByteArray b = f.readAll();
                content = norm(Json::parse(b.constData(), b.constData() + b.size()));
                if (content.contains("control_api_token") && content["control_api_token"].is_string()
                    && content["control_api_token"].get<std::string>().size() == 43)
                    content["control_api_token"] = "<random:43>";
            }
            QVERIFY2(content == entry["file"],
                     (where + "\nexpected file " + entry["file"].dump() + "\nactual file   " + content.dump()).c_str());
            ++step;
        }
        // Migration side effects.
        QStringList backups = QDir(g_root + QStringLiteral("/data/migrations")).entryList({QStringLiteral("*.json")});
        Json b = Json::array();
        for (QString &x : backups)
            b.push_back(py::s(x.section(QLatin1Char('-'), 0, 0)));
        QVERIFY2(b == golden()["migration_backups"], b.dump().c_str());
        QFile sf(g_root + QStringLiteral("/data/.migration-state.json"));
        QVERIFY(sf.open(QIODevice::ReadOnly));
        const QByteArray sb = sf.readAll();
        Json state = Json::parse(sb.constData(), sb.constData() + sb.size());
        Json sources = Json::object();
        for (auto it = state["sources"].begin(); it != state["sources"].end(); ++it)
            sources[norm(Json(it.key())).get<std::string>()] = "<sha256>";
        state["sources"] = sources;
        QVERIFY2(state == golden()["migration_state"], state.dump().c_str());
        // Byte layout: json.dump(indent=2, ensure_ascii=False).
        const Json &last = golden()["trace"].back()["file"];
        QCOMPARE(QString::fromStdString(last.dump(2, ' ', false)),
                 QString::fromStdString(golden()["layout_sample"].get<std::string>()));
        resetForTests();
    }

    // The process cache hands out immutable snapshots: readers on other
    // threads (benchmark worker, control API) keep theirs alive while a save
    // replaces the cache. Before, readers held a reference into the cache.
    void concurrentReadersDuringSaves()
    {
        QTemporaryDir dir;
        QVERIFY(dir.isValid());
        const QByteArray previous = qgetenv("AUTOTUNER_DATA_DIR");
        qputenv("AUTOTUNER_DATA_DIR", QDir::toNativeSeparators(dir.path()).toUtf8());
        resetForTests();
        QSet<QString> filler;
        for (int i = 0; i < 2000; ++i)
            filler.insert(QStringLiteral("C:/models/folder-%1/%2").arg(i).arg(QString(64, QLatin1Char('x'))));
        setModelTreeCollapsedPaths(filler);
        setThemeId(QStringLiteral("theme-start")); // readers may start before the first save below
        std::atomic<bool> stop{false};
        std::atomic<int> reads{0};
        std::atomic<int> bad{0};
        std::vector<std::thread> readers;
        for (int t = 0; t < 4; ++t)
            readers.emplace_back([&] {
                while (!stop) {
                    const QString theme = getThemeId();
                    if (!theme.isEmpty() && !theme.startsWith(QLatin1String("theme-")))
                        ++bad;
                    const Json all = listPerformanceRunResults();
                    if (!all.is_object())
                        ++bad;
                    ++reads;
                }
            });
        for (int i = 0; i < 60; ++i)
            setThemeId(QStringLiteral("theme-%1").arg(i));
        stop = true;
        for (auto &r : readers)
            r.join();
        QCOMPARE(bad.load(), 0);
        QVERIFY(reads.load() > 0);
        QCOMPARE(getThemeId(), QStringLiteral("theme-59"));
        qputenv("AUTOTUNER_DATA_DIR", previous);
        resetForTests();
    }
};

QTEST_GUILESS_MAIN(SettingsParityTest)
#include "test_settings.moc"
