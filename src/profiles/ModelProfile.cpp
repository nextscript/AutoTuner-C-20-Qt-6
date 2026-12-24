#include "profiles/ModelProfile.h"

#include "profiles/YamlJson.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>

#include <algorithm>
#include <stdexcept>

namespace autotuner::profiles {

const QStringList kValidNgramMethods = {
    QStringLiteral("ngram-mod"),    QStringLiteral("ngram-map-k"), QStringLiteral("ngram-map-k4v"),
    QStringLiteral("ngram-simple"), QStringLiteral("ngram-cache"),
};

namespace {

// Raised where the Python constructor call raises TypeError/ValueError.
struct FieldError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

const Json *field(const Json &data, const char *key)
{
    return py::get(data, key);
}

// int(data.get(key, dflt))  - a present None raises TypeError.
long long intField(const Json &data, const char *key, long long dflt)
{
    const Json *v = field(data, key);
    if (v == nullptr)
        return dflt;
    auto n = py::toInt(*v);
    if (!n)
        throw FieldError(std::string("invalid integer for ") + key);
    return *n;
}

double floatField(const Json &data, const char *key, double dflt)
{
    const Json *v = field(data, key);
    if (v == nullptr)
        return dflt;
    auto f = py::toFloat(*v);
    if (!f)
        throw FieldError(std::string("invalid float for ") + key);
    return *f;
}

// str(data.get(key, dflt))
QString strField(const Json &data, const char *key, const QString &dflt)
{
    const Json *v = field(data, key);
    if (v == nullptr)
        return dflt;
    return py::q(py::str(*v));
}

// str(data.get(key, "") or "")
QString strOrEmptyField(const Json &data, const char *key)
{
    const Json *v = field(data, key);
    return v == nullptr ? QString() : py::q(py::strOrEmpty(*v));
}

// Python iteration over (data.get(key) or []) for list / dict / str values.
std::vector<Json> iterate(const Json *v)
{
    std::vector<Json> out;
    if (v == nullptr || !py::truthy(*v))
        return out;
    if (v->is_array()) {
        for (const auto &x : *v)
            out.push_back(x);
    } else if (v->is_object()) {
        for (auto it = v->begin(); it != v->end(); ++it)
            out.push_back(Json(it.key()));
    } else if (v->is_string()) {
        for (const QChar c : py::q(v->get<std::string>()))
            out.push_back(Json(py::s(QString(c))));
    } else {
        throw FieldError("value is not iterable");
    }
    return out;
}

QString validateNgramMethod(const QString &value, const QString &ymlName, QStringList &warnings)
{
    const QString v = value.toLower().trimmed();
    if (!kValidNgramMethods.contains(v)) {
        warnings << QStringLiteral("[AutoTuner] %1: unknown ngram_method '%2', falling back to 'ngram-mod'. Valid: %3")
                        .arg(ymlName, value, kValidNgramMethods.join(QStringLiteral(", ")));
        return QStringLiteral("ngram-mod");
    }
    return v;
}

bool pathLessCaseAware(const QString &a, const QString &b)
{
#ifdef Q_OS_WIN
    return a.toLower() < b.toLower();
#else
    return a < b;
#endif
}

Json listToJson(const QStringList &list)
{
    Json arr = Json::array();
    for (const QString &s : list)
        arr.push_back(py::s(s));
    return arr;
}

} // namespace

ModelProfile builtinDefaultProfile()
{
    ModelProfile p;
    p.displayName = QStringLiteral("builtin-default");
    p.maxContext = 8192;
    p.sampling = Json::object();
    p.sampling["temperature"] = 0.7;
    p.sampling["top_k"] = 40;
    p.sampling["top_p"] = 0.9;
    p.sampling["min_p"] = 0.05;
    p.sampling["repeat_penalty"] = 1.05;
    return p;
}

LoadResult loadProfiles(const QString &settingsDir)
{
    LoadResult result;
    const QDir dir(settingsDir);
    if (!dir.exists())
        return result;
    QDir::Filters filters = QDir::Files | QDir::Hidden;
#ifndef Q_OS_WIN
    filters |= QDir::CaseSensitive;
#endif
    QStringList files;
    for (const QFileInfo &fi : dir.entryInfoList({QStringLiteral("*.yaml")}, filters))
        files << fi.absoluteFilePath();
    for (const QFileInfo &fi : dir.entryInfoList({QStringLiteral("*.yml")}, filters))
        files << fi.absoluteFilePath();
    std::stable_sort(files.begin(), files.end(), pathLessCaseAware);

    for (const QString &path : files) {
        const QFileInfo info(path);
        const QString ymlName = info.fileName();
        QFile file(path);
        if (!file.open(QIODevice::ReadOnly)) {
            result.warnings << QStringLiteral("[AutoTuner] Warning: failed to load %1: %2").arg(ymlName, file.errorString());
            continue;
        }
        QByteArray bytes = file.readAll();
        if (bytes.startsWith("\xEF\xBB\xBF"))
            bytes.remove(0, 3);
        std::string yamlError;
        auto parsed = parseYaml(bytes.toStdString(), &yamlError);
        if (!parsed) {
            result.warnings << QStringLiteral("[AutoTuner] Warning: failed to load %1: %2")
                                   .arg(ymlName, QString::fromStdString(yamlError));
            continue;
        }
        Json data = parsed->is_null() ? Json::object() : *parsed;
        if (!py::truthy(data))
            data = Json::object();
        if (!data.is_object()) {
            result.warnings << QStringLiteral("[AutoTuner] Warning: %1 is not a mapping; skipped.").arg(ymlName);
            continue;
        }
        for (const char *listKey : {"patterns", "arch_fallback"}) {
            if (const Json *v = py::get(data, listKey); v != nullptr && v->is_string())
                data[listKey] = Json::array({*v});
        }

        try {
            ModelProfile p;
            {
                const Json *s = field(data, "sampling");
                p.sampling = (s != nullptr && py::truthy(*s) && s->is_object()) ? *s : Json::object();
            }
            QStringList extra;
            {
                const Json *e = field(data, "extra_args");
                if (e != nullptr && py::truthy(*e) && e->is_array())
                    for (const auto &x : *e)
                        extra << py::q(py::str(x));
            }
            QStringList markers;
            {
                const Json *m = field(data, "required_runtime_markers");
                if (m != nullptr && py::truthy(*m) && m->is_array())
                    for (const auto &x : *m) {
                        const QString t = py::q(py::str(x)).trimmed();
                        if (!t.isEmpty())
                            markers << t.toLower();
                    }
            }
            {
                const Json *f = field(data, "flash_attn");
                if (f == nullptr || f->is_null()) {
                    p.flashAttn.reset();
                } else if (f->is_boolean()) {
                    p.flashAttn = f->get<bool>();
                } else if (f->is_number_integer() || f->is_number_unsigned()) {
                    const long long n = py::toInt(*f).value_or(-1);
                    if (n == 0 || n == 1)
                        p.flashAttn = n == 1;
                } else if (f->is_string()) {
                    const QString s = py::q(f->get<std::string>()).trimmed().toLower();
                    if (s == QLatin1String("on") || s == QLatin1String("true") || s == QLatin1String("yes")
                        || s == QLatin1String("1"))
                        p.flashAttn = true;
                    else if (s == QLatin1String("off") || s == QLatin1String("false") || s == QLatin1String("no")
                             || s == QLatin1String("0"))
                        p.flashAttn = false;
                }
            }
            {
                const Json *m = field(data, "min_llama_build");
                const Json value = (m == nullptr || !py::truthy(*m)) ? Json(0) : *m;
                if (auto n = py::toInt(value)) {
                    p.minLlamaBuild = std::max<long long>(0, *n);
                } else {
                    result.warnings
                        << QStringLiteral("[AutoTuner] %1: invalid min_llama_build; ignoring build gate.").arg(ymlName);
                    p.minLlamaBuild = 0;
                }
            }
            {
                const Json *r = field(data, "rope_scale");
                Json cfg = (r != nullptr && py::truthy(*r) && r->is_object()) ? *r : Json::object();
                const Json *en = py::get(cfg, "enabled");
                p.ropeScaleEnabled = en != nullptr && py::truthy(*en);
                const long long maxCtx = intField(cfg, "max_context", 0);
                p.ropeScaleMaxCtx = maxCtx > 0 ? maxCtx : 1048576;
                p.ropeScaleFactor = floatField(cfg, "scale_factor", 4.0);
            }
            {
                QString target = strOrEmptyField(data, "performance_target").toLower().trimmed();
                static const QStringList known = {QStringLiteral("safe"), QStringLiteral("balanced"),
                                                  QStringLiteral("throughput"), QStringLiteral("low_vram"), QString()};
                if (!known.contains(target)) {
                    result.warnings << QStringLiteral("[AutoTuner] %1: unknown performance_target '%2', ignoring "
                                                      "(using global default).")
                                           .arg(ymlName, target);
                    target.clear();
                }
                p.performanceTarget = target;
            }
            {
                QString runner = strOrEmptyField(data, "runner").toLower().trimmed();
                static const QStringList known = {QString(), QStringLiteral("llama-server"),
                                                  QStringLiteral("llama-diffusion-cli"),
                                                  QStringLiteral("llama-diffusion-gemma-server")};
                if (!known.contains(runner)) {
                    result.warnings << QStringLiteral("[AutoTuner] %1: unknown runner '%2', ignoring (using llama-server).")
                                           .arg(ymlName, runner);
                    runner.clear();
                }
                p.runner = runner;
            }
            {
                const Json *d = field(data, "diffusion");
                p.diffusion = (d != nullptr && py::truthy(*d) && d->is_object()) ? *d : Json::object();
            }

            p.displayName = strField(data, "display_name", info.completeBaseName());
            for (const auto &x : iterate(field(data, "patterns")))
                p.patterns << py::q(py::str(x)).toLower();
            for (const auto &x : iterate(field(data, "arch_fallback")))
                p.archFallback << py::q(py::str(x)).toLower();
            p.maxContext = intField(data, "max_context", 8192);
            if (const Json *cap = py::get(data, "cap_auto_context"))
                p.capAutoContext = py::truthy(*cap);
            p.recommendedKvQuant = strField(data, "recommended_kv_quant", QStringLiteral("q8_0"));
            p.requiredRuntimeMarkers = markers;
            p.runtimeBlockReason = strOrEmptyField(data, "runtime_block_reason").trimmed();
            {
                const Json *a = field(data, "arch_authoritative");
                p.archAuthoritative = a != nullptr && py::truthy(*a);
                const Json *d = field(data, "auto_draft");
                p.autoDraft = d == nullptr || py::truthy(*d);
            }
            p.extraArgs = extra;
            p.notes = strOrEmptyField(data, "notes");
            p.sourceFile = ymlName;
            {
                const Json *sb = field(data, "server_binary");
                if (sb != nullptr && py::truthy(*sb))
                    p.serverBinary = py::q(py::str(*sb));
            }
            p.draftMax = intField(data, "draft_max", 16);
            p.draftPMin = floatField(data, "draft_p_min", 0.75);
            {
                const Json *nm = field(data, "ngram_method");
                QString raw = QStringLiteral("ngram-mod");
                if (nm != nullptr && py::truthy(*nm))
                    raw = py::q(py::str(*nm));
                p.ngramMethod = validateNgramMethod(raw, ymlName, result.warnings);
            }
            p.ngramNMatch = intField(data, "ngram_n_match", 24);
            p.ngramNMin = intField(data, "ngram_n_min", 48);
            p.ngramNMax = intField(data, "ngram_n_max", 64);
            p.ngramK4vSizeN = intField(data, "ngram_k4v_size_n", 16);
            p.ngramK4vSizeM = intField(data, "ngram_k4v_size_m", 24);
            p.ngramK4vMinHits = intField(data, "ngram_k4v_min_hits", 1);
            result.profiles << p;
        } catch (const FieldError &e) {
            result.warnings << QStringLiteral("[AutoTuner] Warning: failed to load %1: %2")
                                   .arg(ymlName, QString::fromStdString(e.what()));
        }
    }
    return result;
}

ModelProfile matchProfile(const QString &modelName, const QList<ModelProfile> &profiles, const QString &arch)
{
    const QString nameLower = modelName.toLower();
    const QString archLower = arch.toLower().trimmed();
    const ModelProfile *best = nullptr;
    qsizetype bestLen = -1;
    const ModelProfile *fallback = nullptr;

    for (const auto &p : profiles) {
        if (p.patterns.isEmpty()) {
            if (fallback == nullptr && p.archFallback.isEmpty())
                fallback = &p;
            continue;
        }
        for (const QString &pat : p.patterns) {
            if (!pat.isEmpty() && nameLower.contains(pat) && pat.size() > bestLen) {
                best = &p;
                bestLen = pat.size();
            }
        }
    }

    if (!archLower.isEmpty()) {
        for (const auto &p : profiles)
            if (!p.runtimeBlockReason.isEmpty() && p.archFallback.contains(archLower))
                return p;
    }

    if (best != nullptr) {
        if (!best->runtimeBlockReason.isEmpty())
            return *best;
        if (!best->requiredRuntimeMarkers.isEmpty() && !archLower.isEmpty() && !best->archFallback.contains(archLower)) {
            for (const auto &p : profiles)
                if (p.archFallback.contains(archLower))
                    return p;
        }
        if (!archLower.isEmpty() && !best->archFallback.contains(archLower)) {
            for (const auto &p : profiles)
                if (p.archAuthoritative && p.archFallback.contains(archLower))
                    return p;
        }
        return *best;
    }

    if (!archLower.isEmpty()) {
        for (const auto &p : profiles)
            if (p.archFallback.contains(archLower))
                return p;
    }
    return fallback != nullptr ? *fallback : builtinDefaultProfile();
}

Json ModelProfile::toJson() const
{
    Json o = Json::object();
    o["display_name"] = py::s(displayName);
    o["patterns"] = listToJson(patterns);
    o["arch_fallback"] = listToJson(archFallback);
    o["max_context"] = maxContext;
    o["cap_auto_context"] = capAutoContext;
    o["sampling"] = sampling;
    o["recommended_kv_quant"] = py::s(recommendedKvQuant);
    o["flash_attn"] = flashAttn ? Json(*flashAttn) : Json(nullptr);
    o["min_llama_build"] = minLlamaBuild;
    o["required_runtime_markers"] = listToJson(requiredRuntimeMarkers);
    o["runtime_block_reason"] = py::s(runtimeBlockReason);
    o["arch_authoritative"] = archAuthoritative;
    o["auto_draft"] = autoDraft;
    o["extra_args"] = listToJson(extraArgs);
    o["notes"] = py::s(notes);
    o["source_file"] = sourceFile ? Json(py::s(*sourceFile)) : Json(nullptr);
    o["server_binary"] = serverBinary ? Json(py::s(*serverBinary)) : Json(nullptr);
    o["draft_max"] = draftMax;
    o["draft_p_min"] = draftPMin;
    o["ngram_method"] = py::s(ngramMethod);
    o["ngram_n_match"] = ngramNMatch;
    o["ngram_n_min"] = ngramNMin;
    o["ngram_n_max"] = ngramNMax;
    o["ngram_k4v_size_n"] = ngramK4vSizeN;
    o["ngram_k4v_size_m"] = ngramK4vSizeM;
    o["ngram_k4v_min_hits"] = ngramK4vMinHits;
    o["rope_scale_enabled"] = ropeScaleEnabled;
    o["rope_scale_max_ctx"] = ropeScaleMaxCtx;
    o["rope_scale_factor"] = ropeScaleFactor;
    o["performance_target"] = py::s(performanceTarget);
    o["runner"] = py::s(runner);
    o["diffusion"] = diffusion;
    return o;
}

} // namespace autotuner::profiles
