#include "gguf/ModelEntry.h"

#include "gguf/ModelMetadata.h"
#include "gguf/ModelScanner.h"

#include <QDir>
#include <QFileInfo>
#include <QRegularExpression>

#include <cmath>

namespace autotuner::gguf {

namespace {
constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;

QString relativePath(const QString &path, const QString &root)
{
    if (root.isEmpty())
        return QDir::fromNativeSeparators(path);
    return QDir(root).relativeFilePath(path);
}
} // namespace

Json LoraAdapterSpec::toJson() const
{
    auto round4 = [](double v) { return std::round(v * 10000.0) / 10000.0; };
    return Json{{"path", py::s(QDir::toNativeSeparators(path))},
                {"filename", py::s(QFileInfo(path).fileName())},
                {"scale", round4(scale)},
                {"enabled", enabled},
                {"effective_scale", round4(effectiveScale())},
                {"active", isActive()}};
}

double ModelEntry::sizeGb() const
{
    return double(sizeBytes) / kGiB;
}

qint64 ModelEntry::readLazySizeBytes() const
{
    long long value = 0;
    if (const Json *v = py::get(metadata, "__read_lazy_tensor_bytes__"))
        value = py::toInt(*v).value_or(0);
    return std::max<qint64>(0, std::min<qint64>(sizeBytes, qint64(value)));
}

double ModelEntry::readLazySizeGb() const
{
    return double(readLazySizeBytes()) / kGiB;
}

double ModelEntry::placementSizeGb() const
{
    return double(std::max<qint64>(0, sizeBytes - readLazySizeBytes())) / kGiB;
}

long long ModelEntry::nLayers() const
{
    return layerCount(metadata);
}

long long ModelEntry::nativeContext() const
{
    return gguf::nativeContext(metadata);
}

QString ModelEntry::architecture() const
{
    return py::q(architectureOf(metadata));
}

bool ModelEntry::supportsRopeScale() const
{
    return gguf::supportsRopeScale(metadata);
}

bool ModelEntry::isHybrid() const
{
    return isHybridArchitecture(metadata);
}

bool ModelEntry::isDiffusion() const
{
    return isDiffusionArchitecture(metadata);
}

long long ModelEntry::nAttentionLayers() const
{
    return attentionLayerCount(metadata);
}

bool ModelEntry::supportsThinking() const
{
    return gguf::supportsThinking(metadata, py::s(name));
}

bool ModelEntry::supportsToolUse() const
{
    return gguf::supportsToolUse(metadata, py::s(name));
}

std::map<std::string, double> ModelEntry::recommendedSampling() const
{
    return sampling(metadata);
}

bool ModelEntry::hasEmbeddedMtp() const
{
    const bool hasMd = py::truthy(metadata);
    if (hasMd && (gguf::isStandaloneDrafter(metadata) || isMtpOnlyHead(metadata)))
        return false;
    if (hasMd && isDrafterArch(py::strip(py::lower(architectureOf(metadata)))))
        return false;
    if (hasMd && gguf::hasEmbeddedMtp(metadata))
        return true;
    if (hasMd) {
        const Json *scan = py::get(metadata, "__mtp_scan__");
        if (scan != nullptr && scan->is_string() && scan->get<std::string>() == "absent")
            return false;
    }
    if (naming::isDraftFilename(name, sizeBytes))
        return false;
    static const QRegularExpression re(QStringLiteral("(?:^|[-_.])mtp(?:[-_.]|$)"),
                                       QRegularExpression::CaseInsensitiveOption);
    return re.match(name).hasMatch();
}

bool ModelEntry::isStandaloneDrafter() const
{
    return gguf::isStandaloneDrafter(metadata) || isMtpOnlyHead(metadata);
}

bool ModelEntry::isDflash2Drafter() const
{
    if (architecture().toLower().trimmed() != QLatin1String("dflash"))
        return false;
    auto t = [&](const char *key) {
        const Json *v = py::get(metadata, key);
        return v != nullptr && py::truthy(*v);
    };
    return t("dflash.conv_kernel_size") && t("dflash.conv_group_size") && t("dflash.selector_rank")
           && t("dflash.selector_top_k");
}

bool ModelEntry::isLilicorrDrafter() const
{
    if (architecture().toLower().trimmed() != QLatin1String("dflash"))
        return false;
    const Json *v = py::get(metadata, "lilicorr.candidate_topk");
    const Json value = (v == nullptr || !py::truthy(*v)) ? Json(0) : *v;
    auto n = py::toInt(value);
    return n && *n > 0;
}

std::optional<QString> ModelEntry::drafterSpecType() const
{
    if (!py::truthy(metadata))
        return std::nullopt;
    const std::string arch = py::strip(py::lower(architectureOf(metadata)));
    if (py::endsWith(arch, "-assistant") || py::endsWith(arch, "_assistant"))
        return QStringLiteral("mtp");
    if (arch == "eagle3")
        return QStringLiteral("eagle3");
    static const QRegularExpression dspark(QStringLiteral("(?:^|[-_.])dspark(?:[-_.]|$)"),
                                           QRegularExpression::CaseInsensitiveOption);
    if (arch == "dspark") {
        return QStringLiteral("dspark");
    }
    if (arch == "dflash") {
        const Json *scan = py::get(metadata, "__dspark_scan__");
        const bool found = scan != nullptr && scan->is_string() && scan->get<std::string>() == "found";
        if (found)
            return QStringLiteral("dspark");
        // 5.7.2: a complete tensor scan wins over the file name. llama.cpp
        // detects VARIANT_DSPARK only from markov_w1.weight, so a plain DFlash
        // checkpoint renamed "dspark-..." stays dflash.
        const Json *complete = py::get(metadata, "__tensor_scan_complete__");
        const bool scanComplete = complete != nullptr && complete->is_boolean() && complete->get<bool>();
        if (!scanComplete && dspark.match(name).hasMatch())
            return QStringLiteral("dspark");
        return QStringLiteral("dflash");
    }
    return std::nullopt;
}

Json ModelEntry::toJson(const QString &relativeTo) const
{
    auto rel = [&](const QString &p) { return py::s(relativePath(p, relativeTo)); };
    auto relList = [&](const QStringList &list) {
        Json arr = Json::array();
        for (const QString &p : list)
            arr.push_back(rel(p));
        return arr;
    };
    Json out = Json::object();
    out["path"] = rel(path);
    out["name"] = py::s(name);
    out["group"] = py::s(group);
    out["size_bytes"] = sizeBytes;
    out["mmproj"] = mmproj ? Json(rel(*mmproj)) : Json(nullptr);
    out["mmproj_candidates"] = relList(mmprojCandidates);
    out["draft"] = draft ? Json(rel(*draft)) : Json(nullptr);
    out["folder_mmprojs"] = relList(folderMmprojs);
    out["folder_drafts"] = relList(folderDrafts);
    if (ple)
        out["ple"] = rel(*ple);
    if (pleShard)
        out["ple_shard"] = rel(*pleShard);
    const std::pair<const char *, const QStringList *> sidecars[] = {{"ple_candidates", &pleCandidates},
                                                                      {"folder_ple_shards", &folderPleShards},
                                                                      {"lora_candidates", &loraCandidates},
                                                                      {"folder_loras", &folderLoras}};
    for (const auto &[key, list] : sidecars)
        if (!list->isEmpty())
            out[key] = relList(*list);
    out["part_paths"] = relList(partPaths);
    out["architecture"] = py::s(architecture());
    out["n_layers"] = nLayers();
    out["native_context"] = nativeContext();
    out["n_attention_layers"] = nAttentionLayers();
    out["is_hybrid"] = isHybrid();
    out["is_diffusion"] = isDiffusion();
    out["supports_rope_scale"] = supportsRopeScale();
    out["supports_thinking"] = supportsThinking();
    out["supports_tool_use"] = supportsToolUse();
    out["has_embedded_mtp"] = hasEmbeddedMtp();
    out["is_standalone_drafter"] = isStandaloneDrafter();
    out["drafter_spec_type"] = drafterSpecType() ? Json(py::s(*drafterSpecType())) : Json(nullptr);
    out["read_lazy_size_bytes"] = readLazySizeBytes();
    Json samplingJson = Json::object();
    for (const auto &[k, v] : recommendedSampling())
        samplingJson[k] = v;
    out["recommended_sampling"] = samplingJson;
    return out;
}

} // namespace autotuner::gguf
