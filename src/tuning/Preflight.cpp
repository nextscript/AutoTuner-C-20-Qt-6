#include "tuning/Preflight.h"

#include "gguf/MetadataCache.h"
#include "gguf/ModelMetadata.h"
#include "llama/LlamaRuntime.h"
#include "tuning/CommandFlags.h"
#include "tuning/KvMath.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QHash>
#include <QMap>
#include <QMutex>
#include <QMutexLocker>
#include <QRegularExpression>
#include <QSet>

#include <algorithm>
#include <set>

namespace autotuner::tuning {

namespace {

using gguf::ModelEntry;
using RE = QRegularExpression;
constexpr auto CI = QRegularExpression::CaseInsensitiveOption;

constexpr int kBrokenNextnBuildStart = 10741;
constexpr int kFixedNextnBuild = 10749;
constexpr int kNemotronLatentMtpBuild = 11025;
constexpr int kMinQwen4expMtpBuild = 11330;
// Legacy qwen4exp preview MTP (Qwen3.8-Flash-Next, tokenizer.ggml.pre != "qwen4") still aborts with
// GGML_ASSERT(buffer) at draft context init through b13604. Official Qwen4 GGUFs
// (tokenizer.ggml.pre == "qwen4") were live-verified on b12977 and keep embedded draft-mtp.
constexpr int kQwen4expMtpHeadVerifiedBuild = 13604;
// External PLE / n-gram shards via --ple / --shard: b12233 (PR #31185).
constexpr int kMinPleShardBuild = 12233;
// Official Qwen4 on the shared qwen4exp loader incl. dense FFN layers (n_expert == 0): b12969 (PR #33626).
constexpr int kMinQwen4Build = 12969;
constexpr int kMinMainlinePrismHadamardBuild = 11556;
// b12884 (PR #33387) allows prism.hadamard on lfm3 (and its shortconv projections).
constexpr int kMinLfm3PrismHadamardBuild = 12884;
// b13323 (PR #34647) allows prism.hadamard on qwen4exp (including the fused attn_qkv_gate).
constexpr int kMinQwen4expPrismHadamardBuild = 13323;
// b13279 (PR #29672) merged PTQ1_0 ternary group-128 (GGML_TYPE_PTQ1_0 = 143,
// GGML_FTYPE_MOSTLY_PTQ1_0 = 129, loader name "PTQ1_0 - 1.75 bpw ternary") into mainline (CPU backend).
constexpr int kMinMainlinePtq10Build = 13279;
constexpr int kPtq10TensorType = 143;
const QString kPtq10LoaderMarker = QStringLiteral("PTQ1_0 - 1.75 bpw");
// Spark 2.5 / X2.6 DSpark drafts with fc_norm.weight: b13178 (PR #34316).
constexpr int kMinSpark25DsparkBuild = 13178;
// Qwen4-35B-A3B DFlash2 drafts with dflash.target_feature_tap = "attn_input": b13382 (PR #33695).
constexpr int kMinQwen4DflashAttnTapBuild = 13382;
// GLM-5.3-Flash (glm5-next) embedded MTP: b11474 (PR #29928); text + glm5v vision: b11279 (PR #27773).
constexpr int kMinGlm5NextMtpBuild = 11474;
// Apertus v1.5 apertus.vocab_size_out: b12898 (PR #32880).
constexpr int kMinApertusV15Build = 12898;
// JetBrains Mellum 2.1 MTP (embedded or standalone head): b11695 (PR #30612).
constexpr int kMinMellumMtpBuild = 11695;
// NemoChonk built-in MTP block: b13448 (PR #35052); the architecture itself: b13444 (PR #35028).
constexpr int kMinNemochonkMtpBuild = 13448;
constexpr int kMinMainlineKolibriBuild = 11709;
constexpr int kHobKolibriGatingFunc = 5;
constexpr int kMinClefVisionBuild = 11418;
constexpr int kMinLilicorrBuild = 11668;
// Inkling 2 / Inkling 2 Mini DSpark drafters with dflash.has_markov_context: b12720 (PR #32218).
constexpr int kMinInkling2DsparkBuild = 12720;
// Inkling 2 Mini DFlash2 drafters with dflash.selector_softcap_after_correction: b12785 (PR #33073).
constexpr int kMinInkling2Dflash2Build = 12785;
// Multi-stream DFlash drafters (dflash.target_hidden_size != embedding_length): mainline dflash.cpp
// ignores target_hidden_size and aborts on fc.weight (reproduced through b13604).
constexpr int kDflashTargetHiddenSizeVerifiedBuild = 13604;
constexpr int kMinGemmaDflashBuild = 11132;
constexpr int kMinMimo2MtpSidecarBuild = 11195;
constexpr int kMinLing3VlBuild = 11156;
constexpr int kMinMainlineDflash2Build = 10658;
constexpr int kDflashEmbdAsHeadStart = 11132;
constexpr int kDflashEmbdAsHeadStop = 11512;

const QString kPrismHadamardMarker = QStringLiteral("prism.hadamard");
const QString kRocmfpxMarker = QStringLiteral("rocmfp");
const QString kEschaMarker = QStringLiteral("escha_lut");

QString s(const Json *v)
{
    return v == nullptr ? QString() : py::q(py::strOrEmpty(*v));
}

QString archOf(const Json &md)
{
    return s(py::get(md, "general.architecture")).trimmed();
}

QString fileNameOf(const QString &path)
{
    return QFileInfo(path).fileName();
}

struct BuildFloor {
    int build;
    const char *pr;
};

const QMap<QString, BuildFloor> &decisionTypeMinBuild()
{
    static const QMap<QString, BuildFloor> m = {
        {QStringLiteral("openjev"), {11361, "PR #29818"}},
        {QStringLiteral("lev"), {11361, "PR #29818"}},
        {QStringLiteral("laya"), {11361, "PR #29818"}},
        {QStringLiteral("kev"), {11361, "PR #29818"}},
        {QStringLiteral("nimble"), {11364, "PR #29844"}},
        {QStringLiteral("clef"), {11371, "PR #29831"}},
        {QStringLiteral("pplx-decider"), {11447, "PR #30044"}},
        {QStringLiteral("lfm2-d1"), {11483, "PR #30110"}},
        {QStringLiteral("lfm2-d1-omni"), {11488, "PR #30114"}},
        {QStringLiteral("vllm-decision2"), {11571, "PR #30378"}},
        {QStringLiteral("vllm-d3"), {11577, "PR #30383/#30408"}},
        {QStringLiteral("granite-switch"), {11707, "PR #30676/#30693"}},
        {QStringLiteral("h2o-lightning"), {11773, "PR #30361"}},
        {QStringLiteral("openbmb-minicpm-ocr-jev"), {11928, "PR #30980"}},
        {QStringLiteral("lfm3-d1"), {11945, "PR #31275"}},
        {QStringLiteral("lfm3-d1-omni"), {11945, "PR #31275"}},
        {QStringLiteral("cloudflare-clef-omni"), {12920, "PR #33354"}},
        {QStringLiteral("nvidia-nemotron-decision"), {13205, "PR #33620"}},
    };
    return m;
}

const QMap<QString, QString> &forkOnlyDecisionTypes()
{
    static const QMap<QString, QString> m = {
        {QStringLiteral("decision2"), QStringLiteral("github.com/Xunzhuo/llama.cpp (branch decision2-gguf)")},
    };
    return m;
}

const QMap<QString, BuildFloor> &mmprojProjectorMinBuild()
{
    static const QMap<QString, BuildFloor> m = {
        {QStringLiteral("glm5v"), {11279, "PR #27773"}},
        {QStringLiteral("minicpmv4_7"), {11551, "PR #29416"}},
        {QStringLiteral("nemotron_omni"), {11668, "PR #30520"}},
        {QStringLiteral("muse-spark-audio"), {11671, "PR #30616"}},
        {QStringLiteral("voxtral_rt"), {11675, "PR #30629"}},
        {QStringLiteral("sensenova_u1"), {11801, "PR #28919"}},
        {QStringLiteral("minicpm_ocr_1_0"), {11826, "PR #30979"}},
        {QStringLiteral("soprano"), {11850, "PR #28607"}},
        {QStringLiteral("deepseek41v"), {11870, "PR #31086"}},
        {QStringLiteral("lfm3vl"), {11938, "PR #31252"}},
        {QStringLiteral("lfm3a"), {11941, "PR #31257"}},
        {QStringLiteral("lfm3a_gen"), {11941, "PR #31257"}},
        {QStringLiteral("nemotron_transcribe"), {12087, "PR #31471"}},
        {QStringLiteral("chatterbox"), {12097, "PR #30993"}},
        {QStringLiteral("chatterbox_spkenc"), {12097, "PR #30993"}},
        {QStringLiteral("drama3_gen"), {12116, "PR #31613"}},
        {QStringLiteral("magevl"), {12192, "PR #31819"}},
        {QStringLiteral("kimik31"), {12259, "PR #31980"}},
        {QStringLiteral("inkling2v"), {12406, "PR #32217"}},
        {QStringLiteral("zonos3_gen"), {12424, "PR #32020"}},
        {QStringLiteral("zonos3_spkenc"), {12424, "PR #32020"}},
        {QStringLiteral("higgs_audio"), {12426, "PR #32329"}},
        {QStringLiteral("vibevoice_asr"), {12426, "PR #32329"}},
        {QStringLiteral("fish_s2_gen"), {12452, "PR #32330"}},
        {QStringLiteral("fish_s2_spkenc"), {12452, "PR #32330"}},
        {QStringLiteral("yue2_gen"), {12458, "PR #32369"}},
        {QStringLiteral("minimax_music3_gen"), {12479, "PR #32435"}},
        {QStringLiteral("kokoro"), {12494, "PR #32413"}},
        {QStringLiteral("tiny_voca"), {12497, "PR #32427"}},
        {QStringLiteral("voxcpm2_gen"), {12531, "PR #32443"}},
        {QStringLiteral("voxcpm2_spkenc"), {12531, "PR #32443"}},
        {QStringLiteral("moshi"), {12619, "PR #32491"}},
        {QStringLiteral("moshi_gen"), {12619, "PR #32491"}},
        {QStringLiteral("hy_v4_flash"), {12755, "PR #32960"}},
        {QStringLiteral("cohere_asr_v2"), {13189, "PR #34034"}},
        {QStringLiteral("reverb_gen"), {13289, "PR #34638"}},
        {QStringLiteral("reverb_spkenc"), {13289, "PR #34638"}},
        {QStringLiteral("fish_rt_a"), {13319, "PR #34738"}},
        {QStringLiteral("muse-glimmer-1.5"), {13489, "PR #35153"}},
    };
    return m;
}

const QMap<QString, BuildFloor> &archMinBuild()
{
    static const QMap<QString, BuildFloor> m = {
        {QStringLiteral("muse-spark"), {11671, "PR #30616"}},
        {QStringLiteral("beam"), {11701, "PR #30670"}},
        {QStringLiteral("sensenova_u1"), {11801, "PR #28919"}},
        {QStringLiteral("flint"), {11803, "PR #30928"}},
        {QStringLiteral("deepseek41"), {11870, "PR #31086"}},
        {QStringLiteral("lfm3"), {11938, "PR #31252"}},
        {QStringLiteral("limite"), {11988, "PR #29433"}},
        {QStringLiteral("mistral-large4"), {11998, "PR #31376"}},
        {QStringLiteral("clover_moe"), {12060, "PR #31306"}},
        {QStringLiteral("metis16"), {12089, "PR #31134"}},
        {QStringLiteral("xing4_0"), {12156, "PR #31589"}},
        {QStringLiteral("ricursive"), {12158, "PR #31692"}},
        {QStringLiteral("kimi-k31"), {12180, "PR #31779"}},
        {QStringLiteral("inkling2"), {12406, "PR #32217"}},
        {QStringLiteral("zonos3"), {12424, "PR #32020"}},
        {QStringLiteral("kokoro"), {12494, "PR #32413"}},
        {QStringLiteral("tiny-voca"), {12497, "PR #32427"}},
        {QStringLiteral("zaya1"), {12519, "PR #32071"}},
        {QStringLiteral("domynedge"), {12568, "PR #32559"}},
        {QStringLiteral("inkling2_loop"), {12600, "PR #32694"}},
        {QStringLiteral("moshi"), {12619, "PR #32491"}},
        {QStringLiteral("hy_v4_flash"), {12755, "PR #32960"}},
        {QStringLiteral("minicpm5_moe"), {12847, "PR #32644"}},
        {QStringLiteral("clef-omni"), {12920, "PR #33354"}},
        {QStringLiteral("ergo"), {12938, "PR #33485"}},
        {QStringLiteral("bienenelfe1"), {13172, "PR #34301"}},
        {QStringLiteral("cohere_asr_v2"), {13189, "PR #34034"}},
        {QStringLiteral("clef2"), {13276, "PR #34533"}},
        {QStringLiteral("aion"), {13433, "PR #34205"}},
        {QStringLiteral("nemochonk"), {13444, "PR #35028"}},
        {QStringLiteral("quark"), {13559, "PR #34041"}}, // 5.8.8 (upstream 5.8.5)
        {QStringLiteral("glm5-next"), {11279, "PR #27773"}},
    };
    return m;
}

const QMap<QString, BuildFloor> &tokenizerModelMinBuild()
{
    static const QMap<QString, BuildFloor> m = {{QStringLiteral("plamo3"), {11455, "PR #30045"}}};
    return m;
}

// tokenizer.ggml.pre names a build must know before it can load the vocabulary (b12969 / PR #33626
// added the tiktoken-style qwen4 pre-tokenizer with ignore_merges for Qwen4 on qwen4exp).
const QMap<QString, BuildFloor> &tokenizerPreMinBuild()
{
    static const QMap<QString, BuildFloor> m = {{QStringLiteral("qwen4"), {12969, "PR #33626"}},
                                                {QStringLiteral("bilge"), {13192, "PR #34408"}}};
    return m;
}

// --- PrismML ------------------------------------------------------------------

const QMap<int, std::pair<QString, QString>> &prismForkTensorTypes()
{
    static const QMap<int, std::pair<QString, QString>> m = {
        // PTQ1_0 (143) is mainline from b13279 (PR #29672) and checked by ptq10BlockReason.
        {142, {QStringLiteral("PQ2_0"), QStringLiteral("PQ2_0 - 2.13 bpw")}},
    };
    return m;
}

std::optional<long long> fileType(const Json &md)
{
    const Json *v = py::get(md, "general.file_type");
    if (v == nullptr)
        return std::nullopt;
    return py::toInt(*v);
}

QList<int> prismForkTensorTypeIds(const Json &md)
{
    std::set<int> seen;
    const Json *raw = py::get(md, "__ggml_types__");
    const bool rawTruthy = raw != nullptr && py::truthy(*raw);
    if (rawTruthy && raw->is_array()) {
        for (const auto &v : *raw)
            if (auto id = py::toInt(v); id && prismForkTensorTypes().contains(int(*id)))
                seen.insert(int(*id));
    }
    if (!rawTruthy) {
        static const QMap<int, int> fileTypes = {{141, 142}, {142, 142}};
        if (auto ft = fileType(md); ft && fileTypes.contains(int(*ft)))
            seen.insert(fileTypes.value(int(*ft)));
    }
    return QList<int>(seen.begin(), seen.end());
}

// _model_uses_ptq1_0: GGML_TYPE_PTQ1_0 (143) among the tensor types or PTQ1_0 file type (129/143).
bool modelUsesPtq10(const Json &md)
{
    if (const Json *raw = py::get(md, "__ggml_types__"); raw != nullptr && raw->is_array())
        for (const auto &v : *raw)
            if (auto id = py::toInt(v); id && *id == kPtq10TensorType)
                return true;
    const auto ft = fileType(md);
    return ft && (*ft == 129 || *ft == 143);
}

// _ptq1_0_block_reason: PTQ1_0 needs mainline b13279+ or the PrismML fork.
QString ptq10BlockReason(const ModelEntry &model, const QString &binary, const RuntimeProbe &probe)
{
    if (!modelUsesPtq10(model.metadata))
        return {};
    if (probe.hasMarkers(binary, {kPtq10LoaderMarker}))
        return {};
    const auto detected = probe.buildNumber(binary);
    if (detected && *detected >= kMinMainlinePtq10Build)
        return {};
    const QString verText = detected ? QStringLiteral(" (selected binary reports b%1)").arg(*detected) : QString();
    return model.name
           + QStringLiteral(" uses PTQ1_0 ternary group-128 quantization (ggml type %1). Mainline llama.cpp loads PTQ1_0 "
                            "from b%2+ (PR #29672, CPU backend), and the PrismML prism fork (Ternary/Bonsai recipes, 2b_ "
                            "builds) also supports it%3.")
                 .arg(kPtq10TensorType)
                 .arg(kMinMainlinePtq10Build)
                 .arg(verText);
}

QString prismHadamardBlockReason(const ModelEntry &model, const QString &binary, const RuntimeProbe &probe)
{
    const Json &md = model.metadata;
    bool has = false;
    for (auto it = md.begin(); it != md.end(); ++it)
        if (py::startsWith(it.key(), "prism.hadamard."))
            has = true;
    if (!has)
        return {};
    const QList<int> forkTypes = prismForkTensorTypeIds(md);
    const bool usesPtq1 = modelUsesPtq10(md);
    QStringList markers{kPrismHadamardMarker};
    for (int id : forkTypes)
        markers << prismForkTensorTypes().value(id).second;
    if (usesPtq1 && !markers.contains(kPtq10LoaderMarker))
        markers << kPtq10LoaderMarker;
    if (probe.hasMarkers(binary, markers)) {
        if (forkTypes.isEmpty() && s(py::get(md, "general.architecture")).trimmed().toLower() == QLatin1String("lfm3")) {
            const auto detected = probe.buildNumber(binary);
            if (detected && *detected < kMinLfm3PrismHadamardBuild)
                return model.name
                       + QStringLiteral(" uses Hadamard-folded LFM3 weights (prism.hadamard.* metadata). Mainline "
                                        "llama.cpp allows prism.hadamard on lfm3 from b%1+ (PR #33387); the selected "
                                        "binary reports b%2.")
                             .arg(kMinLfm3PrismHadamardBuild)
                             .arg(*detected);
        }
        if (forkTypes.isEmpty() && s(py::get(md, "general.architecture")).trimmed().toLower() == QLatin1String("qwen4exp")) {
            const auto detected = probe.buildNumber(binary);
            if (detected && *detected < kMinQwen4expPrismHadamardBuild)
                return model.name
                       + QStringLiteral(" uses Hadamard-folded Qwen4-Exp weights (prism.hadamard.* metadata). Mainline "
                                        "llama.cpp allows prism.hadamard on qwen4exp from b%1+ (PR #34647); the selected "
                                        "binary reports b%2.")
                             .arg(kMinQwen4expPrismHadamardBuild)
                             .arg(*detected);
        }
        return {};
    }
    if (forkTypes.isEmpty() && usesPtq1)
        return model.name
               + QStringLiteral(" uses PTQ1_0 (ggml type %1, originally a Prism-private type under upstream issue #29058) "
                                "with Hadamard-folded weights. Mainline llama.cpp b%2+ (PR #29600) covers only Q1_0/Q2_0 "
                                "until mainline b%3+ (PR #29672, CPU backend) adds PTQ1_0; the PrismML prism fork "
                                "(Ternary/Bonsai recipes, 2b_ builds, prism-b10687 or newer) also loads it. The selected "
                                "binary and its llama library lack the PTQ1_0 / prism.hadamard loader.")
                     .arg(kPtq10TensorType)
                     .arg(kMinMainlinePrismHadamardBuild)
                     .arg(kMinMainlinePtq10Build);
    if (forkTypes.isEmpty())
        return model.name
               + QStringLiteral(" carries PrismML Hadamard-folded weights (prism.hadamard.* metadata). Mainline llama.cpp "
                                "loads them from b%1 on (PR #29600), the PrismML prism fork (Ternary/Bonsai recipes, 2b_ "
                                "builds) as well; the selected binary and its llama library have no prism.hadamard loader.")
                     .arg(kMinMainlinePrismHadamardBuild);
    QStringList packing;
    for (int id : forkTypes)
        packing << QStringLiteral("%1 (ggml type %2)").arg(prismForkTensorTypes().value(id).first).arg(id);
    return model.name + QStringLiteral(" uses the Prism-private tensor type ") + packing.join(QLatin1Char('/'))
           + QStringLiteral(" with Hadamard-folded weights. Only the PrismML prism fork of llama.cpp loads it "
                            "(Ternary/Bonsai recipes, 2b_ builds, prism-b10687 or newer). Mainline llama.cpp rejects "
                            "these types as unknown (upstream issue #29058); its prism.hadamard loader (b%1+, PR #29600) "
                            "covers only GGUFs converted to the mainline Q1_0/Q2_0/PTQ1_0 types.")
                 .arg(kMinMainlinePrismHadamardBuild);
}

// --- ROCmFPX ---------------------------------------------------------------------

QString rocmfpxBlockReason(const ModelEntry &model, const QString &binary, const RuntimeProbe &probe)
{
    static const QMap<int, QString> tensorTypes = {
        {100, QStringLiteral("Q4_0_ROCMFP4")},        {101, QStringLiteral("Q4_0_ROCMFP4_FAST")},
        {102, QStringLiteral("Q6_0_ROCMFPX")},        {103, QStringLiteral("Q8_0_ROCMFPX")},
        {104, QStringLiteral("Q3_0_ROCMFPX")},        {105, QStringLiteral("TURBO3_0")},
        {106, QStringLiteral("TURBO4_0")},            {107, QStringLiteral("Q2_0_ROCMFPX_LEGACY")},
        {108, QStringLiteral("Q4_0_ROCMI4")},         {109, QStringLiteral("Q5_0_ROCMFPX")},
        {110, QStringLiteral("Q7_0_ROCMFPX")},        {111, QStringLiteral("Q2_0_ROCMFPX")},
    };
    static const QMap<int, QString> fileTypes = {
        {100, QStringLiteral("ROCmFP4")}, {101, QStringLiteral("ROCmFP4 Lean")}, {102, QStringLiteral("ROCmFP4 Coherent")},
        {103, QStringLiteral("ROCmFP4 Fast")}, {104, QStringLiteral("ROCmFP4 Fast Coherent")},
        {105, QStringLiteral("ROCmFP4 Strix")}, {106, QStringLiteral("ROCmFP4 Strix Lean")},
        {110, QStringLiteral("ROCmFP6")}, {111, QStringLiteral("ROCmFP8")}, {112, QStringLiteral("ROCmFP3")},
        {113, QStringLiteral("ROCmFP3 Agent")}, {114, QStringLiteral("ROCmFP6 Agent")},
        {115, QStringLiteral("ROCmFP8 Agent")}, {116, QStringLiteral("ROCmFP6 Lean")},
        {117, QStringLiteral("ROCmFP6 Agent Lean")}, {118, QStringLiteral("ROCmI4")}, {119, QStringLiteral("ROCmFP2")},
        {120, QStringLiteral("ROCmFP5")}, {121, QStringLiteral("ROCmFP5 Agent")}, {122, QStringLiteral("ROCmFP7")},
        {123, QStringLiteral("ROCmFP7 Agent")}, {124, QStringLiteral("ROCmFP2 Agent")},
    };
    const Json &md = model.metadata;
    std::set<int> seen;
    if (const Json *raw = py::get(md, "__ggml_types__"); raw != nullptr && py::truthy(*raw) && raw->is_array())
        for (const auto &v : *raw)
            if (auto id = py::toInt(v); id && *id >= 100 && *id < 140)
                seen.insert(int(*id));
    // file_type in the ROCmFPX range 100..139 (two plain values: GCC reports a
    // false maybe-uninitialized for an optional here).
    const std::optional<long long> rawFt = fileType(md);
    const bool hasFt = rawFt.has_value() && *rawFt >= 100 && *rawFt < 140 && *rawFt != 129 && *rawFt != 143;
    const long long ftValue = hasFt ? *rawFt : 0;
    if (seen.empty() && !hasFt)
        return {};
    if (probe.hasMarkers(binary, {kRocmfpxMarker}))
        return {};
    QString packing;
    if (!seen.empty()) {
        QStringList parts;
        for (int id : seen)
            parts << QStringLiteral("%1 (ggml type %2)").arg(tensorTypes.value(id, QStringLiteral("ROCmFPX"))).arg(id);
        packing = parts.join(QStringLiteral(", "));
    } else {
        packing = QStringLiteral("file_type %1").arg(ftValue);
    }
    const QString tier = hasFt ? fileTypes.value(int(ftValue)) : QString();
    const QString tierText = tier.isEmpty() ? QString() : QStringLiteral(", tier '%1'").arg(tier);
    QString offending;
    if (!seen.empty()) {
        QStringList ids;
        for (int id : seen)
            ids << QString::number(id);
        offending = ids.join(QLatin1Char('/'));
    } else {
        offending = QString::number(ftValue);
    }
    return model.name + QStringLiteral(" is quantized with ROCmFPX tensor types (") + packing + tierText
           + QStringLiteral(") that only the ROCmFPX fork of llama.cpp loads (github.com/ROCmFPX/ROCmFPX, legacy "
                            "charlie12345/ROCmFPX). The selected binary and its llama library carry no ROCmFP loader: "
                            "mainline llama.cpp rejects the file as 'invalid ggml type ")
           + offending
           + QStringLiteral(". should be in [0, 44)' (upstream PR #24185 is still open). Select a ROCmFPX llama-server "
                            "build, or use a standard quantization of the same model (Q4_K_M / Q8_0 and similar) on "
                            "mainline.");
}

// --- Escha ---------------------------------------------------------------------------

long long eschaCodecVersion(const Json &md)
{
    const QString arch = archOf(md);
    if (arch.isEmpty())
        return 0;
    return py::intOr(md, py::s(arch + QStringLiteral(".escha.version")), 0).value_or(0);
}

QString eschaBlockReason(const ModelEntry &model, const QString &binary, const RuntimeProbe &probe)
{
    if (!isEschaModel(&model))
        return {};
    if (probe.hasMarkers(binary, {kEschaMarker}))
        return {};
    const QString arch = archOf(model.metadata);
    const auto experts = py::intOr(model.metadata, py::s(arch + QStringLiteral(".expert_count")), 0);
    const bool moe = experts && *experts > 0;
    const QString branch = moe ? QStringLiteral("escha-w2") : QStringLiteral("escha-w2-dense");
    return model.name
           + QStringLiteral(" is an EschaLabs W2 checkpoint: its native 2/3-bit Escha code (escha_lut codec table, "
                            "escha_code weight tensors, ")
           + (arch.isEmpty() ? QStringLiteral("<arch>") : arch)
           + QStringLiteral(".escha.version) loads only on the Escha fork of llama.cpp (github.com/Ajay9o9/llama.cpp-"
                            "escha, branch ")
           + branch
           + QStringLiteral("). The selected binary and its llama library carry no Escha loader; mainline llama.cpp "
                            "stops at the first Escha-coded projection (b11538: \"check_tensor_dims: tensor "
                            "'blk.0.ssm_out.weight' not found\"). Select an Escha llama-server build; the fork ships CUDA "
                            "GPU kernels and a CPU reference path.");
}

QStringList eschaRuntimeMissingRootTensors(const ModelEntry &draft, const QStringList &missing)
{
    QSet<QString> optional;
    if (eschaCodecVersion(draft.metadata) == 0)
        optional << QStringLiteral("escha_lut") << QStringLiteral("escha_dep_k2") << QStringLiteral("escha_dep_k3");
    if (gguf::isMtpOnlyHead(draft.metadata)) {
        if (draft.architecture().trimmed().toLower() == QLatin1String("qwen35"))
            optional << QStringLiteral("token_embd.weight") << QStringLiteral("output_norm.weight");
    }
    QStringList out;
    for (const QString &n : missing)
        if (!optional.contains(n))
            out << n;
    return out;
}

// --- other block reasons ------------------------------------------------------------------

QString nemotronLatentMtpBlockReason(const ModelEntry &model, std::optional<int> detected)
{
    if (!detected || *detected >= kNemotronLatentMtpBuild)
        return {};
    const QString arch = archOf(model.metadata);
    if (QString(arch).replace(QLatin1Char('-'), QLatin1Char('_')).toLower() != QLatin1String("nemotron_h_moe"))
        return {};
    const long long latent = metadataArchInt(model.metadata, arch, {QStringLiteral("moe_latent_size")});
    if (latent <= 0)
        return {};
    return model.name
           + QStringLiteral(" cannot load on llama.cpp b%1: its nemotron_h_moe MTP block carries latent-MoE "
                            "projections (moe_latent_size %2) that the loader registers only from b%3 on (PR #29018); "
                            "older builds abort with 'wrong number of tensors' even with speculation disabled. Use b%3+.")
                 .arg(*detected)
                 .arg(latent)
                 .arg(kNemotronLatentMtpBuild);
}

QString qwen4expMtpBlockReason(const ModelEntry &model, std::optional<int> detected)
{
    if (!detected || *detected >= kMinQwen4expMtpBuild)
        return {};
    if (model.architecture().trimmed().toLower() != QLatin1String("qwen4exp"))
        return {};
    return model.name
           + QStringLiteral(" cannot load on llama.cpp b%1: its qwen4exp MTP block is registered only from b%2 on (PR "
                            "#29761); older builds abort with 'wrong number of tensors' even with speculation disabled. "
                            "Use b%2+ or a Qwen3.8 Flash Next GGUF without the MTP block.")
                 .arg(*detected)
                 .arg(kMinQwen4expMtpBuild);
}

// _sensenova_legacy_mhc_block_reason: SenseNova-Loop v1 GGUFs (sensenova_loop.mhc.*) on builds that
// only read the canonical sensenova_loop.hyper_connection.* keys (PR #32588 commit b7146929e).
QString sensenovaLegacyMhcBlockReason(const ModelEntry &model, const QString &binary, const RuntimeProbe &probe)
{
    const Json &md = model.metadata;
    QString arch = model.architecture();
    if (arch.isEmpty())
        arch = s(py::get(md, "general.architecture"));
    if (arch.trimmed().toLower() != QLatin1String("sensenova_loop"))
        return {};
    if (!py::contains(md, "sensenova_loop.mhc.start") || py::contains(md, "sensenova_loop.hyper_connection.start"))
        return {};
    if (probe.hasMarkers(binary, {QStringLiteral("sensenova_loop"), QStringLiteral("hyper_connection.start")})
        && !probe.hasMarkers(binary, {QStringLiteral("mhc.start")}))
        return model.name
               + QStringLiteral(" is a legacy SenseNova-Loop v1 GGUF using sensenova_loop.mhc.* metadata keys, which PR "
                                "#32588 commit b7146929e replaced with canonical sensenova_loop.hyper_connection.* keys "
                                "(key not found: sensenova_loop.hyper_connection.start). Use a v2 GGUF conversion (e.g. "
                                "SenseNova-Loop-9B-v2-BF16.gguf) or a build from PR #32588 commit 8056233bc.");
    return {};
}

// _kolibri11_block_reason: Kolibri-1.1 / Bienenelfe-1.1 needs the PR #32891 runtime.
QString kolibri11BlockReason(const ModelEntry &model, const QString &binary, const RuntimeProbe &probe)
{
    if (!isKolibri11Model(model))
        return {};
    if (probe.hasMarkers(binary, {QStringLiteral("kolibri-1.1")}))
        return {};
    const auto detected = probe.buildNumber(binary);
    const QString ver = detected ? QStringLiteral("b%1").arg(*detected) : QStringLiteral("the selected build");
    return model.name
           + QStringLiteral(" uses Kolibri-1.1 / Bienenelfe-1.1 extensions (dense FFN prefix, cross-layer K/V sharing, "
                            "sparse indexer + NVFP4 QAT) which %1 does not include. Use a PR #32891 build "
                            "(hirschsn/llama.cpp sh/kolibri-1.1, e.g. k11_b*_hip_llama.cpp or k11_b*_vulkan_llama.cpp).")
                 .arg(ver);
}

// _ple_shard_block_reason: --ple support for a paired shard, or a split model
// that declares a PLE table whose n-gram shard is missing on disk.
QString pleShardBlockReason(const ModelEntry &model, const QString &binary, const RuntimeProbe &probe)
{
    if (model.pleShard) {
        std::optional<QSet<QString>> flags;
        if (probe.supportedFlags)
            flags = probe.supportedFlags(binary);
        const auto detected = probe.buildNumber(binary);
        bool supports = false;
        if (flags && !flags->isEmpty())
            supports = flags->contains(QStringLiteral("--ple")) || flags->contains(QStringLiteral("--shard"));
        else
            supports = !detected || *detected >= kMinPleShardBuild
                       || probe.hasMarkers(binary, {QStringLiteral("LLAMA_ARG_SHARD")});
        if (!supports) {
            const QString ver = detected ? QStringLiteral("b%1").arg(*detected) : QStringLiteral("this build");
            return QStringLiteral("%1 pairs external PLE/n-gram shard '%2' via --ple, which %3 does not support. Use "
                                  "llama.cpp b%4+ (PR #31185) or rename/symlink the shard to '%1-00002-of-00002.gguf'.")
                .arg(model.name, QFileInfo(*model.pleShard).fileName(), ver)
                .arg(kMinPleShardBuild);
        }
        return {};
    }
    const Json &md = model.metadata;
    const Json *sc = py::get(md, "split.count");
    const long long splitCount = (sc == nullptr || !py::truthy(*sc)) ? 0 : py::toInt(*sc).value_or(0);
    if (splitCount > model.partCount() && gguf::declaresReadLazyTable(md) && model.readLazySizeBytes() == 0)
        return QStringLiteral("%1 is shard 1 of %2 and is missing its per-layer n-gram/engram embedding shard (e.g. "
                              "'*-engram-Q8_0.gguf' / '*-ngram-BF16.gguf' / '*-ngram-Q8_0.gguf' or "
                              "'*-00002-of-%3.gguf'). Place the shared engram/n-gram GGUF in the same folder (or an "
                              "'engram/' / 'ngram/' subfolder) and rescan.")
            .arg(model.name)
            .arg(splitCount)
            .arg(splitCount, 5, 10, QLatin1Char('0'));
    return {};
}

// _raon1nano_mtp_block_reason: *_MTP.gguf (520 tensors) on PR #32200 builds without the MTP block.
QString raon1nanoMtpBlockReason(const ModelEntry &model, const QString &binary, std::optional<int> detected,
                                const RuntimeProbe &probe)
{
    if (model.architecture().trimmed().toLower() != QLatin1String("raon1nano") || !model.hasEmbeddedMtp())
        return {};
    if (!detected || *detected > kQwen4expMtpHeadVerifiedBuild)
        return {};
    if (probe.hasMarkers(binary, {QStringLiteral("raon1nano")})
        && !probe.hasMarkers(binary, {QStringLiteral("raon-1 nano mtp has a single block")}))
        return model.name
               + QStringLiteral(" embeds a trailing Raon-1 Nano MTP block (blk.24, 520 tensors), which upstream PR #32200 "
                                "does not register yet (done_getting_tensors: expected 520, got 497). Use KRAFTON's "
                                "official fork (krafton-ai/llama.cpp, raon-1-nano branch; recipes "
                                "raon1nano_{vulkan,hip}_llama_build.ps1) or a non-MTP GGUF.");
    return {};
}

QString mmprojProjectorType(const ModelEntry &model, const RuntimeProbe &probe)
{
    if (!model.mmproj)
        return {};
    const Json md = probe.readMetadata ? probe.readMetadata(*model.mmproj) : Json::object();
    for (const char *key : {"clip.projector_type", "clip.vision.projector_type"}) {
        const QString v = s(py::get(md, key)).trimmed().toLower();
        if (!v.isEmpty())
            return v;
    }
    return {};
}

QString metadataBuildFloorReason(const ModelEntry &model, const QString &binary, const RuntimeProbe &probe)
{
    const Json &md = model.metadata;
    struct Floor {
        int build;
        QString pr;
        QString what;
    };
    QList<Floor> floors;
    const QString arch = archOf(md).toLower();
    if (archMinBuild().contains(arch)) {
        const auto f = archMinBuild().value(arch);
        floors.append({f.build, QString::fromLatin1(f.pr), QStringLiteral("architecture '%1'").arg(arch)});
    }
    if (arch == QLatin1String("apertus")) {
        const Json *v = py::get(md, "apertus.vocab_size_out");
        const long long vocabOut = (v == nullptr || !py::truthy(*v)) ? 0 : py::toInt(*v).value_or(0);
        if (vocabOut > 0)
            floors.append({kMinApertusV15Build, QStringLiteral("PR #32880"),
                           QStringLiteral("Apertus v1.5 output vocabulary (apertus.vocab_size_out)")});
    }
    if (arch == QLatin1String("glm5next") && !probe.hasMarkers(binary, {QStringLiteral("glm5next")}))
        return model.name
               + QStringLiteral(" uses the pre-mainline 'glm5next' architecture from unmerged PR #27752, which mainline "
                                "llama.cpp does not load. Mainline b11279+ (PR #27773) loads GLM-5.3-Flash as "
                                "architecture 'glm5-next' (with hyphen); use a mainline 'glm5-next' GGUF or a matching "
                                "PR #27752 fork build.");
    if (arch == QLatin1String("glm5-next") && model.hasEmbeddedMtp())
        floors.append({kMinGlm5NextMtpBuild, QStringLiteral("PR #29928"),
                       QStringLiteral("GLM-5.3-Flash (glm5-next) embedded MTP block")});
    if (arch == QLatin1String("mellum") && model.hasEmbeddedMtp())
        floors.append({kMinMellumMtpBuild, QStringLiteral("PR #30612"), QStringLiteral("Mellum 2.1 embedded MTP block")});
    if (arch == QLatin1String("nemochonk") && model.hasEmbeddedMtp())
        floors.append({kMinNemochonkMtpBuild, QStringLiteral("PR #35052"),
                       QStringLiteral("Mistral 5 NemoChonk built-in MTP block")});
    const QString decision = decisionModelType(model);
    if (decisionTypeMinBuild().contains(decision)) {
        const auto f = decisionTypeMinBuild().value(decision);
        floors.append({f.build, QString::fromLatin1(f.pr), QStringLiteral("decision type '%1'").arg(decision)});
    }
    const QString tokenizer = s(py::get(md, "tokenizer.ggml.model")).trimmed().toLower();
    if (tokenizerModelMinBuild().contains(tokenizer)) {
        const auto f = tokenizerModelMinBuild().value(tokenizer);
        floors.append({f.build, QString::fromLatin1(f.pr), QStringLiteral("tokenizer '%1'").arg(tokenizer)});
    }
    const QString tokenizerPre = s(py::get(md, "tokenizer.ggml.pre")).trimmed().toLower();
    if (tokenizerPreMinBuild().contains(tokenizerPre)) {
        const auto f = tokenizerPreMinBuild().value(tokenizerPre);
        floors.append(
            {f.build, QString::fromLatin1(f.pr), QStringLiteral("pre-tokenizer '%1'").arg(tokenizerPre)});
    }
    if (isDenseQwen4exp(md))
        floors.append({kMinQwen4Build, QStringLiteral("PR #33626"),
                       QStringLiteral("dense Qwen4 (qwen4exp, n_expert=0) FFN loader")});
    const QString projector = mmprojProjectorType(model, probe);
    if (mmprojProjectorMinBuild().contains(projector)) {
        const auto f = mmprojProjectorMinBuild().value(projector);
        floors.append({f.build, QString::fromLatin1(f.pr), QStringLiteral("multimodal projector '%1'").arg(projector)});
    }
    if (floors.isEmpty())
        return {};
    const auto detected = probe.buildNumber(binary);
    if (!detected)
        return {};
    for (const auto &f : floors)
        if (*detected < f.build)
            return model.name
                   + QStringLiteral(" needs llama.cpp b%1+ for its %2 (%3); the selected binary reports b%4.")
                         .arg(f.build)
                         .arg(f.what, f.pr)
                         .arg(*detected);
    return {};
}

QString clefImageNote(const ModelEntry &model, const QString &binary, const RuntimeProbe &probe)
{
    if (!model.mmproj)
        return {};
    if (model.architecture().trimmed().toLower() != QLatin1String("clef"))
        return {};
    const Json *t = py::get(model.metadata, "tokenizer.chat_template.systemone");
    const QString tmpl = t == nullptr ? QString() : py::q(py::str(*t));
    if (!tmpl.isEmpty() && !tmpl.contains(QLatin1String("images")))
        return model.name
               + QStringLiteral(": this Clef GGUF predates image input; its systemone template has no image slot, so "
                                "image requests fail with HTTP 500 ('unexpected layout of the decision prompt'). Text "
                                "questions work. Download the current conversion (ggml-org/Clef-Flash-GGUF, 2026-10-05 "
                                "or later) for images.");
    const auto detected = probe.buildNumber(binary);
    if (detected && *detected < kMinClefVisionBuild)
        return model.name
               + QStringLiteral(": llama.cpp b%1 loads the Clef mmproj but ignores images; image input needs b%2+ (PR "
                                "#29969).")
                     .arg(*detected)
                     .arg(kMinClefVisionBuild);
    return {};
}

QString ling3VlMropeBlockReason(const ModelEntry &model, const QString &binary, const RuntimeProbe &probe)
{
    const Json &md = model.metadata;
    const Json *arch = py::get(md, "general.architecture");
    if (arch == nullptr || py::q(py::str(*arch)).trimmed() != QLatin1String("bailingmoe3"))
        return {};
    const Json *sections = py::get(md, "bailingmoe3.rope.dimension_sections");
    if (sections == nullptr || !sections->is_array())
        return {};
    bool positive = false;
    for (const auto &v : *sections)
        if ((v.is_number_integer() || v.is_number_unsigned() || v.is_number_float()) && !v.is_boolean()
            && py::toFloat(v).value_or(0) > 0)
            positive = true;
    // Python isinstance(v, (int, float)) also accepts bool True (> 0).
    for (const auto &v : *sections)
        if (v.is_boolean() && v.get<bool>())
            positive = true;
    if (!positive)
        return {};
    const auto detected = probe.buildNumber(binary);
    if (!detected || *detected >= kMinLing3VlBuild)
        return {};
    return model.name
           + QStringLiteral(" is a Ling-3.0-flash-VL (M-RoPE bailingmoe3) GGUF. llama.cpp b%1 would load it with plain "
                            "rope and produce wrong output; use b%2+ (PR #29151).")
                 .arg(*detected)
                 .arg(kMinLing3VlBuild);
}

// _entry_root_tensors
std::optional<QSet<QString>> entryRootTensors(const ModelEntry &entry, const RuntimeProbe &probe)
{
    const Json &md = entry.metadata;
    QSet<QString> names;
    const Json *c = py::get(md, "__tensor_scan_complete__");
    bool complete = c != nullptr && py::truthy(*c);
    const Json *roots = py::get(md, "__root_tensors__");
    if (roots != nullptr && roots->is_array()) {
        for (const auto &n : *roots)
            names.insert(py::q(py::str(n)));
    } else if (!complete) {
        return std::nullopt;
    }
    for (const QString &part : entry.partPaths) {
        if (part.isEmpty())
            continue;
        if (QFileInfo(part).absoluteFilePath() == QFileInfo(entry.path).absoluteFilePath())
            continue;
        const Json partMd = probe.readMetadata ? probe.readMetadata(part) : Json::object();
        const Json *pr = py::get(partMd, "__root_tensors__");
        const Json *pc = py::get(partMd, "__tensor_scan_complete__");
        if (pr == nullptr || !pr->is_array() || pc == nullptr || !py::truthy(*pc))
            return std::nullopt;
        for (const auto &n : *pr)
            names.insert(py::q(py::str(n)));
        complete = true;
    }
    if (!complete)
        return std::nullopt;
    return names;
}

bool isMtpStyleSidecar(const ModelEntry &draft)
{
    if (draft.drafterSpecType() == QStringLiteral("mtp"))
        return true;
    const QString arch = draft.architecture().trimmed();
    const auto nextn = py::intOr(draft.metadata, py::s(arch + QStringLiteral(".nextn_predict_layers")), 0);
    return nextn && *nextn > 0;
}

} // namespace

// =============================================================================

RuntimeProbe RuntimeProbe::native()
{
    RuntimeProbe p;
    p.buildNumber = [](const QString &binary) { return llama::probeBuildNumber(binary); };
    p.versionOutput = [](const QString &binary) { return llama::probeVersionOutput(binary).value_or(QString()); };
    p.hasMarkers = [](const QString &binary, const QStringList &markers) { return runtimeHasRequiredMarkers(binary, markers); };
    p.readMetadata = [](const QString &path) { return gguf::MetadataCache::instance().read(path); };
    p.supportedFlags = [](const QString &binary) { return probeSupportedFlags(binary); };
    return p;
}

bool runtimeHasRequiredMarkers(const QString &binary, const QStringList &markers)
{
    const QString resolved = llama::resolveBinary(binary);
    if (resolved.isEmpty())
        return false;
    QStringList candidates{resolved};
    const QFileInfo exe(resolved);
    for (const QFileInfo &fi : QDir(exe.path()).entryInfoList(QDir::Files)) {
        if (fi.absoluteFilePath() == exe.absoluteFilePath())
            continue;
        const QString name = fi.fileName().toLower();
        if ((name.startsWith(QLatin1String("llama")) && name.endsWith(QLatin1String(".dll")))
            || (name.startsWith(QLatin1String("libllama")) && name.contains(QLatin1String(".so")))
            || (name.startsWith(QLatin1String("libllama")) && name.endsWith(QLatin1String(".dylib"))))
            candidates << fi.absoluteFilePath();
    }
    QList<QByteArray> encoded;
    for (const QString &m : markers) {
        QByteArray b;
        for (const QChar c : m.trimmed().toLower())
            if (c.unicode() < 128)
                b.append(char(c.unicode()));
        if (!b.isEmpty())
            encoded << b;
    }
    if (encoded.isEmpty())
        return false;
    // Cache by file signatures + markers (the Python lru_cache key).
    QString key;
    for (const QString &c : candidates) {
        const QFileInfo fi(c);
        key += QStringLiteral("%1|%2|%3;").arg(c).arg(fi.lastModified().toMSecsSinceEpoch()).arg(fi.size());
    }
    for (const QByteArray &m : encoded)
        key += QString::fromLatin1(m) + QLatin1Char(',');
    static QMutex mutex;
    static QHash<QString, bool> cache;
    {
        QMutexLocker lock(&mutex);
        if (auto it = cache.constFind(key); it != cache.constEnd())
            return *it;
    }
    QSet<QByteArray> remaining(encoded.begin(), encoded.end());
    qsizetype maxMarker = 1;
    for (const QByteArray &m : remaining)
        maxMarker = std::max(maxMarker, m.size());
    for (const QString &c : candidates) {
        QFile f(c);
        if (!f.open(QIODevice::ReadOnly))
            continue;
        QByteArray overlap;
        while (!remaining.isEmpty()) {
            const QByteArray chunk = f.read(4 * 1024 * 1024);
            if (chunk.isEmpty())
                break;
            const QByteArray data = (overlap + chunk).toLower();
            for (auto it = remaining.begin(); it != remaining.end();) {
                if (data.contains(*it))
                    it = remaining.erase(it);
                else
                    ++it;
            }
            overlap = data.right(maxMarker);
        }
        if (remaining.isEmpty())
            break;
    }
    const bool result = remaining.isEmpty();
    QMutexLocker lock(&mutex);
    cache.insert(key, result);
    return result;
}

const Json *metadataArchValue(const Json &md, const QString &arch, const QStringList &suffixes)
{
    for (const QString &suffix : suffixes) {
        const QString key = arch.isEmpty() ? suffix : arch + QLatin1Char('.') + suffix;
        if (const Json *v = py::get(md, py::s(key)))
            return v;
    }
    QStringList lowered;
    for (const QString &suffix : suffixes)
        lowered << QLatin1Char('.') + suffix.toLower();
    for (auto it = md.begin(); it != md.end(); ++it) {
        const QString k = py::q(it.key()).toLower();
        for (const QString &l : lowered)
            if (k.endsWith(l))
                return &it.value();
    }
    return nullptr;
}

long long metadataArchInt(const Json &md, const QString &arch, const QStringList &suffixes)
{
    const Json *v = metadataArchValue(md, arch, suffixes);
    if (py::isNone(v))
        return 0;
    return py::toInt(*v).value_or(0);
}

QString decisionModelType(const gguf::ModelEntry &model)
{
    const QString arch = model.architecture().trimmed();
    if (arch.isEmpty())
        return {};
    return s(py::get(model.metadata, py::s(arch + QStringLiteral(".decision.type")))).trimmed().toLower();
}

int singleBatchPromptTokens(const gguf::ModelEntry &model)
{
    const QString arch = model.architecture().trimmed();
    bool nonCausal = false;
    if (!arch.isEmpty()) {
        const Json *c = py::get(model.metadata, py::s(arch + QStringLiteral(".attention.causal")));
        nonCausal = c != nullptr && c->is_boolean() && !c->get<bool>();
    }
    const QString d = decisionModelType(model);
    // 5.8.1: CLEF-2 (clef2) is a single-batch decision backbone as well.
    if (nonCausal || arch.toLower() == QLatin1String("clef2") || d == QLatin1String("laya") || d == QLatin1String("clef")
        || d == QLatin1String("cloudflare-clef-omni") || d == QLatin1String("vllm-decision2"))
        return kSingleBatchPromptTokens;
    return 0;
}

bool isNonGenerativeModel(const gguf::ModelEntry &model, const QStringList &arguments)
{
    const QString arch = model.architecture().trimmed().toLower();
    return !decisionModelType(model).isEmpty() || arch == QLatin1String("clef") || arch == QLatin1String("clef2")
           || singleBatchPromptTokens(model) > 0 || arguments.contains(QStringLiteral("--embeddings"))
           || arguments.contains(QStringLiteral("--embedding"));
}

bool isEschaModel(const gguf::ModelEntry *model)
{
    if (model == nullptr)
        return false;
    if (eschaCodecVersion(model->metadata) != 0)
        return true;
    const Json *roots = py::get(model->metadata, "__root_tensors__");
    if (roots == nullptr || !roots->is_array())
        return false;
    for (const auto &r : *roots)
        if (r.is_string() && r.get<std::string>() == "escha_lut")
            return true;
    return false;
}

bool qwen4expMtpDraftUnusable(const gguf::ModelEntry &model)
{
    // Official Qwen4 checkpoints (tokenizer.ggml.pre == "qwen4") keep embedded draft-mtp.
    if (model.architecture().trimmed().toLower() != QLatin1String("qwen4exp"))
        return false;
    if (!model.hasEmbeddedMtp())
        return false;
    return s(py::get(model.metadata, "tokenizer.ggml.pre")).trimmed().toLower() != QLatin1String("qwen4");
}

bool embeddedMtpDraftUnusable(const gguf::ModelEntry &model)
{
    if (!model.hasEmbeddedMtp())
        return false;
    if (qwen4expMtpDraftUnusable(model))
        return true;
    // Architectures whose loader marks the trailing NextN blocks TENSOR_SKIP and has no
    // LLM_GRAPH_TYPE_DECODER_MTP graph (mainline b13044): --spec-type draft-mtp fails the context
    // init with "invalid unordered_map<K, T> key" (e.g. GLM-OCR, glm4.nextn_predict_layers = 1).
    static const QSet<QString> skipOnly{QStringLiteral("bailingmoe2"), QStringLiteral("dots3note"),
                                        QStringLiteral("exaone-moe"), QStringLiteral("exaone4"), QStringLiteral("glm4")};
    return skipOnly.contains(model.architecture().trimmed().toLower());
}

QString modelRuntimeBlockReason(const gguf::ModelEntry &model)
{
    const Json &md = model.metadata;
    const QString arch = s(py::get(md, "general.architecture")).toLower();
    static const RE vox(QStringLiteral("voxcpm[-_]?2(?=[\\s._-]|$)"), CI);
    const Json *gn = py::get(md, "general.name");
    const QString generalName = gn == nullptr ? QString() : py::q(py::str(*gn));
    if (vox.match(model.name).hasMatch() || vox.match(generalName).hasMatch())
        return QStringLiteral("VoxCPM2-BaseLM is a Voice Lab TTS component, not a standalone llama-server chat model. Use "
                              "voxcpm2-cli or llama-tts-server with the complete VoxCPM2 assets.");
    static const RE v41(QStringLiteral("deepseek[-_]?v?4[._]?1(?=[\\s._-]|$)"), CI);
    const bool isV41Name = v41.match(model.name).hasMatch();
    bool engram = false;
    for (auto it = md.begin(); it != md.end(); ++it)
        if (py::startsWith(it.key(), "deepseek4.engram."))
            engram = true;
    if (arch != QLatin1String("deepseek41")
        && (arch == QLatin1String("deepseek_v41") || arch == QLatin1String("deepseek_v41_text")
            || (arch == QLatin1String("deepseek4") && engram) || (isV41Name && arch == QLatin1String("deepseek4"))))
        return QStringLiteral("This DeepSeek-V4.1-Flash GGUF predates mainline support: it uses the '%1' layout of the "
                              "conversion-only PR #28696, which no released llama.cpp loads. llama.cpp b11870+ (PR "
                              "#31086) reads V4.1 as architecture 'deepseek41'; download or convert a current GGUF.")
            .arg(arch.isEmpty() ? QStringLiteral("unknown") : arch);
    // Early pre-PR Inkling 2 Mini conversions: architecture 'inkling2' with
    // inkling2.num_loops / inkling2.loop.core_start (b12600+ reads 'inkling2_loop').
    if (arch == QLatin1String("inkling2") && (py::contains(md, "inkling2.num_loops") || py::contains(md, "inkling2.loop.core_start")))
        return QStringLiteral("This Inkling 2 Mini GGUF predates mainline support: it uses the early 'inkling2' + "
                              "'inkling2.num_loops' layout, which llama.cpp aborts on ('tensor blk.24.attn_q.weight not "
                              "found'). llama.cpp b12600+ (PR #32694) reads Inkling 2 Mini as architecture "
                              "'inkling2_loop'; download or convert a current GGUF.");
    return {};
}

PreflightResult checkProfileBuild(const profiles::ModelProfile &profile, const QString &binary, const RuntimeProbe &probe)
{
    if (!profile.runtimeBlockReason.isEmpty())
        return {false, profile.displayName + QStringLiteral(": ") + profile.runtimeBlockReason, std::nullopt};
    const long long required = std::max<long long>(0, profile.minLlamaBuild);
    QStringList markers;
    for (const QString &m : profile.requiredRuntimeMarkers)
        if (!m.trimmed().isEmpty())
            markers << m.trimmed().toLower();
    std::optional<int> detected;
    QString warning;
    if (required > 0) {
        detected = probe.buildNumber(binary);
        if (!detected)
            warning = QStringLiteral("Could not verify the selected binary's llama.cpp build; %1 requires b%2+.")
                          .arg(profile.displayName)
                          .arg(required);
        else if (*detected < required)
            return {false,
                    QStringLiteral("%1 requires llama.cpp b%2+; the selected binary reports b%3.")
                        .arg(profile.displayName)
                        .arg(required)
                        .arg(*detected),
                    detected};
    }
    if (!markers.isEmpty() && !probe.hasMarkers(binary, markers))
        return {false,
                QStringLiteral("%1 requires a patched llama runtime with capability marker(s): %2. The selected binary "
                               "and its sibling llama library do not contain them.")
                    .arg(profile.displayName, markers.join(QStringLiteral(", "))),
                detected};
    return {true, warning, detected};
}

PreflightResult checkModelBuild(const gguf::ModelEntry &model, const QString &binary, const RuntimeProbe &probe)
{
    if (QString b = modelRuntimeBlockReason(model); !b.isEmpty())
        return {false, b, std::nullopt};
    if (QString b = prismHadamardBlockReason(model, binary, probe); !b.isEmpty())
        return {false, b, std::nullopt};
    if (QString b = ptq10BlockReason(model, binary, probe); !b.isEmpty())
        return {false, b, probe.buildNumber(binary)};
    if (QString b = rocmfpxBlockReason(model, binary, probe); !b.isEmpty())
        return {false, b, std::nullopt};
    if (QString b = eschaBlockReason(model, binary, probe); !b.isEmpty())
        return {false, b, std::nullopt};
    if (QString b = ling3VlMropeBlockReason(model, binary, probe); !b.isEmpty())
        return {false, b, std::nullopt};
    if (QString b = sensenovaLegacyMhcBlockReason(model, binary, probe); !b.isEmpty())
        return {false, b, probe.buildNumber(binary)};
    if (QString b = kolibri11BlockReason(model, binary, probe); !b.isEmpty())
        return {false, b, probe.buildNumber(binary)};
    if (QString b = pleShardBlockReason(model, binary, probe); !b.isEmpty())
        return {false, b, probe.buildNumber(binary)};
    if (QString b = metadataBuildFloorReason(model, binary, probe); !b.isEmpty())
        return {false, b, probe.buildNumber(binary)};
    if (const QString fork = forkOnlyDecisionTypes().value(decisionModelType(model)); !fork.isEmpty())
        return {true,
                QStringLiteral("%1 uses the fork-only decision type '%2'; mainline llama.cpp answers 'unsupported "
                               "decision model type'. It needs the converter's fork, %3. The mainline format is "
                               "'vllm-decision2' (b11571+, PR #30378).")
                    .arg(model.name, decisionModelType(model), fork),
                probe.buildNumber(binary)};
    if (QString note = clefImageNote(model, binary, probe); !note.isEmpty())
        return {true, note, probe.buildNumber(binary)};
    if (!model.hasEmbeddedMtp())
        return {true, QString(), std::nullopt};

    const auto detected = probe.buildNumber(binary);
    if (QString b = nemotronLatentMtpBlockReason(model, detected); !b.isEmpty())
        return {false, b, detected};
    if (QString b = qwen4expMtpBlockReason(model, detected); !b.isEmpty())
        return {false, b, detected};
    if (QString b = raon1nanoMtpBlockReason(model, binary, detected, probe); !b.isEmpty())
        return {false, b, detected};
    if (qwen4expMtpDraftUnusable(model))
        return {true,
                QStringLiteral("%1: the embedded qwen4exp MTP head is not used. llama.cpp aborts with "
                               "GGML_ASSERT(buffer) while the draft-mtp context is initialised (reproduced on b%2 HIP and "
                               "Vulkan); the model runs without MTP and n-gram speculation stays available.")
                    .arg(model.name)
                    .arg(kQwen4expMtpHeadVerifiedBuild),
                detected};
    if (embeddedMtpDraftUnusable(model))
        return {true,
                QStringLiteral("%1: embedded %2 NextN/MTP tensors are skipped by llama.cpp (no "
                               "LLM_GRAPH_TYPE_DECODER_MTP graph; passing --spec-type draft-mtp fails with invalid "
                               "unordered_map<K, T> key). The model runs without draft-mtp.")
                    .arg(model.name, model.architecture().trimmed().toLower()),
                detected};
    if (!detected || *detected < kBrokenNextnBuildStart || *detected >= kFixedNextnBuild)
        return {true, QString(), detected};
    const Json &md = model.metadata;
    const QString arch = archOf(md);
    if (arch.isEmpty())
        return {true, QString(), detected};
    const auto blockCount = py::intOr(md, py::s(arch + QStringLiteral(".block_count")), 0);
    const auto nextnCount = py::intOr(md, py::s(arch + QStringLiteral(".nextn_predict_layers")), 0);
    if (!blockCount || !nextnCount)
        return {true, QString(), detected};
    const long long mainCount = *blockCount - *nextnCount;
    if (*blockCount <= 0 || *nextnCount <= 0 || mainCount < 0)
        return {true, QString(), detected};
    for (const char *suffix : {"feed_forward_length", "attention.head_count", "attention.head_count_kv"}) {
        const QString key = arch + QLatin1Char('.') + QString::fromLatin1(suffix);
        const Json *v = py::get(md, py::s(key));
        if (v != nullptr && v->is_array() && (long long)v->size() != mainCount)
            return {false,
                    QStringLiteral("%1 cannot load on llama.cpp b%2: its %3 array has %4 entries while that regressed "
                                   "runtime expects %5. Use b%6+ or b%7 and earlier (upstream PRs #28159/#28173).")
                        .arg(model.name)
                        .arg(*detected)
                        .arg(key)
                        .arg(v->size())
                        .arg(mainCount)
                        .arg(kFixedNextnBuild)
                        .arg(kBrokenNextnBuildStart - 1),
                    detected};
    }
    return {true, QString(), detected};
}

double profileDraftPMin(const profiles::ModelProfile &profile)
{
    const double v = profile.draftPMin;
    if (!(0.0 <= v && v <= 1.0))
        return 0.75;
    return v;
}

namespace {
// _metadata_bool (5.7.2)
bool metadataBool(const Json &md, const char *key, bool fallback)
{
    const Json *raw = py::get(md, key);
    if (raw == nullptr || raw->is_null())
        return fallback;
    if (raw->is_boolean())
        return raw->get<bool>();
    if (raw->is_number())
        return py::truthy(*raw);
    if (raw->is_string()) {
        const std::string low = py::lower(py::strip(raw->get<std::string>()));
        if (low == "true" || low == "1" || low == "yes" || low == "on")
            return true;
        if (low == "false" || low == "0" || low == "no" || low == "off")
            return false;
    }
    return fallback;
}
} // namespace

bool dsparkLacksConfidenceHead(const gguf::ModelEntry *draftModel)
{
    if (draftModel == nullptr || draftModel->drafterSpecType() != QStringLiteral("dspark"))
        return false;
    const Json &md = draftModel->metadata;
    const Json *v = py::get(md, "dflash.has_confidence_head");
    if (v == nullptr || v->is_null())
        return false;
    return !metadataBool(md, "dflash.has_confidence_head", true);
}

double resolveDraftPMin(const profiles::ModelProfile &profile, const gguf::ModelEntry *draftModel)
{
    if (draftModel != nullptr
        && (draftModel->isDflash2Drafter() || draftModel->isLilicorrDrafter() || dsparkLacksConfidenceHead(draftModel)))
        return 0.0;
    return profileDraftPMin(profile);
}

int resolveDraftNMax(const profiles::ModelProfile &profile, const gguf::ModelEntry *draftModel,
                     std::optional<long long> forced)
{
    if (forced && *forced > 0)
        return int(std::max<long long>(1, *forced));
    if (draftModel != nullptr && draftModel->drafterSpecType() == QStringLiteral("dflash")) {
        const long long block = py::intOr(draftModel->metadata, "dflash.block_size", 0).value_or(0);
        if (block > 1)
            return int(block - 1);
    }
    // 5.7.2: DSpark caps at block_size (sample_from_anchor) or block_size - 1;
    // anchorless Markov heads default to 3 when the profile kept the generic 16.
    if (draftModel != nullptr && draftModel->drafterSpecType() == QStringLiteral("dspark")) {
        const Json &md = draftModel->metadata;
        long long base = std::max<long long>(1, profile.draftMax != 0 ? profile.draftMax : 2);
        const bool sampleFromAnchor = metadataBool(md, "dflash.sample_from_anchor", false);
        const bool hasMarkov = metadataBool(md, "dflash.has_markov_context", false);
        if (base == 16 && hasMarkov && (dsparkLacksConfidenceHead(draftModel) || !sampleFromAnchor))
            base = 3;
        const long long block = py::intOr(draftModel->metadata, "dflash.block_size", 0).value_or(0);
        if (block > 1) {
            const long long cap = sampleFromAnchor ? block : block - 1;
            return int(std::max<long long>(1, std::min(base, cap)));
        }
        return int(base);
    }
    return int(std::max<long long>(1, profile.draftMax != 0 ? profile.draftMax : 2));
}

bool isKolibri11Model(const gguf::ModelEntry &model)
{
    const Json &md = model.metadata;
    QString arch = model.architecture();
    if (arch.isEmpty())
        arch = s(py::get(md, "general.architecture"));
    arch = arch.trimmed().toLower();
    if (arch != QLatin1String("kolibri1") && arch != QLatin1String("bienenelfe1"))
        return false;
    // 5.8.0: bienenelfe1 (b13172) keys, then the kolibri1 ones.
    QStringList prefixes{arch};
    if (arch != QLatin1String("kolibri1"))
        prefixes << QStringLiteral("kolibri1");
    for (const QString &prefix : prefixes) {
        const Json *lead = py::get(md, py::s(prefix + QStringLiteral(".leading_dense_block_count")));
        const long long denseLead = (lead == nullptr || !py::truthy(*lead)) ? 0 : py::toInt(*lead).value_or(0);
        if (denseLead > 0)
            return true;
        for (const char *suffix : {".attention.indexer.types", ".attention.kv_source_map",
                                   ".attention.indexer.candidate_block_size", ".attention.indexer.candidate_top_k_blocks"}) {
            const Json *v = py::get(md, py::s(prefix + QLatin1String(suffix)));
            if (v != nullptr && !v->is_null())
                return true;
        }
    }
    return false;
}

bool isEncDecModel(const gguf::ModelEntry &model)
{
    QString arch = model.architecture();
    if (arch.isEmpty())
        arch = s(py::get(model.metadata, "general.architecture"));
    arch = arch.trimmed().toLower();
    return arch == QLatin1String("cohere_asr_v2") || arch == QLatin1String("t5") || arch == QLatin1String("t5encoder");
}

bool isOfficialQwen4Model(const gguf::ModelEntry &model)
{
    if (model.architecture().trimmed().toLower() != QLatin1String("qwen4exp"))
        return false;
    if (s(py::get(model.metadata, "tokenizer.ggml.pre")).trimmed().toLower() == QLatin1String("qwen4"))
        return true;
    const QString n = model.name.toLower();
    for (const char *tok : {"qwen4-", "qwen4_", "qwen4.", "qwen-4"})
        if (n.contains(QLatin1String(tok)))
            return true;
    return false;
}

bool qwen4HipDisableGraphsNeeded(const gguf::ModelEntry &model, const QString &backend, int ngl)
{
    return ngl > 0 && backend.trimmed().toLower() == QLatin1String("hip") && isOfficialQwen4Model(model);
}

QStringList kolibriMainlineOverrides(const gguf::ModelEntry &model, std::optional<int> build)
{
    if (!build || *build < kMinMainlineKolibriBuild)
        return {};
    const Json &md = model.metadata;
    const QString arch = archOf(md);
    if (arch.toLower() != QLatin1String("kolibri1") && arch.toLower() != QLatin1String("bienenelfe1"))
        return {};
    QStringList overrides;
    if (s(py::get(md, "tokenizer.ggml.pre")).trimmed() == QLatin1String("kolibri1"))
        overrides << QStringLiteral("tokenizer.ggml.pre=str:qwen2");
    if (py::intOr(md, py::s(arch + QStringLiteral(".expert_gating_func")), 0).value_or(0) == kHobKolibriGatingFunc)
        overrides << arch + QStringLiteral(".expert_gating_func=int:2");
    if (overrides.isEmpty())
        return {};
    return {QStringLiteral("--override-kv"), overrides.join(QLatin1Char(','))};
}

QStringList mtpSidecarMissingRootTensors(const gguf::ModelEntry *target, const gguf::ModelEntry *draftModel,
                                         const RuntimeProbe &probe)
{
    if (target == nullptr || draftModel == nullptr || !isMtpStyleSidecar(*draftModel))
        return {};
    const QString draftArch = draftModel->architecture().trimmed().toLower();
    if (draftArch.isEmpty() || draftArch != target->architecture().trimmed().toLower())
        return {};
    const auto draftRoots = entryRootTensors(*draftModel, probe);
    const auto targetRoots = entryRootTensors(*target, probe);
    if (!draftRoots || !targetRoots || targetRoots->isEmpty())
        return {};
    QStringList missing;
    for (const QString &n : *targetRoots)
        if (n != QLatin1String("output.weight") && n != QLatin1String("rope_freqs.weight") && !draftRoots->contains(n))
            missing << n;
    std::sort(missing.begin(), missing.end());
    return missing;
}

bool isGemmaBackboneDflash(const gguf::ModelEntry *draftModel)
{
    if (draftModel == nullptr)
        return false;
    const Json &md = draftModel->metadata;
    const Json *arch = py::get(md, "general.architecture");
    if (arch == nullptr || py::q(py::str(*arch)).trimmed().toLower() != QLatin1String("dflash"))
        return false;
    const QString act = s(py::get(md, "dflash.hidden_activation")).trimmed().toLower();
    const Json *scale = py::get(md, "dflash.embedding_scale");
    return act == QLatin1String("gelu") || act == QLatin1String("gelu_pytorch_tanh") || (scale && py::truthy(*scale));
}

bool isMellumMtpSidecar(const gguf::ModelEntry *draftModel)
{
    if (draftModel == nullptr || draftModel->architecture().trimmed().toLower() != QLatin1String("mellum")
        || !isMtpStyleSidecar(*draftModel))
        return false;
    const Json *scan = py::get(draftModel->metadata, "__mtp_scan__");
    return !(scan != nullptr && scan->is_string() && scan->get<std::string>() == "absent");
}

bool isMimo2MtpSidecar(const gguf::ModelEntry *draftModel)
{
    if (draftModel == nullptr || draftModel->architecture().trimmed().toLower() != QLatin1String("mimo2")
        || !isMtpStyleSidecar(*draftModel))
        return false;
    const Json *scan = py::get(draftModel->metadata, "__mtp_scan__");
    return !(scan != nullptr && scan->is_string() && scan->get<std::string>() == "absent");
}

bool isQwen4expMtpSidecar(const gguf::ModelEntry *draftModel)
{
    if (draftModel == nullptr || draftModel->architecture().trimmed().toLower() != QLatin1String("qwen4exp")
        || !isMtpStyleSidecar(*draftModel))
        return false;
    const Json *scan = py::get(draftModel->metadata, "__mtp_scan__");
    return !(scan != nullptr && scan->is_string() && scan->get<std::string>() == "absent");
}

PreflightResult checkDraftModelBuild(const gguf::ModelEntry *draftModel, const QString &binary,
                                     const gguf::ModelEntry *target, const RuntimeProbe &probe)
{
    if (draftModel == nullptr)
        return {true, QString(), std::nullopt};
    if (target != nullptr && !eschaBlockReason(*target, binary, probe).isEmpty())
        return {true, QString(), std::nullopt};
    QStringList missing = mtpSidecarMissingRootTensors(target, draftModel, probe);
    const bool eschaRuntime = !missing.isEmpty() && probe.hasMarkers(binary, {kEschaMarker});
    if (eschaRuntime)
        missing = eschaRuntimeMissingRootTensors(*draftModel, missing);
    const QString draftFile = fileNameOf(draftModel->path);
    if (isQwen4expMtpSidecar(draftModel)) {
        if (const auto head = probe.buildNumber(binary)) {
            QString why;
            if (*head < kMinQwen4expMtpBuild)
                why = QStringLiteral("b%1 has no qwen4exp MTP graph (added in b%2, PR #29761) and aborts while loading "
                                     "the head")
                          .arg(*head)
                          .arg(kMinQwen4expMtpBuild);
            else
                why = QStringLiteral("b%1 loads the head through its MTP-only mode but aborts with GGML_ASSERT(buffer) "
                                     "while the draft-mtp context is initialised (reproduced on b%2 HIP and Vulkan)")
                          .arg(*head)
                          .arg(kQwen4expMtpHeadVerifiedBuild);
            return {false,
                    QStringLiteral("The separate Qwen3.8 Flash Next MTP head %1 cannot be used: %2. Use a Qwen3.8 Flash "
                                   "Next GGUF with the MTP block embedded (llama.cpp b%3+) or n-gram speculation instead.")
                        .arg(draftFile, why)
                        .arg(kMinQwen4expMtpBuild),
                    head};
        }
    }
    if (!missing.isEmpty()) {
        QString shown = missing.mid(0, 6).join(QStringLiteral(", "));
        if (missing.size() > 6)
            shown += QStringLiteral(" …");
        const QString runtimeName = eschaRuntime ? QStringLiteral("the Escha fork of") : QStringLiteral("mainline");
        return {false,
                QStringLiteral("The MTP sidecar %1 cannot load on %2 llama.cpp: it lacks %3. llama-server loads a "
                               "standalone MTP head with the full %4 loader, so the sidecar must carry the same root "
                               "tensors as the target model (only output.weight may be omitted). Re-convert the head "
                               "with a current converter or use n-gram speculation instead.")
                    .arg(draftFile, runtimeName, shown, draftModel->architecture()),
                std::nullopt};
    }
    if (isMellumMtpSidecar(draftModel)) {
        const auto detected = probe.buildNumber(binary);
        if (detected && *detected < kMinMellumMtpBuild)
            return {false,
                    QStringLiteral("The Mellum 2.1 MTP head %1 needs llama.cpp b%2+ (PR #30612); b%3 has no Mellum MTP "
                                   "graph. Update llama.cpp or use n-gram speculation instead.")
                        .arg(draftFile)
                        .arg(kMinMellumMtpBuild)
                        .arg(*detected),
                    detected};
    }
    const auto spec = draftModel->drafterSpecType();
    if (spec == QStringLiteral("mtp")) {
        const auto detected = probe.buildNumber(binary);
        if (detected && kBrokenNextnBuildStart <= *detected && *detected < kFixedNextnBuild)
            return {false,
                    QStringLiteral("This MTP draft head cannot load on llama.cpp b%1: b%2-b%3 contain the upstream NextN "
                                   "loader regression from PR #28159. Use b%4+ or b%5 and earlier.")
                        .arg(*detected)
                        .arg(kBrokenNextnBuildStart)
                        .arg(kFixedNextnBuild - 1)
                        .arg(kFixedNextnBuild)
                        .arg(kBrokenNextnBuildStart - 1),
                    detected};
    }
    if (draftModel->isLilicorrDrafter()) {
        const auto detected = probe.buildNumber(binary);
        if (detected && *detected < kMinLilicorrBuild)
            return {false,
                    QStringLiteral("The LiLiCorr draft %1 needs llama.cpp b%2+: b11641 (PR #30506) added the lilicorr "
                                   "drafter and b11668 fixed its lattice walk; b%3 cannot use it. Update llama.cpp or use "
                                   "n-gram speculation instead.")
                        .arg(draftFile)
                        .arg(kMinLilicorrBuild)
                        .arg(*detected),
                    detected};
    }
    const Json &draftMd = draftModel->metadata;
    if (draftModel->architecture().toLower().trimmed() == QLatin1String("dflash")) {
        const Json *markov = py::get(draftMd, "dflash.has_markov_context");
        if (markov != nullptr && py::truthy(*markov)) {
            const auto detected = probe.buildNumber(binary);
            if (detected && *detected < kMinInkling2DsparkBuild)
                return {false,
                        QStringLiteral("The Inkling 2 DSpark draft %1 needs llama.cpp b%2+ (PR #32218); b%3 lacks "
                                       "dflash.has_markov_context support. Update llama.cpp or disable the external "
                                       "drafter.")
                            .arg(draftFile)
                            .arg(kMinInkling2DsparkBuild)
                            .arg(*detected),
                        detected};
        }
        const Json *softcap = py::get(draftMd, "dflash.selector_softcap_after_correction");
        if (softcap != nullptr && py::truthy(*softcap)) {
            const auto detected = probe.buildNumber(binary);
            if (detected && *detected < kMinInkling2Dflash2Build)
                return {false,
                        QStringLiteral("The Inkling 2 Mini DFlash2 draft %1 needs llama.cpp b%2+ (PR #33073); b%3 lacks "
                                       "post-correction softcap support. Update llama.cpp or disable the external "
                                       "drafter.")
                            .arg(draftFile)
                            .arg(kMinInkling2Dflash2Build)
                            .arg(*detected),
                        detected};
        }
        if (entryRootTensors(*draftModel, probe).value_or(QSet<QString>{}).contains(QStringLiteral("fc_norm.weight"))) {
            const auto detected = probe.buildNumber(binary);
            if (detected && *detected < kMinSpark25DsparkBuild)
                return {false,
                        QStringLiteral("The Spark 2.5 / X2.6 DSpark draft %1 needs llama.cpp b%2+ (PR #34316); b%3 lacks "
                                       "fc_norm support. Update llama.cpp or disable the external drafter.")
                            .arg(draftFile)
                            .arg(kMinSpark25DsparkBuild)
                            .arg(*detected),
                        detected};
        }
        if (s(py::get(draftMd, "dflash.target_feature_tap")).trimmed().toLower() == QLatin1String("attn_input")) {
            const auto detected = probe.buildNumber(binary);
            if (detected && *detected < kMinQwen4DflashAttnTapBuild)
                return {false,
                        QStringLiteral("The Qwen4 DFlash2 draft %1 requires dflash.target_feature_tap='attn_input' "
                                       "(llama.cpp b%2+, PR #33695); b%3 taps hyper-connection means instead. Update "
                                       "llama.cpp or disable the external drafter.")
                            .arg(draftFile)
                            .arg(kMinQwen4DflashAttnTapBuild)
                            .arg(*detected),
                        detected};
        }
        // int(md.get(key) or 0) for both keys; any failure leaves both 0.
        long long targetHidden = 0, embd = 0;
        {
            const Json *th = py::get(draftMd, "dflash.target_hidden_size");
            const Json *el = py::get(draftMd, "dflash.embedding_length");
            const auto thv = th != nullptr && py::truthy(*th) ? py::toInt(*th) : std::optional<long long>(0);
            const auto elv = el != nullptr && py::truthy(*el) ? py::toInt(*el) : std::optional<long long>(0);
            if (thv && elv) {
                targetHidden = *thv;
                embd = *elv;
            }
        }
        if (targetHidden > 0 && embd > 0 && targetHidden != embd
            && !probe.hasMarkers(binary, {QStringLiteral("dflash 'target_hidden_size' must be positive")})) {
            const auto detected = probe.buildNumber(binary);
            if (detected)
                return {false,
                        QStringLiteral("The DFlash draft %1 expects a multi-stream target projection "
                                       "(dflash.target_hidden_size=%2 vs embedding_length=%3). Mainline llama.cpp "
                                       "(reproduced through b%4 HIP and Vulkan) ignores target_hidden_size in dflash.cpp "
                                       "and aborts with a fc.weight shape mismatch. Run the target model without this "
                                       "draft or use a fork that supports multi-stream DFlash target_hidden_size (e.g. "
                                       "krafton-ai/llama.cpp).")
                            .arg(draftFile)
                            .arg(targetHidden)
                            .arg(embd)
                            .arg(kDflashTargetHiddenSizeVerifiedBuild),
                        detected};
        }
    }

    // DFlash drafts with a custom decoder architecture (dflash.decoder_arch = "laguna": extra attn_gate /
    // enc.aux_norm tensors, 76 vs 69). Mainline through b13044 aborts with "wrong number of tensors".
    if (spec == QStringLiteral("dflash") || spec == QStringLiteral("dspark")) {
        const Json *da = py::get(draftMd, "dflash.decoder_arch");
        const QString decoderArch = (da == nullptr || !py::truthy(*da)) ? QString() : py::q(py::str(*da)).trimmed().toLower();
        static const QSet<QString> known{QStringLiteral("dflash"), QStringLiteral("qwen"), QStringLiteral("qwen3"),
                                         QStringLiteral("qwen35"), QStringLiteral("default")};
        if (!decoderArch.isEmpty() && !known.contains(decoderArch) && !probe.hasMarkers(binary, {QStringLiteral("decoder_arch")})) {
            if (const auto detected = probe.buildNumber(binary))
                return {false,
                        QStringLiteral("The DFlash draft %1 requires custom decoder architecture dflash.decoder_arch='%2' "
                                       "(e.g. extra attn_gate / enc.aux_norm tensors). The selected llama.cpp build (b%3) "
                                       "lacks decoder_arch support and fails with 'wrong number of tensors'. Run without "
                                       "this draft or use a build that supports it.")
                            .arg(draftFile, decoderArch)
                            .arg(*detected),
                        detected};
        }
    }

    // DFlash/DSpark/EAGLE-3 drafts whose target_layers point outside the target's [0, n_layer] range
    // (sentinel 1000 in SenseNova-Loop-9B-DFlash2): llama.cpp asserts lid <= n_layer and aborts.
    if (target != nullptr
        && (spec == QStringLiteral("dflash") || spec == QStringLiteral("dspark") || spec == QStringLiteral("eagle3"))) {
        const QString draftArch = s(py::get(draftMd, "general.architecture")).trimmed();
        const Json *rawLayers = nullptr;
        for (const QString &key : {draftArch + QStringLiteral(".target_layers"), QStringLiteral("dflash.target_layers"),
                                   QStringLiteral("eagle3.target_layers")}) {
            const Json *v = py::get(draftMd, py::s(key));
            if (v != nullptr && py::truthy(*v)) {
                rawLayers = v;
                break;
            }
        }
        if (rawLayers != nullptr && rawLayers->is_array() && !rawLayers->empty()) {
            const Json &tgtMd = target->metadata;
            QString tgtArch = target->architecture();
            if (tgtArch.isEmpty())
                tgtArch = s(py::get(tgtMd, "general.architecture"));
            tgtArch = tgtArch.trimmed();
            long long tgtBlocks = 0, tgtNextn = 0;
            {
                const Json *bc = py::get(tgtMd, py::s(tgtArch + QStringLiteral(".block_count")));
                const Json *nn = py::get(tgtMd, py::s(tgtArch + QStringLiteral(".nextn_predict_layers")));
                const auto bv = bc != nullptr && py::truthy(*bc) ? py::toInt(*bc) : std::optional<long long>(target->nLayers());
                const auto nv = nn != nullptr && py::truthy(*nn) ? py::toInt(*nn) : std::optional<long long>(0);
                if (bv && nv) {
                    tgtBlocks = *bv;
                    tgtNextn = *nv;
                }
            }
            const long long tgtNLayer = tgtBlocks > 0 ? tgtBlocks - std::max<long long>(0, tgtNextn) : 0;
            if (tgtNLayer > 0) {
                QStringList bad;
                for (const auto &lid : *rawLayers) {
                    const auto v = py::toInt(lid);
                    if (v && (*v < 0 || *v > tgtNLayer))
                        bad << QString::number(*v);
                }
                if (!bad.isEmpty())
                    return {false,
                            QStringLiteral("The %1 draft %2 requests target layer index(es) [%3], outside %4's valid range "
                                           "[0, %5]. llama.cpp aborts with GGML_ASSERT(lid <= model.hparams.n_layer()) "
                                           "during context init. Run without this draft (or use embedded MTP when "
                                           "available).")
                                .arg(*spec, draftFile, bad.join(QStringLiteral(", ")), target->name)
                                .arg(tgtNLayer),
                            probe.buildNumber(binary)};
            }
        }
    }

    if (isGemmaBackboneDflash(draftModel)) {
        const auto detected = probe.buildNumber(binary);
        if (detected && *detected < kMinGemmaDflashBuild)
            return {false,
                    QStringLiteral("The Gemma 4 %1 draft %2 needs llama.cpp b%3+ (PR #29226); b%4 only builds "
                                   "Qwen-style DFlash/DSpark graphs. Update llama.cpp or use the Gemma MTP assistant / "
                                   "n-gram speculation instead.")
                        .arg(spec && !spec->isEmpty() ? *spec : QStringLiteral("DFlash"), draftFile)
                        .arg(kMinGemmaDflashBuild)
                        .arg(*detected),
                    detected};
    }
    if (isMimo2MtpSidecar(draftModel)) {
        const auto detected = probe.buildNumber(binary);
        if (detected && *detected < kMinMimo2MtpSidecarBuild)
            return {false,
                    QStringLiteral("The MiMo-V2 MTP head %1 needs llama.cpp b%2+ (PR #29294); b%3 requires the full "
                                   "trunk in every mimo2 file and aborts on an MTP-only head. Update llama.cpp or use "
                                   "n-gram speculation instead.")
                        .arg(draftFile)
                        .arg(kMinMimo2MtpSidecarBuild)
                        .arg(*detected),
                    detected};
    }
    if ((spec == QStringLiteral("dflash") || spec == QStringLiteral("dspark")) && !isGemmaBackboneDflash(draftModel)) {
        const QSet<QString> roots = entryRootTensors(*draftModel, probe).value_or(QSet<QString>{});
        if (roots.contains(QStringLiteral("token_embd.weight")) && !roots.contains(QStringLiteral("output.weight"))) {
            const auto detected = probe.buildNumber(binary);
            if (detected && *detected >= kDflashEmbdAsHeadStart && *detected < kDflashEmbdAsHeadStop)
                return {true,
                        QStringLiteral("The %1 draft %2 carries its own token_embd but no output.weight. llama.cpp b%3 "
                                       "reuses those embeddings as the draft's LM head, so almost no drafted token is "
                                       "accepted; b%4+ (PR #30111) uses the target's head instead. Update llama.cpp for a "
                                       "real speed-up.")
                            .arg(*spec, draftFile)
                            .arg(*detected)
                            .arg(kDflashEmbdAsHeadStop),
                        detected};
        }
    }
    // 5.8.1: a Qwen4 DFlash2 draft converted before PR #33695 lacks target_feature_tap.
    if (target != nullptr && isOfficialQwen4Model(*target) && spec == QStringLiteral("dflash")
        && s(py::get(draftMd, "dflash.target_feature_tap")).trimmed().isEmpty()) {
        const auto detected = probe.buildNumber(binary);
        if (detected && *detected >= kMinQwen4DflashAttnTapBuild)
            return {true,
                    QStringLiteral("The Qwen4 DFlash2 draft %1 has no dflash.target_feature_tap metadata (pre-PR #33695 "
                                   "conversion). llama.cpp b%2+ expects dflash.target_feature_tap='attn_input' to tap "
                                   "Qwen4's mixed attention inputs; without it acceptance drops sharply (~24%). "
                                   "Re-convert the draft with llama.cpp b13382+ or use embedded MTP.")
                        .arg(draftFile)
                        .arg(kMinQwen4DflashAttnTapBuild),
                    detected};
    }
    if (!draftModel->isDflash2Drafter()) {
        if (target != nullptr && target->architecture().toLower() == QLatin1String("kimi-k3")) {
            const auto detected = probe.buildNumber(binary);
            if (detected && *detected < 10853)
                return {true,
                        QStringLiteral("Kimi-K3 model-based speculation uses full host checkpoints on this build. "
                                       "Bounded recurrent rollback requires llama.cpp b10853+; performance and transient "
                                       "host memory differ. Update the runtime or disable the external drafter."),
                        detected};
        }
        return {true, QString(), std::nullopt};
    }
    const auto detected = probe.buildNumber(binary);
    const QString version = probe.versionOutput(binary);
    const auto commit = llama::parseCommit(version);
    if (commit && (commit->startsWith(QLatin1String("5ecbe1ac")) || commit->startsWith(QLatin1String("1deefcca"))))
        return {true, QString(), detected};
    if (version.toCaseFolded().contains(QLatin1String("dflash2")))
        return {true, QString(), detected};
    if (detected && *detected >= kMinMainlineDflash2Build)
        return {true, QString(), detected};
    if (!detected)
        return {true,
                QStringLiteral("Could not verify DFlash2 support in the selected llama.cpp binary. Use mainline b%1+ or "
                               "a reviewed PR #27342 build for this 81-tensor sidecar.")
                    .arg(kMinMainlineDflash2Build),
                std::nullopt};
    const QString commitLabel = commit ? QStringLiteral(" (%1)").arg(*commit) : QString();
    return {false,
            QStringLiteral("Qwen3.8 DFlash2 requires mainline llama.cpp b%1+ (or reviewed PR #27342); selected b%2%3 "
                           "only has the older DFlash graph. Update llama.cpp or choose the model's embedded MTP head.")
                .arg(kMinMainlineDflash2Build)
                .arg(*detected)
                .arg(commitLabel),
            detected};
}

} // namespace autotuner::tuning
