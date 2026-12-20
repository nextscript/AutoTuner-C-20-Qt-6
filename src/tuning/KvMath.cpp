#include "tuning/KvMath.h"

#include "gguf/ModelMetadata.h"
#include "tuning/CommandAdapt.h"
#include "tuning/Preflight.h"

#include <QRegularExpression>
#include <QSet>

namespace autotuner::tuning {

const QStringList &kvHeadCountSuffixes()
{
    static const QStringList s = {QStringLiteral("attention.head_count_kv"), QStringLiteral("attention.kv_head_count"),
                                  QStringLiteral("attention.num_key_value_heads"), QStringLiteral("kv_head_count"),
                                  QStringLiteral("num_key_value_heads")};
    return s;
}

namespace {

long long archInt(const Json &md, const QString &arch, const char *suffix)
{
    return metadataArchInt(md, arch, {QString::fromLatin1(suffix)});
}

constexpr double kMiB = 1024.0 * 1024.0;

const QSet<QString> &recurrentArchs()
{
    static const QSet<QString> s = {QStringLiteral("mamba"), QStringLiteral("mamba2"), QStringLiteral("rwkv6"),
                                    QStringLiteral("rwkv6qwen2"), QStringLiteral("rwkv7"), QStringLiteral("arwkv7")};
    return s;
}

} // namespace

double kvPerTokenForInterleavedAttention(const Json &md, const QString &arch, Json heads)
{
    const Json *patternPtr = metadataArchValue(md, arch, {QStringLiteral("attention.sliding_window_pattern")});
    Json pattern = patternPtr ? *patternPtr : Json(nullptr);
    long long kl = archInt(md, arch, "attention.key_length");
    long long vl = archInt(md, arch, "attention.value_length");
    const long long nHeads = archInt(md, arch, "attention.head_count");
    const long long embd = archInt(md, arch, "embedding_length");
    const long long nLayers = archInt(md, arch, "block_count");

    if (nLayers > 1 && heads.is_array() && !heads.empty() && (long long)heads.size() < nLayers) {
        const Json scalar = heads[0];
        heads = Json::array();
        for (long long i = 0; i < nLayers; ++i)
            heads.push_back(scalar);
    }
    if (nLayers > 1 && pattern.is_array() && !pattern.empty() && (long long)pattern.size() < nLayers) {
        const Json scalar = pattern[0];
        pattern = Json::array();
        for (long long i = 0; i < nLayers; ++i)
            pattern.push_back(scalar);
    }
    // 5.7.2: load-time-looped architectures (inkling2_loop: 24 physical blocks
    // -> 48 KV cache slots, 4 -> 8 full-attention layers).
    if (heads.is_array())
        heads = gguf::expandLoopArray(md, heads);
    if (pattern.is_array() && !pattern.empty())
        pattern = gguf::expandLoopArray(md, pattern);
    if (kl <= 0 || vl <= 0) {
        if (nHeads > 0 && embd > 0) {
            const long long headSize = std::max<long long>(1, embd / nHeads);
            if (kl <= 0)
                kl = headSize;
            if (vl <= 0)
                vl = headSize;
        } else {
            return 0.0;
        }
    }
    // Interleaved MLA (bailingmoe3 / Ling-3.0-flash, raon1) stores only the K latent.
    if (metadataIsMla(md, arch))
        vl = 0;
    long long fullKv = 0;
    if (pattern.is_array() && !pattern.empty()) {
        for (size_t i = 0; i < heads.size(); ++i) {
            if (i >= pattern.size())
                break;
            if (!py::truthy(pattern[i]))
                if (auto h = py::toInt(heads[i]))
                    fullKv += *h;
        }
    } else {
        for (const auto &h : heads)
            if (auto v = py::toInt(h))
                fullKv += *v;
    }
    if (fullKv <= 0)
        return 0.0;
    return double(fullKv * (kl + vl) * 2) / kMiB;
}

bool metadataIsMla(const Json &md, const QString &arch)
{
    return archInt(md, arch, "attention.key_length_mla") > 0 && archInt(md, arch, "attention.value_length_mla") > 0;
}

namespace {

// attention.kv_source_layers of a deepseek41 GGUF, nullptr when absent or empty.
const Json *deepseek41KvSources(const Json &md, const QString &arch)
{
    if (arch.toLower() != QLatin1String("deepseek41"))
        return nullptr;
    const Json *sources = metadataArchValue(md, arch, {QStringLiteral("attention.kv_source_layers")});
    return sources != nullptr && sources->is_array() && !sources->empty() ? sources : nullptr;
}

} // namespace

bool metadataIsKOnlyKv(const Json &md, const QString &arch)
{
    return metadataIsMla(md, arch) || deepseek41KvSources(md, arch) != nullptr;
}

double kvPerTokenTotalMbFromMetadata(const Json &md)
{
    if (!py::truthy(md))
        return 0.0;
    const Json *archV = py::get(md, "general.architecture");
    if (archV == nullptr || !py::truthy(*archV))
        return 0.0;
    const QString arch = py::q(py::str(*archV));
    // 5.7.2: all-SWA checkpoints and drafters have no context-scaling KV.
    if (gguf::isAllSlidingWindow(md))
        return 0.0;
    const Json *nkvRaw = metadataArchValue(md, arch, kvHeadCountSuffixes());
    if (nkvRaw != nullptr && nkvRaw->is_array() && !nkvRaw->empty())
        return kvPerTokenForInterleavedAttention(md, arch, *nkvRaw);

    long long nLayers = gguf::attentionLayerCount(md);
    if (nLayers <= 0)
        nLayers = archInt(md, arch, "block_count");
    const long long nHeads = archInt(md, arch, "attention.head_count");
    long long nKv = metadataArchInt(md, arch, kvHeadCountSuffixes());
    const long long embd = archInt(md, arch, "embedding_length");
    long long kl = archInt(md, arch, "attention.key_length");
    long long vl = archInt(md, arch, "attention.value_length");
    if (nLayers <= 0)
        return 0.0;
    if (kl <= 0 || vl <= 0) {
        if (nHeads > 0 && embd > 0) {
            const long long headSize = std::max<long long>(1, embd / nHeads);
            if (kl <= 0)
                kl = headSize;
            if (vl <= 0)
                vl = headSize;
        } else {
            return 0.0;
        }
    }
    if (nKv <= 0)
        nKv = nHeads > 0 ? nHeads : 1;
    if (arch.toLower() == QLatin1String("gpt-oss") && archInt(md, arch, "attention.sliding_window") > 0
        && metadataArchValue(md, arch, {QStringLiteral("attention.sliding_window_pattern")}) == nullptr)
        nLayers = (nLayers + 1) / 2;
    // 5.8.2: deepseek41 (llama_kv_cache_dsv4) stores compressed K-only latents of width
    // key_length + indexer.key_length for the kv_source_layers only, each divided by its compress
    // ratio, plus up to one mirror layer on multi-GPU splits (297.50 MiB at 131k in q8_0 on b13435).
    if (const Json *sources = deepseek41KvSources(md, arch); sources != nullptr && kl > 0) {
        const Json *ratios = metadataArchValue(md, arch, {QStringLiteral("attention.compress_ratios")});
        double effLayers = 0.0;
        for (const auto &raw : *sources) {
            const auto src = py::toInt(raw);
            if (!src)
                continue;
            long long ratio = 1;
            if (ratios != nullptr && ratios->is_array() && *src >= 0 && *src < (long long)ratios->size())
                ratio = std::max<long long>(1, py::toInt((*ratios)[size_t(*src)]).value_or(1));
            effLayers += 1.0 / double(ratio);
        }
        if (effLayers > 0.0) {
            const long long width = kl + std::max<long long>(0, archInt(md, arch, "attention.indexer.key_length"));
            return (effLayers + 1.0) * double(nKv) * double(width) * 2.0 / kMiB;
        }
    }
    if (metadataIsMla(md, arch))
        vl = 0;
    return double(nLayers * nKv * (kl + vl) * 2) / kMiB;
}

std::pair<double, double> kvPerTokenPartsMbFromMetadata(const Json &md)
{
    const double total = kvPerTokenTotalMbFromMetadata(md);
    if (total <= 0)
        return {0.0, 0.0};
    const Json *archV = py::get(md, "general.architecture");
    const QString arch = archV == nullptr ? QString() : py::q(py::strOrEmpty(*archV));
    if (metadataIsKOnlyKv(md, arch))
        return {total, 0.0};
    long long kl = archInt(md, arch, "attention.key_length");
    long long vl = archInt(md, arch, "attention.value_length");
    if (kl <= 0 || vl <= 0) {
        const long long nHeads = archInt(md, arch, "attention.head_count");
        const long long embd = archInt(md, arch, "embedding_length");
        if (nHeads > 0 && embd > 0) {
            const long long headSize = std::max<long long>(1, embd / nHeads);
            kl = kl > 0 ? kl : headSize;
            vl = vl > 0 ? vl : headSize;
        }
    }
    const long long denom = kl + vl;
    double keyMb, valueMb;
    if (denom <= 0) {
        keyMb = total / 2.0;
        valueMb = total / 2.0;
    } else {
        keyMb = total * double(kl) / double(denom);
        valueMb = total * double(vl) / double(denom);
    }
    if (arch.toLower() == QLatin1String("qwen4exp")) {
        const long long nAttention = gguf::attentionLayerCount(md);
        const long long indexerKl = archInt(md, arch, "attention.indexer.key_length");
        if (nAttention > 0 && indexerKl > 0 && vl > 0) {
            keyMb += double(nAttention * indexerKl * 2) / kMiB;
            valueMb += double(nAttention * vl * 2) / kMiB;
        }
    } else if (arch.toLower() == QLatin1String("nemochonk")) {
        // 5.8.3: K-only indexer cache (1 head x indexer key length) on every MQA/DSA layer.
        const long long nAttention = gguf::attentionLayerCount(md);
        const long long indexerKl = archInt(md, arch, "attention.indexer.key_length");
        if (nAttention > 0 && indexerKl > 0)
            keyMb += double(nAttention * indexerKl * 2) / kMiB;
    }
    return {keyMb, valueMb};
}

double kvPerTokenMbFromMetadata(const Json &md)
{
    const auto [k, v] = kvPerTokenPartsMbFromMetadata(md);
    return k + v;
}

std::pair<double, double> embeddedMtpKvPartsMb(const gguf::ModelEntry &model, double baseKMb, double baseVMb)
{
    const Json &md = model.metadata;
    const Json *archV = py::get(md, "general.architecture");
    const QString arch = archV == nullptr ? QString() : py::q(py::strip(py::strOrEmpty(*archV)));
    if (arch.isEmpty() || (baseKMb + baseVMb) <= 0)
        return {0.0, 0.0};
    const long long nextn = archInt(md, arch, "nextn_predict_layers");
    if (nextn <= 0)
        return {0.0, 0.0};
    const long long totalLayers = gguf::layerCount(md);
    const long long nAttn = gguf::attentionLayerCount(md);
    if (totalLayers <= nextn || nAttn <= 0)
        return {0.0, 0.0};
    long long mtpAttn = 0;
    const Json *rec = metadataArchValue(md, arch, {QStringLiteral("attention.recurrent_layers")});
    const Json *kvHeads = metadataArchValue(md, arch, kvHeadCountSuffixes());
    if (rec != nullptr && rec->is_array() && (long long)rec->size() >= totalLayers) {
        for (long long i = totalLayers - nextn; i < totalLayers; ++i)
            if (!py::truthy((*rec)[size_t(i)]))
                ++mtpAttn;
    } else if (kvHeads != nullptr && kvHeads->is_array() && (long long)kvHeads->size() >= totalLayers) {
        // 5.8.3: a per-layer KV-head array says which trailing layers hold KV.
        for (long long i = totalLayers - nextn; i < totalLayers; ++i)
            if (py::toInt((*kvHeads)[size_t(i)]).value_or(0) > 0)
                ++mtpAttn;
    } else {
        const long long interval = archInt(md, arch, "full_attention_interval");
        if (interval > 1) {
            const long long trunkAttn = (totalLayers - nextn) / interval;
            mtpAttn = std::max<long long>(0, nAttn - trunkAttn);
        } else {
            mtpAttn = std::min(nextn, nAttn);
        }
    }
    mtpAttn = std::min({mtpAttn, nextn, nAttn});
    if (mtpAttn <= 0)
        return {0.0, 0.0};
    const double share = double(mtpAttn) / double(nAttn);
    return {baseKMb * share, baseVMb * share};
}

double swaKvCacheGbFromMetadata(const Json &md, const QString &cacheK, const QString &cacheV, long long nParallel,
                                long long ubatch)
{
    if (!py::truthy(md))
        return 0.0;
    const Json *archV = py::get(md, "general.architecture");
    const QString arch = archV == nullptr ? QString() : py::q(py::strip(py::strOrEmpty(*archV)));
    if (arch.isEmpty())
        return 0.0;
    const long long sw = archInt(md, arch, "attention.sliding_window");
    if (sw <= 0)
        return 0.0;
    const long long nPhys = gguf::layerCount(md);
    if (nPhys <= 0)
        return 0.0;
    // 5.8.2: deepseek41 keeps a raw K-only SWA cache on every layer plus about 1 MiB per layer of
    // RoPE rotation buffers, without a sliding_window_pattern array.
    if (arch.toLower() == QLatin1String("deepseek41")) {
        const long long keyLength = archInt(md, arch, "attention.key_length");
        if (keyLength <= 0)
            return 0.0;
        const long long kvHeads = std::max<long long>(1, metadataArchInt(md, arch, kvHeadCountSuffixes()));
        const long long raw = std::max<long long>(1, sw) * std::max<long long>(1, nParallel)
                              + std::max<long long>(0, ubatch);
        const long long swaCells = ((raw + 255) / 256) * 256;
        const double keyBytes = double(nPhys * kvHeads * keyLength * 2 * swaCells) * kvQuantFactor(cacheK);
        const double rotationBytes = double(nPhys * 1024 * 1024);
        return (keyBytes + rotationBytes) / (1024.0 * 1024.0 * 1024.0);
    }
    const Json *pattern = metadataArchValue(md, arch, {QStringLiteral("attention.sliding_window_pattern")});
    if (pattern == nullptr || !pattern->is_array() || pattern->empty())
        return 0.0;
    auto head = [&](const Json &list) {
        Json src = list;
        if (nPhys > 1 && (long long)src.size() < nPhys) {
            const Json scalar = src[0];
            src = Json::array();
            for (long long i = 0; i < nPhys; ++i)
                src.push_back(scalar);
        }
        Json out = Json::array();
        for (long long i = 0; i < std::min<long long>(nPhys, (long long)src.size()); ++i)
            out.push_back(src[size_t(i)]);
        return gguf::expandLoopArray(md, out);
    };
    const Json pat = head(*pattern);

    const long long nHeads = archInt(md, arch, "attention.head_count");
    const long long embd = archInt(md, arch, "embedding_length");
    long long kl = archInt(md, arch, "attention.key_length_swa");
    if (kl == 0)
        kl = archInt(md, arch, "attention.key_length");
    long long vl = archInt(md, arch, "attention.value_length_swa");
    if (vl == 0)
        vl = archInt(md, arch, "attention.value_length");
    if ((kl <= 0 || vl <= 0) && nHeads > 0 && embd > 0) {
        const long long headSize = std::max<long long>(1, embd / nHeads);
        kl = kl > 0 ? kl : headSize;
        vl = vl > 0 ? vl : headSize;
    }
    if (kl <= 0 || vl <= 0)
        return 0.0;
    if (metadataIsMla(md, arch))
        vl = 0;

    Json kvList;
    const Json *rawKv = metadataArchValue(md, arch, kvHeadCountSuffixes());
    if (rawKv != nullptr && rawKv->is_array() && !rawKv->empty()) {
        kvList = head(*rawKv);
    } else {
        long long scalarKv = metadataArchInt(md, arch, kvHeadCountSuffixes());
        if (scalarKv <= 0)
            scalarKv = nHeads > 0 ? nHeads : 1;
        kvList = Json::array();
        for (size_t i = 0; i < pat.size(); ++i)
            kvList.push_back(scalarKv);
    }
    long long swaKvHeads = 0;
    for (size_t i = 0; i < std::min(pat.size(), kvList.size()); ++i)
        if (py::truthy(pat[i]))
            if (auto h = py::toInt(kvList[i]))
                swaKvHeads += std::max<long long>(0, *h);
    if (swaKvHeads <= 0)
        return 0.0;
    // llama.cpp pads the SWA cache to 256 cells around sw * n_parallel + ubatch.
    const long long rawCells = std::max<long long>(1, sw) * std::max<long long>(1, nParallel)
                               + std::max<long long>(0, ubatch);
    const long long cells = ((rawCells + 255) / 256) * 256;
    const double bytesK = double(swaKvHeads * kl * 2 * cells) * kvQuantFactor(cacheK);
    const double bytesV = double(swaKvHeads * vl * 2 * cells) * kvQuantFactor(cacheV);
    return (bytesK + bytesV) / (1024.0 * 1024.0 * 1024.0);
}

double recurrentStateGbFromMetadata(const Json &md, long long nParallel, long long snapshotCount, bool rsReplay)
{
    if (!py::truthy(md))
        return 0.0;
    const Json *archV = py::get(md, "general.architecture");
    const QString arch = archV == nullptr ? QString() : py::q(py::strOrEmpty(*archV)).toLower();
    if (arch.isEmpty())
        return 0.0;
    const long long totalLayers = gguf::effectiveLayerCount(md); // 5.7.2: loop slots
    if (totalLayers <= 0 || !gguf::isHybridArchitecture(md))
        return 0.0;
    // Hybrid-parallel blocks with attention AND shortconv/SSM on every layer.
    static const QSet<QString> allLayerRecurrent = {QStringLiteral("inkling2"), QStringLiteral("inkling2_loop"),
                                                    QStringLiteral("falcon_h1"), QStringLiteral("falcon-h1"),
                                                    QStringLiteral("zaya1")};
    const long long recurrentLayers = recurrentArchs().contains(arch) || allLayerRecurrent.contains(arch)
                                          ? totalLayers
                                          : std::max<long long>(0, totalLayers - gguf::attentionLayerCount(md));
    if (recurrentLayers <= 0)
        return 0.0;
    const long long nEmbd = archInt(md, arch, "embedding_length");
    const long long nHeads = archInt(md, arch, "attention.head_count");
    long long keyLength = archInt(md, arch, "attention.key_length");
    const long long conv = archInt(md, arch, "ssm.conv_kernel");
    const long long inner = archInt(md, arch, "ssm.inner_size");
    const long long state = archInt(md, arch, "ssm.state_size");
    const long long groups = archInt(md, arch, "ssm.group_count");
    long long r = 0, sEl = 0;
    const long long wkvHead = archInt(md, arch, "wkv.head_size");
    if (wkvHead > 0 && nEmbd > 0) {
        const long long shifts = std::max<long long>(1, archInt(md, arch, "token_shift_count"));
        r = shifts * nEmbd;
        sEl = nEmbd * wkvHead;
    } else {
        const long long shortconv = archInt(md, arch, "shortconv.l_cache");
        const long long kdaHead = archInt(md, arch, "kda.head_dim");
        if (shortconv > 0 && nEmbd > 0) {
            if (arch == QLatin1String("inkling2") || arch == QLatin1String("inkling2_loop")) {
                // src/models/inkling2.cpp: n_sconv_channels = max_l(2 * n_embd_k_gqa(l) + 2 * n_embd).
                const Json *rawKv = metadataArchValue(md, arch, kvHeadCountSuffixes());
                long long maxKv = 0;
                if (rawKv != nullptr && rawKv->is_array()) {
                    for (const auto &item : *rawKv)
                        if (auto v = py::toInt(item))
                            maxKv = std::max(maxKv, *v);
                } else {
                    maxKv = metadataArchInt(md, arch, kvHeadCountSuffixes());
                }
                if (maxKv <= 0)
                    maxKv = nHeads;
                long long kl = keyLength;
                if (kl <= 0 && nHeads > 0)
                    kl = std::max<long long>(1, nEmbd / nHeads);
                const long long channels = (maxKv > 0 && kl > 0) ? 2 * maxKv * kl + 2 * nEmbd : nEmbd;
                r = channels * std::max<long long>(0, shortconv - 1);
            } else {
                r = nEmbd * std::max<long long>(0, shortconv - 1);
            }
        } else if (kdaHead > 0 && nHeads > 0) {
            r = 3 * std::max<long long>(0, conv - 1) * nHeads * kdaHead;
            sEl = kdaHead * kdaHead * nHeads;
        } else if (arch == QLatin1String("minimax-01") || arch == QLatin1String("minimax_01")) {
            if (keyLength <= 0 && nHeads > 0 && nEmbd > 0)
                keyLength = std::max<long long>(1, nEmbd / nHeads);
            if (keyLength > 0 && nHeads > 0)
                sEl = keyLength * keyLength * nHeads;
        } else if (arch == QLatin1String("nemochonk") && groups > 0 && state > 0 && inner > 0) {
            // 5.8.3, src/models/nemochonk.cpp: Householder r = 3 GDP layers with a square state per group
            // (54.19 MiB per slot for the Nano model).
            constexpr long long kHouseholder = 3;
            const long long channels = groups * (state + kHouseholder * (state + inner / groups));
            r = conv > 0 ? (conv - 1) * channels : 0;
            sEl = state * state * groups;
        } else {
            if (conv > 0 && inner > 0)
                r = std::max<long long>(0, conv - 1)
                    * (inner + 2 * std::max<long long>(0, groups) * std::max<long long>(0, state));
            if (state > 0 && inner > 0)
                sEl = state * inner;
        }
    }
    const long long perLayer = r + sEl;
    if (perLayer <= 0)
        return 0.0;
    // 5.8.0: rs_replay (b12977+ GDN/KDA) keeps one committed state per slot.
    const long long rows = rsReplay ? std::max<long long>(1, nParallel)
                                    : std::max<long long>(1, nParallel) * (1 + std::max<long long>(0, snapshotCount));
    const double totalBytes = double(recurrentLayers) * double(perLayer) * double(rows) * 4.0;
    return totalBytes / (1024.0 * 1024.0 * 1024.0);
}

double resolveKvPerTokenMb(const gguf::ModelEntry &model, double paramsBillion)
{
    const double md = kvPerTokenMbFromMetadata(model.metadata);
    return md > 0 ? md : kvPerTokenMbF16(paramsBillion);
}

std::pair<double, double> resolveKvPerTokenPartsMb(const gguf::ModelEntry &model, double paramsBillion)
{
    const auto [k, v] = kvPerTokenPartsMbFromMetadata(model.metadata);
    if (k + v > 0)
        return {k, v};
    const Json *archV = py::get(model.metadata, "general.architecture");
    const QString arch = archV == nullptr ? QString() : py::q(py::strOrEmpty(*archV)).toLower();
    if (recurrentArchs().contains(arch))
        return {1e-6, 1e-6};
    const double total = kvPerTokenMbF16(paramsBillion);
    return {total / 2.0, total / 2.0};
}

double kvQuantFactor(const QString &quant)
{
    const QString q = quant.toLower();
    if (q == QLatin1String("f32") || q == QLatin1String("fp32"))
        return 2.0;
    if (q == QLatin1String("f16") || q == QLatin1String("fp16") || q == QLatin1String("bf16"))
        return 1.0;
    if (q == QLatin1String("f8_e4m3") || q == QLatin1String("fp8"))
        return 0.50;
    // QK8_1 = 32 elements, block_q8_1 = 36 bytes (2 x fp16 + 32 B) = 36/64.
    if (q == QLatin1String("q8_1"))
        return 0.5625;
    if (q == QLatin1String("q8_0") || q == QLatin1String("q8"))
        return 0.55;
    if (q == QLatin1String("q5_0") || q == QLatin1String("q5_1") || q == QLatin1String("q5"))
        return 0.40;
    if (q == QLatin1String("q4_0") || q == QLatin1String("q4_1") || q == QLatin1String("q4") || q == QLatin1String("iq4_nl"))
        return 0.32;
    // Q2_1 (llama.cpp PR #33243, drafted as "Q2_0M"): blocks of 64 elements,
    // fp16 d + fp16 m + 16 bytes of 2-bit codes = 20 bytes = 2.50 bpw, i.e.
    // 0.156 of f16, plus the same allocator/alignment margin the other
    // block formats carry here (q4_0: 4.5 bpw -> 0.32).
    if (q == QLatin1String("q2_1") || q == QLatin1String("q2_0m"))
        return 0.18;
    // Q2_0: same 64-element blocks with only the fp16 d = 18 bytes = 2.25 bpw.
    if (q == QLatin1String("q2_0"))
        return 0.16;
    if (q == QLatin1String("turbo4"))
        return 0.27;
    if (q == QLatin1String("turbo3") || q == QLatin1String("tq3_0"))
        return 0.24;
    if (q == QLatin1String("turbo3_tcq"))
        return 0.20;
    if (q == QLatin1String("turbo2"))
        return 0.16;
    if (q == QLatin1String("turbo2_tcq"))
        return 0.13;
    return 0.55;
}

const QSet<QString> &knownMoeArchs()
{
    static const QSet<QString> knownMoe = {
        QStringLiteral("afmoe"), QStringLiteral("arctic"), QStringLiteral("bailingmoe"), QStringLiteral("bailingmoe2"),
        QStringLiteral("bailingmoe2.5"), QStringLiteral("bailingmoe3"), QStringLiteral("bailingmoe2_5"),
        QStringLiteral("bailing_hybrid"), QStringLiteral("clef-omni"), QStringLiteral("cohere2moe"), QStringLiteral("dbrx"), QStringLiteral("deepseek"),
        QStringLiteral("deepseek2"), QStringLiteral("deepseek32"), QStringLiteral("deepseek4"), QStringLiteral("deepseek41"),
        QStringLiteral("dots1"), QStringLiteral("ergo"), QStringLiteral("ernie4_5-moe"), QStringLiteral("ernie4_5_moe"), QStringLiteral("exaone-moe"),
        QStringLiteral("glm4moe"), QStringLiteral("glm5next"), QStringLiteral("glm5-next"), QStringLiteral("gpt-oss"),
        QStringLiteral("granitemoe"), QStringLiteral("granitemoehybrid"), QStringLiteral("grok"), QStringLiteral("grovemoe"),
        QStringLiteral("hunyuan-moe"), QStringLiteral("hunyuan_moe"), QStringLiteral("hyv4"), QStringLiteral("hy_v4"),
        QStringLiteral("hy_v4_flash"), QStringLiteral("jamba"), QStringLiteral("kimi-k3"), QStringLiteral("kimi_k3"), QStringLiteral("kimi-k31"),
        QStringLiteral("kimi-linear"), QStringLiteral("lfm2moe"), QStringLiteral("llada-moe"), QStringLiteral("llada_moe"),
        QStringLiteral("mellum"), QStringLiteral("metis16"), QStringLiteral("minicpm5_moe"), QStringLiteral("minimax-01"), QStringLiteral("minimax-m2"),
        QStringLiteral("minimax-m3"), QStringLiteral("nemochonk"), QStringLiteral("nemotron_h_moe"), QStringLiteral("nemotron-h-moe"),
        QStringLiteral("nomic-bert-moe"), QStringLiteral("olala"), QStringLiteral("olmoe"), QStringLiteral("phimoe"), QStringLiteral("beam"),
        QStringLiteral("clover_moe"), QStringLiteral("flint"), QStringLiteral("inkling2"),
        QStringLiteral("inkling2_loop"), QStringLiteral("kolibri1"), QStringLiteral("bienenelfe1"), QStringLiteral("mistral-large4"),
        QStringLiteral("muse-spark"), QStringLiteral("raon1"), QStringLiteral("xing4_0"), QStringLiteral("zaya1"), QStringLiteral("qwen2moe"), QStringLiteral("qwen3moe"),
        QStringLiteral("qwen3vlmoe"), QStringLiteral("qwen35moe"), QStringLiteral("qwen4exp"), QStringLiteral("step35"),
        // 5.7.6: ERNIE 5.5 Flash, GigaChat 4 / 3.5, Step 5 (Preview / VL).
        QStringLiteral("ernie5_5"), QStringLiteral("gigachat35"), QStringLiteral("gigachat4"), QStringLiteral("step5"),
        QStringLiteral("step5_vl"),
    };
    return knownMoe;
}

const QRegularExpression &moeFilenameRegex()
{
    static const QRegularExpression fileRe(
        QStringLiteral("(?<![A-Za-z0-9])(\\d+(?:\\.\\d+)?)B[-_.]?A(\\d+(?:\\.\\d+)?)B(?![A-Za-z0-9])"),
        QRegularExpression::CaseInsensitiveOption);
    return fileRe;
}

const QStringList &moeAltKeySuffixes()
{
    static const QStringList suffixes = {QStringLiteral(".expert_count"), QStringLiteral(".num_local_experts"),
                                         QStringLiteral(".num_experts"), QStringLiteral(".moe.expert_count")};
    return suffixes;
}

bool isDenseQwen4exp(const Json &md)
{
    // Stripped stubs without expert keys and feed_forward_length keep the MoE fallback of
    // legacy qwen4exp fixtures; dense Qwen4 checkpoints stay out of MoE placement.
    if (!py::truthy(md))
        return false;
    const Json *archV = py::get(md, "general.architecture");
    const QString arch = archV == nullptr ? QString() : py::q(py::strOrEmpty(*archV)).trimmed();
    if (arch.toLower() != QLatin1String("qwen4exp"))
        return false;
    for (const QString &suffix : moeAltKeySuffixes())
        if (const Json *v = py::get(md, py::s(arch + suffix)))
            if (auto n = py::toInt(*v))
                return *n <= 0;
    if (metadataArchInt(md, arch, {QStringLiteral("expert_feed_forward_length")}) > 0
        || metadataArchInt(md, arch, {QStringLiteral("expert_used_count")}) > 0)
        return false;
    return metadataArchInt(md, arch, {QStringLiteral("feed_forward_length")}) > 0;
}

long long moeExpertCount(const gguf::ModelEntry &model)
{
    const QStringList &suffixes = moeAltKeySuffixes();
    const QSet<QString> &knownMoe = knownMoeArchs();
    const Json &md = model.metadata;
    if (py::truthy(md)) {
        const Json *arch = py::get(md, "general.architecture");
        if (arch != nullptr && py::truthy(*arch)) {
            const QString a = py::q(py::str(*arch));
            for (const QString &suffix : suffixes)
                if (const Json *v = py::get(md, py::s(a + suffix)))
                    if (auto n = py::toInt(*v); n && *n > 0)
                        return *n;
        }
        for (auto it = md.begin(); it != md.end(); ++it) {
            const QString k = py::q(it.key());
            bool match = false;
            for (const QString &suffix : suffixes)
                if (k.endsWith(suffix))
                    match = true;
            if (match)
                if (auto n = py::toInt(it.value()); n && *n > 0)
                    return *n;
        }
    }
    if (isDenseQwen4exp(md))
        return 0;
    const Json *archV = py::get(md, "general.architecture");
    const QString arch = archV == nullptr ? QString() : py::q(py::strOrEmpty(*archV)).toLower();
    if (knownMoe.contains(arch))
        return 2;
    if (moeFilenameRegex().match(model.name).hasMatch())
        return 2;
    return 0;
}

} // namespace autotuner::tuning
