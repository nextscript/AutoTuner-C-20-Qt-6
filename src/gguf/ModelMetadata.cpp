#include "gguf/ModelMetadata.h"

#include <array>
#include <cmath>
#include <set>
#include <string_view>

namespace autotuner::gguf {

namespace {

const std::set<std::string> kDrafterArchs = {"eagle3", "dflash", "dspark"};

const std::set<std::string> kRecurrentArchs = {"mamba", "mamba2", "rwkv6", "rwkv6qwen2", "rwkv7", "arwkv7"};

const std::set<std::string> kHybridArchs = {
    "nemotron_h", "nemotron-h", "nemotron_h_moe", "nemotron-h-moe", "granitemoehybrid", "granite-h",
    "granite_h", "jamba", "bamba", "bailing_hybrid", "bailingmoe2.5", "bailingmoe2_5", "bailingmoe3",
    "falcon_h1", "falcon-h1", "granitehybrid", "deepseek4", "plamo2", "zamba2", "lfm2", "lfm2moe", "lfm3",
    "zaya1", "zonos3", "inkling2", "inkling2_loop", "raon1", "raon1nano", "sensenova_loop",
    "metis16", "clover_moe", "deepseek41", "qwen3next", "kimi-linear", "kimi_linear", "kimi-k3", "kimi_k3",
    "kimi-k31", "glm5next", "glm5-next", "hyv4", "hy_v4", "hy_v4_flash", "qwen35", "qwen35moe", "qwen4exp",
    "ernie5_5", "gigachat4", "gigachat35", // 5.7.6: PR #33875 / #32767 / #25342
    "nemochonk", "quokka",                 // 5.8.3: PR #35028 (GDP + MQA/DSA), fork (GDN + gated attention)
    "quark",                               // 5.8.8: PR #34041 (SWA-256 + shortconv, global GQA)
    "minimax-01",
    "minimax_01", "rwkv6", "rwkv7",
};

const std::set<std::string> kDiffusionArchs = {
    "dream", "llada", "llada-moe", "llada_moe", "rnd1", "diffusion-gemma", "diffusion_gemma", "diffusiongemma",
};

constexpr std::array<const char *, 6> kNonThinkingNameHints = {
    "coder", "embedding", "reranker", "captioner", "instruct-2507", "non-thinking",
};
constexpr std::array<const char *, 7> kThinkingTemplateMarkers = {
    "<think>", "</think>", "<|think|>", "enable_thinking", "reasoning_content", "thinking_budget",
    "preserve_thinking",
};
constexpr std::array<const char *, 9> kThinkingNameHints = {
    "gemma", "deepseek-r", "qwq", "granite-4.2", "granite4.2", "granite-4-2", "granite4_2", "reasoning",
    "thinking",
};
constexpr std::array<const char *, 15> kToolUseTemplateMarkers = {
    "<tool_call>", "</tool_call>", "<|tool_call_begin|>", "<|tool_calls_begin|>", "<|tool|>",
    "<|tool_results|>", "tool_calls", "function_call", "<|im_start|>tool", "[TOOL_CALLS]",
    "[AVAILABLE_TOOLS]", "{{ tools }}", "{%- if tools", "{% if tools", "if tools is defined",
};
constexpr std::array<const char *, 7> kToolUseNameHints = {
    "hermes", "functionary", "granite-4.2", "granite4.2", "granite-4-2", "granite4_2", "tool",
};
constexpr std::array<const char *, 4> kNonToolUseNameHints = {"embedding", "reranker", "captioner", "base"};

template <size_t N> bool anyIn(const std::string &haystack, const std::array<const char *, N> &needles)
{
    for (const char *n : needles)
        if (haystack.find(n) != std::string::npos)
            return true;
    return false;
}

bool isList(const Json *v)
{
    return v != nullptr && v->is_array();
}

// Python: md.get(key) is not None, then int(...) inside try/except.
std::optional<long long> optInt(const Json &md, const std::string &key)
{
    const Json *v = py::get(md, key);
    if (py::isNone(v))
        return std::nullopt;
    return py::toInt(*v);
}

long long countByKeySuffix(const Json &md, const std::string &archKey, const char *suffix)
{
    const Json *arch = py::get(md, "general.architecture");
    if (arch != nullptr && py::truthy(*arch)) {
        const std::string key = py::str(*arch) + archKey;
        if (const Json *v = py::get(md, key)) {
            if (auto n = py::toInt(*v))
                return *n;
        }
    }
    for (auto it = md.begin(); it != md.end(); ++it) {
        if (py::endsWith(it.key(), suffix)) {
            if (auto n = py::toInt(it.value()))
                return *n;
        }
    }
    return 0;
}

std::optional<std::string> chatTemplate(const Json &md)
{
    for (const char *key : {"tokenizer.chat_template", "tokenizer.chat_template.default"}) {
        const Json *t = py::get(md, key);
        if (t != nullptr && t->is_string() && !t->get_ref<const std::string &>().empty())
            return t->get<std::string>();
    }
    return std::nullopt;
}

} // namespace

std::string architectureOf(const Json &md)
{
    const Json *arch = py::get(md, "general.architecture");
    return arch == nullptr ? std::string() : py::strOrEmpty(*arch);
}

bool isRecurrentArch(const std::string &lowerArch)
{
    return kRecurrentArchs.count(lowerArch) != 0;
}

bool isDrafterArch(const std::string &lowerArch)
{
    return kDrafterArchs.count(lowerArch) > 0;
}

bool isStandaloneDrafter(const Json &md)
{
    if (!py::truthy(md))
        return false;
    const std::string arch = py::strip(py::lower(architectureOf(md)));
    return py::endsWith(arch, "-assistant") || py::endsWith(arch, "_assistant");
}

bool isMtpOnlyHead(const Json &md)
{
    if (!py::truthy(md))
        return false;
    const Json *complete = py::get(md, "__tensor_scan_complete__");
    if (complete == nullptr || !py::truthy(*complete))
        return false;
    {
        auto split = py::intOr(md, "split.count", 0);
        if (!split)
            return false;
        if (*split > 1)
            return false;
    }
    const std::string arch = py::strip(architectureOf(md));
    if (arch.empty())
        return false;
    auto blockCount = py::intOr(md, arch + ".block_count", 0);
    auto nextn = py::intOr(md, arch + ".nextn_predict_layers", 0);
    std::optional<long long> minBlock;
    if (const Json *v = py::get(md, "__min_block_index__"))
        minBlock = py::toInt(*v);
    else
        minBlock = -1;
    if (!blockCount || !nextn || !minBlock)
        return false;
    if (*nextn <= 0 || *blockCount <= *nextn || *minBlock < 0)
        return false;
    return *minBlock >= *blockCount - *nextn;
}

bool isDrafterFile(const Json &md)
{
    if (!py::truthy(md))
        return false;
    if (isStandaloneDrafter(md) || isMtpOnlyHead(md))
        return true;
    return isDrafterArch(py::strip(py::lower(architectureOf(md))));
}

bool hasEmbeddedMtp(const Json &md)
{
    if (!py::truthy(md))
        return false;
    const Json *scanValue = py::get(md, "__mtp_scan__");
    const std::string scan = (scanValue != nullptr && scanValue->is_string()) ? scanValue->get<std::string>() : "";
    const bool scanAbsent = scan == "absent";

    const std::string arch = architectureOf(md);
    std::string archNextnKey;
    if (!arch.empty()) {
        archNextnKey = arch + ".nextn_predict_layers";
        const Json *v = py::get(md, archNextnKey);
        if (!py::isNone(v)) {
            if (auto n = py::toInt(*v); n && *n > 0 && !scanAbsent)
                return true;
        }
    }
    if (scan == "found")
        return true;
    for (auto it = md.begin(); it != md.end(); ++it) {
        const std::string &key = it.key();
        if (py::startsWith(key, "__"))
            continue;
        if (py::lower(key).find("nextn_predict") != std::string::npos) {
            if (scanAbsent && !archNextnKey.empty() && key == archNextnKey)
                continue;
            if (auto n = py::toInt(it.value()); n && *n > 0)
                return true;
        }
    }
    return false;
}

long long layerCount(const Json &md)
{
    if (!py::truthy(md))
        return 0;
    return countByKeySuffix(md, ".block_count", ".block_count");
}

long long nativeContext(const Json &md)
{
    if (!py::truthy(md))
        return 0;
    return countByKeySuffix(md, ".context_length", ".context_length");
}

std::map<std::string, double> sampling(const Json &md)
{
    static const std::vector<std::pair<std::string, std::vector<std::string>>> kKeys = {
        {"temperature", {"general.sampling.temp", "general.sampling.temperature"}},
        {"top_k", {"general.sampling.top_k"}},
        {"top_p", {"general.sampling.top_p"}},
        {"min_p", {"general.sampling.min_p"}},
        {"repeat_penalty", {"general.sampling.repeat_penalty", "general.sampling.repetition_penalty"}},
        {"presence_penalty", {"general.sampling.presence_penalty"}},
    };
    std::map<std::string, double> out;
    if (!py::truthy(md))
        return out;
    for (const auto &[field, keys] : kKeys) {
        for (const auto &k : keys) {
            const Json *raw = py::get(md, k);
            if (py::isNone(raw))
                continue;
            Json v = *raw;
            if (v.is_array()) {
                if (v.empty())
                    continue;
                v = v[0];
            }
            if (field == "top_k") {
                auto n = py::toInt(v);
                if (!n)
                    continue;
                out[field] = double(*n);
            } else {
                auto f = py::toFloat(v);
                if (!f)
                    continue;
                out[field] = *f;
            }
            break;
        }
    }
    return out;
}

bool supportsRopeScale(const Json &md)
{
    if (!py::truthy(md))
        return false;
    const Json *arch = py::get(md, "general.architecture");
    if (arch == nullptr || !py::truthy(*arch))
        return false;
    return py::startsWith(py::str(*arch), "qwen");
}

bool isHybridArchitecture(const Json &md)
{
    if (!py::truthy(md))
        return false;
    const std::string arch = py::lower(architectureOf(md));
    if (kRecurrentArchs.count(arch) || kHybridArchs.count(arch))
        return true;
    for (auto it = md.begin(); it != md.end(); ++it)
        if (it.key().find(".ssm.") != std::string::npos)
            return true;
    return false;
}

bool isDiffusionArchitecture(const Json &md)
{
    if (!py::truthy(md))
        return false;
    return kDiffusionArchs.count(py::strip(py::lower(architectureOf(md)))) > 0;
}

namespace {
// Python: int(md.get(key) or 0); nullopt where int() raises.
std::optional<long long> intOrZero(const Json &md, const std::string &key)
{
    const Json *v = py::get(md, key);
    if (v == nullptr || !py::truthy(*v))
        return 0;
    return py::toInt(*v);
}
} // namespace

bool isPleOnlyShard(const Json &md)
{
    if (!py::truthy(md))
        return false;
    if (!py::strip(architectureOf(md)).empty())
        return false;
    const Json *complete = py::get(md, "__tensor_scan_complete__");
    if (complete == nullptr || !complete->is_boolean() || !complete->get<bool>())
        return false;
    const Json *roots = py::get(md, "__root_tensors__");
    if (roots == nullptr || !roots->is_array() || roots->size() != 1 || !(*roots)[0].is_string()
        || (*roots)[0].get<std::string>() != "per_layer_token_embd.weight")
        return false;
    const Json *mb = py::get(md, "__max_block_index__");
    const long long maxBlock = mb == nullptr ? -1 : py::toInt(*mb).value_or(-1);
    return maxBlock < 0;
}

bool declaresReadLazyTable(const Json &md)
{
    if (!py::truthy(md))
        return false;
    const std::string arch = py::strip(py::lower(architectureOf(md)));
    if (arch == "qwen4exp" || arch == "clef2" || arch == "gemma4" || arch == "deepseek41" || arch == "hy_v4_flash")
        return true;
    for (auto it = md.begin(); it != md.end(); ++it)
        if (py::endsWith(it.key(), ".embedding_length_per_layer_input") || it.key().find(".ple.") != std::string::npos
            || it.key().find(".engram.") != std::string::npos)
            return true;
    return false;
}

std::optional<std::pair<long long, long long>> pleTensorDims(const Json &md)
{
    const Json *dims = py::get(md, "__ple_tensor_dims__");
    if (dims == nullptr || !dims->is_array() || dims->size() < 2)
        return std::nullopt;
    const auto d0 = py::toInt((*dims)[0]);
    const auto d1 = py::toInt((*dims)[1]);
    if (!d0 || !d1)
        return std::nullopt;
    return std::pair{*d0, *d1};
}

std::optional<PleTensorSpec> expectedPleTensorSpec(const Json &md)
{
    if (!py::truthy(md))
        return std::nullopt;
    if (const auto own = pleTensorDims(md); own && own->first > 0 && own->second > 0)
        return PleTensorSpec{own->first, own->second, true};
    const std::string arch = py::strip(architectureOf(md));
    if (arch.empty())
        return std::nullopt;
    const Json *embd = py::get(md, arch + ".embedding_length_per_layer_input");
    const Json *sizes = py::get(md, arch + ".ple.head_vocab_sizes");
    const Json *offsets = py::get(md, arch + ".ple.head_offsets");
    if (py::isNone(embd) || sizes == nullptr || !sizes->is_array() || sizes->empty())
        return std::nullopt;
    const auto dim0 = py::toInt(*embd);
    if (!dim0)
        return std::nullopt;
    const bool useOffsets = offsets != nullptr && offsets->is_array() && offsets->size() == sizes->size();
    long long rows = 0;
    for (size_t i = 0; i < sizes->size(); ++i) {
        const auto size = py::toInt((*sizes)[i]);
        const auto offset = useOffsets ? py::toInt((*offsets)[i]) : std::optional<long long>(rows);
        if (!size || !offset)
            return std::nullopt;
        const long long end = *offset + *size;
        rows = (useOffsets && i > 0) ? std::max(rows, end) : end;
    }
    if (*dim0 <= 0 || rows <= 0)
        return std::nullopt;
    return PleTensorSpec{*dim0, rows, false};
}

bool pleDimsCompatible(const PleTensorSpec &expected, long long dim0, long long rows)
{
    if (dim0 != expected.headDim)
        return false;
    if (expected.exactRows)
        return rows == expected.rows;
    // Converters pad the row count (160,003,086 -> 160,003,584 on Qwen4-35B-A3B).
    const long long slack = std::max<long long>(4096, expected.rows / 100);
    return expected.rows <= rows && rows <= expected.rows + slack;
}

bool isLoraAdapter(const Json &md)
{
    if (!py::truthy(md))
        return false;
    auto text = [&](const char *key) {
        const Json *v = py::get(md, key);
        return v == nullptr ? std::string() : py::lower(py::strip(py::strOrEmpty(*v)));
    };
    const std::string adapterType = text("adapter.type");
    if (adapterType == "control_vector")
        return false;
    const std::string generalType = text("general.type");
    if (generalType == "adapter" && adapterType == "lora")
        return true;
    if (generalType == "model")
        return false;
    const Json *tensors = py::get(md, "__lora_tensors__");
    if (tensors != nullptr && py::truthy(*tensors) && py::toInt(*tensors).value_or(0) > 0)
        return true;
    return !py::isNone(py::get(md, "adapter.lora.alpha"));
}

std::optional<LoopParams> loopParams(const Json &md)
{
    if (!py::truthy(md))
        return std::nullopt;
    const std::string arch = py::strip(py::lower(architectureOf(md)));
    if (arch == "nanbeige") {
        // 5.7.7: llama_model_nanbeige expands nanbeige.num_loops over every block.
        const long long nPhys = layerCount(md);
        if (nPhys <= 0)
            return std::nullopt;
        const Json *v = py::get(md, "nanbeige.num_loops");
        const auto loops = (v == nullptr || !py::truthy(*v)) ? std::optional<long long>(1) : py::toInt(*v);
        if (!loops || *loops < 2)
            return std::nullopt;
        return LoopParams{nPhys, 0, nPhys, *loops};
    }
    if (arch != "inkling2_loop")
        return std::nullopt;
    const long long nPhys = layerCount(md);
    if (nPhys <= 0)
        return std::nullopt;
    const auto start = intOrZero(md, arch + ".loop.start");
    const auto end = intOrZero(md, arch + ".loop.end");
    const auto count = intOrZero(md, arch + ".loop.count");
    if (!start || !end || !count)
        return std::nullopt;
    if (*count < 2 || *start <= 0 || *start >= *end || *end > nPhys)
        return std::nullopt;
    return LoopParams{nPhys, *start, *end, *count};
}

long long effectiveLayerCount(const Json &md)
{
    const long long total = layerCount(md);
    if (total <= 0)
        return 0;
    const auto loop = loopParams(md);
    if (!loop)
        return total;
    return loop->nPhys + (loop->nPasses - 1) * (loop->coreEnd - loop->coreStart);
}

Json expandLoopArray(const Json &md, const Json &values)
{
    const auto loop = loopParams(md);
    if (!loop || !values.is_array() || (long long)values.size() != loop->nPhys)
        return values;
    Json expanded = values;
    for (long long pass = 0; pass < loop->nPasses - 1; ++pass)
        for (long long i = loop->coreStart; i < loop->coreEnd; ++i)
            expanded.push_back(values[size_t(i)]);
    return expanded;
}

bool isAllSlidingWindow(const Json &md)
{
    if (!py::truthy(md))
        return false;
    const std::string arch = architectureOf(md);
    const long long total = layerCount(md);
    if (arch.empty() || total <= 0)
        return false;
    const auto sw = intOrZero(md, arch + ".attention.sliding_window");
    if (!sw || *sw <= 0)
        return false;
    const Json *pattern = py::get(md, arch + ".attention.sliding_window_pattern");
    if (isList(pattern) && (long long)pattern->size() >= total) {
        Json head = Json::array();
        for (long long i = 0; i < total; ++i)
            head.push_back((*pattern)[size_t(i)]);
        const Json expanded = expandLoopArray(md, head);
        if (expanded.empty())
            return false;
        for (const auto &v : expanded)
            if (!py::truthy(v))
                return false;
        return true;
    }
    return false;
}

long long attentionLayerCount(const Json &md)
{
    if (!py::truthy(md))
        return 0;
    const std::string arch = architectureOf(md);
    const std::string archL = py::lower(arch);
    const long long total = layerCount(md);
    if (total <= 0)
        return 0;

    if (archL == "hyv4" || archL == "hy_v4" || archL == "glm5next" || archL == "glm5-next")
        return total;

    bool hasSlidingWindow = false;
    {
        const Json *sw = py::get(md, arch + ".attention.sliding_window");
        const Json value = (sw == nullptr || !py::truthy(*sw)) ? Json(0) : *sw;
        if (auto n = py::toInt(value))
            hasSlidingWindow = *n > 0;
    }
    if (hasSlidingWindow) {
        const Json *pattern = py::get(md, arch + ".attention.sliding_window_pattern");
        if (isList(pattern) && (long long)pattern->size() >= total) {
            Json head = Json::array();
            for (long long i = 0; i < total; ++i)
                head.push_back((*pattern)[size_t(i)]);
            long long nGlobal = 0;
            for (const auto &v : expandLoopArray(md, head)) // 5.7.2: inkling2_loop slots
                if (!py::truthy(v))
                    ++nGlobal;
            if (nGlobal > 0)
                return nGlobal;
        }
        long long period = 0;
        if (!py::isNone(pattern))
            period = py::toInt(*pattern).value_or(0);
        if (period <= 0 && (archL == "laguna" || archL == "ergo"))
            period = 4;
        if (period > 1)
            return std::max<long long>(1, (total + period - 1) / period);
    }

    if (!isHybridArchitecture(md))
        return effectiveLayerCount(md); // full attention, incl. looped KV slots (5.7.7)

    const Json *recurrent = nullptr;
    const std::string recKey = arch + ".attention.recurrent_layers";
    if (py::contains(md, recKey)) {
        recurrent = py::get(md, recKey);
    } else {
        for (auto it = md.begin(); it != md.end(); ++it) {
            if (py::endsWith(it.key(), ".attention.recurrent_layers")) {
                recurrent = &it.value();
                break;
            }
        }
    }
    if (!py::isNone(recurrent)) {
        std::optional<long long> nRec;
        if (recurrent->is_array()) {
            long long count = 0;
            const long long lim = std::min<long long>(total, (long long)recurrent->size());
            for (long long i = 0; i < lim; ++i)
                if (py::truthy((*recurrent)[size_t(i)]))
                    ++count;
            nRec = count;
        } else {
            nRec = py::toInt(*recurrent);
        }
        if (nRec) {
            if (0 <= *nRec && *nRec < total)
                return std::max<long long>(1, total - *nRec);
            if (*nRec == total && kRecurrentArchs.count(archL))
                return 1;
        }
    }

    // 5.8.3: zeros in a per-layer KV-head array mark the recurrent layers (NemoChonk writes 0 for its
    // GDP layers and no attention.recurrent_layers).
    if (const Json *kv = py::get(md, arch + ".attention.head_count_kv");
        kv != nullptr && kv->is_array() && (long long)kv->size() >= total) {
        long long nPos = 0, nZero = 0;
        bool valid = true;
        for (long long i = 0; i < total && valid; ++i) {
            const auto v = py::toInt((*kv)[size_t(i)]);
            valid = v.has_value();
            nPos += valid && *v > 0;
            nZero += valid && *v == 0;
        }
        if (valid && nPos > 0 && nZero > 0)
            return nPos;
    }

    if (const Json *iv = py::get(md, arch + ".full_attention_interval"); !py::isNone(iv)) {
        const long long interval = py::toInt(*iv).value_or(0);
        if (interval > 1)
            return std::max<long long>(1, (long long)std::ceil(double(total) / double(interval)));
    }

    for (const std::string suffix :
         {".attention.block_count", ".attention.layer_count", ".transformer.block_count", ".n_attention_layers"}) {
        if (auto n = optInt(md, arch + suffix); n && 0 < *n && *n <= total)
            return *n;
    }

    double ratio = 0.25;
    if (kRecurrentArchs.count(archL))
        return 1;
    if (archL.find("qwen3next") != std::string::npos)
        ratio = 0.25;
    else if (py::startsWith(archL, "qwen35"))
        ratio = 0.25;
    else if (archL.find("lfm2") != std::string::npos)
        ratio = 0.20;
    else if ((archL.find("kimi") != std::string::npos && archL.find("linear") != std::string::npos)
             || archL == "kimi-k3" || archL == "kimi_k3" || archL == "kimi-k31")
        ratio = 0.25;
    else if (archL.find("bailingmoe3") != std::string::npos)
        ratio = 1.0 / 6.0;
    else if (archL.find("nemotron") != std::string::npos)
        ratio = 0.25;
    else if (archL.find("jamba") != std::string::npos)
        ratio = 0.15;
    else if (archL.find("minimax-01") != std::string::npos || archL.find("minimax_01") != std::string::npos)
        ratio = 0.125;
    else if (archL.find("granite") != std::string::npos && archL.find("hybrid") != std::string::npos)
        ratio = 0.25;
    else if (archL == "quokka") // 72 Gated DeltaNet + 24 gated attention layers
        ratio = 0.25;
    else if (archL == "nemochonk") // Nano: 8 MQA/DSA + 32 GDP trunk layers
        ratio = 0.20;
    else if (archL.find("bamba") != std::string::npos)
        ratio = 0.20;
    else if (archL.find("rwkv") != std::string::npos)
        return 1;
    else
        ratio = 0.25;
    return std::max<long long>(1, (long long)std::ceil(double(total) * ratio));
}

bool supportsThinking(const Json &md, const std::string &filename)
{
    const std::string name = py::lower(filename);
    if (anyIn(name, kNonThinkingNameHints))
        return false;
    if (py::truthy(md)) {
        if (auto t = chatTemplate(md))
            return anyIn(*t, kThinkingTemplateMarkers);
    }
    return anyIn(name, kThinkingNameHints);
}

bool supportsToolUse(const Json &md, const std::string &filename)
{
    const std::string name = py::lower(filename);
    if (anyIn(name, kNonToolUseNameHints))
        return false;
    if (py::truthy(md)) {
        if (auto t = chatTemplate(md))
            return anyIn(*t, kToolUseTemplateMarkers);
    }
    return anyIn(name, kToolUseNameHints);
}

} // namespace autotuner::gguf
