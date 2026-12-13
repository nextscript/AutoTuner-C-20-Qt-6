#include "gguf/GgufReader.h"

#include <QFile>
#include <QRegularExpression>

#include <algorithm>
#include <cstring>
#include <limits>
#include <set>
#include <stdexcept>

namespace autotuner::gguf {

namespace {

// Raised for EOF / malformed structure (maps to Python EOFError/struct.error).
struct GgufEof : std::runtime_error {
    GgufEof() : std::runtime_error("unexpected end of GGUF data") {}
};
// Raised for an unknown value type (maps to Python ValueError).
struct GgufBadType : std::runtime_error {
    GgufBadType() : std::runtime_error("unknown GGUF value type") {}
};

constexpr uint64_t kReadLazyAutoMinBytes = 4ULL * 1024 * 1024 * 1024;
// Hard cap for any single string we materialise. Python would try to
// allocate whatever the header claims (and die with MemoryError on corrupt
// data); the native reader refuses such headers instead.
constexpr uint64_t kMaxMaterialisedString = 256ULL * 1024 * 1024;
constexpr uint32_t kMaxTensorDims = 8; // ggml allows 4; larger headers are skipped

// Bounds-checked buffered little-endian reader. All reads check the file
// size, so corrupt length fields can never trigger huge allocations or reads
// past the end of the file.
class BoundedReader {
public:
    explicit BoundedReader(QFile &file) : m_file(file), m_size(uint64_t(file.size())) {}

    uint64_t size() const { return m_size; }
    uint64_t tell() const { return m_pos; }
    uint64_t remaining() const { return m_size - m_pos; }

    void read(void *out, uint64_t n)
    {
        if (n > remaining())
            throw GgufEof();
        auto *dst = static_cast<char *>(out);
        while (n > 0) {
            if (m_bufPos >= m_bufLen)
                fill();
            const uint64_t chunk = std::min<uint64_t>(n, m_bufLen - m_bufPos);
            std::memcpy(dst, m_buf.data() + m_bufPos, size_t(chunk));
            dst += chunk;
            m_bufPos += chunk;
            m_pos += chunk;
            n -= chunk;
        }
    }

    void skip(uint64_t n)
    {
        if (n > remaining())
            throw GgufEof();
        const uint64_t inBuffer = m_bufLen - m_bufPos;
        if (n <= inBuffer) {
            m_bufPos += n;
            m_pos += n;
            return;
        }
        m_pos += n;
        m_bufPos = m_bufLen = 0;
        if (!m_file.seek(qint64(m_pos)))
            throw GgufEof();
    }

    template <typename T> T scalar()
    {
        T value{};
        read(&value, sizeof(T));
        return value; // GGUF is little-endian; all supported hosts are LE.
    }

    std::string string()
    {
        const auto len = scalar<uint64_t>();
        if (len > remaining() || len > kMaxMaterialisedString)
            throw GgufEof();
        std::string raw(size_t(len), '\0');
        if (len)
            read(raw.data(), len);
        return raw;
    }

    void skipString()
    {
        const auto len = scalar<uint64_t>();
        skip(len);
    }

private:
    void fill()
    {
        if (m_buf.empty())
            m_buf.resize(1 << 20);
        if (!m_file.seek(qint64(m_pos)))
            throw GgufEof();
        const qint64 got = m_file.read(m_buf.data(), qint64(m_buf.size()));
        if (got <= 0)
            throw GgufEof();
        m_bufLen = uint64_t(got);
        m_bufPos = 0;
    }

    QFile &m_file;
    uint64_t m_size = 0;
    uint64_t m_pos = 0;
    std::vector<char> m_buf;
    uint64_t m_bufPos = 0;
    uint64_t m_bufLen = 0;
};

// Python: bytes.decode("utf-8", errors="replace"). QString replaces invalid
// sequences with U+FFFD, which also guarantees valid UTF-8 for JSON output.
std::string decodeUtf8Replace(const std::string &raw)
{
    return QString::fromUtf8(raw.data(), qsizetype(raw.size())).toUtf8().toStdString();
}

int scalarSize(uint32_t type)
{
    switch (static_cast<ValueType>(type)) {
    case ValueType::UInt8:
    case ValueType::Int8:
    case ValueType::Bool:
        return 1;
    case ValueType::UInt16:
    case ValueType::Int16:
        return 2;
    case ValueType::UInt32:
    case ValueType::Int32:
    case ValueType::Float32:
        return 4;
    case ValueType::UInt64:
    case ValueType::Int64:
    case ValueType::Float64:
        return 8;
    default:
        return 0;
    }
}

Json readScalar(BoundedReader &r, uint32_t type)
{
    switch (static_cast<ValueType>(type)) {
    case ValueType::UInt8:
        return Json(uint64_t(r.scalar<uint8_t>()));
    case ValueType::Int8:
        return Json(int64_t(r.scalar<int8_t>()));
    case ValueType::UInt16:
        return Json(uint64_t(r.scalar<uint16_t>()));
    case ValueType::Int16:
        return Json(int64_t(r.scalar<int16_t>()));
    case ValueType::UInt32:
        return Json(uint64_t(r.scalar<uint32_t>()));
    case ValueType::Int32:
        return Json(int64_t(r.scalar<int32_t>()));
    case ValueType::Float32:
        return Json(double(r.scalar<float>()));
    case ValueType::Bool:
        return Json(r.scalar<uint8_t>() != 0);
    case ValueType::UInt64:
        return Json(r.scalar<uint64_t>());
    case ValueType::Int64:
        return Json(r.scalar<int64_t>());
    case ValueType::Float64:
        return Json(r.scalar<double>());
    default:
        throw GgufBadType();
    }
}

// Port of scanner._read_value.
Json readValue(BoundedReader &r, uint32_t type, bool wantArrayElements, int depth = 0)
{
    if (depth > 64)
        throw GgufBadType(); // nesting bomb; Python would hit RecursionError
    if (scalarSize(type) > 0)
        return readScalar(r, type);
    if (static_cast<ValueType>(type) == ValueType::String)
        return Json(decodeUtf8Replace(r.string()));
    if (static_cast<ValueType>(type) == ValueType::Array) {
        const auto elemType = r.scalar<uint32_t>();
        const auto n = r.scalar<uint64_t>();
        if (!wantArrayElements || n > 256) {
            const int width = scalarSize(elemType);
            if (width > 0) {
                if (n > r.remaining() / uint64_t(width))
                    throw GgufEof();
                r.skip(uint64_t(width) * n);
            } else if (static_cast<ValueType>(elemType) == ValueType::String) {
                for (uint64_t i = 0; i < n; ++i)
                    r.skipString();
            } else {
                for (uint64_t i = 0; i < n; ++i)
                    readValue(r, elemType, false, depth + 1);
            }
            return Json(nullptr);
        }
        Json out = Json::array();
        for (uint64_t i = 0; i < n; ++i)
            out.push_back(readValue(r, elemType, true, depth + 1));
        return out;
    }
    throw GgufBadType();
}

std::optional<long long> intKey(const Json &md, const std::string &key)
{
    const Json *v = py::get(md, key);
    if (v == nullptr)
        return std::nullopt;
    return py::toInt(*v);
}

bool lowerContains(const std::string &lowerName, const char *needle)
{
    return lowerName.find(needle) != std::string::npos;
}

} // namespace

uint64_t readLazyTensorSpanBytes(std::vector<std::pair<std::string, uint64_t>> tensorOffsets,
                                 uint64_t dataStart, uint64_t fileSize)
{
    std::vector<std::pair<std::string, int64_t>> ordered;
    ordered.reserve(tensorOffsets.size());
    for (auto &[name, offset] : tensorOffsets)
        ordered.emplace_back(py::lower(name), int64_t(std::min<uint64_t>(offset, uint64_t(INT64_MAX))));
    std::stable_sort(ordered.begin(), ordered.end(),
                     [](const auto &a, const auto &b) { return a.second < b.second; });
    const int64_t dataBytes = std::max<int64_t>(0, int64_t(fileSize) - int64_t(dataStart));
    uint64_t total = 0;
    for (size_t i = 0; i < ordered.size(); ++i) {
        if (ordered[i].first != "per_layer_token_embd.weight")
            continue;
        const int64_t next = i + 1 < ordered.size() ? ordered[i + 1].second : dataBytes;
        const int64_t span = std::max<int64_t>(0, std::min(dataBytes, next) - std::min(dataBytes, ordered[i].second));
        if (uint64_t(span) > kReadLazyAutoMinBytes)
            total += uint64_t(span);
    }
    return total;
}

std::vector<int64_t> moeExpertSpans(std::vector<std::pair<std::string, uint64_t>> tensorOffsets,
                                    uint64_t dataStart, uint64_t fileSize, long long nLayers)
{
    if (!(0 < nLayers && nLayers <= 4096))
        return {};
    std::stable_sort(tensorOffsets.begin(), tensorOffsets.end(),
                     [](const auto &a, const auto &b) { return a.second < b.second; });
    const int64_t dataBytes = int64_t(fileSize) - int64_t(dataStart);
    std::vector<int64_t> result(size_t(nLayers), 0);
    static const QRegularExpression re(
        QStringLiteral("^blk\\.(\\d+)\\.ffn_(?:gate|up|down|gate_up)_(?:ch)?exps\\."));
    for (size_t i = 0; i < tensorOffsets.size(); ++i) {
        const int64_t offset = int64_t(std::min<uint64_t>(tensorOffsets[i].second, uint64_t(INT64_MAX)));
        const int64_t end = i + 1 < tensorOffsets.size()
                                ? int64_t(std::min<uint64_t>(tensorOffsets[i + 1].second, uint64_t(INT64_MAX)))
                                : dataBytes;
        if (!(0 <= offset && offset < end && end <= dataBytes))
            return {};
        const auto m = re.match(py::q(tensorOffsets[i].first));
        if (m.hasMatch()) {
            bool ok = false;
            const qlonglong block = m.captured(1).toLongLong(&ok);
            if (ok && block < nLayers)
                result[size_t(block)] += end - offset;
        }
    }
    if (std::none_of(result.begin(), result.end(), [](int64_t v) { return v != 0; }))
        return {};
    return result;
}

std::optional<std::vector<int64_t>> readShardMoeExpertBytes(const QString &path, long long nLayers)
{
    if (!(0 < nLayers && nLayers <= 4096))
        return std::nullopt;
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly))
        return std::nullopt;
    try {
        BoundedReader r(file);
        char magic[4];
        r.read(magic, 4);
        if (std::memcmp(magic, "GGUF", 4) != 0)
            return std::nullopt;
        if (r.scalar<uint32_t>() < 2)
            return std::nullopt;
        const auto nTensors = r.scalar<uint64_t>();
        const auto nKv = r.scalar<uint64_t>();
        long long alignment = 32;
        for (uint64_t i = 0; i < nKv; ++i) {
            const std::string key = decodeUtf8Replace(r.string());
            const auto vtype = r.scalar<uint32_t>();
            const Json v = readValue(r, vtype, false);
            if (key == "general.alignment")
                if (auto a = py::toInt(v); a && *a > 0)
                    alignment = *a;
        }
        std::vector<std::pair<std::string, uint64_t>> offsets;
        bool hasExperts = false;
        static const QRegularExpression re(QStringLiteral("^blk\\.\\d+\\.ffn_(?:gate|up|down|gate_up)_(?:ch)?exps\\."));
        for (uint64_t t = 0; t < nTensors; ++t) {
            const std::string name = decodeUtf8Replace(r.string());
            const auto nDims = r.scalar<uint32_t>();
            r.skip(8ULL * nDims);
            (void)r.scalar<uint32_t>();
            offsets.emplace_back(name, r.scalar<uint64_t>());
            if (!hasExperts && re.match(py::q(name)).hasMatch())
                hasExperts = true;
        }
        if (!hasExperts)
            return std::vector<int64_t>(size_t(nLayers), 0);
        const uint64_t al = uint64_t(alignment);
        const uint64_t dataStart = ((r.tell() + al - 1) / al) * al;
        auto spans = moeExpertSpans(std::move(offsets), dataStart, r.size(), nLayers);
        if (spans.empty())
            return std::nullopt; // expert tensors present but spans inconsistent
        return spans;
    } catch (const std::exception &) {
        return std::nullopt;
    }
}

Json readGgufMetadataUncached(const QString &path)
{
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly))
        return Json::object();
    try {
        BoundedReader r(file);
        char magic[4];
        r.read(magic, 4);
        if (std::memcmp(magic, "GGUF", 4) != 0)
            return Json::object();
        const auto version = r.scalar<uint32_t>();
        if (version < 2)
            return Json::object();
        const auto nTensors = r.scalar<uint64_t>();
        const auto nKv = r.scalar<uint64_t>();

        Json md = Json::object();
        for (uint64_t i = 0; i < nKv; ++i) {
            const std::string key = decodeUtf8Replace(r.string());
            const auto vtype = r.scalar<uint32_t>();
            md[key] = readValue(r, vtype, true);
        }

        const std::string arch = py::strOrEmpty(md.value("general.architecture", Json("")));
        long long blockCount = 0;
        if (!arch.empty()) {
            if (auto bc = intKey(md, arch + ".block_count"))
                blockCount = *bc;
        }

        long long splitCount = 0;
        for (const char *sk : {"split.count", "general.split_count"}) {
            const Json *sv = py::get(md, sk);
            if (!py::isNone(sv)) {
                if (auto v = py::toInt(*sv)) {
                    splitCount = *v;
                    break;
                }
            }
        }
        const bool isSharded = splitCount > 1;

        bool hasMtpTensors = false;
        bool hasDsparkTensors = false;
        long long maxBlockIndex = -1;
        long long minBlockIndex = -1;
        bool scanComplete = false;
        std::vector<std::pair<std::string, uint64_t>> tensorOffsets;
        std::vector<std::string> rootTensors;
        std::set<uint32_t> ggmlTypes;
        // 5.7.8 / 5.7.9: shape and type of the PLE / engram table, LoRA tensors.
        std::vector<uint64_t> pleDims;
        std::optional<uint32_t> pleType;
        long long loraTensors = 0;
        std::optional<uint64_t> loraRank;
        std::optional<uint32_t> loraType;
        std::vector<uint64_t> dims;
        try {
            for (uint64_t t = 0; t < nTensors; ++t) {
                const std::string tname = decodeUtf8Replace(r.string());
                const auto nDims = r.scalar<uint32_t>();
                dims.clear();
                if (nDims <= kMaxTensorDims) {
                    for (uint32_t d = 0; d < nDims; ++d)
                        dims.push_back(r.scalar<uint64_t>());
                } else {
                    r.skip(8ULL * nDims);
                }
                const auto ggmlType = r.scalar<uint32_t>();
                if (ggmlTypes.size() < 64)
                    ggmlTypes.insert(ggmlType);
                const auto tensorOffset = r.scalar<uint64_t>();
                tensorOffsets.emplace_back(tname, tensorOffset);
                const std::string tl = py::lower(tname);
                if (tl == "per_layer_token_embd.weight") {
                    pleDims = dims;
                    pleType = ggmlType;
                }
                const bool isLoraA = py::endsWith(tl, ".lora_a");
                if (isLoraA || py::endsWith(tl, ".lora_b")) {
                    ++loraTensors;
                    if (!loraType)
                        loraType = ggmlType;
                    // lora_a is (in, rank), 3D MoE lora_a is (in, rank, n_experts).
                    if (!loraRank && isLoraA && dims.size() >= 2 && dims[1] > 0)
                        loraRank = dims[1];
                }
                if (!py::startsWith(tname, "blk.") && rootTensors.size() < 512)
                    rootTensors.push_back(tname);
                if (!hasDsparkTensors
                    && (lowerContains(tl, "markov_w1") || lowerContains(tl, "markov_w2")
                        || lowerContains(tl, "conf_proj") || lowerContains(tl, "markov_head")))
                    hasDsparkTensors = true;
                // ^blk\.(\d+)\.
                if (py::startsWith(tname, "blk.")) {
                    size_t p = 4;
                    while (p < tname.size() && tname[p] >= '0' && tname[p] <= '9')
                        ++p;
                    if (p > 4 && p < tname.size() && tname[p] == '.') {
                        const std::string digits = tname.substr(4, p - 4);
                        const auto idx = py::toInt(Json(digits));
                        if (idx) {
                            maxBlockIndex = std::max(maxBlockIndex, *idx);
                            if (minBlockIndex < 0 || *idx < minBlockIndex)
                                minBlockIndex = *idx;
                        }
                    }
                }
                if (!hasMtpTensors) {
                    if (lowerContains(tl, "nextn") || lowerContains(tl, "mtp"))
                        hasMtpTensors = true;
                    else if (blockCount > 0 && maxBlockIndex >= blockCount)
                        hasMtpTensors = true;
                }
            }
            scanComplete = true;
        } catch (const GgufEof &) {
            // non-fatal; KV data already collected
        }

        if (hasMtpTensors)
            md["__mtp_scan__"] = "found";
        else if (scanComplete && !isSharded && blockCount > 0)
            md["__mtp_scan__"] = "absent";
        else
            md["__mtp_scan__"] = "inconclusive";
        if (hasDsparkTensors)
            md["__dspark_scan__"] = "found";
        md["__tensor_scan_complete__"] = scanComplete;
        md["__max_block_index__"] = maxBlockIndex;
        md["__min_block_index__"] = minBlockIndex;
        Json roots = Json::array();
        for (const auto &name : rootTensors)
            roots.push_back(name);
        md["__root_tensors__"] = roots;
        Json types = Json::array();
        for (uint32_t t : ggmlTypes)
            types.push_back(uint64_t(t));
        md["__ggml_types__"] = types;
        if (pleType) {
            Json shape = Json::array();
            for (uint64_t d : pleDims)
                shape.push_back(d);
            md["__ple_tensor_dims__"] = shape;
            md["__ple_tensor_type__"] = uint64_t(*pleType);
        }
        if (loraTensors > 0)
            md["__lora_tensors__"] = loraTensors;
        if (loraRank)
            md["__lora_rank__"] = *loraRank;
        if (loraType)
            md["__lora_tensor_type__"] = uint64_t(*loraType);

        if (scanComplete && !tensorOffsets.empty()) {
            long long alignment = 32;
            {
                const Json *a = py::get(md, "general.alignment");
                Json value = (a == nullptr || !py::truthy(*a)) ? Json(32) : *a;
                if (auto v = py::toInt(value))
                    alignment = std::max<long long>(1, *v);
            }
            const uint64_t tell = r.tell();
            const uint64_t al = uint64_t(alignment);
            const uint64_t dataStart = ((tell + al - 1) / al) * al;
            const uint64_t fileSize = r.size();
            const uint64_t lazyBytes = readLazyTensorSpanBytes(tensorOffsets, dataStart, fileSize);
            if (lazyBytes > 0)
                md["__read_lazy_tensor_bytes__"] = lazyBytes;
            if (!isSharded) {
                const auto expertBytes = moeExpertSpans(tensorOffsets, dataStart, fileSize, blockCount);
                if (!expertBytes.empty()) {
                    Json arr = Json::array();
                    for (int64_t v : expertBytes)
                        arr.push_back(v);
                    md["__moe_expert_bytes_by_layer__"] = arr;
                    auto ordered = tensorOffsets;
                    std::stable_sort(ordered.begin(), ordered.end(),
                                     [](const auto &a, const auto &b) { return a.second < b.second; });
                    for (size_t i = 0; i < ordered.size(); ++i) {
                        if (ordered[i].first == "token_embd.weight") {
                            const int64_t start = int64_t(ordered[i].second);
                            const int64_t end = i + 1 < ordered.size() ? int64_t(ordered[i + 1].second)
                                                                       : int64_t(fileSize) - int64_t(dataStart);
                            md["__input_embedding_bytes__"] = std::max<int64_t>(0, end - start);
                            md["__tied_output_embedding__"]
                                = std::find(rootTensors.begin(), rootTensors.end(), "output.weight")
                                  == rootTensors.end();
                            break;
                        }
                    }
                }
            }
        }
        return md;
    } catch (const std::exception &) {
        return Json::object();
    }
}

} // namespace autotuner::gguf
