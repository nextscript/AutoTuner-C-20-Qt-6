#pragma once
// Port of scanner._read_gguf_metadata_uncached (GGUF v2/v3 header reader).
// Reads only the KV section and the tensor-info section, never tensor data.

#include "core/PyCompat.h"

#include <QString>

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace autotuner::gguf {

// GGUF value type ids.
enum class ValueType : uint32_t {
    UInt8 = 0,
    Int8 = 1,
    UInt16 = 2,
    Int16 = 3,
    UInt32 = 4,
    Int32 = 5,
    Float32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    UInt64 = 10,
    Int64 = 11,
    Float64 = 12,
};

// Returns the metadata object (insertion-ordered like the Python dict),
// including the synthetic "__*__" keys. Returns an empty object for
// non-GGUF files, v1 files and any error inside the KV section, exactly
// like the Python implementation.
Json readGgufMetadataUncached(const QString &path);

// Exposed for tests.
uint64_t readLazyTensorSpanBytes(std::vector<std::pair<std::string, uint64_t>> tensorOffsets,
                                 uint64_t dataStart, uint64_t fileSize);
std::vector<int64_t> moeExpertSpans(std::vector<std::pair<std::string, uint64_t>> tensorOffsets,
                                    uint64_t dataStart, uint64_t fileSize, long long nLayers);

// Native-only: MoE expert bytes per layer of ONE shard of a split model
// (readGgufMetadataUncached skips them for shards, like Python). Re-reads
// only the header. A shard without expert tensors yields all zeros;
// std::nullopt on any read error or inconsistent span.
std::optional<std::vector<int64_t>> readShardMoeExpertBytes(const QString &path, long long nLayers);

} // namespace autotuner::gguf
