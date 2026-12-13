#pragma once
// Tiny GGUF v3 writer for unit tests.

#include <QByteArray>
#include <QString>

#include <cstdint>
#include <string>
#include <vector>

namespace autotuner::testing {

class GgufWriter {
public:
    explicit GgufWriter(uint32_t version = 3) : m_version(version) {}

    GgufWriter &str(const std::string &key, const std::string &value);
    GgufWriter &u32(const std::string &key, uint32_t value);
    GgufWriter &i32(const std::string &key, int32_t value);
    GgufWriter &f32(const std::string &key, float value);
    GgufWriter &boolean(const std::string &key, bool value);
    GgufWriter &u32Array(const std::string &key, const std::vector<uint32_t> &values);
    GgufWriter &strArray(const std::string &key, const std::vector<std::string> &values);
    // Raw KV with arbitrary type id and payload (for corrupt-data tests).
    GgufWriter &raw(const std::string &key, uint32_t type, const QByteArray &payload);
    // dims: empty = one dimension of `size`; `size` is always the data size in bytes.
    GgufWriter &tensor(const std::string &name, uint64_t size, uint32_t ggmlType = 1,
                       const std::vector<uint64_t> &dims = {});

    QByteArray build() const;
    bool writeTo(const QString &path) const;

private:
    uint32_t m_version;
    uint64_t m_kvCount = 0;
    QByteArray m_kv;
    struct Tensor {
        std::string name;
        uint64_t size;
        uint32_t type;
        std::vector<uint64_t> dims;
    };
    std::vector<Tensor> m_tensors;
};

QByteArray ggufString(const std::string &s);

} // namespace autotuner::testing
