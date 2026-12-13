#include "GgufWriter.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>

namespace autotuner::testing {

namespace {
template <typename T> QByteArray le(T v)
{
    return QByteArray(reinterpret_cast<const char *>(&v), sizeof(T));
}
} // namespace

QByteArray ggufString(const std::string &s)
{
    return le<uint64_t>(s.size()) + QByteArray(s.data(), qsizetype(s.size()));
}

GgufWriter &GgufWriter::raw(const std::string &key, uint32_t type, const QByteArray &payload)
{
    m_kv += ggufString(key) + le<uint32_t>(type) + payload;
    ++m_kvCount;
    return *this;
}

GgufWriter &GgufWriter::str(const std::string &key, const std::string &value)
{
    return raw(key, 8, ggufString(value));
}

GgufWriter &GgufWriter::u32(const std::string &key, uint32_t value)
{
    return raw(key, 4, le(value));
}

GgufWriter &GgufWriter::i32(const std::string &key, int32_t value)
{
    return raw(key, 5, le(value));
}

GgufWriter &GgufWriter::f32(const std::string &key, float value)
{
    return raw(key, 6, le(value));
}

GgufWriter &GgufWriter::boolean(const std::string &key, bool value)
{
    return raw(key, 7, le<uint8_t>(value ? 1 : 0));
}

GgufWriter &GgufWriter::u32Array(const std::string &key, const std::vector<uint32_t> &values)
{
    QByteArray p = le<uint32_t>(4) + le<uint64_t>(values.size());
    for (uint32_t v : values)
        p += le(v);
    return raw(key, 9, p);
}

GgufWriter &GgufWriter::strArray(const std::string &key, const std::vector<std::string> &values)
{
    QByteArray p = le<uint32_t>(8) + le<uint64_t>(values.size());
    for (const auto &v : values)
        p += ggufString(v);
    return raw(key, 9, p);
}

GgufWriter &GgufWriter::tensor(const std::string &name, uint64_t size, uint32_t ggmlType,
                               const std::vector<uint64_t> &dims)
{
    m_tensors.push_back({name, size, ggmlType, dims.empty() ? std::vector<uint64_t>{size ? size : 1} : dims});
    return *this;
}

QByteArray GgufWriter::build() const
{
    QByteArray out = QByteArrayLiteral("GGUF") + le(m_version) + le<uint64_t>(m_tensors.size()) + le(m_kvCount) + m_kv;
    uint64_t offset = 0;
    for (const auto &t : m_tensors) {
        out += ggufString(t.name) + le<uint32_t>(uint32_t(t.dims.size()));
        for (uint64_t d : t.dims)
            out += le(d);
        out += le(t.type) + le(offset);
        offset += t.size;
    }
    const qsizetype pad = (32 - out.size() % 32) % 32;
    out += QByteArray(pad + qsizetype(offset), '\0');
    return out;
}

bool GgufWriter::writeTo(const QString &path) const
{
    QDir().mkpath(QFileInfo(path).absolutePath());
    QFile f(path);
    if (!f.open(QIODevice::WriteOnly))
        return false;
    const QByteArray bytes = build();
    return f.write(bytes) == bytes.size();
}

} // namespace autotuner::testing
