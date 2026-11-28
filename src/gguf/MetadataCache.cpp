#include "gguf/MetadataCache.h"

#include "core/AppPaths.h"
#include "gguf/GgufReader.h"

#include <QCryptographicHash>
#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QMutexLocker>
#include <QThread>
#include <QtConcurrent/QtConcurrentMap>

#include <algorithm>

#ifdef Q_OS_WIN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/stat.h>
#endif

namespace autotuner::gguf {

namespace {

// os.path.normcase(str(Path(p).expanduser().resolve(strict=False)))
QString pythonResolvedNormcase(const QString &path)
{
    const QFileInfo info(expandUser(path));
    QString resolved = info.canonicalFilePath();
    if (resolved.isEmpty())
        resolved = QDir::cleanPath(info.absoluteFilePath());
#ifdef Q_OS_WIN
    return QDir::toNativeSeparators(resolved).toLower();
#else
    return resolved;
#endif
}

} // namespace

bool statSignature(const QString &path, qint64 *size, long long *mtimeNs)
{
#ifdef Q_OS_WIN
    WIN32_FILE_ATTRIBUTE_DATA data;
    const std::wstring native = QDir::toNativeSeparators(path).toStdWString();
    if (!GetFileAttributesExW(native.c_str(), GetFileExInfoStandard, &data))
        return false;
    ULARGE_INTEGER sz;
    sz.LowPart = data.nFileSizeLow;
    sz.HighPart = data.nFileSizeHigh;
    ULARGE_INTEGER ft;
    ft.LowPart = data.ftLastWriteTime.dwLowDateTime;
    ft.HighPart = data.ftLastWriteTime.dwHighDateTime;
    // CPython: (FILETIME - 116444736000000000) * 100  -> nanoseconds since 1970.
    *size = qint64(sz.QuadPart);
    *mtimeNs = (static_cast<long long>(ft.QuadPart) - 116444736000000000LL) * 100LL;
    return true;
#else
    struct stat st;
    if (::stat(QFile::encodeName(path).constData(), &st) != 0)
        return false;
    *size = qint64(st.st_size);
#if defined(__APPLE__)
    *mtimeNs = static_cast<long long>(st.st_mtimespec.tv_sec) * 1000000000LL + st.st_mtimespec.tv_nsec;
#else
    *mtimeNs = static_cast<long long>(st.st_mtim.tv_sec) * 1000000000LL + st.st_mtim.tv_nsec;
#endif
    return true;
#endif
}

MetadataCache &MetadataCache::instance()
{
    static MetadataCache cache;
    return cache;
}

std::optional<QString> MetadataCache::cachePath()
{
    const QString explicitPath = qEnvironmentVariable("AUTOTUNER_METADATA_CACHE").trimmed();
    const QString lowered = explicitPath.toLower();
    if (lowered == QLatin1String("0") || lowered == QLatin1String("off") || lowered == QLatin1String("false")
        || lowered == QLatin1String("none"))
        return std::nullopt;
    if (!explicitPath.isEmpty())
        return expandUser(explicitPath);
    return appDataDir(false) + QStringLiteral("/cache/model-metadata-v3.json");
}

std::optional<QString> MetadataCache::cacheKey(const QString &path)
{
    qint64 size = 0;
    long long mtimeNs = 0;
    if (!statSignature(path, &size, &mtimeNs))
        return std::nullopt;
    QByteArray identity = pythonResolvedNormcase(path).toUtf8();
    identity += '\0';
    identity += QByteArray::number(size);
    identity += '\0';
    identity += QByteArray::number(mtimeNs);
    identity += '\0';
    identity += "parser-" + QByteArray::number(kSchema);
    return QString::fromLatin1(QCryptographicHash::hash(identity, QCryptographicHash::Sha256).toHex());
}

int MetadataCache::workerCount(int itemCount)
{
    if (itemCount <= 1)
        return 1;
    bool ok = false;
    int requested = qEnvironmentVariable("AUTOTUNER_SCAN_WORKERS").trimmed().toInt(&ok);
    if (!ok)
        requested = 0;
    if (requested <= 0)
        requested = std::min(8, std::max(2, QThread::idealThreadCount()));
    return std::max(1, std::min({itemCount, requested, 32}));
}

void MetadataCache::load()
{
    // Caller holds m_mutex.
    if (m_loaded)
        return;
    m_loaded = true;
    const auto path = cachePath();
    if (!path)
        return;
    QFile file(*path);
    if (!file.exists() || file.size() > kMaxBytes || !file.open(QIODevice::ReadOnly))
        return;
    Json payload = Json::parse(file.readAll().toStdString(), nullptr, false);
    if (payload.is_discarded() || !payload.is_object())
        return;
    const Json *schema = py::get(payload, "schema");
    if (schema == nullptr || !schema->is_number_integer() || schema->get<long long>() != kSchema)
        return;
    const Json *raw = py::get(payload, "entries");
    if (raw == nullptr || !raw->is_object())
        return;
    QList<QString> order;
    QHash<QString, Entry> valid;
    for (auto it = raw->begin(); it != raw->end(); ++it) {
        if (!it.value().is_object())
            continue;
        const Json *metadata = py::get(it.value(), "metadata");
        if (metadata == nullptr || !metadata->is_object())
            continue;
        const Json *cachedAt = py::get(it.value(), "cached_at");
        long long at = 0;
        if (cachedAt != nullptr && py::truthy(*cachedAt))
            at = py::toInt(*cachedAt).value_or(0);
        const QString key = py::q(it.key());
        if (!valid.contains(key))
            order.append(key);
        valid.insert(key, Entry{*metadata, at});
    }
    if (valid.size() > kMaxEntries) {
        std::stable_sort(order.begin(), order.end(), [&](const QString &a, const QString &b) {
            return valid[a].cachedAt > valid[b].cachedAt;
        });
        while (order.size() > kMaxEntries)
            valid.remove(order.takeLast());
    }
    m_order = order;
    m_entries = valid;
}

Json MetadataCache::read(const QString &path)
{
    const auto key = cacheKey(path);
    if (!key)
        return Json::object();
    {
        QMutexLocker lock(&m_mutex);
        load();
        auto it = m_entries.constFind(*key);
        if (it != m_entries.constEnd() && it->metadata.is_object()) {
            ++m_hits;
            return it->metadata;
        }
        ++m_misses;
    }
    Json metadata = readGgufMetadataUncached(path);
    {
        QMutexLocker lock(&m_mutex);
        if (!m_entries.contains(*key))
            m_order.append(*key);
        m_entries.insert(*key, Entry{metadata, QDateTime::currentSecsSinceEpoch()});
        m_dirty = true;
    }
    return metadata;
}

QList<Json> MetadataCache::readMany(const QStringList &paths)
{
    // dict.fromkeys(): de-duplicate, keep first occurrence order.
    QStringList ordered;
    for (const QString &p : paths)
        if (!ordered.contains(p))
            ordered.append(p);
    QList<Json> results;
    if (ordered.isEmpty())
        return results;
    const int workers = workerCount(int(ordered.size()));
    if (workers <= 1) {
        for (const QString &p : ordered)
            results.append(read(p));
    } else {
        QThreadPool pool;
        pool.setMaxThreadCount(workers);
        results = QtConcurrent::blockingMapped<QList<Json>>(&pool, ordered,
                                                            [this](const QString &p) { return read(p); });
    }
    // Map results back onto the caller's (possibly duplicated) list.
    QList<Json> out;
    out.reserve(paths.size());
    for (const QString &p : paths)
        out.append(results.at(ordered.indexOf(p)));
    return out;
}

void MetadataCache::flush()
{
    const auto path = cachePath();
    QList<QString> order;
    QHash<QString, Entry> entries;
    {
        QMutexLocker lock(&m_mutex);
        load();
        if (!m_dirty)
            return;
        if (!path) {
            m_dirty = false;
            return;
        }
        order = m_order;
        entries = m_entries;
    }
    std::stable_sort(order.begin(), order.end(), [&](const QString &a, const QString &b) {
        return entries[a].cachedAt > entries[b].cachedAt;
    });
    if (order.size() > kMaxEntries)
        order = order.mid(0, kMaxEntries);

    auto encode = [&](const QList<QString> &keys) {
        Json payload = Json::object();
        payload["schema"] = kSchema;
        Json obj = Json::object();
        for (const QString &k : keys) {
            Json e = Json::object();
            e["metadata"] = entries[k].metadata;
            e["cached_at"] = entries[k].cachedAt;
            obj[py::s(k)] = e;
        }
        payload["entries"] = obj;
        return payload.dump(-1, ' ', false, Json::error_handler_t::replace);
    };
    std::string encoded = encode(order);
    while (qint64(encoded.size()) > kMaxBytes && order.size() > 1) {
        order = order.mid(0, std::max<qsizetype>(1, order.size() / 2));
        encoded = encode(order);
    }
    if (!writeFileAtomically(*path, QByteArray::fromStdString(encoded)))
        return;
    QMutexLocker lock(&m_mutex);
    QHash<QString, Entry> kept;
    for (const QString &k : order)
        kept.insert(k, entries[k]);
    m_order = order;
    m_entries = kept;
    m_dirty = false;
}

CacheStats MetadataCache::stats()
{
    QMutexLocker lock(&m_mutex);
    const int n = int(m_entries.size());
    return CacheStats{n, m_hits, m_misses, workerCount(std::max(1, n))};
}

void MetadataCache::resetForTests()
{
    QMutexLocker lock(&m_mutex);
    m_loaded = false;
    m_dirty = false;
    m_order.clear();
    m_entries.clear();
    m_hits = 0;
    m_misses = 0;
}

} // namespace autotuner::gguf
