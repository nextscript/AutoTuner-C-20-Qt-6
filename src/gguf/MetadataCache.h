#pragma once
// Port of scanner's metadata cache (schema 7, ~/.autotuner/cache/model-metadata-v3.json).
// The file format and cache key are byte-compatible with the Python build,
// so both builds share warm entries.

#include "core/PyCompat.h"

#include <QHash>
#include <QList>
#include <QMutex>
#include <QString>

#include <optional>

namespace autotuner::gguf {

struct CacheStats {
    int entries = 0;
    int hits = 0;
    int misses = 0;
    int workers = 0;
};

class MetadataCache {
public:
    static constexpr int kSchema = 7;
    static constexpr int kMaxEntries = 2048;
    static constexpr qint64 kMaxBytes = 64LL * 1024 * 1024;

    static MetadataCache &instance();

    // read_gguf_metadata(): cached read.
    Json read(const QString &path);
    // read_gguf_metadata_many(): bounded parallel read, deterministic order.
    QList<Json> readMany(const QStringList &paths);
    // flush_gguf_metadata_cache()
    void flush();
    CacheStats stats();
    void resetForTests();

    static std::optional<QString> cachePath();
    static std::optional<QString> cacheKey(const QString &path);
    static int workerCount(int itemCount);

private:
    MetadataCache() = default;
    void load();

    struct Entry {
        Json metadata;
        long long cachedAt = 0;
    };

    QMutex m_mutex;
    bool m_loaded = false;
    bool m_dirty = false;
    // Insertion-ordered so ties on cached_at keep the Python order.
    QList<QString> m_order;
    QHash<QString, Entry> m_entries;
    int m_hits = 0;
    int m_misses = 0;
};

// Raw stat signature used by the cache key: st_size and st_mtime_ns.
bool statSignature(const QString &path, qint64 *size, long long *mtimeNs);

} // namespace autotuner::gguf
