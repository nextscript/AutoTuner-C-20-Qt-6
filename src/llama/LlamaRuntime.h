#pragma once
// llama.cpp runtime probing: --version (tuner._parse_llama_build_number /
// _parse_llama_commit / probe_binary_build_info), --list-devices
// (hardware._probe_llama_devices) and --help flag discovery.
//
// All probes start the binary with a separate argument list (QProcess,
// never a shell string) and a hard timeout.

#include <QList>
#include <QSet>
#include <QString>
#include <QStringList>

#include <optional>

namespace autotuner::llama {

struct DeviceRecord {
    QString backend;
    int index = 0;
    QString name; // lower-cased like the Python record
    int totalMb = 0;
    int freeMb = 0;
    QString identifier() const { return backend + QString::number(index); }
};

struct DeviceProbe {
    bool authoritative = false;
    QList<DeviceRecord> devices;
};

std::optional<int> parseBuildNumber(const QString &versionOutput);
std::optional<QString> parseCommit(const QString &versionOutput);
DeviceProbe parseDeviceList(const QString &listDevicesOutput);
QSet<QString> parseHelpFlags(const QString &helpOutput);

// Run `program args...`; returns combined or stdout-only output, or nullopt
// when the program is missing, times out, or (requireSuccess) exits non-zero.
std::optional<QString> runProbe(const QString &program, const QStringList &args, int timeoutMs,
                                bool mergeStderr, bool requireSuccess, QString *failure = nullptr);

// Cached by (path, size, mtime) like the Python lru_cache.
std::optional<QString> probeVersionOutput(const QString &binary);
std::optional<int> probeBuildNumber(const QString &binary);
QString probeBuildInfo(const QString &binary); // "b<build>-<commit>" / "b<build>" / ""
DeviceProbe probeDevices(const QString &binary);
QSet<QString> probeHelpFlags(const QString &binary);

// Runs the --version and --help probes once, so that later reads come from the
// cache. For worker threads; the GUI thread then never waits for the binary.
void warmProbeCache(const QString &binary);

// Forgets every cached probe result and failure (Refresh button; upstream 5.8.5
// clear_runtime_capability_caches). The cache key already follows size and mtime,
// so this matters for builds whose DLLs or drivers changed next to an unchanged binary.
void clearProbeCache();

// Why the last --help probe of this binary failed ("" = it did not): missing,
// not startable, timeout or exit code.
QString probeFailure(const QString &binary);

// Raw `<binary> --help` output (merged, success required, cached like the
// flag probe); nullopt when the binary cannot be probed.
std::optional<QString> probeHelpText(const QString &binary);

// ---- Optional llama.cpp capabilities, detected from the binary's --help
// (never gated by a build number: forks, renames and backports differ).

// MoE expert caches: --moe-cache-mib (device/VRAM tier, merged upstream) and
// --moe-cache-host-mib (disk-backed RAM tier, llama.cpp PR #33248, draft).
// Upstream renames only need a new alias in the lists below.
struct MoeCacheCapabilities {
    bool deviceCache = false;
    bool hostCache = false;
    bool cacheFit = false; // 5.8.2: b13435 --moe-cache-fit (PR #34318); needs the device cache
    QString deviceCacheFlag;
    QString hostCacheFlag;
};
const QStringList &moeDeviceCacheFlagAliases();
const QStringList &moeHostCacheFlagAliases();
MoeCacheCapabilities moeCacheCapabilitiesFromFlags(const QSet<QString> &flags);
MoeCacheCapabilities detectMoeCacheCapabilities(const QString &binary);

// Upstream 5.7.3 runtime capabilities (tuner.RuntimeCapabilities.supports_*):
// --override-kv, --reasoning-budget, --reasoning-budget-message,
// --reasoning-budget-min (fork-only; mainline b13044 has no minimum) and
// --yarn-attn-factor. known=false: the binary could not be probed.
struct OverrideCapabilities {
    bool known = false;
    bool overrideKv = false;
    bool reasoningBudget = false;
    bool reasoningBudgetMessage = false;
    bool reasoningBudgetMin = false;
    bool yarnAttnFactor = false;
    bool cacheDisk = false; // 5.8.1: b13372 persistent disk prompt cache (--cache-disk, PR #32303)
    bool kvUnifiedPreempt = false; // 5.8.3: --kv-unified-preempt (PR #33562)
    bool kvOffloadDir = false;     // 5.8.8: b13576 --kv-offload-dir (PR #34174)
};
OverrideCapabilities overrideCapabilitiesFromFlags(const QSet<QString> &flags);
OverrideCapabilities detectOverrideCapabilities(const QString &binary);

// KV cache types accepted by --cache-type-k / --cache-type-v ("allowed
// values: ..." in the help text). known=false: the flag or its value list was
// not found, so nothing can be concluded about individual types.
struct KvCacheCapabilities {
    bool known = false;
    QSet<QString> keyTypes;
    QSet<QString> valueTypes;
    bool supportsKey(const QString &type) const { return keyTypes.contains(type.toLower()); }
    bool supportsValue(const QString &type) const { return valueTypes.contains(type.toLower()); }
    bool supports(const QString &type) const { return supportsKey(type) && supportsValue(type); }
};
KvCacheCapabilities parseKvCacheCapabilities(const QString &helpOutput);
KvCacheCapabilities detectKvCacheCapabilities(const QString &binary);

// Resolve a binary name via PATH (shutil.which equivalent) or keep a path.
QString resolveBinary(const QString &nameOrPath);

} // namespace autotuner::llama
