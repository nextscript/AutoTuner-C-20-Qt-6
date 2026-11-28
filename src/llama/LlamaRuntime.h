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
                                bool mergeStderr, bool requireSuccess);

// Cached by (path, size, mtime) like the Python lru_cache.
std::optional<QString> probeVersionOutput(const QString &binary);
std::optional<int> probeBuildNumber(const QString &binary);
QString probeBuildInfo(const QString &binary); // "b<build>-<commit>" / "b<build>" / ""
DeviceProbe probeDevices(const QString &binary);
QSet<QString> probeHelpFlags(const QString &binary);

// Resolve a binary name via PATH (shutil.which equivalent) or keep a path.
QString resolveBinary(const QString &nameOrPath);

} // namespace autotuner::llama
