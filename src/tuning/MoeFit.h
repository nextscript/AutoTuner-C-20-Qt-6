#pragma once
// llama.cpp's own MoE automatic (--moe-cache-fit, PR #34318, b13435+): the
// server measures the model and picks every MoE argument that is not given.
//
// Native mode (moeCacheMode "native") therefore leaves the managed arguments
// out of the command and passes only the ones the user wants to keep. What the
// server picked is read back from its log, for display and as the starting
// point of the advanced optimization. Log text is data: it is matched against
// one strict pattern, range checked and never used as a command.

#include "core/PyCompat.h"

#include <QString>
#include <QStringList>

#include <optional>

namespace autotuner::tuning {

struct TunedConfig;

// Config value of the mode.
inline constexpr char kMoeModeNative[] = "native";
bool isNativeMoeMode(const QString &mode);
// "auto" | "manual" | "off" | "native"; anything else is "auto".
QString normalizeMoeCacheMode(const QString &mode);

// Arguments the server picks when they are not given. Same keys as
// opt::effectiveSettings(): threads, batch_threads, batch, ubatch, load_mode,
// n_cpu_moe, moe_device_cache.
const QStringList &moeFitManagedKeys();
// Known keys only, without duplicates, in the order of moeFitManagedKeys().
QStringList normalizeMoeFitOverrides(const QStringList &keys);
// Native mode is selected, the model has experts and the user did not keep `key`.
bool moeFitPicks(const TunedConfig &config, const QString &key);

struct MoeFitReport {
    enum class Status {
        Missing,   // nothing (complete) in the log
        Applied,   // values picked, see below
        ModelFits, // everything is on the GPU, no cache needed
        Unchanged, // the server refused; `message` says why
        Invalid    // contradictory or implausible output: nothing is taken over
    };
    Status status = Status::Missing;
    QString message; // the server's own words (Unchanged / ModelFits) or what was wrong
    bool expertsInCpu = false;
    long long cacheMib = 0;
    double cpuShare = 0.0;
    QString loadMode;
    long long threads = 0;
    long long batchThreads = 0;
    long long ubatch = 0;
    std::optional<long long> batch; // only printed when it was changed
    std::optional<double> coveragePercent; // share of the CPU experts the cache holds

    bool applied() const { return status == Status::Applied; }
    bool sameValues(const MoeFitReport &o) const;
    QString summary() const; // one English line for logs
    Json toJson() const;
    static MoeFitReport fromJson(const Json &j);
};

// --moe-cache-fit typed into the extra arguments while the mode is automatic:
// every managed argument would still be passed and llama.cpp would keep them
// all. Switches to native mode and takes the argument out. True when changed.
bool adoptMoeFitArgument(TunedConfig &config);
// Native mode passes --cpu-moe: without room for a cache llama.cpp changes
// nothing, and -ngl would then put every expert into the VRAM.
bool moeFitKeepsExpertsInCpu(const TunedConfig &config);

// 5.8.8: the build a native setup was saved with. What llama.cpp picks depends
// on the build, so a saved native setup remembers path, size, modification time
// and build number ({} when the binary is unknown or missing).
Json moeFitBinaryIdentity(const QString &binary, std::optional<int> buildNumber);
// "" when `saved` is empty or names the same file; otherwise one English text
// (a translation key) that says what changed: another file, the same file
// rebuilt or replaced, or the file is gone.
QString moeFitBinaryChange(const Json &saved, const Json &current);

// A line of the native fit, with or without llama.cpp's time / level prefix.
bool isMoeFitLogLine(const QString &line);
// `expertsGiven`: --cpu-moe was passed, so the report does not repeat it.
MoeFitReport parseMoeFitLog(const QStringList &lines, bool expertsGiven = false);
// Writes the picked values into the fields that native mode leaves open, so a
// search can start from them. `layers`: value for "all experts in the CPU".
void applyMoeFitReport(TunedConfig &config, const MoeFitReport &report, long long layers);

} // namespace autotuner::tuning
