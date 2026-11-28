#pragma once
// Platform-independent part of hardware.py: classification, matching,
// filtering, merging, runtime-device mapping, tool-output parsers and the
// detect_system() orchestration (with injectable probes for testing).

#include "hardware/HardwareTypes.h"
#include "llama/LlamaRuntime.h"

#include <QHash>
#include <QMap>
#include <QSet>

#include <functional>
#include <optional>
#include <tuple>

namespace autotuner::hardware {

QString vendorFromName(const QString &name);
std::optional<bool> inferIntegratedGpu(const QString &name, const QString &vendor, long long totalVramMb = 0,
                                       const QString &pciSlot = {});
QSet<QString> gpuMatchTokens(const QString &name);
std::optional<int> bestGpuNameMatch(const QString &gpuName, const QStringList &candidates);

// (used, ignored) - returns indices into `gpus` to keep identity explicit.
std::pair<QList<GpuInfo>, QList<GpuInfo>> filterInferenceGpus(const QList<GpuInfo> &gpus);

// Legacy (index, name, total_mb, free_mb) tuple of a --list-devices row.
struct LlamaDeviceTuple {
    int index = 0;
    QString name;
    int totalMb = 0;
    int freeMb = 0;
};
// _map_gpus_to_llama_devices: gpu position -> device.
QMap<int, LlamaDeviceTuple> mapGpusToLlamaDevices(const QList<GpuInfo> &gpus, const QList<LlamaDeviceTuple> &devices);

// Tool-output parsers (identical semantics to the Python code paths).
QList<GpuInfo> parseNvidiaSmi(const QString &out);
QHash<QString, double> parseNvidiaSmiUtilization(const QString &out);
std::optional<QList<GpuInfo>> parseRocmSmiJson(const QString &out); // nullopt -> use text fallback
QList<GpuInfo> parseRocmSmiText(const QString &out);
QString cleanLspciLabel(const QString &label);
QString shortenGpuDisplayName(const QString &name, std::optional<int> pciDeviceId = std::nullopt);
struct LspciLine {
    QString slot;
    QString cls;
    QString name;
    std::optional<int> deviceId;
};
std::optional<LspciLine> parseLspciMmLine(const QString &line);
// {slot: (name, device_id)} including the "0000:" alias entries.
QList<std::pair<QString, std::pair<QString, std::optional<int>>>> parseLspciGpuMap(const QString &out);
struct VulkanDevice {
    int index = 0;
    QString name; // lower-cased
    std::optional<int> deviceId;
};
QList<VulkanDevice> parseVulkanSummary(const QString &out);
std::optional<QStringList> parseVulkanJsonOrder(const QString &out);
QStringList parseVulkanTextOrder(const QString &out);

QString formatSystem(const SystemInfo &info);

// Everything detect_system needs from the host, so the orchestration can be
// tested with recorded/synthetic inputs.
struct MemoryStatus {
    qint64 totalBytes = 0;
    qint64 availableBytes = 0;
};

struct HostProbes {
    std::function<QList<GpuInfo>()> nvidia;
    std::function<QList<GpuInfo>()> amdRocm;
    std::function<QList<GpuInfo>()> apple;
    std::function<QList<GpuInfo>(const QSet<QString> &)> windowsGpus;
    std::function<QList<GpuInfo>(const QSet<QString> &)> linuxDrmGpus;
    std::function<QList<GpuInfo>(const QSet<QString> &)> linuxOtherGpus;
    std::function<QHash<QString, int>()> pciDeviceIds;
    std::function<QString(const QString &)> resolveLlamaBinary;
    std::function<llama::DeviceProbe(const QString &)> llamaDevices;
    std::function<std::optional<MemoryStatus>()> memory;
    std::function<QString()> cpuName;
    std::function<int()> coresPhysical;
    std::function<int()> coresLogical;
    std::function<QString()> osName;
    std::function<QList<VulkanDevice>()> vulkanSummary;
    std::function<QStringList()> vulkanOrder;
};

SystemInfo detectSystemWith(const HostProbes &probes, const QString &llamaBinary = {});

// _assign_hip_indices (mutates gpus).
void assignHipIndices(QList<GpuInfo> &gpus, const QString &llamaBinary, const HostProbes &probes);

} // namespace autotuner::hardware
