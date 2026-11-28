#pragma once
// Port of hardware.GPUInfo / hardware.SystemInfo.

#include "core/PyCompat.h"

#include <QList>
#include <QString>
#include <QStringList>

#include <optional>

namespace autotuner::hardware {

struct GpuInfo {
    int index = 0;
    QString name;
    QString vendor = QStringLiteral("unknown"); // nvidia|amd|intel|apple|qualcomm|unknown
    long long totalVramMb = 0;
    long long freeVramMb = 0;
    double gpuUtilPercent = 0.0;
    // Selected-runtime device index (legacy name "hip_index"; may be a
    // Vulkan/HIP/CUDA/SYCL/Metal/OpenVINO index). nullopt = unresolved.
    std::optional<int> hipIndex;
    std::optional<int> pciDeviceId;
    std::optional<QString> runtimeBackend;
    std::optional<QString> runtimeDevice;
    bool unifiedMemory = false;
    std::optional<bool> isIntegrated; // nullopt = unknown

    double totalVramGb() const { return double(totalVramMb) / 1024.0; }
    double freeVramGb() const { return double(freeVramMb) / 1024.0; }
    Json toJson() const;
    static GpuInfo fromJson(const Json &j);
};

struct SystemInfo {
    QString osName;
    QString cpuName;
    int cpuCoresPhysical = 1;
    int cpuCoresLogical = 1;
    double totalRamGb = 0.0;
    double freeRamGb = 0.0;
    QList<GpuInfo> gpus;
    QList<GpuInfo> ignoredGpus;

    double totalVramGb() const;
    double freeVramGb() const;
    QString primaryVendor() const;
    bool isMultiGpu() const { return gpus.size() > 1; }
    bool hasUnifiedMemory() const;
    QStringList runtimeBackends() const;
    Json toJson() const;
};

} // namespace autotuner::hardware
