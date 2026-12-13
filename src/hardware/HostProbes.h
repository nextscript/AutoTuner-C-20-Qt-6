#pragma once
// Real-host implementations of the detect_system() probes.

#include "hardware/HardwareLogic.h"

namespace autotuner::hardware {

HostProbes nativeHostProbes();

// detect_system(): serialized (concurrent WMI/COM sessions crashed the
// Python build), best effort, never throws.
SystemInfo detectSystem(const QString &llamaBinary = {});

// Individual probes, exposed for diagnostics and the CLI.
QList<std::pair<QString, qint64>> windowsRegistryVram();   // _get_vram_from_registry (ordered)
QHash<QString, double> windowsWmiUsedMap();                 // _get_gpu_vram_used_via_wmi
QHash<QString, double> windowsWmiFreeMap();                 // _get_gpu_vram_free_via_wmi
QHash<QString, double> windowsDxgiUsedMap();                // _get_gpu_vram_via_dxgi_powershell (native)
QHash<QString, int> pciDeviceIds();                         // _get_pci_device_ids
QString cpuName();                                          // _detect_cpu_name
std::optional<MemoryStatus> memoryStatus();                 // psutil.virtual_memory()
int physicalCoreCount();                                    // psutil.cpu_count(logical=False)
int logicalCoreCount();                                     // psutil.cpu_count(logical=True)
QString osName();                                           // f"{platform.system()} {platform.release()}"

// Fresh total/free VRAM of the devices in `known` (same order), read from the
// vendor tool that detected them. `source` names the tool. An empty list means
// that the current occupancy of at least one device cannot be read.
QList<GpuInfo> sampleGpuMemory(const QList<GpuInfo> &known, QString *source = nullptr);

// GPU driver version where a vendor tool reports it, else "".
QString gpuDriverVersion();

// Logical processors per core class, fastest class first ({16} on uniform
// CPUs, {16, 8} on a hybrid one). Empty when it cannot be determined.
QList<int> cpuCoreClasses();
// Logical processors this process may use (affinity mask).
int usableLogicalCores();

// Sets the priority of one of our own child processes on Windows: "normal",
// "above_normal" or "high" (never realtime). Returns the priority that is in
// effect afterwards, "" when it cannot be read or on other systems.
QString setProcessPriority(qint64 pid, const QString &priority);

// Storage behind `path` (the GGUF): volume, bus/seek-penalty (Windows,
// IOCTL_STORAGE_QUERY_PROPERTY without admin rights), sysfs rotational
// (Linux), network filesystems (all). Best effort: type "unknown" when the
// device cannot be resolved; never throws.
StorageInfo probeStorageForPath(const QString &path);

} // namespace autotuner::hardware
