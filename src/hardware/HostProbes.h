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

// Storage behind `path` (the GGUF): volume, bus/seek-penalty (Windows,
// IOCTL_STORAGE_QUERY_PROPERTY without admin rights), sysfs rotational
// (Linux), network filesystems (all). Best effort: type "unknown" when the
// device cannot be resolved; never throws.
StorageInfo probeStorageForPath(const QString &path);

} // namespace autotuner::hardware
