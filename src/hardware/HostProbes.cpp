#include "hardware/HostProbes.h"

#include "llama/LlamaRuntime.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QLibrary>
#include <QMutex>
#include <QMutexLocker>
#include <QProcessEnvironment>
#include <QRegularExpression>
#include <QStandardPaths>
#include <QStorageInfo>
#include <QSysInfo>
#include <QThread>
#include <QVariant>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <functional>
#include <map>
#include <set>

#ifdef Q_OS_WIN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define _WIN32_DCOM
#include <windows.h>
#include <comdef.h>
#include <wbemidl.h>
#include <winioctl.h>
#endif

#ifdef Q_OS_LINUX
#include <sys/stat.h>
#include <sys/sysmacros.h>
#endif

#ifdef Q_OS_MACOS
#include <mach/mach.h>
#include <sys/sysctl.h>
#include <sys/utsname.h>
#endif

namespace autotuner::hardware {

namespace {

using RE = QRegularExpression;

// Parity gate for a defect in the Python original: hardware.py builds its WMI
// moniker as "winmgmts:\\root\\cimv2" (doubled backslashes), which
// Windows rejects with 0x80041021, so _get_gpu_vram_used_via_wmi,
// _get_gpu_vram_free_via_wmi and _get_pci_device_ids always return {} there.
// Porting rule: parity first. The working native WMI queries are enabled only
// with AUTOTUNER_NATIVE_WMI=1 (see docs/FEATURE_MATRIX.md, deviation D-HW-1).
[[maybe_unused]] bool nativeWmiEnabled()
{
    const QString v = qEnvironmentVariable("AUTOTUNER_NATIVE_WMI").trimmed().toLower();
    return v == QLatin1String("1") || v == QLatin1String("true") || v == QLatin1String("on") || v == QLatin1String("yes");
}

[[maybe_unused]] bool isVirtualAdapter(const QString &lowerName)
{
    for (const char *skip : {"basic render", "remote display", "hyper-v", "rdp", "microsoft", "mirror"})
        if (lowerName.contains(QLatin1String(skip)))
            return true;
    return false;
}

std::optional<QString> runTool(const QString &program, const QStringList &args, int timeoutMs = 5000)
{
    // hardware._run: stdout only, exit code 0 required.
    const QString exe = QStandardPaths::findExecutable(program);
    if (exe.isEmpty())
        return std::nullopt;
    return llama::runProbe(exe, args, timeoutMs, false, true);
}

// ---------------------------------------------------------------------------
// NVML fallback (only used when nvidia-smi is not on PATH).

QList<GpuInfo> nvmlGpus()
{
    struct NvmlMemory {
        unsigned long long total, free, used;
    };
    struct NvmlUtil {
        unsigned int gpu, memory;
    };
    using InitFn = int (*)();
    using CountFn = int (*)(unsigned int *);
    using HandleFn = int (*)(unsigned int, void **);
    using NameFn = int (*)(void *, char *, unsigned int);
    using MemFn = int (*)(void *, NvmlMemory *);
    using UtilFn = int (*)(void *, NvmlUtil *);
#ifdef Q_OS_WIN
    QLibrary lib(QStringLiteral("nvml"));
#else
    QLibrary lib(QStringLiteral("nvidia-ml"), 1);
#endif
    if (!lib.load())
        return {};
    auto init = reinterpret_cast<InitFn>(lib.resolve("nvmlInit_v2"));
    auto shutdown = reinterpret_cast<InitFn>(lib.resolve("nvmlShutdown"));
    auto count = reinterpret_cast<CountFn>(lib.resolve("nvmlDeviceGetCount_v2"));
    auto handle = reinterpret_cast<HandleFn>(lib.resolve("nvmlDeviceGetHandleByIndex_v2"));
    auto name = reinterpret_cast<NameFn>(lib.resolve("nvmlDeviceGetName"));
    auto mem = reinterpret_cast<MemFn>(lib.resolve("nvmlDeviceGetMemoryInfo"));
    auto util = reinterpret_cast<UtilFn>(lib.resolve("nvmlDeviceGetUtilizationRates"));
    if (!init || !shutdown || !count || !handle || !name || !mem || init() != 0)
        return {};
    QList<GpuInfo> gpus;
    unsigned int n = 0;
    if (count(&n) == 0) {
        for (unsigned int i = 0; i < n; ++i) {
            void *h = nullptr;
            char buf[96] = {};
            NvmlMemory m{};
            if (handle(i, &h) != 0 || name(h, buf, sizeof(buf)) != 0 || mem(h, &m) != 0)
                continue;
            GpuInfo g;
            g.index = int(i);
            g.name = QString::fromUtf8(buf);
            g.vendor = QStringLiteral("nvidia");
            g.totalVramMb = (long long)(m.total / (1024 * 1024));
            g.freeVramMb = (long long)(m.free / (1024 * 1024));
            NvmlUtil u{};
            if (util && util(h, &u) == 0)
                g.gpuUtilPercent = double(u.gpu);
            g.isIntegrated = false;
            gpus << g;
        }
    }
    shutdown();
    return gpus;
}

QList<GpuInfo> detectNvidia()
{
    if (QStandardPaths::findExecutable(QStringLiteral("nvidia-smi")).isEmpty())
        return nvmlGpus();
    const auto out = runTool(QStringLiteral("nvidia-smi"),
                             {QStringLiteral("--query-gpu=index,name,memory.total,memory.free,utilization.gpu"),
                              QStringLiteral("--format=csv,noheader,nounits")});
    return out ? parseNvidiaSmi(*out) : QList<GpuInfo>{};
}

[[maybe_unused]] QHash<QString, double> nvidiaUtilization()
{
    if (QStandardPaths::findExecutable(QStringLiteral("nvidia-smi")).isEmpty())
        return {};
    const auto out = runTool(QStringLiteral("nvidia-smi"), {QStringLiteral("--query-gpu=index,name,utilization.gpu"),
                                                             QStringLiteral("--format=csv,noheader,nounits")});
    return out ? parseNvidiaSmiUtilization(*out) : QHash<QString, double>{};
}

QList<GpuInfo> detectAmdRocm()
{
    if (QStandardPaths::findExecutable(QStringLiteral("rocm-smi")).isEmpty())
        return {};
    if (const auto out = runTool(QStringLiteral("rocm-smi"), {QStringLiteral("--showmeminfo"), QStringLiteral("vram"),
                                                               QStringLiteral("--showproductname"), QStringLiteral("--json")})) {
        if (auto gpus = parseRocmSmiJson(*out))
            return *gpus;
    }
    const auto out = runTool(QStringLiteral("rocm-smi"), {QStringLiteral("--showmeminfo"), QStringLiteral("vram")});
    return out ? parseRocmSmiText(*out) : QList<GpuInfo>{};
}

// ---------------------------------------------------------------------------
// Linux

#ifdef Q_OS_LINUX
std::optional<long long> readIntFile(const QString &path)
{
    QFile f(path);
    if (!f.open(QIODevice::ReadOnly))
        return std::nullopt;
    const QString raw = QString::fromUtf8(f.readAll()).trimmed();
    if (raw.isEmpty())
        return std::nullopt;
    bool ok = false;
    long long v = 0;
    if (raw.startsWith(QLatin1String("0x"), Qt::CaseInsensitive))
        v = raw.mid(2).toLongLong(&ok, 16);
    else if (raw.startsWith(QLatin1String("0o"), Qt::CaseInsensitive))
        v = raw.mid(2).toLongLong(&ok, 8);
    else if (raw.startsWith(QLatin1String("0b"), Qt::CaseInsensitive))
        v = raw.mid(2).toLongLong(&ok, 2);
    else
        v = raw.toLongLong(&ok, 10);
    return ok ? std::optional<long long>(v) : std::nullopt;
}

QList<std::pair<QString, std::pair<QString, std::optional<int>>>> linuxLspciMap()
{
    if (QStandardPaths::findExecutable(QStringLiteral("lspci")).isEmpty())
        return {};
    auto out = runTool(QStringLiteral("lspci"), {QStringLiteral("-D"), QStringLiteral("-nnmm")});
    if (!out || out->isEmpty())
        out = runTool(QStringLiteral("lspci"), {QStringLiteral("-nnmm")});
    if (!out || out->isEmpty())
        out = runTool(QStringLiteral("lspci"), {QStringLiteral("-mm")});
    if (!out || out->isEmpty())
        return {};
    return parseLspciGpuMap(*out);
}

QList<GpuInfo> detectLinuxDrm(const QSet<QString> &skipNames)
{
    const QDir drm(QStringLiteral("/sys/class/drm"));
    if (!drm.exists())
        return {};
    QSet<QString> skip;
    for (const auto &n : skipNames)
        skip.insert(n.toLower());
    const auto lspci = linuxLspciMap();
    auto lookup = [&](const QString &slot) -> const std::pair<QString, std::optional<int>> * {
        for (const auto &kv : lspci)
            if (kv.first == slot)
                return &kv.second;
        return nullptr;
    };
    QStringList cards = drm.entryList({QStringLiteral("card[0-9]*")}, QDir::AllEntries | QDir::System, QDir::Name);
    QList<GpuInfo> gpus;
    QSet<QString> seenSlots;
    for (const QString &card : cards) {
        const QString dev = drm.filePath(card) + QStringLiteral("/device");
        if (!QFileInfo::exists(dev))
            continue;
        const auto vendorId = readIntFile(dev + QStringLiteral("/vendor"));
        const auto deviceId = readIntFile(dev + QStringLiteral("/device"));
        if (!vendorId)
            continue;
        QString slot = QFileInfo(QFileInfo(dev).canonicalFilePath()).fileName();
        QFile uevent(dev + QStringLiteral("/uevent"));
        if (uevent.open(QIODevice::ReadOnly)) {
            for (const QString &line : QString::fromUtf8(uevent.readAll()).split(QLatin1Char('\n')))
                if (line.startsWith(QLatin1String("PCI_SLOT_NAME="))) {
                    slot = line.section(QLatin1Char('='), 1).trimmed();
                    break;
                }
        }
        if (!slot.isEmpty() && seenSlots.contains(slot))
            continue;
        if (!slot.isEmpty())
            seenSlots.insert(slot);
        const auto *mapped = slot.isEmpty() ? nullptr : lookup(slot);
        QString name = mapped ? mapped->first : QString();
        if (name.isEmpty()) {
            const QString vendorLabel = *vendorId == 0x1002 ? QStringLiteral("AMD")
                                        : *vendorId == 0x10DE ? QStringLiteral("NVIDIA")
                                        : *vendorId == 0x8086 ? QStringLiteral("Intel")
                                                              : QStringLiteral("Unknown");
            const QString devLabel = deviceId ? QStringLiteral("0x%1").arg(*deviceId, 4, 16, QLatin1Char('0')) : card;
            name = QStringLiteral("%1 GPU %2").arg(vendorLabel, devLabel);
        }
        if (skip.contains(name.toLower()))
            continue;
        const long long totalB = readIntFile(dev + QStringLiteral("/mem_info_vram_total")).value_or(0);
        const long long usedB = readIntFile(dev + QStringLiteral("/mem_info_vram_used")).value_or(0);
        const long long freeB = std::max<long long>(0, totalB - usedB);
        const auto busy = readIntFile(dev + QStringLiteral("/gpu_busy_percent"));
        GpuInfo g;
        g.index = int(gpus.size());
        g.name = name;
        g.vendor = vendorFromName(name);
        g.totalVramMb = totalB / (1024 * 1024);
        g.freeVramMb = freeB / (1024 * 1024);
        g.gpuUtilPercent = busy ? double(*busy) : 0.0;
        g.pciDeviceId = deviceId ? std::optional<int>(int(*deviceId)) : (mapped ? mapped->second : std::nullopt);
        g.isIntegrated = inferIntegratedGpu(name, g.vendor, g.totalVramMb, slot);
        g.unifiedMemory = g.isIntegrated == std::optional<bool>(true);
        gpus << g;
    }
    return gpus;
}

QList<GpuInfo> detectLinuxOther(const QSet<QString> &skipNames)
{
    QSet<QString> skip;
    for (const auto &n : skipNames)
        skip.insert(n.toLower());
    QList<GpuInfo> gpus;
    QSet<QString> seen;
    for (const auto &[slot, value] : linuxLspciMap()) {
        const QString lname = value.first.toLower();
        if (skip.contains(lname) || seen.contains(lname))
            continue;
        seen.insert(lname);
        GpuInfo g;
        g.index = int(gpus.size());
        g.name = value.first;
        g.vendor = vendorFromName(value.first);
        g.pciDeviceId = value.second;
        g.isIntegrated = inferIntegratedGpu(value.first, g.vendor, 0, slot);
        g.unifiedMemory = g.isIntegrated == std::optional<bool>(true);
        gpus << g;
    }
    return gpus;
}
#endif

// ---------------------------------------------------------------------------
// Windows: registry + WMI

#ifdef Q_OS_WIN
using WmiRow = QHash<QString, QVariant>;

QVariant variantToQt(const VARIANT &v)
{
    switch (v.vt) {
    case VT_BSTR:
        return QString::fromWCharArray(v.bstrVal, int(SysStringLen(v.bstrVal)));
    case VT_I4:
        return qlonglong(v.lVal);
    case VT_UI4:
        return qulonglong(v.ulVal);
    case VT_I8:
        return qlonglong(v.llVal);
    case VT_UI8:
        return qulonglong(v.ullVal);
    case VT_I2:
        return qlonglong(v.iVal);
    case VT_UI2:
        return qulonglong(v.uiVal);
    case VT_BOOL:
        return v.boolVal != VARIANT_FALSE;
    default:
        return {};
    }
}

class ComScope {
public:
    ComScope()
    {
        const HRESULT hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        m_uninit = SUCCEEDED(hr); // RPC_E_CHANGED_MODE: thread already in an apartment
        CoInitializeSecurity(nullptr, -1, nullptr, nullptr, RPC_C_AUTHN_LEVEL_DEFAULT, RPC_C_IMP_LEVEL_IMPERSONATE,
                             nullptr, EOAC_NONE, nullptr);
    }
    ~ComScope()
    {
        if (m_uninit)
            CoUninitialize();
    }

private:
    bool m_uninit = false;
};

std::optional<QList<WmiRow>> wmiQuery(const wchar_t *wql, std::initializer_list<const wchar_t *> fields)
{
    ComScope com;
    IWbemLocator *locator = nullptr;
    if (FAILED(CoCreateInstance(CLSID_WbemLocator, nullptr, CLSCTX_INPROC_SERVER, IID_IWbemLocator,
                                reinterpret_cast<void **>(&locator))))
        return std::nullopt;
    IWbemServices *services = nullptr;
    BSTR ns = SysAllocString(L"ROOT\\CIMV2");
    const HRESULT hr = locator->ConnectServer(ns, nullptr, nullptr, nullptr, 0, nullptr, nullptr, &services);
    SysFreeString(ns);
    locator->Release();
    if (FAILED(hr))
        return std::nullopt;
    CoSetProxyBlanket(services, RPC_C_AUTHN_WINNT, RPC_C_AUTHZ_NONE, nullptr, RPC_C_AUTHN_LEVEL_CALL,
                      RPC_C_IMP_LEVEL_IMPERSONATE, nullptr, EOAC_NONE);
    IEnumWbemClassObject *enumerator = nullptr;
    BSTR lang = SysAllocString(L"WQL");
    BSTR query = SysAllocString(wql);
    const HRESULT qhr = services->ExecQuery(lang, query, WBEM_FLAG_FORWARD_ONLY | WBEM_FLAG_RETURN_IMMEDIATELY,
                                            nullptr, &enumerator);
    SysFreeString(lang);
    SysFreeString(query);
    if (FAILED(qhr)) {
        services->Release();
        return std::nullopt;
    }
    QList<WmiRow> rows;
    for (;;) {
        IWbemClassObject *obj = nullptr;
        ULONG returned = 0;
        if (FAILED(enumerator->Next(5000, 1, &obj, &returned)) || returned == 0)
            break;
        WmiRow row;
        for (const wchar_t *field : fields) {
            VARIANT v;
            VariantInit(&v);
            if (SUCCEEDED(obj->Get(field, 0, &v, nullptr, nullptr)))
                row.insert(QString::fromWCharArray(field), variantToQt(v));
            VariantClear(&v);
        }
        rows << row;
        obj->Release();
    }
    enumerator->Release();
    services->Release();
    return rows;
}

QString wmiStr(const WmiRow &row, const char *key)
{
    const QVariant v = row.value(QString::fromLatin1(key));
    return v.isValid() ? v.toString() : QString();
}

double wmiNum(const WmiRow &row, const char *key)
{
    // WMI returns uint64 properties as strings; Python float()/int() them.
    const QVariant v = row.value(QString::fromLatin1(key));
    if (!v.isValid())
        return 0.0;
    bool ok = false;
    const double d = v.toString().trimmed().toDouble(&ok);
    return ok ? d : 0.0;
}

QHash<QString, QString> wmiDevIdToName(bool requirePciAndPsFilter)
{
    QHash<QString, QString> devidToName;
    const auto rows = wmiQuery(L"SELECT Name, VideoProcessor, PNPDeviceID FROM Win32_VideoController",
                               {L"Name", L"VideoProcessor", L"PNPDeviceID"});
    if (!rows)
        return devidToName;
    static const RE devRe(QStringLiteral("\\(0x([0-9a-fA-F]+)\\)"));
    static const RE psVirtual(QStringLiteral("Basic Render|Remote Display|Hyper-V|RDP|Mirror"),
                              QRegularExpression::CaseInsensitiveOption);
    for (const auto &row : *rows) {
        const QString name = wmiStr(row, "Name").trimmed();
        const QString processor = wmiStr(row, "VideoProcessor").trimmed();
        if (requirePciAndPsFilter) {
            // PowerShell: PNPDeviceID -like 'PCI*' -and Name -notmatch '...'
            if (!wmiStr(row, "PNPDeviceID").startsWith(QLatin1String("PCI"), Qt::CaseInsensitive)
                || psVirtual.match(name).hasMatch())
                continue;
        } else if (isVirtualAdapter(name.toLower())) {
            continue;
        }
        if (name.isEmpty() || processor.isEmpty())
            continue;
        if (const auto m = devRe.match(processor); m.hasMatch())
            devidToName.insert(m.captured(1).toLower(), name);
    }
    return devidToName;
}

std::optional<QString> matchLuid(const QString &luidDev, const QHash<QString, QString> &devidToName)
{
    if (devidToName.contains(luidDev))
        return devidToName.value(luidDev);
    bool ok = false;
    const qlonglong luidInt = luidDev.toLongLong(&ok, 16);
    if (!ok)
        return std::nullopt;
    for (auto it = devidToName.cbegin(); it != devidToName.cend(); ++it) {
        bool ok2 = false;
        if (it.key().toLongLong(&ok2, 16) == luidInt && ok2)
            return it.value();
    }
    return std::nullopt;
}

// PowerShell $regVram: DriverDesc -> qwMemorySize for every class subkey,
// without the virtual-adapter filter (last DriverDesc wins).
QHash<QString, qint64> registryVramByDriverDesc()
{
    QHash<QString, qint64> out;
    const wchar_t *base = L"SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}";
    HKEY baseKey = nullptr;
    if (RegOpenKeyExW(HKEY_LOCAL_MACHINE, base, 0, KEY_READ, &baseKey) != ERROR_SUCCESS)
        return out;
    for (DWORD i = 0;; ++i) {
        wchar_t name[256];
        DWORD len = 256;
        if (RegEnumKeyExW(baseKey, i, name, &len, nullptr, nullptr, nullptr, nullptr) != ERROR_SUCCESS)
            break;
        HKEY key = nullptr;
        if (RegOpenKeyExW(baseKey, name, 0, KEY_READ, &key) != ERROR_SUCCESS)
            continue;
        wchar_t desc[512];
        DWORD dsize = sizeof(desc);
        unsigned long long qw = 0;
        DWORD qsize = sizeof(qw);
        DWORD type = 0;
        if (RegQueryValueExW(key, L"DriverDesc", nullptr, nullptr, reinterpret_cast<BYTE *>(desc), &dsize) == ERROR_SUCCESS
            && RegQueryValueExW(key, L"HardwareInformation.qwMemorySize", nullptr, &type, reinterpret_cast<BYTE *>(&qw),
                                &qsize) == ERROR_SUCCESS
            && (type == REG_QWORD || type == REG_DWORD)) {
            const QString d = QString::fromWCharArray(desc, int(dsize / sizeof(wchar_t))).section(QChar(0), 0, 0);
            out.insert(d, type == REG_DWORD ? qint64(qw & 0xffffffffULL) : qint64(qw));
        }
        RegCloseKey(key);
    }
    RegCloseKey(baseKey);
    return out;
}

// Counter -> controller matching of the PowerShell scripts: (name, used MiB).
QList<std::pair<QString, qint64>> dxgiCounterMatches()
{
    QList<std::pair<QString, qint64>> out;
    const auto devidToName = wmiDevIdToName(true);
    const auto counters = wmiQuery(
        L"SELECT Name, DedicatedUsage FROM Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory",
        {L"Name", L"DedicatedUsage"});
    if (!counters)
        return out;
    static const RE hexPart(QStringLiteral("^0x([0-9a-fA-F]+)$"));
    for (const auto &row : *counters) {
        const QString counterName = wmiStr(row, "Name").section(QStringLiteral("_phys"), 0, 0).trimmed();
        const QStringList parts = counterName.split(QLatin1Char('_'));
        if (parts.size() < 3)
            continue;
        QString luidDev;
        for (qsizetype i = parts.size() - 1; i >= 0; --i)
            if (const auto m = hexPart.match(parts[i]); m.hasMatch()) {
                luidDev = m.captured(1); // the LAST 0x part
                break;
            }
        if (luidDev.isEmpty())
            continue;
        const qint64 usedMb = std::max<qint64>(0, qint64(wmiNum(row, "DedicatedUsage"))) / (1024 * 1024);
        std::optional<QString> ctrl = matchLuid(luidDev.toLower(), devidToName);
        if (!ctrl && usedMb > 100) {
            for (const QString &name : devidToName) {
                if (name.contains(QLatin1String("Radeon"), Qt::CaseInsensitive)
                    || name.contains(QLatin1String("GeForce"), Qt::CaseInsensitive)
                    || name.contains(QLatin1String("RTX"), Qt::CaseInsensitive)
                    || name.contains(QLatin1String("GTX"), Qt::CaseInsensitive)) {
                    ctrl = name;
                    break;
                }
            }
            if (!ctrl && devidToName.size() == 1)
                ctrl = devidToName.cbegin().value();
        }
        if (ctrl)
            out.append({*ctrl, usedMb});
    }
    return out;
}

QList<GpuInfo> detectWindowsGpus(const QSet<QString> &skipNames)
{
    QSet<QString> skip;
    for (const auto &n : skipNames)
        skip.insert(n.toLower());
    const QHash<QString, double> used = windowsWmiUsedMap();
    std::optional<QHash<QString, double>> dxgi, freeMap;
    auto dxgiMap = [&]() -> const QHash<QString, double> & {
        if (!dxgi)
            dxgi = windowsDxgiUsedMap();
        return *dxgi;
    };
    auto wmiFree = [&]() -> const QHash<QString, double> & {
        if (!freeMap)
            freeMap = windowsWmiFreeMap();
        return *freeMap;
    };
    const QHash<QString, double> util = nvidiaUtilization();
    const auto registry = windowsRegistryVram();
    QList<GpuInfo> gpus;
    auto freeFor = [&](const QString &lower, long long totalMb) -> long long {
        if (used.contains(lower))
            return std::max<long long>(0, totalMb - (long long)used.value(lower));
        if (dxgiMap().contains(lower))
            return std::max<long long>(0, totalMb - (long long)dxgiMap().value(lower));
        if (wmiFree().contains(lower))
            return (long long)std::min<double>(wmiFree().value(lower), double(totalMb));
        return 0;
    };
    if (!registry.isEmpty()) {
        for (const auto &[name, bytes] : registry) {
            const QString lower = name.toLower();
            if (skip.contains(lower))
                continue;
            GpuInfo g;
            g.index = int(gpus.size());
            g.name = name;
            g.vendor = vendorFromName(name);
            g.totalVramMb = bytes / (1024 * 1024);
            g.freeVramMb = freeFor(lower, g.totalVramMb);
            g.gpuUtilPercent = util.value(lower, 0.0);
            g.isIntegrated = inferIntegratedGpu(name, g.vendor, g.totalVramMb);
            g.unifiedMemory = g.isIntegrated == std::optional<bool>(true);
            gpus << g;
        }
        return gpus;
    }
    // Fallback (_WIN_GPU_PS path): one entry per matched performance counter,
    // total VRAM from the unfiltered DriverDesc -> qwMemorySize table.
    const auto regByDesc = registryVramByDriverDesc();
    for (const auto &m : dxgiCounterMatches()) {
        const QString name = m.first.trimmed();
        if (name.isEmpty() || skip.contains(name.toLower()))
            continue;
        const qint64 vram = std::max<qint64>(0, regByDesc.value(m.first, 0));
        GpuInfo g;
        g.index = int(gpus.size());
        g.name = name;
        g.vendor = vendorFromName(name);
        g.totalVramMb = vram / (1024 * 1024);
        const long long psFree = std::max<long long>(0, (long long)(double(vram) / (1024.0 * 1024.0) - double(m.second)));
        g.freeVramMb = std::min(psFree, g.totalVramMb);
        g.isIntegrated = inferIntegratedGpu(name, g.vendor, g.totalVramMb);
        g.unifiedMemory = g.isIntegrated == std::optional<bool>(true);
        gpus << g;
    }
    return gpus;
}
#endif

} // namespace

// ---------------------------------------------------------------------------
// Public Windows probes (empty elsewhere)

QList<std::pair<QString, qint64>> windowsRegistryVram()
{
    QList<std::pair<QString, qint64>> result;
#ifdef Q_OS_WIN
    const wchar_t *base = L"SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}";
    HKEY baseKey = nullptr;
    if (RegOpenKeyExW(HKEY_LOCAL_MACHINE, base, 0, KEY_READ, &baseKey) != ERROR_SUCCESS)
        return result;
    QStringList subkeys;
    static const RE fourDigits(QStringLiteral("^\\d{4}$"));
    for (DWORD i = 0;; ++i) {
        wchar_t name[256];
        DWORD len = 256;
        if (RegEnumKeyExW(baseKey, i, name, &len, nullptr, nullptr, nullptr, nullptr) != ERROR_SUCCESS)
            break;
        const QString key = QString::fromWCharArray(name, int(len));
        if (fourDigits.match(key).hasMatch())
            subkeys << key;
    }
    RegCloseKey(baseKey);
    QSet<QString> seen;
    for (const QString &sub : subkeys) {
        HKEY key = nullptr;
        const std::wstring path = std::wstring(base) + L"\\" + sub.toStdWString();
        if (RegOpenKeyExW(HKEY_LOCAL_MACHINE, path.c_str(), 0, KEY_READ, &key) != ERROR_SUCCESS)
            continue;
        QString desc;
        qint64 vram = 0;
        wchar_t buf[512];
        DWORD size = sizeof(buf);
        DWORD type = 0;
        if (RegQueryValueExW(key, L"DriverDesc", nullptr, &type, reinterpret_cast<BYTE *>(buf), &size) == ERROR_SUCCESS
            && (type == REG_SZ || type == REG_EXPAND_SZ)) {
            desc = QString::fromWCharArray(buf, int(size / sizeof(wchar_t))).section(QChar(0), 0, 0);
            unsigned long long qw = 0;
            DWORD qsize = sizeof(qw);
            if (RegQueryValueExW(key, L"HardwareInformation.qwMemorySize", nullptr, &type,
                                 reinterpret_cast<BYTE *>(&qw), &qsize) == ERROR_SUCCESS) {
                if (type == REG_QWORD)
                    vram = qint64(qw);
                else if (type == REG_DWORD)
                    vram = qint64(qw & 0xffffffffULL);
            }
        }
        RegCloseKey(key);
        if (desc.isEmpty() || vram <= 0 || isVirtualAdapter(desc.toLower()))
            continue;
        QString unique = desc;
        if (seen.contains(unique))
            unique = QStringLiteral("%1 [%2]").arg(desc, sub);
        seen.insert(unique);
        result.append({unique, vram});
    }
#endif
    return result;
}

QHash<QString, double> windowsWmiUsedMap()
{
    QHash<QString, double> result;
#ifdef Q_OS_WIN
    if (!nativeWmiEnabled())
        return result;
    const auto devidToName = wmiDevIdToName(false);
    const auto counters = wmiQuery(
        L"SELECT Name, DedicatedUsage FROM Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory",
        {L"Name", L"DedicatedUsage"});
    if (!counters)
        return result;
    for (const auto &row : *counters) {
        const QString counterName = wmiStr(row, "Name").section(QStringLiteral("_phys"), 0, 0).trimmed();
        if (counterName.isEmpty())
            continue;
        QString luidDev;
        for (const QString &part : counterName.split(QLatin1Char('_')))
            if (part.startsWith(QLatin1String("0x"))) {
                luidDev = part.mid(2).toLower(); // Python takes the FIRST 0x part
                break;
            }
        const double usedMb = wmiNum(row, "DedicatedUsage") / (1024.0 * 1024.0);
        if (luidDev.isEmpty())
            continue;
        const auto name = matchLuid(luidDev, devidToName);
        result.insert(name ? name->toLower() : counterName.toLower(), usedMb);
    }
#endif
    return result;
}

QHash<QString, double> windowsWmiFreeMap()
{
    QHash<QString, double> result;
#ifdef Q_OS_WIN
    if (!nativeWmiEnabled())
        return result;
    const auto rows = wmiQuery(L"SELECT Name, AvailableVideoMemory FROM Win32_VideoController",
                               {L"Name", L"AvailableVideoMemory"});
    if (!rows)
        return result;
    for (const auto &row : *rows) {
        const QString name = wmiStr(row, "Name").trimmed();
        if (name.isEmpty() || isVirtualAdapter(name.toLower()))
            continue;
        const double freeBytes = std::max(0.0, wmiNum(row, "AvailableVideoMemory"));
        result.insert(name.toLower(), freeBytes / (1024.0 * 1024.0));
    }
#endif
    return result;
}

QHash<QString, double> windowsDxgiUsedMap()
{
    QHash<QString, double> result;
#ifdef Q_OS_WIN
    // Native equivalent of the PowerShell fallback script.
    const auto registry = windowsRegistryVram();
    QHash<QString, double> wmiUsed;
    for (const auto &[name, usedMb] : dxgiCounterMatches()) {
        const QString lower = name.trimmed().toLower();
        if (lower.isEmpty() || isVirtualAdapter(lower))
            continue;
        wmiUsed.insert(lower, double(usedMb));
    }
    for (const auto &[regName, bytes] : registry) {
        const QString lower = regName.toLower();
        if (isVirtualAdapter(lower))
            continue;
        if (double(bytes) / (1024.0 * 1024.0) > 0)
            result.insert(lower, wmiUsed.value(lower, 0.0));
    }
#endif
    return result;
}

QHash<QString, int> pciDeviceIds()
{
    QHash<QString, int> result;
#if defined(Q_OS_LINUX)
    for (const auto &[slot, value] : linuxLspciMap())
        if (value.second)
            result.insert(value.first.toLower(), *value.second);
#elif defined(Q_OS_WIN)
    if (!nativeWmiEnabled())
        return result;
    const auto rows = wmiQuery(L"SELECT Name, VideoProcessor, PNPDeviceID FROM Win32_VideoController",
                               {L"Name", L"VideoProcessor", L"PNPDeviceID"});
    if (!rows)
        return result;
    static const RE devRe(QStringLiteral("\\(0x([0-9a-fA-F]+)\\)"));
    static const RE pnpRe(QStringLiteral("DEV_([0-9A-Fa-f]{4})"));
    for (const auto &row : *rows) {
        const QString name = wmiStr(row, "Name").trimmed();
        if (name.isEmpty())
            continue;
        std::optional<int> devId;
        if (const auto m = devRe.match(wmiStr(row, "VideoProcessor").trimmed()); m.hasMatch()) {
            bool ok = false;
            const int v = m.captured(1).toInt(&ok, 16);
            if (ok)
                devId = v;
        }
        if (!devId) {
            if (const auto m = pnpRe.match(wmiStr(row, "PNPDeviceID")); m.hasMatch())
                devId = m.captured(1).toInt(nullptr, 16);
        }
        if (devId)
            result.insert(name.toLower(), *devId);
    }
#endif
    return result;
}

// ---------------------------------------------------------------------------
// CPU / memory / OS

QString cpuName()
{
#if defined(Q_OS_LINUX)
    QFile f(QStringLiteral("/proc/cpuinfo"));
    if (f.open(QIODevice::ReadOnly)) {
        for (const QString &line : QString::fromUtf8(f.readAll()).split(QLatin1Char('\n')))
            if (line.startsWith(QLatin1String("model name")))
                return line.section(QLatin1Char(':'), 1).trimmed();
    }
#elif defined(Q_OS_MACOS)
    char buf[256] = {};
    size_t len = sizeof(buf);
    if (sysctlbyname("machdep.cpu.brand_string", buf, &len, nullptr, 0) == 0 && buf[0])
        return QString::fromUtf8(buf).trimmed();
#elif defined(Q_OS_WIN)
    const QString env = qEnvironmentVariable("AUTOTUNER_CPU_NAME");
    if (!env.isEmpty())
        return env;
    // Same source WMI's Win32_Processor.Name reads, without a PowerShell start.
    wchar_t buf[256];
    DWORD size = sizeof(buf);
    if (RegGetValueW(HKEY_LOCAL_MACHINE, L"HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0", L"ProcessorNameString",
                     RRF_RT_REG_SZ, nullptr, buf, &size) == ERROR_SUCCESS)
        return QString::fromWCharArray(buf).trimmed();
#endif
    const QString arch = QSysInfo::currentCpuArchitecture();
    return arch.isEmpty() ? QStringLiteral("Unknown CPU") : arch;
}

std::optional<MemoryStatus> memoryStatus()
{
#if defined(Q_OS_WIN)
    MEMORYSTATUSEX m;
    m.dwLength = sizeof(m);
    if (!GlobalMemoryStatusEx(&m))
        return std::nullopt;
    return MemoryStatus{qint64(m.ullTotalPhys), qint64(m.ullAvailPhys)};
#elif defined(Q_OS_LINUX)
    QFile f(QStringLiteral("/proc/meminfo"));
    if (!f.open(QIODevice::ReadOnly))
        return std::nullopt;
    qint64 total = -1, avail = -1;
    for (const QString &line : QString::fromUtf8(f.readAll()).split(QLatin1Char('\n'))) {
        const QStringList p = line.simplified().split(QLatin1Char(' '));
        if (p.size() < 2)
            continue;
        if (p[0] == QLatin1String("MemTotal:"))
            total = p[1].toLongLong() * 1024;
        else if (p[0] == QLatin1String("MemAvailable:"))
            avail = p[1].toLongLong() * 1024;
    }
    if (total < 0 || avail < 0)
        return std::nullopt;
    return MemoryStatus{total, avail};
#elif defined(Q_OS_MACOS)
    int64_t total = 0;
    size_t len = sizeof(total);
    if (sysctlbyname("hw.memsize", &total, &len, nullptr, 0) != 0)
        return std::nullopt;
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count) != KERN_SUCCESS)
        return std::nullopt;
    vm_size_t page = 0;
    host_page_size(mach_host_self(), &page);
    // psutil: available = inactive + free
    return MemoryStatus{qint64(total), qint64((vm.inactive_count + vm.free_count) * page)};
#else
    return std::nullopt;
#endif
}

int physicalCoreCount()
{
#if defined(Q_OS_WIN)
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len == 0)
        return 1;
    std::vector<char> buf(len);
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore,
                                          reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()), &len))
        return 1;
    int cores = 0;
    for (DWORD off = 0; off < len;) {
        auto *info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data() + off);
        if (info->Relationship == RelationProcessorCore)
            ++cores;
        off += info->Size;
    }
    return std::max(1, cores);
#elif defined(Q_OS_LINUX)
    // psutil: unique core_cpus_list / thread_siblings_list values.
    std::set<QString> unique;
    const QDir cpuDir(QStringLiteral("/sys/devices/system/cpu"));
    for (const QString &cpu : cpuDir.entryList({QStringLiteral("cpu[0-9]*")}, QDir::Dirs)) {
        for (const char *file : {"topology/core_cpus_list", "topology/thread_siblings_list"}) {
            QFile f(cpuDir.filePath(cpu) + QLatin1Char('/') + QLatin1String(file));
            if (f.open(QIODevice::ReadOnly)) {
                unique.insert(QString::fromUtf8(f.readAll()).trimmed());
                break;
            }
        }
    }
    return unique.empty() ? 1 : int(unique.size());
#elif defined(Q_OS_MACOS)
    int n = 0;
    size_t len = sizeof(n);
    return sysctlbyname("hw.physicalcpu", &n, &len, nullptr, 0) == 0 && n > 0 ? n : 1;
#else
    return 1;
#endif
}

int logicalCoreCount()
{
    return std::max(1, QThread::idealThreadCount());
}

QString osName()
{
#if defined(Q_OS_WIN)
    return QStringLiteral("Windows ") + QSysInfo::productVersion();
#elif defined(Q_OS_MACOS)
    return QStringLiteral("Darwin ") + QSysInfo::kernelVersion();
#elif defined(Q_OS_LINUX)
    return QStringLiteral("Linux ") + QSysInfo::kernelVersion();
#else
    return QSysInfo::kernelType() + QLatin1Char(' ') + QSysInfo::kernelVersion();
#endif
}

HostProbes nativeHostProbes()
{
    HostProbes p;
    p.nvidia = detectNvidia;
    p.amdRocm = detectAmdRocm;
    p.apple = []() -> QList<GpuInfo> {
#ifdef Q_OS_MACOS
        const QString machine = QSysInfo::currentCpuArchitecture().toLower();
        if (machine != QLatin1String("arm64") && machine != QLatin1String("aarch64"))
            return {};
        int64_t memB = 0;
        size_t len = sizeof(memB);
        if (sysctlbyname("hw.memsize", &memB, &len, nullptr, 0) != 0)
            return {};
        const auto vm = memoryStatus();
        const long long memMb = memB / (1024 * 1024);
        GpuInfo g;
        g.name = QStringLiteral("Apple Silicon");
        const QString brand = cpuName();
        if (!brand.isEmpty())
            g.name = QStringLiteral("Apple Silicon (%1)").arg(brand);
        g.vendor = QStringLiteral("apple");
        g.totalVramMb = memMb;
        g.freeVramMb = std::max<long long>(0, std::min<long long>(memMb, vm ? vm->availableBytes / (1024 * 1024) : 0));
        g.unifiedMemory = true;
        g.isIntegrated = true;
        return {g};
#else
        return {};
#endif
    };
#ifdef Q_OS_WIN
    p.windowsGpus = detectWindowsGpus;
#endif
#ifdef Q_OS_LINUX
    p.linuxDrmGpus = detectLinuxDrm;
    p.linuxOtherGpus = detectLinuxOther;
#endif
    p.pciDeviceIds = pciDeviceIds;
    p.resolveLlamaBinary = [](const QString &explicitPath) {
        // TODO(stage app_settings): the configured fork path is consulted by
        // Python first; until app_settings is ported only PATH is searched.
        if (!explicitPath.isEmpty())
            return explicitPath;
        return llama::resolveBinary(QStringLiteral("llama-server"));
    };
    p.llamaDevices = [](const QString &bin) { return llama::probeDevices(bin); };
    p.memory = memoryStatus;
    p.cpuName = cpuName;
    p.coresPhysical = physicalCoreCount;
    p.coresLogical = logicalCoreCount;
    p.osName = osName;
    p.vulkanSummary = [] {
        auto out = runTool(QStringLiteral("vulkaninfo"), {QStringLiteral("--summary")}, 12000);
        return out ? parseVulkanSummary(*out) : QList<VulkanDevice>{};
    };
    p.vulkanOrder = [] {
        if (const auto out = runTool(QStringLiteral("vulkaninfo"), {QStringLiteral("--json")}, 10000))
            if (auto names = parseVulkanJsonOrder(*out))
                return *names;
        const auto out = runTool(QStringLiteral("vulkaninfo"), {}, 12000);
        return out ? parseVulkanTextOrder(*out) : QStringList{};
    };
    return p;
}

SystemInfo detectSystem(const QString &llamaBinary)
{
    static QMutex mutex;
    QMutexLocker lock(&mutex);
    return detectSystemWith(nativeHostProbes(), llamaBinary);
}

QList<GpuInfo> sampleGpuMemory(const QList<GpuInfo> &known, QString *source)
{
    if (known.isEmpty())
        return {};
    auto hasVendor = [&known](QLatin1String vendor) {
        return std::any_of(known.begin(), known.end(),
                           [vendor](const GpuInfo &g) { return g.vendor.toLower() == vendor; });
    };
    QStringList tools;
    QList<GpuInfo> fresh;
    if (hasVendor(QLatin1String("nvidia"))) {
        const auto found = detectNvidia();
        if (!found.isEmpty())
            tools << (QStandardPaths::findExecutable(QStringLiteral("nvidia-smi")).isEmpty() ? QStringLiteral("NVML")
                                                                                            : QStringLiteral("nvidia-smi"));
        fresh += found;
    }
    if (hasVendor(QLatin1String("amd"))) {
        const auto found = detectAmdRocm();
        if (!found.isEmpty())
            tools << QStringLiteral("rocm-smi");
        fresh += found;
    }
    QList<bool> used(fresh.size(), false);
    QList<GpuInfo> out;
#ifdef Q_OS_WIN
    std::optional<QHash<QString, double>> wmi;
#endif
#ifdef Q_OS_LINUX
    std::optional<QList<GpuInfo>> drm;
#endif
    for (const GpuInfo &g : known) {
        GpuInfo now = g;
        bool ok = false;
        // The same name twice (two identical cards) consumes the readings in order.
        for (qsizetype i = 0; i < fresh.size() && !ok; ++i)
            if (!used[i] && fresh[i].name.compare(g.name, Qt::CaseInsensitive) == 0 && fresh[i].totalVramMb > 0) {
                used[i] = ok = true;
                now.totalVramMb = fresh[i].totalVramMb;
                now.freeVramMb = fresh[i].freeVramMb;
            }
        if (!ok && g.unifiedMemory) {
            if (const auto vm = memoryStatus()) {
                now.freeVramMb = std::min<long long>(g.totalVramMb, vm->availableBytes / (1024 * 1024));
                ok = true;
                tools << QStringLiteral("system memory");
            }
        }
#ifdef Q_OS_WIN
        if (!ok) {
            if (!wmi)
                wmi = windowsWmiUsedMap();
            const auto it = wmi->constFind(g.name.toLower());
            if (it != wmi->cend() && g.totalVramMb > 0) {
                now.freeVramMb = std::max<long long>(0, g.totalVramMb - (long long)*it);
                ok = true;
                tools << QStringLiteral("WMI");
            }
        }
#endif
#ifdef Q_OS_LINUX
        if (!ok) {
            if (!drm)
                drm = detectLinuxDrm({});
            for (const GpuInfo &d : *drm)
                if (d.name.compare(g.name, Qt::CaseInsensitive) == 0 && d.totalVramMb > 0) {
                    now.freeVramMb = d.freeVramMb;
                    ok = true;
                    tools << QStringLiteral("sysfs");
                    break;
                }
        }
#endif
        if (!ok)
            return {};
        out << now;
    }
    tools.removeDuplicates();
    if (source)
        *source = tools.join(QStringLiteral(", "));
    return out;
}

QString gpuDriverVersion()
{
    if (QStandardPaths::findExecutable(QStringLiteral("nvidia-smi")).isEmpty())
        return {};
    const auto out = runTool(QStringLiteral("nvidia-smi"), {QStringLiteral("--query-gpu=driver_version"),
                                                             QStringLiteral("--format=csv,noheader")});
    return out ? out->split(QLatin1Char('\n')).value(0).trimmed() : QString();
}

QList<int> cpuCoreClasses()
{
    std::map<int, int, std::greater<int>> classes; // higher = faster
#if defined(Q_OS_WIN)
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len == 0)
        return {};
    std::vector<char> buf(len);
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore,
                                          reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()), &len))
        return {};
    for (DWORD off = 0; off < len;) {
        auto *info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data() + off);
        if (info->Relationship == RelationProcessorCore)
            for (WORD g = 0; g < info->Processor.GroupCount; ++g)
                classes[info->Processor.EfficiencyClass] += int(std::popcount(quint64(info->Processor.GroupMask[g].Mask)));
        off += info->Size;
    }
#elif defined(Q_OS_LINUX)
    std::map<long long, int, std::greater<long long>> byClock;
    const QDir cpuDir(QStringLiteral("/sys/devices/system/cpu"));
    for (const QString &cpu : cpuDir.entryList({QStringLiteral("cpu[0-9]*")}, QDir::Dirs)) {
        auto value = readIntFile(cpuDir.filePath(cpu) + QStringLiteral("/cpu_capacity"));
        if (!value)
            value = readIntFile(cpuDir.filePath(cpu) + QStringLiteral("/cpufreq/cpuinfo_max_freq"));
        if (value)
            ++byClock[*value];
    }
    long long top = 0; // boost bins of one class differ by a few percent only
    int cls = 0;
    for (const auto &[clock, count] : byClock) {
        if (top == 0 || double(clock) < double(top) * 0.85) {
            top = clock;
            --cls;
        }
        classes[cls] += count;
    }
#elif defined(Q_OS_MACOS)
    for (int level = 0; level < 4; ++level) {
        int n = 0;
        size_t size = sizeof(n);
        const QByteArray key = "hw.perflevel" + QByteArray::number(level) + ".logicalcpu";
        if (sysctlbyname(key.constData(), &n, &size, nullptr, 0) != 0 || n <= 0)
            break;
        classes[-level] = n;
    }
#endif
    QList<int> out;
    for (const auto &[cls, count] : classes)
        out << count;
    return out;
}

int usableLogicalCores()
{
#ifdef Q_OS_WIN
    DWORD_PTR process = 0, system = 0;
    // A zero mask means processes spanning several groups: no restriction known.
    if (GetProcessAffinityMask(GetCurrentProcess(), &process, &system) && process != 0 && process != system)
        return int(std::popcount(quint64(process)));
#endif
    return logicalCoreCount(); // Qt honours sched_getaffinity on Linux
}

QString setProcessPriority(qint64 pid, const QString &priority)
{
#ifdef Q_OS_WIN
    if (pid <= 0)
        return {};
    DWORD cls = 0;
    if (priority == QLatin1String("normal"))
        cls = NORMAL_PRIORITY_CLASS;
    else if (priority == QLatin1String("above_normal"))
        cls = ABOVE_NORMAL_PRIORITY_CLASS;
    else if (priority == QLatin1String("high"))
        cls = HIGH_PRIORITY_CLASS;
    HANDLE h = OpenProcess(PROCESS_SET_INFORMATION | PROCESS_QUERY_LIMITED_INFORMATION, FALSE, DWORD(pid));
    if (h == nullptr)
        h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, DWORD(pid));
    if (h == nullptr)
        return {};
    if (cls != 0)
        SetPriorityClass(h, cls);
    const DWORD now = GetPriorityClass(h);
    CloseHandle(h);
    switch (now) {
    case NORMAL_PRIORITY_CLASS: return QStringLiteral("normal");
    case ABOVE_NORMAL_PRIORITY_CLASS: return QStringLiteral("above_normal");
    case HIGH_PRIORITY_CLASS: return QStringLiteral("high");
    case BELOW_NORMAL_PRIORITY_CLASS: return QStringLiteral("below_normal");
    case IDLE_PRIORITY_CLASS: return QStringLiteral("idle");
    default: return {};
    }
#else
    Q_UNUSED(pid);
    Q_UNUSED(priority);
    return {};
#endif
}

namespace {

bool networkFileSystem(const QString &fsType)
{
    static const QSet<QString> remote{
        QStringLiteral("nfs"),        QStringLiteral("nfs4"),        QStringLiteral("cifs"),
        QStringLiteral("smb3"),       QStringLiteral("smbfs"),       QStringLiteral("smb2"),
        QStringLiteral("sshfs"),      QStringLiteral("fuse.sshfs"),  QStringLiteral("9p"),
        QStringLiteral("afs"),        QStringLiteral("afpfs"),       QStringLiteral("ceph"),
        QStringLiteral("glusterfs"),  QStringLiteral("fuse.glusterfs"), QStringLiteral("davfs"),
        QStringLiteral("fuse.davfs2"), QStringLiteral("webdav"),     QStringLiteral("lustre"),
        QStringLiteral("gpfs"),       QStringLiteral("beegfs"),      QStringLiteral("fuse.rclone"),
        QStringLiteral("fuse.s3fs"),  QStringLiteral("virtiofs"),    QStringLiteral("vboxsf"),
        QStringLiteral("drvfs")};
    return remote.contains(fsType.trimmed().toLower());
}

#if defined(Q_OS_WIN)
StorageTraits windowsStorageTraits(const QString &nativePath, QString *mountPoint)
{
    StorageTraits t;
    if (nativePath.startsWith(QLatin1String("\\\\")) && !nativePath.startsWith(QLatin1String("\\\\?\\"))) {
        t.remote = true; // UNC share
        return t;
    }
    const std::wstring wpath = nativePath.toStdWString();
    wchar_t volumePath[MAX_PATH + 1] = {};
    if (!GetVolumePathNameW(wpath.c_str(), volumePath, MAX_PATH))
        return t;
    *mountPoint = QString::fromWCharArray(volumePath);
    const UINT driveType = GetDriveTypeW(volumePath);
    if (driveType == DRIVE_REMOTE) {
        t.remote = true;
        return t;
    }
    if (driveType == DRIVE_REMOVABLE || driveType == DRIVE_CDROM)
        t.removable = true;
    wchar_t volumeName[MAX_PATH + 1] = {};
    if (!GetVolumeNameForVolumeMountPointW(volumePath, volumeName, MAX_PATH))
        return t;
    std::wstring device(volumeName);
    if (!device.empty() && device.back() == L'\\')
        device.pop_back(); // \\?\Volume{...} opens the volume, with the slash it opens its root directory
    // Access 0: property queries need no read rights and no elevation.
    HANDLE h = CreateFileW(device.c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
    if (h == INVALID_HANDLE_VALUE)
        return t;
    STORAGE_PROPERTY_QUERY query{};
    query.PropertyId = StorageDeviceProperty;
    query.QueryType = PropertyStandardQuery;
    alignas(8) BYTE buffer[1024] = {};
    DWORD returned = 0;
    if (DeviceIoControl(h, IOCTL_STORAGE_QUERY_PROPERTY, &query, sizeof(query), buffer, sizeof(buffer), &returned, nullptr)
        && returned >= offsetof(STORAGE_DEVICE_DESCRIPTOR, BusType) + sizeof(STORAGE_BUS_TYPE)) {
        const auto *desc = reinterpret_cast<const STORAGE_DEVICE_DESCRIPTOR *>(buffer);
        if (desc->BusType == BusTypeNvme)
            t.nvme = true;
        if (desc->BusType == BusTypeUsb || desc->BusType == BusTypeSd || desc->BusType == BusTypeMmc
            || desc->RemovableMedia)
            t.removable = true;
    }
    query.PropertyId = StorageDeviceSeekPenaltyProperty;
    DEVICE_SEEK_PENALTY_DESCRIPTOR seek{};
    returned = 0;
    if (DeviceIoControl(h, IOCTL_STORAGE_QUERY_PROPERTY, &query, sizeof(query), &seek, sizeof(seek), &returned, nullptr)
        && returned >= sizeof(seek))
        t.rotational = seek.IncursSeekPenalty != FALSE;
    CloseHandle(h);
    return t;
}
#elif defined(Q_OS_LINUX)
QString readSysfs(const QString &path)
{
    QFile f(path);
    if (!f.open(QIODevice::ReadOnly))
        return {};
    return QString::fromUtf8(f.readAll()).trimmed();
}

// /sys/devices/.../block/<disk>[/<partition>] for the filesystem's st_dev;
// device-mapper / md volumes follow their first backing device.
QString linuxBlockDeviceDir(const QString &path)
{
    struct stat st {};
    if (::stat(QFile::encodeName(path).constData(), &st) != 0)
        return {};
    QString dir = QFileInfo(QStringLiteral("/sys/dev/block/%1:%2").arg(major(st.st_dev)).arg(minor(st.st_dev)))
                      .canonicalFilePath();
    for (int depth = 0; depth < 4 && !dir.isEmpty(); ++depth) {
        if (QFileInfo::exists(dir + QStringLiteral("/partition")))
            dir = QFileInfo(dir).absolutePath();
        const QStringList slaves = QDir(dir + QStringLiteral("/slaves")).entryList(QDir::Dirs | QDir::NoDotAndDotDot);
        if (slaves.isEmpty())
            return dir;
        dir = QFileInfo(QStringLiteral("/sys/class/block/%1").arg(slaves.first())).canonicalFilePath();
    }
    return dir;
}
#endif

} // namespace

StorageInfo probeStorageForPath(const QString &path)
{
    const QFileInfo info(path);
    const QString absolute = info.absoluteFilePath();
    QStorageInfo volume(info.exists() ? absolute : info.absolutePath());
    QString mountPoint = volume.isValid() ? volume.rootPath() : QString();
    const quint64 total = volume.isValid() && volume.bytesTotal() > 0 ? quint64(volume.bytesTotal()) : 0;
    const quint64 freeBytes = volume.isValid() && volume.bytesAvailable() > 0 ? quint64(volume.bytesAvailable()) : 0;
    StorageTraits traits;
    try {
        if (volume.isValid() && networkFileSystem(QString::fromUtf8(volume.fileSystemType())))
            traits.remote = true;
#if defined(Q_OS_WIN)
        if (!traits.remote) {
            QString winMount;
            traits = windowsStorageTraits(QDir::toNativeSeparators(absolute), &winMount);
            if (!winMount.isEmpty())
                mountPoint = winMount;
        }
#elif defined(Q_OS_LINUX)
        if (!traits.remote) {
            const QString dir = linuxBlockDeviceDir(info.exists() ? absolute : info.absolutePath());
            if (!dir.isEmpty()) {
                const QString rot = readSysfs(dir + QStringLiteral("/queue/rotational"));
                if (rot == QLatin1String("0") || rot == QLatin1String("1"))
                    traits.rotational = rot == QLatin1String("1");
                traits.nvme = QFileInfo(dir).fileName().startsWith(QLatin1String("nvme"));
                traits.removable = readSysfs(dir + QStringLiteral("/removable")) == QLatin1String("1")
                                   || dir.contains(QLatin1String("/usb"));
            }
        }
#endif
    } catch (...) {
        traits = StorageTraits{};
    }
    return classifyStorage(absolute, mountPoint, traits, total, freeBytes);
}

} // namespace autotuner::hardware
