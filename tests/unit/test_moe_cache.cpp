// MoE expert caches (--moe-cache-mib / --moe-cache-host-mib) and runtime-aware
// KV cache types (Q2_1 / Q2_0M): capability detection, storage eligibility,
// RAM/VRAM safety, the joint Auto/Manual/Off plan, command generation and
// filtering, launch-time revalidation and profile compatibility.

#include "hardware/HardwareTypes.h"
#include "llama/LlamaRuntime.h"
#include "tuning/CommandBuilder.h"
#include "tuning/CommandFlags.h"
#include "tuning/KvCacheTypes.h"
#include "tuning/KvMath.h"
#include "tuning/MoeDiskCache.h"
#include "tuning/TunedConfig.h"

#include <cmath>
#include <QTest>

using namespace autotuner;
using namespace autotuner::tuning;

namespace {

const QString kHelpBoth = QStringLiteral(
    "-m,    --model FNAME                    model path\n"
    "-ctk,  --cache-type-k TYPE              KV cache data type for K\n"
    "                                        allowed values: f32, f16, bf16, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1, q2_1\n"
    "                                        (default: f16)\n"
    "-ctv,  --cache-type-v TYPE              KV cache data type for V\n"
    "                                        allowed values: f32, f16, bf16, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1\n"
    "                                        (default: f16)\n"
    "-ctkd, --cache-type-k-draft TYPE        KV cache data type for K for the draft model\n"
    "                                        allowed values: f32, f16, q2_0m\n"
    "-ncmoe, --n-cpu-moe N                   keep the MoE weights of the first N layers in the CPU\n"
    "--moe-cache-mib N                       cache size in MiB (default: 0, disabled)\n"
    "--moe-cache-host-mib N                  RAM cache size in MiB for recently used routed MoE experts\n");

hardware::SystemInfo system64(double freeRam = 56.0, long long freeVramMb = 16 * 1024)
{
    hardware::SystemInfo s;
    s.totalRamGb = 64.0;
    s.freeRamGb = freeRam;
    hardware::GpuInfo g;
    g.name = QStringLiteral("rtx 5060 ti");
    g.vendor = QStringLiteral("nvidia");
    g.totalVramMb = 16 * 1024;
    g.freeVramMb = freeVramMb;
    g.runtimeBackend = QStringLiteral("CUDA");
    s.gpus << g;
    return s;
}

// Large MoE with half the experts on the CPU: 9 GiB VRAM plan, 40 GiB of
// host-resident experts (RAM pressure on 56 GiB free with the 6.4 GiB reserve).
TunedConfig moeConfig()
{
    TunedConfig c;
    c.isMoe = true;
    c.ngl = 999;
    c.nCpuMoe = 30;
    c.fullOffload = false;
    c.cacheK = QStringLiteral("q8_0");
    c.cacheV = QStringLiteral("q8_0");
    c.estimatedModelVramGb = 7.0;
    c.kvVramGb = 1.0;
    c.computeVramGb = 0.6;
    c.runtimeVramOverheadGb = 0.4;
    c.estimatedModelRamGb = 40.0;
    c.runtimeRamOverheadGb = 0.4;
    c.computeRamGb = 0.6;
    c.promptCacheRamGb = 2.0;
    return c;
}

hardware::StorageInfo storage(const QString &type)
{
    hardware::StorageTraits t;
    if (type == QLatin1String("network"))
        t.remote = true;
    else if (type == QLatin1String("removable"))
        t.removable = true;
    else if (type == QLatin1String("hdd"))
        t.rotational = true;
    else if (type == QLatin1String("ssd"))
        t.rotational = false;
    else if (type == QLatin1String("nvme")) {
        t.nvme = true;
        t.rotational = false;
    }
    return hardware::classifyStorage(QStringLiteral("M:/models/m.gguf"), QStringLiteral("M:/"), t);
}

llama::MoeCacheCapabilities bothCaps()
{
    return llama::moeCacheCapabilitiesFromFlags(llama::parseHelpFlags(kHelpBoth));
}

llama::MoeCacheCapabilities deviceOnlyCaps()
{
    return llama::moeCacheCapabilitiesFromFlags({QStringLiteral("--moe-cache-mib")});
}

MoeCacheEnvironment fakeEnv(const QSet<QString> &flags, const QString &storageType, std::optional<double> freeRam = {})
{
    MoeCacheEnvironment env;
    env.supportedFlags = [flags](const QString &) { return std::optional<QSet<QString>>(flags); };
    env.storage = [storageType](const QString &) { return storage(storageType); };
    env.freeRamGb = [freeRam]() { return freeRam; };
    return env;
}

gguf::ModelEntry fakeModel()
{
    gguf::ModelEntry m;
    m.path = QStringLiteral("M:/models/moe.gguf");
    m.name = QStringLiteral("moe");
    return m;
}

profiles::ModelProfile fakeProfile()
{
    profiles::ModelProfile p;
    return p;
}

RuntimeProbe noProbe()
{
    RuntimeProbe p;
    p.buildNumber = [](const QString &) { return std::optional<int>(); };
    p.versionOutput = [](const QString &) { return QString(); };
    p.hasMarkers = [](const QString &, const QStringList &) { return false; };
    p.readMetadata = [](const QString &) { return Json::object(); };
    p.supportedFlags = [](const QString &) { return std::optional<QSet<QString>>(); };
    return p;
}

QStringList command(const TunedConfig &cfg)
{
    TunedConfig c = cfg;
    c.sampling = Json{{"temperature", 0.7}, {"top_k", 40}, {"top_p", 0.9}, {"min_p", 0.05}, {"repeat_penalty", 1.0}};
    return buildCommand(fakeModel(), c, fakeProfile(), {}, noProbe());
}

} // namespace

class MoeCacheTest : public QObject {
    Q_OBJECT
private slots:
    // ---- 34.1 capability detection
    void capabilities()
    {
        const auto both = bothCaps();
        QVERIFY(both.deviceCache && both.hostCache);
        QCOMPARE(both.hostCacheFlag, QStringLiteral("--moe-cache-host-mib"));
        const auto device = deviceOnlyCaps();
        QVERIFY(device.deviceCache && !device.hostCache);
        const auto none = llama::moeCacheCapabilitiesFromFlags({QStringLiteral("-m"), QStringLiteral("--n-cpu-moe")});
        QVERIFY(!none.deviceCache && !none.hostCache);
    }

    // ---- 34.2 the filter removes the whole pair
    void filterRemovesPair()
    {
        QVERIFY(argFlagsWithValues().contains(QStringLiteral("--moe-cache-host-mib")));
        const QStringList cmd{QStringLiteral("llama-server"), QStringLiteral("--moe-cache-mib"), QStringLiteral("4096"),
                              QStringLiteral("--moe-cache-host-mib"), QStringLiteral("2048"), QStringLiteral("-c"),
                              QStringLiteral("32768")};
        const QSet<QString> flags{QStringLiteral("-m"), QStringLiteral("--moe-cache-mib"), QStringLiteral("-c")};
        const auto [filtered, removed] = filterCommandForSupportedFlags(cmd, flags);
        QCOMPARE(filtered, (QStringList{QStringLiteral("llama-server"), QStringLiteral("--moe-cache-mib"),
                                        QStringLiteral("4096"), QStringLiteral("-c"), QStringLiteral("32768")}));
        QCOMPARE(removed, QStringList{QStringLiteral("--moe-cache-host-mib 2048")});
        // Without --moe-cache-mib both cache flags go.
        const auto [bare, removed2] = filterCommandForSupportedFlags(cmd, {QStringLiteral("-m"), QStringLiteral("-c")});
        QCOMPARE(bare, (QStringList{QStringLiteral("llama-server"), QStringLiteral("-c"), QStringLiteral("32768")}));
        QCOMPARE(removed2.size(), qsizetype(2));
    }

    // ---- storage classification and eligibility (34.4 / 34.5)
    void storageClassification()
    {
        QCOMPARE(storage(QStringLiteral("nvme")).type, QStringLiteral("nvme"));
        QVERIFY(storage(QStringLiteral("nvme")).solidState);
        QCOMPARE(storage(QStringLiteral("ssd")).type, QStringLiteral("ssd"));
        QCOMPARE(storage(QStringLiteral("hdd")).type, QStringLiteral("hdd"));
        QVERIFY(storage(QStringLiteral("hdd")).rotational);
        QCOMPARE(storage(QStringLiteral("network")).type, QStringLiteral("network"));
        QVERIFY(!storage(QStringLiteral("network")).local);
        QCOMPARE(storage(QStringLiteral("unknown")).type, QStringLiteral("unknown"));
        QVERIFY(storageEligibleForDiskMoe(storage(QStringLiteral("nvme"))));
        QVERIFY(storageEligibleForDiskMoe(storage(QStringLiteral("ssd"))));
        QVERIFY(storageEligibleForDiskMoe(storage(QStringLiteral("unknown")))); // local, allowed cautiously
        QVERIFY(!storageEligibleForDiskMoe(storage(QStringLiteral("hdd"))));
        QVERIFY(!storageEligibleForDiskMoe(storage(QStringLiteral("network"))));
        QVERIFY(!storageEligibleForDiskMoe(storage(QStringLiteral("removable"))));
        const Json j = storage(QStringLiteral("nvme")).toJson();
        QCOMPARE(j["type"].get<std::string>(), std::string("nvme"));
        QVERIFY(!j.contains("serial"));
    }

    // ---- RAM safety (14.x / 15)
    void ramSafety()
    {
        const auto sys = system64();
        QCOMPARE(moeHostReserveGb(sys), 6.4);
        const TunedConfig c = moeConfig();
        // 56 - 6.4 - 3.0 runtime = 46.6 GiB available -> capped at 16 GiB (25 % of 64).
        QCOMPARE(calculateMoeHostCacheMib(sys, c), 16384LL);
        QCOMPARE(calculateMoeHostCacheMib(sys, c) % kMoeCacheAlignMib, 0LL);
        // Tight: 10 - 6.4 - 3.0 = 0.6 GiB -> 512 MiB (minimum) ; 9.9 -> nothing.
        QCOMPARE(calculateMoeHostCacheMib(system64(10.0), c), 512LL);
        QCOMPARE(calculateMoeHostCacheMib(system64(9.6), c), 0LL);
        QVERIFY(memoryPressureJustifiesDiskMoe(sys, c));
        TunedConfig small = c;
        small.estimatedModelRamGb = 8.0;
        QVERIFY(!memoryPressureJustifiesDiskMoe(sys, small));
    }

    // ---- 34.6 NVMe + memory pressure: both tiers
    void nvmePressureEnablesHost()
    {
        const auto plan = calculateMoeCachePlan(MoeCacheMode::Auto, system64(), moeConfig(),
                                                storage(QStringLiteral("nvme")), bothCaps());
        QVERIFY(plan.enabled);
        // 16 - 9 used - 1.6 reserve = 5.4 GiB -> 5376 MiB.
        QCOMPARE(plan.deviceCacheMib, 5376LL);
        QVERIFY(plan.diskBacked);
        QCOMPARE(plan.hostCacheMib, 16384LL);
        QCOMPARE(plan.storageType, QStringLiteral("nvme"));
        QVERIFY(plan.log.join('\n').contains(QStringLiteral("[MoE Cache] Host cache selected: 16384 MiB")));
    }

    // ---- 34.3 dense, 34.4 HDD, 34.5 network, 34.7 RAM, fits normally
    void hostDisabledCases()
    {
        TunedConfig dense = moeConfig();
        dense.isMoe = false;
        auto plan = calculateMoeCachePlan(MoeCacheMode::Auto, system64(), dense, storage(QStringLiteral("nvme")), bothCaps());
        QVERIFY(!plan.enabled && plan.hostCacheMib == 0 && plan.deviceCacheMib == 0);
        QCOMPARE(plan.reason, QStringLiteral("Dense model"));

        for (const QString &type : {QStringLiteral("hdd"), QStringLiteral("network"), QStringLiteral("removable")}) {
            plan = calculateMoeCachePlan(MoeCacheMode::Auto, system64(), moeConfig(), storage(type), bothCaps());
            QVERIFY2(!plan.diskBacked && plan.hostCacheMib == 0, qPrintable(type));
            QVERIFY(plan.deviceCacheMib > 0); // the device tier stays
            QVERIFY(plan.reason.startsWith(QStringLiteral("Model storage is not suitable")));
        }

        plan = calculateMoeCachePlan(MoeCacheMode::Auto, system64(9.6), moeConfig(), storage(QStringLiteral("nvme")),
                                     bothCaps());
        QCOMPARE(plan.hostCacheMib, 0LL);
        QCOMPARE(plan.reason, QStringLiteral("Insufficient safe RAM for host MoE cache"));

        TunedConfig fits = moeConfig();
        fits.estimatedModelRamGb = 8.0;
        plan = calculateMoeCachePlan(MoeCacheMode::Auto, system64(), fits, storage(QStringLiteral("nvme")), bothCaps());
        QCOMPARE(plan.hostCacheMib, 0LL);
        QCOMPARE(plan.reason, QStringLiteral("Model fits without disk-backed MoE"));

        TunedConfig resident = moeConfig();
        resident.nCpuMoe.reset();
        resident.fullOffload = true;
        plan = calculateMoeCachePlan(MoeCacheMode::Auto, system64(), resident, storage(QStringLiteral("nvme")), bothCaps());
        QVERIFY(!plan.enabled);
        QCOMPARE(plan.reason, QStringLiteral("All experts are GPU-resident; no MoE cache needed"));
    }

    // ---- 91: host unsupported keeps the device tier; unsupported binary keeps nothing
    void capabilityFallbacks()
    {
        auto plan = calculateMoeCachePlan(MoeCacheMode::Auto, system64(), moeConfig(), storage(QStringLiteral("nvme")),
                                          deviceOnlyCaps());
        QVERIFY(plan.deviceCacheMib > 0);
        QCOMPARE(plan.hostCacheMib, 0LL);
        plan = calculateMoeCachePlan(MoeCacheMode::Auto, system64(), moeConfig(), storage(QStringLiteral("nvme")), {});
        QVERIFY(!plan.enabled);
    }

    // ---- 91: Manual and Off
    void manualAndOff()
    {
        TunedConfig c = moeConfig();
        c.moeCacheMode = QStringLiteral("manual");
        c.requestedMoeDeviceCacheMib = 4096;
        c.requestedMoeHostCacheMib = 4096;
        auto plan = calculateMoeCachePlan(MoeCacheMode::Manual, system64(), c, storage(QStringLiteral("ssd")), bothCaps());
        QCOMPARE(plan.deviceCacheMib, 4096LL);
        QCOMPARE(plan.hostCacheMib, 4096LL);
        QVERIFY(plan.adjustments.isEmpty());

        // Unsafe VRAM / RAM requests are reduced, not refused.
        c.requestedMoeDeviceCacheMib = 12288;
        c.requestedMoeHostCacheMib = 65536;
        plan = calculateMoeCachePlan(MoeCacheMode::Manual, system64(20.0), c, storage(QStringLiteral("ssd")), bothCaps());
        QCOMPARE(plan.deviceCacheMib, 5376LL);
        // 20 - 6.4 - 3.0 = 10.6 GiB -> 10752 MiB (no automatic 16 GiB / 25 % cap for explicit values)
        QCOMPARE(plan.hostCacheMib, 10752LL);
        QCOMPARE(plan.adjustments.size(), qsizetype(2));
        QVERIFY(plan.adjustments[1].contains(QStringLiteral("reduced from 65536 MiB to 10752 MiB")));

        // Manual host with an automatic device tier; Manual still refuses HDD.
        c.requestedMoeDeviceCacheMib.reset();
        c.requestedMoeHostCacheMib = 2048;
        plan = calculateMoeCachePlan(MoeCacheMode::Manual, system64(), c, storage(QStringLiteral("hdd")), bothCaps());
        QVERIFY(plan.deviceCacheMib > 0);
        QCOMPARE(plan.hostCacheMib, 0LL);

        c.moeCacheMode = QStringLiteral("off");
        plan = calculateMoeCachePlan(MoeCacheMode::Off, system64(), c, storage(QStringLiteral("nvme")), bothCaps());
        QVERIFY(!plan.enabled && plan.deviceCacheMib == 0 && plan.hostCacheMib == 0);
    }

    // ---- 20 / 88: command generation (only supported, never orphaned)
    void commandGeneration()
    {
        TunedConfig c = moeConfig();
        QVERIFY(!command(c).contains(QStringLiteral("--moe-cache-mib"))); // default: nothing
        applyMoeCachePlan(c, calculateMoeCachePlan(MoeCacheMode::Auto, system64(), c, storage(QStringLiteral("nvme")),
                                                   bothCaps()));
        const QStringList cmd = command(c);
        const qsizetype d = cmd.indexOf(QStringLiteral("--moe-cache-mib"));
        const qsizetype h = cmd.indexOf(QStringLiteral("--moe-cache-host-mib"));
        QVERIFY(d > 0 && h > d);
        QCOMPARE(cmd[d + 1], QStringLiteral("5376"));
        QCOMPARE(cmd[h + 1], QStringLiteral("16384"));
        QVERIFY(cmd.contains(QStringLiteral("--n-cpu-moe"))); // existing placement untouched
        QVERIFY(!cmd.contains(QStringLiteral("--no-mmap")));

        TunedConfig off = c;
        off.moeCacheMode = QStringLiteral("off");
        QVERIFY(!command(off).contains(QStringLiteral("--moe-cache-mib")));
        TunedConfig hostOnly = c;
        hostOnly.moeDeviceCacheMib = 0; // llama.cpp requires the device tier for the host tier
        QVERIFY(!command(hostOnly).contains(QStringLiteral("--moe-cache-host-mib")));
    }

    // ---- 23 / 34.8: launch-time revalidation
    // 5.7.3: PR #33698 Direct I/O note for an mmap'd device cache under RAM pressure.
    void directIoNote()
    {
        TunedConfig c = moeConfig();
        c.moeDeviceCacheMib = 4096;
        c.moeHostCacheMib = 0;
        c.estimatedModelRamGb = 40.0;
        c.mappedModelRamGb = 0.0;
        c.mlock = false;
        c.noMmap = false;
        c.loadMode = QStringLiteral("auto");
        const auto note = moeDirectIoNote(c, 16.0, 13022);
        QVERIFY(note.has_value());
        QVERIFY(note->startsWith(QLatin1String("[MoE Cache] b13022+ (PR #33698)")));
        QVERIFY(!moeDirectIoNote(c, 16.0, 13021));     // older build
        QVERIFY(!moeDirectIoNote(c, 16.0, std::nullopt)); // unknown build
        QVERIFY(!moeDirectIoNote(c, 40.0, 13030));     // 40 GiB is not > 1.2 x 40 GiB free
        TunedConfig noDevice = c;
        noDevice.moeDeviceCacheMib = 0;
        QVERIFY(!moeDirectIoNote(noDevice, 16.0, 13030));
        TunedConfig host = c;
        host.moeHostCacheMib = 2048;
        QVERIFY(!moeDirectIoNote(host, 16.0, 13030));
        TunedConfig pinned = c;
        pinned.loadMode = QStringLiteral("none");
        QVERIFY(!moeDirectIoNote(pinned, 16.0, 13030));
    }

    // 5.7.5: PR #33612 note - b13042+ pins mmap'd host experts on Windows CUDA with -lm auto.
    void hostPinNote()
    {
        TunedConfig c = moeConfig();
        c.moeDeviceCacheMib = 4096;
        c.noMmap = false;
        c.mlock = false;
        c.loadMode = QStringLiteral("auto");
        c.ngl = 999;
        hardware::SystemInfo sys;
        sys.osName = QStringLiteral("Windows");
        sys.totalRamGb = 64.0;
        hardware::GpuInfo gpu;
        gpu.runtimeBackend = QStringLiteral("CUDA");
        sys.gpus << gpu;
        const auto note = moeHostPinNote(c, sys, 13042);
        QVERIFY(note.has_value());
        QVERIFY(note->startsWith(QLatin1String("[MoE Cache] b13042+ (PR #33612)")));
        QVERIFY(note->contains(QLatin1String("up to ~28.0 GiB"))); // 64 / 2 - 4
        QVERIFY(!moeHostPinNote(c, sys, 13041));
        QVERIFY(!moeHostPinNote(c, sys, std::nullopt));
        hardware::SystemInfo linuxSys = sys;
        linuxSys.osName = QStringLiteral("Linux");
        QVERIFY(!moeHostPinNote(c, linuxSys, 13044));
        hardware::SystemInfo vulkan = sys;
        vulkan.gpus[0].runtimeBackend = QStringLiteral("vulkan");
        QVERIFY(!moeHostPinNote(c, vulkan, 13044));
        TunedConfig noDevice = c;
        noDevice.moeDeviceCacheMib = 0;
        QVERIFY(!moeHostPinNote(noDevice, sys, 13044));
        TunedConfig mmapMode = c;
        mmapMode.loadMode = QStringLiteral("mmap");
        QVERIFY(!moeHostPinNote(mmapMode, sys, 13044));
        TunedConfig cpuOnly = c;
        cpuOnly.ngl = 0;
        QVERIFY(!moeHostPinNote(cpuOnly, sys, 13044));
    }

    // 5.7.5 resident PLE table: only with enough free RAM, b12977+, not on HIP, load mode auto.
    void residentPle()
    {
        TunedConfig base = moeConfig();
        base.pleResidentEligible = true;
        base.mappedModelRamGb = 10.7;
        base.mappedModelResidentGb = 0.5;
        base.estimatedModelRamGb = 9.0;
        base.estimatedModelVramGb = 10.1;
        base.moeDeviceCacheMib = 7168;
        base.moeHostCacheMib = 0;
        base.diskMoeCacheEnabled = false;
        base.promptCacheRamGb = 8.0;
        base.runtimeRamOverheadGb = 5.7;
        base.visionRamGb = 0.0;
        base.kvRamGb = 0.0;
        base.recurrentStateRamGb = 0.0;
        base.unifiedMemory = false;
        base.mlock = false;
        base.noMmap = false;
        base.adaptiveMemory = false;
        base.loadMode = QStringLiteral("auto");
        hardware::SystemInfo sys;
        sys.osName = QStringLiteral("Windows");
        sys.totalRamGb = 64.0;
        sys.freeRamGb = 53.0;
        hardware::GpuInfo gpu;
        gpu.runtimeBackend = QStringLiteral("cuda");
        sys.gpus << gpu;

        TunedConfig c = base;
        const auto note = planResidentPle(c, sys, 13011);
        QVERIFY(note.has_value());
        QVERIFY(note->startsWith(QLatin1String("[PLE] Per-layer embedding table (10.7 GiB)")));
        QVERIFY(c.pleResidentInRam);
        QCOMPARE(c.loadMode, QStringLiteral("none"));
        QVERIFY(c.noMmap);
        QCOMPARE(c.mappedModelRamGb, 0.0);
        QCOMPARE(c.mappedModelResidentGb, 0.0);
        QVERIFY(std::abs(c.estimatedModelRamGb - 19.7) < 1e-9);
        QVERIFY(!planResidentPle(c, sys, 13011)); // idempotent
        QVERIFY(c.pleResidentInRam);

        auto rejected = [&](auto change, int build = 13011, double freeGb = 53.0) {
            TunedConfig x = base;
            hardware::SystemInfo s = sys;
            s.freeRamGb = freeGb;
            change(x, s);
            const QString modeBefore = x.loadMode;
            const bool none = !planResidentPle(x, s, build).has_value();
            return none && !x.pleResidentInRam && x.loadMode == modeBefore && x.mappedModelRamGb == 10.7;
        };
        auto nothing = [](TunedConfig &, hardware::SystemInfo &) {};
        QVERIFY(rejected(nothing, 12976));                      // older build
        QVERIFY(rejected(nothing, 13011, 48.0));                // 9+10.1+10.7+8+5.7+6.4 = 49.9 > 48 - 2
        QVERIFY(!rejected(nothing, 13011, 52.0));               // fits with the 2 GiB cushion
        QVERIFY(rejected([](TunedConfig &x, hardware::SystemInfo &) { x.pleResidentEligible = false; }));
        QVERIFY(rejected([](TunedConfig &x, hardware::SystemInfo &) { x.loadMode = QStringLiteral("mmap"); }));
        QVERIFY(rejected([](TunedConfig &x, hardware::SystemInfo &) { x.unifiedMemory = true; }));
        QVERIFY(rejected([](TunedConfig &x, hardware::SystemInfo &) { x.moeHostCacheMib = 4096; }));
        QVERIFY(rejected([](TunedConfig &, hardware::SystemInfo &s) { s.gpus[0].runtimeBackend = QStringLiteral("HIP"); }));
        TunedConfig unknown = base;
        QVERIFY(!planResidentPle(unknown, sys, std::nullopt));  // unknown build
    }

    void launchRevalidation()
    {
        const QSet<QString> both = llama::parseHelpFlags(kHelpBoth);
        TunedConfig c = moeConfig();
        QStringList lines = resolveMoeCacheForLaunch(c, system64(), QStringLiteral("m.gguf"), QStringLiteral("llama-server"),
                                                     fakeEnv(both, QStringLiteral("nvme")));
        QCOMPARE(c.moeHostCacheMib, 16384LL);
        QVERIFY(c.diskMoeCacheEnabled);

        // Saved profile, older binary without the host flag: omitted with a warning, launch continues.
        TunedConfig saved = TunedConfig::fromJson(c.toJson());
        QCOMPARE(saved.moeHostCacheMib, 16384LL);
        lines = resolveMoeCacheForLaunch(saved, system64(), QStringLiteral("m.gguf"), QStringLiteral("old"),
                                         fakeEnv({QStringLiteral("--moe-cache-mib")}, QStringLiteral("nvme")));
        QCOMPARE(saved.moeHostCacheMib, 0LL);
        QVERIFY(saved.moeDeviceCacheMib > 0);
        QVERIFY(lines.join('\n').contains(QStringLiteral("will be omitted")));

        // Model moved to an HDD.
        saved = TunedConfig::fromJson(c.toJson());
        lines = resolveMoeCacheForLaunch(saved, system64(), QStringLiteral("m.gguf"), QStringLiteral("llama-server"),
                                         fakeEnv(both, QStringLiteral("hdd")));
        QCOMPARE(saved.moeHostCacheMib, 0LL);
        QVERIFY(lines.join('\n').contains(QStringLiteral("eligible local solid-state storage")));

        // Free RAM dropped since tuning: re-read and reduced.
        saved = TunedConfig::fromJson(c.toJson());
        lines = resolveMoeCacheForLaunch(saved, system64(), QStringLiteral("m.gguf"), QStringLiteral("llama-server"),
                                         fakeEnv(both, QStringLiteral("nvme"), 12.0));
        QCOMPARE(saved.moeHostCacheMib, 2560LL); // 12 - 6.4 - 3.0 = 2.6 GiB
        QVERIFY(lines.join('\n').contains(QStringLiteral("reduced or disabled")));

        // Binary without any MoE cache flag: no flags at all.
        saved = TunedConfig::fromJson(c.toJson());
        resolveMoeCacheForLaunch(saved, system64(), QStringLiteral("m.gguf"), QStringLiteral("stock"),
                                 fakeEnv({QStringLiteral("-m")}, QStringLiteral("nvme")));
        QVERIFY(!command(saved).contains(QStringLiteral("--moe-cache-mib")));
    }

    // ---- 31: old profiles load; defaults are not serialized (Python parity)
    void profileCompatibility()
    {
        const TunedConfig plain;
        const Json j = plain.toJson();
        QVERIFY(!j.contains("moe_cache_mode") && !j.contains("moe_host_cache_mib"));
        const TunedConfig old = TunedConfig::fromJson(Json{{"ctx", 4096}, {"is_moe", true}});
        QCOMPARE(old.moeCacheMode, QStringLiteral("auto"));
        QVERIFY(!old.requestedMoeHostCacheMib && old.moeHostCacheMib == 0 && !old.diskMoeCacheEnabled);
        TunedConfig manual;
        manual.moeCacheMode = QStringLiteral("manual");
        manual.requestedMoeDeviceCacheMib = 8192;
        const TunedConfig back = TunedConfig::fromJson(manual.toJson());
        QCOMPARE(back.moeCacheMode, QStringLiteral("manual"));
        QCOMPARE(back.requestedMoeDeviceCacheMib.value_or(0), 8192LL);
        QVERIFY(!back.requestedMoeHostCacheMib);
    }

    // ---- 66: Q2_1 / Q2_0M KV cache
    void kvCapabilities()
    {
        const auto caps = llama::parseKvCacheCapabilities(kHelpBoth);
        QVERIFY(caps.known);
        QVERIFY(caps.supportsKey(QStringLiteral("q2_1")));
        QVERIFY(!caps.supportsValue(QStringLiteral("q2_1"))); // separate K/V sets
        QVERIFY(!caps.supportsKey(QStringLiteral("q2_0m")));   // the -draft flag's list is not mixed in
        QVERIFY(!llama::parseKvCacheCapabilities(QStringLiteral("-m, --model FNAME\n")).known);
    }

    void kvSelectorAndBackends()
    {
        const QStringList base{QStringLiteral("q8_0"), QStringLiteral("q4_0"), QStringLiteral("f16")};
        llama::KvCacheCapabilities caps;
        caps.known = true;
        caps.keyTypes = {QStringLiteral("f16"), QStringLiteral("q8_0"), QStringLiteral("q4_0"), QStringLiteral("q2_1")};
        caps.valueTypes = caps.keyTypes;
        // Always selectable, on every backend and without a probe; first in the list.
        const QStringList expected = QStringList{QStringLiteral("q2_0"), QStringLiteral("q2_1")} + base;
        QCOMPARE(availableKvTypes(base, caps, {QStringLiteral("Vulkan")}, true), expected);
        QCOMPARE(availableKvTypes(base, caps, {QStringLiteral("CUDA")}, false), expected);
        QCOMPARE(availableKvTypes(base, {}, {}, true), expected);
        QCOMPARE(availableKvTypes(expected, {}, {}, true), expected); // no duplicate
        // A fork that lists only the draft spelling gets that one.
        llama::KvCacheCapabilities draft;
        draft.known = true;
        draft.keyTypes = draft.valueTypes = {QStringLiteral("f16"), QStringLiteral("q2_0m")};
        QCOMPARE(availableKvTypes(base, draft, {}, true).at(1), QStringLiteral("q2_0m"));
    }

    void kvLaunchFallback()
    {
        TunedConfig c = moeConfig();
        c.cacheK = QStringLiteral("q2_1");
        c.cacheV = QStringLiteral("q2_0m");
        c.kvVramGb = 1.0;
        llama::KvCacheCapabilities caps;
        caps.known = true;
        caps.keyTypes = {QStringLiteral("f16"), QStringLiteral("q8_0"), QStringLiteral("q4_0"), QStringLiteral("q2_1")};
        caps.valueTypes = caps.keyTypes;
        // K is listed: kept on CUDA with a warning; V (q2_0m) is not listed: fallback.
        QStringList notes = resolveKvCacheTypesForLaunch(c, caps, {QStringLiteral("CUDA")});
        QCOMPARE(c.cacheK, QStringLiteral("q2_1"));
        QCOMPARE(c.cacheV, QStringLiteral("q4_0"));
        QCOMPARE(notes.size(), qsizetype(2));
        QVERIFY(notes[0].contains(QStringLiteral("Q2_0M KV cache (V) not supported by the selected llama.cpp build; fallback to Q4_0")));
        QVERIFY(c.memoryAdjustments.contains(notes[0]));
        QVERIFY(notes[1].contains(QStringLiteral("CPU and Vulkan only")));
        QVERIFY(!c.memoryAdjustments.contains(notes[1])); // a warning, not an adjustment
        QVERIFY(c.kvVramGb > 1.0); // estimate follows the larger V type

        // A build that does not list q2_1 at all: both fall back.
        TunedConfig old = moeConfig();
        old.cacheK = old.cacheV = QStringLiteral("q2_1");
        llama::KvCacheCapabilities stock;
        stock.known = true;
        stock.keyTypes = stock.valueTypes = {QStringLiteral("f16"), QStringLiteral("q8_0"), QStringLiteral("q4_0")};
        QCOMPARE(resolveKvCacheTypesForLaunch(old, stock, {QStringLiteral("CUDA")}).size(), qsizetype(2));
        QCOMPARE(old.cacheK, QStringLiteral("q4_0"));

        // Listed on Vulkan: kept silently. Unprobed build: kept (llama.cpp decides).
        TunedConfig v = moeConfig();
        v.cacheK = v.cacheV = QStringLiteral("q2_1");
        QVERIFY(resolveKvCacheTypesForLaunch(v, caps, {QStringLiteral("Vulkan")}).isEmpty());
        TunedConfig u = moeConfig();
        u.cacheK = QStringLiteral("q2_1");
        QVERIFY(resolveKvCacheTypesForLaunch(u, {}, {}).isEmpty());
        QCOMPARE(u.cacheK, QStringLiteral("q2_1"));
        TunedConfig n = moeConfig();
        QVERIFY(resolveKvCacheTypesForLaunch(n, {}, {QStringLiteral("CUDA")}).isEmpty());
        QCOMPARE(n.cacheK, QStringLiteral("q8_0"));
    }

    void kvMemoryOrder()
    {
        QVERIFY(kvQuantFactor(QStringLiteral("q2_0")) < kvQuantFactor(QStringLiteral("q2_1")));
        QVERIFY(kvQuantFactor(QStringLiteral("q2_0")) >= 2.25 / 16.0);
        QVERIFY(isExperimentalKvType(QStringLiteral("Q2_0")));
        QVERIFY(kvQuantFactor(QStringLiteral("q2_1")) < kvQuantFactor(QStringLiteral("q4_0")));
        QVERIFY(kvQuantFactor(QStringLiteral("q4_0")) < kvQuantFactor(QStringLiteral("q8_0")));
        QVERIFY(kvQuantFactor(QStringLiteral("q8_0")) < kvQuantFactor(QStringLiteral("f16")));
        QCOMPARE(kvQuantFactor(QStringLiteral("q2_0m")), kvQuantFactor(QStringLiteral("q2_1")));
        // 20-byte blocks of 64 elements = 2.5 bpw, never below the raw density.
        QVERIFY(kvQuantFactor(QStringLiteral("q2_1")) >= 2.5 / 16.0);
    }

    // qwen4exp: GPU-resident expert layers move to the host so the device MoE
    // cache gets their VRAM (measured faster than a static layer split).
    void qwen4expConsolidation()
    {
        const QSet<QString> withCache{QStringLiteral("--n-cpu-moe"), QStringLiteral("--moe-cache-mib")};
        gguf::ModelEntry m;
        m.path = QStringLiteral("Qwen4-35B-A3B-IQ4_XS.gguf");
        m.metadata = Json::object();
        m.metadata["general.architecture"] = "qwen4exp";
        m.metadata["qwen4exp.block_count"] = 41;
        Json spans = Json::array();
        for (int i = 0; i < 41; ++i)
            spans.push_back(512LL * 1024 * 1024); // 0.5 GiB of experts per layer
        m.metadata["__moe_expert_bytes_by_layer__"] = spans;

        // Planner result: 26 layers of experts on the host, 15 on the GPU.
        TunedConfig base = moeConfig();
        base.nCpuMoe = 26;
        base.estimatedModelVramGb = 2.5 + 15 * 0.5;
        base.estimatedModelRamGb = 26 * 0.5;
        base.kvVramGb = 1.8;
        base.runtimeVramOverheadGb = 2.3;
        base.computeVramGb = 0.0;
        const auto sys = system64(56.0, 15 * 1024);

        TunedConfig c = base;
        QStringList lines = consolidateExpertsForDeviceCache(c, sys, m, QStringLiteral("llama-server"), withCache);
        QCOMPARE(lines.size(), 1);
        QVERIFY(lines[0].contains(QStringLiteral("all 41 expert layers")));
        QCOMPARE(c.nCpuMoe, std::optional<long long>(41));
        QCOMPARE(c.estimatedModelVramGb, 2.5);
        QCOMPARE(c.estimatedModelRamGb, 41 * 0.5);
        // The freed VRAM ends up in the device cache.
        QVERIFY(calculateMoeDeviceCacheMib(sys, c) >= 6 * 1024);

        // Not without device-cache support, a pinned n-cpu-moe, a non-Auto
        // cache mode or another architecture.
        c = base;
        QVERIFY(consolidateExpertsForDeviceCache(c, sys, m, QString(), QSet<QString>{QStringLiteral("--n-cpu-moe")})
                    .isEmpty());
        QCOMPARE(c.nCpuMoe, std::optional<long long>(26));
        c = base;
        c.nCpuMoeForced = true;
        QVERIFY(consolidateExpertsForDeviceCache(c, sys, m, QString(), withCache).isEmpty());
        c = base;
        c.moeCacheMode = QStringLiteral("manual"); // manual without a device request
        QVERIFY(consolidateExpertsForDeviceCache(c, sys, m, QString(), withCache).isEmpty());
        c = base;
        c.moeCacheMode = QStringLiteral("off");
        QVERIFY(consolidateExpertsForDeviceCache(c, sys, m, QString(), withCache).isEmpty());
        // A manual device cache request that does not fit next to the GPU
        // experts moves them to the host instead of being dropped.
        c = base;
        c.moeCacheMode = QStringLiteral("manual");
        c.requestedMoeDeviceCacheMib = 6144;
        QVERIFY(safeMoeDeviceBudgetMib(sys, c) < 6144);
        lines = consolidateExpertsForDeviceCache(c, sys, m, QString(), withCache);
        QCOMPARE(lines.size(), 1);
        QVERIFY(lines[0].contains(QStringLiteral("manual request: 6144 MiB")));
        QCOMPARE(c.nCpuMoe, std::optional<long long>(41));
        QVERIFY(safeMoeDeviceBudgetMib(sys, c) >= 6144);
        // ... but not when the request already fits.
        c = base;
        c.moeCacheMode = QStringLiteral("manual");
        c.requestedMoeDeviceCacheMib = 512;
        const auto roomy = system64(56.0, 24 * 1024);
        QVERIFY(safeMoeDeviceBudgetMib(roomy, c) >= 512);
        QVERIFY(consolidateExpertsForDeviceCache(c, roomy, m, QString(), withCache).isEmpty());
        QCOMPARE(c.nCpuMoe, std::optional<long long>(26));
        c = base;
        c.moeCacheMode = QStringLiteral("manual");
        c.requestedMoeDeviceCacheMib = 6144;
        c.nCpuMoeForced = true;
        // The manual cache request also wins over a pinned n-cpu-moe (both
        // cannot fit; the pin is usually an auto value saved into a profile).
        lines = consolidateExpertsForDeviceCache(c, sys, m, QString(), withCache);
        QCOMPARE(lines.size(), 1);
        QVERIFY(lines[0].contains(QStringLiteral("overrides the pinned n-cpu-moe")));
        QCOMPARE(c.nCpuMoe, std::optional<long long>(41));
        // A profile that already sets all 41 layers on the host: the planner
        // estimates (computed for 26) are synced, so the cache fits.
        c = base;
        c.estimateNCpuMoe = 26;
        c.nCpuMoe = 41;
        c.nCpuMoeForced = true;
        c.moeCacheMode = QStringLiteral("manual");
        c.requestedMoeDeviceCacheMib = 6144;
        QVERIFY(consolidateExpertsForDeviceCache(c, sys, m, QString(), withCache).isEmpty());
        QCOMPARE(c.estimatedModelVramGb, 2.5);
        QCOMPARE(c.estimatedModelRamGb, 41 * 0.5);
        QCOMPARE(c.estimateNCpuMoe, 41LL);
        QVERIFY(safeMoeDeviceBudgetMib(sys, c) >= 6144);
        // Unknown estimate basis (-1): left alone.
        c = base;
        c.nCpuMoe = 41;
        QVERIFY(!syncExpertEstimates(c, m));
        QCOMPARE(c.estimatedModelVramGb, base.estimatedModelVramGb);
        gguf::ModelEntry other = m;
        other.metadata["general.architecture"] = "qwen35moe";
        other.metadata["qwen35moe.block_count"] = 41;
        other.metadata.erase("qwen4exp.block_count");
        c = base;
        QVERIFY(consolidateExpertsForDeviceCache(c, sys, other, QString(), withCache).isEmpty());
        // Not when the freed VRAM cannot become cache (e.g. VRAM already full).
        c = base;
        QVERIFY(consolidateExpertsForDeviceCache(c, system64(56.0, 9 * 1024), m, QString(), withCache).isEmpty());
        QCOMPARE(c.nCpuMoe, std::optional<long long>(26));
    }
};

QTEST_GUILESS_MAIN(MoeCacheTest)
#include "test_moe_cache.moc"
