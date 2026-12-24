// MoE expert caches (--moe-cache-mib / --moe-cache-host-mib) and runtime-aware
// KV cache types (Q2_1 / Q2_0M): capability detection, storage eligibility,
// RAM/VRAM safety, the joint Auto/Manual/Off plan, command generation and
// filtering, launch-time revalidation and profile compatibility.

#include "hardware/HardwareTypes.h"
#include "llama/LlamaRuntime.h"
#include "tuning/CommandBuilder.h"
#include "tuning/ComputeConfig.h"
#include "tuning/ExpertValues.h"
#include "tuning/CommandFlags.h"
#include "tuning/KvCacheTypes.h"
#include "tuning/KvMath.h"
#include "tuning/MoeDiskCache.h"
#include "tuning/TunedConfig.h"

#include <cmath>
#include <functional>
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

// DeepSeek-V4.1-Flash UD-IQ2_XXS (280 GiB, 126 GiB of it read lazily) on 48 GB RAM and two RDNA4
// cards, as in upstream's tests/test_llama_b13435.py.
ComputeArgs streamingArgs(const QString &backend)
{
    constexpr double kGiBytes = 1024.0 * 1024.0 * 1024.0;
    ComputeArgs a;
    a.model.path = QStringLiteral("M:/models/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS.gguf");
    a.model.name = QStringLiteral("DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS");
    a.model.sizeBytes = qint64(279.84 * kGiBytes);
    a.model.mmproj = QStringLiteral("M:/models/mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf");
    a.mmprojSizeGbOverride = 1028.0 / kGiBytes;
    a.visionTokenBudgetOverride = 0;
    Json ratios = Json::array();
    for (int i = 0; i < 43; ++i)
        ratios.push_back(i < 2 || i >= 40 ? 0 : i < 20 ? 2 : 1);
    a.model.metadata = {{"general.architecture", "deepseek41"},
                        {"deepseek41.block_count", 40},
                        {"deepseek41.context_length", 1048576},
                        {"deepseek41.embedding_length", 5120},
                        {"deepseek41.attention.head_count", 64},
                        {"deepseek41.attention.head_count_kv", 1},
                        {"deepseek41.attention.key_length", 512},
                        {"deepseek41.attention.value_length", 512},
                        {"deepseek41.attention.sliding_window", 128},
                        {"deepseek41.attention.kv_source_layers", {2, 8, 14, 20}},
                        {"deepseek41.attention.compress_ratios", ratios},
                        {"deepseek41.attention.indexer.key_length", 128},
                        {"deepseek41.attention.indexer.top_k", 512},
                        {"deepseek41.expert_count", 384},
                        {"deepseek41.expert_used_count", 6},
                        {"deepseek41.expert_feed_forward_length", 2304},
                        {"__read_lazy_tensor_bytes__", qint64(125.889 * kGiBytes)}};
    a.profile.maxContext = 1048576;
    a.profile.recommendedKvQuant = QStringLiteral("q8_0");
    a.profile.performanceTarget = QStringLiteral("throughput");
    a.system.osName = QStringLiteral("Windows");
    a.system.cpuCoresPhysical = a.system.cpuCoresLogical = 24;
    a.system.totalRamGb = 47.4;
    a.system.freeRamGb = 30.0;
    const bool vulkan = backend == QLatin1String("Vulkan");
    auto gpu = [&](int index, const QString &name, long long total, long long free) {
        hardware::GpuInfo g;
        g.index = index;
        g.name = name;
        g.vendor = QStringLiteral("amd");
        g.totalVramMb = total;
        g.freeVramMb = free;
        g.hipIndex = index;
        g.runtimeBackend = backend;
        g.runtimeDevice = backend + QString::number(index);
        a.system.gpus << g;
    };
    const QString big = QStringLiteral("AMD Radeon AI PRO R9700"), small = QStringLiteral("AMD Radeon RX 9070 XT");
    if (vulkan) {
        gpu(0, small, 16304, 15400);
        gpu(1, big, 32624, 31700);
    } else {
        gpu(0, big, 32624, 32400);
        gpu(1, small, 16304, 16100);
    }
    a.isWindowsOverride = true;
    a.isAdminOverride = false;
    a.memlockLimitGbOverride = std::optional<double>();
    MoeStreamingRuntime rt;
    rt.deviceCache = true;
    rt.buildNumber = 13435;
    rt.storage = storage(QStringLiteral("nvme"));
    a.moeRuntime = rt;
    return a;
}

} // namespace

class MoeCacheTest : public QObject {
    Q_OBJECT
private slots:
    // ---- 5.8.8 (upstream 5.8.4): NemoChonk keeps one recurrent state per slot on b13518+
    // (PR #35206). Numbers: upstream tests/test_llama_b13525.py, np=4, draft_max=3.
    void nemochonkReplayFromB13518()
    {
        Json kv = Json::array();
        for (int i = 0; i < 41; ++i)
            kv.push_back((i == 3 || i == 7 || i == 12 || i == 17 || i == 22 || i == 27 || i == 32 || i == 36 || i == 40) ? 1 : 0);
        const Json md = {{"general.architecture", "nemochonk"},
                         {"nemochonk.block_count", 41},
                         {"nemochonk.context_length", 1048576},
                         {"nemochonk.embedding_length", 3072},
                         {"nemochonk.attention.head_count", 16},
                         {"nemochonk.attention.head_count_kv", kv},
                         {"nemochonk.attention.key_length", 256},
                         {"nemochonk.attention.value_length", 256},
                         {"nemochonk.attention.indexer.head_count", 4},
                         {"nemochonk.attention.indexer.key_length", 128},
                         {"nemochonk.attention.indexer.top_k", 2048},
                         {"nemochonk.nextn_predict_layers", 1},
                         {"nemochonk.expert_count", 512},
                         {"nemochonk.expert_used_count", 10},
                         {"nemochonk.ssm.conv_kernel", 4},
                         {"nemochonk.ssm.group_count", 24},
                         {"nemochonk.ssm.state_size", 128},
                         {"nemochonk.ssm.inner_size", 1536},
                         {"__mtp_scan__", "found"}};
        QVERIFY(std::abs(recurrentStateGbFromMetadata(md, 4, 3, true) * 1024.0 - 216.75) < 0.1);
        QVERIFY(std::abs(recurrentStateGbFromMetadata(md, 4, 3, false) * 1024.0 - 867.0) < 0.2);

        const QString nemo = QStringLiteral("nemochonk");
        QVERIFY(!recurrentStateReplay(nemo, std::nullopt));
        QVERIFY(!recurrentStateReplay(nemo, 13517));
        QVERIFY(recurrentStateReplay(nemo, 13518));
        QVERIFY(recurrentStateReplay(QStringLiteral("qwen35moe"), 12977));
        QVERIFY(!recurrentStateReplay(QStringLiteral("qwen35moe"), 12976));
        QVERIFY(!recurrentStateReplay(QStringLiteral("llama"), 99999));

        ComputeArgs a;
        a.model.path = QStringLiteral("M:/models/NemoChonk-Nano-95B-A7B-Preview-UD-IQ3_XXS.gguf");
        a.model.name = QStringLiteral("NemoChonk-Nano-95B-A7B-Preview-UD-IQ3_XXS");
        a.model.sizeBytes = qint64(38.0 * 1024 * 1024 * 1024);
        a.model.metadata = md;
        a.profile.maxContext = 1048576;
        a.system = system64(200.0, 48 * 1024);
        a.system.totalRamGb = 256.0;
        a.system.gpus[0].totalVramMb = 48 * 1024;
        a.userCtx = 16384;
        a.forceNParallel = 4;
        a.forceDraftNMax = 3;
        a.isWindowsOverride = true;
        a.isAdminOverride = false;
        a.memlockLimitGbOverride = std::optional<double>();
        auto recurrentMib = [&](std::optional<int> build) {
            ComputeArgs b = a;
            b.runtimeBuild = build;
            const TunedConfig c = computeConfig(b);
            return (c.recurrentStateVramGb + c.recurrentStateRamGb) * 1024.0;
        };
        const double none = recurrentMib(std::nullopt), old = recurrentMib(13517), now = recurrentMib(13518),
                     latest = recurrentMib(13581);
        QVERIFY2(std::abs(old - 867.0) < 0.5, qPrintable(QString::number(old)));
        QVERIFY2(std::abs(now - 216.75) < 0.5, qPrintable(QString::number(now)));
        QCOMPARE(none, old);
        QCOMPARE(latest, now);
    }

    // 5.8.9 (upstream test_v587_context_cap_and_snapshots.py): Auto stops at the validated window of the
    // profile, a manual context still reaches the native limit.
    void validatedAutoContext()
    {
        Json kv = Json::array(), ffn = Json::array();
        for (int i = 0; i < 52; ++i) {
            kv.push_back(i == 5 || i == 12 || i == 19 || i == 26 || i == 33 || i == 42 ? 2 : 0);
            ffn.push_back(i % 2 ? 1856 : 0);
        }
        ComputeArgs a;
        a.model.path = QStringLiteral("M:/models/edama-petit-0.1-31b-a3b-Q8_0.gguf");
        a.model.name = QStringLiteral("edama-petit-0.1-31b-a3b-Q8_0");
        a.model.sizeBytes = 33'204'663'744LL;
        a.model.metadata = {{"general.architecture", "nemotron_h_moe"},
                            {"nemotron_h_moe.block_count", 52},
                            {"nemotron_h_moe.context_length", 262144},
                            {"nemotron_h_moe.embedding_length", 2688},
                            {"nemotron_h_moe.feed_forward_length", ffn},
                            {"nemotron_h_moe.attention.head_count", 32},
                            {"nemotron_h_moe.attention.head_count_kv", kv},
                            {"nemotron_h_moe.attention.key_length", 128},
                            {"nemotron_h_moe.attention.value_length", 128},
                            {"nemotron_h_moe.expert_count", 128},
                            {"nemotron_h_moe.expert_used_count", 6},
                            {"nemotron_h_moe.ssm.conv_kernel", 4},
                            {"nemotron_h_moe.ssm.state_size", 128},
                            {"nemotron_h_moe.ssm.group_count", 8},
                            {"nemotron_h_moe.ssm.inner_size", 4096}};
        a.profile.maxContext = 65536;
        a.profile.capAutoContext = true;
        a.system = system64(56.0, 47 * 1024);
        a.system.gpus[0].totalVramMb = 48 * 1024;
        a.isWindowsOverride = true;
        a.isAdminOverride = false;
        a.memlockLimitGbOverride = std::optional<double>();
        const TunedConfig automatic = computeConfig(a);
        QCOMPARE(automatic.ctx, 65536LL);
        QCOMPARE(automatic.batch, 1024LL);
        QCOMPARE(automatic.ubatch, 1024LL);
        for (long long ctx : {131072LL, 262144LL}) {
            ComputeArgs manual = a;
            manual.userCtx = ctx;
            QCOMPARE(computeConfig(manual).ctx, ctx);
        }
        a.profile.capAutoContext = false;
        QCOMPARE(computeConfig(a).ctx, 262144LL);
    }

    // 5.8.9 (upstream test_llama_b13604.py): no prompt cache for encoders, one batch size for Kev.
    void decisionAndEmbeddingModels()
    {
        ComputeArgs a;
        a.model.path = QStringLiteral("M:/models/Kev-4B-Q4_K_M.gguf");
        a.model.name = QStringLiteral("Kev-4B-Q4_K_M");
        a.model.sizeBytes = qint64(2.8 * 1024 * 1024 * 1024);
        a.model.metadata = {{"general.architecture", "qwen35"},
                            {"qwen35.block_count", 32},
                            {"qwen35.context_length", 262144},
                            {"qwen35.decision.type", "kev"}};
        a.system = system64();
        a.isWindowsOverride = true;
        a.isAdminOverride = false;
        a.memlockLimitGbOverride = std::optional<double>();
        const TunedConfig kev = computeConfig(a);
        QCOMPARE(kev.promptCacheRamMib, 0LL);
        QCOMPARE(kev.batch, 2048LL);
        QCOMPARE(kev.ubatch, 2048LL);
        a.model.metadata.erase("qwen35.decision.type");
        const TunedConfig plain = computeConfig(a);
        QVERIFY(plain.promptCacheRamMib != 0);
        a.model.metadata["qwen35.attention.causal"] = false;
        QCOMPARE(computeConfig(a).promptCacheRamMib, 0LL);
    }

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
        // 5.8.2: --moe-cache-fit (b13435) needs the device cache.
        const QString fit = QStringLiteral("--moe-cache-fit");
        QVERIFY(!device.cacheFit);
        QVERIFY(llama::moeCacheCapabilitiesFromFlags({QStringLiteral("--moe-cache-mib"), fit}).cacheFit);
        QVERIFY(!llama::moeCacheCapabilitiesFromFlags({QStringLiteral("-m"), fit}).cacheFit);
    }

    // ---- 5.8.2: Direct-I/O streaming plan. Numbers: upstream v5.8.2 compute_config for the same
    // model, profile and dual-RDNA4 system.
    void streamingPlan_data()
    {
        QTest::addColumn<QString>("backend");
        QTest::addColumn<long long>("userCtx");
        QTest::addColumn<long long>("ctx");
        QTest::addColumn<long long>("batch");
        QTest::addColumn<long long>("ubatch");
        QTest::addColumn<long long>("cacheMib");
        QTest::addColumn<double>("kvGb");
        const QString hip = QStringLiteral("ROCm"), vk = QStringLiteral("Vulkan");
        QTest::newRow("hip-auto") << hip << 0LL << 131072LL << 4096LL << 4096LL << 20736LL << 0.3008;
        QTest::newRow("hip-262k") << hip << 262144LL << 262144LL << 4096LL << 2048LL << 20736LL << 0.6016;
        QTest::newRow("hip-524k") << hip << 524288LL << 524288LL << 4096LL << 1024LL << 20224LL << 1.2031;
        QTest::newRow("hip-1m") << hip << 1048576LL << 1048576LL << 4096LL << 512LL << 18944LL << 2.4062;
        QTest::newRow("vulkan-auto") << vk << 0LL << 131072LL << 2048LL << 2048LL << 16896LL << 0.3008;
        QTest::newRow("vulkan-262k") << vk << 262144LL << 262144LL << 2048LL << 1024LL << 16896LL << 0.6016;
        QTest::newRow("vulkan-1m") << vk << 1048576LL << 1048576LL << 2048LL << 512LL << 16896LL << 2.4062;
    }

    void streamingPlan()
    {
        QFETCH(QString, backend);
        QFETCH(long long, userCtx);
        ComputeArgs a = streamingArgs(backend);
        if (userCtx > 0)
            a.userCtx = userCtx;
        const TunedConfig c = computeConfig(a);
        QTEST(c.ctx, "ctx");
        QTEST(c.batch, "batch");
        QTEST(c.ubatch, "ubatch");
        QTEST(c.moeStreamingCacheMib, "cacheMib");
        QTEST(c.moeDeviceCacheMib, "cacheMib");
        QCOMPARE(c.cacheK, QStringLiteral("q8_0"));
        QCOMPARE(c.nCpuMoe, std::optional<long long>(40));
        QCOMPARE(c.ngl, 999LL);
        const bool vulkan = backend == QLatin1String("Vulkan");
        QCOMPARE(c.tensorSplit.value_or(QString()),
                 vulkan ? QStringLiteral("13.000,27.000") : QStringLiteral("27.000,13.000"));
        QFETCH(double, kvGb);
        QVERIFY2(std::fabs(c.estimatedKvGb - kvGb) < 1e-4, qPrintable(QString::number(c.estimatedKvGb)));
        QVERIFY(std::fabs(c.estimatedModelVramGb - 8.4673) < 1e-4);
        QVERIFY(std::fabs(c.estimatedModelRamGb - 145.4837) < 1e-4);
        QVERIFY(c.warning.value_or(QString()).contains(QStringLiteral("Direct-I/O MoE streaming")));
        QVERIFY(!c.warning.value_or(QString()).contains(QStringLiteral("RAM budget tight")));
        const QString notes = c.runtimeNotes.join(QLatin1Char(' '));
        QVERIFY(notes.contains(QStringLiteral("all 40 expert layers kept on host")));
        QCOMPARE(notes.contains(QStringLiteral("2 GiB")), vulkan);
        QCOMPARE(TunedConfig::fromJson(c.toJson()).moeStreamingCacheMib, c.moeStreamingCacheMib);

        // The launch keeps the size within the per-GPU cap and emits the flag.
        TunedConfig launch = c;
        const QSet<QString> flags{QStringLiteral("-m"), QStringLiteral("--moe-cache-mib")};
        resolveMoeCacheForLaunch(launch, a.system, QStringLiteral("m.gguf"), QStringLiteral("llama-server"),
                                 fakeEnv(flags, QStringLiteral("nvme")));
        QVERIFY(launch.moeDeviceCacheMib >= 2048 && launch.moeDeviceCacheMib <= c.moeStreamingCacheMib);
        const QStringList cmd = command(launch);
        QCOMPARE(cmd.value(cmd.indexOf(QStringLiteral("--moe-cache-mib")) + 1), QString::number(launch.moeDeviceCacheMib));
        QCOMPARE(cmd.value(cmd.indexOf(QStringLiteral("--n-cpu-moe")) + 1), QStringLiteral("40"));
        // Another expert placement without matching estimates: no cache size is safe.
        launch = c;
        launch.nCpuMoe = 32;
        QCOMPARE(calculateMoeDeviceCacheMib(a.system, launch), 0LL);
    }

    void streamingConditions()
    {
        const ComputeArgs ok = streamingArgs(QStringLiteral("ROCm"));
        QVERIFY(computeConfig(ok).moeStreamingCacheMib > 0);
        auto off = [&](const std::function<void(ComputeArgs &)> &change) {
            ComputeArgs a = ok;
            change(a);
            const TunedConfig c = computeConfig(a);
            return c.moeStreamingCacheMib == 0 && c.moeDeviceCacheMib == 0 && c.runtimeNotes.isEmpty();
        };
        QVERIFY(off([](ComputeArgs &a) { a.moeRuntime.reset(); }));
        QVERIFY(off([](ComputeArgs &a) { a.moeRuntime->deviceCache = false; }));
        QVERIFY(off([](ComputeArgs &a) { a.moeRuntime->buildNumber = 13021; }));
        QVERIFY(off([](ComputeArgs &a) { a.moeRuntime->buildNumber.reset(); }));
        QVERIFY(off([](ComputeArgs &a) { a.moeRuntime->storage = storage(QStringLiteral("hdd")); }));
        QVERIFY(off([](ComputeArgs &a) { a.moeRuntime->storage = storage(QStringLiteral("network")); }));
        QVERIFY(off([](ComputeArgs &a) { a.forceNCpuMoe = 40; }));
        QVERIFY(off([](ComputeArgs &a) { a.system.freeRamGb = a.system.totalRamGb = 256.0; })); // experts fit
        // Only a MoE model larger than the free RAM makes the binary worth probing.
        QVERIFY(!probeMoeStreamingRuntime(QString(), ok.model, ok.system));
        hardware::SystemInfo roomy = ok.system;
        roomy.freeRamGb = 256.0;
        QVERIFY(!probeMoeStreamingRuntime(QStringLiteral("no-such-binary"), ok.model, roomy));
    }

    void streamingPins()
    {
        Json snap = {{"pins", Json::object()}, {"values", {{"moe_cache_mode", "manual"}}}};
        QVERIFY(expertCascadingPins(snap).value("moe_cache_mode", std::string()) == "manual");
        snap["values"]["moe_cache_mode"] = "off";
        QVERIFY(expertCascadingPins(snap).value("moe_cache_mode", std::string()) == "off");
        snap["pins"]["moe_cache_mode"] = "off"; // the value decides
        snap["values"]["moe_cache_mode"] = "auto";
        QVERIFY(!expertCascadingPins(snap).contains("moe_cache_mode"));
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
        // More VRAM planned than free. The experts move even when little or
        // no cache remains, also over a value that only a saved profile pins.
        const auto full = system64(56.0, 9 * 1024);
        c = base;
        lines = consolidateExpertsForDeviceCache(c, full, m, QString(), withCache);
        QCOMPARE(lines.size(), 2);
        QVERIFY(lines[0].contains(QStringLiteral("paged to the RAM")));
        QCOMPARE(c.nCpuMoe, std::optional<long long>(41));
        QCOMPARE(c.moeCacheMode, QStringLiteral("auto")); // a cache remains
        // No cache by estimate: left to llama.cpp, if the build can do it.
        const auto tiny = system64(56.0, 8 * 1024);
        const QSet<QString> withFit = withCache + QSet<QString>{QStringLiteral("--moe-cache-fit")};
        c = base;
        QCOMPARE(consolidateExpertsForDeviceCache(c, tiny, m, QString(), withFit).size(), 3);
        QCOMPARE(c.moeCacheMode, QStringLiteral("native"));
        QCOMPARE(c.nCpuMoe, std::optional<long long>(41));
        c = base;
        QCOMPARE(consolidateExpertsForDeviceCache(c, tiny, m, QString(), withCache).size(), 2);
        QCOMPARE(c.moeCacheMode, QStringLiteral("auto"));
        c = base;
        c.extraCliFlags = {QStringLiteral("--split-mode"), QStringLiteral("tensor")};
        consolidateExpertsForDeviceCache(c, tiny, m, QString(), withFit);
        QCOMPARE(c.moeCacheMode, QStringLiteral("auto"));
        c = base;
        c.nCpuMoeForced = c.nCpuMoeSaved = true;
        QVERIFY(!consolidateExpertsForDeviceCache(c, full, m, QString(), withCache).isEmpty());
        QCOMPARE(c.nCpuMoe, std::optional<long long>(41));
        c = base;
        c.nCpuMoeForced = true; // a deliberate pin, e.g. of the optimizer
        QVERIFY(consolidateExpertsForDeviceCache(c, full, m, QString(), withCache).isEmpty());
        // It fits, but the freed VRAM would not become cache: unchanged.
        c = base;
        c.nCpuMoe = 40;
        c.estimatedModelVramGb = 2.5 + 0.5;
        c.estimatedModelRamGb = 40 * 0.5;
        QVERIFY(consolidateExpertsForDeviceCache(c, system64(56.0, 8 * 1024), m, QString(), withCache).isEmpty());
        QCOMPARE(c.nCpuMoe, std::optional<long long>(40));
    }
};

QTEST_GUILESS_MAIN(MoeCacheTest)
#include "test_moe_cache.moc"
