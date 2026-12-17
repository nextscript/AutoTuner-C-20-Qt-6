// Parity of computeConfigCore (tuner._compute_config) against golden/compute.json.

#include "tuning/ComputeConfig.h"
#include "tuning/Preflight.h"

#include <QFile>
#include <QTest>

#include <cmath>

using namespace autotuner;
using namespace autotuner::tuning;

namespace {

const Json &golden()
{
    static Json data = [] {
        QFile f(QStringLiteral(AUTOTUNER_TEST_FIXTURES "/golden/compute.json"));
        if (!f.open(QIODevice::ReadOnly))
            qFatal("missing compute.json");
        const QByteArray b = f.readAll();
        return Json::parse(b.constData(), b.constData() + b.size());
    }();
    return data;
}

QStringList strList(const Json &v)
{
    QStringList out;
    if (v.is_array())
        for (const auto &s : v)
            out << py::q(s.get<std::string>());
    return out;
}

gguf::ModelEntry modelOf(const Json &spec)
{
    gguf::ModelEntry m;
    m.name = py::q(spec["name"].get<std::string>());
    m.path = m.name + QStringLiteral(".gguf");
    m.group = QStringLiteral(".");
    m.sizeBytes = qint64(spec["size"].get<double>() * 1024.0 * 1024.0 * 1024.0);
    m.metadata = spec["md"];
    if (spec.contains("mmproj"))
        m.mmproj = py::q(spec["mmproj"].get<std::string>());
    return m;
}

hardware::SystemInfo systemOf(const Json &spec)
{
    hardware::SystemInfo s;
    s.osName = py::q(spec.value("os", std::string("Windows")));
    s.cpuName = QStringLiteral("cpu");
    s.cpuCoresPhysical = spec["phys"].get<int>();
    s.cpuCoresLogical = spec["log"].get<int>();
    s.totalRamGb = spec["ram"][0].get<double>();
    s.freeRamGb = spec["ram"][1].get<double>();
    for (const auto &g : spec["gpus"])
        s.gpus << hardware::GpuInfo::fromJson(g);
    return s;
}

profiles::ModelProfile profileOf(const Json &spec)
{
    profiles::ModelProfile p;
    p.displayName = py::q(spec["display_name"].get<std::string>());
    p.patterns = strList(spec.value("patterns", Json::array()));
    p.maxContext = spec.value("max_context", 8192LL);
    p.sampling = spec.value("sampling", Json::object());
    p.recommendedKvQuant = py::q(spec.value("recommended_kv_quant", std::string("q8_0")));
    if (spec.contains("flash_attn"))
        p.flashAttn = spec["flash_attn"].get<bool>();
    p.extraArgs = strList(spec.value("extra_args", Json::array()));
    p.ropeScaleEnabled = spec.value("rope_scale_enabled", false);
    p.ropeScaleMaxCtx = spec.value("rope_scale_max_ctx", 0LL);
    p.ropeScaleFactor = spec.value("rope_scale_factor", 4.0);
    p.performanceTarget = py::q(spec.value("performance_target", std::string()));
    p.runner = py::q(spec.value("runner", std::string()));
    return p;
}

ComputeArgs argsOf(const Json &c)
{
    const Json &g = golden();
    ComputeArgs a;
    a.model = modelOf(g["models"][c["model"].get<std::string>()]);
    a.system = systemOf(g["systems"][c["system"].get<std::string>()]);
    a.profile = profileOf(g["profiles"][c["profile"].get<std::string>()]);
    if (c.contains("target") && !c["target"].is_null())
        a.perfTarget = resolvePerformanceTarget(py::q(c["target"].get<std::string>()));
    if (c.value("draft", false))
        a.draftModel = modelOf(g["draft"]);
    a.isWindowsOverride = true;
    a.isAdminOverride = c.value("admin", false);
    a.memlockLimitGbOverride = std::optional<double>();
    const Json kw = c.value("kw", Json::object());
    auto optI = [&](const char *k) {
        return kw.contains(k) ? std::optional<long long>(kw[k].get<long long>()) : std::nullopt;
    };
    auto optB = [&](const char *k) {
        return kw.contains(k) ? std::optional<bool>(kw[k].get<bool>()) : std::nullopt;
    };
    a.userCtx = optI("user_ctx");
    if (kw.contains("ram_safety_gb"))
        a.ramSafetyGb = kw["ram_safety_gb"].get<double>();
    if (kw.contains("vram_safety_gb"))
        a.vramSafetyGb = kw["vram_safety_gb"].get<double>();
    a.forceMlock = kw.value("force_mlock", false);
    if (kw.contains("mode"))
        a.mode = py::q(kw["mode"].get<std::string>());
    a.turboKv = kw.value("turbo_kv", false);
    if (kw.contains("force_cache_k"))
        a.forceCacheK = py::q(kw["force_cache_k"].get<std::string>());
    if (kw.contains("force_cache_v"))
        a.forceCacheV = py::q(kw["force_cache_v"].get<std::string>());
    a.forceFlashAttn = optB("force_flash_attn");
    a.forceNgl = optI("force_ngl");
    a.forceNCpuMoe = optI("force_n_cpu_moe");
    a.forceNParallel = optI("force_n_parallel");
    a.forceDraftNMax = optI("force_draft_n_max");
    a.forceRopeScale = optB("force_rope_scale");
    if (kw.contains("gpu_priorities"))
        for (auto it = kw["gpu_priorities"].begin(); it != kw["gpu_priorities"].end(); ++it)
            a.gpuPriorities.append({py::q(it.key()), it.value().get<long long>()});
    if (kw.contains("force_gpu"))
        a.forceGpu = py::q(kw["force_gpu"].get<std::string>());
    a.noMmprojOffload = kw.value("no_mmproj_offload", false);
    if (kw.contains("prompt_cache_ram_mib"))
        a.promptCacheRamMib = kw["prompt_cache_ram_mib"].get<long long>();
    return a;
}

// Recursive comparison: numbers within 1e-9 relative, everything else exact.
bool sameJson(const Json &a, const Json &b, std::string path, std::string *where)
{
    if (a.is_number() && b.is_number()) {
        const double x = a.get<double>(), y = b.get<double>();
        if (x == y || std::fabs(x - y) <= 1e-9 * std::max(1.0, std::fabs(y)))
            return true;
        *where = path + ": " + a.dump() + " != " + b.dump();
        return false;
    }
    if (a.type() != b.type()) {
        *where = path + ": " + a.dump() + " != " + b.dump();
        return false;
    }
    if (a.is_object()) {
        if (a.size() != b.size()) {
            *where = path + ": keys " + a.dump() + " != " + b.dump();
            return false;
        }
        for (auto it = b.begin(); it != b.end(); ++it) {
            if (!a.contains(it.key())) {
                *where = path + "." + it.key() + " missing";
                return false;
            }
            if (!sameJson(a[it.key()], it.value(), path + "." + it.key(), where))
                return false;
        }
        return true;
    }
    if (a.is_array()) {
        if (a.size() != b.size()) {
            *where = path + ": " + a.dump() + " != " + b.dump();
            return false;
        }
        for (size_t i = 0; i < a.size(); ++i)
            if (!sameJson(a[i], b[i], path + "[" + std::to_string(i) + "]", where))
                return false;
        return true;
    }
    if (a != b) {
        *where = path + ": " + a.dump() + " != " + b.dump();
        return false;
    }
    return true;
}

} // namespace

class ComputeParityTest : public QObject {
    Q_OBJECT
private slots:
    void cases()
    {
        int n = 0;
        // AUTOTUNER_COMPUTE_DUMP=<file>: write every case with its native result
        // (out or raises) instead of failing, to review a deliberate behaviour change.
        const QString dumpPath = qEnvironmentVariable("AUTOTUNER_COMPUTE_DUMP");
        Json dump = Json::array();
        for (const auto &c : golden()["cases"]) {
            if (!dumpPath.isEmpty()) {
                Json rec = c;
                rec.erase("out");
                rec.erase("raises");
                try {
                    const TunedConfig cfg = c.value("full", false) ? computeConfig(argsOf(c)) : computeConfigCore(argsOf(c));
                    Json got = cfg.toJson();
                    for (const char *key : {"expert_used_count", "expert_used_count_default", "indexer_top_k",
                                            "indexer_top_k_default", "indexer_kpool", "yarn_attn_factor"})
                        got.erase(key);
                    rec["out"] = got;
                } catch (const PlacementMemoryError &e) {
                    rec["raises"] = Json::array({"MemoryError", e.what()});
                }
                dump.push_back(rec);
                ++n;
                continue;
            }
            Json meta = c;
            meta.erase("out");
            const ComputeArgs args = argsOf(c);
            if (c.contains("raises")) {
                bool raised = false;
                std::string msg;
                try {
                    (void)(c.value("full", false) ? computeConfig(args) : computeConfigCore(args));
                } catch (const PlacementMemoryError &e) {
                    raised = true;
                    msg = e.what();
                }
                QVERIFY2(raised && msg == c["raises"][1].get<std::string>(),
                         (meta.dump() + " got " + (raised ? msg : std::string("no exception"))).c_str());
            } else {
                TunedConfig cfg;
                try {
                    cfg = c.value("full", false) ? computeConfig(args) : computeConfigCore(args);
                } catch (const std::exception &e) {
                    QFAIL((meta.dump() + " threw " + e.what()).c_str());
                }
                std::string where;
                // The 5.7.3 override fields postdate the reference export of this
                // golden; golden/overrides.json covers them.
                Json got = cfg.toJson();
                for (const char *key : {"expert_used_count", "expert_used_count_default", "indexer_top_k",
                                        "indexer_top_k_default", "indexer_kpool", "yarn_attn_factor"})
                    got.erase(key);
                QVERIFY2(sameJson(got, c["out"], "cfg", &where), (meta.dump() + " " + where).c_str());
            }
            ++n;
        }
        if (!dumpPath.isEmpty()) {
            QFile f(dumpPath);
            QVERIFY(f.open(QIODevice::WriteOnly));
            f.write(QByteArray::fromStdString(dump.dump()));
        }
        QVERIFY(n > 2500);
    }

    void buffers()
    {
        for (const auto &c : golden()["buffers"]["estimate"]) {
            const Json &in = c["in"];
            const auto r = in[4].is_null()
                               ? computeBufferEstimateGb(in[0].get<long long>(), in[1].get<long long>(),
                                                         in[2].get<bool>(), in[3].get<bool>())
                               : computeBufferEstimateGb(in[0].get<long long>(), in[1].get<long long>(),
                                                         in[2].get<bool>(), in[3].get<bool>(), in[4].get<long long>());
            std::string where;
            QVERIFY2(sameJson(Json::array({r.first, r.second}), c["out"], "estimate", &where),
                     (c.dump() + " " + where).c_str());
        }
        for (const auto &c : golden()["buffers"]["split_count"]) {
            TunedConfig cfg;
            if (!c["ts"].is_null())
                cfg.tensorSplit = py::q(c["ts"].get<std::string>());
            QVERIFY2(splitDeviceCount(cfg) == c["count"].get<int>(), c.dump().c_str());
        }
    }

    // Native checks of the 5.7.6 / 5.7.7 rules (tuner.py 8db9fb4), on golden models and systems.
    void qwen4HipDisablesGraphs()
    {
        try {
            qwen4HipDisablesGraphsImpl();
        } catch (const std::exception &e) {
            QFAIL(e.what());
        }
    }

    void kolibri11ForcesSingleSlot()
    {
        try {
            kolibri11ForcesSingleSlotImpl();
        } catch (const std::exception &e) {
            QFAIL(e.what());
        }
    }

private:
    void qwen4HipDisablesGraphsImpl()
    {
        const Json &g = golden();
        auto envOf = [](const TunedConfig &cfg) {
            for (const auto &[k, v] : cfg.envOverrides)
                if (k == QLatin1String("GGML_CUDA_DISABLE_GRAPHS"))
                    return v;
            return QString();
        };
        ComputeArgs a;
        a.model = modelOf(g["models"]["qwen4exp"]);
        a.model.name = QStringLiteral("Qwen4-35B-A3B-Q4_K_M");
        a.model.metadata["tokenizer.ggml.pre"] = "qwen4";
        a.profile = profileOf(g["profiles"]["rope"]);
        a.isWindowsOverride = true;
        a.memlockLimitGbOverride = std::optional<double>();
        a.system = systemOf(g["systems"]["dual-hip"]);
        QCOMPARE(executionBackend(a.system, 99), QStringLiteral("hip"));
        QCOMPARE(envOf(computeConfigCore(a)), QStringLiteral("1"));
        a.system = systemOf(g["systems"]["dual-vk"]);
        QVERIFY(envOf(computeConfigCore(a)).isEmpty());
        QCOMPARE(executionBackend(systemOf(g["systems"]["cpu"]), 99), QStringLiteral("cpu"));
        QCOMPARE(executionBackend(systemOf(g["systems"]["dual-hip"]), 0), QStringLiteral("cpu"));
        QCOMPARE(executionBackend(systemOf(g["systems"]["dual-nohip"]), 99), QStringLiteral("unknown"));
        QVERIFY(!qwen4HipDisableGraphsNeeded(a.model, QStringLiteral("hip"), 0));
        // Legacy Qwen3.8-Flash-Next (same loader, other pre-tokenizer) is excluded.
        a.system = systemOf(g["systems"]["dual-hip"]);
        a.model.name = QStringLiteral("Qwen3.8-Flash-Next-Q4_K_M");
        a.model.metadata["tokenizer.ggml.pre"] = "qwen35";
        QVERIFY(envOf(computeConfigCore(a)).isEmpty());
    }

    void kolibri11ForcesSingleSlotImpl()
    {
        const Json &g = golden();
        ComputeArgs a;
        a.model = modelOf(g["models"]["dense8b"]);
        Json md = Json::object();
        for (auto it = a.model.metadata.begin(); it != a.model.metadata.end(); ++it) {
            std::string key = it.key();
            if (key.rfind("llama.", 0) == 0)
                key = "kolibri1." + key.substr(6);
            md[key] = it.value();
        }
        md["general.architecture"] = "kolibri1";
        a.model.metadata = md;
        a.model.name = QStringLiteral("Bienenelfe-1.1-Q4_K_M");
        a.profile = profileOf(g["profiles"]["matched"]);
        a.system = systemOf(g["systems"]["nv16"]);
        a.isWindowsOverride = true;
        a.memlockLimitGbOverride = std::optional<double>();
        a.forceNParallel = 4;
        QCOMPARE(computeConfig(a).nParallel, 4LL); // Kolibri-1 v1.0
        a.model.metadata["kolibri1.leading_dense_block_count"] = 3;
        QCOMPARE(computeConfig(a).nParallel, 1LL);
    }
};

QTEST_GUILESS_MAIN(ComputeParityTest)
#include "test_compute.moc"
