// Parity of placement helpers, TunedConfig defaults and performance targets
// against golden/placement.json.

#include "tuning/PerformanceTarget.h"
#include "tuning/Placement.h"

#include <QFile>
#include <QTest>

#include <cmath>

using namespace autotuner;
using namespace autotuner::tuning;

namespace {

const Json &golden()
{
    static Json data = [] {
        QFile f(QStringLiteral(AUTOTUNER_TEST_FIXTURES "/golden/placement.json"));
        if (!f.open(QIODevice::ReadOnly))
            qFatal("missing placement.json");
        const QByteArray b = f.readAll();
        return Json::parse(b.constData(), b.constData() + b.size());
    }();
    return data;
}

bool same(double a, const Json &b)
{
    const double e = b.get<double>();
    return a == e || std::fabs(a - e) <= 1e-12 * std::max(1.0, std::fabs(e));
}

std::optional<double> optD(const Json &v)
{
    return v.is_null() ? std::nullopt : std::optional<double>(v.get<double>());
}

QString optS(const Json &v)
{
    return v.is_null() ? QString() : py::q(v.get<std::string>());
}

} // namespace

class PlacementParityTest : public QObject {
    Q_OBJECT
private slots:
    void offload()
    {
        for (const auto &c : golden()["offload"]) {
            const Json &in = c["in"];
            const auto d = decideOffload(in[0].get<double>(), in[1].get<double>(), in[2].get<long long>(),
                                         in[3].get<bool>(), in[4].get<double>(), in[5].get<double>(), optD(in[6]));
            const Json &o = c["out"];
            QVERIFY2(d.ngl == o[0].get<long long>() && same(d.modelVramGb, o[1]) && same(d.modelRamGb, o[2])
                         && d.fullOffload == o[3].get<bool>(),
                     (c.dump() + " got " + std::to_string(d.ngl) + " " + std::to_string(d.modelVramGb) + " "
                      + std::to_string(d.modelRamGb))
                         .c_str());
        }
    }

    void moe()
    {
        for (const auto &c : golden()["moe"]) {
            const Json &a = c["in"];
            MoeOffloadInput in;
            in.modelSizeGb = a["model_size_gb"].get<double>();
            in.freeVramGb = a["free_vram_gb"].get<double>();
            in.freeRamGb = a["free_ram_gb"].get<double>();
            in.nLayers = a["n_layers"].get<long long>();
            in.expertCount = a["expert_count"].get<long long>();
            in.paramsBillion = a["params_billion"].get<double>();
            in.targetCtx = a["target_ctx"].get<long long>();
            in.baseKvPerTokenMb = a["base_kv_per_token_mb"].get<double>();
            in.ramSafetyGb = a["ram_safety_gb"].get<double>();
            in.moeVramSafetyGb = a["moe_vram_safety_gb"].get<double>();
            in.moePlacementCtxTarget = a["moe_placement_ctx_target"].get<long long>();
            in.batchVramReserveGb = a["batch_vram_reserve_gb"].get<double>();
            in.nParallel = a["n_parallel"].get<long long>();
            in.ropeScaling = a["rope_scaling"].get<bool>();
            in.kvQuantScale = optD(a["kv_quant_scale"]);
            in.kvToRam = a["kv_to_ram"].get<bool>();
            if (!a["expert_layer_gb"].is_null()) {
                QList<double> l;
                for (const auto &x : a["expert_layer_gb"])
                    l << x.get<double>();
                in.expertLayerGb = l;
            }
            in.fixedCpuGb = a["fixed_cpu_gb"].get<double>();
            try {
                const auto d = decideMoeOffload(in);
                QVERIFY2(c.contains("out"), c.dump().c_str());
                const Json &o = c["out"];
                const bool cpuOk = o[1].is_null() ? !d.nCpuMoe : (d.nCpuMoe && *d.nCpuMoe == o[1].get<long long>());
                QVERIFY2(d.ngl == o[0].get<long long>() && cpuOk && same(d.modelVramGb, o[2]) && same(d.modelRamGb, o[3])
                             && d.fullOffload == o[4].get<bool>(),
                         (c.dump() + " got " + std::to_string(d.nCpuMoe.value_or(-1)) + " "
                          + std::to_string(d.modelVramGb) + " " + std::to_string(d.modelRamGb))
                             .c_str());
            } catch (const PlacementMemoryError &e) {
                QVERIFY2(c.contains("raises") && c["raises"].get<std::string>() == e.what(), c.dump().c_str());
            }
        }
    }

    void small()
    {
        const Json &g = golden();
        for (const auto &c : g["caps"]) {
            hardware::GpuInfo gi;
            gi.totalVramMb = c["total"].get<long long>();
            gi.freeVramMb = c["free"].get<long long>();
            QVERIFY2(same(gpuUsableCapGb(gi, c["primary"].get<bool>()), c["cap"]), c.dump().c_str());
        }
        for (const auto &c : g["visibility"]) {
            QList<hardware::GpuInfo> gs;
            for (size_t i = 0; i < c["vendors"].size(); ++i) {
                hardware::GpuInfo gi;
                gi.vendor = py::q(c["vendors"][i].get<std::string>());
                if (!c["backends"][i].is_null())
                    gi.runtimeBackend = py::q(c["backends"][i].get<std::string>());
                gs << gi;
            }
            const auto [env, remaps] = visibilityEnvForGpus(gs, {1, 0});
            Json e = Json::array();
            for (const auto &[k, v] : env)
                e.push_back(Json::array({py::s(k), py::s(v)}));
            QVERIFY2(e == c["env"] && remaps == c["remaps"].get<bool>(), (c.dump() + " " + e.dump()).c_str());
        }
        for (const auto &c : g["split"]) {
            QList<double> lb, caps;
            for (const auto &x : c["bytes"])
                lb << x.get<double>();
            for (const auto &x : c["caps"])
                caps << x.get<double>();
            Json got = Json::array();
            for (long long v : splitLayersByBytes(lb, caps))
                got.push_back(v);
            QVERIFY2(got == c["counts"], (c.dump() + " " + got.dump()).c_str());
        }
        for (const auto &c : g["turbo"])
            QCOMPARE(py::s(turboQuantFor(py::q(c["label"].get<std::string>()))), c["out"].get<std::string>());
        for (const auto &c : g["f16"]) {
            gguf::ModelEntry m;
            m.name = QStringLiteral("m");
            m.metadata = c["md"];
            QCOMPARE(py::s(autoKvRequiresF16(m, c["fa"].get<bool>())), c["out"].get<std::string>());
        }
        for (const auto &c : g["pick"]) {
            const Json &a = c["in"];
            KvQuantPickInput in;
            in.profileRecommended = optS(a["profile_recommended"]);
            in.targetCtx = a["target_ctx"].get<long long>();
            in.baseKvPerTokenMb = a["base_kv_per_token_mb"].get<double>();
            in.kvBudgetGb = a["kv_budget_gb"].get<double>();
            in.modelMaxCtx = a["model_max_ctx"].get<long long>();
            in.turbo = a["turbo"].get<bool>();
            in.baseKPerTokenMb = optD(a["base_k_per_token_mb"]);
            in.baseVPerTokenMb = optD(a["base_v_per_token_mb"]);
            in.forceCacheK = optS(a["force_cache_k"]);
            in.forceCacheV = optS(a["force_cache_v"]);
            const auto [k, v] = pickKvQuant(in);
            QVERIFY2(py::s(k) == c["out"][0].get<std::string>() && py::s(v) == c["out"][1].get<std::string>(),
                     (c.dump() + " got " + py::s(k) + "/" + py::s(v)).c_str());
        }
        for (const auto &c : g["headroom"]) {
            const auto [a, f] = kvHeadroomReserve(c["ctx"].get<long long>(), c["np"].get<long long>(), c["rope"].get<bool>());
            QVERIFY2(same(a, c["out"][0]) && same(f, c["out"][1]), c.dump().c_str());
            QVERIFY2(same(usableKvBudgetAfterHeadroom(7.5, c["ctx"].get<long long>(), c["np"].get<long long>(),
                                                      c["rope"].get<bool>()),
                          c["usable"]),
                     c.dump().c_str());
        }
        for (const auto &c : g["round"])
            QVERIFY2(pyRound(c["x"].get<double>(), c["n"].get<int>()) == c["out"].get<double>(),
                     (c.dump() + " got " + std::to_string(pyRound(c["x"].get<double>(), c["n"].get<int>()))).c_str());
    }

    void configAndTargets()
    {
        const Json &g = golden();
        for (const auto &c : g["load_mode"]) {
            TunedConfig cfg;
            cfg.loadMode = py::q(c["mode"].get<std::string>());
            cfg.mlock = c["mlock"].get<bool>();
            cfg.noMmap = c["no_mmap"].get<bool>();
            const auto m = effectiveLoadMode(cfg);
            const Json got = m ? Json(py::s(*m)) : Json(nullptr);
            QVERIFY2(got == c["out"], c.dump().c_str());
        }
        for (const auto &c : g["veto"]) {
            const std::optional<int> build = c["build"].is_null() ? std::nullopt : std::optional<int>(c["build"].get<int>());
            RuntimeProbe probe = RuntimeProbe::native();
            probe.buildNumber = [build](const QString &) { return build; };
            TunedConfig cfg;
            cfg.loadMode = QStringLiteral("mlock");
            hardware::SystemInfo sys;
            if (c["gpu"].get<bool>())
                sys.gpus << hardware::GpuInfo{};
            const bool vetoed = vetoUnsafeMlock(cfg, sys, c["force"].get<bool>(), QStringLiteral("llama-server"), probe);
            QVERIFY2(vetoed == c["vetoed"].get<bool>() && py::s(cfg.loadMode) == c["mode"].get<std::string>(), c.dump().c_str());
        }
        const Json &t = g["targets"];
        Json names = Json::array();
        for (const QString &n : listTargetNames())
            names.push_back(py::s(n));
        QVERIFY(names == t["names"]);
        QCOMPARE(py::s(describeTargets()), t["describe"].get<std::string>());
        for (auto it = t["all"].begin(); it != t["all"].end(); ++it) {
            const auto pt = getTarget(py::q(it.key()));
            QVERIFY(pt.has_value());
            const Json &e = it.value();
            QVERIFY2(py::s(pt->name) == e["name"].get<std::string>() && pt->moeVramSafetyGb == e["moe_vram_safety_gb"].get<double>()
                         && pt->moePlacementCtxTarget == e["moe_placement_ctx_target"].get<long long>()
                         && pt->denseVramSafetyGb == e["dense_vram_safety_gb"].get<double>()
                         && pt->ramSafetyGb == e["ram_safety_gb"].get<double>()
                         && py::s(pt->description) == e["description"].get<std::string>()
                         && pt->moeHybridBatch == e["moe_hybrid_batch"].get<long long>()
                         && pt->moeHybridUbatch == e["moe_hybrid_ubatch"].get<long long>()
                         && pt->moeBatchVramReserveGb == e["moe_batch_vram_reserve_gb"].get<double>()
                         && pt->nParallel == e["n_parallel"].get<long long>()
                         && pt->denseKvReserveCtx == e["dense_kv_reserve_ctx"].get<long long>()
                         && pt->denseKvRamCapGb == e["dense_kv_ram_cap_gb"].get<double>()
                         && pt->kvToRam == e["kv_to_ram"].get<bool>() && pt->kvRamCapGb == e["kv_ram_cap_gb"].get<double>(),
                     it.key().c_str());
        }
        for (const auto &c : t["resolve"])
            QCOMPARE(py::s(resolvePerformanceTarget(optS(c["cli"]), optS(c["profile"])).name), c["out"].get<std::string>());
        TunedConfig cfg;
        cfg.ctx = 1;
        cfg.ngl = 2;
        cfg.threads = 3;
        cfg.batchThreads = 4;
        cfg.batch = 5;
        cfg.ubatch = 6;
        cfg.cacheK = QStringLiteral("q8_0");
        cfg.cacheV = QStringLiteral("q4_0");
        cfg.flashAttn = true;
        QVERIFY2(cfg.toJson() == g["tuned_config_default"], cfg.toJson().dump().c_str());
        QVERIFY(TunedConfig::fromJson(g["tuned_config_default"]).toJson() == g["tuned_config_default"]);
    }
};

QTEST_GUILESS_MAIN(PlacementParityTest)
#include "test_placement.moc"
