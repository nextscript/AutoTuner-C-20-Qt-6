// Parity of the upstream 5.7.3 override helpers against golden/overrides.json
// (tests/parity/generate_overrides_golden.py), plus native-only checks of the
// HIP indexer reserve and the memory breakdown.

#include "llama/LlamaRuntime.h"
#include "tuning/ExpertValues.h"
#include "tuning/ModelOverrides.h"

#include <QFile>
#include <QTest>

#include <cmath>
#include <limits>
#include <string>

using namespace autotuner;
using namespace autotuner::tuning;

namespace {

const Json &golden()
{
    static Json data = [] {
        QFile f(QStringLiteral(AUTOTUNER_TEST_FIXTURES "/golden/overrides.json"));
        if (!f.open(QIODevice::ReadOnly))
            qFatal("missing overrides.json");
        const QByteArray b = f.readAll();
        return Json::parse(b.constData(), b.constData() + b.size());
    }();
    return data;
}

Json qlist(const QStringList &l)
{
    Json a = Json::array();
    for (const QString &s : l)
        a.push_back(s.toStdString());
    return a;
}

QStringList strings(const Json &a)
{
    QStringList out;
    for (const auto &v : a)
        out << QString::fromStdString(v.get<std::string>());
    return out;
}

const Json &modelMd(const std::string &key, QString *name = nullptr)
{
    for (const auto &m : golden()["models"])
        if (m["key"].get<std::string>() == key) {
            if (name)
                *name = QString::fromStdString(m["name"].get<std::string>());
            return m["md"];
        }
    qFatal("unknown model key");
    static const Json none;
    return none;
}

// {"$float": "nan"} -> the double the generator could not write as JSON.
Json untag(const Json &v)
{
    if (v.is_object() && v.contains("$float")) {
        const std::string t = v["$float"].get<std::string>();
        if (t == "nan")
            return Json(std::numeric_limits<double>::quiet_NaN());
        return Json(t == "inf" ? std::numeric_limits<double>::infinity() : -std::numeric_limits<double>::infinity());
    }
    return v;
}

#define SAME(actual, expected, where)                                                                                  \
    do {                                                                                                               \
        const Json a_ = (actual);                                                                                      \
        const Json e_ = (expected);                                                                                    \
        if (a_ != e_)                                                                                                  \
            QFAIL((std::string(where) + "\n  actual:   " + a_.dump() + "\n  expected: " + e_.dump()).c_str());         \
    } while (false)

} // namespace

class OverridesParityTest : public QObject {
    Q_OBJECT
private slots:
    void modelInfo()
    {
        for (const auto &c : golden()["models"]) {
            const std::string where = c["key"].get<std::string>();
            SAME(modelExpertOverrideInfo(c["md"]).toJson(), c["expert_md"], where + " expert(md)");
            gguf::ModelEntry e;
            e.name = QString::fromStdString(c["name"].get<std::string>());
            e.metadata = c["md"];
            SAME(modelExpertOverrideInfo(e).toJson(), c["expert_model"], where + " expert(model)");
            SAME(modelIndexerTopKInfo(c["md"]).toJson(), c["indexer"], where + " indexer");
        }
    }

    void align()
    {
        for (const auto &c : golden()["align"]) {
            const Json &a = c["args"];
            const std::optional<long long> hi = a[3].is_null() ? std::nullopt : std::optional<long long>(a[3].get<long long>());
            QVERIFY2(alignIndexerTopK(a[0].get<long long>(), a[1].get<long long>(), a[2].get<long long>(), hi)
                         == c["out"].get<long long>(),
                     a.dump().c_str());
        }
    }

    void yarn()
    {
        for (const auto &c : golden()["yarn"])
            QVERIFY2(normalizeYarnAttnFactor(untag(c["in"])) == c["out"].get<double>(), c["in"].dump().c_str());
        for (const auto &c : golden()["floats"])
            QCOMPARE(formatCleanFloat(c["in"].get<double>()), QString::fromStdString(c["out"].get<std::string>()));
    }

    void existingKeys()
    {
        for (const auto &c : golden()["existing"]) {
            QList<QStringList> owned;
            QList<bool> isNull;
            for (const auto &l : c["lists"]) {
                isNull << l.is_null();
                owned << (l.is_null() ? QStringList() : strings(l));
            }
            QList<const QStringList *> ptrs;
            for (qsizetype i = 0; i < owned.size(); ++i)
                ptrs << (isNull[i] ? nullptr : &owned[i]);
            QStringList keys = existingOverrideKvKeys(ptrs).values();
            keys.sort();
            SAME(qlist(keys), c["keys"], c["lists"].dump());
        }
    }

    void kvArgs()
    {
        for (const auto &c : golden()["kv_args"]) {
            gguf::ModelEntry e;
            e.metadata = modelMd(c["key"].get<std::string>(), &e.name);
            TunedConfig cfg;
            if (!c["expert_used_count"].is_null())
                cfg.expertUsedCount = c["expert_used_count"].get<long long>();
            if (!c["indexer_top_k"].is_null())
                cfg.indexerTopK = c["indexer_top_k"].get<long long>();
            const QStringList existing = strings(c["existing"]);
            SAME(qlist(modelKvOverrideArgs(e, cfg, QSet<QString>(existing.begin(), existing.end()))), c["out"], c.dump());
        }
    }

    void helpCapabilities()
    {
        for (const auto &c : golden()["help"]) {
            const QString text = QString::fromStdString(c["text"].get<std::string>());
            const auto caps = llama::overrideCapabilitiesFromFlags(llama::parseHelpFlags(text));
            QVERIFY2(caps.overrideKv == c["override_kv"].get<bool>(), c.dump().c_str());
            QVERIFY2(caps.reasoningBudget == c["reasoning_budget"].get<bool>(), c.dump().c_str());
            QVERIFY2(caps.reasoningBudgetMessage == c["reasoning_budget_message"].get<bool>(), c.dump().c_str());
            QVERIFY2(caps.reasoningBudgetMin == c["reasoning_budget_min"].get<bool>(), c.dump().c_str());
            QVERIFY2(caps.yarnAttnFactor == c["yarn_attn_factor"].get<bool>(), c.dump().c_str());
        }
    }

    void reasoningFlags()
    {
        for (const auto &c : golden()["reasoning"])
            SAME(qlist(reasoningFlagsFromValues(c["r"], c["b"], c["f"], c["m"], c["min"], c["allow"].get<bool>())),
                 c["out"], c.dump());
    }

    void cascadingPins()
    {
        for (const auto &c : golden()["pins"])
            SAME(expertCascadingPins(c["snap"]), c["out"], c["snap"].dump());
    }

    // ---- native-only -------------------------------------------------------

    void indexerExtraIsHipOnlyAndLinear()
    {
        // No reserve at or below the model default, off HIP or without a GPU.
        QCOMPARE(qwen4expIndexerExtraGb(262144, 512, 1, 2048, 2048, 2, true), 0.0);
        QCOMPARE(qwen4expIndexerExtraGb(262144, 512, 1, 1024, 2048, 2, true), 0.0);
        QCOMPARE(qwen4expIndexerExtraGb(262144, 512, 1, 8192, 2048, 2, false), 0.0);
        // 8 B x extra selected tokens x ubatch, on every GPU (5.8.0: the slots share
        // one -c pool, so --parallel no longer multiplies the reserve).
        const double one = qwen4expIndexerExtraGb(262144, 512, 1, 8192, 2048, 1, true);
        const double expected = 8.0 * double(8192 - 2048) * 512.0 / (1024.0 * 1024.0 * 1024.0);
        QVERIFY(std::fabs(one - expected) < 1e-12);
        QVERIFY(std::fabs(qwen4expIndexerExtraGb(262144, 512, 2, 8192, 2048, 2, true) - 2.0 * one) < 1e-12);
        // The selection cannot exceed the context.
        QVERIFY(qwen4expIndexerExtraGb(4096, 512, 1, 8192, 2048, 1, true) < one);
    }

    void configRoundTripKeepsOverrides()
    {
        TunedConfig cfg;
        const Json plain = cfg.toJson();
        for (const char *key : {"expert_used_count", "expert_used_count_default", "indexer_top_k",
                                "indexer_top_k_default", "indexer_kpool", "yarn_attn_factor"})
            QVERIFY2(!plain.contains(key), key); // defaults stay out of the snapshot
        cfg.expertUsedCount = 6;
        cfg.expertUsedCountDefault = 8;
        cfg.indexerTopK = 4096;
        cfg.indexerTopKDefault = 2048;
        cfg.indexerKpool = 4;
        cfg.yarnAttnFactor = 1.25;
        const TunedConfig back = TunedConfig::fromJson(cfg.toJson());
        QCOMPARE(back.expertUsedCount.value_or(0), 6LL);
        QCOMPARE(back.expertUsedCountDefault, 8LL);
        QCOMPARE(back.indexerTopK.value_or(0), 4096LL);
        QCOMPARE(back.indexerTopKDefault, 2048LL);
        QCOMPARE(back.indexerKpool, 4LL);
        QCOMPARE(back.yarnAttnFactor, 1.25);
    }

    void memoryBreakdownSumsItsParts()
    {
        TunedConfig cfg;
        cfg.estimatedModelVramGb = 10.0;
        cfg.estimatedModelRamGb = 4.0;
        cfg.kvVramGb = 2.0;
        cfg.kvRamGb = 0.5;
        cfg.runtimeVramOverheadGb = 1.0;
        cfg.runtimeRamOverheadGb = 0.75;
        const Json b = memoryBreakdown(cfg, nullptr);
        for (const char *side : {"vram", "ram"}) {
            QVERIFY2(b.contains(side) && b[side].is_object(), side);
            double sum = 0.0;
            for (auto it = b[side].begin(); it != b[side].end(); ++it) {
                const std::string k = it.key();
                if (k == "total_used_gb" || k == "free_capacity_gb" || k == "hardware_total_gb" || k == "headroom_gb"
                    || k == "overflow" || k == "lazy_virtual_gb" || !it.value().is_number())
                    continue;
                sum += it.value().get<double>();
            }
            QVERIFY2(std::fabs(sum - b[side]["total_used_gb"].get<double>()) < 0.02, side);
        }
        QVERIFY(b["vram"]["total_used_gb"].get<double>() >= 13.0 - 0.02);
        QVERIFY(b.contains("unified_memory"));
    }
};

QTEST_GUILESS_MAIN(OverridesParityTest)
#include "test_overrides.moc"
