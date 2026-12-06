// Parity of the KV / recurrent / MoE sizing helpers against golden/kv.json.

#include "gguf/ModelMetadata.h"
#include "tuning/KvMath.h"

#include <QFile>
#include <QTest>

#include <cmath>
#include <iterator>
#include <string>

using namespace autotuner;
using namespace autotuner::tuning;

namespace {

const Json &golden()
{
    static Json data = [] {
        QFile f(QStringLiteral(AUTOTUNER_TEST_FIXTURES "/golden/kv.json"));
        if (!f.open(QIODevice::ReadOnly))
            qFatal("missing kv.json");
        const QByteArray b = f.readAll();
        return Json::parse(b.constData(), b.constData() + b.size());
    }();
    return data;
}

// Results come from identical IEEE arithmetic; allow only last-bit noise.
bool same(double a, double b)
{
    return a == b || std::fabs(a - b) <= 1e-12 * std::max(1.0, std::fabs(b));
}

} // namespace

class KvParityTest : public QObject {
    Q_OBJECT
private slots:
    void cases()
    {
        for (const auto &c : golden()["cases"]) {
            const Json &md = c["md"];
            gguf::ModelEntry e;
            e.name = py::q(c["name"].get<std::string>());
            e.metadata = md;
            const std::string where = c["key"].get<std::string>() + "/" + c["name"].get<std::string>();
            QVERIFY2(same(kvPerTokenTotalMbFromMetadata(md), c["total"].get<double>()), (where + " total").c_str());
            const auto [k, v] = kvPerTokenPartsMbFromMetadata(md);
            QVERIFY2(same(k, c["parts"][0].get<double>()) && same(v, c["parts"][1].get<double>()), (where + " parts").c_str());
            QVERIFY2(same(recurrentStateGbFromMetadata(md, 1, 0), c["recurrent"][0].get<double>()), (where + " rec1").c_str());
            QVERIFY2(same(recurrentStateGbFromMetadata(md, 4, 2), c["recurrent"][1].get<double>()), (where + " rec4").c_str());
            QVERIFY2(same(resolveKvPerTokenMb(e, 7.0), c["resolve"].get<double>()), (where + " resolve").c_str());
            const auto [rk, rv] = resolveKvPerTokenPartsMb(e, 30.0);
            QVERIFY2(same(rk, c["resolve_parts"][0].get<double>()) && same(rv, c["resolve_parts"][1].get<double>()),
                     (where + " resolve parts").c_str());
            QVERIFY2(moeExpertCount(e) == c["experts"].get<long long>(), (where + " experts").c_str());
            const Json *arch = py::get(md, "general.architecture");
            QCOMPARE(metadataIsMla(md, arch ? py::q(py::strOrEmpty(*arch)) : QString()), c["mla"].get<bool>());
            if (c.contains("hybrid"))
                QVERIFY2(gguf::isHybridArchitecture(md) == c["hybrid"].get<bool>(), (where + " hybrid").c_str());
            // 5.7.2: looped / all-SWA / SWA cache / embedded MTP share
            const auto loop = gguf::loopParams(md);
            const Json &gl = c["loop"];
            QVERIFY2(loop.has_value() == !gl.empty(), (where + " loop").c_str());
            if (loop)
                QVERIFY2(loop->nPhys == gl[0].get<long long>() && loop->coreStart == gl[1].get<long long>()
                             && loop->coreEnd == gl[2].get<long long>() && loop->nPasses == gl[3].get<long long>(),
                         (where + " loop values").c_str());
            QVERIFY2(gguf::effectiveLayerCount(md) == c["eff_layers"].get<long long>(), (where + " eff").c_str());
            QVERIFY2(gguf::attentionLayerCount(md) == c["attn_layers"].get<long long>(), (where + " attn").c_str());
            QVERIFY2(gguf::isAllSlidingWindow(md) == c["all_swa"].get<bool>(), (where + " all_swa").c_str());
            {
                Json idx = Json::array();
                for (long long i = 0; i < gguf::layerCount(md); ++i)
                    idx.push_back(i);
                QVERIFY2(gguf::expandLoopArray(md, idx) == c["expand"], (where + " expand").c_str());
            }
            static const struct { const char *k, *v; long long np, ub; } swaArgs[] = {
                {"f16", "f16", 1, 512}, {"f16", "f16", 4, 512}, {"q8_0", "q4_0", 4, 512}, {"q4_0", "f16", 2, 100},
                {"f16", "f16", 0, 0}};
            for (size_t i = 0; i < std::size(swaArgs); ++i)
                QVERIFY2(same(swaKvCacheGbFromMetadata(md, QString::fromLatin1(swaArgs[i].k),
                                                       QString::fromLatin1(swaArgs[i].v), swaArgs[i].np, swaArgs[i].ub),
                              c["swa"][i].get<double>()),
                         (where + " swa " + std::to_string(i)).c_str());
            const auto [mk, mv] = embeddedMtpKvPartsMb(e, 0.5, 0.25);
            QVERIFY2(same(mk, c["mtp_parts"][0].get<double>()) && same(mv, c["mtp_parts"][1].get<double>()),
                     (where + " mtp parts").c_str());
        }
        for (const auto &q : golden()["quants"])
            QCOMPARE(kvQuantFactor(py::q(q["q"].get<std::string>())), q["factor"].get<double>());
    }
};

QTEST_GUILESS_MAIN(KvParityTest)
#include "test_kv.moc"
