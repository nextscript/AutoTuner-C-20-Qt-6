// Parity of the KV / recurrent / MoE sizing helpers against golden/kv.json.

#include "gguf/ModelMetadata.h"
#include "tuning/KvMath.h"

#include <QFile>
#include <QTest>

#include <cmath>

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
        }
        for (const auto &q : golden()["quants"])
            QCOMPARE(kvQuantFactor(py::q(q["q"].get<std::string>())), q["factor"].get<double>());
    }
};

QTEST_GUILESS_MAIN(KvParityTest)
#include "test_kv.moc"
