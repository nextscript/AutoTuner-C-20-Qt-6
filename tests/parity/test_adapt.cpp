// Parity of per-binary command adaptation against golden/adapt.json.

#include "tuning/CommandAdapt.h"

#include <QFile>
#include <QTest>

using namespace autotuner;
using namespace autotuner::tuning;

namespace {

const Json &golden()
{
    static Json data = [] {
        QFile f(QStringLiteral(AUTOTUNER_TEST_FIXTURES "/golden/adapt.json"));
        if (!f.open(QIODevice::ReadOnly))
            qFatal("missing adapt.json");
        const QByteArray b = f.readAll();
        return Json::parse(b.constData(), b.constData() + b.size());
    }();
    return data;
}

QStringList list(const Json &a)
{
    QStringList out;
    for (const auto &x : a)
        out << py::q(x.get<std::string>());
    return out;
}

Json toJson(const QStringList &l)
{
    Json a = Json::array();
    for (const QString &s : l)
        a.push_back(py::s(s));
    return a;
}

RuntimeProbe probeFor(const Json &rt)
{
    RuntimeProbe p = RuntimeProbe::native();
    const std::optional<int> build = rt["build"].is_null() ? std::nullopt : std::optional<int>(rt["build"].get<int>());
    std::optional<QSet<QString>> flags;
    if (!rt["flags"].is_null()) {
        QSet<QString> s;
        for (const auto &f : rt["flags"])
            s.insert(py::q(f.get<std::string>()));
        flags = s;
    }
    p.buildNumber = [build](const QString &) { return build; };
    p.versionOutput = [](const QString &) { return QString(); };
    p.supportedFlags = [flags](const QString &) { return flags; };
    return p;
}

} // namespace

class AdaptParityTest : public QObject {
    Q_OBJECT
private slots:
    void deprecatedUiAgent()
    {
        RuntimeProbe probe = RuntimeProbe::native();
        probe.buildNumber = [](const QString &) { return std::optional<int>(13368); };
        probe.supportedFlags = [](const QString &) {
            return std::optional<QSet<QString>>{QSet<QString>{QStringLiteral("-m"), QStringLiteral("--ui-agent")}};
        };
        const QStringList cmd{QStringLiteral("llama-server"), QStringLiteral("-m"), QStringLiteral("model.gguf"),
                              QStringLiteral("--ui-agent")};
        probe.versionOutput = [](const QString &) { return QStringLiteral("version: 1.1.1 (build 13368)"); };
        QCOMPARE(prepareCommandForBinary(cmd, probe).first, cmd);
        probe.versionOutput = [](const QString &) { return QStringLiteral("version: 1.2.0 (build 13368)"); };
        const auto [adapted, notes] = prepareCommandForBinary(cmd, probe);
        QCOMPARE(adapted, cmd.mid(0, 3));
        QVERIFY(notes.join(QLatin1Char(' ')).contains(QStringLiteral("--ui-agent omitted")));
    }

    void prepare()
    {
        const Json &g = golden();
        for (const auto &c : g["prepare"]) {
            const auto probe = probeFor(g["runtimes"][c["runtime"].get<size_t>()]);
            const QStringList cmd = list(g["commands"][c["command"].get<size_t>()]);
            try {
                const auto [out, notes] = prepareCommandForBinary(cmd, probe);
                QVERIFY2(!c.contains("raises"), c.dump().c_str());
                QVERIFY2(toJson(out) == c["out"], (c.dump() + "\nactual " + toJson(out).dump()).c_str());
                QVERIFY2(toJson(notes) == c["notes"], (c.dump() + "\nactual " + toJson(notes).dump()).c_str());
            } catch (const LoadFlagError &e) {
                QVERIFY2(c.contains("raises") && c["msg"].get<std::string>() == e.what(), c.dump().c_str());
            }
        }
        for (const auto &c : g["gemma_ik"]) {
            const auto probe = probeFor(g["runtimes"][c["runtime"].get<size_t>()]);
            QCOMPARE(gemmaDraftNeedsIkFork(py::q(c["name"].get<std::string>()), c["use"].get<bool>(),
                                           QStringLiteral("llama-server"), probe),
                     c["result"].get<bool>());
        }
    }

    void normalize()
    {
        for (const auto &c : golden()["normalize"]) {
            try {
                const auto [out, notes] = normalizeLegacyLoadFlags(list(c["args"]));
                QVERIFY2(!c.contains("raises"), c.dump().c_str());
                QVERIFY2(toJson(out) == c["out"] && toJson(notes) == c["notes"], c.dump().c_str());
            } catch (const LoadFlagError &e) {
                QVERIFY2(c.contains("raises") && c["raises"].get<std::string>() == e.what(), c.dump().c_str());
            }
        }
    }

    void helpers()
    {
        const Json &g = golden();
        QList<hardware::GpuInfo> gpus;
        for (const auto &x : g["gpus"]) {
            hardware::GpuInfo gi;
            gi.name = py::q(x["name"].get<std::string>());
            gpus << gi;
        }
        for (const auto &c : g["gpu_match"]) {
            const auto r = matchGpuByToken(py::q(c["token"].get<std::string>()), gpus);
            const Json got = r ? Json(*r) : Json(nullptr);
            QVERIFY2(got == c["result"], c.dump().c_str());
        }
        for (const auto &c : g["params"])
            QVERIFY2(extractParamsBillion(py::q(c["name"].get<std::string>())) == c["result"].get<double>(), c.dump().c_str());
        for (const auto &c : g["kv_f16"])
            QCOMPARE(kvPerTokenMbF16(c["p"].get<double>()), c["result"].get<double>());
    }
};

QTEST_GUILESS_MAIN(AdaptParityTest)
#include "test_adapt.moc"
