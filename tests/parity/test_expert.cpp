// Parity of the Expert value helpers (tuning/ExpertValues) against
// golden/expert.json produced from the unmodified qt_launcher.py.

#include "tuning/CommandFlags.h"
#include "tuning/ExpertValues.h"

#include <QFile>
#include <QTest>

#include <cmath>
#include <functional>

using namespace autotuner;
using namespace autotuner::tuning;

namespace {

const Json &golden()
{
    static Json data = [] {
        QFile f(QStringLiteral(AUTOTUNER_TEST_FIXTURES "/golden/expert.json"));
        if (!f.open(QIODevice::ReadOnly))
            qFatal("missing expert.json");
        const QByteArray b = f.readAll();
        return Json::parse(b.constData(), b.constData() + b.size());
    }();
    return data;
}

bool sameJson(const Json &a, const Json &b, const std::string &path, std::string *where)
{
    if (a.is_number() && b.is_number()) {
        const double x = a.get<double>(), y = b.get<double>();
        if (x == y || std::fabs(x - y) <= 1e-9 * std::max(1.0, std::fabs(y)))
            return true;
        *where = path + ": " + a.dump() + " != " + b.dump();
        return false;
    }
    if (a.type() != b.type() || (!a.is_structured() && a != b)) {
        *where = path + ": " + a.dump() + " != " + b.dump();
        return false;
    }
    if (a.is_object()) {
        if (a.size() != b.size()) {
            *where = path + ": keys " + a.dump() + " vs " + b.dump();
            return false;
        }
        for (auto it = b.begin(); it != b.end(); ++it)
            if (!a.contains(it.key()) || !sameJson(a[it.key()], it.value(), path + "." + it.key(), where))
                return where->empty() ? (*where = path + "." + it.key() + " missing", false) : false;
    } else if (a.is_array()) {
        if (a.size() != b.size()) {
            *where = path + ": " + a.dump() + " != " + b.dump();
            return false;
        }
        for (size_t i = 0; i < a.size(); ++i)
            if (!sameJson(a[i], b[i], path + "[" + std::to_string(i) + "]", where))
                return false;
    }
    return true;
}

Json qlist(const QStringList &l)
{
    Json a = Json::array();
    for (const QString &s : l)
        a.push_back(s.toStdString());
    return a;
}

void check(const Json &c, const std::function<Json()> &fn)
{
    Json got;
    bool raised = false;
    try {
        got = fn();
    } catch (const std::exception &) {
        raised = true;
    }
    if (c.contains("raises")) {
        QVERIFY2(raised, (c.dump() + " expected an exception, got " + got.dump()).c_str());
        return;
    }
    QVERIFY2(!raised, (c.dump() + " raised").c_str());
    std::string where;
    QVERIFY2(sameJson(got, c["out"], "out", &where), (c.dump() + "\n  " + where).c_str());
}

} // namespace

class ExpertParityTest : public QObject {
    Q_OBJECT
private slots:
    void applyAndManual()
    {
        const Json &g = golden();
        // AUTOTUNER_EXPERT_DUMP=<file>: write the apply/manual cases with the native
        // results instead of failing, to review a deliberate behaviour change.
        const QString dumpPath = qEnvironmentVariable("AUTOTUNER_EXPERT_DUMP");
        if (!dumpPath.isEmpty()) {
            Json out = Json::object();
            for (const char *part : {"apply", "manual"}) {
                Json cases = g[part];
                for (auto &c : cases) {
                    const TunedConfig base = TunedConfig::fromJson(g["bases"][c["base"].get<std::string>()]);
                    try {
                        TunedConfig cfg = base;
                        c["out"] = std::string(part) == "apply" ? applyExpertValues(cfg, c["vals"]).toJson()
                                                                : expertCfgFromValues(base, c["vals"]).toJson();
                    } catch (const std::exception &) {
                        c.erase("out");
                        c["raises"] = true;
                    }
                }
                out[part] = cases;
            }
            QFile f(dumpPath);
            QVERIFY(f.open(QIODevice::WriteOnly));
            f.write(QByteArray::fromStdString(out.dump()));
            return;
        }
        for (const auto &c : g["apply"])
            check(c, [&] {
                TunedConfig cfg = TunedConfig::fromJson(g["bases"][c["base"].get<std::string>()]);
                return applyExpertValues(cfg, c["vals"]).toJson();
            });
        for (const auto &c : g["manual"])
            check(c, [&] {
                const TunedConfig base = TunedConfig::fromJson(g["bases"][c["base"].get<std::string>()]);
                return expertCfgFromValues(base, c["vals"]).toJson();
            });
        for (const auto &c : g["load_mode"])
            check(c, [&] {
                const TunedConfig base = TunedConfig::fromJson(g["bases"][c["base"].get<std::string>()]);
                return Json(expertLoadModeFromValues(base, c["vals"]).toStdString());
            });
    }

    void helpers()
    {
        const Json &g = golden();
        for (const auto &c : g["sampling"])
            check(c, [&] { return expertSamplingFromValues(c["vals"]); });
        for (const auto &c : g["extras"])
            check(c, [&] { return qlist(expertExtrasFromValues(c["vals"])); });
        for (const auto &c : g["reasoning"])
            check(c, [&] {
                return qlist(c.contains("f") ? reasoningFlagsFromValues(c["r"], c["b"], c["f"])
                                             : reasoningFlagsFromValues(c["r"], c["b"]));
            });
        QVERIFY(g["split"].size() > 5);
        for (const auto &c : g["split"])
            check(c, [&] { return qlist(splitExtraCliFlags(QString::fromStdString(c["in"].get<std::string>()))); });
        QVERIFY(g["format"].size() > 5);
        for (const auto &c : g["format"])
            check(c, [&] {
                QStringList in;
                for (const auto &t : c["in"])
                    in << QString::fromStdString(t.get<std::string>());
                return Json(formatExtraCliFlags(in).toStdString());
            });
        QVERIFY(g["help"].size() >= 3);
        for (const auto &c : g["help"])
            check(c, [&] {
                Json out = Json::array();
                for (const auto &o : parseServerHelpOptions(QString::fromStdString(c["in"].get<std::string>()))) {
                    Json j = Json::object();
                    j["section"] = o.section.toStdString();
                    j["flags"] = qlist(o.flags);
                    j["value_hint"] = o.valueHint.toStdString();
                    j["description"] = o.description.toStdString();
                    j["is_removed"] = o.isRemoved;
                    j["primary"] = o.primaryFlag().toStdString();
                    j["takes_value"] = o.takesValue();
                    out.push_back(j);
                }
                return out;
            });
        for (const auto &c : g["pins"])
            check(c, [&] { return expertCascadingPins(c["snap"]); });
        for (const auto &c : g["turbo"])
            check(c, [&] {
                return Json(isTurboKvType(c["v"].is_null() ? QString() : QString::fromStdString(c["v"].get<std::string>())));
            });
    }
};

QTEST_GUILESS_MAIN(ExpertParityTest)
#include "test_expert.moc"
