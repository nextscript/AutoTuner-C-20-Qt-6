// Parity of the launch preflight against golden/preflight.json.

#include "gguf/ModelEntry.h"
#include "profiles/ModelProfile.h"
#include "tuning/Preflight.h"

#include <QFile>
#include <QFileInfo>
#include <QTest>

using namespace autotuner;
using namespace autotuner::tuning;

namespace {

const Json &golden()
{
    static Json data = [] {
        QFile f(QStringLiteral(AUTOTUNER_TEST_FIXTURES "/golden/preflight.json"));
        if (!f.open(QIODevice::ReadOnly))
            qFatal("missing preflight.json");
        const QByteArray b = f.readAll();
        return Json::parse(b.constData(), b.constData() + b.size());
    }();
    return data;
}

std::optional<gguf::ModelEntry> entry(const Json &spec)
{
    if (spec.is_null())
        return std::nullopt;
    gguf::ModelEntry e;
    e.name = py::q(spec["name"].get<std::string>());
    e.path = QStringLiteral("/models/") + e.name + QStringLiteral(".gguf");
    e.group = QStringLiteral(".");
    e.sizeBytes = 1000;
    e.metadata = spec["md"];
    if (spec.contains("mmproj"))
        e.mmproj = QStringLiteral("/models/") + py::q(spec["mmproj"].get<std::string>());
    e.partPaths = {e.path};
    if (spec.contains("ple_shard"))
        e.pleShard = QStringLiteral("/models/") + py::q(spec["ple_shard"].get<std::string>());
    return e;
}

RuntimeProbe probeFor(const Json &rt)
{
    RuntimeProbe p;
    const std::optional<int> build = rt["build"].is_null() ? std::nullopt : std::optional<int>(rt["build"].get<int>());
    // Either one answer for every marker query, or the list of markers the runtime carries.
    const bool allMarkers = rt["markers"].is_boolean() && rt["markers"].get<bool>();
    QStringList present;
    if (rt["markers"].is_array())
        for (const auto &m : rt["markers"])
            present << py::q(m.get<std::string>());
    const bool listed = rt["markers"].is_array();
    const QString version = py::q(rt["version"].get<std::string>());
    p.buildNumber = [build](const QString &) { return build; };
    p.versionOutput = [version](const QString &) { return version; };
    p.hasMarkers = [allMarkers, listed, present](const QString &, const QStringList &markers) {
        if (!listed)
            return allMarkers;
        for (const QString &m : markers)
            if (!present.contains(m.trimmed().toLower()))
                return false;
        return true;
    };
    p.readMetadata = [](const QString &path) {
        const std::string name = py::s(QFileInfo(path).fileName());
        const Json &side = golden()["side_metadata"];
        return side.contains(name) ? side[name] : Json::object();
    };
    return p;
}

Json triple(const PreflightResult &r)
{
    return Json::array({r.allowed, py::s(r.message), r.detected ? Json(*r.detected) : Json(nullptr)});
}

QStringList strings(const Json &arr)
{
    QStringList out;
    for (const auto &x : arr)
        out << py::q(x.get<std::string>());
    return out;
}

} // namespace

class PreflightParityTest : public QObject {
    Q_OBJECT
private slots:
    void modelChecks()
    {
        for (const auto &c : golden()["model_checks"]) {
            const auto model = entry(golden()["models"][c["model"].get<std::string>()]);
            const auto probe = probeFor(golden()["runtimes"][c["runtime"].get<size_t>()]);
            const Json got = triple(checkModelBuild(*model, QStringLiteral("llama-server"), probe));
            QVERIFY2(got == c["result"], (c.dump() + "\nactual " + got.dump()).c_str());
        }
    }

    void draftChecks()
    {
        const Json &g = golden();
        for (const auto &c : g["draft_checks"]) {
            const auto draft = entry(g["drafts"][c["draft"].get<std::string>()]);
            const std::string t = c["target"].get<std::string>();
            std::optional<gguf::ModelEntry> target;
            if (t == "qwen35")
                target = entry(g["target_qwen35"]);
            else if (t == "kimi")
                target = entry(g["models"]["kimi-k3"]);
            else if (t == "escha")
                target = entry(g["models"]["escha-dense"]);
            else if (t == "blocks")
                target = entry(g["target_blocks"]);
            else if (t == "qwen4")
                target = entry(g["models"]["qwen4-name"]);
            const auto probe = probeFor(g["runtimes"][c["runtime"].get<size_t>()]);
            const Json got = triple(checkDraftModelBuild(draft ? &*draft : nullptr, QStringLiteral("llama-server"),
                                                         target ? &*target : nullptr, probe));
            QVERIFY2(got == c["result"], (c.dump() + "\nactual " + got.dump()).c_str());
        }
    }

    void profileChecks()
    {
        const Json &g = golden();
        for (const auto &c : g["profile_checks"]) {
            const Json &ps = g["profiles"][c["profile"].get<size_t>()];
            profiles::ModelProfile p;
            p.displayName = py::q(ps["display_name"].get<std::string>());
            p.minLlamaBuild = ps["min_llama_build"].get<long long>();
            p.requiredRuntimeMarkers = strings(ps["required_runtime_markers"]);
            p.runtimeBlockReason = py::q(ps["runtime_block_reason"].get<std::string>());
            const auto probe = probeFor(g["runtimes"][c["runtime"].get<size_t>()]);
            const Json got = triple(checkProfileBuild(p, QStringLiteral("llama-server"), probe));
            QVERIFY2(got == c["result"], (c.dump() + "\nactual " + got.dump()).c_str());
        }
    }

    void helpers()
    {
        const Json &g = golden();
        for (const auto &c : g["helpers"]) {
            const auto model = entry(g["models"][c["model"].get<std::string>()]);
            const Json &rt = g["runtimes"][c["runtime"].get<size_t>()];
            const std::optional<int> build = rt["build"].is_null() ? std::nullopt : std::optional<int>(rt["build"].get<int>());
            Json kol = Json::array();
            for (const QString &s : kolibriMainlineOverrides(*model, build))
                kol.push_back(py::s(s));
            QVERIFY2(kol == c["kolibri"], (c.dump() + " " + kol.dump()).c_str());
            QCOMPARE(py::s(decisionModelType(*model)), c["decision"].get<std::string>());
            QCOMPARE(singleBatchPromptTokens(*model), c["single_batch"].get<int>());
            QCOMPARE(isEschaModel(&*model), c["escha"].get<bool>());
            QCOMPARE(py::s(modelRuntimeBlockReason(*model)), c["block_reason"].get<std::string>());
            QCOMPARE(isKolibri11Model(*model), c["kolibri11"].get<bool>());
            QCOMPARE(isOfficialQwen4Model(*model), c["official_qwen4"].get<bool>());
            QCOMPARE(isEncDecModel(*model), c["enc_dec"].get<bool>());
            const std::pair<const char *, int> combos[] = {{"hip", 99}, {"HIP ", 1}, {"hip", 0},
                                                           {"vulkan", 99}, {"cuda", 99}, {"cpu", 0}};
            Json hip = Json::array();
            for (const auto &[backend, ngl] : combos)
                hip.push_back(qwen4HipDisableGraphsNeeded(*model, QString::fromLatin1(backend), ngl));
            QVERIFY2(hip == c["hip_graphs"], (c.dump() + " " + hip.dump()).c_str());
        }
        for (const auto &c : g["draft_n_max"]) {
            profiles::ModelProfile p;
            p.draftMax = c["draft_max"].get<long long>();
            const auto draft = entry(g["drafts"][c["draft"].get<std::string>()]);
            const std::optional<long long> forced =
                c["forced"].is_null() ? std::nullopt : std::optional<long long>(c["forced"].get<long long>());
            QCOMPARE(resolveDraftNMax(p, draft ? &*draft : nullptr, forced), c["result"].get<int>());
        }
        for (const auto &c : g["p_min"]) {
            profiles::ModelProfile p;
            p.draftPMin = c["value"].get<double>();
            QCOMPARE(profileDraftPMin(p), c["result"].get<double>());
        }
    }
};

QTEST_GUILESS_MAIN(PreflightParityTest)
#include "test_preflight.moc"
