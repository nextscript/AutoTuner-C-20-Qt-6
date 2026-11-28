// Parity of buildCommand / buildDiffusionCommand / buildDiffusionServerCommand
// against golden/command.json.

#include "tuning/CommandAdapt.h"
#include "tuning/CommandBuilder.h"

#include <QFile>
#include <QTest>

using namespace autotuner;
using namespace autotuner::tuning;

namespace {

const Json &golden()
{
    static Json data = [] {
        QFile f(QStringLiteral(AUTOTUNER_TEST_FIXTURES "/golden/command.json"));
        if (!f.open(QIODevice::ReadOnly))
            qFatal("missing command.json");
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
            out << QString::fromStdString(py::str(s));
    return out;
}

std::optional<gguf::ModelEntry> entry(const Json &spec)
{
    if (spec.is_null())
        return std::nullopt;
    gguf::ModelEntry m;
    m.name = py::q(spec["name"].get<std::string>());
    m.path = m.name + QStringLiteral(".gguf");
    m.group = QStringLiteral(".");
    m.sizeBytes = 1024LL * 1024 * 1024;
    m.metadata = spec["md"];
    if (spec.contains("mmproj"))
        m.mmproj = py::q(spec["mmproj"].get<std::string>());
    return m;
}

profiles::ModelProfile profileOf(const Json &spec)
{
    profiles::ModelProfile p;
    p.displayName = py::q(spec["display_name"].get<std::string>());
    p.patterns = strList(spec.value("patterns", Json::array()));
    p.sampling = spec.value("sampling", Json::object());
    p.extraArgs = strList(spec.value("extra_args", Json::array()));
    p.runtimeBlockReason = py::q(spec.value("runtime_block_reason", std::string()));
    p.ngramMethod = py::q(spec.value("ngram_method", std::string("ngram-mod")));
    p.ngramNMatch = spec.value("ngram_n_match", 24LL);
    p.ngramNMin = spec.value("ngram_n_min", 48LL);
    p.ngramNMax = spec.value("ngram_n_max", 64LL);
    p.ngramK4vSizeN = spec.value("ngram_k4v_size_n", 16LL);
    p.ngramK4vSizeM = spec.value("ngram_k4v_size_m", 24LL);
    p.ngramK4vMinHits = spec.value("ngram_k4v_min_hits", 1LL);
    p.draftMax = spec.value("draft_max", 16LL);
    p.draftPMin = spec.value("draft_p_min", 0.75);
    p.diffusion = spec.value("diffusion", Json::object());
    return p;
}

RuntimeProbe probe()
{
    RuntimeProbe p = RuntimeProbe::native();
    p.buildNumber = [](const QString &binary) -> std::optional<int> {
        const Json &rt = golden()["runtimes"];
        const std::string key = binary.toStdString();
        if (!rt.contains(key) || rt[key]["build"].is_null())
            return std::nullopt;
        return rt[key]["build"].get<int>();
    };
    p.supportedFlags = [](const QString &binary) -> std::optional<QSet<QString>> {
        const Json &rt = golden()["runtimes"];
        const std::string key = binary.toStdString();
        if (!rt.contains(key) || rt[key]["flags"].is_null())
            return std::nullopt;
        QSet<QString> out;
        for (const auto &f : rt[key]["flags"])
            out.insert(py::q(f.get<std::string>()));
        return out;
    };
    return p;
}

Json toJson(const QStringList &l)
{
    Json a = Json::array();
    for (const QString &s : l)
        a.push_back(s.toStdString());
    return a;
}

// Runs fn and returns {"out": [...]} or {"raises": [type, message]}.
template <typename Fn>
Json capture(Fn fn)
{
    Json r = Json::object();
    try {
        r["out"] = toJson(fn());
    } catch (const std::out_of_range &e) {
        r["raises"] = Json::array({"KeyError", e.what()});
    } catch (const std::invalid_argument &e) { // CommandBuildError, LoadFlagError
        r["raises"] = Json::array({"ValueError", e.what()});
    }
    return r;
}

std::string diff(const Json &got, const Json &c)
{
    if (c.contains("out"))
        return got.contains("out") && got["out"] == c["out"] ? std::string() : got.dump();
    return got.contains("raises") && got["raises"] == c["raises"] ? std::string() : got.dump();
}

} // namespace

class CommandParityTest : public QObject {
    Q_OBJECT
private slots:
    void buildCommandCases()
    {
        const Json &g = golden();
        const RuntimeProbe pr = probe();
        int n = 0;
        for (const auto &c : g["cases"]) {
            const auto model = entry(g["models"][c["model"].get<std::string>()]);
            const TunedConfig cfg = TunedConfig::fromJson(g["configs"][c["config"].get<std::string>()]);
            const auto prof = profileOf(g["profiles"][c["profile"].get<std::string>()]);
            const Json &o = g["options"][c["options"].get<std::string>()];
            BuildCommandOptions opt;
            opt.draftModel = entry(g["drafts"][c["draft"].get<std::string>()]);
            opt.serverBinary = py::q(c["runtime"].get<std::string>());
            if (o.contains("host"))
                opt.host = py::q(o["host"].get<std::string>());
            if (o.contains("port"))
                opt.port = o["port"].get<int>();
            if (o.contains("extra_args"))
                opt.extraArgs = strList(o["extra_args"]);
            opt.enableSpeculative = o.value("enable_speculative", true);
            opt.enableNgram = o.value("enable_ngram", false);
            opt.enablePromptCache = o.value("enable_prompt_cache", true);
            if (o.contains("prompt_cache_ram_mib"))
                opt.promptCacheRamMib = o["prompt_cache_ram_mib"].get<long long>();
            if (o.contains("enable_metrics"))
                opt.enableMetrics = o["enable_metrics"].get<bool>();
            if (o.contains("enable_slots_api"))
                opt.enableSlotsApi = o["enable_slots_api"].get<bool>();
            const Json got = capture([&] { return buildCommand(*model, cfg, prof, opt, pr); });
            Json meta = c;
            meta.erase("out");
            const std::string d = diff(got, c);
            QVERIFY2(d.empty(), (meta.dump() + "\n  expected " + (c.contains("out") ? c["out"].dump() : c["raises"].dump())
                                 + "\n  got      " + d)
                                    .c_str());
            ++n;
        }
        QVERIFY(n > 7000);
    }

    void diffusionCases()
    {
        const Json &g = golden();
        for (const auto &c : g["diffusion"]) {
            const auto model = entry(g["models"][c["model"].get<std::string>()]);
            const std::string ck = c["config"].get<std::string>();
            const std::string pk = c["profile"].get<std::string>();
            const TunedConfig cfg = TunedConfig::fromJson(g["configs"][ck]);
            const auto prof = profileOf(g["profiles"][pk]);
            Json got;
            if (c["kind"] == "cli") {
                QStringList notes;
                got = capture([&] {
                    return buildDiffusionCommand(*model, cfg, prof, QStringLiteral("llama-diffusion-cli"),
                                                 ck == "rich" ? QStringLiteral("Hi") : QString(),
                                                 pk == "diff" ? std::optional<QStringList>(QStringList{"-s", "1"})
                                                              : std::nullopt,
                                                 &notes);
                });
            } else {
                got = capture([&] {
                    return buildDiffusionServerCommand(
                        *model, cfg, prof, QStringLiteral("llama-diffusion-gemma-server"), QStringLiteral("127.0.0.1"),
                        8080, ck == "rich" ? QStringLiteral("dg") : QString(),
                        pk == "diff" ? std::optional<QStringList>(QStringList{"--api-key", "k"}) : std::nullopt,
                        ck == "noflash" ? std::optional<bool>(false) : std::nullopt,
                        ck == "noflash" ? std::optional<bool>(true) : std::nullopt);
                });
            }
            const std::string d = diff(got, c);
            QVERIFY2(d.empty(), (c.dump() + "\n  got " + d).c_str());
        }
    }

    void algorithm()
    {
        for (const auto &c : golden()["algorithm"]) {
            const auto v = diffusionAlgorithmValue(c["in"]);
            const Json got = v ? Json(*v) : Json(nullptr);
            QVERIFY2(got == c["out"], (c.dump() + " got " + got.dump()).c_str());
        }
    }
};

QTEST_GUILESS_MAIN(CommandParityTest)
#include "test_command.moc"
