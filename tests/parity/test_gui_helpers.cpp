// Parity of GUI-side pure helpers against golden/gui.json.

#include "gguf/MetadataCache.h"
#include "gui/BenchmarkPlan.h"
#include "gui/ExpertPanel.h"
#include "gui/GuiCommon.h"
#include "gui/ThemeEditorDialog.h"
#include "gui/SingleInstance.h"
#include "gui/StartupManager.h"

#include <QDir>
#include <QFile>
#include <QColor>
#include <QTest>

#include <cmath>

using namespace autotuner;
using namespace autotuner::gui;

namespace {

const Json &golden()
{
    static Json data = [] {
        QFile f(QStringLiteral(AUTOTUNER_TEST_FIXTURES "/golden/gui.json"));
        if (!f.open(QIODevice::ReadOnly))
            qFatal("missing gui.json");
        const QByteArray b = f.readAll();
        return Json::parse(b.constData(), b.constData() + b.size());
    }();
    return data;
}

QString q(const Json &v)
{
    return QString::fromStdString(v.get<std::string>());
}

QStringList list(const Json &v)
{
    QStringList out;
    for (const auto &s : v)
        out << q(s);
    return out;
}

} // namespace

class GuiHelpersTest : public QObject {
    Q_OBJECT
private slots:
    void instanceKeys()
    {
#ifndef Q_OS_WIN
        QSKIP("golden keys were computed with Windows path normalisation");
#endif
        qputenv("LOGNAME", golden()["user"].get<std::string>().c_str());
        for (const auto &c : golden()["instance_keys"])
            QCOMPARE(instanceKey(q(c["dir"])), q(c["key"]));
    }

    void commandLines()
    {
        for (const auto &c : golden()["list2cmdline"])
            QCOMPARE(startup::list2cmdline(list(c["args"])), q(c["out"]));
        for (const auto &c : golden()["desktop"])
            QCOMPARE(startup::linuxExecLine(list(c["args"])), q(c["out"]));
    }

    void reasoningExtras()
    {
        QVERIFY(golden()["reasoning_extras"].size() > 10);
        for (const auto &c : golden()["reasoning_extras"]) {
            const ParsedReasoning r = parseReasoningFromExtras(list(c["extras"]));
            QCOMPARE(r.reasoning, q(c["reasoning"]));
            QCOMPARE(r.budget, c["budget"].get<int>());
            QCOMPARE(r.leftover, list(c["leftover"]));
        }
        QVERIFY(golden()["modeled_extras"].size() >= 5);
        for (const auto &c : golden()["modeled_extras"]) {
            const ParsedReasoning r = parseReasoningFromExtras(list(c["in"]));
            QCOMPARE(r.reasoning, q(c["reasoning"]));
            QCOMPARE(r.budget, c["budget"].get<int>());
            const ParsedModeledValues m = parseModeledValueExtras(r.leftover);
            QCOMPARE(m.reasoningFormat, q(c["format"]));
            QCOMPARE(m.sleepIdleSeconds, c["sleep"].get<int>());
            QCOMPARE(m.specDraftSampling, q(c["sampling"]));
            QCOMPARE(m.specDraftNUbatch, c["ubatch"].get<int>());
            QCOMPARE(m.leftover, list(c["leftover"]));
        }
    }

    void themeEditorHelpers()
    {
        const Json &g = golden()["theme"];
        for (const auto &c : g["labels"])
            QCOMPARE(themeRoleLabel(q(c["role"])), q(c["out"]));
        for (const auto &c : g["swatch"]) {
            const QColor color(q(c["color"]));
            QCOMPARE(swatchTextColor(color), q(c["out"]));
            QVERIFY(std::abs(relativeLuminance(color) - c["lum"].get<double>()) < 1e-9);
        }
        for (const auto &c : g["replace_ids"]) {
            themes::ThemeDefinition original, edited;
            original.source = q(c["source"]);
            original.id = q(c["id"]);
            edited.id = q(c["edited"]);
            edited.source = QStringLiteral("user");
            QCOMPARE(themeReplaceId(original, edited), q(c["out"]));
        }
        for (const auto &c : g["copies"]) {
            themes::ThemeDefinition t;
            t.source = q(c["source"]);
            t.id = q(c["id"]);
            t.name = q(c["name"]);
            const auto copy = editableThemeCopy(t);
            QCOMPARE(copy.id, q(c["out_id"]));
            QCOMPARE(copy.name, q(c["out_name"]));
            QCOMPARE(copy.source, q(c["out_source"]));
        }
    }

    void names()
    {
        for (const auto &c : golden()["clean_names"])
            QCOMPARE(cleanModelName(q(c["name"])), q(c["out"]));
        for (const auto &c : golden()["gpu_labels"])
            QCOMPARE(gpuShortLabel(q(c["name"])), q(c["out"]));
    }

    void benchmarkPlanning()
    {
#ifndef Q_OS_WIN
        QSKIP("golden plan uses Windows runtime paths");
#endif
        const Json &g = golden()["benchmark_plan"];
        auto systemOf = [&g](const std::string &key) {
            const Json &s = g["systems"][key];
            hardware::SystemInfo sys;
            sys.osName = q(s["os_name"]);
            sys.cpuName = q(s["cpu_name"]);
            sys.cpuCoresPhysical = s["cpu_cores_physical"].get<int>();
            sys.cpuCoresLogical = s["cpu_cores_logical"].get<int>();
            sys.totalRamGb = s["total_ram_gb"].get<double>();
            sys.freeRamGb = s["free_ram_gb"].get<double>();
            for (const auto &gj : s["gpus"]) {
                hardware::GpuInfo gpu;
                gpu.name = q(gj["name"]);
                gpu.totalVramMb = gj["total_vram_mb"].get<long long>();
                gpu.freeVramMb = gj["free_vram_mb"].get<long long>();
                if (!gj["runtime_backend"].is_null())
                    gpu.runtimeBackend = q(gj["runtime_backend"]);
                if (!gj["runtime_device"].is_null())
                    gpu.runtimeDevice = q(gj["runtime_device"]);
                sys.gpus.append(gpu);
            }
            return sys;
        };
        int n = 0;
        for (const auto &c : g["backend_keys"]) {
            QVERIFY2(benchmarkBackendKey(q(c["runtime"]), systemOf(c["system"].get<std::string>()), q(c["build_name"]))
                         == q(c["out"]),
                     c.dump().c_str());
            ++n;
        }
        QVERIFY(n > 100);
        // {REPO} stands for a checkout that contains README.md.
        const QString repo = QDir::fromNativeSeparators(QStringLiteral(AUTOTUNER_SOURCE_DIR));
        for (const auto &c : g["fingerprints"]) {
            QString runtime = q(c["runtime"]);
            runtime.replace(QStringLiteral("{REPO}"), repo);
            const auto cfg = tuning::TunedConfig::fromJson(g["configs"][c["config"].get<std::string>()]);
            const std::optional<int> build = c["build"].is_null() ? std::nullopt : std::optional<int>(c["build"].get<int>());
            Json got = benchmarkEnvironmentFingerprint(runtime, build, systemOf(c["system"].get<std::string>()), cfg);
            QString path = q(got["runtime_path"]);
            for (const QString &variant : {QDir::toNativeSeparators(repo), QDir::toNativeSeparators(repo).toLower(), repo,
                                           repo.toLower()})
                path.replace(variant, QStringLiteral("{REPO}"));
            got["runtime_path"] = path.replace(QLatin1Char('\\'), QLatin1Char('/')).toStdString();
            Json want = c["out"];
            if (q(c["runtime"]).startsWith(QStringLiteral("{REPO}"))) {
                // Size/mtime of the checked-out file are machine specific.
                qint64 size = 0;
                long long mtime = 0;
                QVERIFY(gguf::statSignature(runtime, &size, &mtime));
                want["runtime_size"] = size;
                want["runtime_mtime_ns"] = mtime;
            }
            QVERIFY2(jsonEqualUnordered(got, want), (c["runtime"].dump() + c["config"].dump() + "\n  expected "
                                                      + want.dump() + "\n  got      " + got.dump())
                                                         .c_str());
            QVERIFY2(got.dump() == want.dump(), "key order"); // also identical layout
        }
        for (const auto &c : g["limits"]) {
            const auto l = benchmarkLimitsForWorkload(q(c["type"]), c["fraction"].get<double>());
            const Json &w = c["out"];
            QVERIFY(l.maxCandidates == w["max_candidates"].get<int>());
            QVERIFY(l.confirmationRuns == w["confirmation_runs"].get<int>());
            QVERIFY(l.samplesPerCandidate == w["samples_per_candidate"].get<int>());
            QVERIFY(l.totalTimeoutS == w["total_timeout_s"].get<double>());
            QVERIFY(l.generatedTokens == w["generated_tokens"].get<int>());
            QVERIFY(l.minPromptTokens == w["min_prompt_tokens"].get<int>());
            QVERIFY(l.maxPromptTokens.has_value() == !w["max_prompt_tokens"].is_null());
            if (l.maxPromptTokens)
                QVERIFY(*l.maxPromptTokens == w["max_prompt_tokens"].get<long long>());
            QVERIFY(l.promptContextFraction == w["prompt_context_fraction"].get<double>());
            QVERIFY(l.maxDraftTokens == w["max_draft_tokens"].get<int>());
        }
        for (const auto &c : g["snapshots"]) {
            const auto cfg = tuning::TunedConfig::fromJson(g["configs"][c["config"].get<std::string>()]);
            Json got = benchmarkSnapshot(cfg, c["validated"].get<bool>());
            got.erase("saved_at");
            QVERIFY2(got == c["out"], (c["config"].dump() + "\n  expected " + c["out"].dump() + "\n  got      " + got.dump())
                                          .c_str());
        }
    }
};

QTEST_GUILESS_MAIN(GuiHelpersTest)
#include "test_gui_helpers.moc"
