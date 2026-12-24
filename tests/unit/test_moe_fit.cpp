// llama.cpp's own MoE automatic (--moe-cache-fit): capability detection on a
// real process, reading the server's report, command generation with and
// without kept values, and saved configurations.

#include "llama/LlamaRuntime.h"
#include "tuning/CommandBuilder.h"
#include "tuning/CommandFlags.h"
#include "tuning/ExpertValues.h"
#include "tuning/MoeDiskCache.h"
#include "tuning/MoeFit.h"

#include <QFile>
#include <QFileInfo>
#include <QTemporaryDir>
#include <QTest>

#include <stdexcept>

using namespace autotuner;
using namespace autotuner::tuning;

namespace {

// As printed by b13449 for Qwen4-35B-A3B at 524288 tokens.
const QStringList kLog{
    QStringLiteral("0.06.337.380 I common_moe_cache_fit: MoE cache arguments, 18576 MiB of experts in the CPU:"),
    QStringLiteral("0.06.337.390 I common_moe_cache_fit: same as: -cmoe --moe-cache-mib 2910 --moe-cache-cpu-share 0.00 -lm none "
                   "-t 8 -tb 8 -ub 2048"),
    QStringLiteral("0.06.337.392 I common_moe_cache_fit: the cache holds 19% of the experts in the CPU: --moe-cache-cpu-share may "
                   "be faster on this machine, scripts/moe-cache-tune.py measures it (see docs/moe-cache.md)")};

const QSet<QString> kSupported{QStringLiteral("-m"),           QStringLiteral("--moe-cache-mib"), QStringLiteral("--moe-cache-fit"),
                               QStringLiteral("--fit-target"), QStringLiteral("--fit"),           QStringLiteral("--cache-ram"),
                               QStringLiteral("--n-cpu-moe"),  QStringLiteral("--load-mode")};

RuntimeProbe probeWith(const std::optional<QSet<QString>> &flags)
{
    RuntimeProbe p = RuntimeProbe::native();
    p.buildNumber = [](const QString &) { return std::optional<int>(13449); };
    p.supportedFlags = [flags](const QString &) { return flags; };
    return p;
}

TunedConfig moeConfig(const QString &mode)
{
    TunedConfig c;
    c.isMoe = true;
    c.ctx = 524288;
    c.ngl = 999;
    c.threads = 8;
    c.batchThreads = 16;
    c.batch = 2048;
    c.ubatch = 512;
    c.cacheK = c.cacheV = QStringLiteral("q4_0");
    c.flashAttn = true;
    c.nCpuMoe = 30;
    c.loadMode = QStringLiteral("none");
    c.moeCacheMode = mode;
    c.requestedMoeDeviceCacheMib = 6144;
    c.moeDeviceCacheSupported = true;
    c.moeDeviceCacheMib = 6144;
    c.sampling = Json{{"temperature", 0.7}, {"top_k", 40}, {"top_p", 0.9}, {"min_p", 0.05}, {"repeat_penalty", 1.05}};
    return c;
}

QStringList command(const TunedConfig &c, const std::optional<QSet<QString>> &flags = kSupported)
{
    gguf::ModelEntry m;
    m.name = QStringLiteral("moe");
    m.path = QStringLiteral("moe.gguf");
    m.metadata = Json{{"general.architecture", "qwen3moe"}, {"qwen3moe.block_count", 40}};
    profiles::ModelProfile p;
    BuildCommandOptions o;
    o.serverBinary = QStringLiteral("llama-server");
    return buildCommand(m, c, p, o, probeWith(flags));
}

QString valueOf(const QStringList &cmd, const char *flag)
{
    const qsizetype i = cmd.indexOf(QString::fromLatin1(flag));
    return i < 0 ? QString() : cmd.value(i + 1);
}

bool refused(const TunedConfig &c, const std::optional<QSet<QString>> &flags = kSupported)
{
    try {
        command(c, flags);
    } catch (const std::exception &) {
        return true;
    }
    return false;
}

} // namespace

class MoeFitTest : public QObject {
    Q_OBJECT
private slots:
    void readsTheReport()
    {
        const MoeFitReport r = parseMoeFitLog(QStringList{QStringLiteral("load: other line")} + kLog);
        QVERIFY(r.status == MoeFitReport::Status::Applied);
        const Json j = r.toJson();
        QCOMPARE(j["moe_device_cache"].get<long long>(), 2910LL);
        TunedConfig c = moeConfig(QStringLiteral("native"));
        applyMoeFitReport(c, r, 40);
        QCOMPARE(c.threads, 8LL);
        QCOMPARE(c.batchThreads, 8LL);
        QCOMPARE(c.ubatch, 2048LL);
        const MoeFitReport again = MoeFitReport::fromJson(Json::parse(j.dump()));
        QVERIFY(again.sameValues(r));
        // The same result twice is no contradiction.
        QVERIFY(parseMoeFitLog({kLog[1], kLog[1]}).status == MoeFitReport::Status::Applied);
    }

    void refusesDamagedReports_data()
    {
        QTest::addColumn<QString>("line");
        const QString head = QStringLiteral("common_moe_cache_fit: same as: ");
        QTest::newRow("more arguments") << head + QStringLiteral("-cmoe --moe-cache-mib 10 --moe-cache-cpu-share 0.00 -lm none -t 8 "
                                                                 "-tb 8 -ub 512 && del x");
        QTest::newRow("unknown mode") << head + QStringLiteral("--moe-cache-mib 10 --moe-cache-cpu-share 0.00 -lm magic -t 8 -tb 8 "
                                                               "-ub 512");
        QTest::newRow("huge cache") << head + QStringLiteral("--moe-cache-mib 999999999 --moe-cache-cpu-share 0.00 -lm none -t 8 "
                                                             "-tb 8 -ub 512");
        QTest::newRow("cut off") << head + QStringLiteral("-cmoe --moe-cache-mib 29");
        QTest::newRow("two results") << kLog[1] + QStringLiteral("\n") + QString(kLog[1]).replace(QStringLiteral("2910"), QStringLiteral("99"));
    }
    void refusesDamagedReports()
    {
        QFETCH(QString, line);
        const MoeFitReport r = parseMoeFitLog(line.split(QLatin1Char('\n')));
        QCOMPARE(int(r.status), int(MoeFitReport::Status::Invalid));
        TunedConfig c = moeConfig(QStringLiteral("native"));
        applyMoeFitReport(c, r, 40);
        QCOMPARE(c.batchThreads, 16LL);
        QCOMPARE(c.ubatch, 512LL);
    }

    void readsRefusalsAndSilence()
    {
        QCOMPARE(int(parseMoeFitLog({}).status), int(MoeFitReport::Status::Missing));
        const MoeFitReport no = parseMoeFitLog({QStringLiteral("W common_moe_cache_fit: the devices have no room for a MoE cache, "
                                                               "nothing is changed")});
        QCOMPARE(int(no.status), int(MoeFitReport::Status::Unchanged));
        QVERIFY(no.summary().contains(QLatin1String("no room")));
    }

    void nativeCommandLeavesTheManagedArgumentsOut()
    {
        const QStringList cmd = command(moeConfig(QStringLiteral("native")));
        QCOMPARE(cmd.count(QStringLiteral("--moe-cache-fit")), 1);
        for (const char *flag : {"-t", "-tb", "-b", "-ub", "--load-mode", "--n-cpu-moe", "--moe-cache-mib", "--moe-cache-host-mib", "-ot"})
            QVERIFY2(!cmd.contains(QString::fromLatin1(flag)), flag);
        // Not part of the automatic: unchanged.
        QCOMPARE(valueOf(cmd, "-c"), QStringLiteral("524288"));
        QCOMPARE(valueOf(cmd, "-ctk"), QStringLiteral("q4_0"));
        QCOMPARE(valueOf(cmd, "-ngl"), QStringLiteral("999"));
        // It is a switch: it takes no value.
        QVERIFY(!argFlagsWithValues().contains(QStringLiteral("--moe-cache-fit")));
    }

    void expertsStayInTheCpuAndVisionIsCounted()
    {
        TunedConfig c = moeConfig(QStringLiteral("native"));
        QVERIFY(command(c).contains(QStringLiteral("--cpu-moe")));
        QVERIFY(!command(c).contains(QStringLiteral("--fit-target")));
        c.visionVramGb = 1.0;
        QCOMPARE(valueOf(command(c), "--fit-target"), QStringLiteral("2048"));
        c.extraCliFlags = {QStringLiteral("--fit-target"), QStringLiteral("1280")};
        QCOMPARE(valueOf(command(c), "--fit-target"), QStringLiteral("1280"));
        c.nCpuMoe.reset(); // planned fully on the GPU
        QVERIFY(!command(c).contains(QStringLiteral("--cpu-moe")));
        const MoeFitReport r = parseMoeFitLog({QString(kLog[1]).remove(QStringLiteral("-cmoe "))}, true);
        QVERIFY(r.applied() && r.expertsInCpu);
    }

    void theExtraArgumentSelectsTheMode()
    {
        TunedConfig c = moeConfig(QStringLiteral("auto"));
        c.extraCliFlags = {QStringLiteral("--moe-cache-fit"), QStringLiteral("--verbose")};
        QVERIFY(adoptMoeFitArgument(c));
        QVERIFY(isNativeMoeMode(c.moeCacheMode));
        QCOMPARE(c.extraCliFlags, QStringList{QStringLiteral("--verbose")});
        const QStringList cmd = command(c);
        QCOMPARE(cmd.count(QStringLiteral("--moe-cache-fit")), 1);
        QVERIFY(!cmd.contains(QStringLiteral("-t")) && !cmd.contains(QStringLiteral("--n-cpu-moe")));
        QVERIFY(!adoptMoeFitArgument(c));
        TunedConfig manual = moeConfig(QStringLiteral("manual"));
        manual.extraCliFlags = {QStringLiteral("--moe-cache-fit")};
        QVERIFY(!adoptMoeFitArgument(manual));
    }

    void otherModesKeepTheirCommand()
    {
        for (const char *mode : {"auto", "manual", "off"}) {
            TunedConfig c = moeConfig(QString::fromLatin1(mode));
            if (QLatin1String(mode) == QLatin1String("off"))
                c.moeDeviceCacheMib = 0; // as the launch check leaves it
            const QStringList cmd = command(c);
            QSet<QString> older = kSupported;
            older.remove(QStringLiteral("--moe-cache-fit"));
            QCOMPARE(cmd, command(c, older));
            QVERIFY(!cmd.contains(QStringLiteral("--moe-cache-fit")));
            QCOMPARE(valueOf(cmd, "-t"), QStringLiteral("8"));
            QCOMPARE(valueOf(cmd, "-tb"), QStringLiteral("16"));
            QCOMPARE(valueOf(cmd, "-b"), QStringLiteral("2048"));
            QCOMPARE(valueOf(cmd, "-ub"), QStringLiteral("512"));
            QCOMPARE(valueOf(cmd, "--n-cpu-moe"), QStringLiteral("30"));
            QCOMPARE(valueOf(cmd, "--moe-cache-mib"), c.moeDeviceCacheMib ? QStringLiteral("6144") : QString());
        }
        // Dense models have nothing to fit.
        TunedConfig dense = moeConfig(QStringLiteral("native"));
        dense.isMoe = false;
        dense.moeDeviceCacheMib = 0;
        QVERIFY(!command(dense).contains(QStringLiteral("--moe-cache-fit")));
        QVERIFY(command(dense).contains(QStringLiteral("-t")));
    }

    void keptValuesArePassed()
    {
        TunedConfig c = moeConfig(QStringLiteral("native"));
        c.moeFitOverrides = {QStringLiteral("threads"), QStringLiteral("load_mode"), QStringLiteral("n_cpu_moe"),
                             QStringLiteral("moe_device_cache")};
        QStringList cmd = command(c);
        QCOMPARE(valueOf(cmd, "-t"), QStringLiteral("8"));
        QCOMPARE(valueOf(cmd, "--load-mode"), QStringLiteral("none"));
        QCOMPARE(valueOf(cmd, "--n-cpu-moe"), QStringLiteral("30"));
        QCOMPARE(valueOf(cmd, "--moe-cache-mib"), QStringLiteral("6144"));
        QVERIFY(!cmd.contains(QStringLiteral("-tb")) && !cmd.contains(QStringLiteral("-ub")));
        c.loadMode = QStringLiteral("auto");
        QCOMPARE(valueOf(command(c), "--load-mode"), QStringLiteral("auto"));
        // 0 cannot be passed: it stays with llama.cpp and is reported so.
        c.nCpuMoe.reset();
        c.requestedMoeDeviceCacheMib.reset();
        c.moeDeviceCacheMib = 0;
        cmd = command(c);
        QVERIFY(!cmd.contains(QStringLiteral("--n-cpu-moe")) && !cmd.contains(QStringLiteral("--moe-cache-mib")));
        QVERIFY(moeFitPicks(c, QStringLiteral("n_cpu_moe")) && moeFitPicks(c, QStringLiteral("moe_device_cache")));
        c.moeFitTargetMib = 2048;
        QCOMPARE(valueOf(command(c), "--fit-target"), QStringLiteral("2048"));
    }

    void conflictsAreRefused()
    {
        TunedConfig c = moeConfig(QStringLiteral("native"));
        QVERIFY(!refused(c));
        QVERIFY(refused(c, QSet<QString>{QStringLiteral("-m"), QStringLiteral("--moe-cache-mib")}));
        QVERIFY(refused(c, std::nullopt));
        c.extraCliFlags = {QStringLiteral("--split-mode"), QStringLiteral("tensor")};
        QVERIFY(refused(c));
    }

    void savedConfigurations()
    {
        // Written before the mode existed: unchanged.
        const TunedConfig old = TunedConfig::fromJson(Json::parse(R"({"moe_cache_mode":"manual"})"));
        QCOMPARE(old.moeCacheMode, QStringLiteral("manual"));
        QVERIFY(old.moeFitOverrides.isEmpty() && !old.moeFitTargetMib);
        for (const char *mode : {"auto", "manual"}) {
            const Json j = moeConfig(QString::fromLatin1(mode)).toJson();
            QVERIFY(!j.contains("moe_fit_overrides") && !j.contains("moe_fit_target_mib"));
        }
        TunedConfig c = moeConfig(QStringLiteral("native"));
        c.moeFitOverrides = {QStringLiteral("ubatch")};
        c.moeFitTargetMib = 1536;
        const TunedConfig again = TunedConfig::fromJson(Json::parse(c.toJson().dump()));
        QCOMPARE(again.moeCacheMode, QStringLiteral("native"));
        QCOMPARE(again.moeFitOverrides, c.moeFitOverrides);
        QCOMPARE(again.moeFitTargetMib, c.moeFitTargetMib);
        // Unknown modes and keys are dropped.
        const Json odd = Json::parse(R"({"moe_cache_mode":"native","moe_fit_overrides":["ctx","threads",5,"threads"]})");
        TunedConfig e;
        applyExpertValues(e, odd);
        QCOMPARE(e.moeFitOverrides, QStringList{QStringLiteral("threads")});
        const Json snap = {{"pins", Json::object()}, {"values", {{"moe_cache_mode", "native"}}}};
        QVERIFY(expertCascadingPins(snap).value("moe_cache_mode", std::string()) == "native");
    }

    // 5.8.9 (upstream test_v587_context_cap_and_snapshots.py): stale automatic values of a saved Auto
    // snapshot do not replace the fresh plan; edits, older and measured snapshots apply as saved.
    void savedAutoSnapshotsKeepTheFreshPlan()
    {
        const Json values = Json::parse(R"({"threads":8,"batch_threads":24,"batch":4096,"ubatch":4096,"load_mode":"none",
            "temperature":0.3})");
        TunedConfig fresh = moeConfig(QStringLiteral("auto"));
        fresh.threads = 12;
        fresh.batchThreads = 16;
        fresh.batch = fresh.ubatch = 1024;
        fresh.loadMode = QStringLiteral("auto");
        auto replay = [&](const Json &snap) {
            TunedConfig c = fresh;
            replayExpertSnapshot(c, snap);
            return c;
        };
        Json snap = {{"mode", "auto"}, {"noncascading_edits", Json::array()}, {"values", values}};
        QVERIFY(snapshotEditedNoncascading(snap)->isEmpty());
        TunedConfig c = replay(snap);
        QCOMPARE(c.threads, 12LL);
        QCOMPARE(c.batchThreads, 16LL);
        QCOMPARE(c.batch, 1024LL);
        QCOMPARE(c.ubatch, 1024LL);
        QCOMPARE(c.loadMode, QStringLiteral("auto"));
        QCOMPARE(c.sampling["temperature"].get<double>(), 0.3); // everything else still applies

        snap["noncascading_edits"] = {"batch"};
        c = replay(snap);
        QCOMPARE(c.batch, 4096LL);
        QCOMPARE(c.ubatch, 1024LL);

        // Native mode: "keep my value" counts as an edit, but only in that mode.
        snap["noncascading_edits"] = Json::array();
        snap["values"]["moe_fit_overrides"] = {"ubatch"};
        QVERIFY(snapshotEditedNoncascading(snap)->isEmpty());
        snap["values"]["moe_cache_mode"] = "native";
        c = replay(snap);
        QCOMPARE(c.ubatch, 4096LL);
        QCOMPARE(c.batch, 1024LL);

        snap.erase("noncascading_edits");
        QVERIFY(!snapshotEditedNoncascading(snap));
        c = replay(snap);
        QCOMPARE(c.threads, 8LL);
        QCOMPARE(c.batch, 4096LL);
        QCOMPARE(c.loadMode, QStringLiteral("none"));
        snap["noncascading_edits"] = 5; // damaged: nothing counts as edited
        QVERIFY(snapshotEditedNoncascading(snap).has_value());
        QCOMPARE(replay(snap).batch, 1024LL);
    }

    // The cache of the probes is keyed by path, size and time, so every case
    // uses its own copy of the program.
    void detectsTheOptionOfARealProcess()
    {
        QTemporaryDir dir;
        auto copy = [&](const QString &name) {
            const QFileInfo src(QStringLiteral(AUTOTUNER_FAKE_SERVER));
            const QString to = dir.filePath(name + (src.suffix().isEmpty() ? QString() : QLatin1Char('.') + src.suffix()));
            return QFile::copy(src.absoluteFilePath(), to) ? to : QString();
        };
        const QString a = copy(QStringLiteral("with")), b = copy(QStringLiteral("without")), c = copy(QStringLiteral("broken"));
        QVERIFY(!a.isEmpty() && !b.isEmpty() && !c.isEmpty());
        qputenv("FAKE_HELP_TEXT", "-m, --model FNAME\n--moe-cache-mib N  size\n--moe-cache-fit  pick the arguments\n--threads N");
        QVERIFY(llama::detectMoeCacheCapabilities(a).cacheFit);
        QCOMPARE(llama::probeFailure(a), QString());
        qputenv("FAKE_HELP_TEXT", "-m, --model FNAME\n--moe-cache-mib N  size");
        QVERIFY(llama::detectMoeCacheCapabilities(a).cacheFit); // unchanged file: from the cache
        QVERIFY(!llama::detectMoeCacheCapabilities(b).cacheFit);
        // Another file at the same path is asked again.
        QFile f(a);
        QVERIFY(f.open(QIODevice::Append));
        f.write("x");
        f.close();
        QVERIFY(!llama::detectMoeCacheCapabilities(a).cacheFit);
        // Exit code, no answer in time, no file.
        qputenv("FAKE_HELP_EXIT", "7");
        QString why;
        QVERIFY(!llama::runProbe(c, {QStringLiteral("--help")}, 10000, true, true, &why));
        QVERIFY2(why.contains(QLatin1String("exit code 7")), qPrintable(why));
        qunsetenv("FAKE_HELP_EXIT");
        qputenv("FAKE_HELP_DELAY_MS", "5000");
        QVERIFY(!llama::runProbe(b, {QStringLiteral("--help")}, 400, true, true, &why));
        QVERIFY2(why.contains(QLatin1String("no answer")), qPrintable(why));
        qunsetenv("FAKE_HELP_DELAY_MS");
        qunsetenv("FAKE_HELP_TEXT");
        QVERIFY(!llama::runProbe(dir.filePath(QStringLiteral("absent.exe")), {}, 400, true, true, &why));
        QVERIFY2(why.contains(QLatin1String("could not be started")), qPrintable(why));
    }

    // 5.8.8: the Refresh button forgets every cached answer.
    void clearingTheCacheAsksAgain()
    {
        QTemporaryDir dir;
        const QFileInfo src(QStringLiteral(AUTOTUNER_FAKE_SERVER));
        const QString a = dir.filePath(QStringLiteral("refresh") + (src.suffix().isEmpty() ? QString() : QLatin1Char('.') + src.suffix()));
        QVERIFY(QFile::copy(src.absoluteFilePath(), a));
        qputenv("FAKE_HELP_TEXT", "--moe-cache-mib N\n--moe-cache-fit  pick");
        QVERIFY(llama::detectMoeCacheCapabilities(a).cacheFit);
        qputenv("FAKE_HELP_TEXT", "--moe-cache-mib N");
        QVERIFY(llama::detectMoeCacheCapabilities(a).cacheFit); // cached
        llama::clearProbeCache();
        QVERIFY(!llama::detectMoeCacheCapabilities(a).cacheFit);
        qputenv("FAKE_HELP_TEXT", "-m, --model FNAME\n--kv-offload-dir PATH\n--kv-unified-preempt");
        llama::clearProbeCache();
        const auto caps = llama::detectOverrideCapabilities(a);
        QVERIFY(caps.known);
        QVERIFY(caps.kvOffloadDir);
        QVERIFY(caps.kvUnifiedPreempt);
        qunsetenv("FAKE_HELP_TEXT");
    }

    // 5.8.8: a saved native setup remembers its build.
    void binaryIdentityOfASavedSetup()
    {
        QCOMPARE(moeFitBinaryIdentity(QString(), 13581), Json::object());
        QTemporaryDir dir;
        const QString path = dir.filePath(QStringLiteral("llama-server.exe"));
        QFile f(path);
        QVERIFY(f.open(QIODevice::WriteOnly));
        f.write("abc");
        f.close();
        const Json id = moeFitBinaryIdentity(path, 13581);
        QCOMPARE(id.value("size", 0), 3);
        QCOMPARE(id.value("build", 0), 13581);
        QVERIFY(id.value("mtime_ns", 0LL) > 0);
        QCOMPARE(moeFitBinaryIdentity(dir.filePath(QStringLiteral("absent.exe")), 1), Json::object());
        // Nothing saved, or the same file: no note.
        QCOMPARE(moeFitBinaryChange(Json::object(), id), QString());
        QCOMPARE(moeFitBinaryChange(Json(), id), QString());
        QCOMPARE(moeFitBinaryChange(id, id), QString());
        QCOMPARE(moeFitBinaryChange(id, moeFitBinaryIdentity(path, 13581)), QString());
        // A saved setup without a build number still matches the same file.
        Json noBuild = id;
        noBuild.erase("build");
        QCOMPARE(moeFitBinaryChange(noBuild, id), QString());
        // Another build number, a rebuilt file, another file, no file.
        QCOMPARE(moeFitBinaryChange(id, moeFitBinaryIdentity(path, 13600)),
                 QStringLiteral("the llama.cpp build was replaced since it was saved"));
        Json rebuilt = id;
        rebuilt["size"] = 4;
        QCOMPARE(moeFitBinaryChange(rebuilt, id), QStringLiteral("the llama.cpp build was replaced since it was saved"));
        Json moved = id;
        moved["path"] = "C:/other/llama-server.exe";
        QCOMPARE(moeFitBinaryChange(moved, id), QStringLiteral("saved with another llama.cpp build"));
        QCOMPARE(moeFitBinaryChange(id, Json::object()), QStringLiteral("the llama.cpp build it was saved with is not available"));
        // Damaged values are a difference, never a crash.
        Json damaged = id;
        damaged["size"] = "3";
        damaged["path"] = 5;
        QVERIFY(!moeFitBinaryChange(damaged, id).isEmpty());
    }
};

QTEST_GUILESS_MAIN(MoeFitTest)
#include "test_moe_fit.moc"
