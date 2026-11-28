#include "llama/LlamaRuntime.h"
#include "llama/ServerProcess.h"

#include <QSignalSpy>
#include <QTest>

using namespace autotuner;

class LlamaTest : public QObject {
    Q_OBJECT
private slots:
    void buildNumber()
    {
        QCOMPARE(llama::parseBuildNumber(QStringLiteral("version: 0.2.0-dev (build 10572, commit abcdef1)")).value(), 10572);
        QCOMPARE(llama::parseBuildNumber(QStringLiteral("version: 10056 (1a2b3c4)\nbuilt with MSVC 19.51")).value(), 10056);
        QVERIFY(!llama::parseBuildNumber(QStringLiteral("built with MSVC 19.51")));
        QCOMPARE(llama::parseCommit(QStringLiteral("version: 0.2.0 (build 1, commit ABCDEF12)")).value(),
                 QStringLiteral("abcdef12"));
        QCOMPARE(llama::parseCommit(QStringLiteral("version: 10056 (1a2b3c4)")).value(), QStringLiteral("1a2b3c4"));
    }

    void deviceList()
    {
        const auto probe = llama::parseDeviceList(QStringLiteral(
            "Available devices:\n  Vulkan0: AMD Radeon RX 9070 XT (16304 MiB, 15800 MiB free)\n"
            "  CUDA1: NVIDIA GeForce RTX 4090 (24 GiB, 30 GiB free)\n  Metal0: Apple M3\n"));
        QVERIFY(probe.authoritative);
        QCOMPARE(probe.devices.size(), qsizetype(3));
        QCOMPARE(probe.devices[0].identifier(), QStringLiteral("Vulkan0"));
        QCOMPARE(probe.devices[0].name, QStringLiteral("amd radeon rx 9070 xt"));
        QCOMPARE(probe.devices[0].freeMb, 15800);
        QCOMPARE(probe.devices[1].totalMb, 24 * 1024);
        QCOMPARE(probe.devices[1].freeMb, 24 * 1024); // clamped to total
        QCOMPARE(probe.devices[2].totalMb, 0);
        QVERIFY(llama::parseDeviceList(QStringLiteral("Available devices:\n")).authoritative);
        QVERIFY(!llama::parseDeviceList(QStringLiteral("error")).authoritative);
    }

    void helpFlags()
    {
        const auto flags = llama::parseHelpFlags(QStringLiteral(
            "-c,    --ctx-size N   size of the prompt context (default: 4096, 0 = loaded from model)\n"
            "--no-mmap            do not memory-map model (non-zero values)\n"
            "-ngl, --gpu-layers, --n-gpu-layers N\n"));
        QVERIFY(flags.contains(QStringLiteral("--ctx-size")));
        QVERIFY(flags.contains(QStringLiteral("-c")));
        QVERIFY(flags.contains(QStringLiteral("--no-mmap")));
        QVERIFY(flags.contains(QStringLiteral("--n-gpu-layers")));
        QVERIFY(!flags.contains(QStringLiteral("-zero")));
    }

    void processLogsAndExit()
    {
        llama::ServerProcess p({QStringLiteral(AUTOTUNER_CMAKE_COMMAND), QStringLiteral("-E"), QStringLiteral("echo"),
                                QStringLiteral("hello Grüße")});
        QSignalSpy finished(&p, &llama::ServerProcess::finished);
        QVERIFY(p.start());
        QVERIFY(finished.wait(15000));
        QCOMPARE(p.exitCode(), 0);
        const QStringList logs = p.takeLogs();
        // macOS may hand the argument over decomposed (NFD): compare normalised.
        QStringList nfc;
        for (const QString &line : logs)
            nfc << line.normalized(QString::NormalizationForm_C);
        QVERIFY2(nfc.contains(QStringLiteral("hello Grüße").normalized(QString::NormalizationForm_C)),
                 qPrintable(logs.join(QLatin1Char('|')) + QStringLiteral(" / ")
                            + QString::fromLatin1(logs.join(QLatin1Char('|')).toUtf8().toHex(' '))));
        QVERIFY(p.takeLogs().isEmpty());
    }

    void stopEscalatesToKill()
    {
        llama::ServerProcess p({QStringLiteral(AUTOTUNER_CMAKE_COMMAND), QStringLiteral("-E"), QStringLiteral("sleep"),
                                QStringLiteral("60")});
        QVERIFY(p.start());
        QVERIFY(p.isRunning());
        QVERIFY(p.stopAndWait(15000));
        QVERIFY(!p.isRunning());
    }

    void missingBinary()
    {
        llama::ServerProcess p({QStringLiteral("definitely-not-a-llama-server-binary")});
        QSignalSpy failed(&p, &llama::ServerProcess::startFailed);
        QVERIFY(!p.start());
        QCOMPARE(failed.size(), qsizetype(1));
        QCOMPARE(p.exitCode(), 127);
    }

    void displayQuoting()
    {
        QCOMPARE(llama::ServerProcess::displayCommand({QStringLiteral("llama-server"), QStringLiteral("-m"),
                                                       QStringLiteral("C:/My Models/a.gguf"), QString()}),
                 QStringLiteral("llama-server -m \"C:/My Models/a.gguf\" \"\""));
    }
};

QTEST_GUILESS_MAIN(LlamaTest)
#include "test_llama.moc"
