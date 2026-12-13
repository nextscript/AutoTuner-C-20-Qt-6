// Engram / per-layer embedding selector (native-only): discovery, header
// checks, saved-choice resolution, memory accounting and --ple emission.

#include "GgufWriter.h"

#include "gguf/EngramScanner.h"
#include "gguf/ModelScanner.h"
#include "tuning/CommandBuilder.h"

#include <QDir>
#include <QFile>
#include <QTemporaryDir>
#include <QtTest>

using namespace autotuner;
using autotuner::testing::GgufWriter;

namespace {

constexpr uint32_t kIQ4_NL = 20;
constexpr uint32_t kQ4_K = 12;
constexpr uint32_t kQ8_0 = 8;

Json modelMeta(long long width, const std::string &arch = "qwen4exp")
{
    Json md = Json::object();
    md["general.architecture"] = arch;
    if (width > 0)
        md[arch + ".embedding_length_per_layer_input"] = width;
    return md;
}

bool writeEngram(const QString &path, uint64_t width, uint32_t type, bool withTable = true)
{
    GgufWriter w;
    w.str("general.architecture", "qwen4exp");
    if (withTable)
        w.tensor("per_layer_token_embd.weight", width, type);
    else
        w.tensor("token_embd.weight", width, type);
    return w.writeTo(path);
}

bool writeModel(const QString &path)
{
    return GgufWriter().str("general.architecture", "qwen4exp").u32("qwen4exp.block_count", 2).tensor("output.weight", 64).writeTo(path);
}

tuning::RuntimeProbe probeWith(std::optional<QSet<QString>> flags)
{
    tuning::RuntimeProbe p = tuning::RuntimeProbe::native();
    p.buildNumber = [](const QString &) -> std::optional<int> { return std::nullopt; };
    p.versionOutput = [](const QString &) { return QString(); };
    p.hasMarkers = [](const QString &, const QStringList &) { return true; };
    p.readMetadata = [](const QString &) { return Json::object(); };
    p.supportedFlags = [flags](const QString &) { return flags; };
    return p;
}

int indexOf(const QStringList &cmd, const QString &flag)
{
    return int(cmd.indexOf(flag));
}

} // namespace

class EngramTest : public QObject {
    Q_OBJECT
private slots:
    void quantFromFileNames()
    {
        QCOMPARE(gguf::quantFromFileName(QStringLiteral("Qwen4-35B-A3B-engram-IQ4_NL.gguf_file")), QStringLiteral("IQ4_NL"));
        QCOMPARE(gguf::quantFromFileName(QStringLiteral("model-engram-q8_0.gguf")), QStringLiteral("Q8_0"));
        QCOMPARE(gguf::quantFromFileName(QStringLiteral("engram-UD-Q4_K_XL.gguf")), QStringLiteral("UD-Q4_K_XL"));
        QCOMPARE(gguf::quantFromFileName(QStringLiteral("engram-BF16.gguf_file")), QStringLiteral("BF16"));
        QVERIFY(gguf::quantFromFileName(QStringLiteral("engram.gguf")).isEmpty());
        QCOMPARE(gguf::ggmlTypeName(kIQ4_NL), QStringLiteral("IQ4_NL"));
        QVERIFY(gguf::ggmlTypeName(9999).isEmpty());
    }

    void scanFindsCaseInsensitiveFolderAndBothExtensions()
    {
        QTemporaryDir tmp;
        const QString root = tmp.path();
        const QString model = root + QStringLiteral("/Qwen4-IQ4_XS.gguf");
        QVERIFY(writeModel(model));
        QVERIFY(writeEngram(root + QStringLiteral("/Engram/b-engram-Q8_0.gguf_file"), 4096, kQ8_0));
        QVERIFY(writeEngram(root + QStringLiteral("/Engram/a-engram-IQ4_NL.gguf"), 4096, kIQ4_NL));
        QVERIFY(writeEngram(root + QStringLiteral("/Engram/c-engram-Q4_K.bin"), 4096, kQ4_K)); // ignored
        const auto scan = gguf::scanEngramFiles(model, modelMeta(4096));
        QCOMPARE(scan.folders.size(), 1);
        QCOMPARE(scan.candidates.size(), 2);
        QCOMPARE(scan.candidates[0].quantLabel, QStringLiteral("IQ4_NL"));
        QCOMPARE(scan.candidates[1].quantLabel, QStringLiteral("Q8_0"));
        QVERIFY(scan.candidates[0].quantFromTensor);
        QCOMPARE(scan.candidates[0].status, gguf::EngramStatus::Compatible);
        QCOMPARE(scan.candidates[0].relativePath, QStringLiteral("Engram/a-engram-IQ4_NL.gguf"));
        QCOMPARE(scan.candidates[0].tableBytes, qint64(4096));
        QVERIFY(scan.candidates[0].displayName.startsWith(QString::fromUtf8("IQ4_NL – ")));
    }

    void noFolderMeansNoCandidates()
    {
        QTemporaryDir tmp;
        const QString model = tmp.path() + QStringLiteral("/m.gguf");
        QVERIFY(writeModel(model));
        const auto scan = gguf::scanEngramFiles(model, modelMeta(4096));
        QVERIFY(!scan.hasFolder());
        QVERIFY(scan.candidates.isEmpty());
    }

    void compatibilityStates()
    {
        QTemporaryDir tmp;
        const QString folder = tmp.path() + QStringLiteral("/engram");
        QVERIFY(writeEngram(folder + QStringLiteral("/wide-Q8_0.gguf"), 2048, kQ8_0));
        QVERIFY(writeEngram(folder + QStringLiteral("/notable-Q8_0.gguf"), 2048, kQ8_0, false));
        QFile bad(folder + QStringLiteral("/broken-Q4_K.gguf_file"));
        QVERIFY(bad.open(QIODevice::WriteOnly));
        bad.write("GGUF\x03\x00\x00\x00\xff\xff\xff\xff", 12); // truncated header
        bad.close();

        const auto wrong = gguf::inspectEngramFile(folder + QStringLiteral("/wide-Q8_0.gguf"), tmp.path(), modelMeta(4096));
        QCOMPARE(wrong.status, gguf::EngramStatus::Incompatible);
        QVERIFY(!wrong.selectable());
        const auto unknownModel = gguf::inspectEngramFile(folder + QStringLiteral("/wide-Q8_0.gguf"), tmp.path(), Json::object());
        QCOMPARE(unknownModel.status, gguf::EngramStatus::Unverified);
        QVERIFY(unknownModel.selectable());
        const auto noPle = gguf::inspectEngramFile(folder + QStringLiteral("/wide-Q8_0.gguf"), tmp.path(), modelMeta(0, "llama"));
        QCOMPARE(noPle.status, gguf::EngramStatus::Incompatible);
        const auto noTable = gguf::inspectEngramFile(folder + QStringLiteral("/notable-Q8_0.gguf"), tmp.path(), modelMeta(2048));
        QCOMPARE(noTable.status, gguf::EngramStatus::Incompatible);
        const auto broken = gguf::inspectEngramFile(folder + QStringLiteral("/broken-Q4_K.gguf_file"), tmp.path(), modelMeta(2048));
        QCOMPARE(broken.status, gguf::EngramStatus::Unreadable);
        QCOMPARE(broken.quantLabel, QStringLiteral("Q4_K")); // from the file name
        const auto gone = gguf::inspectEngramFile(folder + QStringLiteral("/gone.gguf"), tmp.path(), modelMeta(2048));
        QCOMPARE(gone.status, gguf::EngramStatus::Unreadable);
    }

    void modelScannerSkipsEngramFolder()
    {
        QTemporaryDir tmp;
        const QString root = tmp.path();
        QVERIFY(writeModel(root + QStringLiteral("/Vendor/Qwen4-IQ4_XS.gguf")));
        QVERIFY(writeEngram(root + QStringLiteral("/Vendor/ENGRAM/qwen4-engram-IQ4_NL.gguf"), 4096, kIQ4_NL));
        QVERIFY(gguf::isInEngramFolder(root + QStringLiteral("/Vendor/ENGRAM/qwen4-engram-IQ4_NL.gguf")));
        QVERIFY(!gguf::isInEngramFolder(root + QStringLiteral("/Vendor/Qwen4-IQ4_XS.gguf")));
        const auto models = gguf::scanModels(root);
        QCOMPARE(models.size(), 1);
        QVERIFY(models[0].path.endsWith(QStringLiteral("Qwen4-IQ4_XS.gguf")));
        for (const QString &d : models[0].folderDrafts + models[0].folderMmprojs)
            QVERIFY(!gguf::isInEngramFolder(d));
    }

    void savedChoiceResolution()
    {
        QTemporaryDir tmp;
        const QString model = tmp.path() + QStringLiteral("/m.gguf");
        QVERIFY(writeModel(model));
        QVERIFY(writeEngram(tmp.path() + QStringLiteral("/engram/e-IQ4_NL.gguf_file"), 4096, kIQ4_NL));
        const auto scan = gguf::scanEngramFiles(model, modelMeta(4096));
        const qint64 size = scan.candidates[0].fileSizeBytes;
        QCOMPARE(gguf::resolveEngramChoice(scan, true, {}, {}, 0).kind, gguf::EngramChoice::None);
        QCOMPARE(gguf::resolveEngramChoice(scan, false, {}, {}, 0).kind, gguf::EngramChoice::None); // never auto
        auto byRel = gguf::resolveEngramChoice(scan, false, QStringLiteral("engram/e-IQ4_NL.gguf_file"), {}, size);
        QCOMPARE(byRel.kind, gguf::EngramChoice::Candidate);
        QCOMPARE(byRel.index, 0);
        auto byAbs = gguf::resolveEngramChoice(scan, false, QStringLiteral("old/e.gguf_file"),
                                               scan.candidates[0].absolutePath, size);
        QCOMPARE(byAbs.kind, gguf::EngramChoice::Candidate);
        auto missing = gguf::resolveEngramChoice(scan, false, QStringLiteral("engram/other.gguf_file"), {}, size);
        QCOMPARE(missing.kind, gguf::EngramChoice::Missing);
        QCOMPARE(missing.missingName, QStringLiteral("other.gguf_file"));
        auto changed = gguf::resolveEngramChoice(scan, false, QStringLiteral("engram/e-IQ4_NL.gguf_file"), {}, size + 1);
        QCOMPARE(changed.kind, gguf::EngramChoice::Missing);
    }

    void memoryReplacesEmbeddedTable()
    {
        gguf::ModelEntry e;
        e.path = QStringLiteral("x.gguf");
        e.name = QStringLiteral("x");
        e.sizeBytes = 20'000;
        e.metadata = modelMeta(4096);
        e.metadata["__read_lazy_tensor_bytes__"] = 12'000;
        gguf::EngramCandidate c;
        c.absolutePath = QStringLiteral("/m/engram/e.gguf_file");
        c.fileSizeBytes = 5'000;
        c.tableBytes = 4'500;
        gguf::applyEngramSelection(e, &c);
        QCOMPARE(e.sizeBytes, qint64(20'000 - 12'000 + 4'500));
        QCOMPARE(e.readLazySizeBytes(), qint64(4'500));
        QCOMPARE(*e.ple, c.absolutePath);
        gguf::applyEngramSelection(e, &c); // idempotent: no double counting
        QCOMPARE(e.sizeBytes, qint64(12'500));
        gguf::applyEngramSelection(e, nullptr);
        QCOMPARE(e.sizeBytes, qint64(20'000));
        QCOMPARE(e.readLazySizeBytes(), qint64(12'000));
        QVERIFY(!e.ple);
        QVERIFY(!e.metadata.contains("__ple_base_size__"));
        QVERIFY(!e.toJson().contains("ple"));
    }

    void commandEmitsPleAsSeparateArguments()
    {
        QTemporaryDir tmp;
        const QString model = tmp.path() + QStringLiteral("/m.gguf");
        const QString ple = tmp.path() + QStringLiteral("/engram/with space-IQ4_NL.gguf_file");
        QVERIFY(writeModel(model));
        QVERIFY(writeEngram(ple, 4096, kIQ4_NL));
        gguf::ModelEntry e;
        e.path = model;
        e.name = QStringLiteral("m");
        e.sizeBytes = QFileInfo(model).size();
        e.metadata = modelMeta(4096, "llama");
        tuning::TunedConfig cfg;
        cfg.sampling = Json{{"temperature", 0.7}, {"top_k", 20},          {"top_p", 0.8},
                            {"min_p", 0.0},       {"repeat_penalty", 1.0}, {"presence_penalty", 0.0}};
        const profiles::ModelProfile prof;
        tuning::BuildCommandOptions opt;
        opt.serverBinary = QStringLiteral("llama-server");

        QStringList none;
        try {
            none = tuning::buildCommand(e, cfg, prof, opt, probeWith(QSet<QString>{QStringLiteral("--ple")}));
        } catch (const std::exception &ex) {
            QFAIL(ex.what());
        }
        QCOMPARE(indexOf(none, QStringLiteral("--ple")), -1);

        e.ple = ple;
        const auto with = tuning::buildCommand(e, cfg, prof, opt, probeWith(QSet<QString>{QStringLiteral("--ple")}));
        const int i = indexOf(with, QStringLiteral("--ple"));
        QVERIFY(i > 0);
        QCOMPARE(QDir::fromNativeSeparators(with[i + 1]), ple);
        QCOMPARE(with.count(QStringLiteral("--ple")), 1);

        // The same file again in Extra flags is not duplicated; another file conflicts.
        opt.extraArgs = QStringList{QStringLiteral("--ple"), ple};
        const auto dedup = tuning::buildCommand(e, cfg, prof, opt, probeWith(QSet<QString>{QStringLiteral("--ple")}));
        QCOMPARE(dedup.count(QStringLiteral("--ple")), 1);
        opt.extraArgs = QStringList{QStringLiteral("--ple=") + tmp.path() + QStringLiteral("/other.gguf")};
        QVERIFY_THROWS_EXCEPTION(tuning::CommandBuildError,
                                 tuning::buildCommand(e, cfg, prof, opt, probeWith(QSet<QString>{QStringLiteral("--ple")})));
        opt.extraArgs.reset();

        // Runtime without --ple, unknown runtime, missing file.
        QVERIFY_THROWS_EXCEPTION(tuning::CommandBuildError,
                                 tuning::buildCommand(e, cfg, prof, opt, probeWith(QSet<QString>{QStringLiteral("-m")})));
        const auto unknown = tuning::buildCommand(e, cfg, prof, opt, probeWith(std::nullopt));
        QVERIFY(indexOf(unknown, QStringLiteral("--ple")) > 0);
        e.ple = tmp.path() + QStringLiteral("/engram/gone.gguf_file");
        QVERIFY_THROWS_EXCEPTION(tuning::CommandBuildError,
                                 tuning::buildCommand(e, cfg, prof, opt, probeWith(QSet<QString>{QStringLiteral("--ple")})));
    }

    // 5.7.6: a PLE / n-gram shard paired by the scanner is passed as --ple
    // unless the user passes --ple / --shard; an Engram selection wins.
    // 5.7.8: one table for several quants, found outside the engram folder.
    void sharedTableChoice()
    {
        QTemporaryDir tmp;
        const QString root = tmp.path() + QStringLiteral("/Family");
        const QString model = root + QStringLiteral("/Q3/Qwen4-35B-A3B-Q3_K_M.gguf");
        const QString q8 = root + QStringLiteral("/Qwen4-35B-A3B-engram-Q8_0.gguf");
        const QString nl = root + QStringLiteral("/Q3/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf");
        QVERIFY(GgufWriter()
                    .str("general.architecture", "qwen4exp")
                    .u32("qwen4exp.block_count", 2)
                    .u32("qwen4exp.embedding_length_per_layer_input", 32)
                    .tensor("output.weight", 64)
                    .writeTo(model));
        for (const auto &[path, type] : {std::pair{q8, kQ8_0}, std::pair{nl, kIQ4_NL}})
            QVERIFY(GgufWriter()
                        .tensor("per_layer_token_embd.weight", 4096, type, {32, 64})
                        .writeTo(path));
        const auto entries = gguf::scanModels(tmp.path());
        QCOMPARE(entries.size(), qsizetype(1));
        gguf::ModelEntry e = entries[0];
        QVERIFY(e.pleShard.has_value());
        const auto automatic = e.pleShard;
        const auto scan = gguf::scanEngramFiles(e.path, e.metadata, gguf::engramExtraFiles(e));
        QCOMPARE(scan.candidates.size(), qsizetype(2));

        // The Python app saves the bare file name.
        QCOMPARE(gguf::applyEngramChoice(e, scan, true, false, QStringLiteral("Qwen4-35B-A3B-engram-IQ4_NL.gguf"), {}, 0),
                 gguf::EngramOutcome::Selected);
        QVERIFY(gguf::sameEngramFile(*e.launchPle(), nl));
        const qint64 size = e.sizeBytes;
        QCOMPARE(gguf::applyEngramChoice(e, scan, true, true, {}, {}, 0), gguf::EngramOutcome::None);
        QVERIFY(!e.launchPle());
        QVERIFY(e.sizeBytes < size);
        QCOMPARE(gguf::applyEngramChoice(e, scan, false, false, {}, {}, 0), gguf::EngramOutcome::Automatic);
        QVERIFY(gguf::sameEngramFile(*e.launchPle(), *automatic));
        QCOMPARE(gguf::applyEngramChoice(e, scan, true, false, QStringLiteral("gone.gguf"), {}, 0),
                 gguf::EngramOutcome::Missing);
        QVERIFY(e.ple.has_value());
    }

    void pairedShardCommand()
    {
        QTemporaryDir tmp;
        const QString model = tmp.path() + QStringLiteral("/Qwen4-35B-A3B-IQ3_S-00001-of-00002.gguf");
        const QString shard = tmp.path() + QStringLiteral("/Qwen4-35B-A3B-ngram-Q8_0.gguf");
        const QString engram = tmp.path() + QStringLiteral("/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file");
        QVERIFY(writeModel(model));
        QVERIFY(writeEngram(shard, 4096, kQ8_0));
        QVERIFY(writeEngram(engram, 4096, kIQ4_NL));
        gguf::ModelEntry e;
        e.path = model;
        e.name = QStringLiteral("Qwen4-35B-A3B-IQ3_S");
        e.metadata = modelMeta(4096, "llama");
        e.pleShard = shard;
        tuning::TunedConfig cfg;
        cfg.sampling = Json{{"temperature", 0.7}, {"top_k", 20},          {"top_p", 0.8},
                            {"min_p", 0.0},       {"repeat_penalty", 1.0}, {"presence_penalty", 0.0}};
        const profiles::ModelProfile prof;
        tuning::BuildCommandOptions opt;
        opt.serverBinary = QStringLiteral("llama-server");
        const auto probe = probeWith(QSet<QString>{QStringLiteral("--ple")});

        const auto paired = tuning::buildCommand(e, cfg, prof, opt, probe);
        QCOMPARE(paired.count(QStringLiteral("--ple")), 1);
        QCOMPARE(QDir::fromNativeSeparators(paired[indexOf(paired, QStringLiteral("--ple")) + 1]), shard);
        QCOMPARE(*e.launchPle(), shard);

        opt.extraArgs = QStringList{QStringLiteral("--shard=") + shard};
        const auto user = tuning::buildCommand(e, cfg, prof, opt, probe);
        QCOMPARE(indexOf(user, QStringLiteral("--ple")), -1);
        opt.extraArgs.reset();

        e.ple = engram;
        const auto withEngram = tuning::buildCommand(e, cfg, prof, opt, probe);
        QCOMPARE(withEngram.count(QStringLiteral("--ple")), 1);
        QCOMPARE(QDir::fromNativeSeparators(withEngram[indexOf(withEngram, QStringLiteral("--ple")) + 1]), engram);
        e.ple.reset();

        QVERIFY(QFile::remove(shard));
        QVERIFY_THROWS_EXCEPTION(tuning::CommandBuildError, tuning::buildCommand(e, cfg, prof, opt, probe));
        QVERIFY(e.toJson().contains("ple_shard"));
    }

    // An Engram selection replaces the paired table; None restores it.
    void engramReplacesPairedShardTable()
    {
        gguf::ModelEntry e;
        e.path = QStringLiteral("x-00001-of-00002.gguf");
        e.name = QStringLiteral("x");
        e.sizeBytes = 20'000 + 6'000; // model shard + paired table
        e.metadata = modelMeta(4096);
        e.metadata["__read_lazy_tensor_bytes__"] = 6'000;
        e.pleShard = QStringLiteral("/m/x-ngram-Q8_0.gguf");
        gguf::EngramCandidate c;
        c.absolutePath = QStringLiteral("/m/engram/e.gguf_file");
        c.fileSizeBytes = 3'000;
        c.tableBytes = 2'500;
        gguf::applyEngramSelection(e, &c);
        QCOMPARE(e.sizeBytes, qint64(20'000 + 2'500));
        QCOMPARE(*e.launchPle(), c.absolutePath);
        gguf::applyEngramSelection(e, nullptr);
        QCOMPARE(e.sizeBytes, qint64(26'000));
        QCOMPARE(e.readLazySizeBytes(), qint64(6'000));
        QCOMPARE(*e.launchPle(), *e.pleShard);
    }
};

QTEST_GUILESS_MAIN(EngramTest)
#include "test_engram.moc"
