#include "GgufWriter.h"

#include "gguf/GgufReader.h"
#include "gguf/MetadataCache.h"
#include "gguf/ModelMetadata.h"
#include "gguf/ModelScanner.h"

#include <QFile>
#include <QTemporaryDir>
#include <QTest>

#include <cstring>

using namespace autotuner;
using autotuner::testing::GgufWriter;

class GgufTest : public QObject {
    Q_OBJECT
private slots:
    void initTestCase() { qputenv("AUTOTUNER_METADATA_CACHE", "off"); }

    // 5.8.9 (upstream test_llama_b13604.py)
    void draftPairingOfDflash2AndMiniCpm5()
    {
        using namespace gguf::naming;
        QVERIFY(isDraftFilename(QStringLiteral("dflash2-Qwen4-35B-A3B-Q8_0.gguf"), 430'000'000));
        QVERIFY(isDraftFilename(QStringLiteral("Nanbeige4.3-3B-Dflash2-Q8_0.gguf"), 900'000'000));
        auto fits = [](const char *model, const char *draft) {
            return isDraftCompatible(QStringLiteral("M:/m/") + QLatin1String(model),
                                     QStringLiteral("M:/m/") + QLatin1String(draft), nullptr);
        };
        QVERIFY(fits("Qwen4-35B-A3B-UD-Q6_K_XL.gguf", "dflash2-Qwen4-35B-A3B-Q8_0.gguf"));
        QVERIFY(fits("Nanbeige4.3-3B-BF16.gguf", "Nanbeige4.3-3B-Dflash2-Q8_0.gguf"));
        QVERIFY(fits("MiniCPM5-2B-F16.gguf", "MiniCPM5-2.6B-DSpark.gguf"));
        QVERIFY(!fits("MiniCPM5-2B-F16.gguf", "MiniCPM5-15B-A2.5B-DSpark.gguf"));
        QVERIFY(sizeLabelsConflict(QStringLiteral("Other-2B-F16.gguf"), QStringLiteral("Other-2.6B-DSpark.gguf")));
    }

    void corruptLengthsAreBounded()
    {
        QTemporaryDir dir;
        // A string length of 2^60 must not allocate or read past EOF.
        QByteArray huge(8, '\0');
        const uint64_t len = 1ULL << 60;
        std::memcpy(huge.data(), &len, 8);
        GgufWriter w;
        w.raw("general.architecture", 8, huge);
        const QString path = dir.filePath(QStringLiteral("corrupt.gguf"));
        QVERIFY(w.writeTo(path));
        QVERIFY(gguf::readGgufMetadataUncached(path).empty());

        // Unknown value type -> {} like Python's ValueError path.
        GgufWriter bad;
        bad.raw("x", 99, QByteArray(4, '\0'));
        const QString badPath = dir.filePath(QStringLiteral("badtype.gguf"));
        QVERIFY(bad.writeTo(badPath));
        QVERIFY(gguf::readGgufMetadataUncached(badPath).empty());
    }

    void hugeArrayCountIsBounded()
    {
        QTemporaryDir dir;
        QByteArray payload;
        const uint32_t et = 4;
        const uint64_t n = 1ULL << 61;
        payload.append(reinterpret_cast<const char *>(&et), 4);
        payload.append(reinterpret_cast<const char *>(&n), 8);
        GgufWriter w;
        w.raw("tokenizer.ggml.token_type", 9, payload);
        const QString path = dir.filePath(QStringLiteral("arr.gguf"));
        QVERIFY(w.writeTo(path));
        QVERIFY(gguf::readGgufMetadataUncached(path).empty());
    }

    void readLazySpans()
    {
        const uint64_t gib = 1024ULL * 1024 * 1024;
        const uint64_t total = gguf::readLazyTensorSpanBytes(
            {{"PER_LAYER_TOKEN_EMBD.weight", 0}, {"blk.0.attn_q.weight", 5 * gib}}, 0, 6 * gib);
        QCOMPARE(total, 5 * gib);
        QCOMPARE(gguf::readLazyTensorSpanBytes({{"per_layer_token_embd.weight", 0}}, 0, 3 * gib), uint64_t(0));
    }

    void moeSpansRejectInvalidLayouts()
    {
        QVERIFY(gguf::moeExpertSpans({{"blk.0.ffn_gate_exps.weight", 0}, {"x", 0}}, 0, 100, 1).empty());
        const auto spans = gguf::moeExpertSpans({{"blk.0.ffn_up_chexps.weight", 0}, {"blk.1.attn", 10}}, 0, 30, 2);
        QCOMPARE(spans.size(), size_t(2));
        QCOMPARE(spans[0], int64_t(10));
    }

    void attentionLayers()
    {
        Json md = Json::object();
        md["general.architecture"] = "kimi-k3";
        md["kimi-k3.block_count"] = 93;
        QCOMPARE(gguf::attentionLayerCount(md), 24LL); // ceil(93 * 0.25)
        md = Json::object();
        md["general.architecture"] = "qwen4exp";
        md["qwen4exp.block_count"] = 48;
        md["qwen4exp.full_attention_interval"] = 4;
        QCOMPARE(gguf::attentionLayerCount(md), 12LL);
    }

    void metadataCacheRoundTrip()
    {
        QTemporaryDir dir;
        const QString cache = dir.filePath(QStringLiteral("cache.json"));
        qputenv("AUTOTUNER_METADATA_CACHE", cache.toUtf8());
        auto &c = gguf::MetadataCache::instance();
        c.resetForTests();
        GgufWriter w;
        w.str("general.architecture", "llama").u32("llama.block_count", 2).tensor("blk.0.a", 32).tensor("blk.1.a", 32);
        const QString model = dir.filePath(QStringLiteral("m-Q4_K_M.gguf"));
        QVERIFY(w.writeTo(model));
        const Json first = c.read(model);
        c.flush();
        QVERIFY(QFile::exists(cache));
        c.resetForTests();
        const Json second = c.read(model);
        QCOMPARE(c.stats().hits, 1);
        QVERIFY(first == second);
        qputenv("AUTOTUNER_METADATA_CACHE", "off");
        c.resetForTests();
    }

    void scanCancellation()
    {
        QTemporaryDir dir;
        GgufWriter w;
        w.str("general.architecture", "llama");
        QVERIFY(w.writeTo(dir.filePath(QStringLiteral("a/Model-Q4_K_M.gguf"))));
        std::atomic_bool cancel{true};
        gguf::ScanOptions options;
        options.cancel = &cancel;
        QVERIFY(gguf::scanModels(dir.path(), options).isEmpty());
        cancel = false;
        QCOMPARE(gguf::scanModels(dir.path(), options).size(), qsizetype(1));
    }

    // Native-only: split MoE models get exact expert bytes per layer summed
    // over all shards (the per-file reader skips them for shards).
    void splitModelExpertSpans()
    {
        QTemporaryDir dir;
        const QString base = dir.filePath(QStringLiteral("m/Split-MoE-Q4_K_M"));
        GgufWriter p1;
        p1.str("general.architecture", "qwen3moe")
            .u32("qwen3moe.block_count", 2)
            .u32("qwen3moe.expert_count", 4)
            .u32("split.count", 2)
            .tensor("token_embd.weight", 64)
            .tensor("blk.0.ffn_gate_exps.weight", 100)
            .tensor("blk.0.attn_q.weight", 32)
            .tensor("blk.1.ffn_up_exps.weight", 200);
        QVERIFY(p1.writeTo(base + QStringLiteral("-00001-of-00002.gguf")));
        GgufWriter p2;
        p2.u32("split.count", 2).tensor("blk.1.ffn_down_exps.weight", 300).tensor("output.weight", 16);
        QVERIFY(p2.writeTo(base + QStringLiteral("-00002-of-00002.gguf")));

        const auto shard2 = gguf::readShardMoeExpertBytes(base + QStringLiteral("-00002-of-00002.gguf"), 2);
        QVERIFY(shard2.has_value());
        QCOMPARE(*shard2, (std::vector<int64_t>{0, 300}));
        QVERIFY(!gguf::readShardMoeExpertBytes(dir.filePath(QStringLiteral("missing.gguf")), 2).has_value());

        const auto models = gguf::scanModels(dir.path());
        QCOMPARE(models.size(), qsizetype(1));
        const Json *spans = py::get(models[0].metadata, "__moe_expert_bytes_by_layer__");
        QVERIFY(spans != nullptr);
        QCOMPARE(spans->dump(), std::string("[100,500]"));
    }

    // 5.8.2: a metadata-only first shard takes tensor types and the highest block from the others.
    void splitModelWithEmptyFirstShard()
    {
        QTemporaryDir dir;
        const QString base = dir.filePath(QStringLiteral("m/DeepSeek-V4.1-Flash-UD-IQ2_XXS"));
        GgufWriter p1;
        p1.str("general.architecture", "deepseek41").u32("deepseek41.block_count", 40).u32("split.count", 3);
        QVERIFY(p1.writeTo(base + QStringLiteral("-00001-of-00003.gguf")));
        GgufWriter p2;
        p2.u32("split.count", 3).tensor("blk.39.ffn_gate_exps.weight", 64, 16).tensor("blk.3.attn_q.weight", 64, 13);
        QVERIFY(p2.writeTo(base + QStringLiteral("-00002-of-00003.gguf")));
        GgufWriter p3;
        p3.u32("split.count", 3).tensor("output.weight", 64, 1);
        QVERIFY(p3.writeTo(base + QStringLiteral("-00003-of-00003.gguf")));
        const auto models = gguf::scanModels(dir.path());
        QCOMPARE(models.size(), qsizetype(1));
        const Json *types = py::get(models[0].metadata, "__ggml_types__");
        QVERIFY(types != nullptr);
        QCOMPARE(types->dump(), std::string("[1,13,16]"));
        const Json *block = py::get(models[0].metadata, "__max_block_index__");
        QVERIFY(block != nullptr);
        QCOMPARE(block->get<long long>(), 39LL);
    }
};

QTEST_GUILESS_MAIN(GgufTest)
#include "test_gguf.moc"
