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
};

QTEST_GUILESS_MAIN(GgufTest)
#include "test_gguf.moc"
