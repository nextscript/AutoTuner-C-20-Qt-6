// Parity tests: the C++ port must reproduce the outputs that the unmodified
// Python modules produced for the same fixtures (see generate_golden.py).

#include "core/PyCompat.h"
#include "gguf/GgufReader.h"
#include "gguf/MetadataCache.h"
#include "gguf/ModelScanner.h"
#include "localization/LanguagePack.h"
#include "profiles/ModelProfile.h"
#include "themes/Theme.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QTest>

#include <algorithm>

using namespace autotuner;

namespace {

const QString kFixtures = QStringLiteral(AUTOTUNER_TEST_FIXTURES);
#ifdef Q_OS_WIN
constexpr bool kPositional = true;
#else
constexpr bool kPositional = false;
#endif
const QString kRepo = QStringLiteral(AUTOTUNER_RESOURCE_ROOT_DIR);

Json loadGolden(const char *name)
{
    QFile f(kFixtures + QStringLiteral("/golden/") + QString::fromLatin1(name));
    if (!f.open(QIODevice::ReadOnly))
        qFatal("missing golden file %s", name);
    const QByteArray bytes = f.readAll();
    return Json::parse(bytes.constData(), bytes.constData() + bytes.size());
}

QByteArray diff(const Json &expected, const Json &actual)
{
    return QByteArray::fromStdString("\nexpected: " + expected.dump() + "\nactual:   " + actual.dump());
}

} // namespace

class ParityTest : public QObject {
    Q_OBJECT
private slots:
    void initTestCase()
    {
        qputenv("AUTOTUNER_METADATA_CACHE", "off");
        gguf::MetadataCache::instance().resetForTests();
    }

    void metadata()
    {
        const Json golden = loadGolden("metadata.json");
        QVERIFY(golden.size() > 20);
        for (auto it = golden.begin(); it != golden.end(); ++it) {
            const QString path = kFixtures + QStringLiteral("/gguf/") + py::q(it.key());
            const Json actual = gguf::readGgufMetadataUncached(path);
            QVERIFY2(actual == it.value(), (it.key() + diff(it.value(), actual).toStdString()).c_str());
        }
    }

    void naming()
    {
        using namespace gguf::naming;
        const Json golden = loadGolden("naming.json");
        for (auto it = golden.begin(); it != golden.end(); ++it) {
            const QString n = py::q(it.key());
            const Json &g = it.value();
            Json a = Json::object();
            a["strip_quant"] = py::s(stripQuant(n));
            a["canonical_sep"] = py::s(canonicalSep(n));
            a["normalize_model"] = py::s(normalizeModel(n));
            a["is_mmproj"] = isMmprojFilename(n);
            a["normalize_mmproj"] = py::s(normalizeMmproj(n));
            a["precision"] = mmprojPrecisionScore(n);
            a["strip_keep_variant"] = py::s(stripQuantKeepVariant(n));
            a["draft_match_base"] = py::s(draftMatchBase(n));
            QStringList labels = sizeLabels(n).values();
            labels.sort();
            Json la = Json::array();
            for (const QString &l : labels)
                la.push_back(py::s(l));
            a["size_labels"] = la;
            a["is_draft_small"] = isDraftFilename(n, 1000);
            a["is_draft_large"] = isDraftFilename(n, 4LL * 1024 * 1024 * 1024);
            a["is_draft_nosize"] = isDraftFilename(n, std::nullopt);
            const auto split = splitGgufKey(n);
            a["split"] = split ? Json::array({py::s(split->base), split->part, split->total}) : Json(nullptr);
            a["is_ple_shard"] = isPleShardFilename(n);
            a["ple_base_stem"] = py::s(pleShardBaseStem(n));
            a["is_lora"] = isLoraFilename(n);
            for (auto f = g.begin(); f != g.end(); ++f)
                QVERIFY2(a[f.key()] == f.value(),
                         (it.key() + " / " + f.key() + diff(f.value(), a[f.key()]).toStdString()).c_str());
        }
    }

    void scan() { checkScan("scan.json", kFixtures + QStringLiteral("/gguf")); }

    // 5.7.6 / 5.7.7: PLE / n-gram shard pairing, Nanbeige loops, "mmproj- " names.
    void scanExtra() { checkScan("scan_extra.json", kFixtures + QStringLiteral("/gguf-extra")); }

    // 5.7.8 / 5.7.9: shared engram tables, orphan shards, LoRA adapters.
    void sidecars()
    {
        const Json golden = loadGolden("sidecar.json");
        const QString root = kFixtures + QStringLiteral("/gguf-sidecar");
        checkScan(golden["scan"], root);
        if (QTest::currentTestFailed())
            return;
        for (auto it = golden["metadata"].begin(); it != golden["metadata"].end(); ++it) {
            const Json actual = gguf::readGgufMetadataUncached(root + QLatin1Char('/') + py::q(it.key()));
            QVERIFY2(actual == it.value(), (it.key() + diff(it.value(), actual).toStdString()).c_str());
        }
        for (auto it = golden["lora"].begin(); it != golden["lora"].end(); ++it) {
            Json actual = gguf::loraMetadataSummary(root + QLatin1Char('/') + py::q(it.key()));
            actual["path"] = it.key();
            QVERIFY2(actual == it.value(), (it.key() + diff(it.value(), actual).toStdString()).c_str());
        }
        auto entries = gguf::scanModels(root);
        auto text = [](const QString &s) { return s.isEmpty() ? Json(nullptr) : Json(py::s(s)); };
        for (const Json &g : golden["select"]) {
            const QString path = root + QLatin1Char('/') + py::q(g["model"].get<std::string>());
            auto e = std::find_if(entries.begin(), entries.end(),
                                  [&](const auto &x) { return QFileInfo(x.path) == QFileInfo(path); });
            QVERIFY2(e != entries.end(), g.dump().c_str());
            std::optional<QString> shard;
            if (!g["shard"].is_null())
                shard = root + QLatin1Char('/') + py::q(g["shard"].get<std::string>());
            gguf::applyPleShardSelection(*e, shard);
            const auto info = gguf::engramInfo(*e);
            const Json actual{{"model", g["model"]},
                              {"shard", g["shard"]},
                              {"size_bytes", e->sizeBytes},
                              {"read_lazy", e->readLazySizeBytes()},
                              {"engram", {text(info.quant), text(info.source), text(info.fileName)}}};
            QVERIFY2(actual == g, diff(g, actual).constData());
        }
    }

private:
    void checkScan(const char *goldenName, const QString &root) { checkScan(loadGolden(goldenName), root); }

    void checkScan(const Json &golden, const QString &root)
    {
        const auto entries = gguf::scanModels(root);
        QCOMPARE(qsizetype(entries.size()), qsizetype(golden.size()));
        for (qsizetype i = 0; i < entries.size(); ++i) {
            Json actual = entries[i].toJson(root);
            actual["metadata"] = entries[i].metadata;
            Json compat = Json::object();
            for (const QString &c : entries[i].folderMmprojs)
                compat[py::s(QDir(root).relativeFilePath(c))] =
                    gguf::naming::isMmprojCompatible(entries[i].path, c, &entries[i].metadata);
            actual["mmproj_compatible"] = compat;
            // Written by both sides only when there is something to list.
            for (const char *key : {"ple_candidates", "folder_ple_shards", "lora_candidates", "folder_loras"})
                QVERIFY2(actual.contains(key) == golden[size_t(i)].contains(key) || !kPositional,
                         (actual["path"].dump() + " / " + key).c_str());
#ifdef Q_OS_WIN
            // The golden file was produced on Windows, where Python's Path
            // ordering is case-insensitive: compare positionally there.
            const Json &expected = golden[size_t(i)];
#else
            // POSIX Path ordering is case-sensitive, so the entry order
            // legitimately differs; compare per path instead.
            const auto found = std::find_if(golden.begin(), golden.end(),
                                            [&](const Json &g) { return g["path"] == actual["path"]; });
            QVERIFY2(found != golden.end(), actual["path"].dump().c_str());
            const Json &expected = *found;
#endif
            for (auto f = expected.begin(); f != expected.end(); ++f)
                QVERIFY2(actual[f.key()] == f.value(),
                         (expected["path"].get<std::string>() + " / " + f.key()
                          + diff(f.value(), actual[f.key()]).toStdString())
                             .c_str());
        }
    }

private slots:
    void profiles()
    {
        const Json golden = loadGolden("profiles.json");
        const auto loaded = profiles::loadProfiles(kRepo + QStringLiteral("/settings"));
        const Json &gp = golden["profiles"];
        QCOMPARE(qsizetype(loaded.profiles.size()), qsizetype(gp.size()));
        for (qsizetype i = 0; i < loaded.profiles.size(); ++i) {
            const Json actual = loaded.profiles[i].toJson();
            const Json &expected = gp[size_t(i)];
            for (auto f = expected.begin(); f != expected.end(); ++f)
                QVERIFY2(actual.contains(f.key()) && actual[f.key()] == f.value(),
                         (expected["source_file"].get<std::string>() + " / " + f.key()
                          + diff(f.value(), actual.value(f.key(), Json())).toStdString())
                             .c_str());
        }
        for (const auto &c : golden["matches"]) {
            const QString arch = c["arch"].is_null() ? QString() : py::q(c["arch"].get<std::string>());
            const auto p = profiles::matchProfile(py::q(c["name"].get<std::string>()), loaded.profiles, arch);
            const Json got = p.sourceFile ? Json(py::s(*p.sourceFile)) : Json(nullptr);
            QVERIFY2(got == c["match"], (c.dump() + " got " + got.dump()).c_str());
        }
    }

    void languages()
    {
        const Json golden = loadGolden("languages.json");
        l10n::LanguageCatalog catalog(kRepo + QStringLiteral("/assets/languages"),
                                      kFixtures + QStringLiteral("/empty-user-languages"));
        Json ids = Json::array();
        for (const auto &p : catalog.available())
            ids.push_back(py::s(p.qualifiedId()));
        QVERIFY2(ids == golden["available"], diff(golden["available"], ids).constData());
        QVERIFY(catalog.errors().isEmpty() == golden["errors"].empty());
        const Json &samples = golden["samples"];
        for (auto it = golden["translations"].begin(); it != golden["translations"].end(); ++it) {
            catalog.select(py::q(it.key()));
            for (size_t i = 0; i < samples.size(); ++i) {
                const std::string got = py::s(catalog.translateText(py::q(samples[i].get<std::string>())));
                QVERIFY2(got == it.value()[i].get<std::string>(),
                         (it.key() + " sample " + std::to_string(i) + ": expected '" + it.value()[i].get<std::string>()
                          + "' got '" + got + "'")
                             .c_str());
            }
        }
    }

    void themes()
    {
        const Json golden = loadGolden("themes.json");
        themes::ThemeCatalog catalog(kRepo + QStringLiteral("/assets/themes"),
                                     kFixtures + QStringLiteral("/empty-user-themes"));
        Json ids = Json::array();
        for (const auto &t : catalog.available())
            ids.push_back(py::s(t.qualifiedId()));
        QVERIFY2(ids == golden["available"], diff(golden["available"], ids).constData());
        QCOMPARE(catalog.isValidBuiltinSet(), golden["valid_builtin_set"].get<bool>());
        for (auto it = golden["stylesheets"].begin(); it != golden["stylesheets"].end(); ++it) {
            const std::string css = py::s(themes::themeStylesheet(catalog.get(py::q(it.key()))));
            QVERIFY2(css == it.value().get<std::string>(), (it.key() + "\n" + css).c_str());
        }
    }
};

QTEST_GUILESS_MAIN(ParityTest)
#include "test_parity.moc"
