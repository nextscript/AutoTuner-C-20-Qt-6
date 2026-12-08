// Parity of the binary / fork resolver against golden/resolver.json. The
// golden tree is rebuilt in a temporary folder; results are compared with the
// tree root replaced by "<ROOT>". Windows semantics only.

#include "launcher/BinaryResolver.h"
#include "settings/AppSettings.h"

#include <QDir>
#include <QFile>
#include <QRegularExpression>
#include <QSet>
#include <QTemporaryDir>
#include <QTest>

using namespace autotuner;
using namespace autotuner::launcher;

namespace {

const Json &golden()
{
    static Json data = [] {
        QFile f(QStringLiteral(AUTOTUNER_TEST_FIXTURES "/golden/resolver.json"));
        if (!f.open(QIODevice::ReadOnly))
            qFatal("missing resolver.json");
        const QByteArray b = f.readAll();
        return Json::parse(b.constData(), b.constData() + b.size());
    }();
    return data;
}

QString q(const Json &v)
{
    return QString::fromStdString(v.get<std::string>());
}

Json optJson(const std::optional<QString> &v)
{
    return v ? Json(v->toStdString()) : Json(nullptr);
}

} // namespace

class ResolverParityTest : public QObject {
    Q_OBJECT
    QTemporaryDir tmp_;
    QString root_;
    QString previousCwd_;

    QString rel(const QString &value) const
    {
        if (value.startsWith(root_, Qt::CaseInsensitive))
            return QStringLiteral("<ROOT>") + value.mid(root_.size());
        return value;
    }
    Json relJson(const std::optional<QString> &v) const
    {
        return v ? Json(rel(*v).toStdString()) : Json(nullptr);
    }
    ResolverContext context(const Json &envRel, const std::string &key = std::string()) const
    {
        const Json &g = golden();
        ResolverContext ctx;
        ctx.windows = true;
        ctx.scriptDir = root_ + QLatin1Char('\\') + QDir::toNativeSeparators(q(g["script"]));
        ctx.cwd = root_ + QLatin1Char('\\') + QDir::toNativeSeparators(q(g["cwd"]));
        if (!envRel.is_null()) {
            const QString e = q(envRel);
            ctx.llamaCppDir = e.startsWith(QLatin1String("..")) ? e : root_ + QLatin1Char('\\') + QDir::toNativeSeparators(e);
        }
        if (g.contains("saved") && g["saved"].contains(key))
            for (const auto &s : g["saved"][key])
                ctx.savedBuildRoots << settings::pyResolve(root_ + QLatin1Char('\\') + QDir::toNativeSeparators(q(s)));
        const QString r = root_;
        ctx.which = [r](const QString &name) -> std::optional<QString> {
            const Json &w = golden()["which"];
            const std::string key = name.toStdString();
            if (!w.contains(key))
                return std::nullopt;
            return r + QLatin1Char('\\') + QDir::toNativeSeparators(q(w[key]));
        };
        return ctx;
    }

private slots:
    void initTestCase()
    {
#ifndef Q_OS_WIN
        QSKIP("resolver golden encodes Windows executable rules (.exe)");
#endif
        QVERIFY(tmp_.isValid());
        root_ = settings::pyResolve(tmp_.path() + QStringLiteral("/tree"));
        const Json &g = golden();
        for (const auto &d : g["dirs"])
            QVERIFY(QDir().mkpath(root_ + QLatin1Char('/') + q(d)));
        for (const auto &f : g["files"]) {
            const QString path = root_ + QLatin1Char('/') + q(f);
            QVERIFY(QDir().mkpath(QFileInfo(path).path()));
            QFile file(path);
            QVERIFY(file.open(QIODevice::WriteOnly));
            file.write("x");
        }
        previousCwd_ = QDir::currentPath();
    }

    void cleanupTestCase()
    {
        if (!previousCwd_.isEmpty())
            QDir::setCurrent(previousCwd_);
    }

    void contexts()
    {
        const Json &g = golden();
        for (auto it = g["contexts"].begin(); it != g["contexts"].end(); ++it) {
            const ResolverContext ctx = context(it.value(), it.key());
            QVERIFY(QDir::setCurrent(ctx.cwd));
            const Json &want = g["results"][it.key()];
            const std::string where = "context " + it.key();

            Json roots = Json::array();
            for (const QString &r : candidateSearchRoots(ctx))
                roots.push_back(rel(r).toStdString());
            QVERIFY2(roots == want["roots"], (where + " roots " + roots.dump() + "\nwant " + want["roots"].dump()).c_str());

            const QList<Fork> forks = discoverLlamaForks(ctx);
            Json fj = Json::array();
            for (const auto &f : forks)
                fj.push_back(Json::array({f.first.toStdString(), rel(f.second).toStdString()}));
            QVERIFY2(fj == want["forks"], (where + " forks " + fj.dump() + "\nwant " + want["forks"].dump()).c_str());

            for (auto qit = want["resolve"].begin(); qit != want["resolve"].end(); ++qit) {
                QString query = QString::fromStdString(qit.key());
                query.replace(QStringLiteral("<ROOT>"), root_);
                const QString got = rel(resolveServerBinary(query, ctx));
                QVERIFY2(got.toStdString() == qit.value().get<std::string>(),
                         (where + " resolve '" + qit.key() + "' got " + got.toStdString() + " want "
                          + qit.value().get<std::string>())
                             .c_str());
            }
            for (const auto &d : want["diffusion"]) {
                const QString got = rel(resolveDiffusionBinary(q(d[0]), d[1].is_null() ? QString() : q(d[1]), ctx));
                QVERIFY2(got.toStdString() == d[2].get<std::string>(),
                         (where + " diffusion " + d.dump() + " got " + got.toStdString()).c_str());
            }
            for (const auto &d : want["default_index"]) {
                std::optional<QString> pref;
                if (!d[0].is_null())
                    pref = q(d[0]).replace(QStringLiteral("<ROOT>"), root_);
                const int got = defaultForkIndex(forks, pref);
                QVERIFY2(got == d[1].get<int>(), (where + " default " + d.dump() + " got " + std::to_string(got)).c_str());
            }
            if (want.contains("compatible_draft")) {
                tuning::RuntimeProbe probe = tuning::RuntimeProbe::native();
                probe.buildNumber = [](const QString &binary) -> std::optional<int> {
                    static const QRegularExpression re(QStringLiteral("[\\\\/_]b(\\d+)_"));
                    const auto m = re.match(binary);
                    return m.hasMatch() ? std::optional<int>(m.captured(1).toInt()) : std::nullopt;
                };
                probe.hasMarkers = [](const QString &, const QStringList &) { return false; };
                // Never execute the fake binaries of the test tree (Windows
                // would show a modal "16-bit application" dialog).
                probe.versionOutput = [](const QString &) { return QString(); };
                probe.supportedFlags = [](const QString &) -> std::optional<QSet<QString>> { return std::nullopt; };
                probe.readMetadata = [](const QString &) { return Json::object(); };
                for (const auto &d : want["compatible_draft"]) {
                    std::optional<gguf::ModelEntry> draft;
                    const Json &md = g["draft_cases"][d[0].get<std::string>()];
                    if (!md.is_null()) {
                        gguf::ModelEntry e;
                        e.path = QStringLiteral("Draft-DFlash2.gguf");
                        e.name = QStringLiteral("Draft-DFlash2");
                        e.group = QStringLiteral(".");
                        e.sizeBytes = 1;
                        e.metadata = md;
                        draft = e;
                    }
                    const QString preferred = root_ + QLatin1Char('\\') + QDir::toNativeSeparators(q(d[1]));
                    const Json got = relJson(
                        findCompatibleDraftServer(draft ? &*draft : nullptr, preferred, ctx, std::nullopt, probe));
                    QVERIFY2(got == d[2], (where + " compatible_draft " + d.dump() + " got " + got.dump()).c_str());
                }
                for (const auto &d : want["compatible_model"]) {
                    gguf::ModelEntry model;
                    model.path = QStringLiteral("Model.gguf");
                    model.name = QStringLiteral("Model");
                    model.group = QStringLiteral(".");
                    model.sizeBytes = 1;
                    model.metadata = g["model_cases"][d[0].get<std::string>()];
                    const Json &ps = g["profile_cases"][d[1].get<std::string>()];
                    std::optional<profiles::ModelProfile> profile;
                    if (!ps.is_null()) {
                        profiles::ModelProfile p;
                        p.displayName = q(ps["display_name"]);
                        p.minLlamaBuild = ps.value("min_llama_build", 0);
                        p.runtimeBlockReason = QString::fromStdString(ps.value("runtime_block_reason", std::string()));
                        profile = p;
                    }
                    const QString preferred = root_ + QLatin1Char('\\') + QDir::toNativeSeparators(q(d[2]));
                    const Json got = relJson(
                        findCompatibleModelServer(model, profile ? &*profile : nullptr, preferred, ctx, std::nullopt, probe));
                    QVERIFY2(got == d[3], (where + " compatible_model " + d.dump() + " got " + got.dump()).c_str());
                }
            }
            for (const auto &d : want["in_fork"]) {
                const QString path = q(d[0]).replace(QStringLiteral("<ROOT>"), root_);
                const Json got = relJson(serverBinaryInFork(path, true));
                QVERIFY2(got == d[1], (where + " in_fork " + d.dump() + " got " + got.dump()).c_str());
            }
        }
    }

    void names()
    {
        for (const auto &c : golden()["names"]) {
            const QString n = q(c["name"]);
            QCOMPARE(optJson(forkBackend(n)), c["backend"]);
            QCOMPARE(forkFamily(n).toStdString(), c["family"].get<std::string>());
            for (const char *field : {"sort", "sort_hip"}) {
                const auto k = forkNameSortKey(n, std::string(field) == "sort_hip" ? std::optional<QString>(QStringLiteral("hip"))
                                                                                   : std::nullopt);
                const Json got = Json::array({k.family.toStdString(), k.backendless.toStdString(), k.backendRank,
                                              k.lower.toStdString()});
                QVERIFY2(got == c[field], (c.dump() + " " + field + " got " + got.dump()).c_str());
            }
            for (const char *field : {"newest", "newest_vk"}) {
                const auto k = forkNewestFirstKey(
                    n, std::string(field) == "newest_vk" ? std::optional<QString>(QStringLiteral("vulkan")) : std::nullopt);
                Json version = Json::array();
                for (long long v : k.version)
                    version.push_back(v);
                const Json got = Json::array({k.family.toStdString(), k.backendRank, version, k.lower.toStdString()});
                QVERIFY2(got == c[field], (c.dump() + " " + field + " got " + got.dump()).c_str());
            }
        }
    }

    void helpers()
    {
        const Json &g = golden();
        for (auto it = g["subpaths"].begin(); it != g["subpaths"].end(); ++it) {
            Json got = Json::array();
            for (const QString &s : binarySubpaths(QString::fromStdString(it.key()), true))
                got.push_back(s.toStdString());
            QCOMPARE(got, it.value());
        }
        for (auto it = g["arch"].begin(); it != g["arch"].end(); ++it)
            QCOMPARE(diffusionBinaryForArch(QString::fromStdString(it.key())).toStdString(),
                     it.value().get<std::string>());
        for (const auto &c : g["required"]) {
            profiles::ModelProfile p;
            if (!c["server_binary"].is_null())
                p.serverBinary = q(c["server_binary"]);
            QVERIFY2(optJson(requiredForkName(p)) == c["out"], c.dump().c_str());
        }
        for (const auto &c : g["explicit"]) {
            QStringList argv;
            for (const auto &a : c["argv"])
                argv << q(a);
            QVERIFY2(serverWasExplicit(argv) == c["out"].get<bool>(), c.dump().c_str());
        }
    }
};

QTEST_GUILESS_MAIN(ResolverParityTest)
#include "test_resolver.moc"
