// Port of auto_tuner.py's binary / fork discovery. Paths are handled as
// strings with Python's str(Path) rendering (native separators) so that the
// values handed to llama.cpp and printed to the user match the original.

#include "launcher/BinaryResolver.h"

#include "core/AppPaths.h"
#include "settings/AppSettings.h"

#include <QCoreApplication>
#include <QDir>
#include <QDirIterator>
#include <QFileInfo>
#include <QRegularExpression>
#include <QSet>
#include <QStandardPaths>

#include <algorithm>
#include <tuple>

namespace autotuner::launcher {

namespace {

using settings::normcase;
using settings::pathStr;
using settings::pyResolve;

QChar sepFor(bool windows)
{
    return windows ? QLatin1Char('\\') : QLatin1Char('/');
}

bool isAbsPath(const QString &p, bool windows)
{
    if (windows)
        return (p.size() >= 3 && p.at(1) == QLatin1Char(':') && (p.at(2) == QLatin1Char('\\') || p.at(2) == QLatin1Char('/')))
               || p.startsWith(QStringLiteral("\\\\")) || p.startsWith(QStringLiteral("//"));
    return p.startsWith(QLatin1Char('/'));
}

// Path(a) / b
QString pjoin(const QString &a, const QString &b, bool windows)
{
    if (isAbsPath(b, windows))
        return pathStr(b);
    return pathStr(a + sepFor(windows) + b);
}

// Path.parts
QStringList pathParts(const QString &raw, bool windows)
{
    const QString p = pathStr(raw);
    if (p == QLatin1String("."))
        return {};
    QStringList parts;
    QString rest = p;
    if (windows) {
        if (p.size() >= 3 && p.at(1) == QLatin1Char(':') && p.at(2) == QLatin1Char('\\')) {
            parts << p.left(3);
            rest = p.mid(3);
        } else if (p.size() >= 2 && p.at(1) == QLatin1Char(':')) {
            parts << p.left(2);
            rest = p.mid(2);
        } else if (p.startsWith(QLatin1Char('\\'))) {
            parts << QStringLiteral("\\");
            rest = p.mid(1);
        }
    } else if (p.startsWith(QLatin1Char('/'))) {
        parts << QStringLiteral("/");
        rest = p.mid(1);
    }
    for (const QString &part : rest.split(sepFor(windows), Qt::SkipEmptyParts))
        parts << part;
    return parts;
}

// Path.name
QString nameOf(const QString &raw, bool windows)
{
    const QString p = pathStr(raw);
    if (p == QLatin1String("."))
        return {};
    if (windows && ((p.size() == 3 && p.at(1) == QLatin1Char(':')) || p == QLatin1String("\\")))
        return {};
    if (!windows && p == QLatin1String("/"))
        return {};
    const qsizetype i = p.lastIndexOf(sepFor(windows));
    QString name = i < 0 ? p : p.mid(i + 1);
    if (windows && i < 0 && name.size() == 2 && name.at(1) == QLatin1Char(':'))
        return {};
    return name;
}

// Path.parent
QString parentOf(const QString &raw, bool windows)
{
    const QString p = pathStr(raw);
    if (windows) {
        if (p.size() == 3 && p.at(1) == QLatin1Char(':'))
            return p;
        const qsizetype i = p.lastIndexOf(QLatin1Char('\\'));
        if (i < 0)
            return (p.size() >= 2 && p.at(1) == QLatin1Char(':')) ? p.left(2) : QStringLiteral(".");
        if (i == 2 && p.at(1) == QLatin1Char(':'))
            return p.left(3);
        if (i == 0)
            return QStringLiteral("\\");
        return p.left(i);
    }
    if (p == QLatin1String("/"))
        return p;
    const qsizetype i = p.lastIndexOf(QLatin1Char('/'));
    if (i < 0)
        return QStringLiteral(".");
    if (i == 0)
        return QStringLiteral("/");
    return p.left(i);
}

// [base, *list(base.parents)[:n]]
QStringList chainOf(const QString &base, int n, bool windows)
{
    QStringList chain{base};
    QString cur = pathStr(base);
    for (int i = 0; i < n; ++i) {
        const QString parent = parentOf(cur, windows);
        if (parent == cur)
            break;
        chain << parent;
        cur = parent;
    }
    return chain;
}

QString pathKey(const QString &p, bool windows)
{
    return windows ? normcase(p) : p;
}

// Path.suffix
QString suffixOf(const QString &name)
{
    const qsizetype i = name.lastIndexOf(QLatin1Char('.'));
    if (i <= 0 || i == name.size() - 1)
        return {};
    return name.mid(i);
}

// Path.iterdir() as (parent / name) strings; nullopt on OSError.
std::optional<QStringList> iterdir(const QString &dir, bool windows)
{
    const QFileInfo fi(dir);
    if (!fi.isDir())
        return std::nullopt;
    QStringList out;
    QDirIterator it(dir, QDir::AllEntries | QDir::NoDotAndDotDot | QDir::Hidden | QDir::System);
    while (it.hasNext()) {
        it.next();
        out << pjoin(dir, it.fileName(), windows);
    }
    return out;
}

bool isDirPath(const QString &p)
{
    return QFileInfo(p).isDir();
}

bool existsPath(const QString &p)
{
    return QFileInfo::exists(p);
}

const QRegularExpression &forkVersionRe()
{
    static const QRegularExpression re(
        QStringLiteral("(?:^|_)(?:b\\d+(?:_dev)?(?:_[0-9a-f]{7,40})?|v?\\d+\\.\\d+\\.\\d+)(?=_|$)"),
        QRegularExpression::CaseInsensitiveOption);
    return re;
}

const QRegularExpression &forkBackendRe()
{
    static const QRegularExpression re(QStringLiteral("(?:^|_)(vulkan|hip)(?=_llama(?:\\.cpp)?$)"),
                                       QRegularExpression::CaseInsensitiveOption);
    return re;
}

void debugLine(const ResolverContext &ctx, const QString &line)
{
    if (ctx.debug)
        ctx.debug(line);
}

QString scriptDirResolved(const ResolverContext &ctx)
{
    return pyResolve(ctx.scriptDir);
}

} // namespace

ResolverContext ResolverContext::native()
{
    ResolverContext ctx;
    ctx.scriptDir = QDir::toNativeSeparators(QCoreApplication::applicationDirPath());
    ctx.cwd = QDir::toNativeSeparators(QDir::currentPath());
    ctx.llamaCppDir = qEnvironmentVariable("LLAMA_CPP_DIR");
#ifdef Q_OS_WIN
    ctx.windows = true;
#else
    ctx.windows = false;
#endif
    {
        QSet<QString> seenRoots;
        auto addRoot = [&](const QString &raw) {
            if (raw.trimmed().isEmpty())
                return;
            const QString rp = pyResolve(pathStr(expandUser(raw)));
            const QString key = pathKey(rp, ctx.windows);
            if (seenRoots.contains(key) || !existsPath(rp))
                return;
            seenRoots.insert(key);
            ctx.savedBuildRoots << rp;
        };
        for (const settings::PathEnabled &entry : settings::getLlamaBuildPaths())
            if (entry.second)
                addRoot(entry.first);
        if (const auto container = settings::getForkContainerPath())
            addRoot(*container);
        if (const auto fork = settings::getForkPath()) {
            addRoot(*fork);
            addRoot(parentOf(pathStr(expandUser(*fork)), ctx.windows));
        }
    }
    const QString cwd = ctx.cwd;
    const bool windows = ctx.windows;
    ctx.which = [cwd, windows](const QString &name) -> std::optional<QString> {
        // shutil.which: on Windows the current directory is searched first
        // unless NoDefaultCurrentDirectoryInExePath is set.
        if (windows && !qEnvironmentVariableIsSet("NoDefaultCurrentDirectoryInExePath")) {
            QStringList exts{QString()};
            for (const QString &e : qEnvironmentVariable("PATHEXT", QStringLiteral(".COM;.EXE;.BAT;.CMD"))
                                        .split(QLatin1Char(';'), Qt::SkipEmptyParts))
                exts << e;
            for (const QString &e : exts) {
                const QString candidate = pjoin(cwd, name + e, true);
                if (QFileInfo(candidate).isFile() && (!e.isEmpty() || !suffixOf(name).isEmpty()))
                    return candidate;
            }
        }
        const QString found = QStandardPaths::findExecutable(name);
        if (found.isEmpty())
            return std::nullopt;
        return QDir::toNativeSeparators(found);
    };
    return ctx;
}

QStringList nativeBinarySuffixes(bool windows)
{
    return windows ? QStringList{QStringLiteral(".exe")} : QStringList{QString()};
}

QStringList binarySubpaths(const QString &binaryName, bool windows)
{
    const QString stem = binaryName.toLower().endsWith(QLatin1String(".exe")) ? binaryName.left(binaryName.size() - 4)
                                                                              : binaryName;
    const QStringList bases{QStringLiteral("build/bin/Release/"), QStringLiteral("build/bin/Debug/"),
                            QStringLiteral("build/bin/"), QStringLiteral("build/"), QString()};
    QStringList out;
    for (const QString &base : bases)
        for (const QString &suffix : nativeBinarySuffixes(windows)) {
            const QString candidate = base + stem + suffix;
            if (!out.contains(candidate))
                out << candidate;
        }
    return out;
}

QStringList serverSubpaths(bool windows)
{
    return binarySubpaths(QStringLiteral("llama-server"), windows);
}

bool isRunnableBinary(const QString &path, bool windows)
{
    const QFileInfo fi(path);
    if (!fi.isFile())
        return false;
    const QString suffix = suffixOf(nameOf(path, windows)).toLower();
    if (windows)
        return suffix == QLatin1String(".exe") || suffix == QLatin1String(".bat") || suffix == QLatin1String(".cmd")
               || suffix == QLatin1String(".com");
    if (suffix == QLatin1String(".exe"))
        return false;
    return fi.isExecutable();
}

QString diffusionBinaryForArch(const QString &arch)
{
    if (!arch.isEmpty() && arch.toLower().contains(QLatin1String("gemma")))
        return QStringLiteral("llama-diffusion-gemma-cli");
    return QStringLiteral("llama-diffusion-cli");
}

std::optional<QString> forkBackend(const QString &name)
{
    const auto m = forkBackendRe().match(name.toLower());
    if (!m.hasMatch())
        return std::nullopt;
    return m.captured(1).toLower();
}

QString forkFamily(const QString &name)
{
    QString n = name.toLower();
    if (n.endsWith(QLatin1String(".cpp")))
        n.chop(4);
    n.replace(forkVersionRe(), QString());
    while (n.startsWith(QLatin1Char('_')))
        n.remove(0, 1);
    static const QRegularExpression backendTail(QStringLiteral("(^|_)(?:vulkan|hip)(?=_llama$)"));
    n.replace(backendTail, QString());
    while (n.startsWith(QLatin1Char('_')))
        n.remove(0, 1);
    return n;
}

bool ForkSortKey::operator<(const ForkSortKey &o) const
{
    if (family != o.family)
        return family < o.family;
    if (backendless != o.backendless)
        return backendless < o.backendless;
    if (backendRank != o.backendRank)
        return backendRank < o.backendRank;
    return lower < o.lower;
}

ForkSortKey forkNameSortKey(const QString &name, const std::optional<QString> &preferredBackend)
{
    const QString lower = name.toLower();
    const auto backend = forkBackend(lower);
    int rank = 0;
    if (preferredBackend && !preferredBackend->isEmpty()) {
        rank = backend == preferredBackend ? 0 : (backend ? 1 : 2);
    } else if (!backend) {
        rank = 2;
    } else if (*backend == QLatin1String("vulkan")) {
        rank = 0;
    } else if (*backend == QLatin1String("hip")) {
        rank = 1;
    } else {
        rank = 3;
    }
    QString backendless = lower;
    backendless.replace(forkBackendRe(), QString());
    return {forkFamily(lower), backendless, rank, lower};
}

bool ForkNewestKey::operator<(const ForkNewestKey &o) const
{
    if (family != o.family)
        return family < o.family;
    if (backendRank != o.backendRank)
        return backendRank < o.backendRank;
    if (version != o.version)
        return version < o.version;
    return lower < o.lower;
}

ForkNewestKey forkNewestFirstKey(const QString &name, const std::optional<QString> &preferredBackend)
{
    const ForkSortKey k = forkNameSortKey(name, preferredBackend);
    static const QRegularExpression buildRe(QStringLiteral("(?:^|_)b(\\d+)(?=_|$)"),
                                            QRegularExpression::CaseInsensitiveOption);
    static const QRegularExpression semverRe(QStringLiteral("(?:^|_)v?(\\d+)\\.(\\d+)\\.(\\d+)(?=_|$)"),
                                             QRegularExpression::CaseInsensitiveOption);
    std::vector<long long> version;
    const auto b = buildRe.match(k.lower);
    const auto sv = semverRe.match(k.lower);
    if (b.hasMatch()) {
        version = {0, -b.captured(1).toLongLong()};
    } else if (sv.hasMatch()) {
        version = {1, -sv.captured(1).toLongLong(), -sv.captured(2).toLongLong(), -sv.captured(3).toLongLong()};
    } else {
        version = {2};
    }
    return {k.family, k.backendRank, version, k.lower};
}

int defaultForkIndex(const QList<Fork> &forks, const std::optional<QString> &preferred)
{
    if (forks.isEmpty())
        return 0;
    QStringList names;
    for (const auto &f : forks)
        names << f.first;
    QString family = QStringLiteral("llama");
    std::optional<QString> backend;
#ifdef Q_OS_WIN
    const bool windows = true;
#else
    const bool windows = false;
#endif
    if (preferred) {
        const QString wanted = normcase(pyResolve(*preferred));
        for (int i = 0; i < forks.size(); ++i)
            if (normcase(pyResolve(forks[i].second)) == wanted)
                return i;
        family = forkFamily(nameOf(*preferred, windows));
        backend = forkBackend(nameOf(*preferred, windows));
    } else {
        for (int i = 0; i < names.size(); ++i)
            if (names[i].toLower() == QLatin1String("llama.cpp"))
                return i;
    }
    for (const QString &wantedFamily : {family, QStringLiteral("llama")}) {
        int best = -1;
        for (int i = 0; i < names.size(); ++i) {
            if (forkFamily(names[i]) != wantedFamily)
                continue;
            if (best < 0 || forkNewestFirstKey(names[i], backend) < forkNewestFirstKey(names[best], backend))
                best = i;
        }
        if (best >= 0)
            return best;
    }
    return 0;
}

QStringList candidateSearchRoots(const ResolverContext &ctx)
{
    const bool w = ctx.windows;
    QStringList roots;
    QSet<QString> seen;
    auto add = [&](const QString &p) {
        // A path without ".." that does not exist lexically cannot exist after
        // resolution either; skip the (expensive) resolve unless debugging,
        // where Python prints every resolved candidate.
        const QString lexical = pathStr(expandUser(p));
        if (!ctx.debug && !lexical.contains(QStringLiteral("..")) && isAbsPath(lexical, w) && !existsPath(lexical))
            return;
        const QString rp = pyResolve(p);
        debugLine(ctx, QStringLiteral("Checking path: %1").arg(rp));
        const QString key = pathKey(rp, w);
        if (seen.contains(key) || !existsPath(rp))
            return;
        seen.insert(key);
        roots << rp;
    };
    static const QRegularExpression llamaRe(QStringLiteral("llama"), QRegularExpression::CaseInsensitiveOption);

    const QString envDir = ctx.llamaCppDir;
    debugLine(ctx, QStringLiteral("LLAMA_CPP_DIR: %1").arg(envDir.isEmpty() ? QStringLiteral("None") : envDir));
    if (!envDir.isEmpty()) {
        add(envDir);
        const QString parent = pathStr(expandUser(envDir));
        if (const auto entries = iterdir(parentOf(parent, w), w)) {
            const auto preferredBackend = forkBackend(nameOf(parent, w));
            QStringList siblings;
            for (const QString &s : *entries)
                if (isDirPath(s) && llamaRe.match(nameOf(s, w)).hasMatch())
                    siblings << s;
            std::stable_sort(siblings.begin(), siblings.end(), [&](const QString &x, const QString &y) {
                return forkNameSortKey(nameOf(x, w), preferredBackend) < forkNameSortKey(nameOf(y, w), preferredBackend);
            });
            for (const QString &s : siblings)
                add(s);
        }
        if (const auto entries = iterdir(parent, w)) {
            QStringList children;
            for (const QString &c : *entries)
                if (isDirPath(c) && llamaRe.match(nameOf(c, w)).hasMatch())
                    children << c;
            std::stable_sort(children.begin(), children.end(), [&](const QString &x, const QString &y) {
                return forkNameSortKey(nameOf(x, w)) < forkNameSortKey(nameOf(y, w));
            });
            for (const QString &c : children)
                add(c);
        }
        add(pjoin(parentOf(parent, w), QStringLiteral("BitNet"), w));
    }

    static const QStringList commonSubs{
        QStringLiteral("llama.cpp"),          QStringLiteral("1b_llama.cpp"),          QStringLiteral("2b_llama.cpp"),
        QStringLiteral("ik_llama.cpp"),       QStringLiteral("tq_llama.cpp"),          QStringLiteral("atq_llama.cpp"),
        QStringLiteral("d_llama.cpp"),        QStringLiteral("BitNet"),                QStringLiteral("ai-local/llama.cpp"),
        QStringLiteral("ai-local/1b_llama.cpp"), QStringLiteral("ai-local/2b_llama.cpp"),
        QStringLiteral("ai-local/ik_llama.cpp"), QStringLiteral("ai-local/tq_llama.cpp"),
        QStringLiteral("ai-local/d_llama.cpp")};
    for (const QString &base : {scriptDirResolved(ctx), pathStr(ctx.cwd)})
        for (const QString &p : chainOf(base, 5, w))
            for (const QString &sub : commonSubs)
                add(pjoin(p, sub, w));

    // Saved build folders / selected fork of the GUI, only without an explicit LLAMA_CPP_DIR so an
    // explicit fork selection is never overridden by newer builds in another folder.
    if (envDir.isEmpty()) {
        for (const QString &savedRoot : ctx.savedBuildRoots) {
            add(savedRoot);
            if (const auto entries = iterdir(savedRoot, w)) {
                QStringList children;
                for (const QString &c : *entries)
                    if (isDirPath(c) && llamaRe.match(nameOf(c, w)).hasMatch())
                        children << c;
                std::stable_sort(children.begin(), children.end(), [&](const QString &x, const QString &y) {
                    return forkNameSortKey(nameOf(x, w)) < forkNameSortKey(nameOf(y, w));
                });
                for (const QString &c : children)
                    add(c);
            }
        }
    }
    return roots;
}

QString resolveServerBinary(const QString &userValue, const ResolverContext &ctx)
{
    const bool w = ctx.windows;
    const QString p = pathStr(expandUser(userValue));
    if (isAbsPath(p, w) && isRunnableBinary(p, w))
        return p;

    const bool hasSep = userValue.contains(sepFor(w)) || (w && userValue.contains(QLatin1Char('/')));
    const QStringList serverSubs = serverSubpaths(w);

    if (hasSep && !isAbsPath(p, w)) {
        const QStringList parts = pathParts(p, w);
        const QString forkName = parts.isEmpty() ? QString() : parts.first().toLower();
        const std::optional<QString> inner =
            parts.size() > 1 ? std::optional<QString>(pathStr(parts.mid(1).join(sepFor(w)))) : std::nullopt;
        if (inner && !forkName.isEmpty()) {
            QStringList roots = candidateSearchRoots(ctx);
            const auto requestedBackend = forkBackend(forkName);
            std::optional<QString> selected;
            if (!ctx.llamaCppDir.isEmpty())
                selected = pyResolve(ctx.llamaCppDir);
            const auto preferredBackend =
                requestedBackend ? requestedBackend : (selected ? forkBackend(nameOf(*selected, w)) : std::nullopt);
            const QString selectedKey = selected ? pathKey(*selected, w) : QString();
            std::stable_sort(roots.begin(), roots.end(), [&](const QString &x, const QString &y) {
                const bool nx = !selected || pathKey(x, w) != selectedKey;
                const bool ny = !selected || pathKey(y, w) != selectedKey;
                if (nx != ny)
                    return !nx;
                return forkNewestFirstKey(nameOf(x, w), preferredBackend)
                       < forkNewestFirstKey(nameOf(y, w), preferredBackend);
            });
            for (const QString &root : roots) {
                QString rootBase = nameOf(root, w).toLower();
                const auto rootBackend = forkBackend(rootBase);
                if (requestedBackend && rootBackend && *rootBackend != *requestedBackend)
                    continue;
                if (rootBase.endsWith(QLatin1String(".cpp")))
                    rootBase.chop(4);
                if (rootBase.startsWith(forkName) || forkName.startsWith(rootBase)
                    || forkFamily(rootBase).startsWith(forkFamily(forkName))
                    || forkFamily(forkName).startsWith(forkFamily(rootBase))) {
                    const QString candidate = pjoin(root, *inner, w);
                    if (isRunnableBinary(candidate, w)) {
                        debugLine(ctx, QStringLiteral("Found candidate: %1").arg(candidate));
                        return candidate;
                    }
                    for (const QString &sub : serverSubs) {
                        const QString c1 = pjoin(root, sub, w);
                        if (isRunnableBinary(c1, w)) {
                            debugLine(ctx, QStringLiteral("Found candidate in fork subpath: %1").arg(c1));
                            return c1;
                        }
                        const QString c2 = pjoin(c1, *inner, w);
                        if (isRunnableBinary(c2, w)) {
                            debugLine(ctx, QStringLiteral("Found candidate in fork subpath with inner: %1").arg(c2));
                            return c2;
                        }
                    }
                }
            }
        }
    }

    QStringList anchors;
    QSet<QString> seen;
    for (const QString &base : {scriptDirResolved(ctx), pathStr(ctx.cwd)})
        for (const QString &a : chainOf(base, 5, w)) {
            const QString ra = pyResolve(a);
            const QString key = pathKey(ra, w);
            if (seen.contains(key))
                continue;
            seen.insert(key);
            anchors << ra;
        }
    for (const QString &a : anchors) {
        const QString candidate = pjoin(a, p, w);
        if (isRunnableBinary(candidate, w)) {
            debugLine(ctx, QStringLiteral("Found candidate in anchors: %1").arg(candidate));
            return candidate;
        }
    }

    if (!hasSep && ctx.which) {
        if (const auto found = ctx.which(userValue))
            return *found;
    }

    QString name = nameOf(userValue, w);
    if (name.isEmpty())
        name = QStringLiteral("llama-server");
    QStringList candidateSubpaths;
    if (name == QLatin1String("llama-server") || name == QLatin1String("llama-server.exe"))
        candidateSubpaths = serverSubs;
    else
        candidateSubpaths = {QStringLiteral("build/bin/Release/") + name, QStringLiteral("build/bin/Debug/") + name,
                             QStringLiteral("build/bin/") + name, QStringLiteral("build/") + name, name};
    for (const QString &root : candidateSearchRoots(ctx))
        for (const QString &sub : candidateSubpaths) {
            const QString candidate = pjoin(root, sub, w);
            if (isRunnableBinary(candidate, w)) {
                debugLine(ctx, QStringLiteral("Found candidate in subpaths: %1").arg(candidate));
                return candidate;
            }
        }
    debugLine(ctx, QStringLiteral("Defaulting to user value: %1").arg(userValue));
    return userValue;
}

std::optional<QString> serverBinaryInFork(const QString &root, bool windows)
{
    for (const QString &sub : serverSubpaths(windows)) {
        const QString candidate = pjoin(root, sub, windows);
        if (isRunnableBinary(candidate, windows))
            return candidate;
    }
    return std::nullopt;
}

std::optional<QString> findCompatibleDraftServer(const gguf::ModelEntry *draftModel, const QString &preferredBinary,
                                                 const ResolverContext &ctx,
                                                 const std::optional<QList<Fork>> &discoveredForks,
                                                 const tuning::RuntimeProbe &probe)
{
    const auto check = tuning::checkDraftModelBuild(draftModel, preferredBinary, nullptr, probe);
    const bool needsSearch =
        draftModel != nullptr && draftModel->isDflash2Drafter() && (!check.allowed || !check.message.isEmpty());
    if (!needsSearch)
        return preferredBinary;
    const QString preferredKey = normcase(pathStr(preferredBinary));
    const QList<Fork> forks = discoveredForks ? *discoveredForks : discoverLlamaForks(ctx);
    for (const auto &fork : forks) {
        const auto candidate = serverBinaryInFork(fork.second, ctx.windows);
        if (!candidate || normcase(*candidate) == preferredKey)
            continue;
        const auto c = tuning::checkDraftModelBuild(draftModel, *candidate, nullptr, probe);
        if (c.allowed && c.message.isEmpty())
            return *candidate;
    }
    return check.allowed ? std::optional<QString>(preferredBinary) : std::nullopt;
}

std::optional<QString> findCompatibleModelServer(const gguf::ModelEntry &model, const profiles::ModelProfile *profile,
                                                 const QString &preferredBinary, const ResolverContext &ctx,
                                                 const std::optional<QList<Fork>> &discoveredForks,
                                                 const tuning::RuntimeProbe &probe)
{
    const bool w = ctx.windows;
    const bool modelOk = tuning::checkModelBuild(model, preferredBinary, probe).allowed;
    bool profileOk = true;
    if (profile != nullptr) {
        if (!profile->runtimeBlockReason.isEmpty())
            return std::nullopt;
        profileOk = tuning::checkProfileBuild(*profile, preferredBinary, probe).allowed;
    }
    if (modelOk && profileOk)
        return preferredBinary;

    const QString preferredKey = normcase(pathStr(preferredBinary));
    // _binary_fork_backend: the backend token of the nearest ancestor folder that names one.
    std::optional<QString> preferredBackend;
    {
        const QStringList parts = pathParts(preferredBinary, w);
        for (qsizetype i = parts.size() - 2; i >= 0 && !preferredBackend; --i)
            preferredBackend = forkBackend(parts.at(i));
    }
    if (!preferredBackend && !ctx.llamaCppDir.isEmpty())
        preferredBackend = forkBackend(nameOf(ctx.llamaCppDir, w));

    QList<Fork> forks = discoveredForks ? *discoveredForks : discoverLlamaForks(ctx);
    struct Rank {
        int backendRank;
        int mainlineRank;
        std::vector<long long> version;
        QString family;
        QString lower;
    };
    auto rankOf = [&](const Fork &fork) {
        const ForkNewestKey k = forkNewestFirstKey(fork.first, preferredBackend);
        return Rank{k.backendRank, k.family == QLatin1String("llama") ? 0 : 1, k.version, k.family, k.lower};
    };
    std::stable_sort(forks.begin(), forks.end(), [&](const Fork &x, const Fork &y) {
        const Rank a = rankOf(x), b = rankOf(y);
        return std::tie(a.backendRank, a.mainlineRank, a.version, a.family, a.lower)
               < std::tie(b.backendRank, b.mainlineRank, b.version, b.family, b.lower);
    });
    for (const Fork &fork : forks) {
        const auto candidate = serverBinaryInFork(fork.second, w);
        if (!candidate || normcase(*candidate) == preferredKey)
            continue;
        if (!tuning::checkModelBuild(model, *candidate, probe).allowed)
            continue;
        if (profile != nullptr && !tuning::checkProfileBuild(*profile, *candidate, probe).allowed)
            continue;
        return *candidate;
    }
    return std::nullopt;
}

QString resolveDiffusionBinary(const QString &userValue, const QString &arch, const ResolverContext &ctx)
{
    const bool w = ctx.windows;
    const QString resolved = resolveServerBinary(userValue, ctx);
    if (isRunnableBinary(resolved, w))
        return resolved;
    const QString requestedName = userValue.isEmpty() ? QString() : nameOf(userValue, w);
    QStringList searchNames;
    for (const QString &name : {requestedName, diffusionBinaryForArch(arch), QStringLiteral("llama-diffusion-cli")})
        if (!name.isEmpty() && !searchNames.contains(name))
            searchNames << name;
    // The selected fork first, then its backend, then the newest build of each family: a
    // different fork's generic CLI must not win over the selected fork's own binary.
    QStringList roots = candidateSearchRoots(ctx);
    if (!ctx.llamaCppDir.isEmpty()) {
        const QString selectedRoot = pyResolve(pathStr(expandUser(ctx.llamaCppDir)));
        const QString selectedKey = pathKey(selectedRoot, w);
        const auto preferredBackend = forkBackend(nameOf(selectedRoot, w));
        std::stable_sort(roots.begin(), roots.end(), [&](const QString &x, const QString &y) {
            const bool nx = pathKey(x, w) != selectedKey, ny = pathKey(y, w) != selectedKey;
            if (nx != ny)
                return !nx;
            const ForkNewestKey kx = forkNewestFirstKey(nameOf(x, w), preferredBackend);
            const ForkNewestKey ky = forkNewestFirstKey(nameOf(y, w), preferredBackend);
            if (kx.backendRank != ky.backendRank)
                return kx.backendRank < ky.backendRank;
            return kx < ky;
        });
    }
    for (const QString &binaryName : searchNames)
        for (const QString &root : roots)
            for (const QString &sub : binarySubpaths(binaryName, w)) {
                const QString candidate = pjoin(root, sub, w);
                if (isRunnableBinary(candidate, w)) {
                    debugLine(ctx, QStringLiteral("Found diffusion binary: %1").arg(candidate));
                    return candidate;
                }
            }
    if (ctx.which)
        for (const QString &name : searchNames)
            if (const auto found = ctx.which(name))
                return *found;
    return resolved;
}

QList<Fork> discoverLlamaForks(const ResolverContext &ctx)
{
    const bool w = ctx.windows;
    QStringList parents;
    static const QRegularExpression llamaCppRe(QStringLiteral("llama\\.cpp"), QRegularExpression::CaseInsensitiveOption);
    if (!ctx.llamaCppDir.isEmpty()) {
        const QString p = pyResolve(ctx.llamaCppDir);
        if (existsPath(p)) {
            if (llamaCppRe.match(nameOf(p, w)).hasMatch())
                parents << p;
            parents << p;
            parents << parentOf(p, w);
        }
    }
    // Build folders and the saved fork from the application settings, so the terminal launcher
    // finds the same builds as the GUI.
    static const QRegularExpression llamaNameRe(QStringLiteral("llama"), QRegularExpression::CaseInsensitiveOption);
    for (const QString &savedRoot : ctx.savedBuildRoots) {
        parents << savedRoot;
        if (llamaNameRe.match(nameOf(savedRoot, w)).hasMatch())
            parents << parentOf(savedRoot, w);
    }
    const QString script = scriptDirResolved(ctx);
    const QString cwd = pathStr(ctx.cwd);
    for (const QString &base : {script, cwd})
        parents << chainOf(base, 6, w);

    QStringList driveRoots;
    QSet<QString> driveKeys;
    for (const QString &base : {script, cwd}) {
        const QString anchor = pyResolve(base);
        QString root;
        if (w && anchor.size() >= 2 && anchor.at(1) == QLatin1Char(':'))
            root = anchor.left(2) + QLatin1Char('\\');
        else if (!w && anchor.startsWith(QLatin1Char('/')))
            root = QStringLiteral("/");
        else if (w && anchor.startsWith(QLatin1Char('\\')))
            root = QStringLiteral("\\");
        else
            root = anchor;
        const QString key = pathKey(pathStr(root), w);
        if (!driveKeys.contains(key)) {
            driveKeys.insert(key);
            driveRoots << root;
        }
    }
    for (const QString &root : driveRoots)
        for (const QString &rel :
             {QStringLiteral("ai-local"), QStringLiteral("LAB/ai-local"), QStringLiteral("LAB\\ai-local")}) {
            const QString cand = pjoin(root, rel, w);
            bool present = false;
            for (const QString &existing : parents)
                if (pathKey(pathStr(existing), w) == pathKey(cand, w))
                    present = true;
            if (!present)
                parents << cand;
        }

    // The parents get their own set: `seen` tracks the discovered forks, and a fork that is also a
    // parent (LLAMA_CPP_DIR or the saved fork) must still be found as a child of its folder.
    QSet<QString> seen;
    QSet<QString> seenParents;
    QStringList deduped;
    for (const QString &p : parents) {
        const QString rp = pyResolve(p);
        const QString key = pathKey(rp, w);
        if (seenParents.contains(key))
            continue;
        seenParents.insert(key);
        deduped << rp;
    }

    static const QRegularExpression forkRe(QStringLiteral("(?:(?:^|[-_.])llama(?:[-_.]|$)|llama\\.cpp)"),
                                           QRegularExpression::CaseInsensitiveOption);
    const QStringList serverSubs = serverSubpaths(w);
    QList<Fork> forks;
    for (const QString &parent : deduped) {
        if (!existsPath(parent))
            continue;
        const auto children = iterdir(parent, w);
        if (!children)
            continue;
        for (const QString &child : *children) {
            if (!isDirPath(child))
                continue;
            const QString name = nameOf(child, w);
            if (!forkRe.match(name).hasMatch())
                continue;
            const QString rp = pyResolve(child);
            const QString key = pathKey(rp, w);
            if (seen.contains(key))
                continue;
            bool hasBinary = false;
            for (const QString &sub : serverSubs)
                if (isRunnableBinary(pjoin(rp, sub, w), w))
                    hasBinary = true;
            if (!hasBinary) {
                debugLine(ctx, QStringLiteral("fork-skip: %1 matched the name pattern but has no llama-server binary "
                                              "under any of: %2")
                                   .arg(name, serverSubs.join(QStringLiteral(", "))));
                continue;
            }
            debugLine(ctx, QStringLiteral("fork-found: %1").arg(name));
            seen.insert(key);
            forks.append({name, rp});
        }
    }
    std::stable_sort(forks.begin(), forks.end(), [](const Fork &x, const Fork &y) {
        const bool nx = x.first.toLower() != QLatin1String("llama.cpp");
        const bool ny = y.first.toLower() != QLatin1String("llama.cpp");
        if (nx != ny)
            return !nx;
        return forkNameSortKey(x.first) < forkNameSortKey(y.first);
    });
    return forks;
}

std::optional<QString> requiredForkName(const profiles::ModelProfile &profile)
{
    if (!profile.serverBinary || profile.serverBinary->isEmpty())
        return std::nullopt;
#ifdef Q_OS_WIN
    const bool windows = true;
#else
    const bool windows = false;
#endif
    const QStringList parts = pathParts(*profile.serverBinary, windows);
    if (parts.isEmpty())
        return std::nullopt;
    const QString first = parts.first();
    static const QRegularExpression llamaRe(QStringLiteral("llama"), QRegularExpression::CaseInsensitiveOption);
    if (llamaRe.match(first).hasMatch() && !first.endsWith(QLatin1String(".cpp")))
        return first + QStringLiteral(".cpp");
    return first;
}

bool serverWasExplicit(const QStringList &argvIn)
{
    QStringList argv = argvIn;
    const qsizetype sep = argv.indexOf(QStringLiteral("--"));
    if (sep >= 0)
        argv = argv.mid(0, sep);
    for (const QString &option : argv)
        if (option == QLatin1String("--server") || option.startsWith(QLatin1String("--server=")))
            return true;
    return false;
}

} // namespace autotuner::launcher
