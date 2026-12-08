#pragma once
// Port of auto_tuner.py's llama.cpp binary and fork discovery:
// _native_binary_suffixes, _binary_subpaths, _is_runnable_binary,
// _diffusion_binary_for_arch, _candidate_search_roots, _fork_backend,
// _fork_family, _fork_name_sort_key, _fork_newest_first_key,
// _default_fork_index, _resolve_server_binary, _server_binary_in_fork,
// _find_compatible_draft_server, _resolve_diffusion_binary,
// _discover_llama_forks, _required_fork_name, _server_was_explicit.
//
// Every filesystem anchor that Python derives from the process (script
// folder, cwd, LLAMA_CPP_DIR, PATH lookup) is explicit in ResolverContext so
// the behaviour is reproducible in tests.

#include "gguf/ModelEntry.h"
#include "profiles/ModelProfile.h"
#include "tuning/Preflight.h"

#include <QList>
#include <QString>
#include <QStringList>

#include <functional>
#include <optional>
#include <utility>
#include <vector>

namespace autotuner::launcher {

struct ResolverContext {
    // Python: Path(__file__).resolve().parent (the AutoTuner install folder).
    QString scriptDir;
    QString cwd;
    // os.environ["LLAMA_CPP_DIR"]; empty = unset.
    QString llamaCppDir;
    // shutil.which
    std::function<std::optional<QString>(const QString &name)> which;
    // _debug_print / debug_cat("llama_cpp", ...)
    std::function<void(const QString &line)> debug;
    // os.name == "nt"
    bool windows = true;
    // _saved_llama_build_roots(): the enabled llama.cpp build folders, the fork
    // container and the saved fork (plus its parent) from the application
    // settings, in that order. Entries that do not exist are skipped.
    QStringList savedBuildRoots;

    // Application folder, current directory, real LLAMA_CPP_DIR and PATH.
    static ResolverContext native();
};

using Fork = std::pair<QString, QString>; // (display name, resolved path)

QStringList nativeBinarySuffixes(bool windows);
QStringList binarySubpaths(const QString &binaryName, bool windows);
QStringList serverSubpaths(bool windows);
bool isRunnableBinary(const QString &path, bool windows);
QString diffusionBinaryForArch(const QString &arch);

std::optional<QString> forkBackend(const QString &name);
QString forkFamily(const QString &name);

struct ForkSortKey {
    QString family;
    QString backendless;
    int backendRank = 0;
    QString lower;
    bool operator<(const ForkSortKey &o) const;
};
ForkSortKey forkNameSortKey(const QString &name, const std::optional<QString> &preferredBackend = std::nullopt);

struct ForkNewestKey {
    QString family;
    int backendRank = 0;
    std::vector<long long> version;
    QString lower;
    bool operator<(const ForkNewestKey &o) const;
};
ForkNewestKey forkNewestFirstKey(const QString &name, const std::optional<QString> &preferredBackend = std::nullopt);

int defaultForkIndex(const QList<Fork> &forks, const std::optional<QString> &preferred = std::nullopt);

QStringList candidateSearchRoots(const ResolverContext &ctx);
QString resolveServerBinary(const QString &userValue, const ResolverContext &ctx);
std::optional<QString> serverBinaryInFork(const QString &root, bool windows);
std::optional<QString> findCompatibleDraftServer(const gguf::ModelEntry *draftModel, const QString &preferredBinary,
                                                 const ResolverContext &ctx,
                                                 const std::optional<QList<Fork>> &discoveredForks = std::nullopt,
                                                 const tuning::RuntimeProbe &probe = tuning::RuntimeProbe::native());
// _find_compatible_model_server: `preferredBinary` when it passes check_model_build and
// check_profile_build, else the first discovered sibling build that does (same backend first,
// mainline before special forks, newest first). nullopt when none does or the profile is blocked.
std::optional<QString> findCompatibleModelServer(const gguf::ModelEntry &model, const profiles::ModelProfile *profile,
                                                 const QString &preferredBinary, const ResolverContext &ctx,
                                                 const std::optional<QList<Fork>> &discoveredForks = std::nullopt,
                                                 const tuning::RuntimeProbe &probe = tuning::RuntimeProbe::native());
QString resolveDiffusionBinary(const QString &userValue, const QString &arch, const ResolverContext &ctx);
QList<Fork> discoverLlamaForks(const ResolverContext &ctx);
std::optional<QString> requiredForkName(const profiles::ModelProfile &profile);
bool serverWasExplicit(const QStringList &argv);

} // namespace autotuner::launcher
