// autotuner-inspect: native inspection tool for the ported core modules.
//
// NOTE: this is NOT yet a replacement for auto_tuner.py's terminal launcher
// (its ~50 tuning/launch flags depend on the not-yet-ported tuner.py).
// It exposes the ported scanner/profile/localization/theme logic so the
// native results can be checked against the Python reference.
//
// Exit codes: 0 success, 1 runtime error, 2 usage error.

#include "core/AppPaths.h"
#include "core/PyCompat.h"
#include "diagnostics/MetadataInventory.h"
#include "gguf/GgufReader.h"
#include "gguf/MetadataCache.h"
#include "gguf/ModelScanner.h"
#include "hardware/HostProbes.h"
#include "settings/AppSettings.h"
#include "tuning/CommandAdapt.h"
#include "launcher/BinaryResolver.h"
#include "tuning/Benchmark.h"
#include "tuning/CommandBuilder.h"
#include "tuning/ComputeConfig.h"
#include "tuning/KvMath.h"
#include "llama/LlamaRuntime.h"
#include "localization/LanguagePack.h"
#include "profiles/ModelProfile.h"
#include "report/PerformanceReport.h"
#include "themes/Theme.h"

#include <QCommandLineParser>
#include <QCoreApplication>
#include <QDateTime>
#include <QDir>
#include <QElapsedTimer>
#include <QFile>
#include <QFileInfo>

#include <cstdio>
#include <iostream>

using namespace autotuner;

namespace {

void printJson(const Json &value)
{
    const std::string text = value.dump(2, ' ', false, Json::error_handler_t::replace);
    std::fwrite(text.data(), 1, text.size(), stdout);
    std::fputc('\n', stdout);
}

void printLine(const QString &line)
{
    const QByteArray bytes = line.toUtf8();
    std::fwrite(bytes.constData(), 1, size_t(bytes.size()), stdout);
    std::fputc('\n', stdout);
}

// Drop huge/irrelevant synthetic arrays from `metadata` output unless asked.
Json compactMetadata(Json md, bool full)
{
    if (full)
        return md;
    for (const char *key : {"__root_tensors__", "tokenizer.chat_template"}) {
        if (md.contains(key) && md[key].is_array())
            md[key] = Json::string_t("<" + std::to_string(md[key].size()) + " items>");
    }
    return md;
}

int cmdScan(const QStringList &args, bool json, bool noMetadata, bool full)
{
    if (args.isEmpty()) {
        std::fprintf(stderr, "usage: autotuner-inspect scan <models-folder>\n");
        return 2;
    }
    const QString root = args.first();
    if (!QFileInfo(root).isDir()) {
        std::fprintf(stderr, "error: not a directory: %s\n", root.toLocal8Bit().constData());
        return 1;
    }
    gguf::ScanOptions options;
    options.readMetadata = !noMetadata;
    const auto entries = gguf::scanModels(root, options);
    if (json) {
        Json out = Json::array();
        for (const auto &e : entries) {
            Json j = e.toJson(root);
            if (full)
                j["metadata"] = e.metadata;
            out.push_back(j);
        }
        printJson(out);
        return 0;
    }
    for (const auto &e : entries) {
        QString flags;
        if (e.hasVision())
            flags += QStringLiteral(" [vision]");
        if (e.hasDraft())
            flags += QStringLiteral(" [draft]");
        if (e.hasEmbeddedMtp())
            flags += QStringLiteral(" [mtp]");
        if (e.isSplit())
            flags += QStringLiteral(" [%1 parts]").arg(e.partCount());
        printLine(QStringLiteral("%1/%2  %3 GB  arch=%4 layers=%5 ctx=%6%7")
                      .arg(e.group, e.name)
                      .arg(e.sizeGb(), 0, 'f', 2)
                      .arg(e.architecture())
                      .arg(e.nLayers())
                      .arg(e.nativeContext())
                      .arg(flags));
    }
    printLine(QStringLiteral("%1 model(s)").arg(entries.size()));
    return 0;
}

int cmdMetadata(const QStringList &args, bool full)
{
    if (args.isEmpty()) {
        std::fprintf(stderr, "usage: autotuner-inspect metadata <file.gguf>\n");
        return 2;
    }
    const Json md = gguf::readGgufMetadataUncached(args.first());
    if (md.empty()) {
        std::fprintf(stderr, "error: not a readable GGUF v2/v3 file\n");
        return 1;
    }
    printJson(compactMetadata(md, full));
    return 0;
}

int cmdProfiles(const QString &settingsDir, bool json)
{
    const auto result = profiles::loadProfiles(settingsDir);
    for (const QString &w : result.warnings)
        std::fprintf(stderr, "%s\n", w.toUtf8().constData());
    if (json) {
        Json out = Json::array();
        for (const auto &p : result.profiles)
            out.push_back(p.toJson());
        printJson(out);
        return 0;
    }
    for (const auto &p : result.profiles)
        printLine(QStringLiteral("%1  %2  max_ctx=%3 kv=%4")
                      .arg(p.sourceFile.value_or(QString()), p.displayName)
                      .arg(p.maxContext)
                      .arg(p.recommendedKvQuant));
    printLine(QStringLiteral("%1 profile(s)").arg(result.profiles.size()));
    return 0;
}

int cmdMatch(const QStringList &args, const QString &settingsDir, const QString &arch, bool json)
{
    if (args.isEmpty()) {
        std::fprintf(stderr, "usage: autotuner-inspect match <model-file-name> [--arch ARCH]\n");
        return 2;
    }
    const auto result = profiles::loadProfiles(settingsDir);
    const auto p = profiles::matchProfile(args.first(), result.profiles, arch);
    if (json)
        printJson(p.toJson());
    else
        printLine(QStringLiteral("%1 (%2)").arg(p.displayName, p.sourceFile.value_or(QStringLiteral("builtin"))));
    return 0;
}

int cmdLanguages(bool json)
{
    l10n::LanguageCatalog catalog(resourceDir(QStringLiteral("assets/languages")), appDataDir() + QStringLiteral("/languages"));
    for (const QString &e : catalog.errors())
        std::fprintf(stderr, "warning: %s\n", e.toUtf8().constData());
    Json out = Json::array();
    for (const auto &p : catalog.available()) {
        if (json) {
            Json j = Json::object();
            j["qualified_id"] = py::s(p.qualifiedId());
            j["name"] = py::s(p.name);
            j["locale"] = py::s(p.locale);
            j["strings"] = p.strings.size();
            j["profile_notes"] = p.profileNotes.size();
            out.push_back(j);
        } else {
            printLine(QStringLiteral("%1  %2 (%3)  %4 strings").arg(p.qualifiedId(), p.name, p.locale).arg(p.strings.size()));
        }
    }
    if (json)
        printJson(out);
    return 0;
}

int cmdThemes(bool json)
{
    themes::ThemeCatalog catalog(resourceDir(QStringLiteral("assets/themes")), appDataDir() + QStringLiteral("/autotuner_themes"));
    for (const QString &e : catalog.errors())
        std::fprintf(stderr, "warning: %s\n", e.toUtf8().constData());
    Json out = Json::array();
    for (const auto &t : catalog.available()) {
        if (json) {
            Json j = Json::object();
            j["qualified_id"] = py::s(t.qualifiedId());
            j["name"] = py::s(t.name);
            j["description"] = py::s(t.description);
            out.push_back(j);
        } else {
            printLine(QStringLiteral("%1  %2 - %3").arg(t.qualifiedId(), t.name, t.description));
        }
    }
    if (json)
        printJson(out);
    else
        printLine(QStringLiteral("built-in set valid: %1").arg(catalog.isValidBuiltinSet() ? QStringLiteral("yes") : QStringLiteral("no")));
    return 0;
}

int cmdLlamaInfo(const QStringList &args, bool json)
{
    if (args.isEmpty()) {
        std::fprintf(stderr, "usage: autotuner-inspect llama-info <llama-server binary>\n");
        return 2;
    }
    const QString binary = llama::resolveBinary(args.first());
    if (binary.isEmpty()) {
        std::fprintf(stderr, "error: binary not found: %s\n", args.first().toLocal8Bit().constData());
        return 1;
    }
    const QString build = llama::probeBuildInfo(binary);
    const auto devices = llama::probeDevices(binary);
    const auto flags = llama::probeHelpFlags(binary);
    if (json) {
        Json out = Json::object();
        out["binary"] = py::s(binary);
        out["build"] = py::s(build);
        out["devices_authoritative"] = devices.authoritative;
        Json devs = Json::array();
        for (const auto &d : devices.devices) {
            Json j = Json::object();
            j["id"] = py::s(d.identifier());
            j["name"] = py::s(d.name);
            j["total_mb"] = d.totalMb;
            j["free_mb"] = d.freeMb;
            devs.push_back(j);
        }
        out["devices"] = devs;
        QStringList sorted = flags.values();
        sorted.sort();
        Json fl = Json::array();
        for (const QString &f : sorted)
            fl.push_back(py::s(f));
        out["flags"] = fl;
        printJson(out);
        return 0;
    }
    printLine(QStringLiteral("binary: %1").arg(binary));
    printLine(QStringLiteral("build:  %1").arg(build.isEmpty() ? QStringLiteral("(unknown)") : build));
    for (const auto &d : devices.devices)
        printLine(QStringLiteral("device: %1  %2  %3/%4 MiB free").arg(d.identifier(), d.name).arg(d.freeMb).arg(d.totalMb));
    printLine(QStringLiteral("flags:  %1 detected via --help").arg(flags.size()));
    return 0;
}

int cmdSystem(const QString &llamaBinary, bool json)
{
    const auto info = hardware::detectSystem(llamaBinary);
    if (json)
        printJson(info.toJson());
    else
        printLine(hardware::formatSystem(info));
    return 0;
}

int cmdSettings()
{
    using namespace settings;
    auto opt = [](const std::optional<QString> &v) { return v ? Json(py::s(*v)) : Json(nullptr); };
    auto paths = [](const QList<PathEnabled> &list) {
        Json a = Json::array();
        for (const auto &[p, e] : list)
            a.push_back(Json::array({py::s(p), e}));
        return a;
    };
    auto sorted = [](const QSet<QString> &set) {
        QStringList l = set.values();
        l.sort();
        Json a = Json::array();
        for (const QString &x : l)
            a.push_back(py::s(x));
        return a;
    };
    Json o = Json::object();
    o["settings_file"] = py::s(settingsFileLocation());
    o["models_path"] = opt(getModelsPath());
    o["model_paths"] = paths(getModelPaths());
    o["fork_path"] = opt(getForkPath());
    o["fork_container_path"] = opt(getForkContainerPath());
    o["llama_build_paths"] = paths(getLlamaBuildPaths());
    o["favorite_models"] = sorted(getFavoriteModels());
    o["performance_target"] = opt(getPerformanceTarget());
    o["mode"] = opt(getMode());
    o["model_view_mode"] = py::s(getModelViewMode());
    o["model_tree_collapsed_paths"] = sorted(getModelTreeCollapsedPaths());
    o["window_geometry"] = opt(getWindowGeometry());
    o["window_state"] = opt(getWindowState());
    o["base_port"] = getBasePort();
    o["port_offset"] = getPortOffset();
    o["prompt_cache_ram_mib"] = getPromptCacheRamMib();
    o["turbo_kv_warning_suppressed"] = getTurboKvWarningSuppressed();
    o["font_size"] = getFontSize();
    o["theme_id"] = py::s(getThemeId());
    o["language_id"] = py::s(getLanguageId());
    o["minimize_on_close"] = getMinimizeOnClose();
    o["start_minimized_at_login"] = getStartMinimizedAtLogin();
    o["debug_mode"] = getDebugMode();
    o["control_api_enabled"] = getControlApiEnabled();
    o["control_api_port"] = getControlApiPort();
    o["control_api_token_set"] = !getControlApiToken().isEmpty();
    o["gpu_priorities"] = getGpuPriorities();
    o["forced_gpu"] = opt(getForcedGpu());
    printJson(o);
    return 0;
}

int cmdKv(const QStringList &args)
{
    if (args.isEmpty()) {
        std::fprintf(stderr, "usage: autotuner-inspect kv <models-folder>\n");
        return 2;
    }
    Json out = Json::array();
    for (const auto &e : gguf::scanModels(args.first())) {
        const double params = tuning::extractParamsBillion(e.name);
        const auto [k, v] = tuning::resolveKvPerTokenPartsMb(e, params);
        Json j = Json::object();
        j["name"] = py::s(e.name);
        j["params_billion"] = params;
        j["kv_per_token_mb"] = tuning::resolveKvPerTokenMb(e, params);
        j["kv_parts_mb"] = Json::array({k, v});
        j["recurrent_state_gb"] = tuning::recurrentStateGbFromMetadata(e.metadata, 1, 0);
        j["moe_expert_count"] = tuning::moeExpertCount(e);
        out.push_back(j);
    }
    printJson(out);
    return 0;
}

hardware::SystemInfo systemFromJson(const Json &j)
{
    hardware::SystemInfo s;
    s.osName = py::q(py::strOrEmpty(j.value("os_name", Json(""))));
    s.cpuName = py::q(py::strOrEmpty(j.value("cpu_name", Json(""))));
    s.cpuCoresPhysical = int(py::toInt(j.value("cpu_cores_physical", Json(1))).value_or(1));
    s.cpuCoresLogical = int(py::toInt(j.value("cpu_cores_logical", Json(1))).value_or(1));
    s.totalRamGb = py::toFloat(j.value("total_ram_gb", Json(0.0))).value_or(0.0);
    s.freeRamGb = py::toFloat(j.value("free_ram_gb", Json(0.0))).value_or(0.0);
    for (const auto &g : j.value("gpus", Json::array()))
        s.gpus << hardware::GpuInfo::fromJson(g);
    for (const auto &g : j.value("ignored_gpus", Json::array()))
        s.ignoredGpus << hardware::GpuInfo::fromJson(g);
    return s;
}

// tuner.compute_config (config) / tuner._compute_config (config-core) for every model in a folder.
int cmdConfigCore(const QStringList &args, const QString &settingsDir, const QString &systemJson,
                  const QString &target, const QString &ctx, const QString &llamaBinary, bool full,
                  bool command = false)
{
    if (args.isEmpty()) {
        std::fprintf(stderr, "usage: autotuner-inspect config-core <models-folder> [--system-json F] [--target T] "
                             "[--ctx N]\n");
        return 2;
    }
    hardware::SystemInfo system;
    if (!systemJson.isEmpty()) {
        QFile f(systemJson);
        if (!f.open(QIODevice::ReadOnly)) {
            std::fprintf(stderr, "cannot read %s\n", systemJson.toLocal8Bit().constData());
            return 1;
        }
        const QByteArray b = f.readAll();
        const Json j = Json::parse(b.constData(), b.constData() + b.size(), nullptr, false);
        if (j.is_discarded() || !j.is_object()) {
            std::fprintf(stderr, "invalid system JSON\n");
            return 1;
        }
        system = systemFromJson(j);
    } else {
        system = hardware::detectSystem(llamaBinary);
    }
    std::optional<long long> userCtx;
    if (!ctx.isEmpty()) {
        bool ok = false;
        userCtx = ctx.toLongLong(&ok);
        if (!ok) {
            std::fprintf(stderr, "--ctx expects an integer\n");
            return 2;
        }
    }
    const auto profiles = profiles::loadProfiles(settingsDir).profiles;
    Json out = Json::array();
    const auto entries = gguf::scanModels(args.first());
    for (const auto &e : entries) {
        tuning::ComputeArgs a;
        a.model = e;
        a.system = system;
        std::optional<gguf::ModelEntry> draft;
        if (command && e.draft) {
            for (const auto &candidate : entries)
                if (candidate.path == *e.draft)
                    draft = candidate;
        }
        a.draftModel = draft;
        a.profile = profiles::matchProfile(e.name, profiles, e.architecture());
        a.userCtx = userCtx;
        if (!target.isEmpty())
            a.perfTarget = tuning::resolvePerformanceTarget(target);
        Json j = Json::object();
        j["name"] = py::s(e.name);
        try {
            const tuning::TunedConfig cfg = full ? tuning::computeConfig(a) : tuning::computeConfigCore(a);
            if (command) {
                tuning::BuildCommandOptions opt;
                opt.draftModel = draft;
                opt.serverBinary = llamaBinary.isEmpty() ? QStringLiteral("llama-server") : llamaBinary;
                Json argv = Json::array();
                for (const QString &arg : tuning::buildCommand(e, cfg, a.profile, opt))
                    argv.push_back(py::s(arg));
                j["command"] = argv;
            } else {
                j["config"] = cfg.toJson();
            }
        } catch (const std::exception &ex) {
            j["raises"] = ex.what();
        }
        out.push_back(j);
    }
    printJson(out);
    return 0;
}

// Real performance test of one model with the native engine (model_benchmark):
// compute_config for the detected hardware, then a BenchmarkRunner sweep with
// the GUI's workload limits. Prints the bounded JSON record; never writes the
// settings file. Progress goes to stderr.
int cmdBenchmark(const QStringList &args, const QString &settingsDir, const QString &llamaBinary, const QString &target,
                 const QString &type, const QString &maxCandidates)
{
    if (args.isEmpty() || llamaBinary.isEmpty()) {
        std::fprintf(stderr, "usage: autotuner-inspect benchmark <model.gguf> --llama BIN [--target T] "
                             "[--type fast|quick|custom] [--max-candidates N]\n");
        return 2;
    }
    const QString modelPath = QFileInfo(args.first()).absoluteFilePath();
    std::optional<gguf::ModelEntry> entry;
    for (const auto &e : gguf::scanModels(QFileInfo(modelPath).absolutePath()))
        if (QFileInfo(e.path).absoluteFilePath().compare(modelPath, Qt::CaseInsensitive) == 0)
            entry = e;
    if (!entry) {
        std::fprintf(stderr, "model not found by the scanner: %s\n", modelPath.toLocal8Bit().constData());
        return 1;
    }
    const hardware::SystemInfo system = hardware::detectSystem(llamaBinary);
    const auto profiles = profiles::loadProfiles(settingsDir).profiles;
    tuning::ComputeArgs a;
    a.model = *entry;
    a.system = system;
    a.profile = profiles::matchProfile(entry->name, profiles, entry->architecture());
    a.perfTarget = tuning::resolvePerformanceTarget(target.isEmpty() ? QStringLiteral("balanced") : target);
    tuning::bench::BenchmarkRunnerOptions o;
    try {
        o.baseConfig = tuning::computeConfig(a);
    } catch (const std::exception &ex) {
        std::fprintf(stderr, "compute_config failed: %s\n", ex.what());
        return 1;
    }
    o.baseConfig.nParallel = 1;
    o.baseConfig.nParallelForced = true;
    o.model = *entry;
    o.profile = a.profile;
    o.runtimeBinary = llamaBinary;
    o.physicalCores = system.cpuCoresPhysical;
    o.logicalCores = system.cpuCoresLogical;
    const QString workload = type.isEmpty() ? QStringLiteral("fast") : type;
    o.limits = tuning::bench::limitsForWorkload(
        workload, workload == QLatin1String("fast") ? 0.03125 : workload == QLatin1String("quick") ? 0.125 : 0.25);
    if (!maxCandidates.isEmpty())
        o.limits.maxCandidates = maxCandidates.toInt();
    tuning::bench::BenchmarkRunner runner(o);
    QElapsedTimer clock;
    clock.start();
    runner.setProgress([&clock](int done, int total, const QString &message) {
        std::fprintf(stderr, "[%7.1fs] %d/%d %s\n", double(clock.elapsed()) / 1000.0, done, total,
                     message.toLocal8Bit().constData());
        std::fflush(stderr);
    });
    try {
        const auto result = runner.run();
        qint64 size = 0;
        long long mtime = 0;
        gguf::statSignature(entry->path, &size, &mtime);
        printJson(result.toRecord(entry->path, size, mtime));
        return 0;
    } catch (const std::exception &ex) {
        std::fprintf(stderr, "benchmark failed: %s\n", ex.what());
        return 1;
    }
}

// auto_tuner.py fork discovery and binary resolution (diagnostic view).
int cmdForks(const QStringList &queries, const QString &llamaCppDir, const QString &scriptDir)
{
    launcher::ResolverContext ctx = launcher::ResolverContext::native();
    if (!llamaCppDir.isEmpty())
        ctx.llamaCppDir = llamaCppDir;
    if (!scriptDir.isEmpty())
        ctx.scriptDir = scriptDir;
    Json out = Json::object();
    Json forks = Json::array();
    const auto found = launcher::discoverLlamaForks(ctx);
    for (const auto &[name, path] : found)
        forks.push_back(Json::array({py::s(name), py::s(path)}));
    out["forks"] = forks;
    out["default_index"] = launcher::defaultForkIndex(found);
    Json roots = Json::array();
    for (const QString &r : launcher::candidateSearchRoots(ctx))
        roots.push_back(py::s(r));
    out["roots"] = roots;
    Json resolved = Json::object();
    for (const QString &q : queries)
        resolved[py::s(q)] = py::s(launcher::resolveServerBinary(q, ctx));
    out["resolve"] = resolved;
    printJson(out);
    return 0;
}

// performance_report.build_performance_report_html over the saved benchmark
// results (settings::listPerformanceRunResults), written to --out or stdout.
// get_metadata.write_metadata_report: the Diagnose "Scan all model metadata"
// inventory of every GGUF header below the given folders.
int cmdMetadataReport(const QStringList &args, const QString &out)
{
    if (args.isEmpty() || out.isEmpty()) {
        std::fprintf(stderr, "usage: autotuner-inspect metadata-report <models-folder>... --out <file.md>\n");
        return 2;
    }
    try {
        const auto result = diagnostics::writeMetadataReport(args, out);
        std::printf("Done: %d file(s) -> %s\n", result.count,
                    QDir::toNativeSeparators(result.path).toLocal8Bit().constData());
    } catch (const std::exception &exc) {
        std::fprintf(stderr, "error: %s\n", exc.what());
        return 1;
    }
    return 0;
}

int cmdReport(const QString &out, bool publicReport, const QString &generated)
{
    QDateTime when = QDateTime::currentDateTimeUtc();
    if (!generated.isEmpty()) {
        when = QDateTime::fromString(generated, Qt::ISODateWithMs);
        if (!when.isValid()) {
            std::fprintf(stderr, "invalid --generated (ISO 8601 expected): %s\n", generated.toLocal8Bit().constData());
            return 2;
        }
    }
    QString error;
    const auto html = report::buildPerformanceReportHtml(settings::listPerformanceRunResults(), when, publicReport, &error);
    if (!html) {
        std::fprintf(stderr, "report failed: %s\n", error.toLocal8Bit().constData());
        return 1;
    }
    const QByteArray bytes = html->toUtf8();
    if (out.isEmpty()) {
        std::fwrite(bytes.constData(), 1, size_t(bytes.size()), stdout);
        return 0;
    }
    if (!writeFileAtomically(out, bytes, false, &error)) {
        std::fprintf(stderr, "could not write %s: %s\n", out.toLocal8Bit().constData(), error.toLocal8Bit().constData());
        return 1;
    }
    return 0;
}

} // namespace

int main(int argc, char *argv[])
{
    QCoreApplication app(argc, argv);
    QCoreApplication::setApplicationName(QStringLiteral("autotuner-inspect"));
    QCoreApplication::setApplicationVersion(QStringLiteral(AUTOTUNER_VERSION));

    QCommandLineParser parser;
    parser.setApplicationDescription(QStringLiteral(
        "AutoTuner native core inspection tool.\n\n"
        "Commands:\n"
        "  scan <folder>        scan a models folder (GGUF, mmproj, drafts, splits)\n"
        "  metadata <file>      dump GGUF header metadata\n"
        "  profiles             list model-family profiles (settings/*.yaml)\n"
        "  match <name>         show the profile matched for a model file name\n"
        "  languages            list language packs\n"
        "  themes               list themes\n"
        "  llama-info <binary>  probe a llama-server build (version, devices, flags)\n"
        "  system [--llama BIN] detect CPU, RAM and GPUs (hardware.detect_system)\n"
        "  settings             print the effective app settings (read-only)\n"
        "  kv <folder>          KV/recurrent sizing per model\n"
        "  forks [query...]     llama.cpp fork discovery + binary resolution (--llama-cpp-dir, --script-dir)\n"
        "  config <folder>      tuner.compute_config per model (JSON)\n"
        "  command <folder>     compute_config + build_command per model (argv list; --llama BIN probes it)\n"
        "  config-core <folder> tuner._compute_config per model (JSON; no adaptive-memory pass)\n"
        "  benchmark <model>    real performance test of one model (--llama BIN, --target, --type, --max-candidates)\n"
        "  report               HTML performance report of the saved results (--out FILE, --public, --generated ISO)"));
    parser.addHelpOption();
    parser.addVersionOption();
    QCommandLineOption jsonOpt(QStringLiteral("json"), QStringLiteral("Machine-readable JSON output."));
    QCommandLineOption fullOpt(QStringLiteral("full"), QStringLiteral("Include complete metadata."));
    QCommandLineOption noMdOpt(QStringLiteral("no-metadata"), QStringLiteral("scan: skip GGUF header reads."));
    QCommandLineOption settingsOpt(QStringLiteral("settings"), QStringLiteral("Profile folder (default: shared settings/)."),
                                   QStringLiteral("dir"));
    QCommandLineOption archOpt(QStringLiteral("arch"), QStringLiteral("match: GGUF general.architecture."),
                               QStringLiteral("arch"));
    QCommandLineOption llamaOpt(QStringLiteral("llama"), QStringLiteral("system: llama-server used for --list-devices."),
                                QStringLiteral("binary"));
    QCommandLineOption systemJsonOpt(QStringLiteral("system-json"),
                                     QStringLiteral("config-core: SystemInfo JSON instead of detection."),
                                     QStringLiteral("file"));
    QCommandLineOption targetOpt(QStringLiteral("target"), QStringLiteral("config-core: performance target."),
                                 QStringLiteral("name"));
    QCommandLineOption ctxOpt(QStringLiteral("ctx"), QStringLiteral("config-core: user context."), QStringLiteral("n"));
    QCommandLineOption llamaCppDirOpt(QStringLiteral("llama-cpp-dir"),
                                      QStringLiteral("forks: LLAMA_CPP_DIR override."), QStringLiteral("dir"));
    QCommandLineOption scriptDirOpt(QStringLiteral("script-dir"),
                                    QStringLiteral("forks: install folder used as search anchor (default: exe folder)."),
                                    QStringLiteral("dir"));
    QCommandLineOption typeOpt(QStringLiteral("type"), QStringLiteral("benchmark: fast, quick or custom."),
                               QStringLiteral("type"));
    QCommandLineOption maxCandOpt(QStringLiteral("max-candidates"), QStringLiteral("benchmark: candidate budget."),
                                  QStringLiteral("n"));
    QCommandLineOption outOpt(QStringLiteral("out"), QStringLiteral("report/metadata-report: output file (default: stdout)."),
                              QStringLiteral("file"));
    QCommandLineOption publicOpt(QStringLiteral("public"), QStringLiteral("report: path-redacted public variant."));
    QCommandLineOption generatedOpt(QStringLiteral("generated"),
                                    QStringLiteral("report: timestamp shown in the report (default: now)."),
                                    QStringLiteral("iso"));
    parser.addOptions({jsonOpt, fullOpt, noMdOpt, settingsOpt, archOpt, llamaOpt, systemJsonOpt, targetOpt, ctxOpt,
                       llamaCppDirOpt, scriptDirOpt, typeOpt, maxCandOpt, outOpt, publicOpt, generatedOpt});
    parser.addPositionalArgument(QStringLiteral("command"), QStringLiteral("Command to run."));
    parser.process(app);

    QStringList positional = parser.positionalArguments();
    if (positional.isEmpty()) {
        parser.showHelp(2);
    }
    const QString command = positional.takeFirst();
    const bool json = parser.isSet(jsonOpt);
    const bool full = parser.isSet(fullOpt);
    const QString settingsDir = parser.isSet(settingsOpt) ? parser.value(settingsOpt)
                                                          : resourceDir(QStringLiteral("settings"));

    if (command == QLatin1String("scan"))
        return cmdScan(positional, json, parser.isSet(noMdOpt), full);
    if (command == QLatin1String("metadata"))
        return cmdMetadata(positional, full);
    if (command == QLatin1String("profiles"))
        return cmdProfiles(settingsDir, json);
    if (command == QLatin1String("match"))
        return cmdMatch(positional, settingsDir, parser.value(archOpt), json);
    if (command == QLatin1String("languages"))
        return cmdLanguages(json);
    if (command == QLatin1String("themes"))
        return cmdThemes(json);
    if (command == QLatin1String("kv"))
        return cmdKv(positional);
    if (command == QLatin1String("forks"))
        return cmdForks(positional, parser.value(llamaCppDirOpt), parser.value(scriptDirOpt));
    if (command == QLatin1String("command"))
        return cmdConfigCore(positional, settingsDir, parser.value(systemJsonOpt), parser.value(targetOpt),
                             parser.value(ctxOpt), parser.value(llamaOpt), true, true);
    if (command == QLatin1String("config-core") || command == QLatin1String("config"))
        return cmdConfigCore(positional, settingsDir, parser.value(systemJsonOpt), parser.value(targetOpt),
                             parser.value(ctxOpt), parser.value(llamaOpt), command == QLatin1String("config"));
    if (command == QLatin1String("benchmark"))
        return cmdBenchmark(positional, settingsDir, parser.value(llamaOpt), parser.value(targetOpt),
                            parser.value(typeOpt), parser.value(maxCandOpt));
    if (command == QLatin1String("report"))
        return cmdReport(parser.value(outOpt), parser.isSet(publicOpt), parser.value(generatedOpt));
    if (command == QLatin1String("metadata-report"))
        return cmdMetadataReport(positional, parser.value(outOpt));
    if (command == QLatin1String("settings"))
        return cmdSettings();
    if (command == QLatin1String("system"))
        return cmdSystem(parser.value(llamaOpt), json);
    if (command == QLatin1String("llama-info"))
        return cmdLlamaInfo(positional, json);
    std::fprintf(stderr, "unknown command: %s\n", command.toLocal8Bit().constData());
    return 2;
}
