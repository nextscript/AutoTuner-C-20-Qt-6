// Port of auto_tuner.py (terminal launcher). Function names follow the
// Python helpers they replace; every printed line is reproduced verbatim.

#include "launcher/AutoTunerApp.h"

#include "core/AppPaths.h"
#include "diagnostics/Diagnostics.h"
#include "gguf/MetadataCache.h"
#include "gguf/EngramScanner.h"
#include "gguf/LoraAdapters.h"
#include "gguf/ModelScanner.h"
#include "hardware/HardwareLogic.h"
#include "hardware/HostProbes.h"
#include "launcher/ArgParse.h"
#include "launcher/BinaryResolver.h"
#include "launcher/Terminal.h"
#include "launcher/TerminalLaunch.h"
#include "llama/LlamaRuntime.h"
#include "llama/ServerProcess.h"
#include "ocr/OcrModels.h"
#include "ocr/OcrWorkflow.h"
#include "tuning/Benchmark.h"
#include "profiles/ModelProfile.h"
#include "settings/AppSettings.h"
#include "tuning/CommandAdapt.h"
#include "tuning/CommandBuilder.h"
#include "tuning/ComputeConfig.h"
#include "tuning/KvCacheTypes.h"
#include "tuning/MoeDiskCache.h"
#include "tuning/PerformanceTarget.h"
#include "tuning/Placement.h"
#include "tuning/Preflight.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QRegularExpression>
#include <QSet>
#include <QStandardPaths>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <functional>
#include <thread>

#ifndef AUTOTUNER_APP_VERSION
#  define AUTOTUNER_APP_VERSION "0.0.0"
#endif

namespace autotuner::launcher {

namespace {

using gguf::ModelEntry;
using hardware::SystemInfo;
using profiles::ModelProfile;
using tuning::TunedConfig;

const QString kVersion = QStringLiteral(AUTOTUNER_APP_VERSION);

// ---- module state (auto_tuner globals) ----------------------------------
bool g_debugMode = false;
QSet<QString> g_debugCategories;

void print(const QString &text = QString())
{
    tuiPrint(text);
}

// print(..., file=sys.stderr)
void printErr(const QString &text)
{
    tuiPrintStderr(text);
}

QString f1(double v)
{
    return tuning::pyFixed(v, 1);
}

QString pyBool(bool v)
{
    return v ? QStringLiteral("True") : QStringLiteral("False");
}

QString thousands(long long n)
{
    QString digits = QString::number(n < 0 ? -n : n);
    for (qsizetype i = digits.size() - 3; i > 0; i -= 3)
        digits.insert(i, QLatin1Char(','));
    return n < 0 ? QLatin1Char('-') + digits : digits;
}

QString fileNameOf(const QString &path)
{
    return QFileInfo(path).fileName();
}

// Path.stem: the name without its last suffix (".gguf"); dotfiles keep it.
QString pathStem(const QString &name)
{
    const qsizetype dot = name.lastIndexOf(QLatin1Char('.'));
    if (dot <= 0 || dot == name.size() - 1)
        return name;
    return name.left(dot);
}

void emitDebug(const QString &prefix, const QString &message)
{
    print(prefix + QLatin1Char(' ') + message);
}

void debugPrint(const QString &message)
{
    if (g_debugMode)
        emitDebug(QStringLiteral("[DEBUG]"), message);
}

void debugCat(const QString &category, const QString &message)
{
    if (g_debugMode || g_debugCategories.contains(category))
        emitDebug(QStringLiteral("[DEBUG:%1]").arg(category.toUpper()), message);
}

ResolverContext resolverContext()
{
    ResolverContext ctx = ResolverContext::native();
    ctx.debug = [](const QString &line) {
        if (line.startsWith(QLatin1String("fork-")))
            debugCat(QStringLiteral("llama_cpp"), line);
        else
            debugPrint(line);
    };
    return ctx;
}

hardware::SystemInfo systemFromJson(const Json &j)
{
    hardware::SystemInfo s;
    s.osName = QString::fromStdString(py::strOrEmpty(j.value("os_name", Json(""))));
    s.cpuName = QString::fromStdString(py::strOrEmpty(j.value("cpu_name", Json(""))));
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

// detect_system(binary), or the fixed SystemInfo of AUTOTUNER_SYSTEM_JSON.
SystemInfo detectSystem(const QString &binary)
{
    const QString fixed = qEnvironmentVariable("AUTOTUNER_SYSTEM_JSON");
    if (!fixed.isEmpty()) {
        QFile f(fixed);
        if (f.open(QIODevice::ReadOnly)) {
            const QByteArray b = f.readAll();
            const Json j = Json::parse(b.constData(), b.constData() + b.size(), nullptr, false);
            if (j.is_object())
                return systemFromJson(j);
        }
    }
    return hardware::detectSystem(binary);
}

bool whichExists(const QString &name)
{
    const ResolverContext ctx = ResolverContext::native();
    return ctx.which && ctx.which(name).has_value();
}

// ---- options --------------------------------------------------------------

struct Args {
    std::optional<QString> modelsPath; // nullopt: saved settings, AUTOTUNER_MODELS or ./models
    QString settingsPath;
    QString server;
    QString llamaCppDir;
    QString host;
    long long port = 1234;
    std::optional<long long> ctx;
    std::optional<QString> model;
    bool dryRun = false;
    bool yes = false;
    bool novision = false;
    bool nodraft = false;
    bool nothinking = false;
    bool ngram = false;
    bool noNgram = false;
    bool noMmprojOffload = false;
    bool noPromptCache = false;
    std::optional<long long> cacheRamMib;
    bool noMetrics = false;
    bool slotsApi = false;
    bool forceMlock = false;
    std::optional<QString> mode;
    bool nonInteractive = false;
    bool plain = false;
    bool noColor = false;
    bool debug = false;
    QStringList debugCategory;
    std::optional<QString> performanceTarget;
    bool gui = false;
    std::optional<QString> diagnose; // nargs='?': "" = all models
    std::optional<QString> gpu;
    std::optional<QString> prompt;
    // 5.7.3: modeled --override-kv entries, --yarn-attn-factor, reasoning budget
    std::optional<long long> expertUsedCount;
    std::optional<long long> indexerTopK;
    std::optional<double> yarnAttnFactor;
    std::optional<long long> reasoningBudget;
    std::optional<QString> reasoningBudgetMessage;
    // 5.7.4: reasoning effort, fork-only minimum budget, parallel slots
    std::optional<QString> reasoning;
    std::optional<long long> reasoningBudgetMin;
    std::optional<long long> parallel;
    QStringList passthrough;
    // OCR workflow (ocr_workflow via --ocr-*)
    QStringList ocrInput;
    std::optional<QString> ocrOutput;
    std::optional<QString> ocrPrompt;
    QString ocrPages;
    long long ocrDpi = 220;
    long long ocrMaxTokens = 4096;
    QString ocrFormat = QStringLiteral("markdown");
    long long ocrTimeout = 1200;
    bool ocrKeepRendered = false;
    bool ocrKeepGrounding = false;
};

ArgOption opt(QStringList names, QString dest, QString help, ArgOption::Kind kind = ArgOption::Kind::Store)
{
    ArgOption o;
    o.optionStrings = std::move(names);
    o.dest = std::move(dest);
    o.help = std::move(help);
    o.kind = kind;
    return o;
}

ArgOption flag(QStringList names, QString dest, QString help)
{
    return opt(std::move(names), std::move(dest), std::move(help), ArgOption::Kind::StoreTrue);
}

std::optional<QString> optStr(const QVariant &v)
{
    if (!v.isValid() || v.isNull())
        return std::nullopt;
    return v.toString();
}

std::optional<long long> optInt(const QVariant &v)
{
    if (!v.isValid() || v.isNull())
        return std::nullopt;
    return v.toLongLong();
}

// _parse_args. Throws ArgExit.
Args parseArgs(const QStringList &argv)
{
    QStringList before = argv;
    QStringList passthrough;
    bool separator = false;
    const qsizetype sep = argv.indexOf(QStringLiteral("--"));
    if (sep >= 0) {
        before = argv.mid(0, sep);
        passthrough = argv.mid(sep + 1);
        separator = true;
    }
    QString targetHelp = tuning::describeTargets();
    if (before.contains(QStringLiteral("--plain")))
        targetHelp = asciiSafe(targetHelp);

    ArgParser p(QStringLiteral("auto_tuner"),
                QStringLiteral("Interactive launcher for llama-server with auto-tuned config based on free RAM/VRAM."),
                QStringLiteral("Pass extra llama-server arguments after --, for example: auto_tuner --model Qwen -- "
                               "--threads 8"));
    auto store = [&](QStringList names, QString dest, QString help, QVariant def = QVariant(), QString metavar = {}) {
        ArgOption o = opt(std::move(names), std::move(dest), std::move(help));
        o.defaultValue = std::move(def);
        o.metavar = std::move(metavar);
        return o;
    };
    const QString envServer = qEnvironmentVariable("LLAMA_SERVER", QStringLiteral("llama-server"));
    p.add(store({QStringLiteral("--models-path")}, QStringLiteral("models_path"),
                QStringLiteral("Folder to scan for *.gguf models (default: saved AutoTuner settings, env "
                               "AUTOTUNER_MODELS, or ./models)")));
    p.add(store({QStringLiteral("--settings-path")}, QStringLiteral("settings_path"),
                QStringLiteral("Folder with per-model YAML profiles (default: ./settings)"),
                resourceDir(QStringLiteral("settings"))));
    p.add(store({QStringLiteral("--server")}, QStringLiteral("server"),
                QStringLiteral("Path to the llama-server binary (default: llama-server, env LLAMA_SERVER)"), envServer));
    p.add(store({QStringLiteral("--llama-cpp-dir")}, QStringLiteral("llama_cpp_dir"),
                QStringLiteral("Path to your llama.cpp checkout (env LLAMA_CPP_DIR). All forks in the same parent "
                               "folder are discovered automatically. Useful when llama.cpp lives outside the standard "
                               "search paths (e.g. C:\\LAB\\ai-local\\llama.cpp)."),
                qEnvironmentVariableIsSet("LLAMA_CPP_DIR") ? QVariant(qEnvironmentVariable("LLAMA_CPP_DIR"))
                                                           : QVariant()));
    p.add(store({QStringLiteral("--host")}, QStringLiteral("host"),
                QStringLiteral("Server bind host (default: 127.0.0.1)"), QStringLiteral("127.0.0.1")));
    {
        ArgOption o = store({QStringLiteral("--port")}, QStringLiteral("port"),
                            QStringLiteral("Server port (default: 1234)"), qlonglong(1234));
        o.intType = true;
        p.add(o);
    }
    {
        ArgOption o = store({QStringLiteral("--ctx")}, QStringLiteral("ctx"),
                            QStringLiteral("Override context length (otherwise auto-tuned)"));
        o.intType = true;
        p.add(o);
    }
    p.add(store({QStringLiteral("--model")}, QStringLiteral("model"),
                QStringLiteral("Pick model by substring without showing the menu")));
    p.add(flag({QStringLiteral("--dry-run")}, QStringLiteral("dry_run"),
               QStringLiteral("Print the command but don't start the server")));
    p.add(flag({QStringLiteral("--yes"), QStringLiteral("-y")}, QStringLiteral("yes"),
               QStringLiteral("Skip the launch confirmation prompt")));
    p.add(flag({QStringLiteral("--novision")}, QStringLiteral("novision"),
               QStringLiteral("Disable vision (mmproj) even if available")));
    p.add(flag({QStringLiteral("--nodraft")}, QStringLiteral("nodraft"),
               QStringLiteral("Disable speculative decoding/draft model")));
    p.add(flag({QStringLiteral("--nothinking")}, QStringLiteral("nothinking"),
               QStringLiteral("Disable thinking/reasoning output")));
    p.add(flag({QStringLiteral("--ngram")}, QStringLiteral("ngram"),
               QStringLiteral("Explicitly enable n-gram self-speculative decoding (already on by default for every "
                              "model).")));
    p.add(flag({QStringLiteral("--no-ngram")}, QStringLiteral("no_ngram"),
               QStringLiteral("Disable the default n-gram self-speculative decoding path.")));
    p.add(flag({QStringLiteral("--no-mmproj-offload")}, QStringLiteral("no_mmproj_offload"),
               QStringLiteral("Keep an active vision projector in system RAM instead of VRAM. The AutoTuner moves its "
                              "estimated footprint to the RAM budget.")));
    {
        ArgOption o = opt({QStringLiteral("--ocr-input")}, QStringLiteral("ocr_input"),
                          QStringLiteral("Run the shared OCR workflow for a file or folder. May be repeated; PDF pages "
                                         "are rendered and Office files are converted with LibreOffice."),
                          ArgOption::Kind::Append);
        o.metavar = QStringLiteral("PATH");
        o.defaultValue = QStringList();
        p.add(o);
    }
    p.add(store({QStringLiteral("--ocr-output")}, QStringLiteral("ocr_output"),
                QStringLiteral("OCR output parent directory (default: ./ocr-output)."), QVariant(),
                QStringLiteral("DIR")));
    p.add(store({QStringLiteral("--ocr-prompt")}, QStringLiteral("ocr_prompt"),
                QStringLiteral("Override the detected OCR model family's verified task prompt.")));
    p.add(store({QStringLiteral("--ocr-pages")}, QStringLiteral("ocr_pages"),
                QStringLiteral("PDF page selection such as 1-3,5 (default: all pages)."), QString(),
                QStringLiteral("RANGE")));
    {
        ArgOption o = store({QStringLiteral("--ocr-dpi")}, QStringLiteral("ocr_dpi"),
                            QStringLiteral("PDF render DPI, clamped to 72-600 (default: 220)."), qlonglong(220),
                            QStringLiteral("N"));
        o.intType = true;
        p.add(o);
    }
    {
        ArgOption o = store({QStringLiteral("--ocr-max-tokens")}, QStringLiteral("ocr_max_tokens"),
                            QStringLiteral("Maximum generated tokens per page (default: 4096)."), qlonglong(4096),
                            QStringLiteral("N"));
        o.intType = true;
        p.add(o);
    }
    {
        ArgOption o = store({QStringLiteral("--ocr-format")}, QStringLiteral("ocr_format"),
                            QStringLiteral("Combined/page output format (default: markdown)."),
                            QStringLiteral("markdown"));
        o.choices = {QStringLiteral("markdown"), QStringLiteral("text")};
        p.add(o);
    }
    {
        ArgOption o = store({QStringLiteral("--ocr-timeout")}, QStringLiteral("ocr_timeout"),
                            QStringLiteral("llama-server request timeout per page (default: 1200)."), qlonglong(1200),
                            QStringLiteral("SECONDS"));
        o.intType = true;
        p.add(o);
    }
    p.add(flag({QStringLiteral("--ocr-keep-rendered")}, QStringLiteral("ocr_keep_rendered"),
               QStringLiteral("Keep normalized/rendered page PNG files beside OCR results.")));
    p.add(flag({QStringLiteral("--ocr-keep-grounding")}, QStringLiteral("ocr_keep_grounding"),
               QStringLiteral("Keep <|ref|>/<|det|> coordinate markup instead of cleaning it.")));
    p.add(flag({QStringLiteral("--no-prompt-cache")}, QStringLiteral("no_prompt_cache"),
               QStringLiteral("Disable host-memory prompt caching (--cache-ram 0). By default prompt caching is "
                              "auto-enabled; Vision caching requires llama.cpp b10045+ and safely falls back to off on "
                              "older/unprobeable builds.")));
    {
        ArgOption o = store({QStringLiteral("--cache-ram-mib")}, QStringLiteral("cache_ram_mib"),
                            QStringLiteral("Maximum host prompt-cache size in MiB (default: saved GUI value; -1 "
                                           "unlimited, 0 disabled). --no-prompt-cache wins."),
                            QVariant(), QStringLiteral("MIB"));
        o.intType = true;
        p.add(o);
    }
    p.add(flag({QStringLiteral("--no-metrics")}, QStringLiteral("no_metrics"),
               QStringLiteral("Do not pass --metrics; disables the GET /metrics endpoint.")));
    p.add(flag({QStringLiteral("--slots-api")}, QStringLiteral("slots_api"),
               QStringLiteral("Enable GET /slots. AutoTuner requests --slots when enabled and --no-slots when "
                              "disabled; unsupported flags are compatibility-filtered.")));
    p.add(flag({QStringLiteral("--force-mlock")}, QStringLiteral("force_mlock"),
               QStringLiteral("Force a locking --load-mode (mlock/mmap+mlock) even when the auto-tuner would otherwise "
                              "skip it; requires sufficient free RAM/VRAM and OS privileges, and a b10151+ build on "
                              "GPU systems")));
    {
        ArgOption o = store({QStringLiteral("--mode")}, QStringLiteral("mode"),
                            QStringLiteral("Sampling mode (default: saved GUI preference or chat)."));
        o.choices = {QStringLiteral("chat"), QStringLiteral("coding")};
        p.add(o);
    }
    p.add(flag({QStringLiteral("--non-interactive")}, QStringLiteral("non_interactive"),
               QStringLiteral("Never prompt; requires an unambiguous --model and uses safe availability defaults.")));
    p.add(flag({QStringLiteral("--plain")}, QStringLiteral("plain"),
               QStringLiteral("Use ASCII-only terminal output (safe for logs and legacy consoles).")));
    p.add(flag({QStringLiteral("--no-color")}, QStringLiteral("no_color"),
               QStringLiteral("Disable ANSI color even in a supported terminal.")));
    p.add(flag({QStringLiteral("--debug")}, QStringLiteral("debug"), QStringLiteral("Enable all debug output.")));
    {
        ArgOption o = opt({QStringLiteral("--debug-category")}, QStringLiteral("debug_category"),
                          QStringLiteral("Enable a debug category; may be repeated."), ArgOption::Kind::Append);
        o.choices = {QStringLiteral("hardware"), QStringLiteral("scanner"), QStringLiteral("llama_cpp"),
                     QStringLiteral("config")};
        o.defaultValue = QStringList();
        p.add(o);
    }
    {
        ArgOption o = store({QStringLiteral("--performance-target")}, QStringLiteral("performance_target"),
                            QStringLiteral("VRAM utilisation preset. Overrides any 'performance_target:' in the YAML "
                                           "profile. Tiers:\n")
                                + targetHelp,
                            QVariant(), QStringLiteral("{safe,balanced,throughput,low_vram}"));
        o.choices = tuning::listTargetNames();
        p.add(o);
    }
    p.add(flag({QStringLiteral("--gui")}, QStringLiteral("gui"),
               QStringLiteral("Open the Qt log-viewer window after the server starts (requires PyQt6; server "
                              "stdout/stderr stream into the window).")));
    {
        ArgOption o = store({QStringLiteral("--diagnose")}, QStringLiteral("diagnose"),
                            QStringLiteral("Print a metadata diagnostic report for matching model(s) and exit without "
                                           "launching. With a substring: filters by name (case-insensitive "
                                           "contains-match). Without: reports all models."),
                            QVariant(), QStringLiteral("SUBSTR"));
        o.optionalValue = true;
        o.constValue = QString();
        p.add(o);
    }
    {
        ArgOption o = store({QStringLiteral("--gpu"), QStringLiteral("-g")}, QStringLiteral("gpu"),
                            QStringLiteral("Pin this server to ONE GPU exclusively (boots only on the named card, hides "
                                           "the rest). NAME is matched case-insensitively as a substring of the card "
                                           "name, e.g. 'R9700' or '9070'. Use when launching a second server so it "
                                           "lands on the still-free card instead of piling onto an already-full one. "
                                           "Overrides the persisted forced_gpu setting; omit to use auto selection."),
                            QVariant(), QStringLiteral("NAME"));
        p.add(o);
    }
    {
        ArgOption o = store({QStringLiteral("--expert-used-count")}, QStringLiteral("expert_used_count"),
                            QStringLiteral("Override active routed MoE experts per token via --override-kv "
                                           "<arch>.expert_used_count=int:N (scalar GGUF keys only)."),
                            QVariant(), QStringLiteral("N"));
        o.intType = true;
        p.add(o);
    }
    {
        ArgOption o = store({QStringLiteral("--indexer-top-k")}, QStringLiteral("indexer_top_k"),
                            QStringLiteral("Override sparse-attention indexer budget via --override-kv "
                                           "<arch>.attention.indexer.top_k=int:N (auto-aligned to "
                                           "kpool/compress_ratio)."),
                            QVariant(), QStringLiteral("N"));
        o.intType = true;
        p.add(o);
    }
    {
        ArgOption o = store({QStringLiteral("--yarn-attn-factor")}, QStringLiteral("yarn_attn_factor"),
                            QStringLiteral("Set llama-server --yarn-attn-factor F (<=0 leaves llama.cpp default)."),
                            QVariant(), QStringLiteral("F"));
        o.floatType = true;
        p.add(o);
    }
    {
        ArgOption o = store({QStringLiteral("--reasoning")}, QStringLiteral("reasoning"),
                            QStringLiteral("Reasoning effort override: 'off' passes --reasoning off; levels "
                                           "minimal..extra_high pass --chat-template-kwargs reasoning_effort."),
                            QVariant(), QStringLiteral("{auto,off,minimal,low,medium,high,xhigh,max,extra_high}"));
        o.choices = {QStringLiteral("auto"),   QStringLiteral("off"),  QStringLiteral("minimal"),
                     QStringLiteral("low"),    QStringLiteral("medium"), QStringLiteral("high"),
                     QStringLiteral("xhigh"),  QStringLiteral("max"),  QStringLiteral("extra_high")};
        p.add(o);
    }
    {
        ArgOption o = store({QStringLiteral("--reasoning-budget")}, QStringLiteral("reasoning_budget"),
                            QStringLiteral("Set llama-server --reasoning-budget N (-1 unlimited, 0 off, N>0 max cap)."),
                            QVariant(), QStringLiteral("N"));
        o.intType = true;
        p.add(o);
    }
    {
        ArgOption o = store({QStringLiteral("--reasoning-budget-min")}, QStringLiteral("reasoning_budget_min"),
                            QStringLiteral("Set --reasoning-budget-min N (only emitted when the selected llama-server "
                                           "binary advertises --reasoning-budget-min)."),
                            QVariant(), QStringLiteral("N"));
        o.intType = true;
        p.add(o);
    }
    p.add(store({QStringLiteral("--reasoning-budget-message")}, QStringLiteral("reasoning_budget_message"),
                QStringLiteral("Message injected before </think> when --reasoning-budget is exhausted."), QVariant(),
                QStringLiteral("TEXT")));
    {
        ArgOption o = store({QStringLiteral("--parallel"), QStringLiteral("-np")}, QStringLiteral("parallel"),
                            QStringLiteral("Override parallel request slots (--parallel / -np)."), QVariant(),
                            QStringLiteral("N"));
        o.intType = true;
        p.add(o);
    }
    p.add(store({QStringLiteral("--prompt")}, QStringLiteral("prompt"),
                QStringLiteral("Prompt text for diffusion models (llama-diffusion-cli is single-shot and needs a "
                               "prompt). Ignored for server models.")));
    {
        ArgOption o = opt({QStringLiteral("--version")}, QStringLiteral("version"),
                          QStringLiteral("Show the AutoTuner version and exit."), ArgOption::Kind::Version);
        o.version = QStringLiteral("AutoTuner v%1").arg(kVersion);
        p.add(o);
    }
    const auto ns = p.parse(before);
    Args a;
    a.modelsPath = optStr(ns.value(QStringLiteral("models_path")));
    a.settingsPath = ns.value(QStringLiteral("settings_path")).toString();
    a.server = ns.value(QStringLiteral("server")).toString();
    a.llamaCppDir = optStr(ns.value(QStringLiteral("llama_cpp_dir"))).value_or(QString());
    a.host = ns.value(QStringLiteral("host")).toString();
    a.port = ns.value(QStringLiteral("port")).toLongLong();
    a.ctx = optInt(ns.value(QStringLiteral("ctx")));
    a.model = optStr(ns.value(QStringLiteral("model")));
    a.dryRun = ns.value(QStringLiteral("dry_run")).toBool();
    a.yes = ns.value(QStringLiteral("yes")).toBool();
    a.novision = ns.value(QStringLiteral("novision")).toBool();
    a.nodraft = ns.value(QStringLiteral("nodraft")).toBool();
    a.nothinking = ns.value(QStringLiteral("nothinking")).toBool();
    a.ngram = ns.value(QStringLiteral("ngram")).toBool();
    a.noNgram = ns.value(QStringLiteral("no_ngram")).toBool();
    a.noMmprojOffload = ns.value(QStringLiteral("no_mmproj_offload")).toBool();
    a.noPromptCache = ns.value(QStringLiteral("no_prompt_cache")).toBool();
    a.cacheRamMib = optInt(ns.value(QStringLiteral("cache_ram_mib")));
    a.noMetrics = ns.value(QStringLiteral("no_metrics")).toBool();
    a.slotsApi = ns.value(QStringLiteral("slots_api")).toBool();
    a.forceMlock = ns.value(QStringLiteral("force_mlock")).toBool();
    a.mode = optStr(ns.value(QStringLiteral("mode")));
    a.nonInteractive = ns.value(QStringLiteral("non_interactive")).toBool();
    a.plain = ns.value(QStringLiteral("plain")).toBool();
    a.noColor = ns.value(QStringLiteral("no_color")).toBool();
    a.debug = ns.value(QStringLiteral("debug")).toBool();
    a.debugCategory = ns.value(QStringLiteral("debug_category")).toStringList();
    a.performanceTarget = optStr(ns.value(QStringLiteral("performance_target")));
    a.gui = ns.value(QStringLiteral("gui")).toBool();
    a.diagnose = optStr(ns.value(QStringLiteral("diagnose")));
    a.gpu = optStr(ns.value(QStringLiteral("gpu")));
    a.prompt = optStr(ns.value(QStringLiteral("prompt")));
    a.expertUsedCount = optInt(ns.value(QStringLiteral("expert_used_count")));
    a.indexerTopK = optInt(ns.value(QStringLiteral("indexer_top_k")));
    if (const QVariant v = ns.value(QStringLiteral("yarn_attn_factor")); v.isValid() && !v.isNull())
        a.yarnAttnFactor = v.toDouble();
    a.reasoningBudget = optInt(ns.value(QStringLiteral("reasoning_budget")));
    a.reasoningBudgetMessage = optStr(ns.value(QStringLiteral("reasoning_budget_message")));
    a.reasoning = optStr(ns.value(QStringLiteral("reasoning")));
    a.reasoningBudgetMin = optInt(ns.value(QStringLiteral("reasoning_budget_min")));
    a.parallel = optInt(ns.value(QStringLiteral("parallel")));
    a.passthrough = separator ? passthrough : QStringList();
    a.ocrInput = ns.value(QStringLiteral("ocr_input")).toStringList();
    a.ocrOutput = optStr(ns.value(QStringLiteral("ocr_output")));
    a.ocrPrompt = optStr(ns.value(QStringLiteral("ocr_prompt")));
    a.ocrPages = ns.value(QStringLiteral("ocr_pages")).toString();
    a.ocrDpi = ns.value(QStringLiteral("ocr_dpi")).toLongLong();
    a.ocrMaxTokens = ns.value(QStringLiteral("ocr_max_tokens")).toLongLong();
    a.ocrFormat = ns.value(QStringLiteral("ocr_format")).toString();
    a.ocrTimeout = ns.value(QStringLiteral("ocr_timeout")).toLongLong();
    a.ocrKeepRendered = ns.value(QStringLiteral("ocr_keep_rendered")).toBool();
    a.ocrKeepGrounding = ns.value(QStringLiteral("ocr_keep_grounding")).toBool();
    return a;
}

QString effectiveMode(const Args &args)
{
    if (args.mode && !args.mode->isEmpty())
        return *args.mode;
    const auto saved = settings::getMode();
    if (saved && !saved->isEmpty())
        return *saved;
    return QStringLiteral("chat");
}

long long effectivePromptCacheMib(const Args &args)
{
    if (args.noPromptCache)
        return 0;
    return std::max<long long>(-1, args.cacheRamMib ? *args.cacheRamMib : settings::getPromptCacheRamMib());
}

// ---- presentation ---------------------------------------------------------

void printBanner()
{
    print();
    renderer().heading(QStringLiteral("AutoTuner v%1  |  llama.cpp launcher").arg(kVersion));
    print(QStringLiteral("  Hardware-aware model selection, memory planning, and server launch."));
}

QString capabilityMarkers(const ModelEntry &entry)
{
    const bool plain = renderer().plain;
    const QStringList symbols = plain ? QStringList{QStringLiteral("[V]"), QStringLiteral("[D]"), QStringLiteral("[T]"),
                                                    QStringLiteral("[U]"), QStringLiteral("[O]")}
                                      : QStringList{QString::fromUcs4(U"\U0001F441"), QString::fromUcs4(U"\u26A1"),
                                                    QString::fromUcs4(U"\U0001F9E0"), QString::fromUcs4(U"\U0001F6E0"),
                                                    QString::fromUcs4(U"\U0001F4C4")};
    QStringList markers;
    if (entry.hasVision())
        markers << symbols[0];
    if (entry.hasSpeculativeDraft())
        markers << symbols[1];
    if (entry.supportsThinking())
        markers << symbols[2];
    if (entry.supportsToolUse())
        markers << symbols[3];
    if (ocr::isOcrModel(entry))
        markers << symbols[4];
    return markers.isEmpty() ? QStringLiteral("-") : markers.join(QLatin1Char(' '));
}

QString padRight(const QString &s, int width)
{
    const int len = int(s.toUcs4().size());
    return len >= width ? s : s + QString(width - len, QLatin1Char(' '));
}

QString padLeft(const QString &s, int width)
{
    const int len = int(s.toUcs4().size());
    return len >= width ? s : QString(width - len, QLatin1Char(' ')) + s;
}

QList<ModelEntry> printMenu(const QMap<QString, QList<ModelEntry>> &groups)
{
    QList<ModelEntry> flat;
    Renderer &r = renderer();
    r.section(QStringLiteral("Available models"));
    const QString legend = r.plain ? QStringLiteral("[V] vision / [D] draft/MTP / [T] thinking / [U] tools / [O] OCR")
                                   : QString::fromUcs4(U"\U0001F441 vision / \u26A1 draft/MTP / \U0001F9E0 thinking / "
                                                       U"\U0001F6E0 tools / \U0001F4C4 OCR");
    for (const QString &line : r.lines(legend))
        print(QStringLiteral("  ") + line);
    const bool compact = r.width < 60;
    const int nameWidth = std::max(12, r.width - (r.plain ? 39 : 34));
    int idx = 1;
    QStringList names = groups.keys();
    std::sort(names.begin(), names.end());
    for (const QString &groupName : names) {
        QList<ModelEntry> entries = groups.value(groupName);
        std::stable_sort(entries.begin(), entries.end(),
                         [](const ModelEntry &a, const ModelEntry &b) { return a.name.toLower() < b.name.toLower(); });
        if (entries.isEmpty())
            continue;
        print(r.style(QStringLiteral("\n  [%1]").arg(groupName), QStringLiteral("1")));
        for (const ModelEntry &entry : entries) {
            const QString context =
                entry.nativeContext() ? QStringLiteral("%1k").arg(entry.nativeContext() / 1024) : QStringLiteral("-");
            const QString markers = capabilityMarkers(entry);
            if (compact) {
                print(QStringLiteral("  %1. %2").arg(padLeft(QString::number(idx), 3),
                                                     r.truncate(entry.name, std::max(8, r.width - 7))));
                print(QStringLiteral("       %1G | ctx %2 | %3").arg(f1(entry.sizeGb()), context, markers));
            } else {
                const QString name = r.truncate(entry.name, nameWidth);
                print(QStringLiteral("  %1  %2  %3G  %4  %5")
                          .arg(padLeft(QString::number(idx), 3), padRight(name, nameWidth), padLeft(f1(entry.sizeGb()), 5),
                               padLeft(context, 5), markers));
            }
            flat << entry;
            ++idx;
        }
    }
    print();
    return flat;
}

QString sampleStr(const Json &s, const char *key)
{
    if (!s.is_object() || !s.contains(key))
        return QStringLiteral("None");
    return QString::fromStdString(py::str(s[key]));
}

void printConfig(const ModelEntry &model, const ModelProfile &profile, const TunedConfig &cfg, const SystemInfo &system)
{
    print(bar());
    print(QStringLiteral("Model:    %1").arg(model.name));
    print(QStringLiteral("Profile:  %1").arg(profile.displayName)
          + (profile.sourceFile && !profile.sourceFile->isEmpty() ? QStringLiteral("  (%1)").arg(*profile.sourceFile)
                                                                  : QString()));
    if (!profile.notes.isEmpty())
        print(QStringLiteral("Notes:    %1").arg(profile.notes));
    if (model.mmproj)
        print(QStringLiteral("Vision:   %1").arg(fileNameOf(*model.mmproj)));
    print(bar());

    QString placement;
    if (cfg.nCpuMoe && *cfg.nCpuMoe > 0)
        placement = QStringLiteral("MoE hybrid: %1 expert layers on CPU, remaining resident weights on GPU")
                        .arg(*cfg.nCpuMoe);
    else if (cfg.fullOffload)
        placement = QStringLiteral("GPU full offload (ngl=all of %1)")
                        .arg(model.nLayers() ? QString::number(model.nLayers()) : QStringLiteral("?"));
    else if (cfg.ngl > 0)
        placement = QStringLiteral("hybrid: %1 layers on GPU, rest on CPU").arg(cfg.ngl);
    else
        placement = QStringLiteral("CPU only");
    print(QStringLiteral("  Placement       : %1").arg(placement));
    print(QStringLiteral("  Perf target     : %1").arg(cfg.performanceTarget));
    print(QStringLiteral("  Context         : %1 tokens").arg(thousands(cfg.ctx)));
    print(QStringLiteral("  KV cache quant  : K=%1  V=%2").arg(cfg.cacheK, cfg.cacheV)
          + (!cfg.kvQuantStrategy.isEmpty() && cfg.kvQuantStrategy != QLatin1String("symmetric")
                 ? QStringLiteral("  [%1]").arg(cfg.kvQuantStrategy)
                 : QString()));
    print(QStringLiteral("  Threads         : %1 (batch: %2)").arg(cfg.threads).arg(cfg.batchThreads));
    print(QStringLiteral("  Batch / ubatch  : %1 / %2").arg(cfg.batch).arg(cfg.ubatch));
    print(QStringLiteral("  Parallel slots  : %1%2 (--parallel / -np)")
              .arg(cfg.nParallel)
              .arg(cfg.nParallelForced ? QStringLiteral(" (manual)") : QString()));
    print(QStringLiteral("  Flash attention : %1").arg(cfg.flashAttn ? QStringLiteral("on") : QStringLiteral("off")));
    if (const auto loadMode = tuning::effectiveLoadMode(cfg))
        print(QStringLiteral("  Load mode       : %1").arg(*loadMode));
    if (cfg.expertUsedCount && *cfg.expertUsedCount != 0) {
        const QString suffix = (cfg.expertUsedCountDefault != 0 && cfg.expertCount != 0)
                                   ? QStringLiteral(" (default %1/%2)").arg(cfg.expertUsedCountDefault).arg(cfg.expertCount)
                                   : QString();
        print(QStringLiteral("  Active experts  : %1%2").arg(*cfg.expertUsedCount).arg(suffix));
    }
    if (cfg.indexerTopK && *cfg.indexerTopK != 0) {
        QStringList parts;
        if (cfg.indexerTopKDefault != 0)
            parts << QStringLiteral("default %1").arg(cfg.indexerTopKDefault);
        if (cfg.indexerKpool > 1)
            parts << QStringLiteral("kpool %1").arg(cfg.indexerKpool);
        const QString suffix = parts.isEmpty() ? QString() : QStringLiteral(" (%1)").arg(parts.join(QStringLiteral(", ")));
        print(QStringLiteral("  Sparse attn topk: %1%2").arg(thousands(*cfg.indexerTopK), suffix));
    }
    if (cfg.yarnAttnFactor > 0.0)
        print(QStringLiteral("  YaRN attn factor: %1").arg(tuning::pyFixed(cfg.yarnAttnFactor, 2)));
    if (cfg.numa && !cfg.numa->isEmpty())
        print(QStringLiteral("  NUMA            : %1").arg(*cfg.numa));
    if (cfg.noContextShift)
        print(QStringLiteral("  no-context-shift: on (better performance for large context)"));
    if (cfg.tensorSplit && !cfg.tensorSplit->isEmpty())
        print(QStringLiteral("  Tensor split    : %1").arg(*cfg.tensorSplit));
    if (cfg.mainGpu)
        print(QStringLiteral("  Main GPU        : %1").arg(*cfg.mainGpu));
    if (model.pleShard && !model.ple)
        print(QStringLiteral("  PLE shard (--ple): %1").arg(fileNameOf(*model.pleShard)));
    if (!model.loraAdapters.isEmpty()) {
        QStringList names;
        for (const auto &a : model.loraAdapters)
            names << QStringLiteral("%1@%2").arg(fileNameOf(a.path), QString::number(a.effectiveScale(), 'g', 6));
        print(QStringLiteral("  LoRA (--lora)   : %1%2")
                  .arg(names.join(QStringLiteral(", ")),
                       model.loraInitWithoutApply ? QStringLiteral(" [preloaded 0.0, --lora-init-without-apply]")
                                                  : QString()));
    }
    {
        QList<std::pair<QString, QString>> env;
        for (const auto &kv : cfg.envOverrides)
            if (kv.first != QLatin1String("CUDA_VISIBLE_DEVICES") && kv.first != QLatin1String("HIP_VISIBLE_DEVICES")
                && kv.first != QLatin1String("GGML_VK_VISIBLE_DEVICES")
                && kv.first != QLatin1String("ONEAPI_DEVICE_SELECTOR"))
                env << kv;
        std::sort(env.begin(), env.end());
        QStringList rendered;
        for (const auto &kv : env)
            rendered << kv.first + QLatin1Char('=') + kv.second;
        if (!rendered.isEmpty())
            print(QStringLiteral("  Env overrides   : %1").arg(rendered.join(QStringLiteral(", "))));
    }
    const Json &s = cfg.sampling;
    print(QStringLiteral("  Sampling        : temp=%1 top_k=%2 top_p=%3 min_p=%4 rep=%5")
              .arg(sampleStr(s, "temperature"), sampleStr(s, "top_k"), sampleStr(s, "top_p"), sampleStr(s, "min_p"),
                   sampleStr(s, "repeat_penalty")));

    print();
    print(QStringLiteral("  Memory estimate (with current options):"));
    const double mappedModelRamGb = cfg.mappedModelRamGb;
    const double mappedModelResidentGb = cfg.mappedModelResidentGb;
    const double runtimeRamOverheadGb = cfg.runtimeRamOverheadGb;
    const QString gpuLabel = cfg.unifiedMemory ? QStringLiteral("accelerator") : QStringLiteral("GPU");
    const QString cpuLabel = cfg.unifiedMemory ? QStringLiteral("host") : QStringLiteral("CPU");
    auto gb = [](double v) { return padLeft(f1(v), 5); };
    print(QStringLiteral("    Model %1: ~ %2 GB").arg(padRight(gpuLabel, 11), gb(cfg.estimatedModelVramGb)));
    print(QStringLiteral("    Model %1: ~ %2 GB").arg(padRight(cpuLabel, 11), gb(cfg.estimatedModelRamGb)));
    if (mappedModelRamGb != 0.0)
        print(QStringLiteral("    Lazy mapped file : ~ %1 GB (active budget %2 GB)")
                  .arg(gb(mappedModelRamGb), f1(mappedModelResidentGb)));
    if (cfg.visionVramGb != 0.0)
        print(QStringLiteral("    Vision GPU       : ~ %1 GB").arg(gb(cfg.visionVramGb)));
    if (cfg.visionRamGb != 0.0)
        print(QStringLiteral("    Vision RAM       : ~ %1 GB").arg(gb(cfg.visionRamGb)));
    if (cfg.draftVramGb != 0.0)
        print(QStringLiteral("    Draft GPU        : ~ %1 GB").arg(gb(cfg.draftVramGb)));
    if (cfg.loraVramGb != 0.0)
        print(QStringLiteral("    LoRA GPU         : ~ %1 GB").arg(gb(cfg.loraVramGb)));
    if (cfg.runtimeVramOverheadGb != 0.0)
        print(QStringLiteral("    Runtime GPU      : ~ %1 GB").arg(gb(cfg.runtimeVramOverheadGb)));
    if (runtimeRamOverheadGb != 0.0)
        print(QStringLiteral("    Runtime RAM      : ~ %1 GB").arg(gb(runtimeRamOverheadGb)));
    if (cfg.batchVramOverheadGb != 0.0)
        print(QStringLiteral("    Batch workspace  : ~ %1 GB").arg(gb(cfg.batchVramOverheadGb)));
    if (cfg.computeVramGb != 0.0)
        print(QStringLiteral("    Compute GPU      : ~ %1 GB").arg(gb(cfg.computeVramGb)));
    if (cfg.computeRamGb != 0.0)
        print(QStringLiteral("    Compute RAM      : ~ %1 GB").arg(gb(cfg.computeRamGb)));
    print(QStringLiteral("    KV cache         : ~ %1 GB").arg(gb(cfg.estimatedKvGb)));
    const double recurrentTotal = cfg.recurrentStateVramGb + cfg.recurrentStateRamGb;
    if (recurrentTotal != 0.0)
        print(QStringLiteral("    Recurrent state  : ~ %1 GB").arg(gb(recurrentTotal)));
    if (cfg.promptCacheRamGb != 0.0)
        print(QStringLiteral("    Prompt RAM       : ~ %1 GB").arg(gb(cfg.promptCacheRamGb)));
    if (cfg.unifiedMemory) {
        const double total = cfg.estimatedModelVramGb + cfg.estimatedModelRamGb + mappedModelResidentGb
                             + cfg.visionVramGb + cfg.visionRamGb + cfg.draftVramGb + cfg.loraVramGb + cfg.estimatedKvGb
                             + cfg.recurrentStateVramGb + cfg.recurrentStateRamGb + cfg.runtimeVramOverheadGb
                             + cfg.computeVramGb + runtimeRamOverheadGb + cfg.computeRamGb + cfg.batchVramOverheadGb
                             + cfg.promptCacheRamGb;
        print(QStringLiteral("    Unified total    : ~ %1 GB   (%2 GB accelerator-addressable before launch)")
                  .arg(gb(total), f1(std::min(system.freeRamGb, system.freeVramGb()))));
    } else {
        print(QStringLiteral("    Capacity         : %1 GB VRAM / %2 GB RAM free before launch")
                  .arg(f1(system.freeVramGb()), f1(system.freeRamGb)));
    }
    if (!cfg.runtimeNotes.isEmpty()) {
        QStringList notes;
        for (const QString &n : cfg.runtimeNotes)
            if (!notes.contains(n))
                notes << n;
        print(QStringLiteral("    Runtime notes    : %1").arg(notes.join(QLatin1Char(' '))));
    }
    if (cfg.warning && !cfg.warning->isEmpty())
        print(QStringLiteral("    Warning          : %1").arg(*cfg.warning));
    print(bar());
}

void printClientSettings(const QString &host, long long port, long long ctx, const ModelEntry &model)
{
    print();
    print(bar());
    print(QString::fromUtf8("  Client settings (Roo-Code, Continue, Cline, Open WebUI, \u2026)"));
    print(bar());
    print(QStringLiteral("    Base URL          : http://%1:%2/v1").arg(host).arg(port));
    print(QStringLiteral("    API key           : sk-no-key   (any non-empty string works)"));
    print(QStringLiteral("    Model name        : %1").arg(model.name));
    const QString hint = renderer().plain ? QStringLiteral("<- set this in your client")
                                          : QString::fromUtf8("\u2190 set this in your client");
    print(QStringLiteral("    Context window    : %1 tokens   %2").arg(thousands(ctx), hint));
    print(bar());
}

// ---- interaction ------------------------------------------------------------

QString input(const QString &prompt)
{
    return Console::instance().input(prompt);
}

bool confirm(const QString &prompt, bool defaultYes = true)
{
    const QString suffix = defaultYes ? QStringLiteral("[Y/n]") : QStringLiteral("[y/N]");
    QString raw;
    try {
        raw = input(QStringLiteral("%1 %2 ").arg(prompt, suffix)).trimmed().toLower();
    } catch (const EndOfInput &) {
        return defaultYes;
    }
    if (raw.isEmpty())
        return defaultYes;
    return raw == QLatin1String("y") || raw == QLatin1String("yes") || raw == QLatin1String("j")
           || raw == QLatin1String("ja");
}

bool isDigits(const QString &s)
{
    if (s.isEmpty())
        return false;
    for (const QChar c : s)
        if (!c.isDigit())
            return false;
    return true;
}

bool isMenuFlag(const QString &p)
{
    static const QStringList words{QStringLiteral("novision"), QStringLiteral("nodraft"), QStringLiteral("nothinking"),
                                   QStringLiteral("ngram"),    QStringLiteral("no-ngram"), QStringLiteral("nongram")};
    return p.startsWith(QStringLiteral("--")) || words.contains(p.toLower());
}

QString lstripDashes(const QString &s)
{
    QString out = s;
    while (out.startsWith(QLatin1Char('-')))
        out.remove(0, 1);
    return out;
}

// _pick_model
std::pair<std::optional<ModelEntry>, QStringList> pickModel(const QList<ModelEntry> &flat,
                                                            const std::optional<QString> &cliQuery)
{
    if (cliQuery && !cliQuery->isEmpty()) {
        QStringList queryParts;
        QStringList flags;
        for (const QString &p : cliQuery->split(QRegularExpression(QStringLiteral("\\s+")), Qt::SkipEmptyParts)) {
            if (isMenuFlag(p))
                flags << lstripDashes(p.toLower());
            else
                queryParts << p;
        }
        const QString q = queryParts.join(QLatin1Char(' ')).toLower();
        QList<ModelEntry> matches;
        for (const ModelEntry &e : flat)
            if (e.name.toLower().contains(q))
                matches << e;
        if (matches.isEmpty()) {
            print(QStringLiteral("[AutoTuner] No model matched --model '%1'.").arg(*cliQuery));
            return {std::nullopt, {}};
        }
        if (matches.size() > 1) {
            print(QString::fromUtf8("[AutoTuner] '%1' is ambiguous \u2014 matches:").arg(*cliQuery));
            for (const ModelEntry &e : matches)
                print(QStringLiteral("    - %1").arg(e.name));
            return {std::nullopt, {}};
        }
        return {matches.first(), flags};
    }
    for (;;) {
        QString raw;
        try {
            raw = input(QStringLiteral("Select a model [1-%1, q to quit]: ").arg(flat.size())).trimmed();
        } catch (const EndOfInput &) {
            return {std::nullopt, {}};
        }
        const QString lower = raw.toLower();
        if (lower == QLatin1String("q") || lower == QLatin1String("quit") || lower == QLatin1String("exit"))
            return {std::nullopt, {}};
        std::optional<QString> modelIdx;
        QStringList flags;
        for (const QString &p : raw.split(QRegularExpression(QStringLiteral("\\s+")), Qt::SkipEmptyParts)) {
            if (isMenuFlag(p))
                flags << lstripDashes(p.toLower());
            else if (!modelIdx && isDigits(p))
                modelIdx = p;
            else
                flags << lstripDashes(p.toLower());
        }
        if (!modelIdx) {
            print(QStringLiteral("  please enter a number (optionally followed by flags like '--novision')."));
            continue;
        }
        const long long n = modelIdx->toLongLong();
        if (n < 1 || n > flat.size()) {
            print(QStringLiteral("  number must be between 1 and %1.").arg(flat.size()));
            continue;
        }
        return {flat[int(n - 1)], flags};
    }
}

struct Features {
    bool useVision = false;
    bool useDraft = false;
    bool useThinking = false;
    bool useNgram = false;
    std::optional<ModelEntry> effectiveDraft;
};

// _ask_interactive_features (mutates model.mmproj like Python)
Features askInteractiveFeatures(ModelEntry &model, const std::optional<ModelEntry> &draftModel, bool forceNgram,
                                bool disableNgram, bool nonInteractive, bool draftAvailable, bool thinkingAvailable,
                                bool draftDefault)
{
    const bool externalDraftOff = !draftDefault && draftModel.has_value();
    if (nonInteractive)
        return {model.mmproj.has_value(), draftAvailable && !externalDraftOff, thinkingAvailable,
                forceNgram || !disableNgram, draftModel};
    Features f;
    if (model.mmproj) {
        f.useVision = confirm(QStringLiteral("Vision aktivieren? (%1)").arg(fileNameOf(*model.mmproj)), true);
        if (!f.useVision)
            model.mmproj.reset();
    }
    f.effectiveDraft = draftModel;
    if (draftAvailable) {
        const QString detail = f.effectiveDraft ? f.effectiveDraft->name : QStringLiteral("embedded MTP");
        f.useDraft = confirm(QStringLiteral("Draft aktivieren? (%1)").arg(detail), !externalDraftOff);
        if (!f.useDraft)
            f.effectiveDraft.reset();
    }
    if (thinkingAvailable)
        f.useThinking = confirm(QStringLiteral("Thinking/Reasoning aktivieren? (<|think|> / <|reserved_special_token>)"),
                                true);
    if (disableNgram)
        f.useNgram = false;
    else if (forceNgram)
        f.useNgram = true;
    else
        f.useNgram = confirm(QStringLiteral("n-gram self-speculative decoding aktivieren?"), true);
    return f;
}

// _ocr_options_for_selection: the same OCR job options the Qt dialog exposes.
// Throws ocr::OcrWorkflowError.
std::optional<ocr::OcrJobOptions> ocrOptionsForSelection(const ModelEntry &model, const Args &args, bool useVision,
                                                         bool nonInteractive)
{
    const bool requested = !args.ocrInput.isEmpty();
    if (!requested) {
        if (nonInteractive || !ocr::isOcrModel(model))
            return std::nullopt;
        if (!confirm(QStringLiteral("OCR document workflow for this model?"), true))
            return std::nullopt;
    }
    if (!useVision || !model.mmproj)
        throw ocr::OcrWorkflowError(QStringLiteral("OCR requires the model's matching mmproj; do not use --novision."));
    const ocr::OcrModelPreset &preset = ocr::ocrModelPreset(model);
    const QString projectorWarning = ocr::ocrProjectorWarning(model);
    if (!projectorWarning.isEmpty())
        print(QStringLiteral("[AutoTuner] OCR projector warning: %1").arg(projectorWarning));
    QStringList rawInputs = args.ocrInput;
    if (rawInputs.isEmpty()) {
        QString raw;
        try {
            raw = input(QStringLiteral("OCR input file/folder (separate several paths with ';'): ")).trimmed();
        } catch (const EndOfInput &) {
            throw ocr::OcrWorkflowError(QStringLiteral("No OCR input was provided"));
        }
        for (const QString &part : raw.split(QLatin1Char(';')))
            if (!part.trimmed().isEmpty())
                rawInputs << part.trimmed();
    }
    if (rawInputs.isEmpty())
        throw ocr::OcrWorkflowError(QStringLiteral("No OCR input was provided"));

    const QString defaultOutput = settings::pathStr(QDir::currentPath() + QStringLiteral("/ocr-output"));
    QString outputRaw = args.ocrOutput.value_or(QString());
    if (outputRaw.isEmpty() && !nonInteractive) {
        QString entered;
        try {
            entered = input(QStringLiteral("OCR output folder [%1]: ").arg(defaultOutput)).trimmed();
        } catch (const EndOfInput &) {
        }
        outputRaw = entered.isEmpty() ? defaultOutput : entered;
    }
    const QString outputDir = outputRaw.isEmpty() ? defaultOutput : outputRaw;

    std::optional<QString> prompt = args.ocrPrompt;
    if (!prompt && !nonInteractive) {
        QString entered;
        try {
            entered = input(QStringLiteral("OCR prompt [%1]: ").arg(preset.prompt)).trimmed();
        } catch (const EndOfInput &) {
        }
        prompt = entered.isEmpty() ? preset.prompt : entered;
    }
    ocr::OcrJobOptions o;
    o.inputs = rawInputs;
    o.outputDir = outputDir;
    o.prompt = prompt.value_or(preset.prompt);
    o.maxTokens = args.ocrMaxTokens;
    o.dpi = args.ocrDpi;
    o.pageRange = args.ocrPages;
    o.outputFormat = args.ocrFormat;
    o.keepRendered = args.ocrKeepRendered;
    o.stripGrounding = args.ocrKeepGrounding ? false : preset.stripGrounding;
    o.requestTimeoutSeconds = args.ocrTimeout;
    o.stopServerWhenDone = true;
    return o.normalized();
}

// _run_ocr_terminal_job: start a job-owned server, process the documents,
// then release VRAM. Ctrl+C cancels through the console interrupt flag.
int runOcrTerminalJob(const QStringList &cmd, const TunedConfig &cfg, const ModelEntry &model,
                      const profiles::ModelProfile &profile, const Args &args, const ocr::OcrJobOptions &options)
{
    const std::optional<int> build = llama::probeBuildNumber(cmd.first());
    const ocr::OcrModelPreset &preset = ocr::ocrModelPreset(model);
    const long long requiredBuild = std::max<long long>(profile.minLlamaBuild, preset.minLlamaBuild);
    if (requiredBuild && build && *build < requiredBuild) {
        print(QStringLiteral("[AutoTuner] OCR requires llama.cpp b%1+ for %2; selected binary reports b%3.")
                  .arg(requiredBuild)
                  .arg(preset.label)
                  .arg(*build));
        return 2;
    }
    if (requiredBuild && !build)
        print(QStringLiteral("[AutoTuner] Warning: could not verify the selected binary's build. %1 is validated on "
                             "b%2+.")
                  .arg(preset.label)
                  .arg(requiredBuild));

    std::unique_ptr<tuning::bench::BenchmarkProcess> server = tuning::bench::makeServerProcess(cmd, cfg.envOverrides);
    const auto progress = [](const QString &stage, int current, int total, const QString &message) {
        const QString counter = total ? QStringLiteral(" [%1/%2]").arg(current).arg(total) : QString();
        print(QStringLiteral("[OCR:%1]%2 %3").arg(stage, counter, message));
    };
    const QString baseUrl = ocr::clientBaseUrl(args.host, int(args.port));
    ocr::OcrJobRunner runner(baseUrl, model.name, options, model.name, build, cmd, progress);

    // Ctrl+C (KeyboardInterrupt in Python) cancels the runner from a watcher.
    std::atomic<bool> userCancel{false};
    std::atomic<bool> watching{true};
    std::thread watcher([&] {
        while (watching.load()) {
            if (Console::instance().takeInterrupt()) {
                userCancel = true;
                runner.cancel();
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
    });
    struct Cleanup {
        std::function<void()> fn;
        ~Cleanup() { fn(); }
    } cleanup{[&] {
        server->stop();
        watching = false;
        watcher.join();
    }};

    bool inferenceStarted = false;
    try {
        std::pair<QString, int> prepared;
        try {
            prepared = runner.prepare();
        } catch (const ocr::OcrCancelled &) {
            if (userCancel.load())
                throw ocr::OcrCancelled(QStringLiteral("OCR preparation cancelled by user"));
            throw;
        }
        print(QStringLiteral("[OCR:prepare] Prepared %1 page(s); job directory: %2").arg(prepared.second).arg(prepared.first));
        if (ocr::tcpPortInUse(args.host, int(args.port)))
            throw ocr::OcrWorkflowError(QStringLiteral("Port %1 is already in use; refusing to send OCR documents to an "
                                                       "unverified endpoint.")
                                            .arg(args.port));
        try {
            server->start();
        } catch (const std::exception &exc) {
            throw std::runtime_error(exc.what());
        }
        ocr::waitForServer(baseUrl, 300, &userCancel, progress, [&] { return !server->exitCode().has_value(); },
                           model.name);
        inferenceStarted = true;
        const ocr::OcrJobResult result = runner.run();
        print(bar());
        print(QStringLiteral("  OCR output   : %1").arg(result.jobDir));
        print(QStringLiteral("  Combined file: %1").arg(result.combinedOutput));
        print(QStringLiteral("  Pages        : %1/%2 complete, %3 failed")
                  .arg(result.completedPages)
                  .arg(result.totalPages)
                  .arg(result.failedPages));
        print(QStringLiteral("  Manifest     : %1").arg(result.manifestPath));
        print(bar());
        if (result.cancelled)
            return 130;
        return result.failedPages ? 1 : 0;
    } catch (const ocr::OcrCancelled &exc) {
        if (userCancel.load() && !inferenceStarted && QString::fromUtf8(exc.what()).contains(QLatin1String("waiting"))) {
            // KeyboardInterrupt while llama-server loads.
            runner.finalizePrepared(QStringLiteral("cancelled"), QStringLiteral("OCR cancelled by user"));
            print(QStringLiteral("\n[AutoTuner] OCR cancelled by user."));
            return 130;
        }
        if (!inferenceStarted)
            runner.finalizePrepared(QStringLiteral("cancelled"), ocr::exceptionText(exc));
        print(QStringLiteral("[AutoTuner] OCR cancelled: %1").arg(ocr::exceptionText(exc)));
        return 130;
    } catch (const std::exception &exc) {
        if (!inferenceStarted)
            runner.finalizePrepared(QStringLiteral("failed"), QString::fromUtf8(exc.what()));
        print(QStringLiteral("[AutoTuner] OCR failed: %1").arg(QString::fromUtf8(exc.what())));
        const QStringList logs = server->takeLogs();
        if (!logs.isEmpty()) {
            print(QStringLiteral("[AutoTuner] Last llama-server output:"));
            for (const QString &line : logs.mid(std::max<qsizetype>(0, logs.size() - 20))) {
                QString l = line;
                while (!l.isEmpty() && l.back().isSpace())
                    l.chop(1);
                print(QStringLiteral("  ") + l);
            }
        }
        return 1;
    }
}

// _pick_fork
std::optional<QString> pickFork(const QList<Fork> &forks, bool nonInteractive,
                                const std::optional<QString> &preferred = std::nullopt)
{
    if (forks.isEmpty())
        return std::nullopt;
    const int defaultIndex = defaultForkIndex(forks, preferred);
    const Fork def = forks[defaultIndex];
    if (forks.size() == 1 || nonInteractive) {
        print(QStringLiteral("[AutoTuner] Using default llama.cpp fork: %1").arg(def.first));
        return def.second;
    }
    print(QLatin1Char('\n') + bar());
    print(QStringLiteral("  LLAMA.CPP FORK SELECTION"));
    print(bar());
    print(QStringLiteral("  Found the following llama.cpp forks:\n"));
    for (int i = 0; i < forks.size(); ++i)
        print(QStringLiteral("  %1. %2 %3").arg(i + 1).arg(padRight(forks[i].first, 30), forks[i].second));
    print();
    print(QStringLiteral("  Enter a number to select, or press Enter for the default."));
    print(bar());
    QString raw;
    try {
        raw = input(QStringLiteral("Select fork [1-%1] (default %2): ").arg(forks.size()).arg(defaultIndex + 1)).trimmed();
    } catch (const EndOfInput &) {
        raw.clear();
    }
    if (raw.isEmpty()) {
        print(QStringLiteral("[AutoTuner] Using fork: %1").arg(def.first));
        return def.second;
    }
    if (isDigits(raw)) {
        const long long n = raw.toLongLong();
        if (n >= 1 && n <= forks.size()) {
            print(QStringLiteral("[AutoTuner] Using fork: %1").arg(forks[int(n - 1)].first));
            return forks[int(n - 1)].second;
        }
    }
    print(QString::fromUtf8("[AutoTuner] Invalid choice '%1' \u2014 using default: %2").arg(raw, def.first));
    return def.second;
}

// _resolve_models_paths: --models-path, then the enabled saved folders of the GUI, then
// AUTOTUNER_MODELS, then <app folder>/models or ./models. Returns the folders and their source.
std::pair<QStringList, QString> resolveModelsPaths(const std::optional<QString> &cliModelsPath)
{
    if (cliModelsPath && !cliModelsPath->isEmpty())
        return {{settings::pathStr(expandUser(*cliModelsPath))}, QStringLiteral("CLI --models-path")};

    QStringList saved;
    for (const settings::PathEnabled &entry : settings::getModelPaths())
        if (entry.second)
            saved << settings::pathStr(entry.first);
    if (saved.isEmpty())
        if (const auto single = settings::getModelsPath())
            saved << settings::pathStr(*single);
    const QString envRaw = qEnvironmentVariable("AUTOTUNER_MODELS").trimmed();
    if (!saved.isEmpty()) {
        QStringList existing;
        for (const QString &p : saved)
            if (QFileInfo::exists(p))
                existing << p;
        if (!existing.isEmpty())
            return {existing, QStringLiteral("saved settings")};
        // The saved folders are gone: an existing AUTOTUNER_MODELS wins over reporting them missing.
        if (!envRaw.isEmpty()) {
            const QString envPath = settings::pathStr(expandUser(envRaw));
            if (QFileInfo::exists(envPath))
                return {{envPath}, QStringLiteral("env AUTOTUNER_MODELS")};
        }
        return {saved, QStringLiteral("saved settings")};
    }
    if (!envRaw.isEmpty())
        return {{settings::pathStr(expandUser(envRaw))}, QStringLiteral("env AUTOTUNER_MODELS")};

    const QString appModels = settings::pathStr(settings::pyResolve(ResolverContext::native().scriptDir) + QStringLiteral("/models"));
    for (const QString &cand : {appModels, QStringLiteral("models")})
        if (QFileInfo::exists(cand))
            return {{cand}, QStringLiteral("default")};
    return {{QStringLiteral("models")}, QStringLiteral("default")};
}

// _scan_model_paths: scan every folder, a GGUF that is reachable twice is listed once.
QList<ModelEntry> scanModelPaths(const QStringList &paths)
{
    QList<ModelEntry> entries;
    QSet<QString> seen;
    for (const QString &folder : paths) {
        if (!QFileInfo::exists(folder))
            continue;
        for (const ModelEntry &entry : gguf::scanModels(folder)) {
            const QString key = settings::normcase(settings::pyResolve(entry.path));
            if (seen.contains(key))
                continue;
            seen.insert(key);
            entries << entry;
        }
    }
    return entries;
}

void setLlamaCppDir(const QString &path)
{
    qputenv("LLAMA_CPP_DIR", path.toLocal8Bit());
}

QList<std::pair<QString, long long>> gpuPriorities()
{
    QList<std::pair<QString, long long>> out;
    const Json j = settings::getGpuPriorities();
    if (j.is_object())
        for (auto it = j.begin(); it != j.end(); ++it)
            out.append({QString::fromStdString(it.key()), py::toInt(it.value()).value_or(1)});
    return out;
}

void printPreflight(const tuning::PreflightResult &r)
{
    if (!r.message.isEmpty())
        print(QStringLiteral("[AutoTuner] %1: %2").arg(r.allowed ? QStringLiteral("Warning") : QStringLiteral("Error"),
                                                        r.message));
}

int runMain(const QStringList &rawArgv)
{
    Args args = parseArgs(rawArgv);
    configureRenderer(args.plain, args.noColor);
    if (!args.llamaCppDir.isEmpty())
        setLlamaCppDir(args.llamaCppDir);
    g_debugMode = args.debug;
    g_debugCategories.clear();
    for (const QString &c : args.debugCategory)
        g_debugCategories.insert(c);

    const bool stdinTty = Console::instance().stdinIsTty() || qEnvironmentVariable("AUTOTUNER_TEST_STDIN_TTY") == "1";
    const bool nonInteractive =
        args.nonInteractive || !stdinTty || (args.model.has_value() && (args.dryRun || args.yes));
    if (nonInteractive && !(args.model && !args.model->isEmpty()) && !args.diagnose) {
        print(QStringLiteral("[AutoTuner] --non-interactive requires --model so selection cannot block."));
        return 2;
    }

    printBanner();
    if (g_debugMode || !g_debugCategories.isEmpty()) {
        QStringList cats = g_debugCategories.values();
        cats.sort();
        print(QStringLiteral("  Debug: %1").arg(g_debugMode ? QStringLiteral("all") : cats.join(QStringLiteral(", "))));
    }

    const bool userSpecifiedServer = serverWasExplicit(rawArgv) || qEnvironmentVariableIsSet("LLAMA_SERVER");
    QList<Fork> discoveredForks;
    std::optional<QString> selectedForkPath;
    if (!userSpecifiedServer && !args.diagnose) {
        discoveredForks = discoverLlamaForks(resolverContext());
        const std::optional<QString> preferredFork =
            !args.llamaCppDir.isEmpty() ? std::optional<QString>(settings::pathStr(expandUser(args.llamaCppDir)))
                                        : settings::getForkPath();
        selectedForkPath = pickFork(discoveredForks, nonInteractive, preferredFork);
        if (selectedForkPath) {
            setLlamaCppDir(*selectedForkPath);
            print(QString::fromUtf8("[AutoTuner] LLAMA_CPP_DIR \u2192 %1\n").arg(*selectedForkPath));
        } else {
            print(QString::fromUtf8("[AutoTuner] No llama.cpp forks found on disk \u2014 set LLAMA_CPP_DIR or pass "
                                    "--server.\n"));
        }
    }
    const std::optional<QString> defaultForkPath = selectedForkPath;

    SystemInfo system = detectSystem(resolveServerBinary(args.server, resolverContext()));
    print(hardware::formatSystem(system));

    const auto [modelsPaths, modelsSource] = resolveModelsPaths(args.modelsPath);
    QStringList existingModelPaths;
    for (const QString &p : modelsPaths)
        if (QFileInfo::exists(p))
            existingModelPaths << p;
    if (existingModelPaths.isEmpty()) {
        print(QStringLiteral("\n[AutoTuner] Models folder not found (%1): %2")
                  .arg(modelsSource, modelsPaths.join(QStringLiteral(", "))));
        print(QStringLiteral("  Pass --models-path /path/to/models, set AUTOTUNER_MODELS, or configure your model "
                             "folders in AutoTuner settings."));
        return 2;
    }
    if (existingModelPaths.size() == 1) {
        print(QStringLiteral("\n[AutoTuner] Scanning models in: %1 (%2)").arg(existingModelPaths.first(), modelsSource));
    } else {
        print(QStringLiteral("\n[AutoTuner] Scanning %1 model folders (%2):")
                  .arg(existingModelPaths.size())
                  .arg(modelsSource));
        for (const QString &mp : existingModelPaths)
            print(QStringLiteral("  - %1").arg(mp));
    }
    const QList<ModelEntry> entries = scanModelPaths(existingModelPaths);
    if (entries.isEmpty()) {
        print(QStringLiteral("[AutoTuner] No *.gguf models found."));
        return 2;
    }
    const auto loaded = profiles::loadProfiles(args.settingsPath);
    for (const QString &w : loaded.warnings)
        Console::instance().write(w + QLatin1Char('\n'));
    const QList<ModelProfile> &profileList = loaded.profiles;
    print(QStringLiteral("[AutoTuner] Loaded %1 profile(s) from %2").arg(profileList.size()).arg(args.settingsPath));

    if (args.diagnose) {
        const QList<ModelEntry> matches = diagnostics::findModelBySubstring(entries, *args.diagnose);
        if (matches.isEmpty()) {
            print(QStringLiteral("\n[AutoTuner] --diagnose: no model matches '%1'. Scanned %2 file(s).")
                      .arg(*args.diagnose)
                      .arg(entries.size()));
            return 2;
        }
        print(QStringLiteral("\n[AutoTuner] --diagnose: reporting on %1 model(s) (of %2 scanned).\n")
                  .arg(matches.size())
                  .arg(entries.size()));
        for (const ModelEntry &m : matches) {
            print(diagnostics::formatDiagnosticReport(m));
            print();
        }
        return 0;
    }

    bool firstIteration = true;
    int lastExitCode = 0;
    for (;;) {
        if (!firstIteration) {
            print();
            system = detectSystem(resolveServerBinary(args.server, resolverContext()));
            print(hardware::formatSystem(system));
            args.model.reset();
            args.ctx.reset();
        }
        const QList<ModelEntry> flat = printMenu(gguf::groupEntries(entries));
        std::optional<ModelEntry> picked;
        QStringList pickedFlags;
        try {
            std::tie(picked, pickedFlags) = pickModel(flat, args.model);
        } catch (const Interrupted &) {
            print(QStringLiteral("\n[AutoTuner] Aborted by user."));
            return 0;
        }
        if (!picked) {
            print(QString::fromUtf8("[AutoTuner] No model selected \u2014 exiting."));
            if (firstIteration && args.model)
                return 2;
            return firstIteration ? lastExitCode : 0;
        }
        const QSet<QString> selectionFlags(pickedFlags.begin(), pickedFlags.end());
        const bool useNovision = args.novision || selectionFlags.contains(QStringLiteral("novision"));
        const bool useNodraft = args.nodraft || selectionFlags.contains(QStringLiteral("nodraft"));
        const bool useNothinking = args.nothinking || selectionFlags.contains(QStringLiteral("nothinking"));
        const bool useNgramFlag = args.ngram || selectionFlags.contains(QStringLiteral("ngram"));
        const bool disableNgramFlag = args.noNgram || selectionFlags.contains(QStringLiteral("no-ngram"))
                                      || selectionFlags.contains(QStringLiteral("nongram"));
        ModelEntry model = *picked;
        // Engram / per-layer embeddings: the choice saved in the GUI replaces the
        // automatic pairing. A missing file stops at buildCommand.
        if (const auto savedPle = settings::getEngramSelection(model.name)) {
            const gguf::EngramScan pleScan =
                gguf::scanEngramFiles(model.path, model.metadata, gguf::engramExtraFiles(model));
            const auto outcome = gguf::applyEngramChoice(model, pleScan, true, savedPle->none, savedPle->relativePath,
                                                         savedPle->absolutePath, savedPle->sizeBytes);
            if (outcome == gguf::EngramOutcome::Selected)
                print(QStringLiteral("[AutoTuner] Engram: %1 (--ple)").arg(fileNameOf(*model.launchPle())));
            else if (outcome == gguf::EngramOutcome::Missing)
                print(QStringLiteral("[AutoTuner] Engram: saved file %1 is missing or no longer usable")
                          .arg(fileNameOf(*model.ple)));
        }
        // LoRA adapters configured in the GUI. Nothing here can call
        // /lora-adapters after the start, so scales go on the command line.
        gguf::applyLoraSelection(model, settings::getLoraSelection(model.name));
        if (const QStringList missing = gguf::missingLoraFiles(model); !missing.isEmpty()) {
            print(QStringLiteral("[AutoTuner] Error: selected LoRA adapter no longer exists on disk: %1")
                      .arg(missing.join(QStringLiteral(", "))));
            return 2;
        }
        if (!model.loraInitWithoutApply
            && !tuning::resolveLoraLaunchPlan(model.loraAdapters, false, false).startupScales.empty())
            print(QStringLiteral("[AutoTuner] LoRA: llama-server cannot take these scales on the command line (path with "
                                 "':'); the adapters start at 0.0. Set the scales with POST /lora-adapters or start the "
                                 "model in the desktop app."));
        if (useNovision && model.mmproj) {
            print(QStringLiteral("[AutoTuner] Vision disabled per --novision (ignoring %1)").arg(fileNameOf(*model.mmproj)));
            model.mmproj.reset();
        }
        if (defaultForkPath) {
            selectedForkPath = defaultForkPath;
            setLlamaCppDir(*selectedForkPath);
        }
        const ModelProfile profile = profiles::matchProfile(model.name, profileList, model.architecture());

        if (!userSpecifiedServer && selectedForkPath) {
            if (const auto requiredFork = requiredForkName(profile)) {
                const QString selectedName = QFileInfo(*selectedForkPath).fileName().toLower();
                const QString reqLower = requiredFork->toLower();
                if (forkFamily(selectedName) != forkFamily(reqLower)) {
                    print(QString::fromUtf8("\n[AutoTuner] \u26A0  Profile '%1' requires: %2")
                              .arg(profile.displayName, *requiredFork));
                    print(QStringLiteral("             You selected:  %1").arg(QFileInfo(*selectedForkPath).fileName()));
                    QList<Fork> matching;
                    for (const Fork &f : discoveredForks)
                        if (forkFamily(f.first) == forkFamily(reqLower))
                            matching << f;
                    const auto selectedBackend = forkBackend(selectedName);
                    std::stable_sort(matching.begin(), matching.end(), [&](const Fork &x, const Fork &y) {
                        return forkNewestFirstKey(x.first, selectedBackend) < forkNewestFirstKey(y.first, selectedBackend);
                    });
                    if (!matching.isEmpty()) {
                        const bool doSwitch =
                            nonInteractive || confirm(QStringLiteral("Switch to %1 for this model?").arg(*requiredFork), true);
                        if (doSwitch) {
                            selectedForkPath = matching.first().second;
                            setLlamaCppDir(*selectedForkPath);
                            print(QStringLiteral("[AutoTuner] Switched to: %1").arg(QFileInfo(*selectedForkPath).fileName()));
                        } else {
                            print(QString::fromUtf8("[AutoTuner] Keeping %1 \u2014 the model may not load correctly.")
                                      .arg(QFileInfo(*selectedForkPath).fileName()));
                        }
                    } else {
                        print(QString::fromUtf8("[AutoTuner] \u26A0  %1 not found on this system.").arg(*requiredFork));
                        print(QString::fromUtf8("             Continuing with current fork \u2014 the model may not load "
                                                "correctly."));
                    }
                }
            }
        }

        std::optional<ModelEntry> draftModel;
        if (profile.draftMax > 0 && !useNodraft && model.draft) {
            const QFileInfo fi(*model.draft);
            if (fi.exists()) {
                ModelEntry d;
                d.path = *model.draft;
                d.name = pathStem(fi.fileName());
                d.group = model.group;
                d.sizeBytes = fi.size();
                d.metadata = gguf::MetadataCache::instance().read(*model.draft);
                d.partPaths = {*model.draft};
                draftModel = d;
                print(QStringLiteral("[AutoTuner] Found draft model: %1").arg(d.name));
            } else {
                print(QStringLiteral("[AutoTuner] Draft sibling unreadable ([Errno 2] No such file or directory: %1); "
                                     "skipping.")
                          .arg(pyStrRepr(*model.draft)));
            }
        }

        Features features = askInteractiveFeatures(
            model, draftModel, useNgramFlag, disableNgramFlag, nonInteractive,
            (draftModel.has_value() || model.hasEmbeddedMtp()) && !useNodraft,
            model.supportsThinking() && !useNothinking, profile.autoDraft);
        if (!features.useDraft)
            features.effectiveDraft.reset();
        if (useNothinking)
            features.useThinking = false;
        const ModelEntry *effectiveDraft = features.effectiveDraft ? &*features.effectiveDraft : nullptr;

        std::optional<ocr::OcrJobOptions> ocrOptions;
        try {
            ocrOptions = ocrOptionsForSelection(model, args, features.useVision, nonInteractive);
        } catch (const ocr::OcrWorkflowError &exc) {
            print(QStringLiteral("[AutoTuner] OCR setup failed: %1").arg(ocr::exceptionText(exc)));
            return 2;
        }

        const ResolverContext ctx = resolverContext();
        auto resolveSpecializedBinary = [&]() -> QString {
            if (profile.serverBinary && !profile.serverBinary->isEmpty())
                return *profile.serverBinary;
            if (tuning::gemmaDraftNeedsIkFork(model.name, features.useDraft, resolveServerBinary(args.server, ctx))) {
                print(QStringLiteral("[AutoTuner] Selected build advertises no --spec-type (pre-b9190) \u2014 Gemma-4 "
                                     "drafter falls back to ik_llama.cpp."));
                return QStringLiteral("ik_llama.cpp/llama-server");
            }
            return args.server;
        };

        const QString arch = model.metadata.contains("general.architecture")
                                 ? QString::fromStdString(py::strOrEmpty(model.metadata["general.architecture"]))
                                 : QString();
        const bool tuningIsDiffusion = (model.isDiffusion() || profile.runner == QLatin1String("llama-diffusion-cli"))
                                       && profile.runner != QLatin1String("llama-diffusion-gemma-server");
        QString tuningBinary;
        if (tuningIsDiffusion) {
            const QString request = profile.serverBinary && !profile.serverBinary->isEmpty()
                                        ? *profile.serverBinary
                                        : QStringLiteral("llama-diffusion-cli");
            tuningBinary = resolveDiffusionBinary(request, arch, ctx);
        } else if (profile.runner == QLatin1String("llama-diffusion-gemma-server")) {
            tuningBinary = resolveDiffusionBinary(QStringLiteral("llama-diffusion-gemma-server"), arch, ctx);
        } else {
            tuningBinary = resolveServerBinary(resolveSpecializedBinary(), ctx);
            if (!userSpecifiedServer) {
                // The selected build cannot run this model (fork-only quantisation, open-PR
                // architecture, build floor): use a compatible sibling build for this launch.
                const auto compatibleModel = findCompatibleModelServer(model, &profile, tuningBinary, ctx);
                if (compatibleModel && settings::normcase(*compatibleModel) != settings::normcase(tuningBinary)) {
                    print(QStringLiteral("[AutoTuner] Model runtime: selected build is incompatible; using %1 for this "
                                         "launch.")
                              .arg(*compatibleModel));
                    tuningBinary = *compatibleModel;
                }
            }
        }

        const auto compatible = findCompatibleDraftServer(effectiveDraft, tuningBinary, ctx);
        if (compatible && settings::normcase(*compatible) != settings::normcase(tuningBinary)) {
            print(QStringLiteral("[AutoTuner] DFlash2 runtime: selected stock build is incompatible; using %1 for this "
                                 "launch.")
                      .arg(*compatible));
            tuningBinary = *compatible;
        }

        const auto draftCheck = tuning::checkDraftModelBuild(effectiveDraft, tuningBinary, &model);
        printPreflight(draftCheck);
        if (!draftCheck.allowed)
            return 2;
        const auto modelCheck = tuning::checkModelBuild(model, tuningBinary);
        printPreflight(modelCheck);
        if (!modelCheck.allowed)
            return 2;

        system = detectSystem(tuningBinary);
        // Performance target: command line, then the target saved per model in the GUI, then the
        // YAML profile, then "balanced".
        QString targetChoice = args.performanceTarget.value_or(QString());
        if (targetChoice.isEmpty())
            targetChoice = settings::getModelPerformanceTarget(model.path).value_or(QString());
        const tuning::PerformanceTarget perfTarget =
            tuning::resolvePerformanceTarget(targetChoice, profile.performanceTarget);

        tuning::ComputeArgs ca;
        ca.model = model;
        ca.system = system;
        ca.profile = profile;
        ca.draftModel = features.effectiveDraft;
        ca.userCtx = args.ctx;
        ca.forceMlock = args.forceMlock;
        ca.perfTarget = perfTarget;
        ca.noMmprojOffload = args.noMmprojOffload && model.mmproj.has_value();
        ca.promptCacheRamMib = effectivePromptCacheMib(args);
        ca.mode = effectiveMode(args);
        ca.gpuPriorities = gpuPriorities();
        const auto forcedGpu = settings::getForcedGpu();
        ca.forceGpu = args.gpu && !args.gpu->isEmpty() ? *args.gpu : forcedGpu.value_or(QString());
        ca.forceExpertUsedCount = args.expertUsedCount;
        ca.forceIndexerTopK = args.indexerTopK;
        ca.forceYarnAttnFactor = args.yarnAttnFactor;
        if (args.parallel)
            ca.forceNParallel = args.parallel;
        ca.moeRuntime = tuning::probeMoeStreamingRuntime(tuningBinary, model, system);
        ca.runtimeBuild = tuning::recurrentReplayRuntimeBuild(tuningBinary, model);
        TunedConfig cfg;
        try {
            cfg = tuning::computeConfig(ca);
        } catch (const tuning::PlacementMemoryError &exc) {
            print(QStringLiteral("[AutoTuner] Error: %1").arg(QString::fromStdString(exc.what())));
            return 2;
        }

        print(QStringLiteral("\n  [mlock] decision: model=%1").arg(model.name));
        print(QStringLiteral("         full_offload=%1  vram=%2GB  ram=%3GB  mapped=%4GB  mapped_active=%5GB  "
                             "runtime_ram=%6GB")
                  .arg(pyBool(cfg.fullOffload), f1(cfg.estimatedModelVramGb), f1(cfg.estimatedModelRamGb),
                       f1(cfg.mappedModelRamGb), f1(cfg.mappedModelResidentGb), f1(cfg.runtimeRamOverheadGb)));
        print(QStringLiteral("         sys: total_vram=%1GB  free_vram=%2GB  total_ram=%3GB  free_ram=%4GB")
                  .arg(f1(system.totalVramGb()), f1(system.freeVramGb()), f1(system.totalRamGb), f1(system.freeRamGb)));
        print(QStringLiteral("         force_mlock=%1  -> mlock=%2  no_mmap=%3")
                  .arg(pyBool(args.forceMlock), pyBool(cfg.mlock), pyBool(cfg.noMmap)));

        renderer().section(QStringLiteral("Session"));
        const QString selectedMode = effectiveMode(args);
        const QString gpuChoice = args.gpu && !args.gpu->isEmpty()
                                      ? *args.gpu
                                      : (forcedGpu && !forcedGpu->isEmpty() ? *forcedGpu : QStringLiteral("Auto"));
        print(QStringLiteral("  Mode: %1  |  Target: %2  |  GPU: %3  |  Prompt cache: %4 GB")
                  .arg(selectedMode, perfTarget.name, gpuChoice, f1(cfg.promptCacheRamGb)));
        printConfig(model, profile, cfg, system);

        const bool isDiffusionRun = tuningIsDiffusion;
        QStringList extra = args.passthrough;
        const QString reasoningChoice = args.reasoning.value_or(QString()).trimmed().toLower();
        if (reasoningChoice == QLatin1String("off"))
            extra << QStringLiteral("--reasoning") << QStringLiteral("off");
        else if (!reasoningChoice.isEmpty() && reasoningChoice != QLatin1String("auto"))
            extra << QStringLiteral("--chat-template-kwargs")
                  << QStringLiteral("{\"reasoning_effort\":\"%1\"}").arg(reasoningChoice);
        if (args.reasoningBudget && *args.reasoningBudget >= 0)
            extra << QStringLiteral("--reasoning-budget") << QString::number(*args.reasoningBudget);
        if (args.reasoningBudgetMin && *args.reasoningBudgetMin >= 0) {
            if (llama::detectOverrideCapabilities(tuningBinary).reasoningBudgetMin)
                extra << QStringLiteral("--reasoning-budget-min") << QString::number(*args.reasoningBudgetMin);
            else
                print(QStringLiteral("[AutoTuner] Warning: --reasoning-budget-min is not supported by the selected "
                                     "llama-server binary; skipped."));
        }
        if (args.reasoningBudgetMessage && !args.reasoningBudgetMessage->trimmed().isEmpty())
            extra << QStringLiteral("--reasoning-budget-message") << *args.reasoningBudgetMessage;
        if (ocrOptions) {
            // Deterministic model id for the OCR requests (GUI and TUI alike).
            extra.prepend(model.name);
            extra.prepend(QStringLiteral("-a"));
        }
        QStringList cmd;
        if (isDiffusionRun) {
            const QString request = profile.serverBinary && !profile.serverBinary->isEmpty()
                                        ? *profile.serverBinary
                                        : QStringLiteral("llama-diffusion-cli");
            const QString diffusionBin = resolveDiffusionBinary(request, arch, ctx);
            if (isRunnableBinary(diffusionBin, ctx.windows)) {
                print(QStringLiteral("[AutoTuner] Found diffusion binary: %1").arg(diffusionBin));
            } else if (!whichExists(diffusionBin)) {
                print(QStringLiteral("[AutoTuner] Warning: diffusion binary '%1' not found.").arg(diffusionBin));
                print(QStringLiteral("  Diffusion models need llama-diffusion-cli (build it from your diffusion-capable "
                                     "llama.cpp/fork checkout)."));
                print(QStringLiteral("  Point the profile's server_binary at it, e.g. server_binary: "
                                     "\"d_b96xxx/llama-diffusion-cli\"."));
            }
            cmd = tuning::buildDiffusionCommand(model, cfg, profile, diffusionBin, args.prompt.value_or(QString()), extra);
        } else if (profile.runner == QLatin1String("llama-diffusion-gemma-server")) {
            const QString gemmaServer = resolveDiffusionBinary(QStringLiteral("llama-diffusion-gemma-server"), arch, ctx);
            if (isRunnableBinary(gemmaServer, ctx.windows)) {
                print(QStringLiteral("[AutoTuner] Found diffusion-gemma-server: %1").arg(gemmaServer));
            } else if (!whichExists(gemmaServer)) {
                print(QStringLiteral("[AutoTuner] Warning: llama-diffusion-gemma-server '%1' not found.").arg(gemmaServer));
                print(QStringLiteral("  Build a DiffusionGemma-capable fork (PR #24427) and select it via LLAMA_CPP_DIR."));
            }
            cmd = tuning::buildDiffusionServerCommand(model, cfg, profile, gemmaServer, args.host, int(args.port), QString(),
                                                      extra, !args.noMetrics, args.slotsApi);
        } else {
            const QString rawServer =
                profile.serverBinary && !profile.serverBinary->isEmpty() ? *profile.serverBinary : args.server;
            const QString server = tuningBinary;
            if (server != rawServer) {
                print(QStringLiteral("[AutoTuner] Found server binary: %1").arg(server));
            } else if (!isRunnableBinary(server, ctx.windows) && !whichExists(server)) {
                print(QStringLiteral("[AutoTuner] Warning: server binary '%1' not found or not executable on this OS.")
                          .arg(server));
                print(QStringLiteral("  Pass --server /path/to/llama-server, set LLAMA_SERVER, or"));
                print(QStringLiteral("  set LLAMA_CPP_DIR to your llama.cpp checkout."));
            }
            tuning::BuildCommandOptions bo;
            bo.draftModel = features.effectiveDraft;
            bo.serverBinary = server;
            bo.host = args.host;
            bo.port = int(args.port);
            bo.extraArgs = extra;
            bo.useThinking = features.useThinking;
            bo.enableSpeculative = features.useDraft;
            bo.enableNgram = features.useNgram;
            bo.enablePromptCache = !args.noPromptCache;
            bo.enableMetrics = !args.noMetrics;
            bo.enableSlotsApi = args.slotsApi;
            bo.preferPostStartLoraScales = false;
            {
                const auto help = llama::probeHelpText(server);
                const auto kvCaps = help ? llama::parseKvCacheCapabilities(*help) : llama::KvCacheCapabilities{};
                for (const QString &note : tuning::resolveKvCacheTypesForLaunch(cfg, kvCaps, system.runtimeBackends()))
                    print(QStringLiteral("[AutoTuner] KV cache: %1").arg(note));
                if (cfg.isMoe && help) {
                    tuning::TunedConfig planned = cfg;
                    QStringList lines = tuning::consolidateExpertsForDeviceCache(planned, system, model, server);
                    lines << tuning::resolveMoeCacheForLaunch(planned, system, model.path, server);
                    if (planned.moeDeviceCacheMib > 0 || planned.moeCacheMode != QLatin1String("auto")
                        || planned.nCpuMoe != cfg.nCpuMoe) {
                        for (const QString &line : lines)
                            print(line);
                        cfg = planned;
                    }
                }
            }
            try {
                cmd = tuning::buildCommand(model, cfg, profile, bo);
            } catch (const std::invalid_argument &exc) {
                print(QStringLiteral("[AutoTuner] Incompatible memory-plan settings: %1")
                          .arg(QString::fromStdString(exc.what())));
                return 2;
            }
        }

        // OCR performs this check in its job-owned path (with the preset minimum).
        if (!ocrOptions) {
            const auto buildCheck = tuning::checkProfileBuild(profile, cmd.first());
            printPreflight(buildCheck);
            if (!buildCheck.allowed)
                return 2;
        }

        const auto [prepared, removedArgs] = tuning::prepareCommandForBinary(cmd);
        cmd = prepared;
        if (!removedArgs.isEmpty())
            print(QStringLiteral("[AutoTuner] Compatibility adjustments for the selected llama.cpp binary: ")
                  + removedArgs.join(QStringLiteral("; ")));

        if (args.dryRun) {
            if (ocrOptions) {
                print(QString::fromUtf8("[AutoTuner] --dry-run — not starting the OCR server/job."));
                print(QStringLiteral("Server command:"));
                print(QStringLiteral("  ") + cmd.join(QLatin1Char(' ')));
                print(QStringLiteral("OCR inputs:"));
                for (const QString &input : ocrOptions->inputs)
                    print(QStringLiteral("  - %1").arg(input));
                print(QStringLiteral("OCR output: %1").arg(ocrOptions->outputDir));
                print(QStringLiteral("OCR prompt: %1").arg(ocrOptions->prompt));
            } else if (isDiffusionRun) {
                print(QString::fromUtf8("[AutoTuner] --dry-run \u2014 not starting diffusion generation."));
                print(QStringLiteral("Command:"));
                print(QStringLiteral("  ") + cmd.join(QLatin1Char(' ')));
            } else {
                print(QString::fromUtf8("[AutoTuner] --dry-run \u2014 not starting the server."));
                print(QStringLiteral("Command:"));
                print(QStringLiteral("  ") + cmd.join(QLatin1Char(' ')));
                printClientSettings(args.host, args.port, cfg.ctx, model);
            }
            return 0;
        }

        bool launchNow = false;
        try {
            const QString label = ocrOptions       ? QStringLiteral("Run OCR document job now?")
                                  : isDiffusionRun ? QStringLiteral("Run diffusion generation now?")
                                                   : QStringLiteral("Launch llama-server now?");
            launchNow = nonInteractive || args.yes || confirm(label);
        } catch (const Interrupted &) {
            print(QStringLiteral("\n[AutoTuner] Aborted by user."));
            return 0;
        }
        if (!launchNow) {
            print(QString::fromUtf8("[AutoTuner] Launch skipped \u2014 back to the model menu."));
            firstIteration = false;
            continue;
        }

        if (ocrOptions) {
            print(QStringLiteral("\n[AutoTuner] Starting the OCR model and processing documents page-by-page. Ctrl+C "
                                 "cancels and releases the server.\n"));
            return runOcrTerminalJob(cmd, cfg, model, profile, args, *ocrOptions);
        }

        if (isDiffusionRun) {
            print(QStringLiteral("\n[AutoTuner] Running llama-diffusion-cli (single-shot). Output prints below; the "
                                 "process exits when done.\n"));
            if (!args.prompt || args.prompt->isEmpty())
                print(QStringLiteral("[AutoTuner] Note: no --prompt given. llama-diffusion-cli needs a prompt; pass "
                                     "--prompt \"...\" or add -p via passthrough.\n"));
        } else {
            printClientSettings(args.host, args.port, cfg.ctx, model);
            print(QStringLiteral("\n[AutoTuner] Web UI will be available at http://%1:%2\n").arg(args.host).arg(args.port));
        }

        // Launch (terminal or GUI). The log viewer is built around a
        // long-running server; a diffusion run is single-shot CLI output, so
        // it always uses the terminal path even under --gui.
        if (args.gui && !isDiffusionRun) {
            if (!logViewerRunner()) {
                print(QStringLiteral("[AutoTuner] --gui requires Qt Widgets and a desktop session: %1").arg(logViewerUnavailableReason()));
                print(QStringLiteral("[AutoTuner] Falling back to terminal mode."));
                lastExitCode = launch(cmd, cfg.envOverrides);
            } else {
                llama::ServerProcess srv(cmd);
                QMap<QString, QString> env;
                for (const auto &[k, v] : cfg.envOverrides)
                    env.insert(k, v);
                srv.setEnvironmentOverrides(env);
                if (!srv.start()) {
                    printErr(QStringLiteral("[AutoTuner] ERROR: server binary '%1' could not be started: %2")
                                 .arg(cmd.value(0), srv.startErrorDetail()));
                    lastExitCode = 126;
                    continue;
                }
                return logViewerRunner()(srv);
            }
        } else {
            if (args.gui && isDiffusionRun)
                print(QStringLiteral("[AutoTuner] --gui ignored for diffusion (single-shot CLI); running in terminal mode."));
            lastExitCode = launch(cmd, cfg.envOverrides);
        }

        if (nonInteractive)
            return lastExitCode;
        print();
        bool keepGoing = false;
        try {
            keepGoing = confirm(QStringLiteral("Server stopped. Pick another model?"), true);
        } catch (const Interrupted &) {
            print(QStringLiteral("\n[AutoTuner] Goodbye."));
            return 0;
        }
        if (!keepGoing) {
            print(QStringLiteral("[AutoTuner] Goodbye."));
            return 0;
        }
        firstIteration = false;
    }
}

} // namespace

namespace {
LogViewerRunner &runnerSlot()
{
    static LogViewerRunner runner;
    return runner;
}
QString &reasonSlot()
{
    static QString reason = QStringLiteral("this build has no Qt Widgets log viewer");
    return reason;
}
} // namespace

void setLogViewerRunner(LogViewerRunner runner, const QString &unavailableReason)
{
    runnerSlot() = std::move(runner);
    if (!unavailableReason.isEmpty())
        reasonSlot() = unavailableReason;
}

const LogViewerRunner &logViewerRunner()
{
    return runnerSlot();
}

QString logViewerUnavailableReason()
{
    return reasonSlot();
}

bool guiRequested(const QStringList &argv)
{
    // argparse accepts unique prefixes of long options ("--gu").
    for (const QString &arg : argv) {
        if (arg == QLatin1String("--"))
            break;
        const QString name = arg.section(QLatin1Char('='), 0, 0);
        if (name.size() >= 4 && QStringLiteral("--gui").startsWith(name))
            return true;
    }
    return false;
}

int runAutoTuner(const QStringList &argv)
{
    // Ctrl+C at a prompt must surface as KeyboardInterrupt ("Aborted by
    // user."), not as the console's default hard termination.
    Console::instance().installInterruptHandler();
    try {
        return runMain(argv);
    } catch (const ArgExit &exit) {
        if (!exit.stdoutText.isEmpty())
            Console::instance().write(exit.stdoutText);
        if (!exit.stderrText.isEmpty())
            Console::instance().writeErr(exit.stderrText);
        Console::instance().flush();
        return exit.status;
    } catch (const Interrupted &) {
        Console::instance().writeErr(QStringLiteral("\nKeyboardInterrupt\n"));
        return 130;
    }
}

} // namespace autotuner::launcher
