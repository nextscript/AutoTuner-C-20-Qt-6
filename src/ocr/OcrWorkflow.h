#pragma once
// Port of ocr_workflow.py (everything except the model presets, which live in
// ocr/OcrModels): input discovery, page ranges, LibreOffice conversion, PDF
// rendering (Qt PDF instead of PyMuPDF), image normalization (QImage instead
// of Pillow), page requests to llama-server's /v1/chat/completions, the job
// directory layout and manifest.json. UI-independent, shared by autotuner-cli
// and AutoTuner.exe.
//
// Python exception classes map to C++ types: OcrWorkflowError / OcrCancelled
// below, ValueError -> std::invalid_argument, OSError -> std::runtime_error.

#include <QString>
#include <QStringList>

#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

class QProcess;

namespace autotuner::ocr {

extern const QStringList kImageExtensions;  // sorted
extern const QStringList kPdfExtensions;
extern const QStringList kOfficeExtensions; // sorted
bool isSupportedExtension(const QString &suffixLower);
constexpr long long kMaxImagePixels = 100'000'000;
constexpr long long kMaxRequestImageBytes = 64LL * 1024 * 1024;
constexpr int kManifestVersion = 1;

struct OcrWorkflowError : std::runtime_error {
    explicit OcrWorkflowError(const QString &message) : std::runtime_error(message.toStdString()) {}
};
struct OcrCancelled : OcrWorkflowError {
    explicit OcrCancelled(const QString &message) : OcrWorkflowError(message) {}
};

// str(exc) of any exception raised by this module.
QString exceptionText(const std::exception &exc);

struct OcrJobOptions {
    QStringList inputs;
    QString outputDir;
    QString prompt;
    long long maxTokens = 4096;
    long long dpi = 220;
    QString pageRange;
    QString outputFormat = QStringLiteral("markdown"); // markdown | text
    bool keepRendered = false;
    bool stripGrounding = false;
    bool continueOnError = true;
    long long requestTimeoutSeconds = 1200;
    bool stopServerWhenDone = true;

    OcrJobOptions normalized() const;
};

struct OcrPageResult {
    QString source;
    int page = 0;
    QString outputFile;
    long long characters = 0;
    double elapsedSeconds = 0.0;
    QString error;
};

struct OcrJobResult {
    QString jobDir;
    QString combinedOutput;
    QString manifestPath;
    int totalPages = 0;
    int completedPages = 0;
    int failedPages = 0;
    bool cancelled = false;
    std::vector<OcrPageResult> pageResults;
};

using ProgressCallback = std::function<void(const QString &stage, int current, int total, const QString &message)>;

// parse_page_range("1-3,5", n) -> sorted zero-based indices; throws
// std::invalid_argument with Python's ValueError text.
std::vector<int> parsePageRange(const QString &spec, int pageCount);
// discover_input_files(): expand folders (os.walk order), keep supported
// suffixes, resolve and de-duplicate.
QStringList discoverInputFiles(const QStringList &inputs, const std::atomic<bool> *cancel = nullptr);
QString safeStem(const QString &path);                       // _safe_stem
QStringList redactCommand(const QStringList &command);       // _redact_command
QString stripGroundingMarkup(const QString &text);           // strip_grounding_markup
std::optional<QString> findLibreOffice();                    // find_libreoffice
QString clientBaseUrl(const QString &host, int port);        // client_base_url
bool tcpPortInUse(const QString &host, int port, double timeoutSeconds = 0.25);
std::optional<QStringList> serverModelIds(const QString &baseUrl, double timeoutSeconds = 2.0);
// wait_for_server(): throws OcrCancelled / OcrWorkflowError.
void waitForServer(const QString &baseUrl, double timeoutSeconds, const std::atomic<bool> *cancel,
                   const ProgressCallback &progress, const std::function<bool()> &processIsRunning,
                   const QString &expectedModelAlias);

// Python str.splitlines() (all Unicode line boundaries).
QStringList pySplitlines(const QString &text);

class OcrJobRunner {
public:
    OcrJobRunner(QString baseUrl, QString modelAlias, const OcrJobOptions &options, QString modelName = QString(),
                 std::optional<int> llamaBuild = std::nullopt, const QStringList &serverCommand = {},
                 ProgressCallback progress = {});
    ~OcrJobRunner();
    OcrJobRunner(const OcrJobRunner &) = delete;
    OcrJobRunner &operator=(const OcrJobRunner &) = delete;

    void configureServer(const QString &baseUrl, const QString &modelAlias, const std::optional<QString> &modelName,
                         std::optional<int> llamaBuild, const std::optional<QStringList> &serverCommand);
    void setProgress(ProgressCallback progress) { m_progress = std::move(progress); }
    // Thread-safe; never blocks on the worker (HTTP aborts within ~50 ms,
    // LibreOffice is terminated on a detached helper).
    void cancel();
    bool cancelRequested() const { return m_cancel.load(); }
    const OcrJobOptions &options() const { return m_options; }

    // prepare(): convert Office inputs and enumerate pages before the model
    // loads. Returns (job directory, page count); idempotent.
    std::pair<QString, int> prepare();
    void finalizePrepared(const QString &status, const QString &error);
    // run(): throws OcrWorkflowError when the job failed as a whole.
    OcrJobResult run();

private:
    struct Source {
        QString original;
        QString media;
        QString kind; // image | pdf
        std::vector<int> pages;
    };

    void checkCancelled() const;
    void emitProgress(const QString &stage, int current, int total, const QString &message) const;
    QString newJobDir() const;
    QString convertOffice(const QString &source, const QString &convertedDir);
    int imageFrameCount(const QString &path) const;
    int pdfPageCount(const QString &path) const;
    std::vector<Source> prepareSources(const QString &jobDir);
    void renderPdfPage(const QString &pdf, int pageIndex, const QString &target) const;
    void normalizeImage(const QString &source, const QString &target, int frameIndex) const;
    QString requestPage(const QString &image) const;
    QString sourceSha256(const QString &path);
    void assertSourceUnchanged(const QString &path);
    void writeManifest(const QString &path, const QString &status, const std::vector<Source> &sources,
                       const std::vector<OcrPageResult> &pages, const QString &error = QString());
    void writeFallbackManifest(const QString &path, const QString &status, const QString &error) const;

    QString m_baseUrl;
    QString m_modelAlias;
    QString m_modelName;
    std::optional<int> m_llamaBuild;
    QStringList m_serverCommand;
    OcrJobOptions m_options;
    ProgressCallback m_progress;
    std::atomic<bool> m_cancel{false};
    std::mutex m_stateLock;
    qint64 m_activeProcessPid = 0;
    struct Hash {
        QString sha256;
        qint64 size = 0;
        long long mtimeNs = 0;
    };
    std::vector<std::pair<QString, Hash>> m_sourceHashes; // normcase(path) -> hash
    std::optional<QString> m_preparedJobDir;
    std::optional<std::vector<Source>> m_preparedSources;
};

} // namespace autotuner::ocr
