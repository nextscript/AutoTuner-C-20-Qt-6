// Port of ocr_workflow.py. Function names follow the Python module.

#include "ocr/OcrWorkflow.h"

#include "core/AppPaths.h"
#include "core/PyCompat.h"
#include "gguf/MetadataCache.h" // statSignature (st_size, st_mtime_ns)
#include "settings/AppSettings.h"
#include "tuning/Benchmark.h" // httpRequest, tcpConnectable

#include <QBuffer>
#include <QCryptographicHash>
#include <QDateTime>
#include <QDir>
#include <QDirIterator>
#include <QElapsedTimer>
#include <QFile>
#include <QFileInfo>
#include <QImage>
#include <QImageReader>
#include <QPainter>
#include <QPdfDocument>
#include <QPdfDocumentRenderOptions>
#include <QProcess>
#include <QRegularExpression>
#include <QSet>
#include <QStandardPaths>
#include <QTemporaryDir>
#include <QThread>
#include <QUrl>
#include <QUuid>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <thread>

#ifndef Q_OS_WIN
#  include <csignal>
#  include <sys/types.h>
#  include <unistd.h>
#endif

namespace autotuner::ocr {

using py::q;

const QStringList kImageExtensions = {QStringLiteral(".bmp"),  QStringLiteral(".gif"), QStringLiteral(".jpeg"),
                                      QStringLiteral(".jpg"),  QStringLiteral(".png"), QStringLiteral(".tif"),
                                      QStringLiteral(".tiff"), QStringLiteral(".webp")};
const QStringList kPdfExtensions = {QStringLiteral(".pdf")};
const QStringList kOfficeExtensions = {QStringLiteral(".doc"),  QStringLiteral(".docx"), QStringLiteral(".odt"),
                                       QStringLiteral(".ods"),  QStringLiteral(".ppt"),  QStringLiteral(".pptx"),
                                       QStringLiteral(".rtf"),  QStringLiteral(".xls"),  QStringLiteral(".xlsx")};

bool isSupportedExtension(const QString &suffixLower)
{
    return kImageExtensions.contains(suffixLower) || kPdfExtensions.contains(suffixLower)
        || kOfficeExtensions.contains(suffixLower);
}

QString exceptionText(const std::exception &exc)
{
    return QString::fromUtf8(exc.what());
}

namespace {

QString repr(const QString &text)
{
    return q(py::repr(Json(py::s(text))));
}

QString thousands(long long n)
{
    QString digits = QString::number(n < 0 ? -n : n);
    for (qsizetype i = digits.size() - 3; i > 0; i -= 3)
        digits.insert(i, QLatin1Char(','));
    return n < 0 ? QLatin1Char('-') + digits : digits;
}

// pathlib: Path(p).name / .stem / .suffix on the platform flavour.
QString pathName(const QString &path)
{
    QString p = settings::pathStr(path);
#ifdef Q_OS_WIN
    p.replace(QLatin1Char('\\'), QLatin1Char('/'));
    if (p.size() >= 2 && p[1] == QLatin1Char(':'))
        p = p.mid(2);
#endif
    const qsizetype slash = p.lastIndexOf(QLatin1Char('/'));
    const QString name = slash >= 0 ? p.mid(slash + 1) : p;
    return name == QLatin1String(".") ? QString() : name;
}

QString pathSuffix(const QString &path)
{
    const QString name = pathName(path);
    const qsizetype dot = name.lastIndexOf(QLatin1Char('.'));
    return dot > 0 && dot < name.size() - 1 ? name.mid(dot) : QString();
}

QString pathStem(const QString &path)
{
    const QString name = pathName(path);
    const QString suffix = pathSuffix(path);
    return suffix.isEmpty() ? name : name.left(name.size() - suffix.size());
}

// str(Path(dir) / name)
QString joinPath(const QString &dir, const QString &name)
{
    return settings::pathStr(dir + QLatin1Char('/') + name);
}

long long codePoints(const QString &text)
{
    return text.toUcs4().size();
}

// text[-n:] on code points.
QString lastCodePoints(const QString &text, qsizetype n)
{
    const QList<uint> cps = text.toUcs4();
    if (cps.size() <= n)
        return text;
    const QList<uint> tail = cps.mid(cps.size() - n);
    return QString::fromUcs4(reinterpret_cast<const char32_t *>(tail.constData()), tail.size());
}

QString osErrorNoFile(const QString &path)
{
#ifdef Q_OS_WIN
    return QStringLiteral("[WinError 2] The system cannot find the file specified: %1").arg(repr(path));
#else
    return QStringLiteral("[Errno 2] No such file or directory: %1").arg(repr(path));
#endif
}

void atomicWrite(const QString &path, const QString &text)
{
    QDir().mkpath(QFileInfo(path).absolutePath());
    QString error;
    if (!writeFileAtomically(path, text.toUtf8(), false, &error))
        throw std::runtime_error((error.isEmpty() ? QStringLiteral("could not write %1").arg(path) : error).toStdString());
}

QString sha256File(const QString &path)
{
    QFile f(path);
    if (!f.open(QIODevice::ReadOnly))
        throw std::runtime_error(osErrorNoFile(path).toStdString());
    QCryptographicHash hash(QCryptographicHash::Sha256);
    while (!f.atEnd()) {
        const QByteArray block = f.read(1024 * 1024);
        if (block.isEmpty() && f.error() != QFileDevice::NoError)
            throw std::runtime_error(f.errorString().toStdString());
        hash.addData(block);
    }
    return QString::fromLatin1(hash.result().toHex());
}

// datetime.now(timezone.utc).isoformat()
QString utcIsoNow()
{
    return QDateTime::currentDateTimeUtc().toString(QStringLiteral("yyyy-MM-ddTHH:mm:ss.zzz")) + QStringLiteral("000+00:00");
}

void removeTree(const QString &path)
{
    QDir(path).removeRecursively();
}

// Python str.isdigit(): Numeric_Type Decimal or Digit (incl. superscripts).
bool pyIsDigit(const QString &text)
{
    if (text.isEmpty())
        return false;
    for (char32_t c : text.toUcs4())
        if (QChar::digitValue(c) < 0)
            return false;
    return true;
}

// int(text) for text that passed isdigit() after strip(); only decimal
// digits (Nd) are accepted, like CPython.
int pyIntOfDigits(const QString &raw)
{
    long long value = 0;
    for (char32_t c : raw.trimmed().toUcs4()) {
        if (QChar::category(c) != QChar::Number_DecimalDigit)
            throw std::invalid_argument(
                QStringLiteral("invalid literal for int() with base 10: %1").arg(repr(raw)).toStdString());
        value = std::min<long long>(value * 10 + QChar::digitValue(c), 1LL << 40);
    }
    return int(std::min<long long>(value, std::numeric_limits<int>::max()));
}

#ifdef Q_OS_WIN
constexpr bool kWindows = true;
#else
constexpr bool kWindows = false;
#endif

// _terminate_process(): the complete LibreOffice process tree.
void terminateProcessTree(qint64 pid)
{
    if (pid <= 0)
        return;
#ifdef Q_OS_WIN
    QProcess::execute(QStringLiteral("taskkill"), {QStringLiteral("/PID"), QString::number(pid), QStringLiteral("/T"),
                                                   QStringLiteral("/F")});
#else
    ::kill(-pid_t(pid), SIGTERM);
    for (int i = 0; i < 50; ++i) {
        if (::kill(pid_t(pid), 0) != 0)
            return;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    ::kill(-pid_t(pid), SIGKILL);
#endif
}

struct ParsedUrl {
    QString scheme;
    QString host;
    int port = 80;
    QString path;
};

std::optional<ParsedUrl> parseBaseUrl(const QString &baseUrl)
{
    const QUrl url(baseUrl);
    ParsedUrl p;
    p.scheme = url.scheme().toLower();
    p.host = url.host();
    if ((p.scheme != QLatin1String("http") && p.scheme != QLatin1String("https")) || p.host.isEmpty())
        return std::nullopt;
    p.port = url.port(p.scheme == QLatin1String("https") ? 443 : 80);
    p.path = url.path();
    return p;
}

// urllib.request.urlopen(url, timeout): status and body; nullopt on OSError /
// URLError (including HTTP error statuses, which urllib raises).
std::optional<tuning::bench::HttpReply> urlopen(const QString &url, double timeout,
                                                const std::function<bool()> &abort = {})
{
    const auto p = parseBaseUrl(url);
    if (!p || p->scheme != QLatin1String("http"))
        return std::nullopt;
    try {
        const QUrl parsed(url);
        QString path = parsed.path(QUrl::FullyEncoded);
        if (path.isEmpty())
            path = QStringLiteral("/");
        if (parsed.hasQuery())
            path += QLatin1Char('?') + parsed.query(QUrl::FullyEncoded);
        auto reply = tuning::bench::httpRequest(p->host, p->port, QStringLiteral("GET"), path, nullptr, timeout, abort);
        if (reply.status >= 400)
            return std::nullopt;
        return reply;
    } catch (const std::exception &) {
        return std::nullopt;
    }
}

} // namespace

// =============================================================================
// Options

OcrJobOptions OcrJobOptions::normalized() const
{
    OcrJobOptions o;
    QString fmt = outputFormat.trimmed().toLower();
    if (fmt.isEmpty())
        fmt = QStringLiteral("markdown");
    if (fmt != QLatin1String("markdown") && fmt != QLatin1String("text"))
        fmt = QStringLiteral("markdown");
    for (const QString &p : inputs)
        o.inputs << settings::pathStr(expandUser(p));
    o.outputDir = settings::pathStr(expandUser(outputDir));
    o.prompt = prompt;
    o.maxTokens = std::max(1LL, std::min(32768LL, maxTokens));
    o.dpi = std::max(72LL, std::min(600LL, dpi));
    o.pageRange = pageRange.trimmed();
    o.outputFormat = fmt;
    o.keepRendered = keepRendered;
    o.stripGrounding = stripGrounding;
    o.continueOnError = continueOnError;
    o.requestTimeoutSeconds = std::max(10LL, std::min(7200LL, requestTimeoutSeconds));
    o.stopServerWhenDone = stopServerWhenDone;
    return o;
}

// =============================================================================
// Pure helpers

std::vector<int> parsePageRange(const QString &spec, int pageCount)
{
    if (pageCount < 0)
        throw std::invalid_argument("page_count must not be negative");
    const QString raw = spec.trimmed();
    std::vector<int> all;
    if (raw.isEmpty()) {
        for (int i = 0; i < pageCount; ++i)
            all.push_back(i);
        return all;
    }
    QSet<int> selected;
    for (QString chunk : raw.split(QLatin1Char(','))) {
        chunk = chunk.trimmed();
        if (chunk.isEmpty())
            continue;
        int start = 0;
        int end = 0;
        if (chunk.contains(QLatin1Char('-'))) {
            const qsizetype dash = chunk.indexOf(QLatin1Char('-'));
            const QString left = chunk.left(dash);
            const QString right = chunk.mid(dash + 1);
            if (!pyIsDigit(left.trimmed()) || !pyIsDigit(right.trimmed()))
                throw std::invalid_argument(QStringLiteral("invalid page range: %1").arg(repr(chunk)).toStdString());
            start = pyIntOfDigits(left);
            end = pyIntOfDigits(right);
        } else {
            if (!pyIsDigit(chunk))
                throw std::invalid_argument(QStringLiteral("invalid page number: %1").arg(repr(chunk)).toStdString());
            start = end = pyIntOfDigits(chunk);
        }
        if (start < 1 || end < start)
            throw std::invalid_argument(QStringLiteral("invalid page range: %1").arg(repr(chunk)).toStdString());
        if (end > pageCount)
            throw std::invalid_argument(
                QStringLiteral("page %1 exceeds document page count %2").arg(end).arg(pageCount).toStdString());
        for (int i = start - 1; i < end; ++i)
            selected.insert(i);
    }
    if (selected.isEmpty())
        throw std::invalid_argument("page range selects no pages");
    all.assign(selected.begin(), selected.end());
    std::sort(all.begin(), all.end());
    return all;
}

namespace {

// os.walk(top) with dirs/files sorted by str.lower; symlinked folders are
// listed but not entered (followlinks=False).
void walk(const QString &top, QStringList &files, const std::atomic<bool> *cancel)
{
    if (cancel != nullptr && cancel->load())
        throw OcrCancelled(QStringLiteral("OCR input discovery cancelled"));
    QDir dir(top);
    const QFileInfoList entries = dir.entryInfoList(QDir::AllEntries | QDir::NoDotAndDotDot | QDir::Hidden | QDir::System);
    QStringList dirNames;
    QStringList fileNames;
    for (const QFileInfo &e : entries) {
        if (e.isDir())
            dirNames << e.fileName();
        else
            fileNames << e.fileName();
    }
    const auto byLower = [](const QString &a, const QString &b) { return py::less(a.toLower(), b.toLower()); };
    std::stable_sort(dirNames.begin(), dirNames.end(), byLower);
    std::stable_sort(fileNames.begin(), fileNames.end(), byLower);
    for (const QString &name : fileNames)
        files << joinPath(top, name);
    for (const QString &name : dirNames) {
        const QString sub = joinPath(top, name);
        if (QFileInfo(sub).isSymLink() || QFileInfo(sub).isJunction())
            continue;
        walk(sub, files, cancel);
    }
}

} // namespace

QStringList discoverInputFiles(const QStringList &inputs, const std::atomic<bool> *cancel)
{
    QStringList found;
    QSet<QString> seen;
    const auto cancelled = [&] { return cancel != nullptr && cancel->load(); };
    for (const QString &raw : inputs) {
        if (cancelled())
            throw OcrCancelled(QStringLiteral("OCR input discovery cancelled"));
        const QString path = settings::pathStr(expandUser(raw));
        const QFileInfo info(path);
        QStringList candidates;
        if (info.isDir())
            walk(path, candidates, cancel);
        else if (info.isFile())
            candidates << path;
        else
            throw OcrWorkflowError(QStringLiteral("Input does not exist: %1").arg(path));
        for (const QString &candidate : candidates) {
            if (cancelled())
                throw OcrCancelled(QStringLiteral("OCR input discovery cancelled"));
            if (!isSupportedExtension(pathSuffix(candidate).toLower()))
                continue;
            const QString canonical = QFileInfo(candidate).canonicalFilePath();
            if (canonical.isEmpty())
                throw OcrWorkflowError(
                    QStringLiteral("Input cannot be resolved: %1: %2").arg(candidate, osErrorNoFile(candidate)));
            const QString resolved = settings::pathStr(canonical);
            const QString key = settings::normcase(resolved);
            if (!seen.contains(key)) {
                seen.insert(key);
                found << resolved;
            }
        }
    }
    if (found.isEmpty()) {
        QStringList all = kImageExtensions + kPdfExtensions + kOfficeExtensions;
        std::sort(all.begin(), all.end(), [](const QString &a, const QString &b) { return py::less(a, b); });
        throw OcrWorkflowError(QStringLiteral("No supported input files found (%1)").arg(all.join(QStringLiteral(", "))));
    }
    return found;
}

QString safeStem(const QString &path)
{
    static const QRegularExpression unsafe(QStringLiteral("[^A-Za-z0-9._-]+"));
    QString stem = pathStem(path);
    stem.replace(unsafe, QStringLiteral("-"));
    // .strip("-._")
    qsizetype a = 0;
    qsizetype b = stem.size();
    const auto strip = [](QChar c) { return c == QLatin1Char('-') || c == QLatin1Char('.') || c == QLatin1Char('_'); };
    while (a < b && strip(stem[a]))
        ++a;
    while (b > a && strip(stem[b - 1]))
        --b;
    stem = stem.mid(a, b - a).left(100);
    return stem.isEmpty() ? QStringLiteral("document") : stem;
}

QStringList redactCommand(const QStringList &command)
{
    static const QSet<QString> sensitive = {QStringLiteral("--api-key"), QStringLiteral("--hf-token"),
                                            QStringLiteral("-hft"), QStringLiteral("--mcp-servers-json"),
                                            QStringLiteral("--connect-code")};
    QStringList redacted;
    bool hideNext = false;
    for (const QString &token : command) {
        if (hideNext) {
            redacted << QStringLiteral("<redacted>");
            hideNext = false;
            continue;
        }
        const QString flag = token.section(QLatin1Char('='), 0, 0);
        if (sensitive.contains(flag)) {
            if (token.contains(QLatin1Char('='))) {
                redacted << flag + QStringLiteral("=<redacted>");
            } else {
                redacted << token;
                hideNext = true;
            }
        } else {
            redacted << token;
        }
    }
    return redacted;
}

QStringList pySplitlines(const QString &text)
{
    QStringList lines;
    QString current;
    const qsizetype n = text.size();
    for (qsizetype i = 0; i < n; ++i) {
        const char16_t c = text[i].unicode();
        const bool boundary = c == u'\n' || c == u'\r' || c == u'\v' || c == u'\f' || c == 0x1c || c == 0x1d || c == 0x1e
            || c == 0x85 || c == 0x2028 || c == 0x2029;
        if (!boundary) {
            current += text[i];
            continue;
        }
        if (c == u'\r' && i + 1 < n && text[i + 1] == QLatin1Char('\n'))
            ++i;
        lines << current;
        current.clear();
    }
    if (!current.isEmpty())
        lines << current;
    return lines;
}

QString stripGroundingMarkup(const QString &textIn)
{
    using RE = QRegularExpression;
    const auto ucp = RE::UseUnicodePropertiesOption;
    static const RE det(QStringLiteral(R"(<\|det\|>.*?<\|/det\|>)"), ucp | RE::CaseInsensitiveOption | RE::DotMatchesEverythingOption);
    static const RE ref(QStringLiteral(R"(<\|/?ref\|>)"), ucp | RE::CaseInsensitiveOption);
    static const RE boxes(QStringLiteral(R"(^(?:header|title|text|table|figure|image|formula|caption|list)\s+\[[^\]\r\n]+\]\s*)"),
                          ucp | RE::CaseInsensitiveOption | RE::MultilineOption);
    static const RE eos(QStringLiteral(R"(<\|(?:endoftext|end_of_sentence|eos)\|>)"), ucp | RE::CaseInsensitiveOption);
    static const RE refusal(QStringLiteral(R"((?:too blurry|cannot recognize|can't recognize|unable to recognize|no (?:readable )?text|no text content))"),
                            ucp);
    QString value = textIn;
    value.replace(det, QString());
    value.replace(ref, QString());
    value.replace(boxes, QString());
    value.replace(eos, QString());
    value = value.trimmed();
    const QStringList lines = pySplitlines(value);
    if (lines.size() >= 4) {
        const QString rest = lines.mid(1).join(QLatin1Char('\n'));
        if (codePoints(rest.trimmed()) >= 100) {
            const QString first = lines[0].trimmed().toLower();
            if (refusal.match(first).hasMatch()) {
                qsizetype k = 0;
                while (k < rest.size() && rest[k].isSpace())
                    ++k;
                value = rest.mid(k);
            }
        }
    }
    return value;
}

std::optional<QString> findLibreOffice()
{
    for (const QString &name : {QStringLiteral("soffice.com"), QStringLiteral("soffice"), QStringLiteral("libreoffice")}) {
        const QString resolved = QStandardPaths::findExecutable(name);
        if (!resolved.isEmpty())
            return QDir::toNativeSeparators(resolved);
    }
    QStringList candidates;
#ifdef Q_OS_WIN
    for (const char *env : {"PROGRAMFILES", "PROGRAMFILES(X86)"}) {
        const QString root = qEnvironmentVariable(env);
        if (!root.isEmpty()) {
            candidates << joinPath(root, QStringLiteral("LibreOffice/program/soffice.com"));
            candidates << joinPath(root, QStringLiteral("LibreOffice/program/soffice.exe"));
        }
    }
#elif defined(Q_OS_MACOS)
    candidates << QStringLiteral("/Applications/LibreOffice.app/Contents/MacOS/soffice");
    candidates << joinPath(pyHome(), QStringLiteral("Applications/LibreOffice.app/Contents/MacOS/soffice"));
#endif
    for (const QString &path : candidates)
        if (QFileInfo(path).isFile())
            return path;
    return std::nullopt;
}

QString clientBaseUrl(const QString &hostIn, int port)
{
    QString clean = hostIn.trimmed();
    if (clean.isEmpty() || clean == QLatin1String("0.0.0.0") || clean == QLatin1String("::")
        || clean == QLatin1String("[::]"))
        clean = QStringLiteral("127.0.0.1");
    if (clean.contains(QLatin1Char(':')) && !clean.startsWith(QLatin1Char('[')))
        clean = QLatin1Char('[') + clean + QLatin1Char(']');
    return QStringLiteral("http://%1:%2").arg(clean).arg(port);
}

bool tcpPortInUse(const QString &host, int port, double timeoutSeconds)
{
    const QUrl base(clientBaseUrl(host, port));
    QString target = base.host();
    if (target.isEmpty())
        target = QStringLiteral("127.0.0.1");
    return tuning::bench::tcpConnectable(target, port, timeoutSeconds);
}

std::optional<QStringList> serverModelIds(const QString &baseUrl, double timeoutSeconds)
{
    QString base = baseUrl;
    while (base.endsWith(QLatin1Char('/')))
        base.chop(1);
    const auto reply = urlopen(base + QStringLiteral("/v1/models"), timeoutSeconds);
    if (!reply || reply->status != 200)
        return std::nullopt;
    Json payload = Json::parse(QString::fromUtf8(reply->body).toStdString(), nullptr, false);
    if (payload.is_discarded())
        return std::nullopt;
    if (!payload.is_object())
        return QStringList();
    const Json *data = py::get(payload, "data");
    if (data == nullptr)
        return QStringList();
    if (!data->is_array())
        return std::nullopt;
    QStringList ids;
    for (const Json &item : *data)
        if (item.is_object())
            if (const Json *id = py::get(item, "id"); id != nullptr && !id->is_null())
                ids << q(py::strFull(*id));
    return ids;
}

void waitForServer(const QString &baseUrl, double timeoutSeconds, const std::atomic<bool> *cancel,
                   const ProgressCallback &progress, const std::function<bool()> &processIsRunning,
                   const QString &expectedModelAlias)
{
    QString base = baseUrl;
    while (base.endsWith(QLatin1Char('/')))
        base.chop(1);
    QElapsedTimer clock;
    clock.start();
    const double limit = std::max(1.0, timeoutSeconds);
    double lastMessage = -1e9;
    const auto now = [&] { return double(clock.nsecsElapsed()) / 1e9; };
    while (now() < limit) {
        if (cancel != nullptr && cancel->load())
            throw OcrCancelled(QStringLiteral("OCR job cancelled while waiting for llama-server"));
        if (processIsRunning && !processIsRunning())
            throw OcrWorkflowError(QStringLiteral("llama-server exited before the OCR model was ready"));
        const auto reply = urlopen(base + QStringLiteral("/health"), 1.0);
        if (reply && reply->status == 200) {
            if (expectedModelAlias.isEmpty())
                return;
            const auto ids = serverModelIds(base);
            if (!ids) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                continue;
            }
            if (!ids->contains(expectedModelAlias)) {
                const QString shown = ids->isEmpty() ? QStringLiteral("none") : ids->join(QStringLiteral(", "));
                throw OcrWorkflowError(QStringLiteral("The responding endpoint is not the OCR server that AutoTuner "
                                                      "started (expected model alias %1, received: %2).")
                                           .arg(repr(expectedModelAlias), shown));
            }
            return;
        }
        if (progress && now() - lastMessage >= 2.0) {
            progress(QStringLiteral("server"), 0, 0, QStringLiteral("Waiting for llama-server to load the OCR model"));
            lastMessage = now();
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
    }
    throw OcrWorkflowError(
        QStringLiteral("llama-server did not become ready within %1 seconds").arg(qint64(timeoutSeconds)));
}

// =============================================================================
// OcrJobRunner

OcrJobRunner::OcrJobRunner(QString baseUrl, QString modelAlias, const OcrJobOptions &options, QString modelName,
                           std::optional<int> llamaBuild, const QStringList &serverCommand, ProgressCallback progress)
    : m_modelAlias(std::move(modelAlias)), m_llamaBuild(llamaBuild), m_options(options.normalized()),
      m_progress(std::move(progress))
{
    while (baseUrl.endsWith(QLatin1Char('/')))
        baseUrl.chop(1);
    m_baseUrl = baseUrl;
    m_modelName = modelName.isEmpty() ? m_modelAlias : modelName;
    m_serverCommand = redactCommand(serverCommand);
}

OcrJobRunner::~OcrJobRunner() = default;

void OcrJobRunner::configureServer(const QString &baseUrl, const QString &modelAlias,
                                   const std::optional<QString> &modelName, std::optional<int> llamaBuild,
                                   const std::optional<QStringList> &serverCommand)
{
    QString base = baseUrl;
    while (base.endsWith(QLatin1Char('/')))
        base.chop(1);
    m_baseUrl = base;
    m_modelAlias = modelAlias;
    if (modelName)
        m_modelName = *modelName;
    m_llamaBuild = llamaBuild;
    if (serverCommand)
        m_serverCommand = redactCommand(*serverCommand);
}

void OcrJobRunner::cancel()
{
    m_cancel = true;
    qint64 pid = 0;
    {
        std::lock_guard<std::mutex> g(m_stateLock);
        pid = m_activeProcessPid;
    }
    // A blocked page request notices the flag within one 50 ms socket slice.
    // LibreOffice is terminated on a helper thread: the caller is usually the
    // GUI thread, which must not wait for taskkill.
    if (pid > 0)
        std::thread([pid] { terminateProcessTree(pid); }).detach();
}

void OcrJobRunner::checkCancelled() const
{
    if (m_cancel.load())
        throw OcrCancelled(QStringLiteral("OCR job cancelled"));
}

void OcrJobRunner::emitProgress(const QString &stage, int current, int total, const QString &message) const
{
    if (m_progress)
        m_progress(stage, current, total, message);
}

QString OcrJobRunner::newJobDir() const
{
    const QString root = m_options.outputDir;
    if (!QDir().mkpath(root))
        throw std::runtime_error(QStringLiteral("could not create %1").arg(root).toStdString());
    const QString stamp = QDateTime::currentDateTime().toString(QStringLiteral("yyyyMMdd-HHmmss"));
    const QString baseName = QStringLiteral("AutoTuner-OCR-") + stamp;
    QString candidate = joinPath(root, baseName);
    int suffix = 2;
    while (QFileInfo::exists(candidate)) {
        candidate = joinPath(root, QStringLiteral("%1-%2").arg(baseName).arg(suffix));
        ++suffix;
    }
    if (!QDir().mkdir(candidate))
        throw std::runtime_error(QStringLiteral("could not create %1").arg(candidate).toStdString());
    return candidate;
}

QString OcrJobRunner::convertOffice(const QString &source, const QString &convertedDir)
{
    const auto executable = findLibreOffice();
    if (!executable)
        throw OcrWorkflowError(QStringLiteral("LibreOffice is required for Word/Office input but was not found. "
                                              "Install LibreOffice or convert the document to PDF first."));
    QDir().mkpath(convertedDir);
    // Private LibreOffice profile in the system temp root: its deep tree
    // below the job folder can exceed MAX_PATH (soffice aborts 0xC0000409).
    QTemporaryDir profile(QDir(QDir::tempPath()).filePath(QStringLiteral("autotuner-ocr-lo-XXXXXX")));
    if (!profile.isValid())
        throw std::runtime_error(profile.errorString().toStdString());
    const QStringList pdfFilter{QStringLiteral("*.pdf")};
    const QStringList before = QDir(convertedDir).entryList(pdfFilter, QDir::Files);
    const QStringList args{
        QStringLiteral("-env:UserInstallation=") + QUrl::fromLocalFile(QFileInfo(profile.path()).absoluteFilePath()).toString(QUrl::FullyEncoded),
        QStringLiteral("--headless"),
        QStringLiteral("--convert-to"),
        QStringLiteral("pdf"),
        QStringLiteral("--outdir"),
        convertedDir,
        source,
    };
    emitProgress(QStringLiteral("convert"), 0, 0, QStringLiteral("Converting %1 to PDF").arg(pathName(source)));
    QProcess proc;
    proc.setProcessChannelMode(QProcess::MergedChannels);
    proc.start(*executable, args);
    if (!proc.waitForStarted(30000))
        throw std::runtime_error(proc.errorString().toStdString());
    {
        std::lock_guard<std::mutex> g(m_stateLock);
        m_activeProcessPid = proc.processId();
    }
    QByteArray output;
    QElapsedTimer clock;
    clock.start();
    const auto clearActive = [&] {
        std::lock_guard<std::mutex> g(m_stateLock);
        m_activeProcessPid = 0;
    };
    try {
        while (true) {
            checkCancelled();
            if (proc.waitForFinished(250) || proc.state() == QProcess::NotRunning)
                break;
            output += proc.readAll();
            if (clock.elapsed() >= 300000) {
                terminateProcessTree(proc.processId());
                proc.waitForFinished(10000);
                throw OcrWorkflowError(QStringLiteral("LibreOffice conversion timed out: %1").arg(pathName(source)));
            }
        }
    } catch (const OcrCancelled &) {
        terminateProcessTree(proc.processId());
        proc.waitForFinished(10000);
        clearActive();
        throw;
    } catch (...) {
        clearActive();
        throw;
    }
    clearActive();
    output += proc.readAll();
    const int code = proc.exitStatus() == QProcess::NormalExit ? proc.exitCode() : -1;
    if (code != 0) {
        const QString text = QString::fromUtf8(output).trimmed();
        throw OcrWorkflowError(QStringLiteral("LibreOffice could not convert %1 (exit %2): %3")
                                   .arg(pathName(source))
                                   .arg(code)
                                   .arg(text.right(1000)));
    }
    const QString expected = joinPath(convertedDir, pathStem(source) + QStringLiteral(".pdf"));
    if (QFileInfo(expected).isFile())
        return expected;
    QStringList created;
    for (const QString &name : QDir(convertedDir).entryList(pdfFilter, QDir::Files))
        if (!before.contains(name))
            created << joinPath(convertedDir, name);
    if (created.size() == 1)
        return created.front();
    throw OcrWorkflowError(
        QStringLiteral("LibreOffice reported success but produced no unambiguous PDF for %1").arg(pathName(source)));
}

namespace {

// PIL.Image.open(): "cannot identify image file %r" for undecodable input and
// _decompression_bomb_check (Pillow's MAX_IMAGE_PIXELS = 89,478,485; the
// warning is turned into an error by ocr_workflow). This check fires before
// ocr_workflow's own 100,000,000-pixel limit.
constexpr long long kPillowMaxImagePixels = 89478485;

void pillowOpen(QImageReader &reader, const QString &path)
{
    if (!reader.canRead())
        throw std::runtime_error(QStringLiteral("cannot identify image file %1").arg(repr(path)).toStdString());
    const QSize size = reader.size();
    if (!size.isValid())
        return;
    const long long pixels = std::max(1LL, (long long)size.width()) * std::max(1LL, (long long)size.height());
    const long long limit = pixels > 2 * kPillowMaxImagePixels ? 2 * kPillowMaxImagePixels
        : pixels > kPillowMaxImagePixels                       ? kPillowMaxImagePixels
                                                               : 0;
    if (limit != 0)
        throw std::runtime_error(QStringLiteral("Image size (%1 pixels) exceeds limit of %2 pixels, could be "
                                                "decompression bomb DOS attack.")
                                     .arg(pixels)
                                     .arg(limit)
                                     .toStdString());
}

} // namespace

namespace {

// Multi-page TIFF. Qt's TIFF plugin reads only the first page (imageCount()
// is 1, jumpToImage() fails), Pillow's n_frames/seek() walk the IFD chain.
// The chain is walked here; page N is decoded by pointing the header's
// first-IFD offset at IFD N in an in-memory copy (all TIFF data is addressed
// by absolute offsets, so nothing else changes).
struct TiffLayout {
    bool bigEndian = false;
    bool bigTiff = false;
    std::vector<quint64> ifds;
};

std::optional<TiffLayout> tiffLayout(const QByteArray &data)
{
    if (data.size() < 8)
        return std::nullopt;
    TiffLayout t;
    if (data.startsWith("II"))
        t.bigEndian = false;
    else if (data.startsWith("MM"))
        t.bigEndian = true;
    else
        return std::nullopt;
    const auto u16 = [&](quint64 at) -> std::optional<quint64> {
        if (at + 2 > quint64(data.size()))
            return std::nullopt;
        const auto *p = reinterpret_cast<const uchar *>(data.constData() + at);
        return t.bigEndian ? quint64(p[0]) << 8 | p[1] : quint64(p[1]) << 8 | p[0];
    };
    const auto uN = [&](quint64 at, int bytes) -> std::optional<quint64> {
        if (at + quint64(bytes) > quint64(data.size()))
            return std::nullopt;
        const auto *p = reinterpret_cast<const uchar *>(data.constData() + at);
        quint64 v = 0;
        for (int i = 0; i < bytes; ++i)
            v |= quint64(p[t.bigEndian ? bytes - 1 - i : i]) << (8 * i);
        return v;
    };
    const auto magic = u16(2);
    if (magic == 42u) {
        t.bigTiff = false;
    } else if (magic == 43u) {
        t.bigTiff = true;
    } else {
        return std::nullopt;
    }
    std::optional<quint64> offset = t.bigTiff ? uN(8, 8) : uN(4, 4);
    QSet<quint64> seen;
    while (offset && *offset != 0 && !seen.contains(*offset) && t.ifds.size() < 100000) {
        seen.insert(*offset);
        t.ifds.push_back(*offset);
        const auto count = t.bigTiff ? uN(*offset, 8) : u16(*offset);
        if (!count)
            break;
        const quint64 entries = *offset + (t.bigTiff ? 8 : 2) + *count * (t.bigTiff ? 20 : 12);
        offset = t.bigTiff ? uN(entries, 8) : uN(entries, 4);
    }
    if (t.ifds.empty())
        return std::nullopt;
    return t;
}

QByteArray tiffWithFirstPage(QByteArray data, const TiffLayout &t, size_t page)
{
    const quint64 value = t.ifds.at(page);
    const int at = t.bigTiff ? 8 : 4;
    const int bytes = t.bigTiff ? 8 : 4;
    for (int i = 0; i < bytes; ++i)
        data[at + (t.bigEndian ? bytes - 1 - i : i)] = char((value >> (8 * i)) & 0xff);
    return data;
}

std::optional<TiffLayout> tiffOf(const QString &path)
{
    QFile f(path);
    if (!f.open(QIODevice::ReadOnly))
        return std::nullopt;
    const QByteArray head = f.peek(4);
    if (head != QByteArray("II*\0", 4) && head != QByteArray("MM\0*", 4) && head != QByteArray("II+\0", 4)
        && head != QByteArray("MM\0+", 4))
        return std::nullopt;
    return tiffLayout(f.readAll());
}

int frameCount(const QString &path)
{
    if (const auto tiff = tiffOf(path))
        return int(tiff->ifds.size());
    QImageReader reader(path);
    reader.setDecideFormatFromContent(true);
    return std::max(1, reader.imageCount());
}

} // namespace

int OcrJobRunner::imageFrameCount(const QString &path) const
{
    const QString name = pathName(path);
    QImageReader reader(path);
    reader.setDecideFormatFromContent(true);
    try {
        pillowOpen(reader, path);
        const QSize size = reader.size();
        if (size.isValid() && qint64(size.width()) * size.height() > kMaxImagePixels)
            throw OcrWorkflowError(
                QStringLiteral("Image %1 exceeds the %2-pixel limit").arg(name, thousands(kMaxImagePixels)));
        return frameCount(path);
    } catch (const std::exception &exc) {
        // Python wraps every failure, including its own limit error.
        throw OcrWorkflowError(QStringLiteral("Cannot inspect image %1: %2").arg(name, exceptionText(exc)));
    }
}

int OcrJobRunner::pdfPageCount(const QString &path) const
{
    QPdfDocument document;
    const QPdfDocument::Error error = document.load(path);
    if (error != QPdfDocument::Error::None) {
        QString text;
        switch (error) {
        case QPdfDocument::Error::FileNotFound:
            text = QStringLiteral("no such file: %1").arg(repr(path));
            break;
        case QPdfDocument::Error::InvalidFileFormat:
            text = QStringLiteral("Failed to open file %1.").arg(repr(path));
            break;
        case QPdfDocument::Error::IncorrectPassword:
        case QPdfDocument::Error::UnsupportedSecurityScheme:
            text = QStringLiteral("document is encrypted");
            break;
        default:
            text = QStringLiteral("cannot open document");
        }
        throw OcrWorkflowError(QStringLiteral("Cannot open PDF %1: %2").arg(pathName(path), text));
    }
    return document.pageCount();
}

std::vector<OcrJobRunner::Source> OcrJobRunner::prepareSources(const QString &jobDir)
{
    const QStringList files = discoverInputFiles(m_options.inputs, &m_cancel);
    const QString convertedDir = joinPath(jobDir, QStringLiteral("converted"));
    std::vector<Source> prepared;
    int index = 0;
    for (const QString &original : files) {
        ++index;
        checkCancelled();
        emitProgress(QStringLiteral("prepare"), index, int(files.size()), QStringLiteral("Preparing %1").arg(pathName(original)));
        // Provenance before any converter reads the source.
        sourceSha256(original);
        QString suffix = pathSuffix(original).toLower();
        QString media = original;
        if (kOfficeExtensions.contains(suffix)) {
            const QString sourceDir =
                joinPath(convertedDir, QStringLiteral("%1-%2").arg(index, 4, 10, QLatin1Char('0')).arg(safeStem(original)));
            media = convertOffice(original, sourceDir);
            assertSourceUnchanged(original);
            suffix = QStringLiteral(".pdf");
        }
        if (kPdfExtensions.contains(suffix)) {
            const int count = pdfPageCount(media);
            prepared.push_back({original, media, QStringLiteral("pdf"), parsePageRange(m_options.pageRange, count)});
        } else if (kImageExtensions.contains(suffix)) {
            const int frames = imageFrameCount(media);
            prepared.push_back({original, media, QStringLiteral("image"),
                                frames > 1 ? parsePageRange(m_options.pageRange, frames) : std::vector<int>{0}});
        }
    }
    if (prepared.empty())
        throw OcrWorkflowError(QStringLiteral("No OCR inputs remained after preparation"));
    return prepared;
}

namespace {

// White background, alpha composited; L stays L (Pillow semantics).
QImage flattenForPng(const QImage &image)
{
    if (image.format() == QImage::Format_Grayscale8)
        return image;
    if (!image.hasAlphaChannel())
        return image.convertToFormat(QImage::Format_RGB888);
    QImage background(image.size(), QImage::Format_RGB888);
    background.fill(Qt::white);
    QPainter painter(&background);
    painter.drawImage(0, 0, image);
    painter.end();
    return background;
}

void savePng(const QImage &image, const QString &target)
{
    QDir().mkpath(QFileInfo(target).absolutePath());
    if (!image.save(target, "PNG"))
        throw std::runtime_error(QStringLiteral("could not write %1").arg(target).toStdString());
}

// MuPDF fz_round_rect: ceil(x1 - 0.001) in float.
int mupdfPixels(qreal points, double scale)
{
    const float scaled = float(points) * float(scale);
    return int(std::ceil(scaled - 0.001f));
}

} // namespace

void OcrJobRunner::renderPdfPage(const QString &pdf, int pageIndex, const QString &target) const
{
    checkCancelled();
    const double scale = double(m_options.dpi) / 72.0;
    try {
        QPdfDocument document;
        if (document.load(pdf) != QPdfDocument::Error::None)
            throw std::runtime_error("cannot open document");
        if (pageIndex < 0 || pageIndex >= document.pageCount())
            throw std::runtime_error(QStringLiteral("page %1 not in document").arg(pageIndex).toStdString());
        const QSizeF points = document.pagePointSize(pageIndex);
        // int(rect.width * scale) * int(rect.height * scale) on float32 rects
        const long long pixels = (long long)(double(float(points.width())) * scale)
            * (long long)(double(float(points.height())) * scale);
        if (pixels <= 0 || pixels > kMaxImagePixels)
            throw OcrWorkflowError(QStringLiteral("Rendered page would contain %1 pixels; limit is %2. Lower the DPI.")
                                       .arg(thousands(pixels), thousands(kMaxImagePixels)));
        const QSize size(mupdfPixels(points.width(), scale), mupdfPixels(points.height(), scale));
        QPdfDocumentRenderOptions options;
        options.setRenderFlags(QPdfDocumentRenderOptions::RenderFlag::Annotations);
        const QImage rendered = document.render(pageIndex, size, options);
        if (rendered.isNull())
            throw std::runtime_error("render failed");
        savePng(flattenForPng(rendered).convertToFormat(QImage::Format_RGB888), target);
    } catch (const OcrWorkflowError &) {
        throw;
    } catch (const std::exception &exc) {
        throw OcrWorkflowError(
            QStringLiteral("Could not render %1 page %2: %3").arg(pathName(pdf)).arg(pageIndex + 1).arg(exceptionText(exc)));
    }
}

void OcrJobRunner::normalizeImage(const QString &source, const QString &target, int frameIndex) const
{
    checkCancelled();
    const QString name = pathName(source);
    try {
        {
            QImageReader opener(source);
            opener.setDecideFormatFromContent(true);
            pillowOpen(opener, source);
        }
        const int frames = frameCount(source);
        if (frameIndex < 0 || frameIndex >= frames)
            throw OcrWorkflowError(QStringLiteral("Image %1 has no frame %2").arg(name).arg(frameIndex + 1));
        QByteArray tiffPage;
        QBuffer tiffBuffer;
        QImageReader reader;
        if (const auto tiff = frameIndex > 0 ? tiffOf(source) : std::nullopt) {
            QFile f(source);
            if (!f.open(QIODevice::ReadOnly))
                throw std::runtime_error(osErrorNoFile(source).toStdString());
            tiffPage = tiffWithFirstPage(f.readAll(), *tiff, size_t(frameIndex));
            tiffBuffer.setData(tiffPage);
            tiffBuffer.open(QIODevice::ReadOnly);
            reader.setDevice(&tiffBuffer);
            reader.setFormat("tiff");
        } else {
            reader.setFileName(source);
            reader.setDecideFormatFromContent(true);
        }
        reader.setAllocationLimit(0); // the pixel limits below are the guard
        if (frameIndex > 0 && tiffPage.isEmpty() && !reader.jumpToImage(frameIndex)) {
            for (int i = 0; i < frameIndex; ++i)
                if (reader.read().isNull())
                    throw std::runtime_error(reader.errorString().toStdString());
        }
        // Reject hostile dimensions before the decoded buffer is allocated.
        const QSize size = reader.size();
        if (size.isValid() && qint64(size.width()) * size.height() > kMaxImagePixels)
            throw OcrWorkflowError(QStringLiteral("Image %1 exceeds the %2-pixel limit").arg(name, thousands(kMaxImagePixels)));
        reader.setAutoTransform(true); // ImageOps.exif_transpose
        QImage image = reader.read();
        if (image.isNull())
            throw std::runtime_error(reader.errorString().toStdString());
        if (qint64(image.width()) * image.height() > kMaxImagePixels)
            throw OcrWorkflowError(QStringLiteral("Image %1 exceeds the %2-pixel limit").arg(name, thousands(kMaxImagePixels)));
        savePng(flattenForPng(image), target);
    } catch (const OcrWorkflowError &) {
        throw;
    } catch (const std::exception &exc) {
        throw OcrWorkflowError(QStringLiteral("Cannot decode image %1: %2").arg(name, exceptionText(exc)));
    }
}

QString OcrJobRunner::requestPage(const QString &image) const
{
    const qint64 size = QFileInfo(image).size();
    if (!QFileInfo::exists(image))
        throw std::runtime_error(osErrorNoFile(image).toStdString());
    if (size > kMaxRequestImageBytes)
        throw OcrWorkflowError(QStringLiteral("Rendered image is %1 MiB; request limit is %2 MiB")
                                   .arg(QString::asprintf("%.1f", double(size) / (1024.0 * 1024.0)))
                                   .arg(QString::asprintf("%.0f", double(kMaxRequestImageBytes) / (1024.0 * 1024.0))));
    QFile f(image);
    if (!f.open(QIODevice::ReadOnly))
        throw std::runtime_error(osErrorNoFile(image).toStdString());
    const QByteArray encoded = f.readAll().toBase64();
    Json imagePart = Json::object();
    imagePart["type"] = "image_url";
    imagePart["image_url"] = Json{{"url", "data:image/png;base64," + encoded.toStdString()}};
    Json textPart = Json::object();
    textPart["type"] = "text";
    textPart["text"] = py::s(m_options.prompt);
    Json message = Json::object();
    message["role"] = "user";
    // DeepSeek/Unlimited-OCR's canonical prompt is "<image>document parsing.":
    // keep the media item before the task text.
    message["content"] = Json::array({imagePart, textPart});
    Json payload = Json::object();
    payload["model"] = py::s(m_modelAlias);
    payload["temperature"] = 0.0;
    payload["top_k"] = 1;
    payload["max_tokens"] = m_options.maxTokens;
    payload["stream"] = false;
    payload["messages"] = Json::array({message});
    const QByteArray raw = QByteArray::fromStdString(payload.dump(-1, ' ', false));
    const auto parsed = parseBaseUrl(m_baseUrl);
    if (!parsed)
        throw OcrWorkflowError(QStringLiteral("Invalid llama-server URL: %1").arg(repr(m_baseUrl)));
    QString endpoint = parsed->path;
    while (endpoint.endsWith(QLatin1Char('/')))
        endpoint.chop(1);
    endpoint += QStringLiteral("/v1/chat/completions");
    tuning::bench::HttpReply reply;
    try {
        checkCancelled();
        if (parsed->scheme == QLatin1String("https"))
            throw std::runtime_error("HTTPS endpoints are not supported by the native OCR client");
        reply = tuning::bench::httpRequest(parsed->host, parsed->port, QStringLiteral("POST"), endpoint, &raw,
                                           double(m_options.requestTimeoutSeconds), [this] { return m_cancel.load(); },
                                           {{QByteArrayLiteral("Accept"), QByteArrayLiteral("application/json")}});
        if (reply.status < 200 || reply.status >= 300) {
            throw OcrWorkflowError(QStringLiteral("llama-server returned HTTP %1: %2")
                                       .arg(reply.status)
                                       .arg(lastCodePoints(QString::fromUtf8(reply.body), 2000)));
        }
    } catch (const OcrWorkflowError &) {
        throw;
    } catch (const std::exception &exc) {
        if (m_cancel.load())
            throw OcrCancelled(QStringLiteral("OCR request cancelled"));
        throw OcrWorkflowError(QStringLiteral("llama-server OCR request failed: %1").arg(exceptionText(exc)));
    }
    checkCancelled();
    const QString unexpected = QStringLiteral("llama-server returned an unexpected chat-completions response");
    const Json body = Json::parse(QString::fromUtf8(reply.body).toStdString(), nullptr, false);
    if (body.is_discarded() || !body.is_object() || !body.contains("choices"))
        throw OcrWorkflowError(unexpected);
    const Json &choices = body.at("choices");
    if (!choices.is_array() || choices.empty() || !choices.at(0).is_object() || !choices.at(0).contains("message"))
        throw OcrWorkflowError(unexpected);
    const Json &messageOut = choices.at(0).at("message");
    if (!messageOut.is_object() || !messageOut.contains("content"))
        throw OcrWorkflowError(unexpected);
    const Json &content = messageOut.at("content");
    QString text;
    if (content.is_array()) {
        for (const Json &part : content)
            if (part.is_object()) {
                const Json *t = py::get(part, "text");
                text += t != nullptr ? q(py::strFull(*t)) : QString();
            }
    } else {
        text = q(py::strFullOrEmpty(content));
    }
    text = text.trimmed();
    if (m_options.stripGrounding)
        text = stripGroundingMarkup(text);
    if (text.isEmpty())
        throw OcrWorkflowError(QStringLiteral("OCR model returned empty output"));
    return text;
}

QString OcrJobRunner::sourceSha256(const QString &path)
{
    const QString key = settings::normcase(path);
    for (const auto &[k, h] : m_sourceHashes)
        if (k == key)
            return h.sha256;
    Hash before;
    if (!gguf::statSignature(path, &before.size, &before.mtimeNs))
        throw std::runtime_error(osErrorNoFile(path).toStdString());
    const QString digest = sha256File(path);
    Hash after;
    if (!gguf::statSignature(path, &after.size, &after.mtimeNs))
        throw std::runtime_error(osErrorNoFile(path).toStdString());
    if (before.size != after.size || before.mtimeNs != after.mtimeNs)
        throw OcrWorkflowError(QStringLiteral("Input changed while hashing: %1").arg(path));
    after.sha256 = digest;
    m_sourceHashes.emplace_back(key, after);
    return digest;
}

void OcrJobRunner::assertSourceUnchanged(const QString &path)
{
    const QString key = settings::normcase(path);
    const QString expectedHash = sourceSha256(path);
    Hash *entry = nullptr;
    for (auto &[k, h] : m_sourceHashes)
        if (k == key)
            entry = &h;
    qint64 size = 0;
    long long mtime = 0;
    if (!gguf::statSignature(path, &size, &mtime))
        throw std::runtime_error(osErrorNoFile(path).toStdString());
    if (entry != nullptr && entry->size == size && entry->mtimeNs == mtime)
        return;
    if (sha256File(path) != expectedHash)
        throw OcrWorkflowError(QStringLiteral("Input changed after OCR preparation: %1. Restart the job so the manifest "
                                              "and processed bytes agree.")
                                   .arg(path));
    if (entry != nullptr) {
        entry->size = size;
        entry->mtimeNs = mtime;
    }
}

namespace {

Json optionalBuild(const std::optional<int> &build)
{
    return build ? Json(*build) : Json();
}

QString dumpManifest(const Json &payload)
{
    return QString::fromStdString(payload.dump(2, ' ', false)) + QLatin1Char('\n');
}

} // namespace

void OcrJobRunner::writeManifest(const QString &path, const QString &status, const std::vector<Source> &sources,
                                 const std::vector<OcrPageResult> &pages, const QString &error)
{
    Json payload = Json::object();
    payload["manifest_version"] = kManifestVersion;
    payload["status"] = py::s(status);
    payload["created_utc"] = py::s(utcIsoNow());
    payload["model"] = py::s(m_modelName);
    payload["model_alias"] = py::s(m_modelAlias);
    payload["llama_build"] = optionalBuild(m_llamaBuild);
    payload["base_url"] = py::s(m_baseUrl);
    Json command = Json::array();
    for (const QString &t : m_serverCommand)
        command.push_back(py::s(t));
    payload["server_command"] = command;
    Json inputs = Json::array();
    for (const QString &p : m_options.inputs)
        inputs.push_back(py::s(p));
    Json options = Json::object();
    options["inputs"] = inputs;
    options["output_dir"] = py::s(m_options.outputDir);
    options["prompt"] = py::s(m_options.prompt);
    options["max_tokens"] = m_options.maxTokens;
    options["dpi"] = m_options.dpi;
    options["page_range"] = py::s(m_options.pageRange);
    options["output_format"] = py::s(m_options.outputFormat);
    options["keep_rendered"] = m_options.keepRendered;
    options["strip_grounding"] = m_options.stripGrounding;
    options["continue_on_error"] = m_options.continueOnError;
    options["request_timeout_seconds"] = m_options.requestTimeoutSeconds;
    options["stop_server_when_done"] = m_options.stopServerWhenDone;
    payload["options"] = options;
    Json sourceList = Json::array();
    for (const Source &s : sources) {
        Json item = Json::object();
        item["path"] = py::s(s.original);
        item["sha256"] = py::s(sourceSha256(s.original));
        item["kind"] = py::s(s.kind);
        Json selected = Json::array();
        for (int page : s.pages)
            selected.push_back(page + 1);
        item["selected_pages"] = selected;
        sourceList.push_back(item);
    }
    payload["sources"] = sourceList;
    Json pageList = Json::array();
    for (const OcrPageResult &r : pages) {
        Json item = Json::object();
        item["source"] = py::s(r.source);
        item["page"] = r.page;
        item["output_file"] = py::s(r.outputFile);
        item["characters"] = r.characters;
        item["elapsed_seconds"] = r.elapsedSeconds;
        item["error"] = py::s(r.error);
        pageList.push_back(item);
    }
    payload["pages"] = pageList;
    payload["error"] = py::s(error);
    atomicWrite(path, dumpManifest(payload));
}

void OcrJobRunner::writeFallbackManifest(const QString &path, const QString &status, const QString &error) const
{
    Json payload = Json::object();
    payload["manifest_version"] = kManifestVersion;
    payload["status"] = py::s(status);
    payload["created_utc"] = py::s(utcIsoNow());
    payload["model"] = py::s(m_modelName);
    payload["error"] = py::s(error);
    atomicWrite(path, dumpManifest(payload));
}

std::pair<QString, int> OcrJobRunner::prepare()
{
    const auto totalOf = [](const std::vector<Source> &sources) {
        int total = 0;
        for (const Source &s : sources)
            total += int(s.pages.size());
        return total;
    };
    if (m_preparedJobDir && m_preparedSources)
        return {*m_preparedJobDir, totalOf(*m_preparedSources)};
    const QString jobDir = newJobDir();
    m_preparedJobDir = jobDir;
    const QString manifest = joinPath(jobDir, QStringLiteral("manifest.json"));
    try {
        std::vector<Source> sources = prepareSources(jobDir);
        const int total = totalOf(sources);
        if (total <= 0)
            throw OcrWorkflowError(QStringLiteral("Selected page range contains no pages"));
        writeManifest(manifest, QStringLiteral("prepared"), sources, {});
        m_preparedSources = std::move(sources);
        return {jobDir, total};
    } catch (const std::exception &exc) {
        const bool cancelled = dynamic_cast<const OcrCancelled *>(&exc) != nullptr;
        writeFallbackManifest(manifest, cancelled ? QStringLiteral("cancelled") : QStringLiteral("failed"),
                              exceptionText(exc));
        if (!m_options.keepRendered)
            removeTree(joinPath(jobDir, QStringLiteral("converted")));
        throw;
    }
}

void OcrJobRunner::finalizePrepared(const QString &status, const QString &error)
{
    if (!m_preparedJobDir || !m_preparedSources)
        return;
    const QString normalized =
        status == QLatin1String("failed") || status == QLatin1String("cancelled") ? status : QStringLiteral("failed");
    writeManifest(joinPath(*m_preparedJobDir, QStringLiteral("manifest.json")), normalized, *m_preparedSources, {}, error);
    if (!m_options.keepRendered) {
        removeTree(joinPath(*m_preparedJobDir, QStringLiteral("rendered")));
        removeTree(joinPath(*m_preparedJobDir, QStringLiteral("converted")));
    }
}

OcrJobResult OcrJobRunner::run()
{
    const OcrJobOptions &options = m_options;
    const QString extension = options.outputFormat == QLatin1String("markdown") ? QStringLiteral(".md") : QStringLiteral(".txt");
    if (!m_preparedJobDir || !m_preparedSources) {
        try {
            prepare();
        } catch (const OcrCancelled &) {
            const QString jobDir = *m_preparedJobDir;
            OcrJobResult r;
            r.jobDir = jobDir;
            r.combinedOutput = joinPath(jobDir, QStringLiteral("OCR-result") + extension);
            r.manifestPath = joinPath(jobDir, QStringLiteral("manifest.json"));
            r.cancelled = true;
            return r;
        }
    }
    const QString jobDir = *m_preparedJobDir;
    const QString renderedDir = joinPath(jobDir, QStringLiteral("rendered"));
    const QString pagesDir = joinPath(jobDir, QStringLiteral("pages"));
    const QString manifest = joinPath(jobDir, QStringLiteral("manifest.json"));
    const QString combinedOutput = joinPath(jobDir, QStringLiteral("OCR-result") + extension);
    const std::vector<Source> sources = *m_preparedSources;
    std::vector<OcrPageResult> pageResults;
    std::vector<std::pair<QString, std::vector<std::pair<int, QString>>>> grouped;
    const auto groupOf = [&](const QString &key) -> std::vector<std::pair<int, QString>> & {
        for (auto &[k, v] : grouped)
            if (k == key)
                return v;
        grouped.emplace_back(key, std::vector<std::pair<int, QString>>{});
        return grouped.back().second;
    };
    QString status = QStringLiteral("failed");
    QString fatalError;
    int total = 0;
    for (const Source &s : sources)
        total += int(s.pages.size());
    try {
        writeManifest(manifest, QStringLiteral("running"), sources, {});
        int current = 0;
        QHash<QString, int> usedNames;
        for (const Source &source : sources) {
            const QString key = source.original;
            groupOf(key);
            QString stem = safeStem(source.original);
            usedNames[stem] += 1;
            if (usedNames[stem] > 1)
                stem = QStringLiteral("%1-%2").arg(stem).arg(usedNames[stem]);
            for (int pageIndex : source.pages) {
                checkCancelled();
                ++current;
                const int pageNumber = pageIndex + 1;
                const QString pageTag = QStringLiteral("%1-page-%2").arg(stem).arg(pageNumber, 4, 10, QLatin1Char('0'));
                const QString imagePath = joinPath(renderedDir, pageTag + QStringLiteral(".png"));
                const QString outputPath = joinPath(pagesDir, pageTag + extension);
                QElapsedTimer started;
                started.start();
                const auto elapsedRounded = [&] {
                    return std::round(double(started.nsecsElapsed()) / 1e9 * 1000.0) / 1000.0;
                };
                OcrPageResult result;
                result.source = key;
                result.page = pageNumber;
                try {
                    assertSourceUnchanged(source.original);
                    emitProgress(QStringLiteral("render"), current, total,
                                 QStringLiteral("Rendering %1, page %2").arg(pathName(source.original)).arg(pageNumber));
                    if (source.kind == QLatin1String("pdf"))
                        renderPdfPage(source.media, pageIndex, imagePath);
                    else
                        normalizeImage(source.media, imagePath, pageIndex);
                    emitProgress(QStringLiteral("ocr"), current, total,
                                 QStringLiteral("OCR %1, page %2").arg(pathName(source.original)).arg(pageNumber));
                    const QString text = requestPage(imagePath);
                    const double elapsed = elapsedRounded();
                    QString trimmedRight = text;
                    while (!trimmedRight.isEmpty() && trimmedRight.back().isSpace())
                        trimmedRight.chop(1);
                    atomicWrite(outputPath, trimmedRight + QLatin1Char('\n'));
                    groupOf(key).emplace_back(pageNumber, text);
                    result.outputFile = QDir::toNativeSeparators(QDir(jobDir).relativeFilePath(outputPath));
                    result.characters = codePoints(text);
                    result.elapsedSeconds = elapsed;
                } catch (const OcrCancelled &) {
                    throw;
                } catch (const std::exception &exc) {
                    result.outputFile.clear();
                    result.elapsedSeconds = elapsedRounded();
                    result.error = exceptionText(exc);
                    if (!options.continueOnError) {
                        pageResults.push_back(result);
                        throw;
                    }
                }
                pageResults.push_back(result);
                writeManifest(manifest, QStringLiteral("running"), sources, pageResults);
            }
        }
        // A source can be edited during long inference; reject that race
        // before declaring the job complete.
        for (const Source &source : sources)
            assertSourceUnchanged(source.original);
        QStringList parts;
        for (const Source &source : sources) {
            const auto &entries = groupOf(source.original);
            if (entries.empty())
                continue;
            const QString name = pathName(source.original);
            if (options.outputFormat == QLatin1String("markdown")) {
                parts << QStringLiteral("# %1\n").arg(name);
                for (const auto &[page, text] : entries)
                    parts << QStringLiteral("\n## Page %1\n\n%2\n").arg(page).arg(text.trimmed());
            } else {
                parts << QStringLiteral("===== %1 =====\n").arg(name);
                for (const auto &[page, text] : entries)
                    parts << QStringLiteral("\n----- Page %1 -----\n%2\n").arg(page).arg(text.trimmed());
            }
        }
        QString combined = parts.join(QLatin1Char('\n'));
        while (!combined.isEmpty() && combined.back().isSpace())
            combined.chop(1);
        atomicWrite(combinedOutput, combined + QLatin1Char('\n'));
        status = std::any_of(pageResults.begin(), pageResults.end(), [](const OcrPageResult &r) { return !r.error.isEmpty(); })
            ? QStringLiteral("completed_with_errors")
            : QStringLiteral("completed");
    } catch (const OcrCancelled &exc) {
        status = QStringLiteral("cancelled");
        fatalError = exceptionText(exc);
    } catch (const std::exception &exc) {
        status = QStringLiteral("failed");
        fatalError = exceptionText(exc);
    }
    if (!sources.empty())
        writeManifest(manifest, status, sources, pageResults, fatalError);
    else
        writeFallbackManifest(manifest, status, fatalError);
    if (!options.keepRendered) {
        removeTree(renderedDir);
        removeTree(joinPath(jobDir, QStringLiteral("converted")));
    }
    OcrJobResult r;
    r.jobDir = jobDir;
    r.combinedOutput = combinedOutput;
    r.manifestPath = manifest;
    r.totalPages = total;
    for (const OcrPageResult &p : pageResults)
        (p.error.isEmpty() ? r.completedPages : r.failedPages) += 1;
    r.cancelled = status == QLatin1String("cancelled");
    r.pageResults = pageResults;
    if (status == QLatin1String("failed"))
        throw OcrWorkflowError(fatalError.isEmpty() ? QStringLiteral("OCR job failed") : fatalError);
    return r;
}

} // namespace autotuner::ocr
