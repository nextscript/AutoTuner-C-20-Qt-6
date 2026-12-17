#include "gguf/EngramScanner.h"

#include "gguf/ModelMetadata.h"
#include "gguf/ModelScanner.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QRegularExpression>
#include <QMap>
#include <QSet>

#include <algorithm>
#include <cstring>
#include <map>
#include <stdexcept>

namespace autotuner::gguf {

namespace {

constexpr uint64_t kMaxHeaderItems = 1u << 20; // sanity bound for KV / tensor counts
constexpr uint64_t kMaxStringBytes = 1u << 24; // 16 MiB per string (chat templates are far smaller)
constexpr uint32_t kMaxDims = 8;

struct HeaderError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Bounded little-endian reader over a QFile.
class Reader {
public:
    explicit Reader(QFile &f) : m_f(f), m_size(uint64_t(f.size())) {}

    template <typename T>
    T scalar()
    {
        T v{};
        char buf[sizeof(T)];
        if (m_f.read(buf, sizeof(T)) != qint64(sizeof(T)))
            throw HeaderError("unexpected end of file in the GGUF header");
        std::memcpy(&v, buf, sizeof(T));
        return v;
    }
    std::string string()
    {
        const auto n = scalar<uint64_t>();
        if (n > kMaxStringBytes || n > remaining())
            throw HeaderError("invalid string length in the GGUF header");
        const QByteArray b = m_f.read(qint64(n));
        if (uint64_t(b.size()) != n)
            throw HeaderError("unexpected end of file in the GGUF header");
        return b.toStdString();
    }
    void skip(uint64_t n)
    {
        if (n > remaining())
            throw HeaderError("unexpected end of file in the GGUF header");
        m_f.seek(m_f.pos() + qint64(n));
    }
    uint64_t pos() const { return uint64_t(m_f.pos()); }
    uint64_t size() const { return m_size; }
    uint64_t remaining() const { return m_size - std::min(m_size, pos()); }

private:
    QFile &m_f;
    uint64_t m_size;
};

uint64_t scalarSize(uint32_t type)
{
    switch (type) {
    case 0: case 1: case 7: return 1;   // u8 i8 bool
    case 2: case 3: return 2;           // u16 i16
    case 4: case 5: case 6: return 4;   // u32 i32 f32
    case 10: case 11: case 12: return 8; // u64 i64 f64
    default: return 0;
    }
}

// Reads a KV value; returns it for the scalar/string types we need, skips the rest.
Json readValue(Reader &r, uint32_t type, int depth = 0)
{
    if (depth > 2)
        throw HeaderError("nested GGUF arrays are too deep");
    if (type == 8)
        return Json(r.string());
    if (type == 9) {
        const auto elemType = r.scalar<uint32_t>();
        const auto count = r.scalar<uint64_t>();
        if (count > r.size())
            throw HeaderError("invalid array length in the GGUF header");
        if (const uint64_t es = scalarSize(elemType)) {
            if (es * count > r.remaining())
                throw HeaderError("unexpected end of file in the GGUF header");
            r.skip(es * count);
        } else {
            for (uint64_t i = 0; i < count; ++i)
                (void)readValue(r, elemType, depth + 1);
        }
        return Json(nullptr);
    }
    switch (type) {
    case 0: return Json(uint64_t(r.scalar<uint8_t>()));
    case 1: return Json(int64_t(r.scalar<int8_t>()));
    case 2: return Json(uint64_t(r.scalar<uint16_t>()));
    case 3: return Json(int64_t(r.scalar<int16_t>()));
    case 4: return Json(uint64_t(r.scalar<uint32_t>()));
    case 5: return Json(int64_t(r.scalar<int32_t>()));
    case 6: return Json(double(r.scalar<float>()));
    case 7: return Json(r.scalar<uint8_t>() != 0);
    case 10: return Json(r.scalar<uint64_t>());
    case 11: return Json(r.scalar<int64_t>());
    case 12: return Json(r.scalar<double>());
    default: throw HeaderError("unknown GGUF value type");
    }
}

struct TensorInfo {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type = 0;
    uint64_t offset = 0;
};

struct Header {
    Json kv = Json::object();
    std::vector<TensorInfo> tensors;
    uint64_t dataStart = 0;
    uint64_t fileSize = 0;
};

Header readHeader(const QString &path)
{
    QFile f(path);
    if (!f.open(QIODevice::ReadOnly))
        throw HeaderError(QStringLiteral("cannot open the file (%1)").arg(f.errorString()).toStdString());
    Reader r(f);
    char magic[4];
    if (f.read(magic, 4) != 4 || std::memcmp(magic, "GGUF", 4) != 0)
        throw HeaderError("not a GGUF file");
    const auto version = r.scalar<uint32_t>();
    if (version < 2 || version > 3)
        throw HeaderError("unsupported GGUF version");
    const auto nTensors = r.scalar<uint64_t>();
    const auto nKv = r.scalar<uint64_t>();
    if (nTensors > kMaxHeaderItems || nKv > kMaxHeaderItems)
        throw HeaderError("implausible GGUF header counts");
    Header h;
    h.fileSize = r.size();
    for (uint64_t i = 0; i < nKv; ++i) {
        const std::string key = r.string();
        const auto type = r.scalar<uint32_t>();
        Json v = readValue(r, type);
        if (!v.is_null())
            h.kv[key] = std::move(v);
    }
    for (uint64_t t = 0; t < nTensors; ++t) {
        TensorInfo ti;
        ti.name = r.string();
        const auto nDims = r.scalar<uint32_t>();
        if (nDims > kMaxDims)
            throw HeaderError("implausible tensor rank");
        for (uint32_t d = 0; d < nDims; ++d)
            ti.dims.push_back(r.scalar<uint64_t>());
        ti.type = r.scalar<uint32_t>();
        ti.offset = r.scalar<uint64_t>();
        h.tensors.push_back(std::move(ti));
    }
    uint64_t alignment = 32;
    if (const auto it = h.kv.find("general.alignment"); it != h.kv.end() && it->is_number_unsigned())
        alignment = std::max<uint64_t>(1, it->get<uint64_t>());
    h.dataStart = ((r.pos() + alignment - 1) / alignment) * alignment;
    return h;
}

long long perLayerWidth(const Json &md)
{
    const std::string arch = architectureOf(md);
    if (arch.empty())
        return 0;
    const Json *v = py::get(md, arch + ".embedding_length_per_layer_input");
    return v ? py::toInt(*v).value_or(0) : 0;
}

bool modelEmbedsTable(const Json &md)
{
    if (const Json *roots = py::get(md, "__root_tensors__"); roots && roots->is_array())
        for (const auto &r : *roots)
            if (r.is_string() && r.get<std::string>() == kPleTensorName.toStdString())
                return true;
    const Json *lazy = py::get(md, "__read_lazy_tensor_bytes__");
    return lazy && py::toInt(*lazy).value_or(0) > 0;
}

QString relativeTo(const QString &folder, const QString &path)
{
    return QDir::fromNativeSeparators(QDir(folder).relativeFilePath(path));
}

} // namespace

QString formatGiB(qint64 bytes)
{
    return QStringLiteral("%1 GiB").arg(double(bytes) / (1024.0 * 1024.0 * 1024.0), 0, 'f', 2);
}

QString engramModelFolder(const QString &modelPath)
{
    return QFileInfo(modelPath).absolutePath();
}

bool isInEngramFolder(const QString &path)
{
    return QFileInfo(path).absoluteDir().dirName().compare(QLatin1String("engram"), Qt::CaseInsensitive) == 0;
}

QString ggmlTypeName(uint32_t type)
{
    static const std::map<uint32_t, const char *> kNames{
        {0, "F32"},     {1, "F16"},      {2, "Q4_0"},    {3, "Q4_1"},    {6, "Q5_0"},     {7, "Q5_1"},
        {8, "Q8_0"},    {9, "Q8_1"},     {10, "Q2_K"},   {11, "Q3_K"},   {12, "Q4_K"},    {13, "Q5_K"},
        {14, "Q6_K"},   {15, "Q8_K"},    {16, "IQ2_XXS"}, {17, "IQ2_XS"}, {18, "IQ3_XXS"}, {19, "IQ1_S"},
        {20, "IQ4_NL"}, {21, "IQ3_S"},   {22, "IQ2_S"},  {23, "IQ4_XS"}, {24, "I8"},      {25, "I16"},
        {26, "I32"},    {27, "I64"},     {28, "F64"},    {29, "IQ1_M"},  {30, "BF16"},    {34, "TQ1_0"},
        {35, "TQ2_0"},  {39, "MXFP4"},   {43, "F8_E4M3"}, {143, "PTQ1_0"}};
    const auto it = kNames.find(type);
    return it == kNames.end() ? QString() : QString::fromLatin1(it->second);
}

QString quantFromFileName(const QString &fileName)
{
    static const QRegularExpression re(
        QStringLiteral(R"((?:^|[-_.])((?:UD-)?(?:I?Q\d+(?:_[A-Z0-9]+)*|BF16|F16|F32|MXFP4|TQ\d_\d))(?=[-_.]|$))"),
        QRegularExpression::CaseInsensitiveOption);
    QString last;
    auto it = re.globalMatch(fileName);
    while (it.hasNext())
        last = it.next().captured(1).toUpper();
    return last;
}

EngramCandidate inspectEngramFile(const QString &path, const QString &modelFolder, const Json &modelMetadata)
{
    EngramCandidate c;
    const QFileInfo fi(path);
    c.absolutePath = QDir::cleanPath(fi.absoluteFilePath());
    c.fileName = fi.fileName();
    c.relativePath = relativeTo(modelFolder, c.absolutePath);
    c.fileSizeBytes = fi.exists() ? fi.size() : 0;
    c.quantLabel = quantFromFileName(c.fileName);
    if (!fi.exists() || !fi.isFile()) {
        c.status = EngramStatus::Unreadable;
        c.statusDetail = QStringLiteral("The file no longer exists.");
        return c;
    }
    if (!fi.isReadable()) {
        c.status = EngramStatus::Unreadable;
        c.statusDetail = QStringLiteral("The file cannot be read (access denied).");
        return c;
    }
    Header h;
    try {
        h = readHeader(c.absolutePath);
    } catch (const std::exception &e) {
        c.status = EngramStatus::Unreadable;
        c.statusDetail = QStringLiteral("Damaged or unsupported file: %1.").arg(QString::fromUtf8(e.what()));
        return c;
    }
    // Part 2 of a split model that holds only the table works with --ple (5.7.8).
    const bool tableOnly = h.tensors.size() == 1 && h.tensors[0].name == kPleTensorName.toStdString();
    const Json *splitCount = py::get(h.kv, "split.count");
    if (!tableOnly && splitCount && py::toInt(*splitCount).value_or(1) > 1) {
        c.status = EngramStatus::Incompatible;
        c.statusDetail = QStringLiteral("Part of a split engram set (%1 parts); split engram files are not supported.")
                             .arg(py::toInt(*splitCount).value_or(0));
        return c;
    }
    auto sorted = h.tensors;
    std::stable_sort(sorted.begin(), sorted.end(), [](const auto &a, const auto &b) { return a.offset < b.offset; });
    const TensorInfo *table = nullptr;
    qint64 tableBytes = 0;
    for (size_t i = 0; i < sorted.size(); ++i) {
        if (sorted[i].name != kPleTensorName.toStdString())
            continue;
        table = &sorted[i];
        const uint64_t end = i + 1 < sorted.size() ? sorted[i + 1].offset : h.fileSize - std::min(h.fileSize, h.dataStart);
        tableBytes = end > sorted[i].offset ? qint64(end - sorted[i].offset) : 0;
        break;
    }
    if (table == nullptr) {
        c.status = EngramStatus::Incompatible;
        c.statusDetail = QStringLiteral("The file has no %1 tensor.").arg(kPleTensorName);
        return c;
    }
    c.tableBytes = tableBytes;
    c.tableWidth = table->dims.empty() ? 0 : (long long)table->dims[0];
    c.tableRows = table->dims.size() > 1 ? (long long)table->dims[1] : 0;
    const QString tensorQuant = ggmlTypeName(table->type);
    if (!tensorQuant.isEmpty()) {
        c.quantLabel = tensorQuant;
        c.quantFromTensor = true;
    }
    if (c.quantLabel.isEmpty())
        c.quantLabel = QStringLiteral("unknown");

    const long long expected = perLayerWidth(modelMetadata);
    const bool modelKnown = py::truthy(modelMetadata) && !architectureOf(modelMetadata).empty();
    if (expected > 0 && c.tableWidth > 0 && expected != c.tableWidth) {
        c.status = EngramStatus::Incompatible;
        c.statusDetail = QStringLiteral("Per-layer embedding width %1 does not match the model (%2).")
                             .arg(c.tableWidth)
                             .arg(expected);
    } else if (const auto spec = expectedPleTensorSpec(modelMetadata);
               spec && c.tableRows > 0 && !pleDimsCompatible(*spec, c.tableWidth, c.tableRows)) {
        c.status = EngramStatus::Incompatible;
        c.statusDetail = QStringLiteral("Table shape %1 x %2 does not match the model (%3 x %4).")
                             .arg(c.tableWidth)
                             .arg(c.tableRows)
                             .arg(spec->headDim)
                             .arg(spec->rows);
    } else if (expected > 0 && c.tableWidth == expected) {
        c.status = EngramStatus::Compatible;
        c.statusDetail = QStringLiteral("Tensor width %1 matches the model's per-layer embeddings.").arg(expected);
    } else if (modelKnown && expected <= 0) {
        c.status = EngramStatus::Incompatible;
        c.statusDetail = QStringLiteral("The model declares no per-layer embeddings (%1).")
                             .arg(QString::fromStdString(architectureOf(modelMetadata)));
    } else {
        c.status = EngramStatus::Unverified;
        c.statusDetail = QStringLiteral("Compatibility not verified: the model metadata is unavailable.");
    }
    if (c.status == EngramStatus::Compatible && modelEmbedsTable(modelMetadata))
        c.statusDetail += QStringLiteral(" It replaces the table embedded in the model.");
    return c;
}

bool sameEngramFile(const QString &a, const QString &b)
{
#ifdef Q_OS_WIN
    const Qt::CaseSensitivity cs = Qt::CaseInsensitive;
#else
    const Qt::CaseSensitivity cs = Qt::CaseSensitive;
#endif
    auto norm = [](const QString &p) {
        return QDir::cleanPath(QFileInfo(QDir::fromNativeSeparators(p)).absoluteFilePath());
    };
    return norm(a).compare(norm(b), cs) == 0;
}

QStringList engramExtraFiles(const ModelEntry &entry)
{
    return declaresReadLazyTable(entry.metadata) ? entry.folderPleShards : QStringList();
}

void selectEngramFile(ModelEntry &entry, const EngramCandidate &candidate)
{
    const auto automatic = autoPleShard(entry);
    if (automatic && sameEngramFile(*automatic, candidate.absolutePath)) {
        applyPleShardSelection(entry, automatic);
        return;
    }
    applyPleShardSelection(entry, std::nullopt);
    applyEngramSelection(entry, &candidate);
}

EngramOutcome applyEngramChoice(ModelEntry &entry, const EngramScan &scan, bool hasSaved, bool savedNone,
                                const QString &savedRelative, const QString &savedAbsolute, qint64 savedSize)
{
    if (!hasSaved) {
        applyPleShardSelection(entry, autoPleShard(entry));
        return EngramOutcome::Automatic;
    }
    if (savedNone) {
        applyPleShardSelection(entry, std::nullopt);
        return EngramOutcome::None;
    }
    const EngramChoice choice = resolveEngramChoice(scan, false, savedRelative, savedAbsolute, savedSize);
    if (choice.kind == EngramChoice::Candidate && scan.candidates[choice.index].selectable()) {
        selectEngramFile(entry, scan.candidates[choice.index]);
        return EngramOutcome::Selected;
    }
    // The command builder refuses the missing file; nothing is substituted.
    applyPleShardSelection(entry, std::nullopt);
    entry.ple = savedAbsolute.isEmpty() ? QDir(engramModelFolder(entry.path)).filePath(savedRelative) : savedAbsolute;
    return EngramOutcome::Missing;
}

EngramScan scanEngramFiles(const QString &modelPath, const Json &modelMetadata, const QStringList &extraFiles)
{
    EngramScan scan;
    scan.modelPath = modelPath;
    if (modelPath.isEmpty())
        return scan;
    const QString folder = engramModelFolder(modelPath);
    const QDir dir(folder);
    QStringList engramDirs;
    for (const QFileInfo &sub : dir.entryInfoList(QDir::Dirs | QDir::NoDotAndDotDot, QDir::Name))
        if (sub.fileName().compare(QLatin1String("engram"), Qt::CaseInsensitive) == 0)
            engramDirs << sub.absoluteFilePath();
    QSet<QString> canonicalDirs;
    for (const QString &d : engramDirs) {
        QString canon = QFileInfo(d).canonicalFilePath();
        if (canon.isEmpty())
            canon = d;
        if (canonicalDirs.contains(canon))
            continue;
        canonicalDirs.insert(canon);
        scan.folders << d;
    }
    if (scan.folders.size() > 1)
        scan.notes << QStringLiteral("Several engram folders differ only in case (%1); their files are merged.")
                          .arg(scan.folders.join(QStringLiteral(", ")));

    QSet<QString> seenFiles;
    for (const QString &d : scan.folders) {
        const QDir ed(d);
        for (const QFileInfo &fi : ed.entryInfoList(QDir::Files | QDir::Readable | QDir::Hidden | QDir::System, QDir::Name)) {
            const QString lower = fi.fileName().toLower();
            if (!lower.endsWith(QLatin1String(".gguf_file")) && !lower.endsWith(QLatin1String(".gguf")))
                continue;
            QString canon = fi.canonicalFilePath();
            if (canon.isEmpty())
                canon = fi.absoluteFilePath();
            if (seenFiles.contains(canon))
                continue;
            seenFiles.insert(canon);
            scan.candidates << inspectEngramFile(fi.absoluteFilePath(), folder, modelMetadata);
        }
        for (const QFileInfo &fi : ed.entryInfoList(QDir::Files | QDir::Hidden | QDir::System, QDir::Name))
            if (!fi.isReadable()
                && (fi.fileName().endsWith(QLatin1String(".gguf_file"), Qt::CaseInsensitive)
                    || fi.fileName().endsWith(QLatin1String(".gguf"), Qt::CaseInsensitive)))
                scan.notes << QStringLiteral("%1 cannot be read (access denied).").arg(fi.fileName());
    }
    for (const QString &f : extraFiles) {
        const QFileInfo fi(f);
        QString canon = fi.canonicalFilePath();
        if (canon.isEmpty())
            canon = fi.absoluteFilePath();
        if (seenFiles.contains(canon))
            continue;
        seenFiles.insert(canon);
        scan.candidates << inspectEngramFile(fi.absoluteFilePath(), folder, modelMetadata);
    }
    std::stable_sort(scan.candidates.begin(), scan.candidates.end(), [](const auto &a, const auto &b) {
        const int q = QString::compare(a.quantLabel, b.quantLabel, Qt::CaseInsensitive);
        return q != 0 ? q < 0 : QString::compare(a.fileName, b.fileName, Qt::CaseInsensitive) < 0;
    });
    QMap<QString, int> perQuant;
    for (const auto &c : scan.candidates)
        perQuant[c.quantLabel.toUpper()] += 1;
    for (auto &c : scan.candidates) {
        c.displayName = QStringLiteral("%1 – %2").arg(c.quantLabel, formatGiB(c.fileSizeBytes));
        if (perQuant.value(c.quantLabel.toUpper()) > 1 || c.quantLabel == QLatin1String("unknown"))
            c.displayName += QStringLiteral("  (%1)").arg(c.fileName);
    }
    return scan;
}

EngramChoice resolveEngramChoice(const EngramScan &scan, bool savedNone, const QString &savedRelative,
                                 const QString &savedAbsolute, qint64 savedSize)
{
    EngramChoice choice;
    if (savedNone || (savedRelative.isEmpty() && savedAbsolute.isEmpty()))
        return choice;
#ifdef Q_OS_WIN
    const Qt::CaseSensitivity cs = Qt::CaseInsensitive;
#else
    const Qt::CaseSensitivity cs = Qt::CaseSensitive;
#endif
    auto sizeOk = [&](const EngramCandidate &c) { return savedSize <= 0 || c.fileSizeBytes == savedSize; };
    // The Python app stores the bare file name (pass 2).
    const bool nameOnly = savedAbsolute.isEmpty() && !savedRelative.contains(QLatin1Char('/'));
    for (int pass = 0; pass < (nameOnly ? 3 : 2) && choice.kind == EngramChoice::None; ++pass) {
        for (int i = 0; i < scan.candidates.size(); ++i) {
            const auto &c = scan.candidates[i];
            const bool match = pass == 2 ? c.fileName.compare(savedRelative, cs) == 0
                               : pass == 0
                                   ? (!savedRelative.isEmpty() && c.relativePath.compare(savedRelative, cs) == 0)
                                   : (!savedAbsolute.isEmpty()
                                      && QDir::cleanPath(c.absolutePath).compare(QDir::cleanPath(savedAbsolute), cs) == 0);
            if (match && sizeOk(c)) {
                choice.kind = EngramChoice::Candidate;
                choice.index = i;
                break;
            }
        }
    }
    if (choice.kind == EngramChoice::None) {
        choice.kind = EngramChoice::Missing;
        choice.missingName = QFileInfo(savedRelative.isEmpty() ? savedAbsolute : savedRelative).fileName();
    }
    return choice;
}

void applyEngramSelection(ModelEntry &entry, const EngramCandidate *candidate)
{
    Json &md = entry.metadata;
    if (!md.is_object())
        md = Json::object();
    const bool hasBase = md.contains("__ple_base_size__");
    if (!hasBase) {
        if (candidate == nullptr) {
            entry.ple.reset();
            return;
        }
        md["__ple_base_size__"] = int64_t(entry.sizeBytes);
        const Json *lazy = py::get(md, "__read_lazy_tensor_bytes__");
        md["__ple_base_lazy__"] = lazy ? py::toInt(*lazy).value_or(0) : 0;
    }
    const qint64 baseSize = py::toInt(md["__ple_base_size__"]).value_or(entry.sizeBytes);
    const qint64 baseLazy = py::toInt(md["__ple_base_lazy__"]).value_or(0);
    if (candidate == nullptr) {
        entry.ple.reset();
        entry.sizeBytes = baseSize;
        if (baseLazy > 0)
            md["__read_lazy_tensor_bytes__"] = baseLazy;
        else
            md.erase("__read_lazy_tensor_bytes__");
        md.erase("__ple_base_size__");
        md.erase("__ple_base_lazy__");
        md.erase("__ple_file_bytes__");
        return;
    }
    entry.ple = candidate->absolutePath;
    // The selected table replaces the embedded one (llama.cpp overrides the
    // tensor). Without a measurable table, fall back to the file size.
    const qint64 table = candidate->tableBytes > 0 ? candidate->tableBytes : candidate->fileSizeBytes;
    entry.sizeBytes = std::max<qint64>(0, baseSize - baseLazy) + table;
    md["__read_lazy_tensor_bytes__"] = table;
    md["__ple_file_bytes__"] = candidate->fileSizeBytes;
}

} // namespace autotuner::gguf
