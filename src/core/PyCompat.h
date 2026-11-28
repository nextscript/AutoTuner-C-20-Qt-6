#pragma once
// Helpers that reproduce the exact Python coercion semantics the original
// AutoTuner code relies on (int(x), float(x), bool(x), str(x or "")).
// Metadata and YAML values are represented as nlohmann::ordered_json because
// Python dicts preserve insertion order and several detection rules take the
// *first* matching key.

#include <nlohmann/json.hpp>

#include <QByteArray>
#include <QString>
#include <QStringList>

#include <optional>
#include <string>

namespace autotuner {

using Json = nlohmann::ordered_json;

namespace py {

// Python int(value); nullopt where Python raises TypeError/ValueError.
std::optional<long long> toInt(const Json &value);
// Python float(value); nullopt where Python raises.
std::optional<double> toFloat(const Json &value);
// Python truthiness.
bool truthy(const Json &value);
// Python str(value) for the scalar types we encounter.
std::string str(const Json &value);
// Python repr(float) / str(float): shortest round-trip form.
std::string repr(double value);
// Python `str(value or "")`.
std::string strOrEmpty(const Json &value);
// dict.get(key) -> pointer or nullptr (missing). A present JSON null is
// returned as a pointer to null, just like Python returns None for a key
// whose value is None; callers use isNone() to treat both alike.
const Json *get(const Json &object, const std::string &key);
// A pointer into a temporary would dangle immediately: forbid it at compile time.
const Json *get(const Json &&object, const std::string &key) = delete;
bool isNone(const Json *value);
bool contains(const Json &object, const std::string &key);

// Python `int(md.get(key, dflt) or dflt)` with failure -> nullopt.
std::optional<long long> intOr(const Json &object, const std::string &key, long long dflt);

// Python str.lower()/strip() on UTF-8 text.
std::string lower(const std::string &text);
std::string strip(const std::string &text);
bool endsWith(const std::string &text, const std::string &suffix);
bool startsWith(const std::string &text, const std::string &prefix);

// Python repr(value): strings quoted like Python, lists/dicts as [..]/{..}.
std::string repr(const Json &value);
// Python str(value) including lists and dicts (rendered via repr()).
std::string strFull(const Json &value);
// Python `str(value or "")` including lists and dicts.
std::string strFullOrEmpty(const Json &value);
// Python str.casefold() (full Unicode case folding, table from Python 3.13).
QString casefold(const QString &text);
// Python `a < b` on str: compares code points, not UTF-16 units.
bool less(const QString &a, const QString &b);
// Python html.escape(text, quote=True).
QString htmlEscape(const QString &text);
// Python str.splitlines() (all Unicode line boundaries, CRLF as one).
QStringList splitlines(const QString &text);
// Python bytes.decode("utf-8", errors="replace"): one U+FFFD per maximal
// invalid subpart (Qt's decoder emits one per byte).
QString decodeUtf8Replace(const char *data, qsizetype size);
inline QString decodeUtf8Replace(const QByteArray &bytes) { return decodeUtf8Replace(bytes.constData(), bytes.size()); }
// str(FileNotFoundError) raised by subprocess.Popen for a missing program:
// Windows "[WinError 2] <system text>", POSIX "[Errno 2] No such file or
// directory: '<path>'".
QString pyMissingProgramError(const QString &program);
// Python's "[WinError N] <FormatMessage text>" (trailing dots/space removed).
QString pyWinErrorText(unsigned long code);
// Python len(str): number of code points.
qsizetype codePointCount(const QString &text);

inline QString q(const std::string &s) { return QString::fromUtf8(s.data(), qsizetype(s.size())); }
inline std::string s(const QString &q) { return q.toUtf8().toStdString(); }

} // namespace py
} // namespace autotuner
