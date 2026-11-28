#include "core/PyCompat.h"

#include <QList>
#include <QString>

#ifdef Q_OS_WIN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <cstdlib>

#if defined(__APPLE__)
// Apple's libc++ provides floating-point from_chars/to_chars only from
// macOS 26 / 13.3; the C library with the "C" locale gives the same results.
#include <xlocale.h>
#define AUTOTUNER_NO_FP_CHARCONV 1
#endif
#include <cmath>
#include <iterator>
#include <limits>

namespace autotuner::py {

namespace {

bool isPySpace(char c)
{
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

std::string trimAscii(const std::string &text)
{
    size_t a = 0;
    size_t b = text.size();
    while (a < b && isPySpace(text[a]))
        ++a;
    while (b > a && isPySpace(text[b - 1]))
        --b;
    return text.substr(a, b - a);
}

// Python int("...") accepts optional sign, decimal digits and single
// underscores between digits, surrounded by whitespace.
std::optional<long long> parseIntString(const std::string &raw)
{
    std::string t = trimAscii(raw);
    if (t.empty())
        return std::nullopt;
    bool negative = false;
    size_t i = 0;
    if (t[0] == '+' || t[0] == '-') {
        negative = t[0] == '-';
        i = 1;
    }
    if (i >= t.size())
        return std::nullopt;
    std::string digits;
    bool lastUnderscore = true; // forbid a leading underscore
    for (; i < t.size(); ++i) {
        const char c = t[i];
        if (c >= '0' && c <= '9') {
            digits.push_back(c);
            lastUnderscore = false;
        } else if (c == '_' && !lastUnderscore) {
            lastUnderscore = true;
        } else {
            return std::nullopt;
        }
    }
    if (lastUnderscore || digits.empty())
        return std::nullopt;
    unsigned long long magnitude = 0;
    auto [ptr, ec] = std::from_chars(digits.data(), digits.data() + digits.size(), magnitude);
    if (ec == std::errc::result_out_of_range)
        return negative ? std::numeric_limits<long long>::min() : std::numeric_limits<long long>::max();
    if (ec != std::errc() || ptr != digits.data() + digits.size())
        return std::nullopt;
    if (negative) {
        if (magnitude > static_cast<unsigned long long>(std::numeric_limits<long long>::max()) + 1ULL)
            return std::numeric_limits<long long>::min();
        return static_cast<long long>(0ULL - magnitude);
    }
    if (magnitude > static_cast<unsigned long long>(std::numeric_limits<long long>::max()))
        return std::numeric_limits<long long>::max();
    return static_cast<long long>(magnitude);
}

std::optional<double> parseFloatString(const std::string &raw)
{
    std::string t = lower(trimAscii(raw));
    if (t.empty())
        return std::nullopt;
    std::string body = t;
    double sign = 1.0;
    if (body[0] == '+' || body[0] == '-') {
        sign = body[0] == '-' ? -1.0 : 1.0;
        body = body.substr(1);
    }
    if (body == "inf" || body == "infinity")
        return sign * std::numeric_limits<double>::infinity();
    if (body == "nan")
        return std::numeric_limits<double>::quiet_NaN();
    std::string cleaned;
    char prev = 0;
    for (char c : t) {
        if (c == '_') {
            if (!(prev >= '0' && prev <= '9'))
                return std::nullopt;
            prev = c;
            continue;
        }
        if (prev == '_' && !(c >= '0' && c <= '9'))
            return std::nullopt;
        cleaned.push_back(c);
        prev = c;
    }
    if (prev == '_')
        return std::nullopt;
    if (!cleaned.empty() && cleaned[0] == '+')
        cleaned.erase(0, 1);
    double value = 0.0;
#ifdef AUTOTUNER_NO_FP_CHARCONV
    // from_chars(general) semantics: no whitespace, no hex, the whole string.
    if (cleaned.empty() || cleaned.find_first_of("xX \t\n\r\f\v") != std::string::npos)
        return std::nullopt;
    char *end = nullptr;
    value = strtod_l(cleaned.c_str(), &end, LC_C_LOCALE);
    if (end != cleaned.c_str() + cleaned.size())
        return std::nullopt;
#else
    auto [ptr, ec] = std::from_chars(cleaned.data(), cleaned.data() + cleaned.size(), value);
    if (ec != std::errc() || ptr != cleaned.data() + cleaned.size())
        return std::nullopt;
#endif
    return value;
}

std::string reprFloat(double value)
{
    if (std::isnan(value))
        return "nan";
    if (std::isinf(value))
        return value > 0 ? "inf" : "-inf";
    // CPython float_repr: shortest round-trip digits, then fixed notation for
    // decimal exponents -4 <= exp < 16 and "d.ddde+XX" otherwise.
    char buffer[64];
#ifdef AUTOTUNER_NO_FP_CHARCONV
    // Shortest round-trip: the first precision whose decimal form parses back
    // to the same double (to_chars' shortest scientific form).
    std::string sci;
    for (int precision = 0; precision <= 17; ++precision) {
        const int n = snprintf_l(buffer, sizeof(buffer), LC_C_LOCALE, "%.*e", precision, value);
        if (n <= 0 || n >= int(sizeof(buffer)))
            return "nan";
        if (strtod_l(buffer, nullptr, LC_C_LOCALE) == value || precision == 17) {
            sci.assign(buffer, size_t(n));
            break;
        }
    }
#else
    auto [ptr, ec] = std::to_chars(buffer, buffer + sizeof(buffer), value, std::chars_format::scientific);
    if (ec != std::errc())
        return "nan";
    const std::string sci(buffer, ptr);
#endif
    const size_t ePos = sci.find('e');
    std::string mantissa = sci.substr(0, ePos);
    const int exp = std::stoi(sci.substr(ePos + 1));
    const bool negative = !mantissa.empty() && mantissa[0] == '-';
    if (negative)
        mantissa.erase(0, 1);
    std::string digits;
    for (const char c : mantissa)
        if (c != '.')
            digits += c;
    std::string out;
    if (-4 <= exp && exp < 16) {
        if (exp < 0) {
            out = "0." + std::string(size_t(-exp - 1), '0') + digits;
        } else if (size_t(exp) + 1 >= digits.size()) {
            out = digits + std::string(size_t(exp) + 1 - digits.size(), '0') + ".0";
        } else {
            out = digits.substr(0, size_t(exp) + 1) + "." + digits.substr(size_t(exp) + 1);
        }
    } else {
        out = digits.substr(0, 1);
        if (digits.size() > 1)
            out += "." + digits.substr(1);
        const int absExp = exp < 0 ? -exp : exp;
        out += std::string(exp < 0 ? "e-" : "e+") + (absExp < 10 ? "0" : "") + std::to_string(absExp);
    }
    return negative ? "-" + out : out;
}

} // namespace

std::string repr(double value)
{
    return reprFloat(value);
}

std::optional<long long> toInt(const Json &value)
{
    switch (value.type()) {
    case Json::value_t::boolean:
        return value.get<bool>() ? 1 : 0;
    case Json::value_t::number_integer:
        return value.get<long long>();
    case Json::value_t::number_unsigned: {
        const auto u = value.get<unsigned long long>();
        if (u > static_cast<unsigned long long>(std::numeric_limits<long long>::max()))
            return std::numeric_limits<long long>::max();
        return static_cast<long long>(u);
    }
    case Json::value_t::number_float: {
        const double d = value.get<double>();
        if (!std::isfinite(d))
            return std::nullopt;
        const double t = std::trunc(d);
        if (t >= 9.2233720368547758e18)
            return std::numeric_limits<long long>::max();
        if (t <= -9.2233720368547758e18)
            return std::numeric_limits<long long>::min();
        return static_cast<long long>(t);
    }
    case Json::value_t::string:
        return parseIntString(value.get_ref<const std::string &>());
    default:
        return std::nullopt;
    }
}

std::optional<double> toFloat(const Json &value)
{
    switch (value.type()) {
    case Json::value_t::boolean:
        return value.get<bool>() ? 1.0 : 0.0;
    case Json::value_t::number_integer:
        return static_cast<double>(value.get<long long>());
    case Json::value_t::number_unsigned:
        return static_cast<double>(value.get<unsigned long long>());
    case Json::value_t::number_float:
        return value.get<double>();
    case Json::value_t::string:
        return parseFloatString(value.get_ref<const std::string &>());
    default:
        return std::nullopt;
    }
}

bool truthy(const Json &value)
{
    switch (value.type()) {
    case Json::value_t::null:
    case Json::value_t::discarded:
        return false;
    case Json::value_t::boolean:
        return value.get<bool>();
    case Json::value_t::number_integer:
        return value.get<long long>() != 0;
    case Json::value_t::number_unsigned:
        return value.get<unsigned long long>() != 0;
    case Json::value_t::number_float:
        return value.get<double>() != 0.0;
    case Json::value_t::string:
        return !value.get_ref<const std::string &>().empty();
    case Json::value_t::array:
    case Json::value_t::object:
    case Json::value_t::binary:
        return !value.empty();
    }
    return false;
}

std::string str(const Json &value)
{
    switch (value.type()) {
    case Json::value_t::null:
        return "None";
    case Json::value_t::boolean:
        return value.get<bool>() ? "True" : "False";
    case Json::value_t::number_integer:
        return std::to_string(value.get<long long>());
    case Json::value_t::number_unsigned:
        return std::to_string(value.get<unsigned long long>());
    case Json::value_t::number_float:
        return reprFloat(value.get<double>());
    case Json::value_t::string:
        return value.get<std::string>();
    default:
        return value.dump();
    }
}

std::string strOrEmpty(const Json &value)
{
    return truthy(value) ? str(value) : std::string();
}

const Json *get(const Json &object, const std::string &key)
{
    if (!object.is_object())
        return nullptr;
    auto it = object.find(key);
    return it == object.end() ? nullptr : &*it;
}

bool isNone(const Json *value)
{
    return value == nullptr || value->is_null();
}

bool contains(const Json &object, const std::string &key)
{
    return object.is_object() && object.contains(key);
}

std::optional<long long> intOr(const Json &object, const std::string &key, long long dflt)
{
    const Json *v = get(object, key);
    if (v == nullptr || !truthy(*v))
        return dflt;
    return toInt(*v);
}

std::string lower(const std::string &text)
{
    bool ascii = true;
    for (unsigned char c : text) {
        if (c >= 0x80) {
            ascii = false;
            break;
        }
    }
    if (ascii) {
        std::string out = text;
        for (char &c : out)
            if (c >= 'A' && c <= 'Z')
                c = char(c - 'A' + 'a');
        return out;
    }
    return s(q(text).toLower());
}

std::string strip(const std::string &text)
{
    return s(q(text).trimmed());
}

bool endsWith(const std::string &text, const std::string &suffix)
{
    return text.size() >= suffix.size() && text.compare(text.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool startsWith(const std::string &text, const std::string &prefix)
{
    return text.size() >= prefix.size() && text.compare(0, prefix.size(), prefix) == 0;
}

namespace {

struct CaseFoldEntry {
    char32_t cp;
    char32_t fold[3];
};

constexpr CaseFoldEntry kCaseFold[] = {
#include "core/CaseFoldTable.inc"
};

bool reprPrintable(char32_t c)
{
    if (c == U' ')
        return true;
    if (c < 0x20 || c == 0x7f)
        return false;
    if (c < 0x7f)
        return true;
    switch (QChar::category(c)) {
    case QChar::Other_Control:
    case QChar::Other_Format:
    case QChar::Other_Surrogate:
    case QChar::Other_PrivateUse:
    case QChar::Other_NotAssigned:
    case QChar::Separator_Line:
    case QChar::Separator_Paragraph:
    case QChar::Separator_Space:
        return false;
    default:
        return true;
    }
}

std::string reprString(const std::string &utf8)
{
    const QString text = q(utf8);
    const bool hasSingle = text.contains(QLatin1Char('\''));
    const bool hasDouble = text.contains(QLatin1Char('"'));
    const char32_t quote = hasSingle && !hasDouble ? U'"' : U'\'';
    QString out{QChar(char16_t(quote))};
    for (char32_t c : text.toUcs4()) {
        if (c == quote || c == U'\\') {
            out += QLatin1Char('\\');
            out += QChar(char16_t(c));
        } else if (c == U'\t') {
            out += QStringLiteral("\\t");
        } else if (c == U'\n') {
            out += QStringLiteral("\\n");
        } else if (c == U'\r') {
            out += QStringLiteral("\\r");
        } else if (!reprPrintable(c)) {
            if (c < 0x100)
                out += QStringLiteral("\\x%1").arg(uint(c), 2, 16, QLatin1Char('0'));
            else if (c < 0x10000)
                out += QStringLiteral("\\u%1").arg(uint(c), 4, 16, QLatin1Char('0'));
            else
                out += QStringLiteral("\\U%1").arg(uint(c), 8, 16, QLatin1Char('0'));
        } else {
            const char32_t one[] = {c};
            out += QString::fromUcs4(one, 1);
        }
    }
    out += QChar(quote);
    return s(out);
}

} // namespace

std::string repr(const Json &value)
{
    switch (value.type()) {
    case Json::value_t::string:
        return reprString(value.get<std::string>());
    case Json::value_t::array: {
        std::string out = "[";
        bool first = true;
        for (const Json &item : value) {
            if (!first)
                out += ", ";
            first = false;
            out += repr(item);
        }
        return out + "]";
    }
    case Json::value_t::object: {
        std::string out = "{";
        bool first = true;
        for (auto it = value.begin(); it != value.end(); ++it) {
            if (!first)
                out += ", ";
            first = false;
            out += reprString(it.key()) + ": " + repr(it.value());
        }
        return out + "}";
    }
    default:
        return str(value);
    }
}

std::string strFull(const Json &value)
{
    return value.is_array() || value.is_object() ? repr(value) : str(value);
}

std::string strFullOrEmpty(const Json &value)
{
    return truthy(value) ? strFull(value) : std::string();
}

QString casefold(const QString &text)
{
    bool ascii = true;
    for (QChar c : text) {
        if (c.unicode() >= 0x80) {
            ascii = false;
            break;
        }
    }
    if (ascii)
        return text.toLower();
    QList<char32_t> out;
    out.reserve(text.size());
    for (char32_t c : text.toUcs4()) {
        const auto *end = std::end(kCaseFold);
        const auto *it = std::lower_bound(std::begin(kCaseFold), end, c,
                                          [](const CaseFoldEntry &e, char32_t v) { return e.cp < v; });
        if (it != end && it->cp == c) {
            for (char32_t f : it->fold)
                if (f != 0)
                    out.push_back(f);
        } else {
            out.push_back(c);
        }
    }
    return QString::fromUcs4(out.constData(), out.size());
}

bool less(const QString &a, const QString &b)
{
    const qsizetype n = std::min(a.size(), b.size());
    for (qsizetype i = 0; i < n; ++i) {
        const QChar x = a[i];
        const QChar y = b[i];
        if (x == y)
            continue;
        // Surrogates (U+D800..DFFF) encode code points above U+FFFF and must
        // sort after every BMP code point, unlike their raw UTF-16 value.
        const auto key = [](QChar c) { return c.isSurrogate() ? 0x10000u + c.unicode() : uint(c.unicode()); };
        return key(x) < key(y);
    }
    return a.size() < b.size();
}

QString htmlEscape(const QString &text)
{
    QString out;
    out.reserve(text.size() + text.size() / 8);
    for (QChar c : text) {
        switch (c.unicode()) {
        case '&':
            out += QStringLiteral("&amp;");
            break;
        case '<':
            out += QStringLiteral("&lt;");
            break;
        case '>':
            out += QStringLiteral("&gt;");
            break;
        case '"':
            out += QStringLiteral("&quot;");
            break;
        case '\'':
            out += QStringLiteral("&#x27;");
            break;
        default:
            out += c;
        }
    }
    return out;
}

QStringList splitlines(const QString &text)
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

QString pyWinErrorText(unsigned long code)
{
#ifdef Q_OS_WIN
    wchar_t *buf = nullptr;
    const DWORD n = FormatMessageW(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM
                                       | FORMAT_MESSAGE_IGNORE_INSERTS,
                                   nullptr, DWORD(code), 0, reinterpret_cast<LPWSTR>(&buf), 0, nullptr);
    QString text = n > 0 && buf ? QString::fromWCharArray(buf, int(n)) : QString();
    if (buf)
        LocalFree(buf);
    // CPython: "remove trailing cr/lf and dots".
    while (!text.isEmpty() && (text.back().unicode() <= u' ' || text.back() == QLatin1Char('.')))
        text.chop(1);
    return QStringLiteral("[WinError %1] %2").arg(code).arg(text);
#else
    return QStringLiteral("[WinError %1]").arg(code);
#endif
}

QString pyMissingProgramError(const QString &program)
{
#ifdef Q_OS_WIN
    Q_UNUSED(program);
    return pyWinErrorText(2); // ERROR_FILE_NOT_FOUND
#else
    return QStringLiteral("[Errno 2] No such file or directory: %1").arg(q(reprString(s(program))));
#endif
}

qsizetype codePointCount(const QString &text)
{
    qsizetype n = 0;
    for (qsizetype i = 0; i < text.size(); ++i) {
        if (text[i].isHighSurrogate() && i + 1 < text.size() && text[i + 1].isLowSurrogate())
            ++i;
        ++n;
    }
    return n;
}

QString decodeUtf8Replace(const char *data, qsizetype size)
{
    const auto *b = reinterpret_cast<const unsigned char *>(data);
    QString out;
    out.reserve(size);
    qsizetype i = 0;
    while (i < size) {
        const unsigned c = b[i];
        if (c < 0x80) {
            out += QChar(char16_t(c));
            ++i;
            continue;
        }
        int need = 0;
        unsigned lo = 0x80, hi = 0xBF, cp = 0;
        if (c >= 0xC2 && c <= 0xDF) {
            need = 1;
            cp = c & 0x1F;
        } else if (c >= 0xE0 && c <= 0xEF) {
            need = 2;
            cp = c & 0x0F;
            if (c == 0xE0)
                lo = 0xA0;
            else if (c == 0xED)
                hi = 0x9F;
        } else if (c >= 0xF0 && c <= 0xF4) {
            need = 3;
            cp = c & 0x07;
            if (c == 0xF0)
                lo = 0x90;
            else if (c == 0xF4)
                hi = 0x8F;
        } else {
            out += QChar(char16_t(0xFFFD));
            ++i;
            continue;
        }
        qsizetype j = i + 1;
        bool ok = true;
        for (int k = 0; k < need; ++k, ++j) {
            const unsigned unit = j < size ? b[j] : 0u;
            if (j >= size || unit < lo || unit > hi) {
                ok = false;
                break;
            }
            cp = (cp << 6) | (unit & 0x3F);
            lo = 0x80;
            hi = 0xBF;
        }
        if (!ok) {
            out += QChar(char16_t(0xFFFD));
            i = j; // the offending byte starts the next sequence
            continue;
        }
        const char32_t ucs = char32_t(cp);
        out += QString::fromUcs4(&ucs, 1);
        i = j;
    }
    return out;
}

} // namespace autotuner::py
