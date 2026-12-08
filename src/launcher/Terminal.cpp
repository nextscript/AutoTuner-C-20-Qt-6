// Port of auto_tuner.py's terminal helpers and Python's textwrap.wrap.

#include "launcher/Terminal.h"

#include <QRegularExpression>

#include <atomic>
#include <cstdio>
#include <string>

#ifdef Q_OS_WIN
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <io.h>
#  include <windows.h>
#else
#  include <csignal>
#  include <cerrno>
#  include <sys/ioctl.h>
#  include <unistd.h>
#endif

namespace autotuner::launcher {

namespace {

std::atomic<bool> g_interrupt{false};

#ifdef Q_OS_WIN
BOOL WINAPI consoleHandler(DWORD type)
{
    switch (type) {
    case CTRL_C_EVENT:
    case CTRL_BREAK_EVENT:
    case CTRL_CLOSE_EVENT:
    case CTRL_LOGOFF_EVENT:
    case CTRL_SHUTDOWN_EVENT:
        g_interrupt.store(true);
        return TRUE;
    default:
        return FALSE;
    }
}

bool handleIsConsole(DWORD which)
{
    DWORD mode = 0;
    const HANDLE h = GetStdHandle(which);
    return h != nullptr && h != INVALID_HANDLE_VALUE && GetConsoleMode(h, &mode);
}

void writeHandle(DWORD which, FILE *stream, const QString &text)
{
    if (text.isEmpty())
        return;
    if (handleIsConsole(which)) {
        std::fflush(stream);
        const HANDLE h = GetStdHandle(which);
        const std::wstring w = text.toStdWString();
        DWORD written = 0;
        WriteConsoleW(h, w.data(), DWORD(w.size()), &written, nullptr);
        return;
    }
    const QByteArray bytes = text.toUtf8();
    std::fwrite(bytes.constData(), 1, size_t(bytes.size()), stream);
}
#else
void posixHandler(int)
{
    g_interrupt.store(true);
}

void writeHandle(int, FILE *stream, const QString &text)
{
    const QByteArray bytes = text.toUtf8();
    std::fwrite(bytes.constData(), 1, size_t(bytes.size()), stream);
}
#endif

// str.splitlines() for ASCII text.
QStringList splitLines(const QString &text)
{
    QStringList out;
    QString cur;
    for (qsizetype i = 0; i < text.size(); ++i) {
        const QChar c = text.at(i);
        const ushort u = c.unicode();
        const bool sep = u == '\n' || u == '\r' || u == 0x0b || u == 0x0c || u == 0x1c || u == 0x1d || u == 0x1e
                         || u == 0x85 || u == 0x2028 || u == 0x2029;
        if (!sep) {
            cur += c;
            continue;
        }
        if (u == '\r' && i + 1 < text.size() && text.at(i + 1) == QLatin1Char('\n'))
            ++i;
        out << cur;
        cur.clear();
    }
    if (!cur.isEmpty())
        out << cur;
    return out;
}

} // namespace

QString asciiSafe(const QString &value)
{
    QString out;
    out.reserve(value.size());
    const QList<uint> cps = value.toUcs4();
    for (const uint cp : cps) {
        switch (cp) {
        case 0x2014: // —
        case 0x2013: // –
        case 0x2500: // ─
        case 0x254C: // ╌
            out += QLatin1Char('-');
            continue;
        case 0x2026: out += QStringLiteral("..."); continue;
        case 0x2192: out += QStringLiteral("->"); continue;
        case 0x2190: out += QStringLiteral("<-"); continue;
        case 0x00B7: out += QLatin1Char('/'); continue;
        case 0x26A0: out += QStringLiteral("WARNING:"); continue;
        case 0x1F441: out += QStringLiteral("[V]"); continue;
        case 0x26A1: out += QStringLiteral("[D]"); continue;
        case 0x1F9E0: out += QStringLiteral("[T]"); continue;
        case 0x1F6E0: out += QStringLiteral("[U]"); continue;
        case 0x2550: out += QLatin1Char('='); continue;
        case 0x2248: out += QLatin1Char('~'); continue;          // ≈
        case 0x2264: out += QStringLiteral("<="); continue;      // ≤
        case 0x2265: out += QStringLiteral(">="); continue;      // ≥
        case 0x00D7: out += QLatin1Char('x'); continue;          // ×
        case 0x2713: out += QStringLiteral("OK"); continue;      // ✓
        case 0x2717: out += QLatin1Char('X'); continue;          // ✗
        case 0x2139: out += QStringLiteral("INFO:"); continue;   // ℹ
        case 0x1F4A1: out += QStringLiteral("TIP:"); continue;   // 💡
        default: break;
        }
        if (cp < 0x80) {
            out += QChar(char16_t(cp));
        } else if (cp <= 0xFF) {
            out += QStringLiteral("\\x%1").arg(cp, 2, 16, QLatin1Char('0'));
        } else if (cp <= 0xFFFF) {
            out += QStringLiteral("\\u%1").arg(cp, 4, 16, QLatin1Char('0'));
        } else {
            out += QStringLiteral("\\U%1").arg(cp, 8, 16, QLatin1Char('0'));
        }
    }
    return out;
}

QStringList textWrap(const QString &textIn, int width)
{
    // _munge_whitespace: expand tabs (8) and map whitespace to spaces.
    QString text;
    for (const QChar c : textIn) {
        if (c == QLatin1Char('\t')) {
            const int col = int(text.size() - text.lastIndexOf(QLatin1Char('\n')) - 1);
            text += QString(8 - (col % 8), QLatin1Char(' '));
        } else if (c == QLatin1Char('\n') || c == QLatin1Char('\r') || c == QLatin1Char('\v') || c == QLatin1Char('\f')) {
            text += QLatin1Char(' ');
        } else {
            text += c;
        }
    }
    // TextWrapper.wordsep_re (break_on_hyphens=True)
    static const QRegularExpression wordsep(
        QStringLiteral("([\\t\\n\\x0b\\x0c\\r ]+"
                       "|(?<=[\\w!\"'&.,?])-{2,}(?=\\w)"
                       "|[^\\t\\n\\x0b\\x0c\\r ]+?(?:"
                       "-(?:(?<=[^\\d\\W]{2}-)|(?<=[^\\d\\W]-[^\\d\\W]-))(?=[^\\d\\W]-?[^\\d\\W])"
                       "|(?=[\\t\\n\\x0b\\x0c\\r ]|\\z)"
                       "|(?<=[\\w!\"'&.,?])(?=-{2,}\\w)))"),
        QRegularExpression::UseUnicodePropertiesOption);
    // re.split with a capturing group returns separators and the text between.
    QStringList chunks;
    qsizetype pos = 0;
    for (auto it = wordsep.globalMatch(text); it.hasNext();) {
        const auto m = it.next();
        if (m.capturedStart(0) > pos)
            chunks << text.mid(pos, m.capturedStart(0) - pos);
        if (m.capturedLength(1) > 0)
            chunks << m.captured(1);
        pos = m.capturedEnd(0);
    }
    if (pos < text.size())
        chunks << text.mid(pos);
    QStringList filtered;
    for (const QString &c : chunks)
        if (!c.isEmpty())
            filtered << c;

    // _wrap_chunks
    QStringList lines;
    QStringList rev = filtered;
    std::reverse(rev.begin(), rev.end());
    auto isBlank = [](const QString &s) { return s.trimmed().isEmpty(); };
    while (!rev.isEmpty()) {
        QStringList cur;
        int curLen = 0;
        const int w = width;
        if (isBlank(rev.last()) && !lines.isEmpty())
            rev.removeLast();
        while (!rev.isEmpty()) {
            const int l = int(rev.last().size());
            if (curLen + l <= w) {
                cur << rev.takeLast();
                curLen += l;
            } else {
                break;
            }
        }
        if (!rev.isEmpty() && rev.last().size() > w) {
            // _handle_long_word
            const int spaceLeft = w < 1 ? 1 : w - curLen;
            QString chunk = rev.last();
            int end = spaceLeft;
            if (chunk.size() > spaceLeft) {
                const qsizetype hyphen = chunk.left(spaceLeft).lastIndexOf(QLatin1Char('-'));
                if (hyphen > 0) {
                    bool nonHyphen = false;
                    for (qsizetype k = 0; k < hyphen; ++k)
                        if (chunk.at(k) != QLatin1Char('-'))
                            nonHyphen = true;
                    if (nonHyphen)
                        end = int(hyphen + 1);
                }
            }
            cur << chunk.left(end);
            rev.last() = chunk.mid(end);
            curLen = 0;
            for (const QString &c : cur)
                curLen += int(c.size());
        }
        if (!cur.isEmpty() && isBlank(cur.last())) {
            curLen -= int(cur.last().size());
            cur.removeLast();
        }
        if (!cur.isEmpty())
            lines << cur.join(QString());
    }
    return lines;
}

Console &Console::instance()
{
    static Console c;
    return c;
}

Console::Console()
{
#ifdef Q_OS_WIN
    m_stdoutTty = _isatty(_fileno(stdout)) != 0;
    m_stdinTty = _isatty(_fileno(stdin)) != 0;
#else
    m_stdoutTty = ::isatty(STDOUT_FILENO) != 0;
    m_stdinTty = ::isatty(STDIN_FILENO) != 0;
#endif
}

int Console::columns() const
{
    bool ok = false;
    const int env = qEnvironmentVariable("COLUMNS").trimmed().toInt(&ok);
    if (ok && env > 0)
        return env;
#ifdef Q_OS_WIN
    CONSOLE_SCREEN_BUFFER_INFO info;
    if (GetConsoleScreenBufferInfo(GetStdHandle(STD_OUTPUT_HANDLE), &info)) {
        const int cols = info.srWindow.Right - info.srWindow.Left + 1;
        if (cols > 0)
            return cols;
    }
#else
    winsize ws{};
    if (::ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0)
        return ws.ws_col;
#endif
    return 80;
}

void Console::write(const QString &text)
{
#ifdef Q_OS_WIN
    writeHandle(STD_OUTPUT_HANDLE, stdout, text);
#else
    writeHandle(1, stdout, text);
#endif
}

void Console::writeErr(const QString &text)
{
    std::fflush(stdout);
#ifdef Q_OS_WIN
    writeHandle(STD_ERROR_HANDLE, stderr, text);
#else
    writeHandle(2, stderr, text);
#endif
    std::fflush(stderr);
}

void Console::flush()
{
    std::fflush(stdout);
}

QString Console::input(const QString &prompt)
{
    write(prompt);
    flush();
#ifdef Q_OS_WIN
    if (m_stdinTty) {
        const HANDLE h = GetStdHandle(STD_INPUT_HANDLE);
        DWORD mode = 0;
        if (GetConsoleMode(h, &mode)) {
            std::wstring line;
            wchar_t buf[512];
            for (;;) {
                DWORD read = 0;
                const BOOL ok = ReadConsoleW(h, buf, DWORD(std::size(buf)), &read, nullptr);
                if (takeInterrupt())
                    throw Interrupted();
                if (!ok)
                    throw EndOfInput();
                if (read == 0)
                    throw EndOfInput();
                line.append(buf, read);
                if (!line.empty() && line.back() == L'\n')
                    break;
                if (read == 1 && buf[0] == 0x1A) // Ctrl+Z
                    throw EndOfInput();
            }
            QString s = QString::fromStdWString(line);
            while (s.endsWith(QLatin1Char('\n')) || s.endsWith(QLatin1Char('\r')))
                s.chop(1);
            if (s.startsWith(QChar(0x1A)))
                throw EndOfInput();
            return s;
        }
    }
#endif
    std::string bytes;
    bool any = false;
    for (;;) {
        const int ch = std::fgetc(stdin);
        if (ch == EOF) {
#ifndef Q_OS_WIN
            if (errno == EINTR && takeInterrupt())
                throw Interrupted();
#endif
            if (takeInterrupt())
                throw Interrupted();
            if (!any)
                throw EndOfInput();
            break;
        }
        any = true;
        if (ch == '\n')
            break;
        bytes.push_back(char(ch));
    }
    if (!bytes.empty() && bytes.back() == '\r')
        bytes.pop_back();
    return QString::fromUtf8(bytes);
}

void Console::installInterruptHandler()
{
#ifdef Q_OS_WIN
    SetConsoleCtrlHandler(consoleHandler, TRUE);
#else
    struct sigaction sa {};
    sa.sa_handler = posixHandler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0; // no SA_RESTART: blocking reads return EINTR
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);
    sigaction(SIGHUP, &sa, nullptr);
#endif
}

bool Console::takeInterrupt()
{
    return g_interrupt.exchange(false);
}

bool Console::interruptPending() const
{
    return g_interrupt.load();
}

namespace {

bool windowsVtEnabled()
{
#ifdef Q_OS_WIN
    const HANDLE h = GetStdHandle(STD_OUTPUT_HANDLE);
    DWORD mode = 0;
    if (h == nullptr || h == INVALID_HANDLE_VALUE || !GetConsoleMode(h, &mode))
        return false;
    constexpr DWORD kEnableVt = 0x0004;
    return (mode & kEnableVt) != 0 || SetConsoleMode(h, mode | kEnableVt) != 0;
#else
    return true;
#endif
}

Renderer &rendererStorage()
{
    static Renderer r(true, false);
    return r;
}

} // namespace

Renderer::Renderer(bool plainIn, bool noColor)
{
    Console &c = Console::instance();
    plain = plainIn || !c.stdoutIsTty() || !c.utfCapable();
    width = std::max(20, c.columns());
    ruleWidth = std::min(width, 110);
    color = !plain && !noColor && c.stdoutIsTty()
            && qEnvironmentVariable("TERM").toLower() != QLatin1String("dumb")
            && !qEnvironmentVariableIsSet("NO_COLOR") && windowsVtEnabled();
    line = QString(ruleWidth, plain ? QLatin1Char('-') : QChar(0x2500));
}

QString Renderer::style(const QString &text, const QString &code) const
{
    return color ? QStringLiteral("\x1b[%1m%2\x1b[0m").arg(code, text) : text;
}

QStringList Renderer::lines(const QString &text, int indent) const
{
    const int usable = std::max(8, width - indent);
    QStringList out;
    const QList<uint> cps = text.toUcs4();
    for (qsizetype i = 0; i < cps.size(); i += usable) {
        const auto part = cps.mid(i, usable);
        out << QString::fromUcs4(reinterpret_cast<const char32_t *>(part.constData()), part.size());
    }
    if (out.isEmpty())
        out << QString();
    return out;
}

void Renderer::heading(const QString &text) const
{
    tuiPrint(line);
    for (const QString &l : lines(text))
        tuiPrint(style(QStringLiteral("  ") + l, QStringLiteral("1;36")));
    tuiPrint(line);
}

void Renderer::section(const QString &text) const
{
    tuiPrint();
    for (const QString &l : lines(text))
        tuiPrint(style(QStringLiteral("  ") + l, QStringLiteral("1;35")));
    tuiPrint(style(QStringLiteral("  ") + QString(std::min(ruleWidth - 2, 48), plain ? QLatin1Char('-') : QChar(0x254C)),
                   QStringLiteral("2")));
}

QString Renderer::truncate(const QString &text, int w) const
{
    const QList<uint> cps = text.toUcs4();
    if (cps.size() <= w)
        return text;
    const QString suffix = plain ? QStringLiteral("...") : QString(QChar(0x2026));
    const auto keep = cps.mid(0, std::max<qsizetype>(1, w - suffix.size()));
    return QString::fromUcs4(reinterpret_cast<const char32_t *>(keep.constData()), keep.size()) + suffix;
}

Renderer &renderer()
{
    return rendererStorage();
}

void configureRenderer(bool plain, bool noColor)
{
    rendererStorage() = Renderer(plain, noColor);
}

QString bar()
{
    return rendererStorage().line;
}

namespace {
void tuiPrintImpl(const QString &text, const QString &end, bool toStderr)
{
    Console &c = Console::instance();
    const Renderer &r = renderer();
    const auto emitText = [&](const QString &t) {
        if (toStderr)
            c.writeErr(t);
        else
            c.write(t);
    };
    if (!r.plain) {
        emitText(text + end);
        return;
    }
    const QString safe = asciiSafe(text);
    const int width = std::max(20, r.width);
    QStringList raw = splitLines(safe);
    if (raw.isEmpty())
        raw << QString();
    QStringList out;
    for (const QString &line : raw)
        for (qsizetype i = 0; i < line.size(); i += width)
            out << line.mid(i, width);
    emitText(out.join(QLatin1Char('\n')) + end);
}
} // namespace

void tuiPrint(const QString &text, const QString &end)
{
    tuiPrintImpl(text, end, false);
}

void tuiPrintStderr(const QString &text)
{
    tuiPrintImpl(text, QStringLiteral("\n"), true);
}

void tuiPrintErr(const QString &text)
{
    Console::instance().writeErr(text + QLatin1Char('\n'));
}

} // namespace autotuner::launcher
