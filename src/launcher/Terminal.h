#pragma once
// Terminal presentation for the native launcher: auto_tuner._ascii_safe,
// _tui_print, _TerminalRenderer, input()/EOFError semantics, and a port of
// Python's textwrap.wrap (used by the argparse help formatter).

#include <QString>
#include <QStringList>

#include <stdexcept>

namespace autotuner::launcher {

// Python KeyboardInterrupt (Ctrl+C while reading input or waiting).
struct Interrupted : std::runtime_error {
    Interrupted() : std::runtime_error("KeyboardInterrupt") {}
};
// Python EOFError from input().
struct EndOfInput : std::runtime_error {
    EndOfInput() : std::runtime_error("EOFError") {}
};

QString asciiSafe(const QString &value);

// textwrap.wrap(text, width) with the default options argparse relies on
// (break_long_words, break_on_hyphens, drop_whitespace, expand tabs).
QStringList textWrap(const QString &text, int width);

class Console {
public:
    static Console &instance();

    bool stdoutIsTty() const { return m_stdoutTty; }
    bool stdinIsTty() const { return m_stdinTty; }
    // sys.stdout.encoding is utf-8 capable (always true for a console here).
    bool utfCapable() const { return m_stdoutTty; }
    // shutil.get_terminal_size(fallback=(80, 24)).columns
    int columns() const;

    void write(const QString &text);    // raw stdout
    void writeErr(const QString &text); // raw stderr
    void flush();
    // builtins.input(prompt): prompt to stdout, one line from stdin without
    // the newline. Throws EndOfInput / Interrupted.
    QString input(const QString &prompt);

    // Ctrl+C / console close handling shared with the process launcher.
    void installInterruptHandler();
    bool takeInterrupt(); // returns and clears the pending Ctrl+C flag
    bool interruptPending() const;

private:
    Console();
    bool m_stdoutTty = false;
    bool m_stdinTty = false;
};

class Renderer {
public:
    Renderer(bool plain = true, bool noColor = false);

    bool plain = true;
    bool color = false;
    int width = 80;
    int ruleWidth = 80;
    QString line;

    QString style(const QString &text, const QString &code) const;
    QStringList lines(const QString &text, int indent = 2) const;
    void heading(const QString &text) const;
    void section(const QString &text) const;
    QString truncate(const QString &text, int width) const;
};

// Process-wide renderer used by tuiPrint (auto_tuner._RENDERER).
Renderer &renderer();
void configureRenderer(bool plain, bool noColor);
QString bar(); // _BAR

// auto_tuner's print(): ASCII-normalised and hard-wrapped in plain mode.
void tuiPrint(const QString &text = QString(), const QString &end = QStringLiteral("\n"));
void tuiPrintErr(const QString &text);
// _tui_print(..., file=sys.stderr): ASCII-normalized and hard-wrapped in plain mode.
void tuiPrintStderr(const QString &text);

} // namespace autotuner::launcher
