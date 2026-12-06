#pragma once
// The subset of Python's argparse that auto_tuner.py uses: optional
// arguments only (store, store_true, append, nargs='?', choices, int type,
// help, version), unique-prefix abbreviations, "--opt=value", short options
// with attached values, argparse's error messages and HelpFormatter layout.

#include <QList>
#include <QMap>
#include <QString>
#include <QStringList>
#include <QVariant>

#include <optional>
#include <stdexcept>

namespace autotuner::launcher {

struct ArgOption {
    enum class Kind { Store, StoreTrue, Append, Help, Version };
    QStringList optionStrings;
    QString dest;
    Kind kind = Kind::Store;
    bool intType = false;
    bool floatType = false;     // type=float
    bool optionalValue = false; // nargs='?'
    QVariant constValue;        // value for nargs='?' without an argument
    QVariant defaultValue;      // QVariant() == None
    QStringList choices;
    QString metavar;
    QString help;
    QString version;
};

// argparse's exit paths: error (status 2, message on stderr after usage),
// --help / --version (status 0, text on stdout).
struct ArgExit : std::runtime_error {
    ArgExit(int statusIn, QString stdoutTextIn, QString stderrTextIn)
        : std::runtime_error("argparse exit"), status(statusIn), stdoutText(std::move(stdoutTextIn)),
          stderrText(std::move(stderrTextIn))
    {
    }
    int status;
    QString stdoutText;
    QString stderrText;
};

class ArgParser {
public:
    ArgParser(QString prog, QString description, QString epilog);
    void add(const ArgOption &option);
    // Throws ArgExit.
    QMap<QString, QVariant> parse(const QStringList &args) const;

    QString formatUsage(int columns) const; // "usage: ...\n"
    QString formatHelp(int columns) const;

private:
    QString usageBody(int width) const;
    [[noreturn]] void error(const QString &message) const;

    QString m_prog;
    QString m_description;
    QString m_epilog;
    QList<ArgOption> m_options;
};

// repr(str) for argparse messages.
QString pyStrRepr(const QString &s);

} // namespace autotuner::launcher
