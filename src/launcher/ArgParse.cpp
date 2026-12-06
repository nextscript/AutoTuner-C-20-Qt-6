// Port of the argparse behaviour auto_tuner.py relies on (CPython 3.13).

#include "launcher/ArgParse.h"

#include "core/PyCompat.h"
#include "launcher/Terminal.h"

#include <QRegularExpression>

namespace autotuner::launcher {

namespace {

bool looksNegativeNumber(const QString &s)
{
    static const QRegularExpression re(QStringLiteral("^-\\d+$|^-\\d*\\.\\d+$"));
    return re.match(s).hasMatch();
}

QString defaultMetavar(const ArgOption &o)
{
    if (!o.metavar.isEmpty())
        return o.metavar;
    if (!o.choices.isEmpty())
        return QLatin1Char('{') + o.choices.join(QLatin1Char(',')) + QLatin1Char('}');
    return o.dest.toUpper();
}

bool takesValue(const ArgOption &o)
{
    return o.kind == ArgOption::Kind::Store || o.kind == ArgOption::Kind::Append;
}

QString argName(const ArgOption &o)
{
    return o.optionStrings.join(QLatin1Char('/'));
}

// HelpFormatter._format_args for one option
QString formatArgs(const ArgOption &o)
{
    const QString mv = defaultMetavar(o);
    return o.optionalValue ? QStringLiteral("[%1]").arg(mv) : mv;
}

QString usagePart(const ArgOption &o)
{
    const QString opt = o.optionStrings.first();
    if (!takesValue(o))
        return QStringLiteral("[%1]").arg(opt);
    return QStringLiteral("[%1 %2]").arg(opt, formatArgs(o));
}

QString invocation(const ArgOption &o)
{
    if (!takesValue(o))
        return o.optionStrings.join(QStringLiteral(", "));
    // Python 3.13 argparse: "-s, --long ARGS" (the metavar is shown once).
    return o.optionStrings.join(QStringLiteral(", ")) + QLatin1Char(' ') + formatArgs(o);
}

QString collapseWhitespace(const QString &s)
{
    static const QRegularExpression ws(QStringLiteral("\\s+"));
    QString out = s;
    out.replace(ws, QStringLiteral(" "));
    return out.trimmed();
}

} // namespace

QString pyStrRepr(const QString &s)
{
    const bool useDouble = s.contains(QLatin1Char('\'')) && !s.contains(QLatin1Char('"'));
    const QChar quote = useDouble ? QLatin1Char('"') : QLatin1Char('\'');
    QString out(quote);
    for (const QChar c : s) {
        if (c == QLatin1Char('\\'))
            out += QStringLiteral("\\\\");
        else if (c == quote)
            out += QLatin1Char('\\') + c;
        else if (c == QLatin1Char('\n'))
            out += QStringLiteral("\\n");
        else if (c == QLatin1Char('\r'))
            out += QStringLiteral("\\r");
        else if (c == QLatin1Char('\t'))
            out += QStringLiteral("\\t");
        else if (c.unicode() < 0x20 || c.unicode() == 0x7f)
            out += QStringLiteral("\\x%1").arg(uint(c.unicode()), 2, 16, QLatin1Char('0'));
        else
            out += c;
    }
    return out + quote;
}

ArgParser::ArgParser(QString prog, QString description, QString epilog)
    : m_prog(std::move(prog)), m_description(std::move(description)), m_epilog(std::move(epilog))
{
    ArgOption help;
    help.optionStrings = {QStringLiteral("-h"), QStringLiteral("--help")};
    help.dest = QStringLiteral("help");
    help.kind = ArgOption::Kind::Help;
    help.help = QStringLiteral("show this help message and exit");
    m_options << help;
}

void ArgParser::add(const ArgOption &option)
{
    m_options << option;
}

QString ArgParser::usageBody(int textWidth) const
{
    const QString prefix = QStringLiteral("usage: ");
    QStringList parts;
    for (const ArgOption &o : m_options)
        parts << usagePart(o);
    const QString usage = m_prog + QLatin1Char(' ') + parts.join(QLatin1Char(' '));
    if (prefix.size() + usage.size() <= textWidth)
        return usage;
    // get_lines([prog] + opt_parts, indent, prefix)
    QStringList all{m_prog};
    all << parts;
    auto getLines = [&](const QStringList &items, const QString &indent, bool withPrefix) {
        QStringList lines;
        QStringList line;
        const int indentLength = int(indent.size());
        int lineLen = withPrefix ? int(prefix.size()) - 1 : indentLength - 1;
        for (const QString &part : items) {
            if (lineLen + 1 + part.size() > textWidth && !line.isEmpty()) {
                lines << indent + line.join(QLatin1Char(' '));
                line.clear();
                lineLen = indentLength - 1;
            }
            line << part;
            lineLen += int(part.size()) + 1;
        }
        if (!line.isEmpty())
            lines << indent + line.join(QLatin1Char(' '));
        if (withPrefix && !lines.isEmpty())
            lines[0] = lines[0].mid(indent.size());
        return lines;
    };
    QStringList lines;
    if (prefix.size() + m_prog.size() <= 0.75 * textWidth) {
        const QString indent(prefix.size() + m_prog.size() + 1, QLatin1Char(' '));
        lines = getLines(all, indent, true);
    } else {
        const QString indent(prefix.size(), QLatin1Char(' '));
        lines = getLines(all, indent, true);
    }
    return lines.join(QLatin1Char('\n'));
}

QString ArgParser::formatUsage(int columns) const
{
    const int width = columns - 2;
    return QStringLiteral("usage: ") + usageBody(width) + QLatin1Char('\n');
}

QString ArgParser::formatHelp(int columns) const
{
    const int width = columns - 2;
    const int maxHelpPosition = std::min(24, std::max(width - 20, 4));
    QString out = QStringLiteral("usage: ") + usageBody(width) + QStringLiteral("\n\n");
    if (!m_description.isEmpty())
        out += textWrap(collapseWhitespace(m_description), width).join(QLatin1Char('\n')) + QStringLiteral("\n\n");
    out += QStringLiteral("options:\n");
    int actionMaxLength = 0;
    for (const ArgOption &o : m_options)
        actionMaxLength = std::max(actionMaxLength, int(invocation(o).size()) + 2);
    const int helpPosition = std::min(actionMaxLength + 2, maxHelpPosition);
    const int helpWidth = std::max(width - helpPosition, 11);
    const int actionWidth = helpPosition - 2 - 2;
    for (const ArgOption &o : m_options) {
        const QString header = invocation(o);
        const QStringList helpLines = o.help.isEmpty() ? QStringList() : textWrap(collapseWhitespace(o.help), helpWidth);
        QString first;
        bool sameLine = false;
        if (o.help.isEmpty()) {
            first = QStringLiteral("  ") + header + QLatin1Char('\n');
        } else if (header.size() <= actionWidth) {
            first = QStringLiteral("  ") + header.leftJustified(actionWidth, QLatin1Char(' ')) + QStringLiteral("  ");
            sameLine = true;
        } else {
            first = QStringLiteral("  ") + header + QLatin1Char('\n');
        }
        out += first;
        for (int i = 0; i < helpLines.size(); ++i) {
            if (i == 0 && sameLine)
                out += helpLines[i] + QLatin1Char('\n');
            else
                out += QString(helpPosition, QLatin1Char(' ')) + helpLines[i] + QLatin1Char('\n');
        }
    }
    if (!m_epilog.isEmpty())
        out += QLatin1Char('\n') + textWrap(collapseWhitespace(m_epilog), width).join(QLatin1Char('\n')) + QLatin1Char('\n');
    // _long_break_matcher + strip('\n') + '\n'
    static const QRegularExpression longBreak(QStringLiteral("\\n\\n\\n+"));
    out.replace(longBreak, QStringLiteral("\n\n"));
    while (out.startsWith(QLatin1Char('\n')))
        out.remove(0, 1);
    while (out.endsWith(QLatin1Char('\n')))
        out.chop(1);
    return out + QLatin1Char('\n');
}

void ArgParser::error(const QString &message) const
{
    throw ArgExit(2, QString(),
                  formatUsage(Console::instance().columns()) + m_prog + QStringLiteral(": error: ") + message
                      + QLatin1Char('\n'));
}

QMap<QString, QVariant> ArgParser::parse(const QStringList &args) const
{
    QMap<QString, QVariant> ns;
    QMap<QString, bool> seenDest;
    for (const ArgOption &o : m_options) {
        if (o.kind == ArgOption::Kind::Help || o.kind == ArgOption::Kind::Version)
            continue;
        if (o.kind == ArgOption::Kind::StoreTrue)
            ns[o.dest] = o.defaultValue.isValid() ? o.defaultValue : QVariant(false);
        else
            ns[o.dest] = o.defaultValue;
    }

    struct Match {
        const ArgOption *option = nullptr;
        QString optionString;
        std::optional<QString> explicitArg;
        bool shortCombined = false;
    };
    auto exact = [&](const QString &s) -> const ArgOption * {
        for (const ArgOption &o : m_options)
            if (o.optionStrings.contains(s))
                return &o;
        return nullptr;
    };
    // _parse_optional: nullopt = positional ('A'); option==nullptr = unknown 'O'.
    auto parseOptional = [&](const QString &arg) -> std::optional<Match> {
        if (arg.isEmpty() || arg.at(0) != QLatin1Char('-'))
            return std::nullopt;
        if (const ArgOption *o = exact(arg))
            return Match{o, arg, std::nullopt};
        if (arg.size() == 1)
            return std::nullopt;
        if (arg.contains(QLatin1Char('='))) {
            const QString opt = arg.section(QLatin1Char('='), 0, 0);
            const QString value = arg.section(QLatin1Char('='), 1);
            if (const ArgOption *o = exact(opt))
                return Match{o, opt, value};
        }
        QList<Match> tuples;
        if (arg.startsWith(QStringLiteral("--"))) {
            QString prefix = arg;
            std::optional<QString> explicitArg;
            if (arg.contains(QLatin1Char('='))) {
                prefix = arg.section(QLatin1Char('='), 0, 0);
                explicitArg = arg.section(QLatin1Char('='), 1);
            }
            for (const ArgOption &o : m_options)
                for (const QString &s : o.optionStrings)
                    if (s.startsWith(prefix))
                        tuples << Match{&o, s, explicitArg};
        } else {
            const QString shortPrefix = arg.left(2);
            const QString shortExplicit = arg.mid(2);
            for (const ArgOption &o : m_options)
                for (const QString &s : o.optionStrings) {
                    if (s == shortPrefix)
                        tuples << Match{&o, s, shortExplicit, true};
                    else if (s.startsWith(arg))
                        tuples << Match{&o, s, std::nullopt};
                }
        }
        if (tuples.size() > 1) {
            QStringList names;
            for (const Match &m : tuples)
                names << m.optionString;
            error(QStringLiteral("ambiguous option: %1 could match %2").arg(arg, names.join(QStringLiteral(", "))));
        }
        if (tuples.size() == 1)
            return tuples.first();
        if (looksNegativeNumber(arg))
            return std::nullopt;
        if (arg.contains(QLatin1Char(' ')))
            return std::nullopt;
        return Match{nullptr, arg, std::nullopt};
    };

    auto convert = [&](const ArgOption &o, const QString &raw) -> QVariant {
        QVariant value(raw);
        if (o.intType) {
            const auto v = py::toInt(Json(raw.toStdString()));
            if (!v)
                error(QStringLiteral("argument %1: invalid int value: %2").arg(argName(o), pyStrRepr(raw)));
            value = QVariant(qlonglong(*v));
        }
        if (o.floatType) {
            const auto v = py::toFloat(Json(raw.toStdString()));
            if (!v)
                error(QStringLiteral("argument %1: invalid float value: %2").arg(argName(o), pyStrRepr(raw)));
            value = QVariant(*v);
        }
        if (!o.choices.isEmpty() && !o.choices.contains(value.toString())) {
            QStringList quoted;
            for (const QString &c : o.choices)
                quoted << pyStrRepr(c);
            error(QStringLiteral("argument %1: invalid choice: %2 (choose from %3)")
                      .arg(argName(o), pyStrRepr(value.toString()), quoted.join(QStringLiteral(", "))));
        }
        return value;
    };

    QStringList extras;
    // classify
    QList<std::optional<Match>> kinds;
    for (const QString &a : args)
        kinds << parseOptional(a);

    auto apply = [&](const ArgOption &o, const QVariant &value) {
        seenDest[o.dest] = true;
        switch (o.kind) {
        case ArgOption::Kind::Help:
            throw ArgExit(0, formatHelp(Console::instance().columns()), QString());
        case ArgOption::Kind::Version:
            throw ArgExit(0, o.version + QLatin1Char('\n'), QString());
        case ArgOption::Kind::StoreTrue:
            ns[o.dest] = true;
            break;
        case ArgOption::Kind::Append: {
            QStringList list = ns[o.dest].toStringList();
            list << value.toString();
            ns[o.dest] = list;
            break;
        }
        case ArgOption::Kind::Store:
            ns[o.dest] = value;
            break;
        }
    };

    qsizetype i = 0;
    while (i < args.size()) {
        const auto &k = kinds[i];
        if (!k) {
            extras << args[i];
            ++i;
            continue;
        }
        if (k->option == nullptr) {
            extras << args[i];
            ++i;
            continue;
        }
        Match m = *k;
        ++i;
        for (;;) {
            const ArgOption &o = *m.option;
            if (m.explicitArg) {
                if (!takesValue(o)) {
                    // combined short flags: -yX -> try -X
                    if (m.shortCombined && !m.explicitArg->isEmpty()) {
                        apply(o, QVariant());
                        const QString next = QLatin1Char('-') + m.explicitArg->left(1);
                        const QString rest = m.explicitArg->mid(1);
                        if (const ArgOption *n = exact(next)) {
                            m = Match{n, next, rest.isEmpty() ? std::nullopt : std::optional<QString>(rest), true};
                            if (!takesValue(*n) && !m.explicitArg) {
                                apply(*n, QVariant());
                                break;
                            }
                            continue;
                        }
                        // CPython 3.13: the unknown remainder becomes an extra ("-x").
                        extras << QLatin1Char('-') + *m.explicitArg;
                        break;
                    }
                    error(QStringLiteral("argument %1: ignored explicit argument %2")
                              .arg(argName(o), pyStrRepr(*m.explicitArg)));
                }
                apply(o, convert(o, *m.explicitArg));
                break;
            }
            if (!takesValue(o)) {
                apply(o, QVariant());
                break;
            }
            const bool nextIsValue = i < args.size() && !kinds[i];
            if (nextIsValue) {
                apply(o, convert(o, args[i]));
                ++i;
            } else if (o.optionalValue) {
                apply(o, o.constValue);
            } else {
                error(QStringLiteral("argument %1: expected one argument").arg(argName(o)));
            }
            break;
        }
    }
    if (!extras.isEmpty())
        error(QStringLiteral("unrecognized arguments: %1").arg(extras.join(QLatin1Char(' '))));
    return ns;
}

} // namespace autotuner::launcher
