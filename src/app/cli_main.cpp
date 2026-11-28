// autotuner-cli: native replacement for `python auto_tuner.py` (terminal launcher).

#include "launcher/AutoTunerApp.h"

#include <QCoreApplication>
#include <QStringList>

int main(int argc, char *argv[])
{
    QCoreApplication app(argc, argv);
    QCoreApplication::setApplicationName(QStringLiteral("autotuner-cli"));
    return autotuner::launcher::runAutoTuner(QCoreApplication::arguments().mid(1));
}
