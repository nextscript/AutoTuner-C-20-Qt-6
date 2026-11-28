#pragma once
// Port of auto_tuner.main(): the interactive / scripted terminal launcher.
//
// Not yet ported (stage 5c, documented in FEATURE_MATRIX): the OCR terminal
// workflow (--ocr-* options and the OCR question for OCR models), --diagnose
// and --gui. Those options are therefore not accepted by this parser.
//
// Test/diagnostic hooks (environment):
//   AUTOTUNER_SYSTEM_JSON=<file>   use this SystemInfo JSON instead of detection
//   AUTOTUNER_TEST_STDIN_TTY=1     treat stdin as an interactive terminal

#include <QStringList>

namespace autotuner::launcher {

int runAutoTuner(const QStringList &argv);

} // namespace autotuner::launcher
