#pragma once
// Port of performance_target.py.

#include <QString>
#include <QStringList>

#include <optional>

namespace autotuner::tuning {

struct PerformanceTarget {
    QString name;
    double moeVramSafetyGb = 0;
    long long moePlacementCtxTarget = 0;
    double denseVramSafetyGb = 0;
    double ramSafetyGb = 0;
    QString description;
    long long moeHybridBatch = 2048;
    long long moeHybridUbatch = 2048;
    double moeBatchVramReserveGb = 0.3;
    long long nParallel = 1;
    long long denseKvReserveCtx = 16384;
    double denseKvRamCapGb = 16.0;
    bool kvToRam = false;
    double kvRamCapGb = 32.0;
};

inline const QString kDefaultTargetName = QStringLiteral("balanced");

QStringList listTargetNames();
std::optional<PerformanceTarget> getTarget(const QString &name);
PerformanceTarget resolvePerformanceTarget(const QString &cliChoice = {}, const QString &profileChoice = {},
                                           const QString &dflt = kDefaultTargetName);
QString describeTargets();

} // namespace autotuner::tuning
