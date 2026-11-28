#pragma once

#include <QString>

namespace autotuner {

// Mirrors app_settings.app_data_dir(): ~/.autotuner, or AUTOTUNER_DATA_DIR.
// The native build deliberately shares this folder with the Python build so
// favourites, settings, language packs, themes and benchmark results stay
// usable by both (see docs/DATA_COMPATIBILITY.md).
QString appDataDir(bool create = true);

// Python Path.home(): Windows USERPROFILE, else HOMEDRIVE+HOMEPATH; POSIX
// HOME. Falls back to QDir::homePath(). Used wherever Python expands "~".
QString pyHome();
QString expandUser(const QString &path);

// Locate the shared read-only resources (assets/languages, assets/themes,
// settings/). Search order: AUTOTUNER_RESOURCE_DIR, next to the executable,
// one/two levels above it (build tree), then the compile-time repo root.
QString resourceDir(const QString &relative);

// Write bytes atomically (QSaveFile). When `backup` is true and the target
// exists, a `<name>.bak` copy is written first. Returns false on any error.
bool writeFileAtomically(const QString &path, const QByteArray &data, bool backup = false,
                         QString *error = nullptr);

} // namespace autotuner
