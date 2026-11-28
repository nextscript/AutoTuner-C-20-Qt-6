# Third-party notices

The native AutoTuner build bundles or links the following third-party
components. Their license texts are in the `licenses/` folder next to this
file. AutoTuner itself is MIT-licensed (`LICENSE.txt`).

## Qt 6 (Qt Core, Gui, Widgets, Network, Concurrent, platform plugins)

- License: GNU Lesser General Public License v3.0 (`licenses/LGPL-3.0.txt`,
  which supplements `licenses/GPL-3.0.txt`).
- Copyright (C) The Qt Company Ltd. and other contributors.
- AutoTuner links Qt **dynamically**: the Qt libraries are the separate
  `Qt6*.dll` files (plus the `platforms/`, `styles/`, `imageformats/`, ...
  plugin folders) shipped next to `AutoTuner.exe`. You may replace them with
  your own compatible, modified build of Qt.
- Qt source code: https://download.qt.io/official_releases/qt/ (the exact
  version used is shown in the Qt DLL file properties), or on request from
  the AutoTuner maintainers via https://github.com/DaWasteh/Auto-Tuner.

## nlohmann/json 3.11.3

- License: MIT (`licenses/nlohmann-json-LICENSE.MIT.txt`).
- Copyright (c) 2013-2022 Niels Lohmann. Compiled into the executables.

## yaml-cpp 0.8.0

- License: MIT (`licenses/yaml-cpp-LICENSE.txt`).
- Copyright (c) 2008-2015 Jesse Beder. Compiled into the executables.

## Microsoft Visual C++ runtime

- `msvcp140*.dll`, `vcruntime140*.dll`, `concrt140.dll` are redistributed
  app-locally under the Microsoft Visual Studio redistribution terms.

No Python runtime is included.
