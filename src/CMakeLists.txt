# Core library: no Qt Widgets/Gui dependency (tuning and parsing logic must
# not depend on widgets, see porting rules section 3).
add_library(autotuner_core STATIC
  core/PyCompat.cpp
  core/AppPaths.cpp
  gguf/GgufReader.cpp
  gguf/MetadataCache.cpp
  gguf/ModelMetadata.cpp
  gguf/EngramScanner.cpp
  gguf/LoraAdapters.cpp
  gguf/ModelEntry.cpp
  gguf/ModelScanner.cpp
  profiles/YamlJson.cpp
  profiles/ModelProfile.cpp
  localization/LanguagePack.cpp
  themes/Theme.cpp
  llama/LlamaRuntime.cpp
  llama/ServerProcess.cpp
  hardware/HardwareLogic.cpp
  hardware/HostProbes.cpp
  settings/AppSettings.cpp
  tuning/CommandFlags.cpp
  tuning/Preflight.cpp
  tuning/CommandAdapt.cpp
  tuning/KvMath.cpp
  tuning/PerformanceTarget.cpp
  tuning/TunedConfig.cpp
  tuning/Placement.cpp
  tuning/ComputeConfig.cpp
  tuning/CommandBuilder.cpp
  tuning/KvCacheTypes.cpp
  tuning/MoeDiskCache.cpp
  tuning/MoeFit.cpp
  tuning/ModelOverrides.cpp
  launcher/BinaryResolver.cpp
  tuning/ExpertValues.cpp
  launcher/Terminal.cpp
  launcher/ArgParse.cpp
  launcher/TerminalLaunch.cpp
  launcher/AutoTunerApp.cpp
  ocr/OcrModels.cpp
  diagnostics/Diagnostics.cpp
  diagnostics/MetadataInventory.cpp
  diagnostics/SupportReport.cpp
  report/PerformanceReport.cpp
)
target_include_directories(autotuner_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(autotuner_core
  PUBLIC Qt6::Core Qt6::Concurrent nlohmann_json::nlohmann_json
  PRIVATE yaml-cpp::yaml-cpp)
# Single source of truth for the product version: project(VERSION) in the
# top-level CMakeLists.txt. The port has its own version line, independent of
# the Python project (autotuner_version.py).
set(AUTOTUNER_APP_VERSION "${PROJECT_VERSION}")
set(AUTOTUNER_APP_VERSION "${AUTOTUNER_APP_VERSION}" PARENT_SCOPE)
target_compile_definitions(autotuner_core PRIVATE
  AUTOTUNER_RESOURCE_ROOT_DIR="${AUTOTUNER_RESOURCE_ROOT}"
  AUTOTUNER_APP_VERSION="${AUTOTUNER_APP_VERSION}")
if(WIN32)
  target_link_libraries(autotuner_core PRIVATE wbemuuid ole32 oleaut32 shell32)
endif()
autotuner_set_warnings(autotuner_core)

# Benchmark engine (model_benchmark.py): core + loopback HTTP.
add_library(autotuner_bench STATIC
  tuning/Benchmark.cpp
  tuning/OptimizerModel.cpp
  tuning/Optimizer.cpp
  report/OptimizerReport.cpp)
target_link_libraries(autotuner_bench PUBLIC autotuner_core Qt6::Network)
if(WIN32)
  target_link_libraries(autotuner_bench PRIVATE ws2_32)
endif()
autotuner_set_warnings(autotuner_bench)

# OCR document workflow (ocr_workflow.py): images via QImage (+ Qt Image
# Formats for TIFF/WebP), PDF via Qt PDF, HTTP via autotuner_bench.
add_library(autotuner_ocr STATIC ocr/OcrWorkflow.cpp)
target_link_libraries(autotuner_ocr PUBLIC autotuner_core autotuner_bench Qt6::Gui Qt6::Pdf)
autotuner_set_warnings(autotuner_ocr)

add_executable(autotuner-inspect cli/inspect_main.cpp)
target_link_libraries(autotuner-inspect PRIVATE autotuner_core autotuner_bench)
target_compile_definitions(autotuner-inspect PRIVATE AUTOTUNER_VERSION="${PROJECT_VERSION}")
autotuner_set_warnings(autotuner-inspect)

# autotuner-cli: native replacement for auto_tuner.py (terminal launcher).
add_executable(autotuner-cli app/cli_main.cpp)
target_link_libraries(autotuner-cli PRIVATE autotuner_core autotuner_ocr)
autotuner_set_warnings(autotuner-cli)

# Windows: copy the Qt runtime DLLs next to the executables so they start
# without Qt on PATH (double-click, other shells).
if(WIN32 AND TARGET Qt6::windeployqt)
  foreach(_app autotuner-cli autotuner-inspect)
    add_custom_command(TARGET ${_app} POST_BUILD
      COMMAND Qt6::windeployqt --no-translations --no-system-d3d-compiler --no-system-dxc-compiler --no-opengl-sw
              "$<TARGET_FILE:${_app}>"
      COMMENT "windeployqt ${_app}"
      VERBATIM)
  endforeach()
endif()

# Windows: application icon (assets/AutoTuner.ico) and version resource.
if(WIN32)
  set(AUTOTUNER_ICON_FILE "${AUTOTUNER_RESOURCE_ROOT}/assets/AutoTuner.ico")
  string(REPLACE "." "," AUTOTUNER_RC_VERSION "${AUTOTUNER_APP_VERSION}.0")
  foreach(_app autotuner-cli autotuner-inspect)
    set(AUTOTUNER_RC_NAME "${_app}")
    if(_app STREQUAL "autotuner-cli")
      set(AUTOTUNER_RC_DESCRIPTION "AutoTuner terminal launcher")
    else()
      set(AUTOTUNER_RC_DESCRIPTION "AutoTuner inspection tool")
    endif()
    configure_file("${CMAKE_CURRENT_SOURCE_DIR}/app/app.rc.in" "${CMAKE_CURRENT_BINARY_DIR}/${_app}.rc" @ONLY)
    target_sources(${_app} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/${_app}.rc")
  endforeach()
endif()

# ---------------------------------------------------------------------------
# GUI (port of qt_launcher.py): library + AutoTuner executable (no console).
if(AUTOTUNER_BUILD_GUI)
  add_library(autotuner_gui STATIC
    gui/LanguageUi.cpp
    gui/ThemeUi.cpp
    gui/GuiCommon.cpp
    gui/Widgets.cpp
    gui/ConfigPreview.cpp
    gui/TerminalProcess.cpp
    gui/ServerProbe.cpp
    gui/SingleInstance.cpp
    gui/StartupManager.cpp
    gui/PathListDialog.cpp
    gui/MainWindow.cpp
    gui/MainWindowModels.cpp
    gui/MainWindowServers.cpp
    gui/MainWindowEngram.cpp
    gui/MainWindowLora.cpp
    gui/LoraDialogs.cpp
    gui/MainWindowExpert.cpp
    gui/ExpertPanel.cpp
    gui/FlagsBrowserDialog.cpp
    gui/FlowLayout.cpp
    gui/MainWindowControl.cpp
    gui/MainWindowControlSettings.cpp
    gui/MainWindowAppearance.cpp
    gui/ThemeEditorDialog.cpp
    gui/SettingsDialog.cpp
    gui/BenchmarkPlan.cpp
    gui/PerformanceDialogs.cpp
    gui/PerformanceAnalysisDialog.cpp
    gui/OptimizerDialogs.cpp
    gui/MainWindowOptimizer.cpp
    gui/OcrDialogs.cpp
    gui/MainWindowOcr.cpp
    gui/MainWindowBenchmark.cpp
    gui/AboutDialog.cpp
    gui/UpdateChecker.cpp
    gui/UpdateInstaller.cpp
    control/ControlApi.cpp
    control/ControlCatalogue.cpp
  )
  set_target_properties(autotuner_gui PROPERTIES AUTOMOC ON)
  target_include_directories(autotuner_gui PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(autotuner_gui PUBLIC autotuner_core autotuner_bench autotuner_ocr Qt6::Widgets Qt6::Network)
  target_compile_definitions(autotuner_gui PRIVATE AUTOTUNER_APP_VERSION="${AUTOTUNER_APP_VERSION}")
  target_link_libraries(autotuner_gui PUBLIC Qt6::Concurrent)
  autotuner_set_warnings(autotuner_gui)

  # Log viewer for autotuner-cli --gui (qt_log_viewer.py).
  add_library(autotuner_logviewer STATIC gui/LogViewerWindow.cpp)
  set_target_properties(autotuner_logviewer PROPERTIES AUTOMOC ON)
  target_include_directories(autotuner_logviewer PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(autotuner_logviewer PUBLIC autotuner_core Qt6::Widgets)
  autotuner_set_warnings(autotuner_logviewer)
  target_link_libraries(autotuner-cli PRIVATE autotuner_logviewer)
  target_compile_definitions(autotuner-cli PRIVATE AUTOTUNER_HAVE_LOG_VIEWER=1)

  add_executable(AutoTuner WIN32 app/gui_main.cpp)
  target_link_libraries(AutoTuner PRIVATE autotuner_gui)
  target_compile_definitions(AutoTuner PRIVATE AUTOTUNER_APP_VERSION="${AUTOTUNER_APP_VERSION}")
  autotuner_set_warnings(AutoTuner)
  if(APPLE)
    # AutoTuner.app; the CLI tools and resources are installed into the bundle
    # (packaging/Packaging.cmake). AUTOTUNER_MACOS_ICNS: optional .icns icon.
    set_target_properties(AutoTuner PROPERTIES
      MACOSX_BUNDLE TRUE
      MACOSX_BUNDLE_BUNDLE_NAME "AutoTuner"
      MACOSX_BUNDLE_GUI_IDENTIFIER "io.github.nextscript.autotuner"
      MACOSX_BUNDLE_BUNDLE_VERSION "${AUTOTUNER_APP_VERSION}"
      MACOSX_BUNDLE_SHORT_VERSION_STRING "${AUTOTUNER_APP_VERSION}"
      MACOSX_BUNDLE_COPYRIGHT "MIT License")
    set(AUTOTUNER_MACOS_ICNS "" CACHE FILEPATH "Optional .icns file for AutoTuner.app")
    if(AUTOTUNER_MACOS_ICNS AND EXISTS "${AUTOTUNER_MACOS_ICNS}")
      set_source_files_properties("${AUTOTUNER_MACOS_ICNS}" PROPERTIES MACOSX_PACKAGE_LOCATION Resources)
      target_sources(AutoTuner PRIVATE "${AUTOTUNER_MACOS_ICNS}")
      get_filename_component(_icns_name "${AUTOTUNER_MACOS_ICNS}" NAME)
      set_target_properties(AutoTuner PROPERTIES MACOSX_BUNDLE_ICON_FILE "${_icns_name}")
    endif()
  endif()
  if(WIN32)
    target_link_libraries(AutoTuner PRIVATE shell32)
    set(AUTOTUNER_RC_NAME "AutoTuner")
    set(AUTOTUNER_RC_DESCRIPTION "AutoTuner")
    configure_file("${CMAKE_CURRENT_SOURCE_DIR}/app/app.rc.in" "${CMAKE_CURRENT_BINARY_DIR}/AutoTuner.rc" @ONLY)
    target_sources(AutoTuner PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/AutoTuner.rc")
    if(TARGET Qt6::windeployqt)
      add_custom_command(TARGET AutoTuner POST_BUILD
        COMMAND Qt6::windeployqt --no-translations --no-system-d3d-compiler --no-system-dxc-compiler --no-opengl-sw
                "$<TARGET_FILE:AutoTuner>"
        COMMENT "windeployqt AutoTuner"
        VERBATIM)
    endif()
  endif()
endif()
