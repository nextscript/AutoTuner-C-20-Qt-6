# Install layout + CPack packaging for the native AutoTuner.
#
# Windows artefacts (scripts\package-windows.cmd, CPack):
#   AutoTuner-<version>-win64-Portable.zip   (flat folder, run AutoTuner.exe)
#   AutoTuner-<version>-win64-Setup.exe      (NSIS installer)
# Linux (scripts/package-linux.sh: install + linuxdeploy, own archives):
#   bin/ + share/autotuner/ -> -linux-x86_64-Portable.tar.gz and -Setup.deb
# macOS (scripts/package-macos.sh: install + macdeployqt):
#   AutoTuner.app with the CLI tools in Contents/MacOS and the resources in
#   Contents/Resources -> -macos-Portable.zip and -Setup.dmg
#
# Layout (flat; resourceDir() finds settings/ and assets/ next to the exe):
#   AutoTuner.exe, autotuner-cli.exe, autotuner-inspect.exe, Qt runtime,
#   MSVC runtime, settings/*.yaml, assets/{themes,languages,AutoTuner.*},
#   LICENSE.txt, THIRD_PARTY_NOTICES.md, licenses/
#
# Never installed: tests, headers, static libraries, Python files.
# The installer uses its own directory and registry key ("AutoTuner Native")
# and never touches the Python version or ~/.autotuner user data.

if(NOT AUTOTUNER_BUILD_GUI)
  message(STATUS "Packaging disabled: AUTOTUNER_BUILD_GUI is OFF")
  return()
endif()

set(_dest ".")
set(_share ".")
if(APPLE)
  set(_dest "AutoTuner.app/Contents/MacOS")
  set(_share "AutoTuner.app/Contents/Resources")
elseif(NOT WIN32)
  include(GNUInstallDirs)
  set(_dest "${CMAKE_INSTALL_BINDIR}")
  set(_share "${CMAKE_INSTALL_DATADIR}/autotuner")
endif()

install(TARGETS AutoTuner BUNDLE DESTINATION "." RUNTIME DESTINATION "${_dest}")
install(TARGETS autotuner-cli autotuner-inspect RUNTIME DESTINATION "${_dest}")
install(DIRECTORY "${AUTOTUNER_RESOURCE_ROOT}/settings/" DESTINATION "${_share}/settings"
        FILES_MATCHING PATTERN "*.yaml" PATTERN "*.yml")
install(DIRECTORY "${AUTOTUNER_RESOURCE_ROOT}/assets/themes" "${AUTOTUNER_RESOURCE_ROOT}/assets/languages"
        DESTINATION "${_share}/assets" FILES_MATCHING PATTERN "*.json")
install(FILES "${AUTOTUNER_RESOURCE_ROOT}/assets/AutoTuner.png" "${AUTOTUNER_RESOURCE_ROOT}/assets/AutoTuner.ico"
        DESTINATION "${_share}/assets")

# Licenses: project (MIT), upstream Python project (MIT, data files), Qt (LGPL-3.0, dynamically linked), nlohmann/json
# (MIT), yaml-cpp (MIT).
install(FILES "${PROJECT_SOURCE_DIR}/LICENSE" DESTINATION "${_share}" RENAME LICENSE.txt)
install(FILES "${AUTOTUNER_RESOURCE_ROOT}/LICENSE-upstream.txt" DESTINATION "${_share}")
install(FILES "${CMAKE_CURRENT_LIST_DIR}/THIRD_PARTY_NOTICES.md" DESTINATION "${_share}")
install(FILES "${CMAKE_CURRENT_LIST_DIR}/licenses/LGPL-3.0.txt" "${CMAKE_CURRENT_LIST_DIR}/licenses/GPL-3.0.txt"
        DESTINATION "${_share}/licenses")
install(FILES "${nlohmann_json_SOURCE_DIR}/LICENSE.MIT" DESTINATION "${_share}/licenses" RENAME nlohmann-json-LICENSE.MIT.txt)
install(FILES "${yaml_cpp_SOURCE_DIR}/LICENSE" DESTINATION "${_share}/licenses" RENAME yaml-cpp-LICENSE.txt)

if(WIN32)
  # Qt runtime next to the executables (windeployqt on the staged files) and
  # the app-local MSVC runtime, so the package runs on a clean system.
  if(TARGET Qt6::windeployqt)
    install(CODE "
      foreach(_exe AutoTuner.exe autotuner-cli.exe autotuner-inspect.exe)
        execute_process(
          COMMAND \"$<TARGET_FILE:Qt6::windeployqt>\" --no-translations --no-system-d3d-compiler --no-system-dxc-compiler --no-opengl-sw
                  --no-compiler-runtime \"\${CMAKE_INSTALL_PREFIX}/\${_exe}\"
          RESULT_VARIABLE _rc OUTPUT_QUIET)
        if(NOT _rc EQUAL 0)
          message(FATAL_ERROR \"windeployqt failed for \${_exe} (\${_rc})\")
        endif()
      endforeach()
    ")
  else()
    message(WARNING "Qt6::windeployqt not found: packages will lack the Qt runtime")
  endif()
  set(CMAKE_INSTALL_SYSTEM_RUNTIME_DESTINATION ".")
  set(CMAKE_INSTALL_UCRT_LIBRARIES FALSE) # UCRT ships with Windows 10+
  include(InstallRequiredSystemLibraries)
endif()

# ---------------------------------------------------------------------------
# CPack
set(CPACK_PACKAGE_NAME "AutoTuner")
set(CPACK_PACKAGE_VENDOR "AutoTuner for llama.cpp contributors")
set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "AutoTuner - native llama.cpp launcher and tuner")
set(CPACK_PACKAGE_VERSION "${AUTOTUNER_APP_VERSION}")
set(CPACK_PACKAGE_HOMEPAGE_URL "https://github.com/nextscript/AutoTuner-C-20-Qt-6")
set(CPACK_RESOURCE_FILE_LICENSE "${PROJECT_SOURCE_DIR}/LICENSE")
set(CPACK_PACKAGE_INSTALL_DIRECTORY "AutoTuner Native")
set(CPACK_PACKAGE_INSTALL_REGISTRY_KEY "AutoTunerNative")
set(CPACK_PACKAGE_EXECUTABLES "AutoTuner;AutoTuner")
set(CPACK_CREATE_DESKTOP_LINKS "AutoTuner")
set(CPACK_STRIP_FILES ON)
set(CPACK_PROJECT_CONFIG_FILE "${CMAKE_CURRENT_LIST_DIR}/CPackProjectConfig.cmake")

if(WIN32)
  set(CPACK_GENERATOR "ZIP;NSIS")
  set(CPACK_NSIS_DISPLAY_NAME "AutoTuner (native) ${AUTOTUNER_APP_VERSION}")
  set(CPACK_NSIS_PACKAGE_NAME "AutoTuner (native)")
  set(CPACK_NSIS_MUI_ICON "${AUTOTUNER_RESOURCE_ROOT}/assets/AutoTuner.ico")
  set(CPACK_NSIS_MUI_UNIICON "${AUTOTUNER_RESOURCE_ROOT}/assets/AutoTuner.ico")
  set(CPACK_NSIS_INSTALLED_ICON_NAME "AutoTuner.exe")
  set(CPACK_NSIS_EXECUTABLES_DIRECTORY ".")
  set(CPACK_NSIS_URL_INFO_ABOUT "https://github.com/nextscript/AutoTuner-C-20-Qt-6")
  set(CPACK_NSIS_MODIFY_PATH OFF)
  set(CPACK_NSIS_ENABLE_UNINSTALL_BEFORE_INSTALL ON) # only a previous native install (own registry key)
  set(CPACK_NSIS_MUI_FINISHPAGE_RUN "AutoTuner.exe")
  set(CPACK_NSIS_INSTALL_ROOT "$PROGRAMFILES64")
elseif(APPLE)
  set(CPACK_GENERATOR "DragNDrop")
else()
  set(CPACK_GENERATOR "TGZ")
endif()

# Own NSIS templates (packaging/nsis): the install-options page with the
# "Create a desktop shortcut" checkbox is always shown (default: checked).
list(PREPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_LIST_DIR}/nsis")
include(CPack)
