cmake_minimum_required(VERSION 3.24)

# AutoTuner native port (C++20 / Qt 6).
# Lives beside the Python project; never touches the Python sources.
project(AutoTunerNative VERSION 5.6.6 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(AUTOTUNER_BUILD_TESTS "Build unit and parity tests" ON)
option(AUTOTUNER_BUILD_GUI "Build the Qt Widgets GUI" ON)
option(AUTOTUNER_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)

find_package(Qt6 6.5 REQUIRED COMPONENTS Core Concurrent Network Gui Pdf)
if(AUTOTUNER_BUILD_GUI)
  find_package(Qt6 6.5 REQUIRED COMPONENTS Gui Widgets)
endif()
if(AUTOTUNER_BUILD_TESTS)
  find_package(Qt6 6.5 REQUIRED COMPONENTS Test)
  enable_testing()
endif()

qt_standard_project_setup()

include(cmake/Dependencies.cmake)
include(cmake/Warnings.cmake)

# Data files shared with the Python project (model-family profiles, themes,
# language packs, icons, version). They are mirrored into resources/ by
# scripts/sync_upstream_resources.py, so a fresh clone builds on its own.
set(AUTOTUNER_RESOURCE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/resources")

add_subdirectory(src)
include(packaging/Packaging.cmake)

if(AUTOTUNER_BUILD_TESTS)
  add_subdirectory(tests)
endif()
