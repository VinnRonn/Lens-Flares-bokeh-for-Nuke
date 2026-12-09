cmake_minimum_required(VERSION 3.20)

project(OpticalFX VERSION 0.1.0 LANGUAGES CXX)

add_library(opticalfx_core INTERFACE)
target_compile_features(opticalfx_core INTERFACE cxx_std_17)
target_include_directories(opticalfx_core INTERFACE
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/core>
)

add_library(opticalfx_render INTERFACE)
target_link_libraries(opticalfx_render INTERFACE opticalfx_core)
target_include_directories(opticalfx_render INTERFACE
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/render>
)

set(OPENFX_INCLUDE_DIR "${PROJECT_SOURCE_DIR}/third_party/openfx/include")
if(NOT EXISTS "${OPENFX_INCLUDE_DIR}/ofxCore.h")
    message(FATAL_ERROR "OpenFX SDK 1.5.1 headers are missing: ${OPENFX_INCLUDE_DIR}")
endif()

add_library(opticalfx_openfx_sdk INTERFACE)
target_include_directories(opticalfx_openfx_sdk INTERFACE "${OPENFX_INCLUDE_DIR}")

add_library(OpticalFXProbe MODULE plugins/ofx/probe.cpp)
target_link_libraries(OpticalFXProbe PRIVATE opticalfx_render opticalfx_openfx_sdk)
target_compile_features(OpticalFXProbe PRIVATE cxx_std_17)
set_target_properties(OpticalFXProbe PROPERTIES PREFIX "" SUFFIX ".ofx")
if(WIN32)
    set(OFX_PLATFORM "Win64")
elseif(APPLE)
    set(OFX_PLATFORM "MacOS")
else()
    set(OFX_PLATFORM "Linux-x86-64")
endif()
set(OFX_BUNDLE_DIR "${CMAKE_BINARY_DIR}/OpticalFXProbe.ofx.bundle")
set_target_properties(OpticalFXProbe PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${OFX_BUNDLE_DIR}/Contents/${OFX_PLATFORM}"
    RUNTIME_OUTPUT_DIRECTORY "${OFX_BUNDLE_DIR}/Contents/${OFX_PLATFORM}"
)
foreach(CONFIG Debug Release RelWithDebInfo MinSizeRel)
    string(TOUPPER "${CONFIG}" CONFIG_UPPER)
    set_target_properties(OpticalFXProbe PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY_${CONFIG_UPPER} "${OFX_BUNDLE_DIR}/Contents/${OFX_PLATFORM}"
        RUNTIME_OUTPUT_DIRECTORY_${CONFIG_UPPER} "${OFX_BUNDLE_DIR}/Contents/${OFX_PLATFORM}"
    )
endforeach()
# plugins/nuke will contain the Nuke Python camera adapter.
