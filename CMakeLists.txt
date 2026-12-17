cmake_minimum_required(VERSION 3.20)

project(OpticalFX VERSION 0.1.0 LANGUAGES CXX)

# The plugin is loaded into a host that ships no VC++ redistributable, so the C
# runtime is linked statically. Override with -DOPTICALFX_STATIC_CRT=OFF to build
# against the shared runtime instead.
option(OPTICALFX_STATIC_CRT "Link the C runtime statically" ON)
option(OPTICALFX_BUILD_CORE_TESTS "Build the C++ unit tests of the core" ON)
option(OPTICALFX_ENABLE_OPENCL "Build the optional OpenCL core backend" OFF)

if(MSVC AND OPTICALFX_STATIC_CRT)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

enable_testing()

# C++ unit tests of the production core (Phase 3).
if(OPTICALFX_BUILD_CORE_TESTS)
    include(FetchContent)
    find_package(GTest QUIET)
    if(NOT GTest_FOUND)
        FetchContent_Declare(googletest
            GIT_REPOSITORY https://github.com/google/googletest.git
            GIT_TAG v1.17.0
            GIT_SHALLOW TRUE)
        set(gtest_force_shared_crt OFF CACHE BOOL "" FORCE)
        set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
        set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
        FetchContent_MakeAvailable(googletest)
    endif()
endif()

add_subdirectory(core)
if(OPTICALFX_ENABLE_OPENCL)
    include(FetchContent)
    FetchContent_Declare(opencl_headers
        GIT_REPOSITORY https://github.com/KhronosGroup/OpenCL-Headers.git
        GIT_TAG v2024.10.24
        GIT_SHALLOW TRUE)
    FetchContent_MakeAvailable(opencl_headers)
    add_subdirectory(core/gpu)
endif()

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
if(UNIX AND NOT APPLE)
    target_link_libraries(OpticalFXProbe PRIVATE ${CMAKE_DL_LIBS})
endif()
target_compile_features(OpticalFXProbe PRIVATE cxx_std_17)
set_target_properties(OpticalFXProbe PROPERTIES PREFIX "" SUFFIX ".ofx")

if(MSVC)
    target_compile_options(OpticalFXProbe PRIVATE /W4 /permissive- /EHsc /utf-8)
    target_compile_definitions(OpticalFXProbe PRIVATE
        WIN32_LEAN_AND_MEAN NOMINMAX _CRT_SECURE_NO_WARNINGS)
else()
    target_compile_options(OpticalFXProbe PRIVATE -Wall -Wextra)
endif()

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

# Install the bundle next to the other plugins of the host.
install(TARGETS OpticalFXProbe
    LIBRARY DESTINATION "OpticalFXProbe.ofx.bundle/Contents/${OFX_PLATFORM}"
    RUNTIME DESTINATION "OpticalFXProbe.ofx.bundle/Contents/${OFX_PLATFORM}"
)

# The bundle is useless if the mandatory entry points are missing, so check the
# export table instead of discovering the problem inside the host.
add_test(NAME opticalfx_probe_exports
    COMMAND ${CMAKE_COMMAND}
        -DOFX_BINARY=$<TARGET_FILE:OpticalFXProbe>
        -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/CheckOfxExports.cmake)

# plugins/nuke will contain the Nuke Python camera adapter.
