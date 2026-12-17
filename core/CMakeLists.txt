# The production core. It stays free of host SDK dependencies; the adapter in
# plugins/ofx translates host data into these types.

add_library(opticalfx_core STATIC
    common/types.cpp
    color/highlights.cpp
    bokeh/psf.cpp
    bokeh/cat_eye.cpp
    bokeh/depth_bokeh.cpp
    camera/defocus.cpp
    flare/flare.cpp
    lens/lens.cpp
    lens/ghost_profile.cpp
    lens/bokeh_profile.cpp
    lens/profile_json.cpp
)

target_compile_features(opticalfx_core PUBLIC cxx_std_17)
target_include_directories(opticalfx_core PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
    $<INSTALL_INTERFACE:include>
)

if(MSVC)
    target_compile_options(opticalfx_core PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(opticalfx_core PRIVATE -Wall -Wextra)
endif()

# A host dependency in the core would break the isolation rule of AGENTS.md.
get_target_property(core_link_libraries opticalfx_core LINK_LIBRARIES)
if(core_link_libraries)
    message(FATAL_ERROR "opticalfx_core must not link host libraries: ${core_link_libraries}")
endif()

if(OPTICALFX_BUILD_CORE_TESTS)
    add_subdirectory(tests)
endif()
