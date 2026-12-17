add_executable(opticalfx_core_tests
    types_test.cpp
    highlights_test.cpp
    psf_test.cpp
    cat_eye_test.cpp
    defocus_test.cpp
    depth_bokeh_test.cpp
    flare_test.cpp
    lens_test.cpp
    ghost_profile_test.cpp
    bokeh_profile_test.cpp
)

target_link_libraries(opticalfx_core_tests PRIVATE opticalfx_core GTest::gtest_main)
target_compile_features(opticalfx_core_tests PRIVATE cxx_std_17)

if(MSVC)
    target_compile_options(opticalfx_core_tests PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(opticalfx_core_tests PRIVATE -Wall -Wextra)
endif()

add_test(NAME core_types COMMAND opticalfx_core_tests)

# Architectural guard: the core sources must not include host SDK headers.
add_test(NAME core_host_independence
    COMMAND ${CMAKE_COMMAND}
        -DCORE_SOURCE_DIR=${PROJECT_SOURCE_DIR}/core
        -P ${CMAKE_CURRENT_SOURCE_DIR}/check_no_host_dependencies.cmake)
