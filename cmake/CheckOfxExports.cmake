# Verifies that the built OFX module exports the mandatory entry points.
#
# The export table stores the names as plain ASCII, so the check works without
# dumpbin and without a Visual Studio developer prompt.

if(NOT DEFINED OFX_BINARY)
    message(FATAL_ERROR "OFX_BINARY is not set")
endif()

if(NOT EXISTS "${OFX_BINARY}")
    message(FATAL_ERROR "OFX binary not found: ${OFX_BINARY}")
endif()

file(READ "${OFX_BINARY}" binary_content HEX)
string(TOLOWER "${binary_content}" binary_content)

foreach(entry_point OfxGetNumberOfPlugins OfxGetPlugin)
    set(plain "${entry_point}")
    string(HEX "${plain}" expected)
    string(FIND "${binary_content}" "${expected}" position)
    if(position EQUAL -1)
        message(FATAL_ERROR "${OFX_BINARY} does not export ${entry_point}")
    endif()
endforeach()

message(STATUS "OFX entry points are exported: ${OFX_BINARY}")
