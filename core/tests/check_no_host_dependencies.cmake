# Architectural guard for the production core.
#
# The core must stay independent of the host SDKs; the adapter in plugins/ofx
# owns that translation. The check runs as a CTest case, so a violation fails
# the build instead of surfacing later as a host integration problem.

if(NOT DEFINED CORE_SOURCE_DIR)
    message(FATAL_ERROR "CORE_SOURCE_DIR is not set")
endif()

# The path must be normalised: an unresolved ".." would make the exclusion
# filter below drop every source and turn the guard into a no-op.
get_filename_component(CORE_SOURCE_DIR "${CORE_SOURCE_DIR}" ABSOLUTE)

file(GLOB_RECURSE core_sources
    "${CORE_SOURCE_DIR}/*.h"
    "${CORE_SOURCE_DIR}/*.hpp"
    "${CORE_SOURCE_DIR}/*.cpp"
    "${CORE_SOURCE_DIR}/*.cc")
list(FILTER core_sources EXCLUDE REGEX "/tests/")

# A guard that scans nothing must fail, otherwise a path change would silently
# disable the isolation rule.
if(NOT core_sources)
    message(FATAL_ERROR "No core sources were found under ${CORE_SOURCE_DIR}")
endif()

set(forbidden_headers
    "ofxCore.h"
    "ofxImageEffect.h"
    "ofxParam.h"
    "ofxProperty.h"
    "ofxMessage.h"
    "ofxGPURender.h"
    "ofxOpenGLRender.h"
    "ofxInteract.h"
    "ofxProgress.h"
    "ofxTimeLine.h"
    "ofxMultiThread.h"
    "ofxMemory.h"
    "ofxPixels.h"
    "ofxColour.h"
    "ofxDialog.h"
    "ofxDrawSuite.h"
    "Nuke")

set(violations "")
foreach(source ${core_sources})
    file(READ "${source}" content)
    foreach(header ${forbidden_headers})
        string(FIND "${content}" "${header}" position)
        if(NOT position EQUAL -1)
            get_filename_component(name "${source}" NAME)
            list(APPEND violations "${name} references ${header}")
        endif()
    endforeach()
endforeach()

if(violations)
    list(JOIN violations "\n  " report)
    message(FATAL_ERROR "The core must not depend on the host SDK:\n  ${report}")
endif()

message(STATUS "The core sources are free of host SDK headers")
