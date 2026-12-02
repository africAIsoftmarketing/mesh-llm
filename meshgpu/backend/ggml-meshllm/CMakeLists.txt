cmake_minimum_required(VERSION 3.18)
project(ggml-meshllm C)

# LLAMA_CPP_DIR: llama.cpp source tree at b12600 (commit 29b52d398) for headers.
# GGML_BASE_LIB: ggml-base library to link against (.so on Linux, import .lib on MSVC, .dll.a on MinGW).
set(LLAMA_CPP_DIR "" CACHE PATH "llama.cpp source tree")
set(GGML_BASE_LIB "" CACHE FILEPATH "ggml-base library / import library")
option(MESHLLM_STATIC_CRT "Link the C runtime statically (Windows)" ON)

if (NOT LLAMA_CPP_DIR OR NOT GGML_BASE_LIB)
    message(FATAL_ERROR "LLAMA_CPP_DIR and GGML_BASE_LIB are required")
endif()

add_library(ggml-meshllm MODULE ggml-meshllm.c)
target_include_directories(ggml-meshllm PRIVATE ${LLAMA_CPP_DIR}/ggml/include ${LLAMA_CPP_DIR}/ggml/src)
target_compile_definitions(ggml-meshllm PRIVATE GGML_BACKEND_DL GGML_BACKEND_SHARED GGML_BACKEND_BUILD GGML_SHARED)
target_link_libraries(ggml-meshllm PRIVATE ${GGML_BASE_LIB})
set_target_properties(ggml-meshllm PROPERTIES PREFIX "lib" C_VISIBILITY_PRESET hidden)

if (WIN32)
    set_target_properties(ggml-meshllm PROPERTIES PREFIX "")
    if (MSVC AND MESHLLM_STATIC_CRT)
        set_property(TARGET ggml-meshllm PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded")
    endif()
    if (MINGW)
        target_link_options(ggml-meshllm PRIVATE -static -static-libgcc)
    endif()
else()
    target_link_libraries(ggml-meshllm PRIVATE ${CMAKE_DL_LIBS})
    # enforce: every ggml symbol must come from ggml-base (the registry lives in libggml, not available to plugins on Windows)
    target_link_options(ggml-meshllm PRIVATE -Wl,--no-undefined)
endif()
