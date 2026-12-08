cmake_minimum_required(VERSION 3.22.1)
project(sumire_handwrite LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(sumire_handwrite_core STATIC
    features.cpp
    shw_model.cpp
    ctc_decoder.cpp
)
set_target_properties(sumire_handwrite_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_include_directories(sumire_handwrite_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(sumire_handwrite_core PRIVATE
    -O3
    -fno-fast-math
    -fvisibility=hidden
    -DNDEBUG
    "-ffile-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}=."
)

if(ANDROID)
    add_library(sumire_handwrite SHARED
        features.cpp
        shw_model.cpp
        ctc_decoder.cpp
        jni_bridge.cpp
    )
    target_include_directories(sumire_handwrite PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_options(sumire_handwrite PRIVATE
        -O3
        -fno-fast-math
        -fvisibility=hidden
        -DNDEBUG
        "-ffile-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}=."
        "$<$<NOT:$<CONFIG:Debug>>:-fdebug-compilation-dir=.>"
        "$<$<NOT:$<CONFIG:Debug>>:-fdebug-prefix-map=${CMAKE_ANDROID_NDK}=/ndk>"
    )
    target_link_options(sumire_handwrite PRIVATE -Wl,--build-id=sha1)
    find_library(log-lib log)
    if(log-lib)
        target_link_libraries(sumire_handwrite PRIVATE ${log-lib})
    endif()
else()
    # Host CLI tool for PyTorch numerical parity verification & latency benchmarking
    add_executable(shw_parity_cli tests/parity_cli.cpp)
    target_link_libraries(shw_parity_cli PRIVATE sumire_handwrite_core)
    target_compile_options(shw_parity_cli PRIVATE -O3 -fno-fast-math)

    # Host shared library for Python ctypes / local Web demo
    add_library(sumire_handwrite_c SHARED c_api.cpp)
    target_link_libraries(sumire_handwrite_c PRIVATE sumire_handwrite_core)
    target_compile_options(sumire_handwrite_c PRIVATE -O3 -fno-fast-math)
endif()
