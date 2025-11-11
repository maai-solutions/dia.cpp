cmake_minimum_required(VERSION 3.14)
project(dia.cpp VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Output directories
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)

# Options for backends
option(GGML_CUDA "Enable CUDA backend" OFF)
option(GGML_METAL "Enable Metal backend" OFF)
option(GGML_VULKAN "Enable Vulkan backend" OFF)
option(GGML_OPENBLAS "Enable OpenBLAS backend" OFF)
option(BUILD_SHARED_LIBS "Build shared libraries" OFF)
option(DIA_BUILD_TESTS "Build tests" ON)
option(DIA_BUILD_EXAMPLES "Build examples" ON)

# Detect platform
if(APPLE)
    message(STATUS "Building for macOS")
    # Enable Metal by default on macOS if not explicitly disabled
    if(NOT DEFINED GGML_METAL)
        set(GGML_METAL ON)
    endif()
elseif(UNIX)
    message(STATUS "Building for Linux")
elseif(WIN32)
    message(STATUS "Building for Windows")
endif()

# Compiler flags
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

if(CMAKE_BUILD_TYPE STREQUAL "Release")
    if(MSVC)
        add_compile_options(/O2 /W4)
    else()
        add_compile_options(-O3 -Wall -Wextra)
        # Enable AVX2/AVX-512 on x86_64
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
            add_compile_options(-mavx2 -mfma)
        endif()
        # Enable NEON on ARM
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm|aarch64")
            add_compile_options(-march=armv8-a+fp+simd)
        endif()
    endif()
endif()

# Add ggml library
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/ggml/CMakeLists.txt)
    add_subdirectory(ggml)
else()
    message(FATAL_ERROR "ggml submodule not found. Run: git submodule update --init --recursive")
endif()

# dia.cpp library sources
set(DIA_SOURCES
    src/dia.cpp
    src/dia_gguf.cpp
    src/dia_model.cpp
    src/dia_ops.cpp
    src/dia_attention.cpp
    src/dia_tokenizer.cpp
    src/dia_audio.cpp
    src/dac.cpp
)

set(DIA_HEADERS
    src/dia.h
    src/dia_model.h
    src/dia_ops.h
    src/dia_attention.h
    src/dia_tokenizer.h
    src/dia_audio.h
    src/dac.h
)

# dia.cpp library
add_library(dia ${DIA_SOURCES} ${DIA_HEADERS})

target_include_directories(dia PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/ggml/include
)

target_link_libraries(dia PUBLIC ggml)

# Link math library on Unix
if(UNIX AND NOT APPLE)
    target_link_libraries(dia PUBLIC m)
endif()

# Enable threading
find_package(Threads REQUIRED)
target_link_libraries(dia PUBLIC Threads::Threads)

# Main executable
if(DIA_BUILD_EXAMPLES)
    add_executable(dia-cli examples/main.cpp)
    target_link_libraries(dia-cli PRIVATE dia)
    set_target_properties(dia-cli PROPERTIES OUTPUT_NAME dia)

    # Simple example
    add_executable(dia-simple examples/simple.cpp)
    target_link_libraries(dia-simple PRIVATE dia)

    # Voice clone example
    add_executable(dia-voice-clone examples/voice_clone.cpp)
    target_link_libraries(dia-voice-clone PRIVATE dia)

    # Benchmark
    add_executable(dia-benchmark examples/benchmark.cpp)
    target_link_libraries(dia-benchmark PRIVATE dia)
endif()

# Quantization tool
add_executable(quantize examples/quantize.cpp)
target_link_libraries(quantize PRIVATE dia)

# Tests
if(DIA_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

# Print configuration summary
message(STATUS "================================")
message(STATUS "dia.cpp Configuration Summary")
message(STATUS "================================")
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "C Compiler: ${CMAKE_C_COMPILER_ID} ${CMAKE_C_COMPILER_VERSION}")
message(STATUS "CXX Compiler: ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")
message(STATUS "")
message(STATUS "Backend Configuration:")
message(STATUS "  GGML_CUDA:    ${GGML_CUDA}")
message(STATUS "  GGML_METAL:   ${GGML_METAL}")
message(STATUS "  GGML_VULKAN:  ${GGML_VULKAN}")
message(STATUS "  GGML_OPENBLAS: ${GGML_OPENBLAS}")
message(STATUS "")
message(STATUS "Build Options:")
message(STATUS "  BUILD_SHARED_LIBS: ${BUILD_SHARED_LIBS}")
message(STATUS "  DIA_BUILD_TESTS:   ${DIA_BUILD_TESTS}")
message(STATUS "  DIA_BUILD_EXAMPLES: ${DIA_BUILD_EXAMPLES}")
message(STATUS "================================")
