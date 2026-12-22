cmake_minimum_required(VERSION 3.18)
project(yue2_engine LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(LLAMA_CPP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp" CACHE PATH "Path to llama.cpp source")
set(LLAMA_BUILD_DIR "${LLAMA_CPP_DIR}/build" CACHE PATH "Path to prebuilt llama.cpp binaries/libs")
option(YUE2_BUILD_CLI "Build yue2-cli and yue2-quantize executables" ON)
option(YUE2_BUILD_JNI "Build Android JNI shared library" OFF)
option(YUE2_USE_PREBUILT_LLAMA "Link against prebuilt llama.cpp libs in LLAMA_BUILD_DIR" ON)

add_library(yue2_core STATIC
    src/yue2_common.cpp
    src/yue2_ar.cpp
    src/yue2_nar.cpp
    src/yue2_vae.cpp
    src/yue2_pipeline.cpp
)

target_include_directories(yue2_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${LLAMA_CPP_DIR}/include
    ${LLAMA_CPP_DIR}/ggml/include
)

if(YUE2_USE_PREBUILT_LLAMA)
    find_library(LIB_LLAMA llama PATHS ${LLAMA_BUILD_DIR}/bin ${LLAMA_BUILD_DIR}/src NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH REQUIRED)
    find_library(LIB_GGML ggml PATHS ${LLAMA_BUILD_DIR}/bin ${LLAMA_BUILD_DIR}/ggml/src NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH REQUIRED)
    find_library(LIB_GGML_BASE ggml-base PATHS ${LLAMA_BUILD_DIR}/bin ${LLAMA_BUILD_DIR}/ggml/src NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH REQUIRED)
    find_library(LIB_GGML_CPU ggml-cpu PATHS ${LLAMA_BUILD_DIR}/bin ${LLAMA_BUILD_DIR}/ggml/src NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH REQUIRED)
    target_link_libraries(yue2_core PUBLIC ${LIB_LLAMA} ${LIB_GGML} ${LIB_GGML_BASE} ${LIB_GGML_CPU})
    set(CMAKE_BUILD_RPATH "${LLAMA_BUILD_DIR}/bin")
    set(CMAKE_INSTALL_RPATH "$ORIGIN")
else()
    target_link_libraries(yue2_core PUBLIC llama ggml ggml-base ggml-cpu)
endif()

if(YUE2_BUILD_CLI)
    add_executable(yue2-cli src/yue2_cli.cpp)
    target_link_libraries(yue2-cli PRIVATE yue2_core)

    add_executable(yue2-quantize src/yue2_quantize.cpp)
    target_include_directories(yue2-quantize PRIVATE ${LLAMA_CPP_DIR}/ggml/include)
    if(YUE2_USE_PREBUILT_LLAMA)
        target_link_libraries(yue2-quantize PRIVATE ${LIB_GGML} ${LIB_GGML_BASE} ${LIB_GGML_CPU})
    else()
        target_link_libraries(yue2-quantize PRIVATE ggml ggml-base ggml-cpu)
    endif()
endif()

if(YUE2_BUILD_JNI)
    find_library(ANDROID_LOG_LIB log REQUIRED)
    add_library(yue2_jni SHARED ${CMAKE_CURRENT_SOURCE_DIR}/src/yue2_jni.cpp)
    target_link_libraries(yue2_jni PRIVATE yue2_core ${ANDROID_LOG_LIB})
endif()
if(ANDROID)
    find_library(ANDROID_LOG_LIB log REQUIRED)
    target_link_libraries(yue2_core PUBLIC ${ANDROID_LOG_LIB})
endif()
