#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_DIR="${LLAMA_CPP_DIR:-${ROOT}/engine/third_party/llama.cpp}"

if [[ ! -f "${LLAMA_DIR}/CMakeLists.txt" ]]; then
    echo "ERROR: llama.cpp source not found at ${LLAMA_DIR}" >&2
    echo "Run: git submodule update --init --recursive" >&2
    exit 1
fi

# Auto-detect Android NDK
NDK_DIR="${ANDROID_NDK_ROOT:-${ANDROID_NDK_HOME:-}}"
if [[ -z "${NDK_DIR}" ]]; then
    SDK_DIR="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-${HOME}/Android/Sdk}}"
    if [[ -d "${SDK_DIR}/ndk" ]]; then
        NDK_DIR="$(ls -1d "${SDK_DIR}/ndk"/* 2>/dev/null | sort -V | tail -n 1 || true)"
    fi
fi
if [[ -z "${NDK_DIR}" || ! -f "${NDK_DIR}/build/cmake/android.toolchain.cmake" ]]; then
    echo "ERROR: Android NDK not found. Set ANDROID_NDK_ROOT to your NDK directory (e.g. NDK 28+)." >&2
    exit 1
fi

# Auto-detect glslc inside NDK
GLSLC="$(ls -1 "${NDK_DIR}"/shader-tools/*/glslc 2>/dev/null | head -n 1 || true)"
if [[ -z "${GLSLC}" || ! -x "${GLSLC}" ]]; then
    echo "ERROR: glslc not found under ${NDK_DIR}/shader-tools/." >&2
    exit 1
fi

# Auto-fetch Vulkan-Hpp v1.3.275 headers if missing
VULKAN_HPP_DIR="${ROOT}/engine/third_party/vulkan-hpp/src"
if [[ ! -f "${VULKAN_HPP_DIR}/vulkan/vulkan.hpp" ]]; then
    echo "=== Fetching Vulkan-Hpp v1.3.275 headers ==="
    mkdir -p "$(dirname "${VULKAN_HPP_DIR}")"
    git clone --depth 1 --branch v1.3.275 https://github.com/KhronosGroup/Vulkan-Hpp.git "${VULKAN_HPP_DIR}"
fi

# Auto-detect optional Qualcomm Hexagon SDK for NPU backend
HEX_SDK="${HEXAGON_SDK_ROOT:-}"
if [[ -z "${HEX_SDK}" && -d "${HOME}/Qualcomm/opt/hexagon" ]]; then
    HEX_SDK="$(ls -1d "${HOME}/Qualcomm/opt/hexagon"/* 2>/dev/null | sort -V | tail -n 1 || true)"
fi
HEX_TOOLS="${HEXAGON_TOOLS_ROOT:-}"
if [[ -z "${HEX_TOOLS}" && -n "${HEX_SDK}" && -d "${HEX_SDK}/tools/HEXAGON_Tools" ]]; then
    HEX_TOOLS="$(ls -1d "${HEX_SDK}/tools/HEXAGON_Tools"/* 2>/dev/null | sort -V | tail -n 1 || true)"
fi

USE_HEXAGON=OFF
HEX_CMAKE_ARGS=()
LLAMA_TARGETS=(llama ggml ggml-base ggml-cpu ggml-vulkan)
if [[ -n "${HEX_SDK}" && -d "${HEX_SDK}" && -n "${HEX_TOOLS}" && -d "${HEX_TOOLS}" ]]; then
    USE_HEXAGON=ON
    export HEXAGON_SDK_ROOT="${HEX_SDK}"
    export HEXAGON_TOOLS_ROOT="${HEX_TOOLS}"
    HEX_CMAKE_ARGS=(
        -DHEXAGON_SDK_ROOT="${HEX_SDK}"
        -DHEXAGON_TOOLS_ROOT="${HEX_TOOLS}"
        -DPREBUILT_LIB_DIR=android_aarch64
    )
    LLAMA_TARGETS+=(ggml-hexagon htp-v73 htp-v75 htp-v79 htp-v81)
    echo "=== Backends: Hexagon NPU (${HEX_SDK}) + Vulkan GPU + CPU ==="
else
    echo "=== Hexagon SDK not found — building Vulkan GPU + CPU backends only ==="
    echo "    (Set HEXAGON_SDK_ROOT and HEXAGON_TOOLS_ROOT to enable Qualcomm Hexagon NPU.)"
fi

export ANDROID_NDK_ROOT="${NDK_DIR}"

BUILD_LLAMA="${ROOT}/engine/build-android-llama"
BUILD_YUE2="${ROOT}/engine/build-android-yue2"
JNILIBS="${ROOT}/app/src/main/jniLibs/arm64-v8a"
ADB_OUT="${ROOT}/engine/android-dist"

# Clean CMake cache if source dir changed (e.g. moving from external llama.cpp to submodule)
if [[ -f "${BUILD_LLAMA}/CMakeCache.txt" ]]; then
    CACHED_SRC="$(grep '^CMAKE_HOME_DIRECTORY:INTERNAL=' "${BUILD_LLAMA}/CMakeCache.txt" | cut -d= -f2- || true)"
    REAL_LLAMA="$(cd "${LLAMA_DIR}" && pwd)"
    if [[ -n "${CACHED_SRC}" && "${CACHED_SRC}" != "${REAL_LLAMA}" ]]; then
        echo "=== Source directory changed (${CACHED_SRC} -> ${REAL_LLAMA}); cleaning ${BUILD_LLAMA} ==="
        rm -rf "${BUILD_LLAMA}"
    fi
fi

CMAKE_BIN="$(which cmake)"
NINJA_FLAG=""
if command -v ninja >/dev/null 2>&1; then
    NINJA_FLAG="-G Ninja"
fi

NPROC="$(command -v nproc >/dev/null 2>&1 && nproc || sysctl -n hw.ncpu 2>/dev/null || echo 4)"

echo "=== 1. Configuring llama.cpp + ggml (arm64-v8a, NDK=${NDK_DIR}) ==="
"${CMAKE_BIN}" ${NINJA_FLAG} \
    -S "${LLAMA_DIR}" \
    -B "${BUILD_LLAMA}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_TOOLCHAIN_FILE="${NDK_DIR}/build/cmake/android.toolchain.cmake" \
    -DANDROID_ABI=arm64-v8a \
    -DANDROID_PLATFORM=android-28 \
    -DANDROID_STL=c++_shared \
    -DCMAKE_C_FLAGS="-march=armv8.2a+fp16+dotprod -O3 -DNDEBUG -D_GNU_SOURCE" \
    -DCMAKE_CXX_FLAGS="-march=armv8.2a+fp16+dotprod -O3 -DNDEBUG -D_GNU_SOURCE -I${VULKAN_HPP_DIR}" \
    -DBUILD_SHARED_LIBS=ON \
    -DGGML_CPU=ON \
    -DGGML_OPENMP=OFF \
    -DGGML_LLAMAFILE=OFF \
    -DGGML_VULKAN=ON \
    -DVulkan_GLSLC_EXECUTABLE="${GLSLC}" \
    -DSPIRV-Headers_DIR="${ROOT}/engine/cmake-stubs" \
    -DGGML_HEXAGON="${USE_HEXAGON}" \
    "${HEX_CMAKE_ARGS[@]}" \
    -DLLAMA_OPENSSL=OFF \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_TOOLS=OFF \
    -DLLAMA_BUILD_SERVER=OFF

echo "=== 2. Building Android llama.cpp + ggml ==="
"${CMAKE_BIN}" --build "${BUILD_LLAMA}" --target "${LLAMA_TARGETS[@]}" -j"${NPROC}"

echo "=== 3. Configuring & Building Android yue2-cli + libyue2_jni.so ==="
"${CMAKE_BIN}" ${NINJA_FLAG} \
    -S "${ROOT}/engine" \
    -B "${BUILD_YUE2}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_TOOLCHAIN_FILE="${NDK_DIR}/build/cmake/android.toolchain.cmake" \
    -DANDROID_ABI=arm64-v8a \
    -DANDROID_PLATFORM=android-28 \
    -DANDROID_STL=c++_shared \
    -DCMAKE_C_FLAGS="-march=armv8.2a+fp16+dotprod -O3 -DNDEBUG" \
    -DCMAKE_CXX_FLAGS="-march=armv8.2a+fp16+dotprod -O3 -DNDEBUG" \
    -DLLAMA_CPP_DIR="${LLAMA_DIR}" \
    -DLLAMA_BUILD_DIR="${BUILD_LLAMA}" \
    -DYUE2_USE_PREBUILT_LLAMA=ON \
    -DYUE2_BUILD_CLI=ON \
    -DYUE2_BUILD_JNI=ON

"${CMAKE_BIN}" --build "${BUILD_YUE2}" --target yue2-cli yue2_jni -j"${NPROC}"

echo "=== 4. Staging .so libraries into jniLibs/arm64-v8a and android-dist ==="
mkdir -p "${JNILIBS}" "${ADB_OUT}"
rm -f "${JNILIBS}"/*.so "${ADB_OUT}"/*.so "${ADB_OUT}/yue2-cli"

copy_found() {
    local dst="$1"
    shift
    for f in "$@"; do
        if [[ -f "$f" ]]; then
            cp -Lf "$f" "${dst}/"
        fi
    done
}

copy_found "${JNILIBS}" \
    "${BUILD_YUE2}/libyue2_jni.so" \
    "${BUILD_LLAMA}/bin/"libllama.so \
    "${BUILD_LLAMA}/bin/"libggml.so \
    "${BUILD_LLAMA}/bin/"libggml-base.so \
    "${BUILD_LLAMA}/bin/"libggml-cpu.so \
    "${BUILD_LLAMA}/bin/"libggml-vulkan.so \
    "${BUILD_LLAMA}/bin/"libggml-hexagon.so \
    "${BUILD_LLAMA}/bin/"libggml-htp-v*.so \
    "${BUILD_LLAMA}/ggml/src/ggml-hexagon/"libggml-htp-v*.so \
    "${NDK_DIR}/toolchains/llvm/prebuilt/linux-x86_64/sysroot/usr/lib/aarch64-linux-android/libc++_shared.so"

# Also check sysroot on macOS/other hosts if libc++_shared.so wasn't copied yet
if [[ ! -f "${JNILIBS}/libc++_shared.so" ]]; then
    LIBCXX="$(find "${NDK_DIR}/toolchains/llvm/prebuilt" -path "*/aarch64-linux-android/libc++_shared.so" 2>/dev/null | head -n 1 || true)"
    [[ -n "${LIBCXX}" ]] && cp -Lf "${LIBCXX}" "${JNILIBS}/"
fi

# Also check if libs were emitted under src/ or ggml/src/ instead of bin/
copy_found "${JNILIBS}" \
    "${BUILD_LLAMA}/src/"libllama.so \
    "${BUILD_LLAMA}/ggml/src/"libggml.so \
    "${BUILD_LLAMA}/ggml/src/"libggml-base.so \
    "${BUILD_LLAMA}/ggml/src/"libggml-cpu.so \
    "${BUILD_LLAMA}/ggml/src/ggml-vulkan/"libggml-vulkan.so \
    "${BUILD_LLAMA}/ggml/src/ggml-hexagon/"libggml-hexagon.so

cp -Lf "${JNILIBS}"/*.so "${ADB_OUT}/"
cp -f "${BUILD_YUE2}/yue2-cli" "${ADB_OUT}/yue2-cli"

echo "=== Staged Android libraries ==="
ls -lh "${JNILIBS}/"
echo "=== Staged ADB dist ==="
ls -lh "${ADB_OUT}/"
