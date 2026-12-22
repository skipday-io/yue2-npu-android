if(NOT TARGET SPIRV-Headers::SPIRV-Headers)
    set(_NDK_ROOT "${ANDROID_NDK}")
    if(NOT _NDK_ROOT)
        set(_NDK_ROOT "$ENV{ANDROID_NDK_ROOT}")
    endif()
    if(NOT _NDK_ROOT)
        set(_NDK_ROOT "$ENV{ANDROID_NDK_HOME}")
    endif()
    add_library(SPIRV-Headers::SPIRV-Headers INTERFACE IMPORTED)
    set_target_properties(SPIRV-Headers::SPIRV-Headers PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES "${_NDK_ROOT}/sources/third_party/shaderc/third_party/spirv-tools/external/spirv-headers/include"
    )
endif()
set(SPIRV-Headers_FOUND TRUE)
