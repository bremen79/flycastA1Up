# FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
target_sources(${PROJECT_NAME} PRIVATE
        CustomTexture.cpp
        CustomTexture.h
        osd.cpp
        osd.h
        sorter.cpp
        sorter.h
        TexCache.cpp
        TexCache.h
        texconv.cpp
        texconv.h
        transform_matrix.cpp
        transform_matrix.h
        norend/norend.cpp)

if(FLYCAST_MALI_G52)
    if(NOT ANDROID OR LIBRETRO OR NOT "arm" IN_LIST ARCHITECTURE OR NOT USE_OPENGL)
        message(FATAL_ERROR "The G52 backend requires ARMv7 Android with EGL menu support")
    endif()
    target_compile_definitions(${PROJECT_NAME} PRIVATE FLYCAST_MALI_G52)
    target_sources(${PROJECT_NAME} PRIVATE mali/renderer.cpp)
endif()

if(ANDROID AND NOT LIBRETRO AND "arm" IN_LIST ARCHITECTURE)
    target_sources(${PROJECT_NAME} PRIVATE
        mali/job_manager.c
        mali/opaque.c
        mali/scene.cpp
        mali/batch.c)
endif()

if(USE_OPENGL)
    target_compile_definitions(${PROJECT_NAME} PRIVATE USE_OPENGL)
    if(FLYCAST_MALI_G52)
        target_sources(${PROJECT_NAME} PRIVATE gles/opengl_driver.cpp)
    else()
        add_subdirectory(gl4)
        add_subdirectory(gles)
    endif()

    if (NOT LIBRETRO)
        target_sources(${PROJECT_NAME} PRIVATE
                "${IMGUI_BACKENDS_DIR}/imgui_impl_opengl3.cpp"
                "${IMGUI_BACKENDS_DIR}/imgui_impl_opengl3.h")
    endif()
endif()

if(USE_VULKAN)
    add_subdirectory(vulkan)
endif()

if(WIN32 AND USE_DX9 AND NOT LIBRETRO AND NOT WINDOWS_STORE AND ("x86" IN_LIST ARCHITECTURE OR "x86_64" IN_LIST ARCHITECTURE))
    add_subdirectory(dx9)
endif()

if(WIN32 AND USE_DX11)
    add_subdirectory(dx11)
endif()
