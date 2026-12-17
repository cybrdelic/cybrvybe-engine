cmake_minimum_required(VERSION 3.24)
project(cybrvybe_engine VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Optional shared external dependency cache (survives deleting build/, avoids re-cloning 400 MB DLSS SDK + glslang!)
set(AETHER_DEPS_DIR "" CACHE PATH "Shared directory for FetchContent third-party dependencies")
if(NOT AETHER_DEPS_DIR AND DEFINED ENV{AETHER_DEPS_DIR} AND NOT "$ENV{AETHER_DEPS_DIR}" STREQUAL "")
    set(AETHER_DEPS_DIR "$ENV{AETHER_DEPS_DIR}")
elseif(NOT AETHER_DEPS_DIR AND DEFINED ENV{USERPROFILE} AND EXISTS "$ENV{USERPROFILE}/.cache/aether_deps/stb-src/stb_image.h")
    file(TO_CMAKE_PATH "$ENV{USERPROFILE}/.cache/aether_deps" AETHER_DEPS_DIR)
endif()
if(AETHER_DEPS_DIR)
    set(FETCHCONTENT_BASE_DIR "${AETHER_DEPS_DIR}" CACHE PATH "" FORCE)
endif()

include(FetchContent)
set(FETCHCONTENT_QUIET OFF)
set(_AETHER_FC_DIR "${CMAKE_BINARY_DIR}/_deps")
if(FETCHCONTENT_BASE_DIR)
    set(_AETHER_FC_DIR "${FETCHCONTENT_BASE_DIR}")
endif()
if(EXISTS "${_AETHER_FC_DIR}/stb-src/stb_image.h")
    set(FETCHCONTENT_FULLY_DISCONNECTED ON CACHE BOOL "" FORCE)
else()
    set(FETCHCONTENT_UPDATES_DISCONNECTED ON CACHE BOOL "" FORCE)
endif()

# 1. Vulkan Headers & Volk
FetchContent_Declare(
    vulkan_headers
    GIT_REPOSITORY https://github.com/KhronosGroup/Vulkan-Headers.git
    GIT_TAG vulkan-sdk-1.3.296.0
    GIT_SHALLOW TRUE
)
FetchContent_Declare(
    volk
    GIT_REPOSITORY https://github.com/zeux/volk.git
    GIT_TAG vulkan-sdk-1.3.296.0
    GIT_SHALLOW TRUE
)
FetchContent_Declare(
    vma
    GIT_REPOSITORY https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator.git
    GIT_TAG v3.1.0
    GIT_SHALLOW TRUE
)

# 2. GLFW
set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    glfw
    GIT_REPOSITORY https://github.com/glfw/glfw.git
    GIT_TAG 3.4
    GIT_SHALLOW TRUE
    BINARY_DIR "${CMAKE_BINARY_DIR}/_deps_local/glfw-build"
)

# 3. GLM
FetchContent_Declare(
    glm
    GIT_REPOSITORY https://github.com/g-truc/glm.git
    BINARY_DIR "${CMAKE_BINARY_DIR}/_deps_local/glm-build"
    GIT_TAG 1.0.1
    GIT_SHALLOW TRUE
)

# 4. Dear ImGui
FetchContent_Declare(
    imgui
    GIT_REPOSITORY https://github.com/ocornut/imgui.git
    GIT_TAG v1.91.5
    GIT_SHALLOW TRUE
)

# 5. stb & cgltf
FetchContent_Declare(
    stb
    GIT_REPOSITORY https://github.com/nothings/stb.git
    GIT_TAG master
    GIT_SHALLOW TRUE
)
FetchContent_Declare(
    cgltf
    GIT_REPOSITORY https://github.com/jkuhlmann/cgltf.git
    GIT_TAG v1.14
    GIT_SHALLOW TRUE
)

# 6. glslang (embedded GLSL 4.60 -> SPIR-V 1.6 compiler)
set(ENABLE_OPT OFF CACHE BOOL "" FORCE)
set(ENABLE_HLSL OFF CACHE BOOL "" FORCE)
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(ENABLE_SPVREMAPPER OFF CACHE BOOL "" FORCE)
set(ALLOW_EXTERNAL_SPIRV_TOOLS OFF CACHE BOOL "" FORCE)
set(BUILD_EXTERNAL OFF CACHE BOOL "" FORCE)
set(ENABLE_GLSLANG_BINARIES OFF CACHE BOOL "" FORCE)
set(SKIP_GLSLANG_INSTALL ON CACHE BOOL "" FORCE)
FetchContent_Declare(
    glslang
    GIT_REPOSITORY https://github.com/KhronosGroup/glslang.git
    GIT_TAG 15.0.0
    GIT_SHALLOW TRUE
    BINARY_DIR "${CMAKE_BINARY_DIR}/_deps_local/glslang-build"
)

FetchContent_MakeAvailable(
    vulkan_headers
    volk
    vma
    glfw
    glm
    imgui
    stb
    cgltf
    glslang
)

if (TARGET volk)
    target_include_directories(volk PUBLIC ${vulkan_headers_SOURCE_DIR}/include)
endif()

# Static volk library (never link vulkan-1.lib directly)
add_library(aether_volk STATIC
    ${volk_SOURCE_DIR}/volk.c
)
target_include_directories(aether_volk PUBLIC
    ${volk_SOURCE_DIR}
    ${vulkan_headers_SOURCE_DIR}/include
)
target_compile_definitions(aether_volk PUBLIC
    VK_NO_PROTOTYPES
    VK_USE_PLATFORM_WIN32_KHR
)

# Static Dear ImGui library with GLFW + Vulkan Dynamic Rendering backends
add_library(aether_imgui STATIC
    ${imgui_SOURCE_DIR}/imgui.cpp
    ${imgui_SOURCE_DIR}/imgui_demo.cpp
    ${imgui_SOURCE_DIR}/imgui_draw.cpp
    ${imgui_SOURCE_DIR}/imgui_tables.cpp
    ${imgui_SOURCE_DIR}/imgui_widgets.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_vulkan.cpp
)
target_include_directories(aether_imgui PUBLIC
    ${imgui_SOURCE_DIR}
    ${imgui_SOURCE_DIR}/backends
)
target_link_libraries(aether_imgui PUBLIC
    aether_volk
    glfw
)
target_compile_definitions(aether_imgui PUBLIC
    VK_NO_PROTOTYPES
    IMGUI_IMPL_VULKAN_NO_PROTOTYPES
    IMGUI_IMPL_VULKAN_USE_VOLK
)

# Header-only interface wrappers
add_library(aether_deps INTERFACE)
target_include_directories(aether_deps INTERFACE
    ${vma_SOURCE_DIR}/include
    ${glm_SOURCE_DIR}
    ${stb_SOURCE_DIR}
    ${cgltf_SOURCE_DIR}
    ${glslang_SOURCE_DIR}
)
target_compile_definitions(aether_deps INTERFACE
    GLM_FORCE_RADIANS
    GLM_FORCE_DEPTH_ZERO_TO_ONE
    GLM_ENABLE_EXPERIMENTAL
    VMA_STATIC_VULKAN_FUNCTIONS=0
    VMA_DYNAMIC_VULKAN_FUNCTIONS=1
)

# 7. Jolt Physics v5.2.0 (isolated behind aether_jolt_bridge static lib: zero header/macro leakage into aether_core!)
set(TARGET_UNIT_TESTS OFF CACHE BOOL "" FORCE)
set(TARGET_HELLO_WORLD OFF CACHE BOOL "" FORCE)
set(TARGET_PERFORMANCE_TEST OFF CACHE BOOL "" FORCE)
set(TARGET_SAMPLES OFF CACHE BOOL "" FORCE)
set(TARGET_VIEWER OFF CACHE BOOL "" FORCE)
set(USE_STATIC_MSVC_RUNTIME_LIBRARY OFF CACHE BOOL "" FORCE)
set(INTERPROCEDURAL_OPTIMIZATION OFF CACHE BOOL "" FORCE)
set(OVERRIDE_CXX_FLAGS OFF CACHE BOOL "" FORCE)
set(ENABLE_ALL_WARNINGS OFF CACHE BOOL "" FORCE)
set(CPP_RTTI_ENABLED ON CACHE BOOL "" FORCE)
set(CPP_EXCEPTIONS_ENABLED ON CACHE BOOL "" FORCE)
set(DEBUG_RENDERER_IN_DEBUG_AND_RELEASE OFF CACHE BOOL "" FORCE)
set(PROFILER_IN_DEBUG_AND_RELEASE OFF CACHE BOOL "" FORCE)
set(ENABLE_OBJECT_STREAM OFF CACHE BOOL "" FORCE)
set(ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
set(FLOATING_POINT_EXCEPTIONS_ENABLED OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    joltphysics
    GIT_REPOSITORY https://github.com/jrouwe/JoltPhysics.git
    GIT_TAG v5.2.0
    GIT_SHALLOW TRUE
    SOURCE_SUBDIR Build
    BINARY_DIR "${CMAKE_BINARY_DIR}/_deps_local/jolt-build"
)
FetchContent_MakeAvailable(joltphysics)

add_library(aether_jolt_bridge STATIC
    src/physics/jolt_destruction_world.cpp
)
target_include_directories(aether_jolt_bridge PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(aether_jolt_bridge PRIVATE
    Jolt
    aether_deps
    aether_volk
)
target_compile_definitions(aether_jolt_bridge PRIVATE
    NOMINMAX
    WIN32_LEAN_AND_MEAN
)
if (MSVC)
    target_compile_options(aether_jolt_bridge PRIVATE /W3 /O2 /MP /EHsc)
endif()

# 8. CYBR MOTION (Zero-Python Pure C++20 76-Muscle Active Ragdoll & Zero-Root RL)
set(_default_cybr_motion "${CMAKE_CURRENT_SOURCE_DIR}/third_party/cybr-motion")
if(NOT EXISTS "${_default_cybr_motion}/CMakeLists.txt")
    set(_default_cybr_motion "${CMAKE_CURRENT_SOURCE_DIR}/../cybr-motion")
endif()
set(CYBR_MOTION_DIR "${_default_cybr_motion}" CACHE PATH "Path to cybr-motion library")
if(NOT EXISTS "${CYBR_MOTION_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "cybr-motion not found at ${CYBR_MOTION_DIR}. Set -DCYBR_MOTION_DIR=<path>.")
endif()
set(CYBR_MOTION_BUILD_TESTS OFF CACHE BOOL "" FORCE)
add_subdirectory("${CYBR_MOTION_DIR}" "${CMAKE_BINARY_DIR}/_deps/cybr_motion-build")

# Optional pluggable world modules & standalone executable targets
option(AETHER_WITH_ISLA_VISTA "Build built-in Isla Vista world module" OFF)
option(AETHER_WITH_YOSEMITE_FOREST "Build built-in Yosemite Forest world module" OFF)
option(AETHER_BUILD_APPS "Build cybrvybe_engine and cybrvybe_studio executables" ON)

# Core static library shared between CLI (cybrvybe_engine), GUI (cybrvybe_studio), and thin world repos
set(AETHER_CORE_SOURCES
    src/core/log.cpp
    src/core/engine_config.cpp
    src/core/job_system.cpp
    src/scene/mesh.cpp
    src/scene/skeleton.cpp
    src/scene/aether_pack_io.cpp
    src/scene/gltf_loader.cpp
    src/scene/scene.cpp
    src/scene/scene_character.cpp
    src/scene/scene_weather_fx.cpp
    src/scene/showcases.cpp
    src/scene/world_registry.cpp
    src/scene/scene_pack.cpp
    src/scene/codex_kino_and_spawner.cpp
    src/physics/physics.cpp
    src/physics/active_ragdoll_bridge.cpp
    src/gpu/vk_context.cpp
    src/gpu/vk_swapchain.cpp
    src/gpu/vk_resources.cpp
    src/gpu/shader_compiler.cpp
    src/gpu/vk_accel.cpp
    src/gpu/vk_accel_blas.cpp
    src/gpu/vk_accel_tlas.cpp
    src/gpu/render_graph.cpp
    src/gpu/dlss_context.cpp
    src/renderer/renderer.cpp
    src/renderer/renderer_frame.cpp
    src/renderer/renderer_capture.cpp
    src/gameplay/camera.cpp
    src/gameplay/character_controller.cpp
    src/gameplay/character_weapons.cpp
    src/gameplay/character_camera.cpp
    src/gameplay/controller.cpp
    src/gameplay/fracture_bank.cpp
    src/gameplay/building_blueprint.cpp
    src/gameplay/bay_carver.cpp
    src/gameplay/structural_solver.cpp
    src/gameplay/collapse_orchestrator.cpp
    src/gameplay/destruction_core.cpp
    src/gameplay/destruction_carve.cpp
    src/gameplay/destruction_internals.cpp
    src/gameplay/destruction_ballistics.cpp
    src/gameplay/street_life.cpp
    src/gameplay/street_walk.cpp
    src/gameplay/vehicle_sim.cpp
    src/gameplay/vehicle_damage.cpp
    src/gameplay/vehicle_traffic.cpp
    src/gameplay/weapon_audio.cpp
    src/editor/scene_modifiers.cpp
    src/editor/ui.cpp
    src/app/cli_options.cpp
    src/app/self_tests.cpp
    src/app_entry.cpp
)
if (AETHER_WITH_ISLA_VISTA AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/scene/isla_vista/world_module.cpp")
    list(APPEND AETHER_CORE_SOURCES
        src/scene/isla_vista/module.cpp
        src/scene/isla_vista/world_upgrade.cpp
        src/scene/isla_vista/world_module.cpp
        src/scene/isla_vista/live_host.cpp
    )
endif()
if (AETHER_WITH_YOSEMITE_FOREST AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/scene/simulature_forest/world_module.cpp")
    list(APPEND AETHER_CORE_SOURCES
        src/scene/simulature_forest/module.cpp
        src/scene/simulature_forest/world_module.cpp
    )
endif()

add_library(aether_core OBJECT ${AETHER_CORE_SOURCES})
if (AETHER_WITH_ISLA_VISTA AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/scene/isla_vista/world_module.cpp")
    target_compile_definitions(aether_core PUBLIC AETHER_WITH_ISLA_VISTA=1)
endif()
if (AETHER_WITH_YOSEMITE_FOREST AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/scene/simulature_forest/world_module.cpp")
    target_compile_definitions(aether_core PUBLIC AETHER_WITH_YOSEMITE_FOREST=1)
endif()

# Keep SDL private to the input backend. GLFW owns the window and event loop.
add_library(aether_pad STATIC src/gameplay/gamepad.cpp)
target_include_directories(aether_pad PRIVATE src)
option(AETHER_GAMEPAD "Use SDL3 for controller input and rumble when available" ON)
if(AETHER_GAMEPAD)
    find_package(SDL3 3.2 QUIET CONFIG HINTS "${CMAKE_CURRENT_SOURCE_DIR}/out/pad-sdk/SDL3-3.2.28/cmake")
    if(SDL3_FOUND)
        target_link_libraries(aether_pad PRIVATE SDL3::SDL3)
        target_compile_definitions(aether_pad PRIVATE AETHER_SDL_PAD)
        if (WIN32 AND TARGET SDL3::SDL3-shared)
            set(AETHER_SDL3_DLL "$<TARGET_FILE:SDL3::SDL3-shared>" CACHE STRING "SDL3 shared library expression" FORCE)
            get_target_property(_sdl3_loc SDL3::SDL3-shared IMPORTED_LOCATION_RELEASE)
            if (NOT _sdl3_loc)
                get_target_property(_sdl3_loc SDL3::SDL3-shared IMPORTED_LOCATION)
            endif()
            if (_sdl3_loc AND EXISTS "${_sdl3_loc}")
                set(AETHER_SDL3_DLL_PATH "${_sdl3_loc}" CACHE FILEPATH "Resolved SDL3.dll path" FORCE)
            endif()
        endif()
    else()
        message(STATUS "Keyboard/mouse only. Install SDL3 or run scripts/setup_gamepad.ps1 and configure again.")
    endif()
endif()
target_link_libraries(aether_core PUBLIC aether_pad)

# Precompiled header for fast incremental C++ compiles (leaves VMA/stb/cgltf impl macros conflict-free)
target_precompile_headers(aether_core PRIVATE
    <volk.h>
    <glm/glm.hpp>
    <glm/gtc/matrix_transform.hpp>
    <glm/gtc/quaternion.hpp>
    <algorithm>
    <chrono>
    <cmath>
    <filesystem>
    <memory>
    <string>
    <unordered_map>
    <vector>
)

target_include_directories(aether_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(aether_core PUBLIC
    aether_volk
    aether_imgui
    aether_deps
    aether_jolt_bridge
    cybr::motion
    glfw
    glslang
    SPIRV
    glslang-default-resource-limits
)

target_compile_definitions(aether_core PUBLIC
    NOMINMAX
    WIN32_LEAN_AND_MEAN
    AETHER_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders"
)

# Optional NVIDIA DLSS 4.5 SDK (Super Resolution + Ray Reconstruction, Windows x64)
option(AETHER_ENABLE_DLSS "Enable NVIDIA DLSS 4.5 SR/RR via official NGX Vulkan SDK" ON)
set(AETHER_DLSS_SDK_DIR "")
if (AETHER_ENABLE_DLSS AND WIN32 AND CMAKE_SIZEOF_VOID_P EQUAL 8)
    if (EXISTS "${_AETHER_FC_DIR}/dlss_sdk-src/include/nvsdk_ngx_vk.h")
        set(AETHER_DLSS_SDK_DIR "${_AETHER_FC_DIR}/dlss_sdk-src")
    elseif (EXISTS "${CMAKE_BINARY_DIR}/_deps/dlss_sdk/include/nvsdk_ngx_vk.h")
        set(AETHER_DLSS_SDK_DIR "${CMAKE_BINARY_DIR}/_deps/dlss_sdk")
    else()
        FetchContent_Declare(
            dlss_sdk
            GIT_REPOSITORY https://github.com/NVIDIA/DLSS.git
            GIT_TAG v310.9.16
            GIT_SHALLOW TRUE
        )
        FetchContent_MakeAvailable(dlss_sdk)
        if (EXISTS "${dlss_sdk_SOURCE_DIR}/include/nvsdk_ngx_vk.h")
            set(AETHER_DLSS_SDK_DIR "${dlss_sdk_SOURCE_DIR}")
        endif()
    endif()
endif()

if (AETHER_DLSS_SDK_DIR)
    set(AETHER_DLSS_SDK_DIR "${AETHER_DLSS_SDK_DIR}" CACHE PATH "Resolved NVIDIA DLSS SDK directory" FORCE)
    message(STATUS "CYBRVYBE Engine: NVIDIA DLSS 4.5 SDK enabled from ${AETHER_DLSS_SDK_DIR}")
    target_include_directories(aether_core PRIVATE "${AETHER_DLSS_SDK_DIR}/include")
    target_compile_definitions(aether_core PUBLIC AETHER_HAS_DLSS=1)
    target_link_libraries(aether_core PUBLIC
        $<$<CONFIG:Debug>:${AETHER_DLSS_SDK_DIR}/lib/Windows_x86_64/x64/nvsdk_ngx_d_dbg.lib>
        $<$<NOT:$<CONFIG:Debug>>:${AETHER_DLSS_SDK_DIR}/lib/Windows_x86_64/x64/nvsdk_ngx_d.lib>
    )
else()
    target_compile_definitions(aether_core PUBLIC AETHER_HAS_DLSS=0)
endif()

if (MSVC)
    target_compile_options(aether_core PRIVATE /W3 /O2 /MP /EHsc /bigobj)
else()
    target_compile_options(aether_core PRIVATE -Wall -Wextra -O3)
endif()

# Single race-free runtime asset sync target (usable both standalone and when embedded by thin world repos!)
if (CMAKE_CONFIGURATION_TYPES)
    set(_AETHER_OUT_DIR "${CMAKE_BINARY_DIR}/$<CONFIG>")
else()
    set(_AETHER_OUT_DIR "${CMAKE_BINARY_DIR}")
endif()
if (AETHER_DLSS_SDK_DIR)
    add_custom_target(aether_runtime_assets
        COMMAND ${CMAKE_COMMAND} -E make_directory "${_AETHER_OUT_DIR}"
        COMMAND ${CMAKE_COMMAND} -DSRC_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders" -DDST_DIR="${_AETHER_OUT_DIR}/shaders" -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/sync_shaders.cmake"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${AETHER_DLSS_SDK_DIR}/lib/Windows_x86_64/rel/nvngx_dlss.dll" "${_AETHER_OUT_DIR}/nvngx_dlss.dll"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${AETHER_DLSS_SDK_DIR}/lib/Windows_x86_64/rel/nvngx_dlssd.dll" "${_AETHER_OUT_DIR}/nvngx_dlssd.dll"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${AETHER_DLSS_SDK_DIR}/lib/Windows_x86_64/rel/nvngx_dlssg.dll" "${_AETHER_OUT_DIR}/nvngx_dlssg.dll"
        COMMENT "Syncing shaders (excluding .cache) and DLSS runtime DLLs"
    )
else()
    add_custom_target(aether_runtime_assets
        COMMAND ${CMAKE_COMMAND} -E make_directory "${_AETHER_OUT_DIR}"
        COMMAND ${CMAKE_COMMAND} -DSRC_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders" -DDST_DIR="${_AETHER_OUT_DIR}/shaders" -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/sync_shaders.cmake"
        COMMENT "Syncing shaders (excluding .cache)"
    )
endif()

# Discover MuJoCo 3.3.7 runtime DLL once so both engine executables and thin world repos can stage it
set(AETHER_MUJOCO_DLL "" CACHE FILEPATH "Optional path to mujoco.dll for runtime staging")
if (WIN32 AND NOT AETHER_MUJOCO_DLL)
    foreach(_mj_cand
        "${CYBR_MOTION_DIR}/assets/bin/mujoco.dll"
        "${CYBR_MOTION_DIR}/third_party/mujoco/bin/mujoco.dll"
        "$ENV{LOCALAPPDATA}/Programs/Python/Python312/Lib/site-packages/mujoco/mujoco.dll"
        "$ENV{LOCALAPPDATA}/Programs/Python/Python311/Lib/site-packages/mujoco/mujoco.dll"
        "${CMAKE_CURRENT_SOURCE_DIR}/../mujoco-anatomy-parkour/.venv_gpu/Lib/site-packages/mujoco/mujoco.dll"
    )
        if (EXISTS "${_mj_cand}" AND NOT AETHER_MUJOCO_DLL)
            set(AETHER_MUJOCO_DLL "${_mj_cand}" CACHE FILEPATH "Optional path to mujoco.dll for runtime staging" FORCE)
        endif()
    endforeach()
endif()
if (AETHER_MUJOCO_DLL)
    message(STATUS "CYBRVYBE: MuJoCo runtime DLL available at ${AETHER_MUJOCO_DLL}")
endif()

# Helper function for thin world repos (e.g. cybrvybe-forest) to stage runtime DLLs + shaders next to their exe
function(aether_stage_runtime_deps target_name)
    add_dependencies(${target_name} aether_runtime_assets)
    if (WIN32)
        if (AETHER_DLSS_SDK_DIR)
            add_custom_command(TARGET ${target_name} POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different "${AETHER_DLSS_SDK_DIR}/lib/Windows_x86_64/rel/nvngx_dlss.dll" "$<TARGET_FILE_DIR:${target_name}>/nvngx_dlss.dll"
                COMMAND ${CMAKE_COMMAND} -E copy_if_different "${AETHER_DLSS_SDK_DIR}/lib/Windows_x86_64/rel/nvngx_dlssd.dll" "$<TARGET_FILE_DIR:${target_name}>/nvngx_dlssd.dll"
                COMMAND ${CMAKE_COMMAND} -E copy_if_different "${AETHER_DLSS_SDK_DIR}/lib/Windows_x86_64/rel/nvngx_dlssg.dll" "$<TARGET_FILE_DIR:${target_name}>/nvngx_dlssg.dll"
            )
        endif()
        if (AETHER_MUJOCO_DLL AND EXISTS "${AETHER_MUJOCO_DLL}")
            add_custom_command(TARGET ${target_name} POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different "${AETHER_MUJOCO_DLL}" "$<TARGET_FILE_DIR:${target_name}>/mujoco.dll"
            )
        endif()
        if (AETHER_SDL3_DLL_PATH AND EXISTS "${AETHER_SDL3_DLL_PATH}")
            add_custom_command(TARGET ${target_name} POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different "${AETHER_SDL3_DLL_PATH}" "$<TARGET_FILE_DIR:${target_name}>"
            )
        elseif (TARGET SDL3::SDL3-shared)
            add_custom_command(TARGET ${target_name} POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:SDL3::SDL3-shared>" "$<TARGET_FILE_DIR:${target_name}>"
            )
        endif()
    endif()
endfunction()

if (AETHER_BUILD_APPS)
    set(AETHER_WIN32_RC "")
    if (WIN32)
        set(AETHER_WIN32_RC assets/aether.rc)
    endif()

    # Console executable (benchmarks, headless renders, --self-test)
    add_executable(cybrvybe_engine src/main.cpp ${AETHER_WIN32_RC})
    target_link_libraries(cybrvybe_engine PRIVATE aether_core)
    if (MSVC)
        target_link_options(cybrvybe_engine PRIVATE /INCREMENTAL)
    endif()
    aether_stage_runtime_deps(cybrvybe_engine)

    # Windows GUI executable (interactive desktop studio without console window)
    add_executable(cybrvybe_studio WIN32 src/main.cpp ${AETHER_WIN32_RC})
    target_link_libraries(cybrvybe_studio PRIVATE aether_core)
    if (MSVC)
        set_target_properties(cybrvybe_studio PROPERTIES LINK_FLAGS "/ENTRY:mainCRTStartup")
    endif()
    aether_stage_runtime_deps(cybrvybe_studio)

    if(AETHER_WITH_ISLA_VISTA AND AETHER_GAMEPAD AND SDL3_FOUND)
        add_executable(check_walk EXCLUDE_FROM_ALL src/gameplay/check_walk.cpp)
        target_link_libraries(check_walk PRIVATE aether_core SDL3::SDL3)
        aether_stage_runtime_deps(check_walk)
    endif()
endif()
