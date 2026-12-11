cmake_minimum_required(VERSION 3.20)
project(cybr_motion VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Reuse parent project's GLM target if embedded via add_subdirectory(); otherwise use bundled third_party/glm
if(NOT TARGET glm::glm AND NOT TARGET glm)
    find_package(glm QUIET)
    if(NOT TARGET glm::glm)
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/glm/glm/glm.hpp")
            add_library(cybr_motion_glm INTERFACE)
            target_include_directories(cybr_motion_glm INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/third_party/glm")
            add_library(glm::glm ALIAS cybr_motion_glm)
        else()
            include(FetchContent)
            FetchContent_Declare(
                glm
                GIT_REPOSITORY https://github.com/g-truc/glm.git
                GIT_TAG 1.0.1
                GIT_SHALLOW TRUE
            )
            FetchContent_MakeAvailable(glm)
        endif()
    endif()
endif()

add_library(cybr_motion STATIC
    src/retargeter.cpp
    src/ipc_client.cpp
    src/motion_matcher.cpp
    src/physanim_v7.cpp
    src/native_backend.cpp
    src/session.cpp
)
add_library(cybr::motion ALIAS cybr_motion)

target_include_directories(cybr_motion
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/mujoco/include
)

if(TARGET glm::glm)
    target_link_libraries(cybr_motion PUBLIC glm::glm)
elseif(TARGET glm)
    target_link_libraries(cybr_motion PUBLIC glm)
endif()

target_compile_definitions(cybr_motion PUBLIC
    GLM_FORCE_RADIANS
    GLM_ENABLE_EXPERIMENTAL
    CYBR_MOTION_ROOT_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
)

if(MSVC)
    target_compile_options(cybr_motion PRIVATE /W4 /EHsc $<$<CONFIG:Release>:/O2> $<$<CONFIG:RelWithDebInfo>:/O2>)
    target_compile_definitions(cybr_motion PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
else()
    target_compile_options(cybr_motion PRIVATE -Wall -Wextra $<$<CONFIG:Release>:-O3> $<$<CONFIG:RelWithDebInfo>:-O3>)
    target_link_libraries(cybr_motion PRIVATE ${CMAKE_DL_LIBS})
endif()

option(CYBR_MOTION_BUILD_TESTS "Build standalone C++ tests for cybr_motion" ${PROJECT_IS_TOP_LEVEL})
if(CYBR_MOTION_BUILD_TESTS)
    enable_testing()
    add_executable(cybr_motion_tests tests/test_cybr_motion.cpp)
    target_link_libraries(cybr_motion_tests PRIVATE cybr::motion)
    add_test(NAME cybr_motion_unit_and_ipc COMMAND cybr_motion_tests)
endif()
