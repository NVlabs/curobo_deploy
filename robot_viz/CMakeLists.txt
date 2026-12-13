# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.25)

project(robot_viz VERSION 0.1.0 LANGUAGES CXX CUDA)

install(FILES LICENSE THIRD_PARTY_NOTICES.md DESTINATION share/licenses/robot_viz)

include(FetchContent)

option(VIZ_BUILD_PYTHON "Build the Python extension" ON)
option(VIZ_BUILD_TESTS "Build CPU-only public API and CUDA contract tests" OFF)
option(VIZ_WITH_CUROBO "Enable articulated robots with cuRobo GPU kinematics" OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()

find_package(CUDAToolkit 13.0 REQUIRED)
find_package(OpenGL REQUIRED)
find_package(GLEW REQUIRED)
find_package(GLUT REQUIRED)

if(VIZ_WITH_CUROBO)
    get_filename_component(_viz_default_curobo_root
        "${CMAKE_CURRENT_SOURCE_DIR}/../../curobo_dev" ABSOLUTE)
    set(VIZ_CUROBO_ROOT "${_viz_default_curobo_root}" CACHE PATH
        "Path to the approved curobo_dev checkout")
    if(NOT EXISTS "${VIZ_CUROBO_ROOT}/cpp_runtime/robot/CMakeLists.txt")
        message(FATAL_ERROR
            "VIZ_CUROBO_ROOT must point to curobo_dev with cpp_runtime/robot")
    endif()
    if(NOT TARGET curobo_robot_runtime)
        block(SCOPE_FOR VARIABLES)
            set(BUILD_TESTING OFF)
            add_subdirectory("${VIZ_CUROBO_ROOT}/cpp_runtime/robot"
                             "${CMAKE_CURRENT_BINARY_DIR}/curobo_robot_runtime"
                             EXCLUDE_FROM_ALL)
        endblock()
    else()
        get_target_property(_viz_curobo_source curobo_robot_runtime SOURCE_DIR)
        file(REAL_PATH "${VIZ_CUROBO_ROOT}/cpp_runtime/robot" _viz_expected_curobo_source)
        if(NOT _viz_curobo_source STREQUAL _viz_expected_curobo_source)
            message(FATAL_ERROR "The pipeline and viewer must use the same cuRobo source")
        endif()
    endif()
endif()

FetchContent_Declare(
    imgui
    GIT_REPOSITORY https://github.com/ocornut/imgui.git
    GIT_TAG v1.92.8
    GIT_SHALLOW TRUE
)
FetchContent_MakeAvailable(imgui)

# The NVENC interface is a header-only C API loaded from the NVIDIA driver at
# runtime. Pin NVIDIA's copy of the Video Codec SDK header so builds do not
# depend on a system development package.
FetchContent_Declare(
    nvcodec_header
    GIT_REPOSITORY https://github.com/NVIDIA/VideoProcessingFramework.git
    GIT_TAG 529fb192f22ec305b8b237ed9e6014e171339c81
    GIT_SHALLOW TRUE
)
FetchContent_GetProperties(nvcodec_header)
if(NOT nvcodec_header_POPULATED)
    FetchContent_Populate(nvcodec_header)
endif()

add_library(viz STATIC
    src/viewer.cpp
    src/box_fitter.cu
    src/detection_scene.cu
    src/scored_instances.cu
    ${imgui_SOURCE_DIR}/imgui.cpp
    ${imgui_SOURCE_DIR}/imgui_draw.cpp
    ${imgui_SOURCE_DIR}/imgui_tables.cpp
    ${imgui_SOURCE_DIR}/imgui_widgets.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_glut.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_opengl3.cpp
)
add_library(viz::viz ALIAS viz)
if(VIZ_WITH_CUROBO)
    target_sources(viz PRIVATE src/robot.cu)
    target_link_libraries(viz PRIVATE curobo_robot_runtime)
else()
    target_sources(viz PRIVATE src/robot_disabled.cpp)
endif()

set_target_properties(viz PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(viz
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${imgui_SOURCE_DIR}
        ${imgui_SOURCE_DIR}/backends
        ${nvcodec_header_SOURCE_DIR}/src/TC/third_party
)
target_link_libraries(viz
    PUBLIC CUDA::cudart
    PRIVATE OpenGL::GL GLEW::GLEW GLUT::GLUT ${CMAKE_DL_LIBS}
)

if(VIZ_BUILD_PYTHON)
    find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(_video MODULE src/video_bindings.cpp)
    target_include_directories(_video PRIVATE ${nvcodec_header_SOURCE_DIR}/src/TC/third_party)
    target_link_libraries(_video PRIVATE CUDA::cuda_driver ${CMAKE_DL_LIBS})
    install(TARGETS _video LIBRARY DESTINATION robot_viz)
    pybind11_add_module(_viz MODULE src/python_bindings.cpp)
    target_link_libraries(_viz PRIVATE viz::viz)
    set_target_properties(_viz PROPERTIES INSTALL_RPATH "$ORIGIN")
    install(TARGETS _viz LIBRARY DESTINATION robot_viz)
    install(DIRECTORY python/robot_viz/ DESTINATION robot_viz
            FILES_MATCHING PATTERN "*.py")
    if(VIZ_WITH_CUROBO)
        install(TARGETS curobo_robot_runtime LIBRARY DESTINATION robot_viz)
    endif()
    if(VIZ_BUILD_TESTS)
        pybind11_add_module(_viz_contract_test MODULE tests/cuda_contract_module.cpp)
        target_include_directories(_viz_contract_test PRIVATE src ${CUDAToolkit_INCLUDE_DIRS})
    endif()
endif()

if(VIZ_BUILD_TESTS)
    enable_testing()
    # Only the opt-in decoder oracle links OpenH264; no runtime dependency.
    find_path(OPENH264_INCLUDE_DIR wels/codec_api.h)
    find_library(OPENH264_LIBRARY openh264)
    if(OPENH264_INCLUDE_DIR AND OPENH264_LIBRARY)
        add_executable(viz_h264_decode tests/h264_decode.cpp)
        target_include_directories(viz_h264_decode PRIVATE ${OPENH264_INCLUDE_DIR})
        target_link_libraries(viz_h264_decode PRIVATE ${OPENH264_LIBRARY})
    endif()
    add_executable(viz_public_api_test tests/public_api_test.cpp)
    target_link_libraries(viz_public_api_test PRIVATE viz::viz)
    target_compile_definitions(viz_public_api_test PRIVATE
        VIZ_EXPECT_CUROBO=$<BOOL:${VIZ_WITH_CUROBO}>)
    add_test(NAME viz_public_api COMMAND viz_public_api_test)
endif()

include(GNUInstallDirs)
install(TARGETS viz
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
