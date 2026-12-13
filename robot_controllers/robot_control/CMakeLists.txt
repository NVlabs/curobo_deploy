# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.22)

project(robot_control VERSION 0.1.0 LANGUAGES CXX)

option(ROBOT_CONTROL_BUILD_TESTS "Build generic robot_control tests" ON)
option(ROBOT_CONTROL_ENABLE_NATIVE_CPU "Optimize release builds for the build CPU" ON)

add_library(robot_control STATIC src/rnea.cpp)
target_compile_features(robot_control PUBLIC cxx_std_20)
target_include_directories(robot_control PUBLIC include)
target_compile_options(robot_control PRIVATE
    -Wall
    -Wextra
    -Wpedantic
    -Wconversion
    -Wshadow
)

if(ROBOT_CONTROL_ENABLE_NATIVE_CPU AND NOT CMAKE_CROSSCOMPILING
   AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    include(CheckCXXCompilerFlag)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
        set(native_cpu_flag "-mcpu=native")
    else()
        set(native_cpu_flag "-march=native")
    endif()
    check_cxx_compiler_flag("${native_cpu_flag}" ROBOT_CONTROL_HAS_NATIVE_CPU_FLAG)
    if(ROBOT_CONTROL_HAS_NATIVE_CPU_FLAG)
        set_property(TARGET robot_control PROPERTY ROBOT_CONTROL_NATIVE_CPU_FLAG
            "${native_cpu_flag}")
        target_compile_options(robot_control PRIVATE
            "$<$<CONFIG:Release,RelWithDebInfo>:${native_cpu_flag}>")
    endif()
endif()

if(ROBOT_CONTROL_BUILD_TESTS)
    enable_testing()
    function(robot_control_add_test target source)
        add_executable(${target} ${source})
        target_link_libraries(${target} PRIVATE robot_control)
        target_compile_options(${target} PRIVATE -UNDEBUG)
        add_test(NAME ${target} COMMAND ${target})
    endfunction()

    robot_control_add_test(robot_control_rnea_test tests/rnea_test.cpp)
    robot_control_add_test(robot_control_impedance_test tests/impedance_test.cpp)
    robot_control_add_test(robot_control_safety_test tests/safety_test.cpp)
endif()
