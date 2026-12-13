# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.22)

project(yam_controller VERSION 0.1.0 LANGUAGES CXX)

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(FATAL_ERROR "yam_controller supports Ubuntu/Linux only")
endif()

option(YAM_ENABLE_SOCKETCAN "Build the Linux SocketCAN backend" ON)
option(YAM_BUILD_TESTS "Build controller unit tests" ON)
set(YAM_VCAN_TEST_INTERFACE "vcan0" CACHE STRING
    "Virtual CAN interface for the optional offline SocketCAN integration test")

if(YAM_BUILD_TESTS)
    enable_testing()
endif()

set(ROBOT_CONTROL_BUILD_TESTS "${YAM_BUILD_TESTS}")
add_subdirectory(
    "${CMAKE_CURRENT_SOURCE_DIR}/../robot_control"
    "${CMAKE_CURRENT_BINARY_DIR}/robot_control"
)

find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_package(Threads REQUIRED)

if(DEFINED ENV{ROBOT_ASSETS_ROOT})
    set(_yam_assets_root "$ENV{ROBOT_ASSETS_ROOT}")
else()
    get_filename_component(_yam_assets_root
        "${CMAKE_CURRENT_SOURCE_DIR}/../../../robot_assets" ABSOLUTE)
endif()
set(YAM_URDF_PATH
    "${_yam_assets_root}/robots/yam/yam_single.urdf"
    CACHE FILEPATH "YAM URDF used to generate the fixed CPU dynamics model"
)
if(NOT EXISTS "${YAM_URDF_PATH}")
    message(FATAL_ERROR
        "Missing external YAM model: ${YAM_URDF_PATH}. "
        "Run ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/download_assets.py "
        "before configuring, or set -DYAM_URDF_PATH to a prepared model.")
endif()
set(YAM_GENERATED_INCLUDE_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
set(YAM_GENERATED_MODEL
    "${YAM_GENERATED_INCLUDE_DIR}/yam_controller/yam_model_generated.hpp"
)
add_custom_command(
    OUTPUT "${YAM_GENERATED_MODEL}"
    COMMAND "${Python3_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/../robot_control/tools/generate_urdf_header.py"
        "${YAM_URDF_PATH}"
        "${YAM_GENERATED_MODEL}"
        --payload-frame ee_link
        --namespace yam::generated
    DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/../robot_control/tools/generate_urdf_header.py"
        "${YAM_URDF_PATH}"
    COMMENT "Generating fixed YAM CPU dynamics model from URDF"
    VERBATIM
)

add_library(yam_controller_core STATIC
    src/config.cpp
    src/controller.cpp
    src/fake_robot_io.cpp
    src/fixed_rnea_dynamics.cpp
    src/trajectory.cpp
    src/retimed_spline.cpp
    src/unix_socket_server.cpp
    "${YAM_GENERATED_MODEL}"
)

target_compile_features(yam_controller_core PUBLIC cxx_std_20)
target_include_directories(yam_controller_core PUBLIC
    "${YAM_GENERATED_INCLUDE_DIR}"
    include
)
target_link_libraries(yam_controller_core PUBLIC robot_control)
target_compile_options(yam_controller_core PRIVATE
    -Wall
    -Wextra
    -Wpedantic
    -Wconversion
    -Wshadow
)
get_target_property(native_cpu_flag robot_control ROBOT_CONTROL_NATIVE_CPU_FLAG)
if(native_cpu_flag)
    target_compile_options(yam_controller_core PRIVATE
        "$<$<CONFIG:Release,RelWithDebInfo>:${native_cpu_flag}>")
endif()

if(YAM_ENABLE_SOCKETCAN)
    target_sources(yam_controller_core PRIVATE
        src/gripper_calibration.cpp
        src/socketcan_robot_io.cpp
    )
    target_compile_definitions(yam_controller_core PUBLIC YAM_HAS_SOCKETCAN=1)

    add_executable(yam_can_diagnostic src/socketcan_diagnostic.cpp)
    target_compile_features(yam_can_diagnostic PRIVATE cxx_std_20)
    target_include_directories(yam_can_diagnostic PRIVATE include)
    target_link_libraries(yam_can_diagnostic PRIVATE robot_control)
    target_compile_options(yam_can_diagnostic PRIVATE
        -Wall -Wextra -Wpedantic -Wconversion -Wshadow)

    add_executable(yam_joint_state_query
        src/gripper_calibration.cpp
        src/joint_state_query.cpp
        src/socketcan_robot_io.cpp
    )
    target_compile_features(yam_joint_state_query PRIVATE cxx_std_20)
    target_include_directories(yam_joint_state_query PRIVATE include)
    target_compile_definitions(yam_joint_state_query PRIVATE YAM_HAS_SOCKETCAN=1)
    target_link_libraries(yam_joint_state_query PRIVATE robot_control)
    target_compile_options(yam_joint_state_query PRIVATE
        -Wall -Wextra -Wpedantic -Wconversion -Wshadow)

    add_executable(yam_gripper_calibration
        src/gripper_calibration.cpp
        src/gripper_calibration_cli.cpp
    )
    target_compile_features(yam_gripper_calibration PRIVATE cxx_std_20)
    target_include_directories(yam_gripper_calibration PRIVATE include)
    target_compile_definitions(yam_gripper_calibration PRIVATE YAM_HAS_SOCKETCAN=1)
    target_link_libraries(yam_gripper_calibration PRIVATE robot_control)
    target_compile_options(yam_gripper_calibration PRIVATE
        -Wall -Wextra -Wpedantic -Wconversion -Wshadow)

    add_executable(yam_gravity_comp_test src/gravity_comp_test.cpp)
    target_compile_features(yam_gravity_comp_test PRIVATE cxx_std_20)
    target_link_libraries(yam_gravity_comp_test PRIVATE yam_controller_core)
    target_compile_options(yam_gravity_comp_test PRIVATE
        -Wall -Wextra -Wpedantic -Wconversion -Wshadow)
endif()

add_executable(yam_controller src/main.cpp)
target_link_libraries(yam_controller PRIVATE yam_controller_core Threads::Threads)

install(TARGETS yam_controller RUNTIME DESTINATION bin)
if(YAM_ENABLE_SOCKETCAN)
    install(TARGETS yam_can_diagnostic yam_joint_state_query yam_gripper_calibration
        yam_gravity_comp_test
        RUNTIME DESTINATION bin)
endif()
install(FILES __init__.py yam_controller_client.py motion_client.py process_client.py spline_commands.py
    DESTINATION share/yam_controller/python/yam_controller)
install(FILES deploy/yam-controller.service DESTINATION share/yam_controller/systemd)
install(FILES
    deploy/90-yam-controller-housekeeping.conf
    deploy/yam-controller-kernel-args.txt
    DESTINATION share/yam_controller/systemd
)
install(FILES tools/controller_tools.py DESTINATION share/yam_controller/tools)
install(FILES docs/motion_viewer.md DESTINATION share/yam_controller/docs)
install(PROGRAMS
    deploy/verify_cpu_isolation.py
    scripts/setup_vcan.py
    tools/single_joint_tracking_test.py
    tools/friction_calibration.py
    tools/motion_viewer.py
    tools/export_motion_visual.py
    DESTINATION share/yam_controller/tools
)

if(YAM_BUILD_TESTS)
    function(yam_add_cpp_test target source)
        add_executable(${target} ${source})
        target_link_libraries(${target} PRIVATE yam_controller_core)
        target_compile_options(${target} PRIVATE -UNDEBUG)
        add_test(NAME ${target} COMMAND ${target})
    endfunction()

    yam_add_cpp_test(yam_trajectory_test tests/trajectory_test.cpp)
    yam_add_cpp_test(yam_retimed_spline_test tests/retimed_spline_test.cpp)
    yam_add_cpp_test(yam_controller_test tests/controller_test.cpp)
    target_link_libraries(yam_controller_test PRIVATE Threads::Threads)
    yam_add_cpp_test(yam_control_filters_test tests/control_filters_test.cpp)
    yam_add_cpp_test(yam_realtime_allocation_test tests/realtime_allocation_test.cpp)
    target_link_libraries(yam_realtime_allocation_test PRIVATE Threads::Threads)
    set_tests_properties(yam_realtime_allocation_test PROPERTIES TIMEOUT 10)
    yam_add_cpp_test(yam_dm_protocol_test tests/dm_protocol_test.cpp)
    yam_add_cpp_test(yam_dynamics_test tests/dynamics_test.cpp)

    add_test(
        NAME yam_ipc_integration_test
        COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/ipc_integration_test.py"
            "$<TARGET_FILE:yam_controller>"
            "${CMAKE_CURRENT_SOURCE_DIR}/.."
    )
    add_test(
        NAME yam_process_client_integration_test
        COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/process_client_integration_test.py"
            "$<TARGET_FILE:yam_controller>"
            "${CMAKE_CURRENT_SOURCE_DIR}/.."
    )

    add_test(
        NAME yam_friction_calibration_test
        COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/friction_calibration_test.py"
    )
    set_tests_properties(yam_friction_calibration_test PROPERTIES SKIP_RETURN_CODE 77)

    add_test(
        NAME yam_motion_client_test
        COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/motion_client_test.py"
            "$<TARGET_FILE:yam_controller>"
    )
    add_test(NAME yam_robot_asset_test
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/robot_asset_test.py")
    set_tests_properties(yam_robot_asset_test PROPERTIES ENVIRONMENT "YAM_URDF_PATH=${YAM_URDF_PATH}")

    if(YAM_ENABLE_SOCKETCAN)
        yam_add_cpp_test(yam_socketcan_shutdown_test tests/socketcan_shutdown_test.cpp)
        foreach(syscall socket bind setsockopt close ioctl clock_gettime pselect recv send)
            target_link_options(yam_socketcan_shutdown_test PRIVATE "-Wl,--wrap=${syscall}")
        endforeach()
        add_test(
            NAME yam_vcan_integration_test
            COMMAND "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/vcan_integration_test.py"
                "$<TARGET_FILE:yam_controller>"
                "$<TARGET_FILE:yam_can_diagnostic>"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/dm_vcan_simulator.py"
                "${CMAKE_CURRENT_SOURCE_DIR}/.."
                "${YAM_VCAN_TEST_INTERFACE}"
        )
        set_tests_properties(yam_vcan_integration_test PROPERTIES SKIP_RETURN_CODE 77)
    endif()
endif()
