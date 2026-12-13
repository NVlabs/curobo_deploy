# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

if(ROBOT_PIPELINE_BUILD_PYTHON)
  find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
  find_package(pybind11 CONFIG REQUIRED)
endif()
find_package(Threads REQUIRED)
include(GNUInstallDirs)
find_package(CUDAToolkit REQUIRED)

if(NOT WARP_NATIVE_INCLUDE_DIR)
  if(NOT ROBOT_PIPELINE_BUILD_PYTHON)
    message(FATAL_ERROR "Set WARP_NATIVE_INCLUDE_DIR to Warp's native headers for the Python-free SceneFields mapper build")
  endif()
  execute_process(
      COMMAND "${Python_EXECUTABLE}" -c
              "import pathlib, warp; print(pathlib.Path(warp.__file__).resolve().parent / 'native')"
      OUTPUT_VARIABLE WARP_NATIVE_INCLUDE_DIR
      OUTPUT_STRIP_TRAILING_WHITESPACE
      RESULT_VARIABLE WARP_DISCOVERY_STATUS)
  if(NOT WARP_DISCOVERY_STATUS EQUAL 0)
    message(FATAL_ERROR
      "Warp native headers are required to build the SceneFields mapper; set WARP_NATIVE_INCLUDE_DIR")
  endif()
  set(WARP_NATIVE_INCLUDE_DIR "${WARP_NATIVE_INCLUDE_DIR}" CACHE PATH
      "Path to Warp native headers" FORCE)
endif()

get_filename_component(DEFAULT_CONTROLLERS_ROOT
    "${CMAKE_CURRENT_SOURCE_DIR}/../../robot_controllers" ABSOLUTE)
set(ROBOT_PIPELINE_CONTROLLERS_ROOT "${DEFAULT_CONTROLLERS_ROOT}" CACHE PATH
    "Path to robot_controllers; supplies the controller admission contract")
set(YAM_SOURCE "${ROBOT_PIPELINE_CONTROLLERS_ROOT}/yam_controller")
add_library(robot_deploy_execution SHARED admission.cpp controller_client.cpp task_executor.cpp
    "${YAM_SOURCE}/src/config.cpp" "${YAM_SOURCE}/src/trajectory.cpp"
    "${YAM_SOURCE}/src/retimed_spline.cpp")
add_library(robot_deploy::execution ALIAS robot_deploy_execution)
set_target_properties(robot_deploy_execution PROPERTIES EXPORT_NAME execution)
target_include_directories(robot_deploy_execution PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include> PRIVATE "${YAM_SOURCE}/include"
    "${ROBOT_PIPELINE_CONTROLLERS_ROOT}/robot_control/include")
target_compile_features(robot_deploy_execution PUBLIC cxx_std_20)
target_link_libraries(robot_deploy_execution PRIVATE Threads::Threads)

get_filename_component(
    DEFAULT_CUROBO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../curobo_dev" ABSOLUTE)
set(ROBOT_PIPELINE_CUROBO_ROOT "${DEFAULT_CUROBO_ROOT}" CACHE PATH
    "Path to the approved curobo_dev checkout")
if(NOT EXISTS "${ROBOT_PIPELINE_CUROBO_ROOT}/cpp_runtime/robot/CMakeLists.txt")
  message(FATAL_ERROR "ROBOT_PIPELINE_CUROBO_ROOT must point to curobo_dev")
endif()
block(SCOPE_FOR VARIABLES)
  set(BUILD_TESTING OFF)
  add_subdirectory("${ROBOT_PIPELINE_CUROBO_ROOT}/cpp_runtime/robot"
      "${CMAKE_CURRENT_BINARY_DIR}/curobo_robot_runtime" EXCLUDE_FROM_ALL)
endblock()
set(ROBOT_PIPELINE_CLUSTER_KERNELS "" CACHE PATH
    "Target-exported cuRobo Cluster fitting kernel directory")
if(NOT EXISTS "${ROBOT_PIPELINE_CLUSTER_KERNELS}/cluster_sphere_fit.meta")
  message(FATAL_ERROR "Export cuRobo Cluster kernels with export_cluster_sphere_fit.py and set ROBOT_PIPELINE_CLUSTER_KERNELS")
endif()
file(STRINGS "${ROBOT_PIPELINE_CLUSTER_KERNELS}/cluster_sphere_fit.meta" CLUSTER_METADATA)
list(GET CLUSTER_METADATA 4 CLUSTER_CUBIN)
foreach(CLUSTER_FILE cluster_sphere_fit.meta "${CLUSTER_CUBIN}")
  configure_file("${ROBOT_PIPELINE_CLUSTER_KERNELS}/${CLUSTER_FILE}"
    "${CMAKE_BINARY_DIR}/share/cluster-sphere-fit/${CLUSTER_FILE}" COPYONLY)
  install(FILES "${ROBOT_PIPELINE_CLUSTER_KERNELS}/${CLUSTER_FILE}"
    DESTINATION share/cluster-sphere-fit)
endforeach()
add_library(robot_deploy_motion SHARED motion_runtime.cpp motion_pipeline.cpp deployment_assets.cpp motion_kernels.cu)
add_library(robot_deploy::motion ALIAS robot_deploy_motion)
set_target_properties(robot_deploy_motion PROPERTIES EXPORT_NAME motion INSTALL_RPATH "$ORIGIN")
target_include_directories(robot_deploy_motion PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include> PRIVATE "${YAM_SOURCE}/include"
    "${ROBOT_PIPELINE_CONTROLLERS_ROOT}/robot_control/include")
target_compile_features(robot_deploy_motion PUBLIC cxx_std_20)
target_link_libraries(robot_deploy_motion PUBLIC robot_deploy_execution CUDA::cudart PRIVATE $<BUILD_INTERFACE:curobo_robot_runtime>)
install(TARGETS robot_deploy_execution robot_deploy_motion EXPORT robot_deployTargets
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
set_target_properties(curobo_robot_runtime PROPERTIES EXPORT_NAME curobo_backend
    INTERFACE_INCLUDE_DIRECTORIES "$<BUILD_INTERFACE:${ROBOT_PIPELINE_CUROBO_ROOT}/cpp_runtime/robot/include>;$<INSTALL_INTERFACE:include>"
    INSTALL_RPATH "$ORIGIN")
install(TARGETS curobo_robot_runtime EXPORT robot_deployTargets LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
if(NOT TARGET curobo_calibration_runtime)
  message(FATAL_ERROR
      "ROBOT_PIPELINE_CUROBO_ROOT must include the native pose calibration runtime (curobo_calibration_runtime); update the curobo_dev checkout")
endif()
set_target_properties(curobo_calibration_runtime PROPERTIES EXPORT_NAME calibration_backend
    INTERFACE_INCLUDE_DIRECTORIES "$<BUILD_INTERFACE:${ROBOT_PIPELINE_CUROBO_ROOT}/cpp_runtime/robot/include>;$<INSTALL_INTERFACE:include>"
    INSTALL_RPATH "$ORIGIN")
install(TARGETS curobo_calibration_runtime EXPORT robot_deployTargets LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(DIRECTORY "${ROBOT_PIPELINE_CUROBO_ROOT}/cpp_runtime/robot/include/" DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT robot_deployTargets NAMESPACE robot_deploy:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/robot_deploy)
include(CMakePackageConfigHelpers)
configure_package_config_file(cmake/robot_deployConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/robot_deployConfig.cmake" INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/robot_deploy)
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/robot_deployConfigVersion.cmake"
    VERSION ${PROJECT_VERSION} COMPATIBILITY SameMajorVersion)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/robot_deployConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/robot_deployConfigVersion.cmake" DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/robot_deploy)
if(BUILD_TESTING)
  add_executable(raw_stereo_test ../tests/native/raw_stereo_test.cpp)
  target_include_directories(raw_stereo_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
  target_compile_features(raw_stereo_test PRIVATE cxx_std_20)
  add_test(NAME native_raw_stereo COMMAND raw_stereo_test)
  add_executable(deployment_assets_test ../tests/native/deployment_assets_test.cpp)
  target_include_directories(deployment_assets_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(deployment_assets_test PRIVATE robot_deploy_motion)
  add_test(NAME native_deployment_assets COMMAND deployment_assets_test)
  set(ROBOT_PIPELINE_TEST_ARTIFACTS "" CACHE PATH "Approved artifacts for offline GPU qualification")
  add_executable(motion_qualification ../tests/native/motion_qualification.cpp)
  target_include_directories(motion_qualification PRIVATE "${YAM_SOURCE}/include"
      "${ROBOT_PIPELINE_CONTROLLERS_ROOT}/robot_control/include")
  target_link_libraries(motion_qualification PRIVATE robot_deploy_motion curobo_robot_runtime)
  add_test(NAME native_motion_qualification COMMAND motion_qualification "${ROBOT_PIPELINE_TEST_ARTIFACTS}")
  set_tests_properties(native_motion_qualification PROPERTIES TIMEOUT 300 SKIP_RETURN_CODE 77)
  add_executable(execution_test ../tests/native/execution_test.cpp)
  target_include_directories(execution_test PRIVATE "${YAM_SOURCE}/include"
      "${ROBOT_PIPELINE_CONTROLLERS_ROOT}/robot_control/include")
  target_link_libraries(execution_test PRIVATE robot_deploy_execution Threads::Threads)
  add_test(NAME native_execution COMMAND execution_test)
  set_tests_properties(native_execution PROPERTIES TIMEOUT 30 SKIP_RETURN_CODE 77)
  add_executable(execution_simulated_test ../tests/native/execution_test.cpp ../tests/native/socket_shim.cpp)
  target_include_directories(execution_simulated_test PRIVATE "${YAM_SOURCE}/include"
      "${ROBOT_PIPELINE_CONTROLLERS_ROOT}/robot_control/include")
  target_link_libraries(execution_simulated_test PRIVATE robot_deploy_execution Threads::Threads)
  add_test(NAME native_execution_simulated COMMAND execution_simulated_test)
  set_tests_properties(native_execution_simulated PROPERTIES TIMEOUT 30)
endif()
if(ROBOT_PIPELINE_BUILD_PYTHON)
pybind11_add_module(_calibration MODULE calibration_bindings.cpp)
target_link_libraries(_calibration PRIVATE curobo_calibration_runtime)
set_target_properties(_calibration PROPERTIES INSTALL_RPATH "$ORIGIN;$ORIGIN/../lib")
install(TARGETS _calibration LIBRARY DESTINATION robot_pipeline)
pybind11_add_module(_controller_contract MODULE controller_contract.cpp)
target_include_directories(_controller_contract PRIVATE "${YAM_SOURCE}/include"
    "${ROBOT_PIPELINE_CONTROLLERS_ROOT}/robot_control/include")
target_link_libraries(_controller_contract PRIVATE robot_deploy_execution)
set_target_properties(_controller_contract PROPERTIES INSTALL_RPATH "$ORIGIN")
install(TARGETS _controller_contract LIBRARY DESTINATION robot_pipeline)
pybind11_add_module(_execution MODULE execution_bindings.cpp)
target_link_libraries(_execution PRIVATE robot_deploy_execution)
set_target_properties(_execution PROPERTIES INSTALL_RPATH "$ORIGIN")
install(TARGETS _execution LIBRARY DESTINATION robot_pipeline)
endif()
get_filename_component(
    DEFAULT_SCENEFIELDS_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../scenefields" ABSOLUTE)
set(ROBOT_PIPELINE_SCENEFIELDS_ROOT "${DEFAULT_SCENEFIELDS_ROOT}" CACHE PATH
    "Path to SceneFields supplying neural perception and mapping")
if(NOT EXISTS "${ROBOT_PIPELINE_SCENEFIELDS_ROOT}/cpp_runtime/neural/CMakeLists.txt" OR
   NOT EXISTS "${ROBOT_PIPELINE_SCENEFIELDS_ROOT}/cpp_runtime/mapper/CMakeLists.txt")
  message(FATAL_ERROR "ROBOT_PIPELINE_SCENEFIELDS_ROOT must contain both SceneFields native runtimes")
endif()
block(SCOPE_FOR VARIABLES)
  set(SCENEFIELDS_NEURAL_TENSORRT ON)
  add_subdirectory(
      "${ROBOT_PIPELINE_SCENEFIELDS_ROOT}/cpp_runtime/neural"
      "${CMAKE_CURRENT_BINARY_DIR}/scenefields_neural_runtime"
      EXCLUDE_FROM_ALL)
endblock()

block(SCOPE_FOR VARIABLES)
  set(BUILD_TESTING OFF)
  add_subdirectory("${ROBOT_PIPELINE_SCENEFIELDS_ROOT}/cpp_runtime/mapper"
      "${CMAKE_CURRENT_BINARY_DIR}/scenefields_mapper_runtime" EXCLUDE_FROM_ALL)
endblock()

get_target_property(TENSORRT_LIBRARY TensorRT::nvinfer IMPORTED_LOCATION)
get_filename_component(TENSORRT_LIBRARY_DIR "${TENSORRT_LIBRARY}" DIRECTORY)
set(PORTABLE_TENSORRT_RPATH "$ORIGIN/../tensorrt_libs")

add_library(robot_deploy_attachment SHARED attachment_geometry.cpp)
add_library(robot_deploy::attachment ALIAS robot_deploy_attachment)
set_target_properties(robot_deploy_attachment PROPERTIES EXPORT_NAME attachment INSTALL_RPATH "$ORIGIN")
target_compile_features(robot_deploy_attachment PUBLIC cxx_std_20)
target_include_directories(robot_deploy_attachment PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)
target_link_libraries(robot_deploy_attachment PUBLIC CUDA::cudart)
install(TARGETS robot_deploy_attachment EXPORT robot_deployTargets
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

find_path(ROBOT_PIPELINE_JSON_INCLUDE_DIR nlohmann/json.hpp REQUIRED)
get_filename_component(DEFAULT_GRASPGENX_ROOT
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../grasp_datagen/GraspGenX" ABSOLUTE)
set(ROBOT_PIPELINE_GRASPGENX_ROOT "${DEFAULT_GRASPGENX_ROOT}" CACHE PATH "GraspGenX checkout supplying its focused native runtime")
if(NOT EXISTS "${ROBOT_PIPELINE_GRASPGENX_ROOT}/cpp_runtime/CMakeLists.txt")
  message(FATAL_ERROR "Set ROBOT_PIPELINE_GRASPGENX_ROOT to the approved GraspGenX checkout")
endif()
add_subdirectory("${ROBOT_PIPELINE_GRASPGENX_ROOT}/cpp_runtime"
    "${CMAKE_CURRENT_BINARY_DIR}/graspgenx_runtime" EXCLUDE_FROM_ALL)
add_library(robot_deploy_deployment SHARED deployment.cpp deployment_bundle.cpp deployment_view.cu
    attachment_kernels.cu mapping_kernels.cu v4l2_camera.cpp)
add_library(robot_deploy::deployment ALIAS robot_deploy_deployment)
set_target_properties(robot_deploy_deployment PROPERTIES EXPORT_NAME deployment INSTALL_RPATH "$ORIGIN;${PORTABLE_TENSORRT_RPATH}")
target_compile_features(robot_deploy_deployment PUBLIC cxx_std_20)
target_include_directories(robot_deploy_deployment PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include>
    PRIVATE "${ROBOT_PIPELINE_JSON_INCLUDE_DIR}")
target_link_libraries(robot_deploy_deployment PUBLIC robot_deploy_execution CUDA::cudart
    PRIVATE robot_deploy_motion robot_deploy_attachment SceneFields::neural_runtime
    $<BUILD_INTERFACE:SceneFields::neural_engine>
    $<BUILD_INTERFACE:curobo_robot_runtime> $<BUILD_INTERFACE:scenefields_mapper_runtime>
    $<BUILD_INTERFACE:graspgenx_runtime>
    Threads::Threads ${CMAKE_DL_LIBS})
target_compile_options(robot_deploy_deployment PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-extended-lambda>)
install(TARGETS robot_deploy_deployment EXPORT robot_deployTargets LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
add_executable(robot-pipeline deployment_main.cpp)
target_link_libraries(robot-pipeline PRIVATE robot_deploy_deployment)
set_target_properties(robot-pipeline PROPERTIES INSTALL_RPATH "$ORIGIN/../${CMAKE_INSTALL_LIBDIR}")
install(TARGETS robot-pipeline RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
if(BUILD_TESTING)
  add_executable(deployment_bundle_test ../tests/native/deployment_bundle_test.cpp)
  target_include_directories(deployment_bundle_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${ROBOT_PIPELINE_JSON_INCLUDE_DIR}")
  target_link_libraries(deployment_bundle_test PRIVATE robot_deploy_deployment)
  add_test(NAME native_deployment_bundle COMMAND deployment_bundle_test)
  add_executable(mapping_display_test ../tests/native/mapping_display_test.cu mapping_kernels.cu deployment_view.cu)
  target_include_directories(mapping_display_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(mapping_display_test PRIVATE scenefields_mapper_runtime CUDA::cudart)
  add_test(NAME native_mapping_display COMMAND mapping_display_test)
  set_tests_properties(native_mapping_display PROPERTIES SKIP_RETURN_CODE 77)
  add_executable(image_orientation_test ../tests/native/image_orientation_test.cu deployment_view.cu)
  target_include_directories(image_orientation_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_compile_features(image_orientation_test PRIVATE cuda_std_20)
  target_link_libraries(image_orientation_test PRIVATE scenefields_mapper_runtime CUDA::cudart)
  add_test(NAME native_image_orientation COMMAND image_orientation_test)
  set_tests_properties(native_image_orientation PROPERTIES SKIP_RETURN_CODE 77)
  add_executable(deployment_stability ../tests/native/deployment_stability.cpp)
  target_link_libraries(deployment_stability PRIVATE robot_deploy_deployment)
  add_executable(deployment_qualification ../tests/native/deployment_qualification.cpp)
  target_link_libraries(deployment_qualification PRIVATE robot_deploy_deployment)
  set(ROBOT_PIPELINE_TEST_BUNDLE "" CACHE PATH "Recorded bundle for complete native replay qualification")
  if(ROBOT_PIPELINE_TEST_BUNDLE)
    add_test(NAME native_deployment_replay COMMAND deployment_qualification "${ROBOT_PIPELINE_TEST_BUNDLE}")
    set_tests_properties(native_deployment_replay PROPERTIES TIMEOUT 180)
  endif()
endif()
set_target_properties(scenefields_mapper_runtime PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES "$<BUILD_INTERFACE:${ROBOT_PIPELINE_SCENEFIELDS_ROOT}/cpp_runtime/mapper/include>;$<INSTALL_INTERFACE:include>"
    INSTALL_RPATH "$ORIGIN")
set_target_properties(graspgenx_runtime PROPERTIES EXPORT_NAME grasp_backend INSTALL_RPATH "$ORIGIN"
    CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
install(TARGETS scenefields_mapper_runtime graspgenx_runtime EXPORT robot_deployTargets
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(DIRECTORY "${ROBOT_PIPELINE_SCENEFIELDS_ROOT}/cpp_runtime/mapper/include/" DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
if(NOT ROBOT_PIPELINE_BUILD_PYTHON)
  return()
endif()
pybind11_add_module(_deployment MODULE deployment_bindings.cpp)
target_link_libraries(_deployment PRIVATE robot_deploy_deployment)
set_target_properties(_deployment PROPERTIES INSTALL_RPATH "$ORIGIN")
install(TARGETS _deployment robot_deploy_deployment graspgenx_runtime LIBRARY DESTINATION robot_pipeline)

pybind11_add_module(
    _native_runtime MODULE
    native_runtime.cpp
    attachment_geometry_bindings.cpp
    mapping_runtime.cpp
    planning_runtime.cpp
    attachment_kernels.cu
    v4l2_camera.cpp
    mapping_kernels.cu)
target_include_directories(
    _native_runtime PRIVATE
    "${YAM_SOURCE}/include"
    "${ROBOT_PIPELINE_CONTROLLERS_ROOT}/robot_control/include")
target_compile_features(_native_runtime PRIVATE cxx_std_20)
target_link_libraries(
    _native_runtime PRIVATE
    SceneFields::neural_runtime
    SceneFields::neural_engine
    robot_deploy_motion
    robot_deploy_attachment
    curobo_robot_runtime
    scenefields_mapper_runtime
    CUDA::cudart
    ${CMAKE_DL_LIBS})
target_compile_options(
    _native_runtime PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-extended-lambda>)
set_target_properties(
    _native_runtime PROPERTIES
    BUILD_RPATH "$ORIGIN;${PORTABLE_TENSORRT_RPATH};${TENSORRT_LIBRARY_DIR}"
    INSTALL_RPATH "$ORIGIN;$ORIGIN/../lib;${PORTABLE_TENSORRT_RPATH}")

install(TARGETS _native_runtime robot_deploy_execution robot_deploy_motion robot_deploy_attachment curobo_robot_runtime scenefields_mapper_runtime
        LIBRARY DESTINATION robot_pipeline)

option(ROBOT_PIPELINE_BUILD_TESTS "Build synthetic CUDA regression checks" OFF)
if(ROBOT_PIPELINE_BUILD_TESTS)
  add_executable(mask_postprocess_test ../tests/mask_postprocess_test.cu
                 mapping_kernels.cu)
  target_include_directories(mask_postprocess_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_compile_options(mask_postprocess_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)
  target_link_libraries(mask_postprocess_test PRIVATE SceneFields::neural_runtime scenefields_mapper_runtime CUDA::cudart)
  add_test(NAME native_mask_postprocess COMMAND mask_postprocess_test)
endif()
