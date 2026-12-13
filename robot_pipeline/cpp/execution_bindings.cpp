// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <robot_deploy/task_executor.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace robot_deploy;

PYBIND11_MODULE(_execution, module) {
  module.doc() = "Owned retimed plans and the shared native controller/task executor";
  py::enum_<ExecutionMode>(module, "ExecutionMode")
      .value("Preview", ExecutionMode::Preview).value("Execute", ExecutionMode::Execute);
  py::enum_<PhaseKind>(module, "PhaseKind")
      .value("Configuration", PhaseKind::Configuration).value("Approach", PhaseKind::Approach)
      .value("Insert", PhaseKind::Insert).value("Lift", PhaseKind::Lift)
      .value("Transfer", PhaseKind::Transfer).value("Home", PhaseKind::Home);
  py::enum_<WorkKind>(module, "WorkKind")
      .value("None_", WorkKind::None).value("Attach", WorkKind::Attach)
      .value("Detach", WorkKind::Detach).value("TransferPlan", WorkKind::TransferPlan)
      .value("HomePlan", WorkKind::HomePlan);
  py::class_<ExecutionSpeeds>(module, "ExecutionSpeeds")
      .def(py::init<>()).def_readwrite("arm", &ExecutionSpeeds::arm)
      .def_readwrite("grasp_insertion", &ExecutionSpeeds::grasp_insertion)
      .def("validate", &ExecutionSpeeds::validate).def("for_phase", &ExecutionSpeeds::for_phase);
  py::class_<RetimedMotionPhase>(module, "RetimedMotionPhase")
      .def(py::init<>()).def_readwrite("spatial_controls", &RetimedMotionPhase::spatial_controls)
      .def_readwrite("timing_controls", &RetimedMotionPhase::timing_controls)
      .def_readwrite("duration", &RetimedMotionPhase::duration)
      .def_readwrite("execution_speed_scale", &RetimedMotionPhase::execution_speed_scale)
      .def_readwrite("payload_mass_kg", &RetimedMotionPhase::payload_mass_kg)
      .def_readwrite("kind", &RetimedMotionPhase::kind);
  py::class_<RetimedPlan>(module, "RetimedPlan")
      .def(py::init<>()).def_readwrite("generation", &RetimedPlan::generation)
      .def_readwrite("speeds", &RetimedPlan::speeds).def_readwrite("phases", &RetimedPlan::phases)
      .def("preflight", &preflight_plan, py::call_guard<py::gil_scoped_release>());
  py::class_<ControllerFeedback>(module, "ControllerFeedback")
      .def_readonly("sample_ns", &ControllerFeedback::sample_ns)
      .def_readonly("sequence", &ControllerFeedback::sequence)
      .def_readonly("accepted", &ControllerFeedback::accepted)
      .def_readonly("applied", &ControllerFeedback::applied)
      .def_readonly("position", &ControllerFeedback::position)
      .def_readonly("velocity", &ControllerFeedback::velocity)
      .def_readonly("effort", &ControllerFeedback::effort)
      .def_readonly("command_effort", &ControllerFeedback::command_effort)
      .def_readonly("command_position", &ControllerFeedback::command_position)
      .def_readonly("state", &ControllerFeedback::state).def_readonly("fault", &ControllerFeedback::fault);
  py::class_<ControllerStatus>(module, "ControllerStatus")
      .def_readonly("feedback", &ControllerStatus::feedback)
      .def_readonly("pending", &ControllerStatus::pending).def_readonly("error", &ControllerStatus::error)
      .def_readonly("payload_mass_kg", &ControllerStatus::payload_mass_kg);
  py::class_<ControllerClient>(module, "ControllerClient")
      .def(py::init<const std::string&, ExecutionMode>(), py::arg("socket"),
           py::arg("mode") = ExecutionMode::Preview, py::call_guard<py::gil_scoped_release>())
      .def("status", &ControllerClient::status, py::call_guard<py::gil_scoped_release>())
      .def("send_phase", [](ControllerClient& c, const RetimedMotionPhase& phase, double speed) { return c.send_phase(phase, speed); }, py::call_guard<py::gil_scoped_release>())
      .def("set_gripper", [](ControllerClient& c, bool closed, float speed) { return c.set_gripper(closed, speed); }, py::call_guard<py::gil_scoped_release>())
      .def("set_payload", [](ControllerClient& c, float mass) { return c.set_payload(mass); }, py::call_guard<py::gil_scoped_release>())
      .def("stop", &ControllerClient::stop, py::call_guard<py::gil_scoped_release>());
  py::class_<TaskStatus>(module, "TaskStatus")
      .def_readonly("phase", &TaskStatus::phase).def_readonly("error", &TaskStatus::error)
      .def_readonly("work", &TaskStatus::work).def_readonly("token", &TaskStatus::token)
      .def_readonly("active", &TaskStatus::active);
  py::class_<TaskExecutor>(module, "TaskExecutor")
      .def(py::init<ControllerClient&>(), py::keep_alive<1, 2>(), py::call_guard<py::gil_scoped_release>())
      .def("start_pick", [](TaskExecutor& task, int object, RetimedPlan plan, bool automatic, int minimum) { task.start_pick(object, std::move(plan), automatic, minimum); }, py::arg("object_id"), py::arg("grasp"),
           py::arg("automatic") = false, py::arg("minimum_points") = 1, py::call_guard<py::gil_scoped_release>())
      .def("start_home", [](TaskExecutor& task, RetimedPlan plan) { task.start_home(std::move(plan)); }, py::call_guard<py::gil_scoped_release>())
      .def("start_move", [](TaskExecutor& task, RetimedPlan plan) { task.start_move(std::move(plan)); }, py::call_guard<py::gil_scoped_release>())
      .def("manual_gripper", &TaskExecutor::manual_gripper, py::arg("closed"), py::arg("speed"), py::arg("clear_only") = false, py::call_guard<py::gil_scoped_release>())
      .def("complete_attachment", &TaskExecutor::complete_attachment, py::arg("token"), py::arg("real_point_count"), py::arg("retry") = false, py::call_guard<py::gil_scoped_release>())
      .def("complete_detachment", &TaskExecutor::complete_detachment, py::call_guard<py::gil_scoped_release>())
      .def("complete_plan", &TaskExecutor::complete_plan, py::call_guard<py::gil_scoped_release>())
      .def("fail_work", &TaskExecutor::fail_work, py::arg("token"), py::arg("reason"),
           py::arg("release_failed_transfer") = false, py::call_guard<py::gil_scoped_release>())
      .def("stop", &TaskExecutor::stop, py::call_guard<py::gil_scoped_release>())
      .def("status", &TaskExecutor::status, py::call_guard<py::gil_scoped_release>());
  module.def("admit_phase", &admit_phase, py::call_guard<py::gil_scoped_release>());
}
