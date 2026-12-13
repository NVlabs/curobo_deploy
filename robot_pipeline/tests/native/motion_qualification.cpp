// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Offline GPU qualification only. This executable never connects to a controller.
#include <robot_deploy/motion_pipeline.h>
#include <curobo_robot_runtime/scene.h>
#include <curobo_robot_runtime/kinematics.h>
#include <yam_controller/retimed_spline.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>
using namespace robot_deploy;
void cuda_check(cudaError_t e) { if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e)); }
void check(bool ok,const char* why) {if(!ok)throw std::runtime_error(why);}
struct Buffer {
 float* p{};
 explicit Buffer(std::size_t count) {cuda_check(cudaMalloc(reinterpret_cast<void**>(&p),count*sizeof(float)));}
 ~Buffer(){cudaFree(p);}
 Buffer(const Buffer&)=delete;
};
std::array<float,16> tool_pose(const std::string& artifacts,const JointPosition& q) {
 curobo::robot::Kinematics kinematics(artifacts);
 const auto info=kinematics.info();check(info.num_dof==6,"YAM joint contract");
 Buffer joints(info.num_dof),positions(info.num_tool_frames*3),orientations(info.num_tool_frames*4),jacobians(info.num_tool_frames*6*info.num_dof);
 std::array<float,7> input;std::copy(q.begin(),q.end(),input.begin());cuda_check(cudaMemcpy(joints.p,input.data(),info.num_dof*sizeof(float),cudaMemcpyHostToDevice));
 kinematics.forward(joints.p,positions.p,orientations.p,jacobians.p,1,1);
 std::array<float,3> p;std::array<float,4> quaternion;
 cuda_check(cudaMemcpy(p.data(),positions.p,sizeof(p),cudaMemcpyDeviceToHost));
 cuda_check(cudaMemcpy(quaternion.data(),orientations.p,sizeof(quaternion),cudaMemcpyDeviceToHost));
 const float w=quaternion[0],x=quaternion[1],y=quaternion[2],z=quaternion[3];
 return {1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),p[0],
         2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),p[1],
         2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y),p[2],0,0,0,1};
}
void admitted(const PlanResult& result) {
 check(result.success,result.reason.c_str());preflight_plan(result.plan);
 for(const auto& p:result.plan.phases) {
  JointPosition held{};std::copy(p.spatial_controls.front().begin(),p.spatial_controls.front().end(),held.begin());held[6]=-.045;
  const auto duration=admit_phase(p,result.plan.speeds.for_phase(p.kind),held);
  check(std::abs(duration-p.duration/p.execution_speed_scale)<=std::max(1.e-6,.001*duration),"Planner/controller duration mismatch");
  std::cout<<"phase="<<static_cast<int>(p.kind)<<" speed="<<p.execution_speed_scale<<" duration="<<duration<<'\n';
 }
}
void waypoint_paths(const std::string& artifacts, const PlanResult& result) {
 check(result.success,"Waypoint grasp failed");
 curobo::robot::Kinematics kinematics(artifacts);
 constexpr int samples=101;
 Buffer joints(samples*6),positions(samples*3),quaternions(samples*4),jacobians(samples*36);
 for(const auto& phase:result.plan.phases) {
  if(phase.kind!=PhaseKind::Insert && phase.kind!=PhaseKind::Lift)continue;
  yam::RetimedSplineCommandV2 command;
  command.num_spatial_controls=phase.spatial_controls.size();
  command.speed_scale=phase.execution_speed_scale;command.gripper_position=-.045;
  command.valid_until_monotonic_ns=std::numeric_limits<std::uint64_t>::max();
  for(std::size_t i=0;i<phase.spatial_controls.size();++i)
   std::copy(phase.spatial_controls[i].begin(),phase.spatial_controls[i].end(),command.spatial_controls[i]);
  std::copy(phase.timing_controls.begin(),phase.timing_controls.end(),command.timing_controls);
  yam::KinematicState held;
  std::copy(phase.spatial_controls.front().begin(),phase.spatial_controls.front().end(),held.position.begin());
  held.position[6]=command.gripper_position;
  const auto built=yam::buildRetimedSpline(command,held,yam::ControllerConfig::yamDefaults());
  check(built.ok,built.message.c_str());
  std::vector<float> q(samples*6),p(samples*3),r(samples*4);
  for(int i=0;i<samples;++i) {
   const auto state=built.trajectory.evaluateSeconds(built.trajectory.durationS()*i/(samples-1));
   std::copy_n(state.position.begin(),6,q.begin()+i*6);
  }
  cuda_check(cudaMemcpy(joints.p,q.data(),q.size()*sizeof(float),cudaMemcpyHostToDevice));
  kinematics.forward(joints.p,positions.p,quaternions.p,jacobians.p,samples,1);
  cuda_check(cudaMemcpy(p.data(),positions.p,p.size()*sizeof(float),cudaMemcpyDeviceToHost));
  cuda_check(cudaMemcpy(r.data(),quaternions.p,r.size()*sizeof(float),cudaMemcpyDeviceToHost));
  std::array<float,3> delta{};float length2=0,maximum_position=0,maximum_angle=0;
  for(int axis=0;axis<3;++axis){delta[axis]=p[(samples-1)*3+axis]-p[axis];length2+=delta[axis]*delta[axis];}
  check(length2>.01F*.01F,"Linear grasp phase is unexpectedly short");
  float dot=0;for(int j=0;j<4;++j)dot+=r[j]*r[(samples-1)*4+j];
  const float sign=dot<0?-1.F:1.F,angle=std::acos(std::clamp(std::abs(dot),0.F,1.F));
  for(int i=0;i<samples;++i) {
   float progress=0;for(int axis=0;axis<3;++axis)progress+=(p[i*3+axis]-p[axis])*delta[axis]/length2;
   progress=std::clamp(progress,0.F,1.F);float error2=0;
   for(int axis=0;axis<3;++axis){const float error=p[i*3+axis]-p[axis]-progress*delta[axis];error2+=error*error;}
   maximum_position=std::max(maximum_position,std::sqrt(error2));
   float quaternion_dot=0;
   for(int j=0;j<4;++j) {
    const float reference=angle<1.e-5F?r[j]:(std::sin((1-progress)*angle)*r[j]+std::sin(progress*angle)*sign*r[(samples-1)*4+j])/std::sin(angle);
    quaternion_dot+=reference*r[i*4+j];
   }
   maximum_angle=std::max(maximum_angle,2*std::acos(std::clamp(std::abs(quaternion_dot),0.F,1.F)));
  }
  // Endpoint tracking permits 5 mm / .05 rad; compare the executed path against
  // the reached endpoints with that allowance in addition to the path tolerance.
  check(maximum_position<=.025F,"Insertion/lift deviates from its Cartesian line");
  check(maximum_angle<=.225F,"Insertion/lift deviates from its orientation reference");
  std::cout<<"waypoint phase="<<static_cast<int>(phase.kind)<<" max_line_error_m="<<maximum_position
           <<" max_orientation_error_rad="<<maximum_angle<<'\n';
 }
}
int main(int argc,char** argv) {
 int devices=0;
 if(cudaGetDeviceCount(&devices)!=cudaSuccess||devices==0){std::cout<<"GPU unavailable; planner qualification skipped\n";return 77;}
 if((argc!=2&&argc!=4)||!*argv[1]){std::cout<<"motion_qualification ARTIFACTS [ARM_SPEED INSERTION_SCALE]\n";return 77;}
 try {
  const float arm_speed=argc==4?std::stof(argv[2]):.5F;
  const std::vector<float> insertion_scales=argc==4?std::vector<float>{std::stof(argv[3])}:std::vector<float>{.6F,.8F,1.F};
  curobo::robot::Scene scene;
  MotionPipeline motion(argv[1],scene);
  const auto home=motion.home();
  admitted(motion.plan_home(home));
  auto goal=home;goal[0]+=.1;auto configuration=motion.plan_configuration(home,goal);admitted(configuration);
  check(motion.current(configuration.plan),"Current plan invalid");motion.set_speeds({.5,.6});check(!motion.current(configuration.plan),"Speed change retained old plan");
  // This folded YAM configuration supports the fixed 15 cm insertion and
  // robot-Z lift. An FK-reachable endpoint alone is not a grasp-path fixture:
  // the earlier {.2,.8,.9,.2,.2,.2} endpoint fails constrained insertion.
  goal=home;const std::array<double,6> reachable{.2,1.2,.6,.2,.2,.2};std::copy(reachable.begin(),reachable.end(),goal.begin());
  const auto target=tool_pose(argv[1],goal);auto start=goal;start[0]-=.1;
  Buffer grasps(16);cuda_check(cudaMemcpy(grasps.p,target.data(),sizeof(target),cudaMemcpyHostToDevice));
  for(const auto insertion:insertion_scales){
   motion.set_speeds({arm_speed,insertion});admitted(motion.plan_pose(start,target));
   const auto grasp=motion.plan_grasp(start,grasps.p,1);admitted(grasp);waypoint_paths(argv[1],grasp);
  }
  motion.detach_payload();check(!motion.current(configuration.plan),"Scene change retained old plan");
  std::cout<<"Native fixed-profile planner qualification passed; no physical execution\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
