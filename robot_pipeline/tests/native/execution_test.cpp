// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <robot_deploy/task_executor.h>
#include "../../cpp/grasp_selection.h"
#include <yam_controller/ipc_protocol.hpp>
#include <sys/socket.h>
#include <sys/un.h>
#include <poll.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <functional>
#include <iostream>
#include <mutex>
#include <thread>
#include <stdexcept>
#include <limits>
using namespace robot_deploy;
using namespace std::chrono_literals;
void check(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }
template<class F> void rejects(F f) { bool caught=false; try { f(); } catch (const std::exception&) { caught=true; } check(caught,"expected rejection"); }
template<class F> void until(F f) {
  const auto end=std::chrono::steady_clock::now()+3s;
  while (!f()) { if (std::chrono::steady_clock::now()>end) throw std::runtime_error("wait timed out"); std::this_thread::sleep_for(5ms); }
}
std::uint64_t now() { return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
class Daemon {
 public:
  Daemon() {
    static std::atomic<int> id{0}; path="/tmp/robot-deploy-test-"+std::to_string(getpid())+"-"+std::to_string(++id);
    listener=socket(AF_UNIX,SOCK_SEQPACKET|SOCK_CLOEXEC,0); check(listener>=0,"socket");
    sockaddr_un a{}; a.sun_family=AF_UNIX; std::copy(path.begin(),path.end(),a.sun_path);
    check(bind(listener,reinterpret_cast<sockaddr*>(&a),sizeof(a))==0,"bind"); check(listen(listener,1)==0,"listen");
    state.payload.controller_state=yam::ControllerState::kHolding;
    state.payload.position[6]=state.payload.command_position[6]=-.045;
    state.payload.effort[0]=1.25; state.payload.command_effort[0]=.75;
    thread=std::thread([this]{ run(); });
  }
  ~Daemon() { quit=true; shutdown(listener,SHUT_RDWR); {std::lock_guard lock(mutex); if(peer>=0) shutdown(peer,SHUT_RDWR);} thread.join(); if(peer>=0) close(peer); close(listener); unlink(path.c_str()); }
  void disconnect() { std::lock_guard lock(mutex); if(peer>=0) shutdown(peer,SHUT_RDWR); }
  void malformed(int kind) { std::lock_guard lock(mutex); bad=kind; }
  int count() { std::lock_guard lock(mutex); return commands; }
  float mass() { std::lock_guard lock(mutex); return payload; }
  void protection(yam::ControllerState control_state, yam::FaultCode fault) {
    std::lock_guard lock(mutex); state.payload.controller_state=control_state; state.payload.fault_code=fault;
  }
  void hold_without_ack() {
    std::lock_guard lock(mutex); state.payload.controller_state=yam::ControllerState::kHolding;
    state.payload.fault_code=yam::FaultCode::kNone;
  }
  void positions(const JointPosition& measured, const JointPosition& held) {
    std::lock_guard lock(mutex);
    std::copy(measured.begin(),measured.end(),state.payload.position);
    std::copy(held.begin(),held.end(),state.payload.command_position);
  }
  void acknowledge(bool complete=true) { std::lock_guard lock(mutex); state.payload.accepted_command_sequence=last;
    if(complete) state.payload.applied_command_sequence=last;
    if(complete && last_reset) state.payload.fault_code=yam::FaultCode::kNone;
    state.payload.controller_state=complete?yam::ControllerState::kHolding:yam::ControllerState::kTracking; }
  std::string path;
  std::atomic<bool> autoack{true}, feedback{true}, opening_stuck{false};
 private:
  void run() {
    const int accepted=accept4(listener,nullptr,nullptr,SOCK_CLOEXEC);
    {std::lock_guard lock(mutex); peer=accepted;} if(accepted<0) return;
    while(!quit) {
      pollfd p{accepted,POLLIN,0}; poll(&p,1,5);
      if(p.revents&POLLIN) {
        alignas(8) char data[sizeof(yam::ipc::RetimedSplinePacketV2)]{};
        const auto n=recv(accepted,data,sizeof(data),MSG_DONTWAIT); if(n<=0) return;
        std::lock_guard lock(mutex); ++commands;
        yam::ipc::MessageHeader h; std::memcpy(&h,data,sizeof(h));
        last_reset=h.message_type==yam::ipc::MessageType::kFaultReset;
        if(state.payload.fault_code!=yam::FaultCode::kNone && !last_reset) continue;
        if(last_reset) {
          yam::ipc::FaultResetPacketV2 packet; check(n==sizeof(packet),"reset packet size"); std::memcpy(&packet,data,sizeof(packet));
          check(packet.generated_monotonic_ns<=now() && packet.sequence>last,"invalid reset timestamp or sequence");
          last=packet.sequence;
          if(autoack) {
            state.payload.fault_code=yam::FaultCode::kNone;
            std::copy_n(state.payload.position,7,state.payload.command_position);
          }
        } else if(h.message_type==yam::ipc::MessageType::kRetimedSplineCommand) {
          yam::ipc::RetimedSplinePacketV2 packet; check(n==sizeof(packet),"retimed packet size"); std::memcpy(&packet,data,sizeof(packet));
          last=packet.payload.sequence; payload=packet.payload.payload_mass_kg;
          for(int j=0;j<6;++j) state.payload.position[j]=state.payload.command_position[j]=packet.payload.spatial_controls[packet.payload.num_spatial_controls-1][j];
        } else {
          yam::ipc::CommandPacketV2 packet; check(n==sizeof(packet),"cubic packet size"); std::memcpy(&packet,data,sizeof(packet));
          if(packet.payload.control_mode==yam::ControlMode::kStop)
            check(packet.payload.num_control_points==0 && packet.payload.knot_dt_s==0. &&
                  packet.payload.speed_scale==0., "noncanonical stop or payload command");
          last=packet.payload.sequence; payload=packet.payload.payload_mass_kg;
          if(packet.payload.num_control_points) for(int j=0;j<7;++j) {
            const auto value=packet.payload.control_points[packet.payload.num_control_points-1][j];
            state.payload.command_position[j]=value;
            if(!(j==6 && value<-.01 && opening_stuck)) state.payload.position[j]=value;
          }
        }
        if(autoack) { state.payload.accepted_command_sequence=state.payload.applied_command_sequence=last;
          state.payload.controller_state=yam::ControllerState::kHolding; }
      }
      if(feedback) {
        std::lock_guard lock(mutex); auto packet=state; packet.payload.sample_monotonic_ns=now(); ++state.payload.sequence;
        std::size_t size=sizeof(packet);
        if(bad==1) packet.header.magic=0;
        if(bad==2) --size;
        if(bad==3) packet.payload.position[0]=std::numeric_limits<double>::quiet_NaN();
        if(bad==4) packet.payload.sample_monotonic_ns+=10000000000ULL;
        if(bad==6) packet.payload.effort[0]=std::numeric_limits<double>::quiet_NaN();
        if(bad==7) packet.payload.command_effort[0]=std::numeric_limits<double>::infinity();
        if(bad==5) {char oversized[sizeof(packet)+8]{};std::memcpy(oversized,&packet,sizeof(packet));
          if(send(accepted,oversized,sizeof(oversized),MSG_NOSIGNAL|MSG_DONTWAIT)<0) return;
        } else if(send(accepted,&packet,size,MSG_NOSIGNAL|MSG_DONTWAIT)<0) return;
      }
    }
  }
  int listener{-1},peer{-1},commands{0},bad{0}; float payload{0}; std::uint64_t last{0};
  bool last_reset{false};
  std::mutex mutex; std::atomic<bool> quit{false}; std::thread thread; yam::ipc::StatePacketV2 state;
};
RetimedMotionPhase phase(PhaseKind kind, float speed=.5, float mass=0) {
  RetimedMotionPhase p; p.spatial_controls.resize(7); p.timing_controls.fill(.04);
  p.execution_speed_scale=speed; p.duration=5; p.kind=kind; p.payload_mass_kg=mass; return p;
}
RetimedPlan grasp() {
  RetimedPlan p; p.generation=1; p.phases={phase(PhaseKind::Approach),phase(PhaseKind::Insert,.4),phase(PhaseKind::Lift,.4,.1)}; return p;
}
RetimedPlan single(PhaseKind kind,float mass) { RetimedPlan p; p.generation=2; p.phases={phase(kind,.5,mass)};return p; }
void ready(ControllerClient& c) { until([&]{return c.status().feedback.has_value();}); }
void completed(ControllerClient& c) { until([&]{return c.status().pending==0;}); check(c.status().error.empty(),"command failed"); }
int main() {
  check(resolve_grasp_object(10, 20, 7, 100, true) == 20,
        "Auto did not adopt extracted instance identity");
  check(resolve_grasp_object(10, 10, 7, 100, false) == 10,
        "Manual selection rejected its own instance");
  rejects([&]{resolve_grasp_object(10, 20, 7, 100, false);});
  rejects([&]{resolve_grasp_object(10, 20, 7, 99, true);});
  rejects([&]{resolve_grasp_object(10, -1, 7, 100, true);});
  rejects([&]{resolve_grasp_object(10, 20, 0, 100, true);});
 { int probe=socket(AF_UNIX,SOCK_SEQPACKET,0); sockaddr_un address{}; address.sun_family=AF_UNIX;
   const std::string path="/tmp/robot-deploy-probe-"+std::to_string(getpid());std::copy(path.begin(),path.end(),address.sun_path);
   const auto result=bind(probe,reinterpret_cast<sockaddr*>(&address),sizeof(address)); const auto error=errno;close(probe);unlink(path.c_str());
   if(result<0 && (error==EPERM || error==EACCES)) {std::cout<<"Unix sockets blocked by environment\n";return 77;}
 }
 try {
  { ControllerClient c("does-not-exist",ExecutionMode::Preview); rejects([&]{c.stop();}); rejects([&]{c.reset_fault();}); rejects([&]{c.send_phase(phase(PhaseKind::Home),.5);}); rejects([&]{c.held_planning_position();}); }
  preflight_plan(grasp());
  { auto p=grasp();p.phases[2].execution_speed_scale=.5;rejects([&]{preflight_plan(p);}); }
  { ExecutionSpeeds speeds{.5F,.6F};
    check(std::abs(speeds.for_phase(PhaseKind::Insert)-.3F)<1.e-6,"Insertion multiplier");
    check(std::abs(speeds.for_phase(PhaseKind::Lift)-.3F)<1.e-6,"Lift multiplier");
    for (auto phase : {PhaseKind::Approach,PhaseKind::Transfer,PhaseKind::Home,PhaseKind::Configuration})
      check(speeds.for_phase(phase)==.5F,"Travel speed changed");
  }
  { auto moving = phase(PhaseKind::Configuration);
    for (int i=4;i<7;++i) moving.spatial_controls[i][0]=.01F;
    JointPosition held{};held[6]=-.045;
    check(std::abs(admit_phase(moving,.5,held)-10.)<1.e-5,"moving spline duration");
    held[0]=.1;rejects([&]{admit_phase(moving,.5,held);});
  }
  { auto p=grasp();p.phases[1].execution_speed_scale=.5;rejects([&]{preflight_plan(p);}); }
  { auto p=grasp();p.phases[2].spatial_controls[0][0]=.2;rejects([&]{preflight_plan(p);}); }
  { auto p=single(PhaseKind::Home,0); p.phases[0].timing_controls[0]=-1; rejects([&]{preflight_plan(p);}); }
  for (double lag : {.029, .10}) {
    Daemon d; JointPosition held{}; held[2]=.2; held[6]=-.045;
    auto measured=held; measured[2]-=lag; d.positions(measured,held);
    ControllerClient c(d.path,ExecutionMode::Execute); ready(c); TaskExecutor task(c);
    const auto reference=c.held_planning_position();
    check(reference==held,"planning used measured tracking lag as the spline start");
    auto home=single(PhaseKind::Home,0);
    for (auto& control : home.phases[0].spatial_controls)
      std::copy_n(measured.begin(),6,control.begin());
    rejects([&]{task.start_home(home);});
    check(d.count()==0,"measured-start home sent a discontinuous command");
    for (auto& control : home.phases[0].spatial_controls)
      std::copy_n(reference.begin(),6,control.begin());
    task.start_home(home);
    until([&]{return d.count()>0 && !task.status().active;}); completed(c);
    check(task.status().error.empty() && d.count()==1,"held-reference home failed");
  }
  { Daemon d; ControllerClient c(d.path,ExecutionMode::Execute);ready(c); c.send_phase(phase(PhaseKind::Home),.5);completed(c);
    check(c.status().feedback->effort[0]==1.25 && c.status().feedback->command_effort[0]==.75,"telemetry efforts swapped or omitted");
    const auto before=d.count();rejects([&]{c.send_phase(phase(PhaseKind::Home),.4);});check(d.count()==before,"rejected command sent");
    c.set_payload(.1);completed(c); c.stop();completed(c);check(d.mass()==.1F,"stop lost payload");
  }
  { Daemon d; ControllerClient c(d.path,ExecutionMode::Execute);ready(c); TaskExecutor task(c);
    rejects([&]{task.start_move(grasp());}); rejects([&]{task.start_move(single(PhaseKind::Approach,0));});
    rejects([&]{task.start_home(single(PhaseKind::Transfer,0));});
    rejects([&]{task.start_pick(0,grasp(),false,0);}); rejects([&]{task.start_pick(0,grasp(),false,201);});
    rejects([&]{task.start_move(single(PhaseKind::Transfer,0), [] { return false; });});
    rejects([&]{c.set_gripper(true,.5, [] { return false; });});
    rejects([&]{c.set_payload(.1, [] { return false; });});
    rejects([&]{c.send_phase(phase(PhaseKind::Home),.5, [] { return false; });});
    check(d.count()==0,"invalid operator settings sent commands");
    task.start_move(single(PhaseKind::Transfer,0));
    until([&]{return d.count()>0 && !task.status().active;}); completed(c);
    check(task.status().error.empty(),"standalone target move failed");
  }
  { Daemon d; ControllerClient c(d.path,ExecutionMode::Execute);ready(c); TaskExecutor task(c);
    task.start_pick(0,grasp(),false,10); until([&]{return task.status().work==WorkKind::Attach;});
    task.complete_attachment(task.status().token,9);
    until([&]{return task.status().work==WorkKind::Detach;}); task.complete_detachment(task.status().token);
    until([&]{return task.status().work==WorkKind::HomePlan;});
    check(task.status().error.find("< 10 required")!=std::string::npos,"operator attachment minimum ignored");
    check(c.status().payload_mass_kg==0,"failed grasp retained payload after confirmed opening");
    task.stop(); completed(c);
  }
  { Daemon d; d.autoack=false; ControllerClient c(d.path,ExecutionMode::Execute); ready(c); TaskExecutor task(c);
    task.manual_gripper(true,.5);
    until([&]{return d.count()==1;});
    d.acknowledge(false); // accepted but completion delayed; feedback must keep flowing
    const auto first=c.status().feedback->sequence;
    std::this_thread::sleep_for(1100ms);
    check(task.status().active && c.status().pending,"manual command blocked or completed before acknowledgement");
    check(c.status().feedback->sequence > first+10,"manual wait blocked feedback receiver");
    check(d.count()==1,"manual command retried while accepted");
    d.autoack=true;
    const auto started=std::chrono::steady_clock::now(); task.stop();
    check(std::chrono::steady_clock::now()-started < 50ms,"Stop blocked behind manual acknowledgement");
    completed(c); const auto stopped=d.count();
    std::this_thread::sleep_for(50ms);
    check(d.count()==stopped && !task.status().active,"manual command survived cancellation");
  }
  { Daemon d; ControllerClient c(d.path,ExecutionMode::Execute); ready(c); TaskExecutor task(c);
    c.set_payload(.1); completed(c);
    task.manual_gripper(false,.5);
    until([&]{return task.status().work==WorkKind::Detach;});
    check(c.status().payload_mass_kg==0,"manual opening failed to acknowledge zero payload");
    const auto token=task.status().token; task.complete_detachment(token);
    check(!task.status().active,"manual opening did not finish after mapper detachment");
    rejects([&]{task.complete_detachment(token);});
  }
  { Daemon d; d.autoack=false; ControllerClient c(d.path,ExecutionMode::Execute);ready(c);c.set_gripper(true,.5);
    until([&]{return !c.status().error.empty();});check(d.count()==1,"unacknowledged command replayed");
    rejects([&]{c.set_gripper(false,.5);});d.autoack=true;c.stop();completed(c);check(d.count()==2,"stop not sent exactly once");
  }
  { Daemon d; d.autoack=false; ControllerClient c(d.path,ExecutionMode::Execute);ready(c);
    const auto sequence=c.send_phase(phase(PhaseKind::Home),.5);until([&]{return d.count()==1;});d.acknowledge(false);
    until([&]{return c.status().feedback->accepted==sequence;});check(c.status().pending==sequence,"accepted command treated as completed");
    rejects([&]{c.held_planning_position();});
    rejects([&]{c.set_gripper(true,.5);});d.acknowledge();completed(c);
  }
  for(int bad=1;bad<=7;++bad) { Daemon d; ControllerClient c(d.path,ExecutionMode::Execute);ready(c);d.malformed(bad);until([&]{return !c.status().error.empty();});rejects([&]{c.set_gripper(true,.5);});check(d.count()==0,"malformed feedback allowed command"); }
  { Daemon d; ControllerClient c(d.path,ExecutionMode::Execute);ready(c);d.feedback=false;std::this_thread::sleep_for(300ms);rejects([&]{c.set_gripper(true,.5);});rejects([&]{c.held_planning_position();});check(d.count()==0,"stale feedback allowed command"); }
  { Daemon d; ControllerClient c(d.path,ExecutionMode::Execute);ready(c);d.disconnect();until([&]{return !c.status().error.empty();});rejects([&]{c.set_gripper(true,.5);}); }
  { Daemon d; ControllerClient c(d.path,ExecutionMode::Execute);ready(c);
    rejects([&]{c.reset_fault();});
    d.protection(yam::ControllerState::kFault,yam::FaultCode::kHardwareFault);
    until([&]{return c.status().feedback->state==6;}); rejects([&]{c.reset_fault();});
    check(d.count()==0,"reset sent outside protective stop");
    d.protection(yam::ControllerState::kProtectiveStop,yam::FaultCode::kFollowingError);
    until([&]{return c.status().feedback->state==5;});d.feedback=false;
    std::this_thread::sleep_for(300ms);rejects([&]{c.reset_fault();});
    check(d.count()==0,"stale feedback allowed reset");
  }
  { Daemon d; ControllerClient c(d.path,ExecutionMode::Execute);ready(c); c.set_payload(.1);completed(c);
    JointPosition held{};held[2]=.2;held[6]=-.03;auto measured=held;measured[2]=.17;d.positions(measured,held);
    d.protection(yam::ControllerState::kProtectiveStop,yam::FaultCode::kFollowingError);
    until([&]{return c.status().feedback->state==5;});d.autoack=false;
    const auto reset=c.reset_fault();until([&]{return d.count()==2;});
    check(c.status().pending==reset && c.status().error.empty(),"fault latch prematurely failed reset");
    rejects([&]{c.reset_fault();});rejects([&]{c.set_gripper(false,.5);});
    d.hold_without_ack();until([&]{return c.status().feedback->state==1;});
    check(c.status().pending==reset,"Holding without matching sequence completed reset");
    d.acknowledge();completed(c);
    check(c.status().payload_mass_kg==.1F && d.mass()==.1F,"reset lost payload");
    check(c.status().feedback->position==measured,"reset moved measured pose");
    std::this_thread::sleep_for(50ms);check(d.count()==2,"reset replayed a command");
  }
  { Daemon d; ControllerClient c(d.path,ExecutionMode::Execute);ready(c);
    d.protection(yam::ControllerState::kProtectiveStop,yam::FaultCode::kFollowingError);
    until([&]{return c.status().feedback->state==5;});d.autoack=false;
    c.reset_fault();until([&]{return !c.status().error.empty();});
    check(c.status().error.find("Reset not applied")!=std::string::npos && d.count()==1,"unapplied reset retried or succeeded");
    rejects([&]{c.send_phase(phase(PhaseKind::Home),.5);});
  }
  { Daemon d; ControllerClient c(d.path,ExecutionMode::Execute);ready(c);
    d.protection(yam::ControllerState::kProtectiveStop,yam::FaultCode::kFollowingError);
    until([&]{return c.status().feedback->state==5;});d.disconnect();
    until([&]{return !c.status().error.empty();});rejects([&]{c.reset_fault();});check(d.count()==0,"disconnected reset sent");
  }
  { Daemon d; ControllerClient c(d.path,ExecutionMode::Execute);ready(c);TaskExecutor task(c);task.start_pick(0,grasp(),true);
    until([&]{return task.status().work==WorkKind::Attach;});const auto old_token=task.status().token;
    d.protection(yam::ControllerState::kProtectiveStop,yam::FaultCode::kFollowingError);
    until([&]{return c.status().feedback->state==5;});
    const auto before=d.count();task.reset_fault();completed(c);until([&]{return !task.status().active;});
    check(task.status().error.empty() && task.status().phase=="idle","task reset retained failure");
    rejects([&]{task.complete_attachment(old_token,10);});
    std::this_thread::sleep_for(50ms);check(d.count()==before+1,"reset replayed automatic task work");
    check(c.status().payload_mass_kg==.1F,"task reset lost payload compensation");
  }
  { Daemon d; d.autoack=false;ControllerClient c(d.path,ExecutionMode::Execute);ready(c);TaskExecutor task(c);
    task.manual_gripper(true,.5);until([&]{return d.count()==1;});
    d.protection(yam::ControllerState::kProtectiveStop,yam::FaultCode::kFollowingError);
    until([&]{return task.status().phase=="error" && d.count()>=2;});
    check(!task.status().error.empty(),"fault was not exposed before recovery");
    d.autoack=true;task.reset_fault();completed(c);until([&]{return !task.status().active;});
    check(task.status().error.empty(),"acknowledged recovery retained old task/controller error");
  }
  { Daemon d; ControllerClient c(d.path,ExecutionMode::Execute);ready(c); TaskExecutor task(c);task.start_pick(0,grasp(),true);
    until([&]{return task.status().work==WorkKind::Attach;});const auto token=task.status().token;
    rejects([&]{task.complete_attachment(token-1,1);});task.complete_attachment(token,1);
    until([&]{return task.status().work==WorkKind::TransferPlan;});
    rejects([&]{task.complete_plan(task.status().token,single(PhaseKind::Transfer,0));});
    task.complete_plan(task.status().token,single(PhaseKind::Transfer,.1));
    until([&]{return task.status().work==WorkKind::Detach;});
    rejects([&]{task.complete_detachment(task.status().token-1);});
    task.complete_detachment(task.status().token);
    until([&]{return !task.status().active;});check(task.status().error.empty(),"pick failed");check(c.status().payload_mass_kg==0,"release retained payload");completed(c);
  }
  { Daemon d; ControllerClient c(d.path,ExecutionMode::Execute);ready(c);TaskExecutor task(c);task.start_pick(0,grasp(),true);
    until([&]{return task.status().work==WorkKind::Attach;});task.complete_attachment(task.status().token,10);
    until([&]{return task.status().work==WorkKind::TransferPlan;});const auto token=task.status().token;task.fail_work(token,"no collision-free transfer");completed(c);
    check(task.status().phase=="error","failure not terminal");check(d.mass()==.1F,"loaded failure released payload");rejects([&]{task.complete_plan(token,single(PhaseKind::Transfer,.1));});
  }
  { Daemon d; ControllerClient c(d.path,ExecutionMode::Execute);ready(c);TaskExecutor task(c);task.start_pick(0,grasp(),true);
    until([&]{return task.status().work==WorkKind::Attach;});task.complete_attachment(task.status().token,1);
    until([&]{return task.status().work==WorkKind::TransferPlan;});const auto token=task.status().token;
    task.fail_work(token,"no collision-free transfer",true);
    until([&]{return task.status().work==WorkKind::Detach;});
    check(d.mass()==0,"failed transfer release retained payload");
    rejects([&]{task.complete_plan(token,single(PhaseKind::Transfer,.1));});
    task.complete_detachment(task.status().token);
    until([&]{return !task.status().active;});
    check(task.status().phase=="idle","failed transfer did not allow another pick");
    task.start_pick(1,grasp(),true);until([&]{return task.status().work==WorkKind::Attach;});task.stop();completed(c);
  }
  { Daemon d; ControllerClient c(d.path,ExecutionMode::Execute);ready(c);TaskExecutor task(c);task.start_pick(0,grasp(),true);
    until([&]{return task.status().work==WorkKind::Attach;});task.complete_attachment(task.status().token,10);
    until([&]{return task.status().work==WorkKind::TransferPlan;});d.opening_stuck=true;
    task.complete_plan(task.status().token,single(PhaseKind::Transfer,.1));until([&]{return task.status().phase=="error";});completed(c);
    check(d.mass()==.1F,"unconfirmed opening dropped payload compensation");
  }
  { Daemon d; ControllerClient c(d.path,ExecutionMode::Execute);ready(c);TaskExecutor task(c);
    // Several failed grasps must release safely without being counted as drops.
    for (int attempt=0;attempt<3;++attempt) {
      task.start_pick(7,grasp(),true);
      until([&]{return task.status().work==WorkKind::Attach;});
      task.complete_attachment(task.status().token,0,true);
      until([&]{return task.status().work==WorkKind::Detach;});
      check(!task.status().drop_reached,"failed-grasp recovery counted as a drop");
      task.complete_detachment(task.status().token);
      check(!task.status().active && c.status().payload_mass_kg==0,"failed-grasp retry not ready");
    }
    task.start_pick(7,grasp(),true);
    until([&]{return task.status().work==WorkKind::Attach;});
    task.complete_attachment(task.status().token,10);
    until([&]{return task.status().work==WorkKind::TransferPlan;});
    const auto token=task.status().token; const auto before=d.count();
    rejects([&]{task.retry_plan(token-1);});
    for(int attempt=0;attempt<20;++attempt) task.retry_plan(token);
    check(d.count()==before && c.status().payload_mass_kg==.1F,"drop retries moved or released payload");
    task.complete_plan(token,single(PhaseKind::Transfer,.1));
    until([&]{return task.status().work==WorkKind::Detach;});
    check(task.status().drop_reached,"confirmed transfer missing from drop release");
    task.complete_detachment(task.status().token);
    until([&]{return !task.status().active;});
    completed(c);const auto done=d.count();std::this_thread::sleep_for(50ms);
    check(d.count()==done && task.status().phase=="idle","released task issued unrequested followup");
    rejects([&]{task.retry_plan(token);});
    task.start_home(single(PhaseKind::Home,0));
    until([&]{return !task.status().active;});completed(c);
    check(d.count()==done+1 && task.status().phase=="idle" && c.status().payload_mass_kg==0,
          "return Home after confirmed drop failed");
  }
  { Daemon d; ControllerClient c(d.path,ExecutionMode::Execute);ready(c);TaskExecutor task(c);task.start_pick(0,grasp(),true);
    until([&]{return task.status().work==WorkKind::Attach;});const auto token=task.status().token;task.stop();completed(c);
    rejects([&]{task.complete_attachment(token,10);});check(!task.status().active,"stop retained active task");check(d.mass()==.1F,"stop during attachment lost payload");
  }
  { Daemon d; ControllerClient c(d.path,ExecutionMode::Execute);ready(c);TaskExecutor task(c);task.start_pick(0,grasp(),true);
    until([&]{return task.status().work==WorkKind::Attach;});task.complete_attachment(task.status().token,0);
    until([&]{return task.status().work==WorkKind::Detach;});task.complete_detachment(task.status().token);
    until([&]{return task.status().work==WorkKind::HomePlan;});check(c.status().payload_mass_kg==0,"failed pick home retained payload");
    task.complete_plan(task.status().token,single(PhaseKind::Home,0));until([&]{return !task.status().active;});
    check(!task.status().error.empty(),"failed pickup lost failure status");
  }
  std::cout<<"Native admission, transport and task checks passed\n";
 } catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
