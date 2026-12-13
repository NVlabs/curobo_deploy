// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "yam_controller/config.hpp"
#include "yam_controller/trajectory.hpp"
#include <fstream>
#include <iostream>
#include <cmath>
#include <algorithm>
int main(int argc, char** argv) {
  if(argc != 3) return 2;
  yam::SampledTrajectoryCommandV2 cmd;
  std::ifstream packet(argv[1], std::ios::binary);
  packet.seekg(16); packet.read(reinterpret_cast<char*>(&cmd), sizeof(cmd));
  if(!packet) return 3;
  yam::KinematicState start;
  std::ifstream reference(argv[2]);
  for(auto& q: start.position) reference >> q;
  if(!reference) return 4;
  auto out=yam::TrajectoryBuilder(yam::ControllerConfig::yamDefaults()).build(cmd,start);
  if(!out.ok) { std::cout << "REJECT " << out.message << '\n'; return 1; }
  double ep=0,ev=0,ea=0, t=0;
  for(size_t i=0;i<cmd.num_samples;++i) {
    auto s=i==0 ? out.trajectory.segments[0].evaluate(0) :
      out.trajectory.segments[i-1].evaluate(out.trajectory.segments[i-1].duration_s);
    for(size_t j=0;j<yam::kDof;++j) {
      ep=std::max(ep,std::abs(s.position[j]-cmd.position[i][j]));
      ev=std::max(ev,std::abs(s.velocity[j]-cmd.velocity[i][j]*cmd.speed_scale));
      ea=std::max(ea,std::abs(s.acceleration[j]-cmd.acceleration[i][j]*cmd.speed_scale*cmd.speed_scale));
    }
    if(i+1<cmd.num_samples) t+=cmd.segment_dt_s[i]/cmd.speed_scale;
  }
  std::cout << "PASS samples=" << cmd.num_samples << " duration=" << out.trajectory.durationS()
    << " expected_duration=" << t << " max_q_error=" << ep << " max_qd_error=" << ev
    << " max_qdd_error=" << ea << '\n';
  return (ep>1e-5 || ev>1e-3 || ea>1e-2 || std::abs(t-out.trajectory.durationS())>1e-6) ? 5:0;
}
