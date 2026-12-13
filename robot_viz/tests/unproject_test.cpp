// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "../src/unproject.hpp"
#include <cassert>
#include <iostream>

int main() {
  // Non-identity world transform plus perspective, asymmetric pixel location.
  const std::array<float, 16> m{2,0,0,0, 0,3,0,0, 0,0,-1.002F,-1, -.4F,.9F,1.804F,2};
  const int width=800,height=600,x=563,y=172;
  const float depth=.72F;
  auto p=viz::detail::unproject(m,x,y,depth,width,height);
  assert(p);
  double clip[4]{};
  for(int r=0;r<4;++r) clip[r]=m[r]*(*p)[0]+m[4+r]*(*p)[1]+m[8+r]*(*p)[2]+m[12+r];
  assert(std::abs((clip[0]/clip[3]+1)*width/2-(x+.5))<.001);
  assert(std::abs((clip[1]/clip[3]+1)*height/2-(y+.5))<.001);
  assert(std::abs((clip[2]/clip[3]+1)/2-depth)<1e-6);
  assert(!viz::detail::unproject(m,x,y,1,width,height));
  assert(!viz::detail::unproject(m,-1,y,depth,width,height));
  assert(!viz::detail::unproject({},x,y,depth,width,height));
  std::cout << "PASS: world-space unprojection, perspective, translation, invalid hits\n";
}
