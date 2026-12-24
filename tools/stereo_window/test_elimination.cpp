#include "elimination.hpp"
#include <limits>

using namespace stereo_window;

namespace {
void expect(bool result) {
  if (!result) throw std::runtime_error("bad test result");
}

template<class T = std::invalid_argument, class F>
void refuses(F&& f) {
  try {
    f();
  } catch (const T&) {
    return;
  }
  throw std::runtime_error("expected rejection");
}
}  // namespace

int main() {
  const Calibration cal{200, 128, 96, 0, .1};
  const std::int64_t v[]{0,1,0,1};
  const std::int64_t p[]{0,0,1,1};
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double pixel[]{128,96,10, 128,96,nan, 178,146,5, 178,146,5};
  const double lm[]{0,0,2, 1,1,4};
  double pose[32]{};
  for (int i=0; i<4; ++i) pose[i*5]=pose[16+i*5]=1;
  Problem scene(cal,2,2,4,v,p,pixel);
  const auto step=scene.reduce(pose,lm,.5,.1);
  expect(step.leaves.size()==2 && step.cross.size()==2 && step.n==6);
  for (auto d:step.rhs) expect(d==0.);
  for (auto d:step.squared) expect(d==0.);
  for (auto d:step.h) expect(std::isfinite(d));
  double output[6]{};
  step.recover(step.rhs.data(),output);
  for (auto d:output) expect(d==0.);
  pose[19]=.01;
  const auto changed=scene.reduce(pose,lm,.55,1.);
  expect(std::abs(changed.squared[1]-1.)<1.e-10);
  expect(std::abs(changed.squared[3]-.25)<1.e-10);
  expect(changed.rhs[0]<0.);
  for (int i=0; i<6; ++i)
    for (int j=0; j<6; ++j)
      expect(std::abs(changed.h[i*6+j]-changed.h[j*6+i]) < 1.e-8);
  refuses([&] { scene.reduce(pose,lm,.01,1.); });
  refuses([&] { scene.reduce(pose,lm,.5,nan); });
  refuses([&] { Problem(cal,2,2,4,p,p,pixel); });
  refuses([&] { Problem(cal,2,1,4,v,p,pixel); });
  refuses([&] { Problem(cal,8,2,4,v,p,pixel); });
  refuses([&] { Problem(cal,2,max_points+1,4,v,p,pixel); });
  refuses([&] { Reduction(std::numeric_limits<int>::max(),1,2); });
  const std::int64_t wrong[]{0,1,-1,1};
  refuses([&] { Problem(cal,2,2,4,v,wrong,pixel); });
  refuses([&] { Problem(cal,2,2,4,wrong,p,pixel); });
  pose[27]=-2;
  refuses<Lost>([&] { scene.reduce(pose,lm,.5,.1); });
  return 0;
}
