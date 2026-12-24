#include "sampling.hpp"
#include <iostream>

namespace {
using namespace stereo_preview;
void check(bool condition) {
  if (!condition) throw std::runtime_error("terrain preview test");
}

void solve() {
  Normal eq;
  Vec p;
  check(!eq.solve(p));
  for (int i=-20; i<=20; ++i) eq.add({1.0,i*0.03,-0.44},0.5);
  check(!eq.solve(p));
  std::vector<Observation> points;
  for (int j=-20; j<=20; ++j) {
    for (int i=0; i<=40; ++i) {
      const double x=0.84+i*0.04, y=j*0.04;
      const double z=-0.43+0.01*x-0.04*y;
      points.push_back({{x,y,z},0.025,0.8});
    }
  }
  check(estimate(points,p));
  check(std::abs(p.x-0.01)<1e-10 && std::abs(p.y+0.04)<1e-10 &&
        std::abs(p.z+0.43)<1e-10);
  for (std::size_t i=0; i<points.size(); i+=7) points[i].position.z+=0.16;
  check(estimate(points,p) && std::abs(p.z+0.43)<0.0001);
}

void projection() {
  std::vector<double> rays(3*Pixels);
  for (int i=0; i<Pixels; ++i) {
    rays[3*i]=0.70+(i%Width)/100.0;
    rays[3*i+1]=(i/Width-60)*0.012;
    rays[3*i+2]=-0.42;
  }
  Projector model(rays.data(),rays.size(),{0,0,0},400.0);
  std::vector<std::uint16_t> image(Pixels);
  auto empty=model.project(image.data(),image.size());
  check(empty.status==Status::Ground && !empty.points);
  std::fill(image.begin(),image.end(),400);
  auto full=model.project(image.data(),image.size());
  check(full.status==Status::OK && full.points==Pixels);
  check(std::abs(full.plane.z+0.42)<1e-12);
  int count=0;
  for (int i=0; i<Cells; ++i) {
    check(std::abs(full.grid[i])<1e-6);
    count+=full.grid[Cells+i]>0;
  }
  check(count>1000);
  bool threw=false;
  try { model.project(image.data(),1); } catch (const std::invalid_argument&) {
    threw=true;
  }
  check(threw);
}

void sampling() {
  std::array<float,2*Cells> grid{};
  float out[2];
  grid[0]=0.05f;
  grid[Cells]=0.75f;
  sample(grid.data(),MinX,MinY,out);
  check(out[0]==grid[0] && out[1]==0.1875f);
  sample(grid.data(),MinX-0.05,MinY,out);
  check(out[0]==0 && out[1]==0);
  std::array<double,Samples*2> geometry{};
  std::array<float,Steps*4> transforms{};
  for (int i=0; i<Steps; ++i) {
    transforms[4*i]=static_cast<float>(MinX+0.025);
    transforms[4*i+1]=static_cast<float>(MinY+0.025);
    transforms[4*i+2]=1;
  }
  std::vector<float> entries(Samples*Steps*2);
  sample_all(grid.data(),geometry.data(),transforms.data(),1,entries.data());
  check(std::abs(entries.back()-0.75f)<1e-5);
}
}  // namespace

int main() {
  try { solve(); projection(); sampling(); }
  catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  return 0;
}
