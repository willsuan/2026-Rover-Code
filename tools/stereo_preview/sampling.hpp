// A single observation reused across all projected paths.
#pragma once
#include "projection.hpp"

namespace stereo_preview {
constexpr int Steps = 20, Samples = 6*5*3;

inline void sample(const float* field, double x, double y, float* out) {
  out[0] = out[1] = 0;
  const double u = (x-MinX)/CellSize-0.5, v = (y-MinY)/CellSize-0.5;
  if (u<=-1 || u>=Columns || v<=-1 || v>=Rows) return;
  const int i = static_cast<int>(std::floor(u));
  const int j = static_cast<int>(std::floor(v));
  const double dx = u-i, dy = v-j;
  double support = 0, sum = 0;
  for (int a=0; a<=1; ++a) {
    if (i+a<0 || i+a>=Columns) continue;
    for (int b=0; b<=1; ++b) {
      if (j+b<0 || j+b>=Rows) continue;
      const int cell = (j+b)*Columns + i+a;
      const double w = (a ? dx : 1-dx)*(b ? dy : 1-dy)*field[Cells+cell];
      sum += w*field[cell];
      support += w;
    }
  }
  if (support >= 0.15) {
    out[0] = static_cast<float>(sum/support);
    out[1] = static_cast<float>(std::min(1.0,support));
  }
}

// Each transform holds x, y, cos(theta), sin(theta). Trigonometric values
// are computed once per interval using the reference midpoint convention.
inline void sample_all(const float* field, const double* geometry,
                       const float* frames, std::size_t n, float* out) {
  require(field && geometry && frames && out && n>=1 && n<=256, "sample batch");
  for (int i=0; i<Cells; ++i) {
    require(std::abs(field[i]) <= 0.25 && field[i+Cells]>=0 && field[i+Cells]<=1,
            "grid values");
  }
  for (int i=0; i<2*Samples; ++i) require(std::abs(geometry[i]) < 10, "track geometry");
  for (std::size_t index=0; index<n*Steps; ++index) {
    const float* f = frames+4*index;
    const double x=f[0], y=f[1], c=f[2], s=f[3];
    require(std::isfinite(x) && std::isfinite(y) && std::abs(c*c+s*s-1) < 1e-5,
            "invalid transform");
    for (int k=0; k<Samples; ++k) {
      const double u=geometry[2*k], v=geometry[2*k+1];
      sample(field, x+c*u-s*v, y+s*u+c*v, out);
      out += 2;
    }
  }
}
}  // namespace stereo_preview
