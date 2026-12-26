// Serial kernels for the three expensive scans in the offline surface study.
// Evidence and rasterization have no access to the simulator's ground truth.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace py = pybind11;
namespace {
using Image = py::array_t<std::uint8_t, py::array::c_style>;
using Array = py::array_t<float, py::array::c_style>;
using Index = py::array_t<std::int32_t, py::array::c_style>;
constexpr int columns = 11, features = 19;

void require(bool ok, const char* issue) {
  if (!ok) throw std::invalid_argument(issue);
}

struct V {
  float x, y, z;
  V operator-(V a) const { return {x - a.x, y - a.y, z - a.z}; }
  V operator*(float s) const { return {x * s, y * s, z * s}; }
  float dot(V a) const { return x * a.x + y * a.y + z * a.z; }
  float squared() const { return dot(*this); }
};

V rotate(const float* p, V a) {
  return {p[0] * a.x + p[1] * a.y + p[2] * a.z,
          p[4] * a.x + p[5] * a.y + p[6] * a.z,
          p[8] * a.x + p[9] * a.y + p[10] * a.z};
}

V apply(const float* p, V a) {
  V b = rotate(p, a);
  return {b.x + p[3], b.y + p[7], b.z + p[11]};
}

struct Camera {
  int h, w;
  float f, cx, cy, fb;
  Camera(const Array& intrinsics, py::ssize_t height, py::ssize_t width) {
    require(height >= 80 && height <= 768 && width >= 128 && width <= 1024,
            "image extent");
    h = static_cast<int>(height);
    w = static_cast<int>(width);
    require(intrinsics.ndim() == 1 && intrinsics.size() == 4,
            "intrinsic shape");
    const float* p = intrinsics.data();
    f = p[0];
    cx = p[1];
    cy = p[2];
    fb = p[3];
    require(f > 10 && f < 10000 && cx >= 0 && cy >= 0 && cx < w && cy < h &&
                fb > 0.1f && fb < 1e4f,
            "intrinsic range");
  }
  V ray(int x, int y) const { return {(x - cx) / f, (y - cy) / f, 1}; }
  float u(V a) const { return cx + f * a.x / a.z; }
  float v(V a) const { return cy + f * a.y / a.z; }
};

int poses(const Array& x) {
  require(x.ndim() == 3 && x.shape(0) >= 1 && x.shape(0) <= 120 &&
              x.shape(1) == 3 && x.shape(2) == 4,
          "transform stack");
  for (py::ssize_t i = 0; i < x.size(); ++i) {
    require(std::abs(x.data()[i]) < 1e4f, "transform range");
  }
  return static_cast<int>(x.shape(0));
}

int points(const Array& x) {
  require(x.ndim() == 2 && x.shape(0) <= 8000000 && x.shape(1) == columns,
          "cloud layout");
  for (py::ssize_t i = 0; i < x.size(); ++i) {
    require(std::abs(x.data()[i]) < 1e4f, "cloud value");
  }
  for (int i = 0; i < x.shape(0); ++i) {
    const float* p = x.data() + i * columns;
    require(p[4] >= 0 && p[4] <= 1 && p[5] > 0 && p[5] < 5 && p[6] <= p[7],
            "disk extent");
  }
  return static_cast<int>(x.shape(0));
}

float ratio(float a, float b) { return b > 0 ? a / b : 0; }

// The measured-camera path votes on every completed disk before any view query.
Array evidence(const Array& cloud, const Array& transforms,
               const Array& intrinsics, const Array& depth, const Array& weight,
               const Image& gray) {
  const int count = points(cloud), views = poses(transforms);
  require(depth.ndim() == 3 && depth.shape(0) == views, "depth stack");
  Camera c(intrinsics, depth.shape(1), depth.shape(2));
  for (const auto* other : {static_cast<const py::array*>(&weight),
                            static_cast<const py::array*>(&gray)}) {
    require(other->ndim() == 3 && other->shape(0) == views &&
                other->shape(1) == c.h && other->shape(2) == c.w,
            "measurement stack");
  }
  Array values({count, features});
  for (int i = 0; i < count; ++i) {
    const float* p = cloud.data() + columns * i;
    const V xyz{p[0], p[1], p[2]}, normal{p[8], p[9], p[10]};
    float inside = 0, valid = 0, agree = 0, free = 0, hidden = 0;
    float support = 0, contradiction = 0, absolute = 0, signed_error = 0,
          photo = 0;
    float incidence = 0, strongest = 0, spread = 0, discontinuity = 0;
    V origin{};
    int first = -1, last = -1;
    for (int j = 0; j < views; ++j) {
      const float* t = transforms.data() + 12 * j;
      V q = apply(t, xyz);
      if (q.z <= 0.1f) continue;
      const float u = c.u(q), v = c.v(q);
      if (!(u >= 1 && v >= 1 && u < c.w - 2 && v < c.h - 2)) continue;
      inside++;
      const int k = (j * c.h + static_cast<int>(v + 0.5f)) * c.w +
                    static_cast<int>(u + 0.5f);
      const float d = depth.data()[k], mass = weight.data()[k];
      if (!(d > 0 && mass > 0)) continue;
      valid++;
      const float predicted = c.fb / q.z;
      const float error = predicted - d;
      const float gate = std::clamp(0.06f * predicted, 0.35f, 1.0f);
      absolute += std::min(3.0f, std::abs(error));
      signed_error += std::clamp(error, -3.0f, 3.0f);
      if (error > gate) {
        free++;
        contradiction += mass;
      } else if (error < -gate) {
        hidden++;
      } else {
        agree++;
        support += mass;
        photo += std::min(60.0f, std::abs(gray.data()[k] - p[3]));
        float edge = 0;
        for (int offset : {-1, 1, c.w, -c.w}) {
          edge = std::max(edge, std::abs(depth.data()[k + offset] - d));
        }
        discontinuity += std::min(3.0f, edge);
        // Unit ray in the map frame. Temporal separation alone cannot tell
        // whether distinct supporting cameras had meaningful parallax.
        V ray = q * (1.0f / std::sqrt(q.squared()));
        V view{t[0] * ray.x + t[4] * ray.y + t[8] * ray.z,
               t[1] * ray.x + t[5] * ray.y + t[9] * ray.z,
               t[2] * ray.x + t[6] * ray.y + t[10] * ray.z};
        const float face = -normal.dot(view);
        incidence += face;
        strongest = std::max(strongest, face);
        if (first < 0) {
          first = j;
          origin = view;
        }
        last = j;
        spread = std::max(spread, (view - origin).squared());
      }
    }
    const float vote =
        std::sqrt(p[4]) * (support + 0.5f) / (1 + support + 4 * contradiction);
    const float row[] = {p[4],
                         std::log(p[5]),
                         (p[7] - p[6] + 1) / views,
                         inside / views,
                         ratio(valid, inside),
                         ratio(agree, valid),
                         ratio(free, valid),
                         ratio(hidden, valid),
                         ratio(support, valid),
                         ratio(contradiction, valid),
                         ratio(absolute, valid),
                         ratio(signed_error, valid),
                         ratio(photo, agree),
                         ratio(incidence, agree),
                         strongest,
                         static_cast<float>(last - first) / views,
                         std::sqrt(spread),
                         ratio(discontinuity, agree),
                         vote};
    static_assert(sizeof(row) == features * sizeof(float));
    std::copy_n(row, features, values.mutable_data() + i * features);
  }
  return values;
}

// Conservative projected bounds enclose the disk. Each pixel then gets an
// exact plane intersection and circular footprint test in camera coordinates.
py::tuple raster(const Array& cloud, const Array& transform,
                 const Array& intrinsics, int height, int width) {
  const Camera c(intrinsics, height, width);
  const int count = points(cloud);
  require(poses(transform) == 1, "one target transform");
  Index winner({height, width});
  Array disparity({height, width});
  std::fill_n(winner.mutable_data(), height * width, -1);
  std::fill_n(disparity.mutable_data(), height * width, 0.0f);
  for (int i = 0; i < count; ++i) {
    const float* p = cloud.data() + columns * i;
    const V q = apply(transform.data(), {p[0], p[1], p[2]});
    const V n = rotate(transform.data(), {p[8], p[9], p[10]});
    const float radius = p[5], plane = n.dot(q);
    if (q.z <= radius + 0.10f || plane >= -1e-6f) continue;
    const float scale = c.f * radius / (q.z - radius);
    const float dx = scale * (1 + std::abs(q.x / q.z));
    const float dy = scale * (1 + std::abs(q.y / q.z));
    const float u = c.u(q), v = c.v(q);
    if (u + dx < 0 || v + dy < 0 || u - dx >= width || v - dy >= height)
      continue;
    const int a = static_cast<int>(std::max(0.0f, u - dx));
    const int b = static_cast<int>(std::min(width - 1.0f, u + dx));
    const int l = static_cast<int>(std::max(0.0f, v - dy));
    const int r = static_cast<int>(std::min(height - 1.0f, v + dy));
    for (int y = l; y <= r; ++y) {
      for (int x = a; x <= b; ++x) {
        const int k = y * width + x;
        const V ray = c.ray(x, y);
        const float denom = n.dot(ray);
        if (denom >= -1e-7f) continue;
        const float z = plane / denom;
        const float d = c.fb / z;
        if (d <= disparity.data()[k] ||
            (ray * z - q).squared() > radius * radius)
          continue;
        winner.mutable_data()[k] = i;
        disparity.mutable_data()[k] = d;
      }
    }
  }
  return py::make_tuple(winner, disparity);
}

// Ground-truth-only label pass. Examine the four neighboring source pixel
// centres near each reprojection. A single agreement in either eye suffices.
Image unseen(const Array& target, const Array& source, const Array& transforms,
             const Array& intrinsics) {
  const int views = poses(transforms);
  require(target.ndim() == 2, "target reference");
  const Camera c(intrinsics, target.shape(0), target.shape(1));
  require(source.ndim() == 4 && source.shape(0) == views &&
              source.shape(1) == 2 && source.shape(2) == c.h &&
              source.shape(3) == c.w,
          "source references");
  Image mask({c.h, c.w});
  for (int y = 0; y < c.h; ++y) {
    for (int x = 0; x < c.w; ++x) {
      const int k = y * c.w + x;
      const float d = target.data()[k];
      mask.mutable_data()[k] = 0;
      if (!(d > 0)) continue;
      const V point = c.ray(x, y) * (c.fb / d);
      bool seen = false;
      for (int j = 0; j < views && !seen; ++j) {
        const V q = apply(transforms.data() + 12 * j, point);
        if (q.z <= 0.10f) continue;
        const float v = c.v(q), ref = c.fb / q.z;
        if (!(v >= 0 && v <= c.h - 1)) continue;
        const int a = static_cast<int>(v);
        for (int side = 0; side < 2 && !seen; ++side) {
          const float u = c.u(q) - side * ref;
          if (!(u >= 0 && u <= c.w - 1)) continue;
          const int b = static_cast<int>(u);
          const auto* image = source.data() + (2 * j + side) * c.h * c.w;
          for (int row = a; row <= std::min(c.h - 1, a + 1); ++row) {
            for (int col = b; col <= std::min(c.w - 1, b + 1); ++col) {
              const float value = image[row * c.w + col];
              const float delta = std::abs(value - ref);
              if (value > 0 && delta <= 1.0f && delta <= 0.10f * ref)
                seen = true;
            }
          }
        }
      }
      mask.mutable_data()[k] = !seen;
    }
  }
  return mask;
}
}  // namespace

PYBIND11_MODULE(_surface_checks, m) {
  using py::arg;
  m.def("evidence", &evidence, arg("cloud").noconvert(),
        arg("transforms").noconvert(), arg("intrinsics").noconvert(),
        arg("depth").noconvert(), arg("weight").noconvert(),
        arg("gray").noconvert());
  m.def("raster", &raster, arg("cloud").noconvert(),
        arg("transform").noconvert(), arg("intrinsics").noconvert(),
        arg("height"), arg("width"));
  m.def("unseen", &unseen, arg("target").noconvert(), arg("source").noconvert(),
        arg("transforms").noconvert(), arg("intrinsics").noconvert());
}
