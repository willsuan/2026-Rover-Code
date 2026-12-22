// Offline reliability for existing reciprocal matches. Expects 18 contiguous
// feature planes and the three affine layers of our fixed ONNX topology.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
namespace {
using Raster = py::array_t<float, py::array::c_style>;
using Mask = py::array_t<bool, py::array::c_style>;
constexpr int block = 64;
constexpr int inputs = 18;
using Row = std::array<float, block>;
template <int C> using Planes = std::array<Row, C>;

template <int In, int Out>
struct Affine {
  float w[Out][In], b[Out];

  Affine(const Raster &weight, const Raster &bias) {
    if (weight.ndim() != 2 || weight.shape(0) != Out ||
        weight.shape(1) != In || bias.size() != Out)
      throw std::invalid_argument("layer shape");
    for (int j = 0; j < Out; ++j) {
      b[j] = bias.data()[j];
      if (!std::isfinite(b[j])) throw std::invalid_argument("bias");
      for (int k = 0; k < In; ++k) {
        float value = weight.data()[j * In + k];
        if (!std::isfinite(value)) throw std::invalid_argument("weight");
        w[j][k] = value;
      }
    }
  }

  void operator()(const Planes<In> &x, Planes<Out> &y) const {
    for (int j = 0; j < Out; ++j) {
      y[j].fill(b[j]);
      for (int k = 0; k < In; ++k)
        for (int i = 0; i < block; ++i)
          y[j][i] += w[j][k] * x[k][i];
      if constexpr (Out > 1)
        for (float &z : y[j]) z = std::max(z, 0.0f);
    }
  }
};

class Network {
  Affine<inputs, 16> first;
  Affine<16, 8> second;
  Affine<8, 1> last;

 public:
  explicit Network(const std::array<Raster, 6> &p)
      : first(p[0], p[1]), second(p[2], p[3]), last(p[4], p[5]) {}

  Raster predict(const std::array<Raster, inputs> &planes, const Mask &keep) const {
    if (keep.ndim() != 2 || keep.shape(0) <= 0 || keep.shape(0) > 1536 ||
        keep.shape(1) <= 0 || keep.shape(1) > 2048)
      throw std::invalid_argument("mask shape");
    const int n = static_cast<int>(keep.size());
    for (const auto &plane : planes)
      if (plane.ndim() != 2 || plane.shape(0) != keep.shape(0) ||
          plane.shape(1) != keep.shape(1))
        throw std::invalid_argument("channel shape");

    // Hold the GIL while viewing borrowed arrays. Compact candidates per tile.
    Raster result({keep.shape(0), keep.shape(1)});
    auto *output = result.mutable_data();
    std::fill_n(output, n, 0.0f);
    const bool *mask = keep.data();
    alignas(64) Planes<inputs> in{};
    alignas(64) Planes<16> hid1;
    alignas(64) Planes<8> hid2;
    alignas(64) Planes<1> logits;
    std::array<int,block> indices{};
    for (int base = 0; base < n;) {
      int count = 0;
      while (count < block && base < n) {
        if (mask[base]) indices[count++] = base;
        ++base;
      }
      if (count == 0) break;
      for (int k = 0; k < inputs; ++k) {
        const float *src = planes[k].data();
        for (int i = 0; i < count; ++i)
          in[k][i] = src[indices[i]];
      }
      first(in, hid1);
      second(hid1, hid2);
      last(hid2, logits);
      for (int i = 0; i < count; ++i)
        output[indices[i]] = 1.0f / (1.0f + std::exp(-logits[0][i]));
    }
    return result;
  }
};
}  // namespace

PYBIND11_MODULE(_stereo_mlp, m) {
  py::class_<Network>(m, "Network")
      .def(py::init<const std::array<Raster, 6> &>())
      .def("predict", &Network::predict, py::arg("planes"), py::arg("keep").noconvert());
}
