#include "sweep.hpp"
#include <cstdint>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;
using namespace corridor;

template <typename T>
using Buffer = py::array_t<T, py::array::c_style>;

template <typename T>
const T* checked(const Buffer<T>& a) {
    const T* ptr = a.data();
    if (reinterpret_cast<std::uintptr_t>(ptr) % alignof(T))
        throw py::value_error("unaligned route buffer");
    return ptr;
}

const float* field(const Buffer<float>& a,int rows,int cols,float limit) {
    if (a.ndim()!=2 || a.shape(0)!=rows || a.shape(1)!=cols)
        throw py::value_error("invalid survey raster");
    const auto* values = checked(a);
    for (int i=0; i<rows*cols; ++i)
        if (!(values[i] >= 0.0f && values[i] <= limit))
            throw py::value_error("invalid survey values");
    return values;
}

py::tuple run(const Buffer<double>& paths,const Buffer<double>& layout,
              const Buffer<float>& range,const Buffer<float>& support,bool edge) {
    if (paths.ndim()!=3 || paths.shape(2)!=4 || paths.shape(1)<1 ||
        paths.shape(1)>1024 || paths.shape(0)<1 || paths.shape(0)>8192 ||
        layout.ndim()!=2 || layout.shape(0)!=kPoints || layout.shape(1)!=2)
        throw py::value_error("invalid route sweep dimensions");
    const auto* positions = checked(layout);
    Footprint body;
    for (int i=0; i<kPoints; ++i) {
        const double x = positions[2*i], y=positions[2*i+1];
        if (!(std::abs(x)<=2.0 && std::abs(y)<=2.0))
            throw py::value_error("invalid body offsets");
        body.forward[i]=x;
        body.left[i]=y;
    }
    const auto* distance = field(range,kRangeHeight,kRangeWidth,20.0f);
    const auto* weight = field(support,kHeight,kWidth,1.0f);
    const auto* input = checked(paths);
    const auto n = paths.shape(0), steps = paths.shape(1);
    Buffer<float> link(n), tire(n), penalty(n);
    Buffer<double> seen(n);
    auto* l=link.mutable_data(); auto* t=tire.mutable_data();
    auto* s=seen.mutable_data(); auto* p=penalty.mutable_data();
    const auto fn = edge ? sweep<true> : sweep<false>;
    for (py::ssize_t i=0; i<n; ++i) {
        const auto result=fn(input + i*steps*4,steps,body,distance,weight);
        l[i]=result.link;
        t[i]=result.wheel;
        s[i]=result.exposure;
        p[i]=result.pressure;
    }
    return py::make_tuple(link,tire,seen,penalty);
}

PYBIND11_MODULE(_corridor_sweep, m) {
    m.def("sweep",&run,py::arg("paths").noconvert(),py::arg("layout").noconvert(),
          py::arg("distance").noconvert(),py::arg("support").noconvert(),
          py::arg("edge").noconvert());
}
