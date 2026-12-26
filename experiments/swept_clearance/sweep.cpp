// Sample every nominal suspension capsule and tire at each supplied SE(2) pose.
// All inputs are in the parked body frame, in metres and radians.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;
namespace {
using Array = py::array_t<double, py::array::c_style>;
using Vec = std::array<double, 3>;

struct Box {
    double x, y, hx, hy, height;
};

inline double sq(double x) { return x * x; }

inline double point2(const Vec& v, const Box& b) {
    return sq(std::max(0., std::abs(v[0]) - b.hx))
         + sq(std::max(0., std::abs(v[1]) - b.hy))
         + sq(std::max(0., v[2] - b.height));
}

// Squared distance to an axis-aligned block is convex and piecewise quadratic
// along a segment. Bisect its monotone derivative. Endpoints may coincide.
// The lower face is at z=0 and both segment endpoints have nonnegative z.
double segment2(const Vec& p, const Vec& q, const Box& b, double best) {
    const double z = std::min(p[2], q[2]);
    if (z > b.height && sq(z - b.height) >= best) return best;
    auto separation = [](double a, double b, double half) {
        return std::max(0., std::max(std::min(a, b), -std::max(a, b)) - half);
    };
    if (sq(separation(p[0], q[0], b.hx)) + sq(separation(p[1], q[1], b.hy))
            + sq(std::max(0., z - b.height)) >= best) return best;
    const Vec d{q[0] - p[0], q[1] - p[1], q[2] - p[2]};
    auto slope = [&](const Vec& v) {
        return d[0] * (v[0] - std::clamp(v[0], -b.hx, b.hx))
             + d[1] * (v[1] - std::clamp(v[1], -b.hy, b.hy))
             + d[2] * std::max(0., v[2] - b.height);
    };
    if (slope(p) >= 0.) return std::min(best, point2(p, b));
    if (slope(q) <= 0.) return std::min(best, point2(q, b));
    auto at = [&](double t) {
        return Vec{p[0] + t*d[0], p[1] + t*d[1], p[2] + t*d[2]};
    };
    double lo = 0., hi = 1.;
    for (int i = 0; i < 26; ++i) {
        const double t = 0.5 * (lo + hi);
        if (slope(at(t)) < 0.) lo = t;
        else hi = t;
    }
    return std::min(best, point2(at(0.5 * (lo + hi)), b));
}

const double* checked(const Array& a, int cols, int rows) {
    if (a.ndim() != 2 || a.shape(1) != cols || a.shape(0) < 1 || a.shape(0) > rows ||
            reinterpret_cast<std::uintptr_t>(a.data()) % alignof(double))
        throw py::value_error("sweep dimensions or alignment");
    for (py::ssize_t i = 0; i < a.size(); ++i)
        if (!(std::abs(a.data()[i]) <= 10.))
            throw py::value_error("non-finite or unbounded input");
    return a.data();
}

Array sweep(const Array& poses, const Array& boxes, const Array& shafts,
            const Array& hubs, double radius, double length, double width) {
    if (poses.ndim() != 3 || poses.shape(2) != 3 || poses.shape(0) < 1 ||
            poses.shape(0) > 8192 || poses.shape(1) < 1 || poses.shape(1) > 1024 ||
            reinterpret_cast<std::uintptr_t>(poses.data()) % alignof(double) ||
            !(radius > 0 && radius <= 1 && length > 0 && length <= 1 &&
              width > 0 && width <= 1))
        throw py::value_error("route dimensions, alignment or radii");
    const auto* bounds = checked(boxes, 5, 32);
    const auto* links = checked(shafts, 6, 16);
    const auto* tires = checked(hubs, 2, 12);
    for (py::ssize_t i = 0; i < shafts.size(); i += 6)
        if (links[i+2] < 0 || links[i+5] < 0)
            throw py::value_error("suspension below grade");
    // Bounding discs contain all orientations of the rigid footprints.
    // A lower bound from a world separating axis can reject a whole set.
    double link_reach = 0., tire_reach = 0.;
    for (py::ssize_t i = 0; i < shafts.size(); i += 3)
        link_reach = std::max(link_reach, std::hypot(links[i], links[i+1]));
    for (py::ssize_t i = 0; i < hubs.size(); i += 2)
        tire_reach = std::max(tire_reach, std::hypot(std::abs(tires[i]) + length,
                                                    std::abs(tires[i+1]) + width));
    link_reach += 1.e-12;
    tire_reach += 1.e-12;
    std::array<Box, 32> obstacles;
    const int n = static_cast<int>(boxes.shape(0));
    for (int j = 0; j < n; ++j) {
        const auto* b = bounds + j*5;
        if (!(b[0] < b[2] && b[1] < b[3] && b[4] > 0.))
            throw py::value_error("invalid block bounds");
        obstacles[j] = {0.5*(b[0]+b[2]), 0.5*(b[1]+b[3]),
                        0.5*(b[2]-b[0]), 0.5*(b[3]-b[1]), b[4]};
    }
    // Per road and obstacle. Saturate far clearances at +0.50 m.
    const auto rows = poses.shape(0), steps = poses.shape(1);
    Array out({rows, boxes.shape(0), py::ssize_t{2}});
    const double* state = poses.data();
    for (py::ssize_t k = 0; k < rows; ++k) {
        double* row = out.mutable_data() + k*n*2;
        for (int j = 0; j < n; ++j) {
            row[2*j] = sq(0.5 + radius);
            row[2*j+1] = 0.5;
        }
        for (py::ssize_t t = 0; t < steps; ++t, state += 3) {
            if (!(std::abs(state[0]) <= 10 && std::abs(state[1]) <= 10 &&
                  std::abs(state[2]) <= 10))
                throw py::value_error("unbounded route state");
            const double c = std::cos(state[2]), s = std::sin(state[2]);
            const double ac = std::abs(c), as = std::abs(s);
            for (int j = 0; j < n; ++j) {
                const auto& b = obstacles[j];
                const double x = state[0] - b.x, y = state[1] - b.y;
                double& gap2 = row[2*j];
                auto transform = [=](const double* a) {
                    return Vec{x + c*a[0] - s*a[1], y + s*a[0] + c*a[1], a[2]};
                };
                const double bound = std::max(std::abs(x) - b.hx, std::abs(y) - b.hy);
                if (bound < link_reach || sq(bound - link_reach) < gap2) {
                    for (py::ssize_t i = 0; i < shafts.size() && gap2 > 0.; i += 6)
                        gap2 = segment2(transform(links+i), transform(links+i+3), b, gap2);
                }
                if (bound - tire_reach >= row[2*j+1]) continue;
                // Separating axes of each tire's rectangular footprint and
                // block. Positive results lower-bound separation in the plane.
                const double lx = b.hx + ac*length + as*width;
                const double ly = b.hy + as*length + ac*width;
                const double lu = length + ac*b.hx + as*b.hy;
                const double lv = width + as*b.hx + ac*b.hy;
                const double u = x*c + y*s, v = y*c - x*s;
                double& tire = row[2*j+1];
                for (py::ssize_t i = 0; i < hubs.size(); i += 2) {
                    const double a = tires[i], h = tires[i+1];
                    const double forward = std::abs(u + a) - lu;
                    const double lateral = std::abs(v + h) - lv;
                    if (forward >= tire || lateral >= tire) continue;
                    tire = std::min(tire, std::max({
                        forward, lateral,
                        std::abs(x + c*a - s*h) - lx,
                        std::abs(y + s*a + c*h) - ly
                    }));
                }
            }
        }
        for (int j = 0; j < n; ++j) row[2*j] = std::sqrt(row[2*j]) - radius;
    }
    return out;
}
}  // namespace

PYBIND11_MODULE(_swept_clearance, m) {
    m.def("sweep", &sweep, py::arg("poses").noconvert(), py::arg("boxes").noconvert(),
          py::arg("shafts").noconvert(), py::arg("hubs").noconvert(),
          py::arg("radius"), py::arg("half_length"), py::arg("half_width"));
}
