#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace corridor {

constexpr int kWidth = 52;
constexpr int kHeight = 48;
constexpr int kMargin = 48;
constexpr int kPoints = 12;
constexpr int kRangeWidth = kWidth + 2 * kMargin;
constexpr int kRangeHeight = kHeight + 2 * kMargin;
constexpr double kResolution = 0.05;
constexpr double kLeftMin = -0.5 * kHeight * kResolution;
constexpr double kForwardMin = 0.5;

struct Footprint {
    std::array<double, kPoints> forward{};
    std::array<double, kPoints> left{};
};

struct Result {
    float link;
    float wheel;
    double exposure;
    float pressure;
};

// OpenCV's INTER_LINEAR coordinate table has 32 bins per cell.
// Convert to float before quantization, matching the reference remap.
// Values beyond the valid raster have zero support or zero clearance.
template <int Width, int Height>
inline float bilinear(const float* map, double u, double v) {
    if (!(u >= -1.0 && u <= Width && v >= -1.0 && v <= Height)) return 0.0f;
    int x = static_cast<int>(std::nearbyint(static_cast<float>(u) * 32.0f));
    int y = static_cast<int>(std::nearbyint(static_cast<float>(v) * 32.0f));
    const int col = (x + 32) / 32 - 1, row = (y + 32) / 32 - 1;
    const float du = static_cast<float>(x - 32 * col) / 32;
    const float dv = static_cast<float>(y - 32 * row) / 32;
    const float w0 = (1.0f - du) * (1.0f - dv), w1 = du * (1.0f - dv);
    const float w2 = (1.0f - du) * dv, w3 = du * dv;
    if (col >= 0 && col + 1 < Width && row >= 0 && row + 1 < Height) {
        const auto* p = map + row * Width + col;
        return p[0] * w0 + p[1] * w1 + p[Width] * w2 + p[Width+1] * w3;
    }
    const auto at = [map](int i, int j) {
        return i < 0 || j < 0 || i >= Height || j >= Width ? 0.0f : map[i * Width + j];
    };
    return at(row,col)*w0 + at(row,col+1)*w1 + at(row+1,col)*w2 + at(row+1,col+1)*w3;
}

inline float clearance(const float* range, double col, double row) {
    return bilinear<kRangeWidth,kRangeHeight>(range,col + kMargin,row + kMargin);
}

template <bool Edge>
inline Result sweep(const double* path, std::size_t stations, const Footprint& body,
                    const float* range, const float* support) {
    if (stations == 0 || stations > 1024) throw std::invalid_argument("station count");
    float link = std::numeric_limits<float>::infinity(), tire = link;
    std::size_t seen = 0, tested = 0;
    double pressure = 0.0;
    for (std::size_t j = 0; j < stations; ++j) {
        const double* p = path + 4*j;
        const double x0 = p[0], y0 = p[1], c = p[2], s = p[3];
        if (!(std::abs(x0) < 100.0 && std::abs(y0) < 100.0 &&
              std::abs(c*c + s*s - 1.0) <= 1e-8))
            throw std::invalid_argument("invalid path point");
        const double dc = c * 0.115 / kResolution, ds = s * 0.115 / kResolution;
        for (int k = 0; k < kPoints; ++k) {
            const double x = x0 + c*body.forward[k] - s*body.left[k];
            const double y = y0 + s*body.forward[k] + c*body.left[k];
            const double col = (x - kForwardMin)/kResolution - 0.5;
            const double row = (y - kLeftMin)/kResolution - 0.5;
            float d = clearance(range,col,row);
            if (k < 6) {
                link = std::min(link,d);
            } else {
                if constexpr (Edge) {
                    d = std::min({d,clearance(range,col-dc,row-ds),
                                    clearance(range,col+dc,row+ds)});
                }
                tire = std::min(tire,d);
            }
            if (x >= 0.82 && x <= 2.62) {
                ++tested;
                if (bilinear<kWidth,kHeight>(support,col,row) >= 0.22f) ++seen;
            }
            const float near = std::max(0.16f-d,0.0f)/0.16f;
            pressure += near*near;
        }
    }
    return {link,tire,static_cast<double>(seen)/std::max<std::size_t>(1,tested),
            static_cast<float>(pressure/(stations*kPoints))};
}

}  // namespace corridor
