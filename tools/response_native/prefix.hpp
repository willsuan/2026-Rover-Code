#pragma once

#include "matrix.hpp"
#include <cstdint>
#include <cstring>

namespace camera_response {
inline constexpr int Basis = 14;
inline constexpr int Width = 48;
inline constexpr int Gates = 3 * Width;
inline constexpr int Past = 20;
inline constexpr int MaxSteps = 30;
inline constexpr int MaxPlans = 256;

// Every node has one incoming state and two views (original, mirror). Only
// bitwise equal basis vectors with exactly the same parent may share work.
// There is no state cache across time, histories or separate predictor calls.
struct Prefix {
  int count;
  int steps;
  int rows = 0;
  std::vector<int> offset;
  std::vector<int> parent;
  std::vector<int> lookup;
  std::vector<int> representative;

  Prefix(const Buffer &input, int n, int t, bool share) : count(n), steps(t) {
    require(n > 0 && n <= MaxPlans && t > 0 && t <= MaxSteps, "plan size");
    require(input.size() == static_cast<std::size_t>(n * t * Basis), "basis size");
    finite(input, 128.f);
    offset.reserve(t + 1);
    lookup.resize(t * n);
    representative.reserve(t * n);
    parent.reserve(t * n);
    for (int k = 0; k < t; ++k) {
      offset.push_back(rows);
      for (int i = 0; i < n; ++i) {
        int prev = k == 0 ? -1 : lookup[i * t + k - 1];
        int slot = i * t + k;
        int node = rows;
        if (share) {
          for (int j = offset.back(); j < rows; ++j) {
            if (parent[j] != prev) continue;
            if (std::memcmp(&input[slot * Basis], &input[representative[j] * Basis],
                            Basis * sizeof(float)) == 0) {
              node = j;
              break;
            }
          }
        }
        if (node == rows) {
          parent.push_back(prev);
          representative.push_back(slot);
          ++rows;
        }
        lookup[slot] = node;
      }
    }
    offset.push_back(rows);
  }
};
}  // namespace camera_response
