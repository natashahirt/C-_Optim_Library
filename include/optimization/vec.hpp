#pragma once
#include <vector>
#include <numeric>

namespace optimization {

inline int sum(const std::vector<int>& v) {
    return std::accumulate(v.begin(), v.end(), 0);
}

inline int product(const std::vector<int>& v) {
    return std::accumulate(v.begin(), v.end(), 1, [](int prod, int val) { return prod * val ; } );
}

} // namespace optimization