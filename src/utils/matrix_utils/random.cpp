#include "optimization/utils/matrix_utils.hpp"

namespace optimization {
namespace utils {

// random matrices
std::vector<double> randn(size_t n) {
    std::random_device rd;
    std::mt19937 gen(rd());
    std::normal_distribution<double> dist(0.0, 1.0);

    std::vector<double> vec(n);

    for (size_t i = 0; i < n; ++i) {
        vec[i] = dist(gen);
    }

    return vec;
}

std::vector<std::vector<double>> randn(size_t n, size_t m) {
    std::random_device rd;
    std::mt19937 gen(rd());
    std::normal_distribution<double> dist(0.0, 1.0); // mean=0.0, std=1.0

    std::vector<std::vector<double>> matrix(n, std::vector<double>(m)); // empty matrix of n vectors of m lengt

    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < m; ++ j) {
            matrix[i][j] = dist(gen); // get random number from bell curve
        }
    }

    return matrix;
}

} // utils
} // optimization
