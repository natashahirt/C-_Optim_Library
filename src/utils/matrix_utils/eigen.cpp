#include "optimization/utils/matrix_utils.hpp"

namespace optimization {
namespace utils {

// Convert std::vector<double> to Eigen vector
Eigen::VectorXd to_eigen(const std::vector<double>& vec) {
    if (vec.empty()) return Eigen::VectorXd();
    return Eigen::Map<const Eigen::VectorXd>(vec.data(), vec.size());
}

// Convert Eigen vector back to std::vector<double>
std::vector<double> from_eigen(const Eigen::VectorXd& eigen_vec) {
    size_t n = eigen_vec.size();
    std::vector<double> vec(n);
    // Use Eigen::Map for more efficient conversion
    Eigen::Map<Eigen::VectorXd> map_vec(vec.data(), n);
    map_vec = eigen_vec;
    return vec;
}

// Convert std::vector<std::vector<double>> to Eigen matrix
Eigen::MatrixXd to_eigen(const std::vector<std::vector<double>>& vec_matrix) {
    if (vec_matrix.empty()) return Eigen::MatrixXd();

    size_t n = vec_matrix.size();
    size_t m = vec_matrix[0].size();

    // Check for consistent column sizes
    for (size_t i = 1; i < n; ++i) {
        if (vec_matrix[i].size() != m) {
            throw std::invalid_argument("Inconsistent matrix dimensions");
        }
    }

    Eigen::MatrixXd eigen_matrix(n, m);

    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < m; ++j) {
            eigen_matrix(i, j) = vec_matrix[i][j];
        }
    }

    return eigen_matrix;
}

// Convert Eigen matrix back to std::vector<std::vector<double>>
std::vector<std::vector<double>> from_eigen(const Eigen::MatrixXd& eigen_matrix) {
    size_t n = eigen_matrix.rows();
    size_t m = eigen_matrix.cols();

    std::vector<std::vector<double>> vec_matrix(n, std::vector<double>(m));
    
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < m; ++j) {
            vec_matrix[i][j] = eigen_matrix(i, j);
        }
    }

    return vec_matrix;
}

} // utils
} // optimization