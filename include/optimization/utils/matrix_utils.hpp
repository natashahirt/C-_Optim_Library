#pragma once
#include <Eigen/Dense>
#include <stdexcept>
#include <vector>
#include <random>

namespace optimization {
namespace utils {

// Eigen utilities (utils/matrix_utils/eigen.cpp)
Eigen::MatrixXd to_eigen(const std::vector<std::vector<double>>& vec_matrix);
std::vector<std::vector<double>> from_eigen(const Eigen::MatrixXd& eigen_matrix);
Eigen::VectorXd to_eigen(const std::vector<double>& vec);
std::vector<double> from_eigen(const Eigen::VectorXd& eigen_vec);

// Matrix operations (utils/matrix_utils/ops.cpp)
std::vector<std::vector<double>> transpose(const std::vector<std::vector<double>>& A);
std::vector<std::vector<double>> inverse(const std::vector<std::vector<double>>& A);
std::vector<std::vector<double>> multiply(const std::vector<std::vector<double>>& A, 
                                          const std::vector<std::vector<double>>& B);
std::vector<std::vector<double>> multiply_elementwise(const std::vector<std::vector<double>>& A,
                                                      const std::vector<std::vector<double>>& B);
std::vector<std::vector<double>> multiply(const std::vector<std::vector<double>>& A, double s);

// Linear system solving
enum class MatrixSolveMethod { Auto = 0, Direct, LUDecomposition, Cholesky, SVD };

std::vector<double> solve(const std::vector<std::vector<double>>& A, 
                          const std::vector<double>& b);
std::vector<std::vector<double>> solve(const std::vector<std::vector<double>>& A,
                                       const std::vector<std::vector<double>>& B);
std::vector<double> solve_direct(const std::vector<std::vector<double>>& A, 
                                 const std::vector<double>& b);
std::vector<double> solve_lu(const std::vector<std::vector<double>>& A, 
                             const std::vector<double>& b);
std::vector<double> solve_cholesky(const std::vector<std::vector<double>>& A, 
                                   const std::vector<double>& b);
std::vector<double> solve_svd(const std::vector<std::vector<double>>& A, 
                              const std::vector<double>& b);

// Random matrices (utils/matrix_utils/random.cpp)
std::vector<double> randn(size_t n); // initialize random vector
std::vector<std::vector<double>> randn(size_t n, size_t m); // initialize random matrix

} // utils
} // optimization