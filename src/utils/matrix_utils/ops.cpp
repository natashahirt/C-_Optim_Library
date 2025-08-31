#include "optimization/utils/matrix_utils.hpp"

namespace optimization {
namespace utils {

// Standard matrix operations from Eigen implemented for std::vector

// Matrix transpose
std::vector<std::vector<double>> transpose(const std::vector<std::vector<double>>& A) {
    Eigen::MatrixXd eigen_A = to_eigen(A);
    Eigen::MatrixXd result = eigen_A.transpose();
    return from_eigen(result);
}

// Matrix inverse
std::vector<std::vector<double>> inverse(const std::vector<std::vector<double>>& A) {
    Eigen::MatrixXd eigen_A = to_eigen(A);
    if (eigen_A.rows() != eigen_A.cols()) {
        throw std::invalid_argument("Matrix must be square for inverse operation");
    }
    Eigen::MatrixXd result = eigen_A.inverse();
    return from_eigen(result);
}

// Matrix multiply
std::vector<std::vector<double>> multiply(const std::vector<std::vector<double>>& A, 
                                          const std::vector<std::vector<double>>& B) {
    Eigen::MatrixXd eigen_A = to_eigen(A);
    Eigen::MatrixXd eigen_B = to_eigen(B);
    Eigen::MatrixXd result = eigen_A * eigen_B;
    return from_eigen(result);
}

// Elementwise multiplication (Hadamard product)
std::vector<std::vector<double>> multiply_elementwise(const std::vector<std::vector<double>>& A,
                                                      const std::vector<std::vector<double>>& B) {
    Eigen::MatrixXd eigen_A = to_eigen(A);
    Eigen::MatrixXd eigen_B = to_eigen(B);
    Eigen::MatrixXd result = eigen_A.cwiseProduct(eigen_B);
    return from_eigen(result);
}

// Scalar multiplication
std::vector<std::vector<double>> multiply(const std::vector<std::vector<double>>& A, double s) {
    Eigen::MatrixXd eigen_A = to_eigen(A);
    Eigen::MatrixXd result = s * eigen_A;
    return from_eigen(result);
}

// Linear system solving methods

// Direct solve for small matrices (rows and cols < 50 elements)
Eigen::VectorXd solve_direct(const Eigen::MatrixXd& A, const Eigen::VectorXd& b) {
    return A.colPivHouseholderQr().solve(b);
}

std::vector<double> solve_direct(const std::vector<std::vector<double>>& A, 
                                 const std::vector<double>& b) {
    Eigen::MatrixXd eigen_A = to_eigen(A);
    Eigen::VectorXd eigen_b = to_eigen(b);
    Eigen::VectorXd result = solve_direct(eigen_A, eigen_b);
    return from_eigen(result);
}

// LU decomposition for square matrices
Eigen::VectorXd solve_lu(const Eigen::MatrixXd& A, const Eigen::VectorXd& b) {
    return A.lu().solve(b);
}

std::vector<double> solve_lu(const std::vector<std::vector<double>>& A, 
                             const std::vector<double>& b) {
    Eigen::MatrixXd eigen_A = to_eigen(A);
    Eigen::VectorXd eigen_b = to_eigen(b);
    Eigen::VectorXd result = solve_lu(eigen_A, eigen_b);
    return from_eigen(result);
}

// Cholesky for symmetric positive definite matrices
Eigen::VectorXd solve_cholesky(const Eigen::MatrixXd& A, const Eigen::VectorXd& b) {
    return A.llt().solve(b);
}

std::vector<double> solve_cholesky(const std::vector<std::vector<double>>& A, 
                                   const std::vector<double>& b) {
    Eigen::MatrixXd eigen_A = to_eigen(A);
    Eigen::VectorXd eigen_b = to_eigen(b);
    Eigen::VectorXd result = solve_cholesky(eigen_A, eigen_b);
    return from_eigen(result);
}

// SVD for all other matrices (robust, slow)
Eigen::VectorXd solve_svd(const Eigen::MatrixXd& A, const Eigen::VectorXd& b) {
    return A.jacobiSvd(Eigen::ComputeThinU | Eigen::ComputeThinV).solve(b);
}

std::vector<double> solve_svd(const std::vector<std::vector<double>>& A, 
                              const std::vector<double>& b) {
    Eigen::MatrixXd eigen_A = to_eigen(A);
    Eigen::VectorXd eigen_b = to_eigen(b);
    Eigen::VectorXd result = solve_svd(eigen_A, eigen_b);
    return from_eigen(result);
}

// Smart wrapper for eigen matrices with automatic method selection
Eigen::VectorXd solve(const Eigen::MatrixXd& A, const Eigen::VectorXd& b,
                      MatrixSolveMethod method = MatrixSolveMethod::Auto) {
    switch(method) {
        case MatrixSolveMethod::Direct:
            return solve_direct(A, b);
        case MatrixSolveMethod::LUDecomposition:
            return solve_lu(A, b);
        case MatrixSolveMethod::Cholesky:
            return solve_cholesky(A, b);
        case MatrixSolveMethod::SVD:
            return solve_svd(A, b);
        default:
            // Auto-selection logic
            if (A.rows() <= 50 && A.cols() <= 50) {
                return solve_direct(A, b);
            } else if (A.rows() == A.cols()) {
                // Check if symmetric positive definite
                if (A.isApprox(A.transpose()) && A.ldlt().info() == Eigen::Success) {
                    return solve_cholesky(A, b);
                } else {
                    return solve_lu(A, b);
                }
            } else {
                return solve_svd(A, b);
            }
    }
}

std::vector<double> solve(const std::vector<std::vector<double>>& A, 
                          const std::vector<double>& b) {
    Eigen::MatrixXd eigen_A = to_eigen(A);
    Eigen::VectorXd eigen_b = to_eigen(b);
    Eigen::VectorXd result = solve(eigen_A, eigen_b);
    return from_eigen(result);
}

// Multiple right hand sides
Eigen::MatrixXd solve(const Eigen::MatrixXd& A, const Eigen::MatrixXd& B) {
    return A.colPivHouseholderQr().solve(B);
}

std::vector<std::vector<double>> solve(const std::vector<std::vector<double>>& A,
                                       const std::vector<std::vector<double>>& B) {
    Eigen::MatrixXd eigen_A = to_eigen(A);
    Eigen::MatrixXd eigen_B = to_eigen(B);
    Eigen::MatrixXd result = solve(eigen_A, eigen_B);
    return from_eigen(result);
}

} // utils
} // optimization