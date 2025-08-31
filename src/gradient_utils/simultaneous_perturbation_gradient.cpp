#include "optimization/gradient_utils/simultaneous_perturbation_gradient.hpp"
#include "optimization/utils/matrix_utils.hpp"

using namespace optimization::utils;

namespace optimization {
namespace gradient_utils {

std::vector<double> simultaneous_perturbation_gradient(const std::function<double(const std::vector<double>&)>& f,
                                                    const std::vector<double>& x,
                                                    size_t m,
                                                    const double delta,
                                                    SPGAMethod method) {

    // Handle Auto method by defaulting to LinearSolve
    if (method == SPGAMethod::Auto) {
        method = SPGAMethod::LinearSolve;
    }

    size_t n = x.size();
    std::vector<double> nabla(n, 0.0);
    std::vector<std::vector<double>> M(n, std::vector<double>(n, 0.0)); // n x n matrix

    for (size_t i = 0; i < m; ++i) {
        std::vector<double> z = randn(n);

        std::vector<double> x_plus_delta_z = x;
        std::vector<double> x_minus_delta_z = x;

        for (size_t j = 0; j < n; ++j) {
            double delta_z = delta * z[j];
            x_plus_delta_z[j] += delta_z;
            x_minus_delta_z[j] -= delta_z;
        }

        double fx_plus = f(x_plus_delta_z);
        double fx_minus = f(x_minus_delta_z);

        double directional_derivative = (fx_plus - fx_minus) / (2.0 * delta);
        
        for (size_t j = 0; j < n; ++j) {
            nabla[j] += directional_derivative * z[j];
            if (method == SPGAMethod::LinearSolve) {
                for (size_t k = 0; k < n; ++k) {
                    M[j][k] += z[j] * z[k];
                }
            }
        }
    }

    // only recovers g if sampled directions are perfectly isotropic
    // distorted gradient unless m is very large
    if (method == SPGAMethod::Average) {
         // simple averaging
         for (size_t j = 0; j < n; ++j) {
            nabla[j] /= static_cast<double>(m);
        }
        return nabla;
    }
    
    // linearSolve method (default)
    // divides out anisotropy in sampled directions by inverting Z'Z
    // finds gradient for the projections that were actually measured
    double trace = 0.0; // ridge regularity added for stability (make sym pos def)
    for (size_t i = 0; i < n; ++i) {
        trace += M[i][i];
    }
    double lambda = 1e-12 * (trace > 0 ? static_cast<double>(trace) / static_cast<double>(n) : 1.0);
    for (size_t i = 0; i < n; ++i) {
        M[i][i] += lambda;
    }
    return solve_cholesky(M, nabla); // M is symmetric positive definite
}

} // gradient_utils
} // optimization