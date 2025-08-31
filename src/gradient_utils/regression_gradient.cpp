#include "optimization/gradient_utils/regression_gradient.hpp"
#include "optimization/utils/matrix_utils.hpp"

using namespace optimization::utils;

namespace optimization {
namespace gradient_utils {


std::vector<std::vector<double>> regression_gradient_matrix(const std::function<double(const std::vector<double>&)>& f, 
                                                      const std::vector<double>& x, 
                                                      size_t m, 
                                                      const double delta) {
    double fx = f(x);
    size_t n = x.size();

    // Generate random perturbation matrix: n x m
    std::vector<std::vector<double>> rand_matrix = randn(n, m);

    // Normalize each column and scale by delta
    for (size_t j = 0; j < m; ++j) {
        double col_norm = 0.0; // euclidean (sqrt(x1^2 + x2^2 ...))
        for (size_t i = 0; i < n; ++i) {
            col_norm += rand_matrix[i][j] * rand_matrix[i][j];
        }
        col_norm = std::sqrt(col_norm);

        // divide by the norm + multiply by delta
        for (size_t i = 0; i < n; ++i) {
            rand_matrix[i][j] = delta * rand_matrix[i][j] / col_norm;
        }
    }

    // Initialize gradient matrix: n x m
    std::vector<std::vector<double>> gradient_matrix(n, std::vector<double>(m));

    // For each parameter i, compute m gradient estimates
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < m; ++j) {
            // Perturb only parameter i by rand_matrix[i][j]
            std::vector<double> perturbed_x = x;
            perturbed_x[i] += rand_matrix[i][j];
            
            // Compute finite difference gradient
            double fx_perturbed = f(perturbed_x);
            gradient_matrix[i][j] = (fx_perturbed - fx) / rand_matrix[i][j]; // (f(x + h) - f(x))/h
        }
    }
    
    // matrix of gradients
    return gradient_matrix;
}

std::vector<double> regression_gradient_vector(const std::function<double(const std::vector<double>&)>& f, 
                                               const std::vector<double>& x, 
                                               size_t m, 
                                               const double delta) {
    size_t n = x.size();
    
    std::vector<std::vector<double>> gradient_matrix = regression_gradient_matrix(f, x, m, delta);

    std::vector<double> gradient_vector(n);

    for (size_t i = 0; i < n; ++i) {
        double avg = 0.0;
        for (size_t j = 0; j < m; ++j) {
            avg += gradient_matrix[i][j];
        }
        avg /= static_cast<double>(m);  // Fixed: divide by m, not n
        gradient_vector[i] = avg;
    }

    return gradient_vector;
}

std::vector<double> regression_gradient(const std::function<double(const std::vector<double>&)>& f, 
                                        const std::vector<double>& x,
                                        size_t m,
                                        const double delta) {
    double fx = f(x);
    size_t n = x.size();
    
    std::vector<double> gradient_vector(n);
    std::vector<double> perturbed_x = x; // working copy

    // Normalize each column and scale by delta
    for (size_t j = 0; j < m; ++j) {
        std::vector<double> rand_vec = randn(n);

        double col_norm = 0.0;
        for (size_t i = 0; i < n; ++i) {
            col_norm += rand_vec[i] * rand_vec[i];
        }
        col_norm = std::sqrt(col_norm);

        for (size_t i = 0; i < n; ++i) {
            rand_vec[i] = delta * rand_vec[i] / col_norm;
        }

        // get the gradient estimates for this set of pertubations
        for (size_t i = 0; i < n; ++i) {
            perturbed_x[i] += rand_vec[i];
            gradient_vector[i] += (f(perturbed_x) - fx) / rand_vec[i];
            perturbed_x[i] = x[i];
        }
    }

    for (size_t i = 0; i < n; ++i) {
        gradient_vector[i] /= static_cast<double>(m);
    }

    return gradient_vector;

}

} // gradient_utils
} // optimization