#include "optimization/gradient_utils/regression_gradient.hpp"

namespace optimization {
namespace gradient_utils {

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

std::vector<std::vector<double>> regression_gradient(std::function<double(std::vector<double>)> f, std::vector<double> x, size_t m, const double delta) {
    double fx = f(x); // evaluate f at x
    size_t n = x.size(); // not int because it'll get upset about typecasting

    // pertubation matrix: n x m
    std::vector<std::vector<double>> rand_matrix = randn(n, m);

    // normalize each row in the matrix and multiply by delta
    for (size_t i = 0; i < n; ++i) {
        double row_norm = 0.0;
        for (size_t j = 0; j < m; ++j) {
            row_norm += rand_matrix[i][j] * rand_matrix[i][j];
        }
        row_norm = std::sqrt(row_norm);

        for (size_t j = 0; j < m; ++j) {
            rand_matrix[i][j] = delta * rand_matrix[i][j] / row_norm;
        }
    }

    // get function at perturbed points
    std::vector<std::vector<double>> gradient_matrix(n, std::vector<double>(m));

    for (size_t i = 0; i < n; ++i) {
        std::vector<double> param_gradient(m);

        for (size_t j = 0; j < m; ++j) {
            std::vector<double> x_perturbed = x;
            x_perturbed[i] += rand_matrix[i][j];
            param_gradient[j] = (f(x_perturbed) - fx) / rand_matrix[i][j];
        }

        gradient_matrix[i] = param_gradient;
    }

    return gradient_matrix;

}


}
}