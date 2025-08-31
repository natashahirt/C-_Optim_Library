#include <iostream>
#include <vector>
#include <functional>
#include <cmath>
#include "optimization/vec.hpp"
#include "optimization/gradient_utils/regression_gradient.hpp"

using namespace optimization::gradient_utils;

int main() {
    std::cout << "Testing Regression Gradient!" << std::endl;
    
    // Test function: f(x) = x₁² + x₂² (sum of squares)
    auto test_function = [](const std::vector<double>& x) -> double {
        double sum = 0.0;
        for (double val : x) {
            sum += val * val;
        }
        return sum;
    };
    
    // Test point: x = [1.0, 2.0]
    std::vector<double> x = {1.0, 2.0, 3.0};
    size_t m = 5;  // Number of samples
    double delta = 1e-6;  // Step size
    
    std::cout << "Function value at x = [" << x[0] << ", " << x[1] << "]: " 
              << test_function(x) << std::endl;
    
    // Compute gradient
    auto gradient_matrix = regression_gradient_matrix(test_function, x, m, delta);
    
    std::cout << "\nGradient matrix (" << gradient_matrix.size() 
              << " parameters × " << static_cast<double>(gradient_matrix[0].size()) << " samples):" << std::endl;
    // Print gradient matrix
    for (size_t i = 0; i < gradient_matrix.size(); ++i) {
        std::cout << "Parameter " << i << ": [";
        for (size_t j = 0; j < gradient_matrix[i].size(); ++j) {
            std::cout << gradient_matrix[i][j];
            if (j < gradient_matrix[i].size() - 1) std::cout << ", ";
        }
        std::cout << "]" << std::endl;
    }
    
    // Compute average gradient for each parameter
    std::cout << "\nAverage gradients:" << std::endl;
    for (size_t i = 0; i < gradient_matrix.size(); ++i) {
        double avg_gradient = 0.0;
        for (size_t j = 0; j < gradient_matrix[i].size(); ++j) {
            avg_gradient += gradient_matrix[i][j];
        }
        avg_gradient /= gradient_matrix[i].size();
        
        std::cout << "df/dx" << i << " = " << avg_gradient << std::endl;
        
        // Compare with analytical gradient
        double analytical_gradient = 2.0 * x[i];  // df/dx_i = 2x_i
        std::cout << "Analytical df/dx" << i << " = " << analytical_gradient << std::endl;
        std::cout << "Error: " << std::abs(avg_gradient - analytical_gradient) << std::endl;
    }
    
    return 0;
}
