#include <gtest/gtest.h>
#include "optimization/gradient_utils/regression_gradient.hpp"
#include "optimization/test_functions/test_functions.hpp"
#include <functional>
#include <cmath>

using namespace optimization::gradient_utils;
using namespace optimization::test_functions;

namespace {
constexpr double kTol = 1e-5;
constexpr double kTolRelaxed = 1e-4;
}

// ============================================================================
// TESTS FOR regression_gradient_matrix
// ============================================================================

TEST(RegressionGradientMatrix, SumOfSquaresThreeVariables) {
    std::vector<double> x = {1.0, 2.0, 3.0};
    size_t m = 5;
    double delta = 1e-6;
    
    auto gradient_matrix = regression_gradient_matrix(sum_of_squares, x, m, delta);
    
    // Check dimensions
    EXPECT_EQ(gradient_matrix.size(), 3);
    EXPECT_EQ(gradient_matrix[0].size(), m);
    EXPECT_EQ(gradient_matrix[1].size(), m);
    EXPECT_EQ(gradient_matrix[2].size(), m);
    
    // Compute average gradients and check against analytical values
    for (size_t i = 0; i < gradient_matrix.size(); ++i) {
        double avg_gradient = 0.0;
        for (size_t j = 0; j < gradient_matrix[i].size(); ++j) {
            avg_gradient += gradient_matrix[i][j];
        }
        avg_gradient /= static_cast<double>(m);
        
        // Analytical gradient: df/dx_i = 2x_i
        double analytical_gradient = 2.0 * x[i];
        EXPECT_NEAR(avg_gradient, analytical_gradient, kTolRelaxed);
    }
}

TEST(RegressionGradientMatrix, LinearFunction) {
    // f(x) = 2x₁ + 3x₂ + 4x₃ + 5
    auto linear_function = [](const std::vector<double>& x) -> double {
        return 2.0 * x[0] + 3.0 * x[1] + 4.0 * x[2] + 5.0;
    };
    
    std::vector<double> x = {1.0, 2.0, 3.0};
    size_t m = 10;
    double delta = 1e-6;
    
    auto gradient_matrix = regression_gradient_matrix(linear_function, x, m, delta);
    
    // Expected gradients: [2, 3, 4]
    std::vector<double> expected_gradients = {2.0, 3.0, 4.0};
    
    for (size_t i = 0; i < gradient_matrix.size(); ++i) {
        double avg_gradient = 0.0;
        for (size_t j = 0; j < gradient_matrix[i].size(); ++j) {
            avg_gradient += gradient_matrix[i][j];
        }
        avg_gradient /= static_cast<double>(m);
        
        EXPECT_NEAR(avg_gradient, expected_gradients[i], kTol);
    }
}

TEST(RegressionGradientMatrix, GradientVariance) {
    // Test that multiple samples give different gradient estimates
    std::vector<double> x = {1.0, 2.0};
    size_t m = 20;
    double delta = 1e-6;
    
    auto gradient_matrix = regression_gradient_matrix(sum_of_squares, x, m, delta);
    
    // Check that we have some variance in the gradient estimates
    for (size_t i = 0; i < gradient_matrix.size(); ++i) {
        double first_value = gradient_matrix[i][0];
        bool has_variance = false;
        
        for (size_t j = 1; j < m; ++j) {
            if (std::abs(gradient_matrix[i][j] - first_value) > 1e-10) {
                has_variance = true;
                break;
            }
        }
        
        // Should have some variance due to random perturbations
        EXPECT_TRUE(has_variance);
    }
}

// ============================================================================
// TESTS FOR regression_gradient_vector
// ============================================================================

TEST(RegressionGradientVector, SumOfSquaresThreeVariables) {
    std::vector<double> x = {1.0, 2.0, 3.0};
    size_t m = 5;
    double delta = 1e-6;
    
    auto gradient_vector = regression_gradient_vector(sum_of_squares, x, m, delta);
    
    // Check dimensions
    EXPECT_EQ(gradient_vector.size(), 3);
    
    // Check against analytical values
    for (size_t i = 0; i < gradient_vector.size(); ++i) {
        // Analytical gradient: df/dx_i = 2x_i
        double analytical_gradient = 2.0 * x[i];
        EXPECT_NEAR(gradient_vector[i], analytical_gradient, kTolRelaxed);
    }
}

TEST(RegressionGradientVector, LinearFunction) {
    // f(x) = 2x₁ + 3x₂ + 4x₃ + 5
    auto linear_function = [](const std::vector<double>& x) -> double {
        return 2.0 * x[0] + 3.0 * x[1] + 4.0 * x[2] + 5.0;
    };
    
    std::vector<double> x = {1.0, 2.0, 3.0};
    size_t m = 10;
    double delta = 1e-6;
    
    auto gradient_vector = regression_gradient_vector(linear_function, x, m, delta);
    
    // Expected gradients: [2, 3, 4]
    std::vector<double> expected_gradients = {2.0, 3.0, 4.0};
    
    for (size_t i = 0; i < gradient_vector.size(); ++i) {
        EXPECT_NEAR(gradient_vector[i], expected_gradients[i], kTol);
    }
}

TEST(RegressionGradientVector, SingleVariable) {
    // f(x) = x²
    auto quadratic = [](const std::vector<double>& x) -> double {
        return x[0] * x[0];
    };
    
    std::vector<double> x = {3.0};
    size_t m = 5;
    double delta = 1e-6;
    
    auto gradient_vector = regression_gradient_vector(quadratic, x, m, delta);
    
    EXPECT_EQ(gradient_vector.size(), 1);
    
    // Analytical gradient: df/dx = 2x = 6
    EXPECT_NEAR(gradient_vector[0], 6.0, kTolRelaxed);
}

TEST(RegressionGradientVector, ConstantFunction) {
    // f(x) = 5 (constant function)
    auto constant_function = [](const std::vector<double>& /* x */) -> double {
        return 5.0;
    };
    
    std::vector<double> x = {1.0, 2.0, 3.0};
    size_t m = 5;
    double delta = 1e-6;
    
    auto gradient_vector = regression_gradient_vector(constant_function, x, m, delta);
    
    // All gradients should be close to zero
    for (size_t i = 0; i < gradient_vector.size(); ++i) {
        EXPECT_NEAR(gradient_vector[i], 0.0, kTolRelaxed);
    }
}

TEST(RegressionGradientVector, DifferentSampleCounts) {
    std::vector<double> x = {1.0, 1.0};
    double delta = 1e-6;
    
    // Test with different numbers of samples
    for (size_t m : {1, 3, 10, 50}) {
        auto gradient_vector = regression_gradient_vector(sum_of_squares, x, m, delta);
        
        EXPECT_EQ(gradient_vector.size(), 2);
        
        // All gradients should be close to analytical values
        for (size_t i = 0; i < 2; ++i) {
            double analytical_gradient = 2.0 * x[i];
            EXPECT_NEAR(gradient_vector[i], analytical_gradient, kTolRelaxed);
        }
    }
}

TEST(RegressionGradientVector, DifferentDeltaValues) {
    std::vector<double> x = {1.0, 2.0};
    size_t m = 10;
    
    // Test with different delta values
    for (double delta : {1e-8, 1e-6, 1e-4}) {
        auto gradient_vector = regression_gradient_vector(sum_of_squares, x, m, delta);
        
        for (size_t i = 0; i < gradient_vector.size(); ++i) {
            double analytical_gradient = 2.0 * x[i];
            EXPECT_NEAR(gradient_vector[i], analytical_gradient, kTolRelaxed);
        }
    }
}

// ============================================================================
// TESTS FOR regression_gradient (optimized version)
// ============================================================================

TEST(RegressionGradient, SumOfSquaresThreeVariables) {
    std::vector<double> x = {1.0, 2.0, 3.0};
    size_t m = 5;
    double delta = 1e-6;
    
    auto gradient_vector = regression_gradient(sum_of_squares, x, m, delta);
    
    // Check dimensions
    EXPECT_EQ(gradient_vector.size(), 3);
    
    // Check against analytical values
    for (size_t i = 0; i < gradient_vector.size(); ++i) {
        // Analytical gradient: df/dx_i = 2x_i
        double analytical_gradient = 2.0 * x[i];
        EXPECT_NEAR(gradient_vector[i], analytical_gradient, kTolRelaxed);
    }
}

TEST(RegressionGradient, LinearFunction) {
    // f(x) = 2x₁ + 3x₂ + 4x₃ + 5
    auto linear_function = [](const std::vector<double>& x) -> double {
        return 2.0 * x[0] + 3.0 * x[1] + 4.0 * x[2] + 5.0;
    };
    
    std::vector<double> x = {1.0, 2.0, 3.0};
    size_t m = 10;
    double delta = 1e-6;
    
    auto gradient_vector = regression_gradient(linear_function, x, m, delta);
    
    // Expected gradients: [2, 3, 4]
    std::vector<double> expected_gradients = {2.0, 3.0, 4.0};
    
    for (size_t i = 0; i < gradient_vector.size(); ++i) {
        EXPECT_NEAR(gradient_vector[i], expected_gradients[i], kTol);
    }
}

TEST(RegressionGradient, SingleVariable) {
    // f(x) = x²
    auto quadratic = [](const std::vector<double>& x) -> double {
        return x[0] * x[0];
    };
    
    std::vector<double> x = {3.0};
    size_t m = 5;
    double delta = 1e-6;
    
    auto gradient_vector = regression_gradient(quadratic, x, m, delta);
    
    EXPECT_EQ(gradient_vector.size(), 1);
    
    // Analytical gradient: df/dx = 2x = 6
    EXPECT_NEAR(gradient_vector[0], 6.0, kTolRelaxed);
}

TEST(RegressionGradient, ConstantFunction) {
    // f(x) = 5 (constant function)
    auto constant_function = [](const std::vector<double>& /* x */) -> double {
        return 5.0;
    };
    
    std::vector<double> x = {1.0, 2.0, 3.0};
    size_t m = 5;
    double delta = 1e-6;
    
    auto gradient_vector = regression_gradient(constant_function, x, m, delta);
    
    // All gradients should be close to zero
    for (size_t i = 0; i < gradient_vector.size(); ++i) {
        EXPECT_NEAR(gradient_vector[i], 0.0, kTolRelaxed);
    }
}

TEST(RegressionGradient, DifferentSampleCounts) {
    std::vector<double> x = {1.0, 1.0};
    double delta = 1e-6;
    
    // Test with different numbers of samples
    for (size_t m : {1, 3, 10, 50}) {
        auto gradient_vector = regression_gradient(sum_of_squares, x, m, delta);
        
        EXPECT_EQ(gradient_vector.size(), 2);
        
        // All gradients should be close to analytical values
        for (size_t i = 0; i < 2; ++i) {
            double analytical_gradient = 2.0 * x[i];
            EXPECT_NEAR(gradient_vector[i], analytical_gradient, kTolRelaxed);
        }
    }
}

TEST(RegressionGradient, DifferentDeltaValues) {
    std::vector<double> x = {1.0, 2.0};
    size_t m = 10;
    
    // Test with different delta values
    for (double delta : {1e-8, 1e-6, 1e-4}) {
        auto gradient_vector = regression_gradient(sum_of_squares, x, m, delta);
        
        for (size_t i = 0; i < gradient_vector.size(); ++i) {
            double analytical_gradient = 2.0 * x[i];
            EXPECT_NEAR(gradient_vector[i], analytical_gradient, kTolRelaxed);
        }
    }
}

// ============================================================================
// CONSISTENCY TESTS - Verify all three functions give same results
// ============================================================================

TEST(RegressionGradientConsistency, AllFunctionsAgree) {
    std::vector<double> x = {1.0, 2.0, 3.0};
    size_t m = 10;
    double delta = 1e-6;
    
    // Get results from all three functions
    auto matrix_result = regression_gradient_matrix(sum_of_squares, x, m, delta);
    auto vector_result = regression_gradient_vector(sum_of_squares, x, m, delta);
    auto optimized_result = regression_gradient(sum_of_squares, x, m, delta);
    
    // Compute average from matrix to compare with vector results
    std::vector<double> matrix_average(matrix_result.size());
    for (size_t i = 0; i < matrix_result.size(); ++i) {
        double avg = 0.0;
        for (size_t j = 0; j < matrix_result[i].size(); ++j) {
            avg += matrix_result[i][j];
        }
        matrix_average[i] = avg / static_cast<double>(m);
    }
    
    // All three should give the same results
    EXPECT_EQ(vector_result.size(), optimized_result.size());
    EXPECT_EQ(matrix_average.size(), optimized_result.size());
    
    for (size_t i = 0; i < optimized_result.size(); ++i) {
        EXPECT_NEAR(vector_result[i], optimized_result[i], kTol);
        EXPECT_NEAR(matrix_average[i], optimized_result[i], kTol);
    }
}

TEST(RegressionGradientConsistency, LinearFunctionAgreement) {
    auto linear_function = [](const std::vector<double>& x) -> double {
        return 2.0 * x[0] + 3.0 * x[1] + 4.0 * x[2] + 5.0;
    };
    
    std::vector<double> x = {1.0, 2.0, 3.0};
    size_t m = 15;
    double delta = 1e-6;
    
    auto vector_result = regression_gradient_vector(linear_function, x, m, delta);
    auto optimized_result = regression_gradient(linear_function, x, m, delta);
    
    // Both should give the same results
    for (size_t i = 0; i < optimized_result.size(); ++i) {
        EXPECT_NEAR(vector_result[i], optimized_result[i], kTol);
    }
}
