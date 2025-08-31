#include <gtest/gtest.h>
#include "optimization/gradient_utils/simultaneous_perturbation_gradient.hpp"
#include "optimization/test_functions/test_functions.hpp"
#include <functional>
#include <cmath>

using namespace optimization::gradient_utils;
using namespace optimization::test_functions;

namespace {
constexpr double kTol = 1e-2;  // Relaxed tolerance for simultaneous perturbation
constexpr double kTolRelaxed = 1e-1;  // Very relaxed tolerance
}

TEST(SimultaneousPerturbationGradient, SumOfSquaresThreeVariables) {
    std::vector<double> x = {1.0, 2.0, 3.0};
    size_t m = 50;  // More samples for better accuracy
    double delta = 1e-6;
    
    auto gradient = simultaneous_perturbation_gradient(sum_of_squares, x, m, delta);
    
    // Check dimensions
    EXPECT_EQ(gradient.size(), 3);
    
    // Check against analytical values: df/dx_i = 2x_i
    std::vector<double> expected = {2.0, 4.0, 6.0};
    for (size_t i = 0; i < gradient.size(); ++i) {
        EXPECT_NEAR(gradient[i], expected[i], kTolRelaxed);
    }
}

TEST(SimultaneousPerturbationGradient, LinearFunction) {
    // f(x) = 2x₁ + 3x₂ + 4x₃ + 5
    auto linear_function = [](const std::vector<double>& x) -> double {
        return 2.0 * x[0] + 3.0 * x[1] + 4.0 * x[2] + 5.0;
    };
    
    std::vector<double> x = {1.0, 2.0, 3.0};
    size_t m = 50;
    double delta = 1e-6;
    
    auto gradient = simultaneous_perturbation_gradient(linear_function, x, m, delta);
    
    // Expected gradients: [2, 3, 4]
    std::vector<double> expected = {2.0, 3.0, 4.0};
    for (size_t i = 0; i < gradient.size(); ++i) {
        EXPECT_NEAR(gradient[i], expected[i], kTol);
    }
}

TEST(SimultaneousPerturbationGradient, SingleVariable) {
    // f(x) = x²
    auto quadratic = [](const std::vector<double>& x) -> double {
        return x[0] * x[0];
    };
    
    std::vector<double> x = {3.0};
    size_t m = 30;
    double delta = 1e-6;
    
    auto gradient = simultaneous_perturbation_gradient(quadratic, x, m, delta);
    
    EXPECT_EQ(gradient.size(), 1);
    // Analytical gradient: df/dx = 2x = 6
    EXPECT_NEAR(gradient[0], 6.0, kTolRelaxed);
}

TEST(SimultaneousPerturbationGradient, ConstantFunction) {
    // f(x) = 5 (constant function)
    auto constant_function = [](const std::vector<double>& /* x */) -> double {
        return 5.0;
    };
    
    std::vector<double> x = {1.0, 2.0, 3.0};
    size_t m = 10;
    double delta = 1e-6;
    
    auto gradient = simultaneous_perturbation_gradient(constant_function, x, m, delta);
    
    // All gradients should be close to zero
    for (size_t i = 0; i < gradient.size(); ++i) {
        EXPECT_NEAR(gradient[i], 0.0, kTolRelaxed);
    }
}

TEST(SimultaneousPerturbationGradient, DifferentSampleCounts) {
    std::vector<double> x = {1.0, 1.0};
    double delta = 1e-6;
    
    // Test with different numbers of samples
    for (size_t m : {10, 20, 50, 100}) {
        auto gradient = simultaneous_perturbation_gradient(sum_of_squares, x, m, delta);
        
        EXPECT_EQ(gradient.size(), 2);
        
        // All gradients should be reasonable (not NaN or infinite)
        for (size_t i = 0; i < 2; ++i) {
            EXPECT_TRUE(std::isfinite(gradient[i]));
            // Should be roughly 2.0 for sum of squares at x=[1,1]
            EXPECT_NEAR(gradient[i], 2.0, kTolRelaxed);
        }
    }
}

TEST(SimultaneousPerturbationGradient, DifferentDeltaValues) {
    std::vector<double> x = {1.0, 2.0};
    size_t m = 50;
    
    // Test with different delta values
    for (double delta : {1e-8, 1e-6, 1e-4}) {
        auto gradient = simultaneous_perturbation_gradient(sum_of_squares, x, m, delta);
        
        for (size_t i = 0; i < gradient.size(); ++i) {
            EXPECT_TRUE(std::isfinite(gradient[i]));
            double analytical_gradient = 2.0 * x[i];
            EXPECT_NEAR(gradient[i], analytical_gradient, kTolRelaxed);
        }
    }
}

TEST(SimultaneousPerturbationGradient, HighDimensional) {
    // Test with higher dimensions
    std::vector<double> x(5, 1.0); // 5-dimensional vector with all 1's
    size_t m = 100;  // More samples for higher dimensions
    double delta = 1e-6;
    
    auto gradient = simultaneous_perturbation_gradient(sum_of_squares, x, m, delta);
    
    EXPECT_EQ(gradient.size(), 5);
    
    // All gradients should be 2.0 (df/dx_i = 2x_i = 2*1 = 2)
    for (size_t i = 0; i < gradient.size(); ++i) {
        EXPECT_NEAR(gradient[i], 2.0, kTolRelaxed);
    }
}

TEST(SimultaneousPerturbationGradient, BoothFunction) {
    std::vector<double> x = {1.0, 2.0};
    size_t m = 100;  // More samples for complex function
    double delta = 1e-6;
    
    auto gradient = simultaneous_perturbation_gradient(booth, x, m, delta);
    
    EXPECT_EQ(gradient.size(), 2);
    
    // Check that gradients are finite and reasonable
    for (size_t i = 0; i < gradient.size(); ++i) {
        EXPECT_TRUE(std::isfinite(gradient[i]));
        // Should be negative for this point (function decreases in both directions)
        EXPECT_LT(gradient[i], 10.0);  // Reasonable upper bound
        EXPECT_GT(gradient[i], -20.0); // Reasonable lower bound
    }
}
