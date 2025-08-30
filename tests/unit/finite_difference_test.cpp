#include <gtest/gtest.h>
#include "optimization/gradient_utils/finite_difference.hpp"
#include <functional>
#include <cmath>
#include <numbers>
#include <complex>

using namespace optimization::gradient_utils;

namespace {
constexpr double kTol = 1e-5;
constexpr double kTolRelaxed = 1e-6;

// Test functions with known derivatives
auto f_linear = [](double x) { return 2.0 * x + 3.0; };
auto f_quadratic = [](double x) { return x * x; };
auto f_cubic = [](double x) { return x * x * x; };
auto f_sine = [](double x) { return std::sin(x); };
auto f_cosine = [](double x) { return std::cos(x); };
auto f_exponential = [](double x) { return std::exp(x); };

auto f_linear_complex = [](std::complex<double> z) { return 2.0 * z + 3.0; };
auto f_quadratic_complex = [](std::complex<double> z) { return z * z; };
auto f_cubic_complex = [](std::complex<double> z) { return z * z * z; };
auto f_sine_complex = [](std::complex<double> z) { return std::sin(z); };
auto f_cosine_complex = [](std::complex<double> z) { return std::cos(z); };
auto f_exponential_complex = [](std::complex<double> z) { return std::exp(z); };

}

// ---------------------
// Forward Difference Tests
// ---------------------

TEST(FiniteDifference, ForwardLinearFunction) {
    // f(x) = 2x + 3, f'(x) = 2
    double x = 1.0;
    double h = 1e-6;
    double expected = 2.0;
    
    EXPECT_NEAR(diff_forward(f_linear, x, h), expected, kTol);
}

TEST(FiniteDifference, ForwardQuadraticFunction) {
    // f(x) = x², f'(x) = 2x
    double x = 2.0;
    double h = 1e-6;
    double expected = 4.0; // 2 * 2
    
    EXPECT_NEAR(diff(f_quadratic, x, h, FiniteDifferenceMethod::Forward), expected, kTol);
}

TEST(FiniteDifference, ForwardSineFunction) {
    // f(x) = sin(x), f'(x) = cos(x)
    double x = std::numbers::pi / 4.0; // π/4
    double h = 1e-6;
    double expected = std::cos(x);
    
    EXPECT_NEAR(diff(f_sine, x, h, FiniteDifferenceMethod::Forward), expected, kTol);
}

TEST(FiniteDifference, ForwardCubicFunction) {
    // f(x) = x³, f'(x) = 3x²
    double x = 3.0;
    double h = 1e-6;
    double expected = 27.0; // 3 * 3²

    EXPECT_NEAR(diff(f_cubic, x, h, FiniteDifferenceMethod::Forward), expected, kTol);
}

// ---------------------
// Central Difference Tests
// ---------------------

TEST(FiniteDifference, CentralLinearFunction) {
    // f(x) = 2x + 3, f'(x) = 2
    double x = 1.0;
    double h = 1e-6;
    double expected = 2.0;
    
    EXPECT_NEAR(diff(f_linear, x, h, FiniteDifferenceMethod::Central), expected, kTol);
}

TEST(FiniteDifference, CentralQuadraticFunction) {
    // f(x) = x², f'(x) = 2x
    double x = 2.0;
    double h = 1e-6;
    double expected = 4.0; // 2 * 2
    
    EXPECT_NEAR(diff(f_quadratic, x, h, FiniteDifferenceMethod::Central), expected, kTol);
}

TEST(FiniteDifference, CentralCubicFunction) {
    // f(x) = x³, f'(x) = 3x²
    double x = 2.0;
    double h = 1e-6;
    double expected = 12.0; // 3 * 2²
    
    EXPECT_NEAR(diff(f_cubic, x, h, FiniteDifferenceMethod::Central), expected, kTol);
}

TEST(FiniteDifference, CentralCosineFunction) {
    // f(x) = cos(x), f'(x) = -sin(x)
    double x = std::numbers::pi / 4.0; // π/4
    double h = 1e-6;
    double expected = -std::sin(x);
    
    EXPECT_NEAR(diff(f_cosine, x, h, FiniteDifferenceMethod::Central), expected, kTol);
}

// ---------------------
// Backward Difference Tests
// ---------------------

TEST(FiniteDifference, BackwardLinearFunction) {
    // f(x) = 2x + 3, f'(x) = 2
    double x = 1.0;
    double h = 1e-6;
    double expected = 2.0;
    
    EXPECT_NEAR(diff(f_linear, x, h, FiniteDifferenceMethod::Backward), expected, kTol);
}

TEST(FiniteDifference, BackwardQuadraticFunction) {
    // f(x) = x², f'(x) = 2x
    double x = 2.0;
    double h = 1e-6;
    double expected = 4.0; // 2 * 2
    
    EXPECT_NEAR(diff(f_quadratic, x, h, FiniteDifferenceMethod::Backward), expected, kTol);
}

TEST(FiniteDifference, BackwardExponentialFunction) {
    // f(x) = e^x, f'(x) = e^x
    double x = 1.0;
    double h = 1e-6;
    double expected = std::exp(x);
    
    EXPECT_NEAR(diff(f_exponential, x, h, FiniteDifferenceMethod::Backward), expected, kTol);
}


// ---------------------
// Complex Difference Tests
// ---------------------

TEST(FiniteDifference, ComplexLinearFunction) {
    // f(x) = 2x + 3, f'(x) = 2
    double x = 1.0;
    double h = 1e-6;
    double expected = 2.0;
    
    EXPECT_NEAR(diff(f_linear_complex, x, h), expected, kTol);
}

TEST(FiniteDifference, ComplexQuadraticFunction) {
    // f(x) = x², f'(x) = 2x
    double x = 2.0;
    double h = 1e-6;
    double expected = 4.0; // 2 * 2
    
    EXPECT_NEAR(diff(f_quadratic_complex, x, h), expected, kTol);
}

TEST(FiniteDifference, ComplexExponentialFunction) {
    // f(x) = e^x, f'(x) = e^x
    double x = 1.0;
    double h = 1e-6;
    double expected = std::exp(x);
    
    EXPECT_NEAR(diff(f_exponential_complex, x, h), expected, kTol);
}

// ---------------------
// Accuracy Comparison Tests
// ---------------------

TEST(FiniteDifference, AccuracyComparison) {
    // Test that central difference is more accurate than forward/backward
    // for functions with higher order terms
    double x = 1.0;
    double h = 1e-4; // Larger h to see differences
    
    double forward = diff(f_cubic, x, h, FiniteDifferenceMethod::Forward);
    double central = diff(f_cubic, x, h, FiniteDifferenceMethod::Central);
    double backward = diff(f_cubic, x, h, FiniteDifferenceMethod::Backward);
    double exact = 3.0; // f'(x) = 3x² = 3 at x=1
    
    // Central difference should be closest to exact value
    double forward_error = std::abs(forward - exact);
    double central_error = std::abs(central - exact);
    double backward_error = std::abs(backward - exact);

    EXPECT_LT(central_error, forward_error);
    EXPECT_LT(central_error, backward_error);

    // Compare against the complex error
    h = 1e-9; // smaller step size for larger deviation

    central = diff(f_sine, x, h, FiniteDifferenceMethod::Central);
    double complex = diff(f_sine_complex, x, h, FiniteDifferenceMethod::Complex);
    exact = std::cos(x);

    central_error = std::abs(central - exact);
    double complex_error = std::abs(complex - exact);

    EXPECT_LT(complex_error, central_error);
}

// ---------------------
// Step Size Sensitivity Tests
// ---------------------

TEST(FiniteDifference, StepSizeSensitivity) {
    double x = 1.0;
    double exact = 2.0; // f'(x) = 2 for linear function
    
    // Test different step sizes
    // Make sure functions are sensitive to changes in the defualt (h = 1e-9)
    std::vector<double> h_values = {1e-3, 1e-6, 1e-9};
    
    for (double h : h_values) {
        double forward = diff(f_linear, x, h, FiniteDifferenceMethod::Forward);
        double central = diff(f_linear, x, h, FiniteDifferenceMethod::Central);
        double backward = diff(f_linear, x, h, FiniteDifferenceMethod::Backward);
        double complex = diff(f_linear, x, h, FiniteDifferenceMethod::Complex);
        
        EXPECT_NEAR(forward, exact, kTolRelaxed);
        EXPECT_NEAR(central, exact, kTolRelaxed);
        EXPECT_NEAR(backward, exact, kTolRelaxed);
        EXPECT_NEAR(complex, exact, kTolRelaxed);
    }
}

// ---------------------
// Edge Cases and Error Handling
// ---------------------

TEST(FiniteDifference, ZeroStepSize) {
    double x = 1.0;
    double h = 0.0;
    
    // These should handle zero step size gracefully or throw appropriate errors
    // (Implementation dependent - you may want to add error checking)
    EXPECT_NO_THROW(diff(f_linear, x, h, FiniteDifferenceMethod::Forward));
    EXPECT_NO_THROW(diff(f_linear, x, h, FiniteDifferenceMethod::Backward));
    EXPECT_NO_THROW(diff(f_linear, x, h, FiniteDifferenceMethod::Central));
    EXPECT_NO_THROW(diff(f_linear, x, h, FiniteDifferenceMethod::Complex));
}

TEST(FiniteDifference, NegativeStepSize) {
    double x = 1.0;
    double h = -1e-6;
    
    // Should handle negative step size (absolute value should be used)
    EXPECT_NO_THROW(diff(f_linear, x, h, FiniteDifferenceMethod::Forward));
    EXPECT_NO_THROW(diff(f_linear, x, h, FiniteDifferenceMethod::Backward));
    EXPECT_NO_THROW(diff(f_linear, x, h, FiniteDifferenceMethod::Central));
    EXPECT_NO_THROW(diff(f_linear, x, h, FiniteDifferenceMethod::Complex));
}

// ---------------------
// Multiple Points Tests
// ---------------------

TEST(FiniteDifference, MultiplePoints) {
    std::vector<double> x_values = {0.0, 1.0, 2.0, -1.0};
    double h = 1e-6;
    
    for (double x : x_values) {
        double expected = 2.0; // f'(x) = 2 for linear function
        
        EXPECT_NEAR(diff(f_linear, x, h, FiniteDifferenceMethod::Forward), expected, kTol);
        EXPECT_NEAR(diff(f_linear, x, h, FiniteDifferenceMethod::Backward), expected, kTol);
        EXPECT_NEAR(diff(f_linear, x, h, FiniteDifferenceMethod::Central), expected, kTol);
        EXPECT_NEAR(diff(f_linear, x, h, FiniteDifferenceMethod::Complex), expected, kTol);
    }
}
