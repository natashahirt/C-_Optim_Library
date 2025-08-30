#include <gtest/gtest.h>
#include "optimization/test_functions/test_functions.hpp"
#include <numbers>
#include <vector>
#include <cmath>

using namespace optimization::test_functions;

namespace {
constexpr double kTol = 1e-9;
}

// ---------------------
// Scalar test functions
// ---------------------

TEST(Ackley, ZeroAtOriginForVariousDims) {
    const double a = 20.0, b = 0.2, c = 2.0 * std::numbers::pi;
    for (int n : {1, 2, 5, 10}) {
        std::vector<double> x(n, 0.0);
        EXPECT_NEAR(ackley(x, a, b, c), 0.0, 1e-12);
    }
    EXPECT_THROW(ackley({}, a, b, c), std::invalid_argument);
}

TEST(Booth, MinimumAndDimCheck) {
    EXPECT_NEAR(booth({1.0, 3.0}), 0.0, kTol);
    EXPECT_THROW(booth({1.0}), std::invalid_argument);
    EXPECT_THROW(booth({1.0, 2.0, 3.0}), std::invalid_argument);
}

TEST(Branin, KnownGlobalMinima) {
    // Canonical parameters
    const double a = 1.0;
    const double b = 5.1 / (4.0 * std::numbers::pi * std::numbers::pi);
    const double c = 5.0 / std::numbers::pi;
    const double r = 6.0;
    const double s = 10.0;
    const double t = 1.0 / (8.0 * std::numbers::pi);
    const double fstar = 0.39788735772973816; // known value

    EXPECT_NEAR(branin({-std::numbers::pi, 12.275}, a, b, c, r, s, t), fstar, 1e-9);
    EXPECT_NEAR(branin({ std::numbers::pi,  2.275}, a, b, c, r, s, t), fstar, 1e-9);
    EXPECT_NEAR(branin({ 3.0*std::numbers::pi, 2.475}, a, b, c, r, s, t), fstar, 1e-6);

    EXPECT_THROW(branin({0.0}, a, b, c, r, s, t), std::invalid_argument);
    EXPECT_THROW(branin({0.0, 0.0, 0.0}, a, b, c, r, s, t), std::invalid_argument);
}

TEST(Flower, SimpleAnglesAndDimCheck) {
    // Choose c so sin(c*theta) cancels at axes for clean expectations.
    const double a = 2.0, b = 3.0, c = 2.0;

    // (1,0): atan2(0,1)=0 -> sin(c*0)=0; value = a*sqrt(1) = a
    EXPECT_NEAR(flower({1.0, 0.0}, a, b, c), a, kTol);

    // (-1,0): atan2(0,-1)=pi -> sin(2*pi)=0; value = a*sqrt(1) = a
    EXPECT_NEAR(flower({-1.0, 0.0}, a, b, c), a, kTol);

    // General point: just verify exact formula against itself to catch regressions
    {
        std::vector<double> x{1.0, 1.0};
        double r = std::sqrt(1.0 + 1.0);
        double ang = std::atan2(1.0, 1.0);
        double expected = a * r + b * std::sin(c * ang);
        EXPECT_NEAR(flower(x, a, b, c), expected, kTol);
    }

    EXPECT_THROW(flower({1.0}, a, b, c), std::invalid_argument);
    EXPECT_THROW(flower({1.0, 2.0, 3.0}, a, b, c), std::invalid_argument);
}

TEST(Michalewicz, ConstructiveCase_m1_piOver2) {
    // Nice closed-form check: x = (pi/2, pi/2), m = 1
    // Term i=0: sin(pi/2)*sin((1*(pi/2)^2/pi))^2 = 1 * sin(pi/4)^2 = 0.5
    // Term i=1: sin(pi/2)*sin((2*(pi/2)^2/pi))^2 = 1 * sin(pi/2)^2 = 1
    // Sum = 1.5; function returns -sum = -1.5
    const int m = 1;
    std::vector<double> x{std::numbers::pi/2.0, std::numbers::pi/2.0};
    EXPECT_NEAR(michalewicz(x, m), -1.5, 1e-12);
    // Also a quick domain edge (still valid):
    EXPECT_NEAR(michalewicz({0.0, 0.0}, m), -0.0, 1e-12);
}

TEST(Rosenbrock, TwoDAndNDMinima) {
    const double a = 1.0, b = 100.0;
    EXPECT_NEAR(rosenbrock_2d({1.0, 1.0}, a, b), 0.0, 1e-12);
    EXPECT_THROW(rosenbrock_2d({1.0}, a, b), std::invalid_argument);
    EXPECT_THROW(rosenbrock_2d({1.0, 2.0, 3.0}, a, b), std::invalid_argument);

    EXPECT_NEAR(rosenbrock_nd({1.0, 1.0}, a, b), 0.0, 1e-12);
    EXPECT_NEAR(rosenbrock_nd({1.0, 1.0, 1.0}, a, b), 0.0, 1e-12);

    // Cross-check: 2D ND equals 2D specific
    EXPECT_NEAR(rosenbrock_nd({1.0, 1.0}, a, b), rosenbrock_2d({1.0, 1.0}, a, b), 1e-12);

    // Some nontrivial point
    EXPECT_GT(rosenbrock_nd({-1.0, 1.0, -1.0}, a, b), 0.0);
}

TEST(Wheeler, AnalyticMinimumAndDimCheck) {
    const double a = 2.0, b = 3.0;
    // Minimum at x1 = b and x0 = a/b  (assuming b != 0); value = -exp(0) = -1
    EXPECT_NEAR(wheeler({a/b, b}, a, b), -1.0, 1e-12);
    EXPECT_THROW(wheeler({0.0}, a, b), std::invalid_argument);
    EXPECT_THROW(wheeler({0.0, 0.0, 0.0}, a, b), std::invalid_argument);
}

// ---------------------
// Multiobjective helper
// ---------------------

TEST(Circle, BasicMappingAndDimCheck) {
    // x = (theta, u) with r = 0.5 + 0.5*(2u / (1+u^2)) in [0,1]
    {
        std::vector<double> x{0.0, 0.0}; // r=0.5, cos=1, sin=0
        auto y = circle(x);
        ASSERT_EQ(y.size(), 2u);
        EXPECT_NEAR(y[0], 0.5, 1e-12);
        EXPECT_NEAR(y[1], 1.0, 1e-12);
    }
    {
        std::vector<double> x{std::numbers::pi/2.0, 1.0}; // r=1, cos=0, sin=1 -> (1,0)
        auto y = circle(x);
        EXPECT_NEAR(y[0], 1.0, 1e-12);
        EXPECT_NEAR(y[1], 0.0, 1e-12);
    }
    EXPECT_THROW(circle({0.0}), std::invalid_argument);
    EXPECT_THROW(circle({0.0, 0.0, 0.0}), std::invalid_argument);
}

TEST(TestFunctions, Dimension) {
    // Test that each function returns the correct dimension
    EXPECT_EQ(get_dimensions(FunctionID::BRANIN), 2);
    // Add more dimension tests for other functions
}

TEST(TestFunctions, Evaluation) {
    // Test function evaluation
    std::vector<double> x = {1.0, 1.0};
    double result = evaluate(FunctionID::BRANIN, x);
    EXPECT_GT(result, 0.0); // Function should return positive value
}
