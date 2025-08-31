#include <gtest/gtest.h>
#include "optimization/utils/matrix_utils.hpp"

using namespace optimization::utils;

namespace {
constexpr double tol = 1e-10;
}

// ---------------------
// Random Number Generation Tests
// ---------------------

// Base checks -- do sizes align? Are the values reasonable?
TEST(Randn, OneDimensional) {
    auto vec = randn(5);
    EXPECT_EQ(vec.size(), 5);

    // check that values are reasonable (nonzero)
    bool has_nonzero = false;
    for (double val : vec) {
        if (std::abs(val) > tol) has_nonzero = true;
    }

    EXPECT_TRUE(has_nonzero);
}

TEST(Randn, TwoDimensional) {
    auto matrix = randn(3, 5);
    EXPECT_EQ(matrix.size(), 3);
    EXPECT_EQ(matrix[0].size(), 5);

    // reasonable value check
    bool has_nonzero = false;
    for (const auto& row : matrix) {
        for (double val : row) {
            if (std::abs(val) > tol) has_nonzero = true;
        }
    }

    EXPECT_TRUE(has_nonzero);
}

// Edge cases
TEST(Randn, ZeroSize) {
    auto vec = randn(0);
    EXPECT_EQ(vec.size(), 0);

    auto matrix = randn(0, 0);
    EXPECT_EQ(matrix.size(), 0);
}

// Make sure randomness changes over different calls
TEST(Randn, Randomness) {
    auto matrix1 = randn(10, 10);
    auto matrix2 = randn(10, 10);

    bool different = false;
    for (size_t i = 0; i < 10; ++i) {
        for (size_t j = 0; j < 10; ++j) {
            if (std::abs(matrix1[i][j] - matrix2[i][j]) > tol) {
                different = true;
                break;
            }
        }
    }

    EXPECT_TRUE(different);
}


// ---------------------
// Matrix Operations Tests
// ---------------------

TEST(MatrixOps, MatrixMultiply) {
    std::vector<std::vector<double>> A = {{1, 2}, {3, 4}};
    std::vector<std::vector<double>> B = {{5, 6}, {7, 8}};
    
    auto result = multiply(A, B);
    
    EXPECT_EQ(result.size(), 2);
    EXPECT_EQ(result[0].size(), 2);
    EXPECT_NEAR(result[0][0], 19, tol);  // 1*5 + 2*7
    EXPECT_NEAR(result[0][1], 22, tol);  // 1*6 + 2*8
    EXPECT_NEAR(result[1][0], 43, tol);  // 3*5 + 4*7
    EXPECT_NEAR(result[1][1], 50, tol);  // 3*6 + 4*8
}

TEST(MatrixOps, MatrixSolve) {
    std::vector<std::vector<double>> A = {{2, 1}, {1, 3}};
    std::vector<double> b = {5, 6};
    
    auto x = solve(A, b);
    
    EXPECT_EQ(x.size(), 2);
    
    // Check that A*x ≈ b
    // Convert x to matrix format for multiplication
    std::vector<std::vector<double>> x_matrix = {{x[0]}, {x[1]}};
    auto Ax = multiply(A, x_matrix);
    EXPECT_NEAR(Ax[0][0], 5, 1e-6);
    EXPECT_NEAR(Ax[1][0], 6, 1e-6);
}

TEST(MatrixOps, MatrixInverse) {
    std::vector<std::vector<double>> A = {{2, 1}, {1, 3}};
    
    auto A_inv = inverse(A);
    
    EXPECT_EQ(A_inv.size(), 2);
    EXPECT_EQ(A_inv[0].size(), 2);
    
    // Check that A * A^(-1) ≈ I
    auto identity_check = multiply(A, A_inv);
    EXPECT_NEAR(identity_check[0][0], 1.0, 1e-6);
    EXPECT_NEAR(identity_check[0][1], 0.0, 1e-6);
    EXPECT_NEAR(identity_check[1][0], 0.0, 1e-6);
    EXPECT_NEAR(identity_check[1][1], 1.0, 1e-6);
}

TEST(MatrixOps, MatrixTranspose) {
    std::vector<std::vector<double>> A = {{1, 2, 3}, {4, 5, 6}};
    
    auto A_T = transpose(A);
    
    EXPECT_EQ(A_T.size(), 3);  // Original columns become rows
    EXPECT_EQ(A_T[0].size(), 2);  // Original rows become columns
    
    // Check transpose properties
    EXPECT_NEAR(A_T[0][0], 1, tol);
    EXPECT_NEAR(A_T[0][1], 4, tol);
    EXPECT_NEAR(A_T[1][0], 2, tol);
    EXPECT_NEAR(A_T[1][1], 5, tol);
    EXPECT_NEAR(A_T[2][0], 3, tol);
    EXPECT_NEAR(A_T[2][1], 6, tol);
}

// ---------------------
// Edge Cases and Error Handling
// ---------------------

TEST(MatrixOps, EmptyMatrix) {
    std::vector<std::vector<double>> empty;
    
    // These should handle empty matrices gracefully
    auto result = multiply(empty, empty);
    EXPECT_EQ(result.size(), 0);
}

TEST(MatrixOps, IdentityMatrix) {
    std::vector<std::vector<double>> I = {{1, 0}, {0, 1}};
    std::vector<std::vector<double>> A = {{2, 3}, {4, 5}};
    
    // I * A should equal A
    auto result = multiply(I, A);
    for (size_t i = 0; i < 2; ++i) {
        for (size_t j = 0; j < 2; ++j) {
            EXPECT_NEAR(result[i][j], A[i][j], tol);
        }
    }
}

TEST(MatrixOps, SolveWithIdentity) {
    std::vector<std::vector<double>> I = {{1, 0}, {0, 1}};
    std::vector<double> b = {3, 4};
    
    auto x = solve(I, b);
    
    EXPECT_EQ(x.size(), 2);
    EXPECT_NEAR(x[0], 3, tol);
    EXPECT_NEAR(x[1], 4, tol);
}

// ---------------------
// Eigen Conversion Tests
// ---------------------

TEST(EigenUtils, ConversionRoundTrip) {
    std::vector<std::vector<double>> original = {{1, 2}, {3, 4}};
    
    auto eigen_matrix = to_eigen(original);
    auto converted_back = from_eigen(eigen_matrix);
    
    EXPECT_EQ(converted_back.size(), original.size());
    EXPECT_EQ(converted_back[0].size(), original[0].size());
    
    for (size_t i = 0; i < original.size(); ++i) {
        for (size_t j = 0; j < original[0].size(); ++j) {
            EXPECT_NEAR(converted_back[i][j], original[i][j], tol);
        }
    }
}

TEST(EigenUtils, EmptyMatrixConversion) {
    std::vector<std::vector<double>> empty;
    
    auto eigen_empty = to_eigen(empty);
    EXPECT_EQ(eigen_empty.rows(), 0);
    EXPECT_EQ(eigen_empty.cols(), 0);
    
    auto converted_back = from_eigen(eigen_empty);
    EXPECT_EQ(converted_back.size(), 0);
}

// ---------------------
// Specific Solve Method Tests
// ---------------------

TEST(MatrixOps, SolveDirect) {
    std::vector<std::vector<double>> A = {{2, 1}, {1, 3}};
    std::vector<double> b = {5, 6};
    
    auto x = solve_direct(A, b);
    
    EXPECT_EQ(x.size(), 2);
    
    // Check that A*x ≈ b
    std::vector<std::vector<double>> x_matrix = {{x[0]}, {x[1]}};
    auto Ax = multiply(A, x_matrix);
    EXPECT_NEAR(Ax[0][0], 5, 1e-6);
    EXPECT_NEAR(Ax[1][0], 6, 1e-6);
}

TEST(MatrixOps, SolveLU) {
    std::vector<std::vector<double>> A = {{2, 1}, {1, 3}};
    std::vector<double> b = {5, 6};
    
    auto x = solve_lu(A, b);
    
    EXPECT_EQ(x.size(), 2);
    
    // Check that A*x ≈ b
    std::vector<std::vector<double>> x_matrix = {{x[0]}, {x[1]}};
    auto Ax = multiply(A, x_matrix);
    EXPECT_NEAR(Ax[0][0], 5, 1e-6);
    EXPECT_NEAR(Ax[1][0], 6, 1e-6);
}

TEST(MatrixOps, SolveCholesky) {
    // Use a symmetric positive definite matrix
    std::vector<std::vector<double>> A = {{4, 1}, {1, 3}};
    std::vector<double> b = {5, 6};
    
    auto x = solve_cholesky(A, b);
    
    EXPECT_EQ(x.size(), 2);
    
    // Check that A*x ≈ b
    std::vector<std::vector<double>> x_matrix = {{x[0]}, {x[1]}};
    auto Ax = multiply(A, x_matrix);
    EXPECT_NEAR(Ax[0][0], 5, 1e-6);
    EXPECT_NEAR(Ax[1][0], 6, 1e-6);
}

TEST(MatrixOps, SolveSVD) {
    std::vector<std::vector<double>> A = {{2, 1}, {1, 3}};
    std::vector<double> b = {5, 6};
    
    auto x = solve_svd(A, b);
    
    EXPECT_EQ(x.size(), 2);
    
    // Check that A*x ≈ b
    std::vector<std::vector<double>> x_matrix = {{x[0]}, {x[1]}};
    auto Ax = multiply(A, x_matrix);
    EXPECT_NEAR(Ax[0][0], 5, 1e-6);
    EXPECT_NEAR(Ax[1][0], 6, 1e-6);
}

// ---------------------
// Performance/Consistency Tests
// ---------------------

TEST(MatrixOps, MultipleSolves) {
    std::vector<std::vector<double>> A = {{2, 1}, {1, 3}};
    std::vector<std::vector<double>> B = {{5, 1}, {6, 2}};
    
    auto X = solve(A, B);
    
    // Check that A * X ≈ B
    auto AX = multiply(A, X);
    for (size_t i = 0; i < B.size(); ++i) {
        for (size_t j = 0; j < B[0].size(); ++j) {
            EXPECT_NEAR(AX[i][j], B[i][j], 1e-6);
        }
    }
}