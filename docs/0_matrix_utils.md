# Matrix Utils

`namespace optimization::utils`

A library of functions that allows interoperability between the `<Eigen/Dense>` library from C++'s `eigen `and the `std::vector` version of writing matrices

## Eigen

Utilities that allow us to move between `Eigen::MatrixXd // std::vector< std::vector < double > >` and `Eigen::VectorXd // std::vector < double > `

## Ops

Standard matrix operations. Overloaded functions take both native Eigen forms as well as std::vectors. Currently implemented functions include transpose, inverse, multiply (both vector x vector and vector x scalar), multiply_elementwise, and solve. 

Solve implementations include direct (for small matrices where rows and cols have < 50 elements), LU decomposition (for square matrices), Cholesky (for positive definite symmetric matrices) and SVD (for all other cases). They can be toggled by using the `MatrixSolveMethod `class as an input to the overloaded `solve `function, which has attributes `Direct`, `LUDecomposition`, `Cholesky`, and `SVD`. If none is chosen, a switchboard automatically decides what the best solver for that matrix would be using the same parameters described above.

## Random

Functions for populating random vectors and matrices with mean 0.0 and standard deviation 1.0. Takes the form of a single function `randn `that will output a vector or matrix depending on how many input dimensions are given.
