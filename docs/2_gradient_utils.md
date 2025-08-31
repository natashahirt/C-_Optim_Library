# Gradient Utils

`namespace optimization::gradient_utils`

Corresponding to Chapter 1 of Algorithms for Optimization.

## Derivatives and finite difference

Finite difference functions for finding the derivatives of single variable functions. Includes forward, central, backward, and complex solvers. The complex solver requires a complex-compatible function to be inputted. All solvers can be accessed using `diff(...)`, which will switchboard to complex if complex-compatible, or to central by default. Other functions can be accessed using `FiniteDifferenceMethod::Forward` and `FiniteDifferenceMethod::Backward`.

These are implemented in the header file because of the use of template `<class F>`  which allows us to pass a wide range of objects into our functions as `f`, such as functions, lambdas, pointers etc. The type `F&&` lets the body forward f as an lvalue (locator value) or an rvalue (reference value, i.e. a value that is not named in the code with a variable). It's useful for this particular implementation because it allows us to check whether function `F&& g `is compatible with the hypothetical complex variable `z`. Templates must be visible to the compiler and so cannot be in the .cpp file. 

## Gradients

### Regression Gradient

The regression gradient (`regression_gradient_matrix`)

1. generates a random permutation matrix using randn from `optimization::utils`. the matrix has mean 0.0 and standard deviation 1.0
2. each column is normalized (so that it is a unit vector\) and scaled by delta, which is an inputted parameter
3. for each parameter i (the row), m gradient estimates are made (down the column)
4. the gradient matrix is outputted

To get an estimate of the gradient value at each variable (`regression_gradient_vector`)

1. We iterate across each parameter i (the row) and take the simple mean of the row

The final function (`gradient_vector`) is an optimized version of the previous two functions (note Algorithms for Optimization gives the matrix implementation of this function). Instead of calculating a full matrix, a column of random values is generated and added to the gradient vector. Also, `perturbed_x `only takes up one slot in memory instead of being recreated for each iteration of the loop (we merely change values within the vector). The average is taken after the function is completed.

### Simultaneous Perturbation Gradient Approximation (SPGA)

Is a stochastic approach analogous to the regression gradient. There are two ways of using this function, the first with `method = SPGAMethod::Average` (per Algorithms for Optimization) and the second with `method = SPGAMethod::LinearSolve`. 

This function works as follows:

1. A vector `z` of perturbations length `m` is generated that has the same length as input vector `x`
2. `x` is modified so that we can take the (directional) central finite difference across the whole vector `(f(x + delta * z) - f(x - delta * z)) / (2 * delta )) * z`. This is added to the output vector `nabla`
3. Each element in nabla is normalized (averaged by dividing by m)
4. If LinearSolve is chosen (generally more accurate) then the anisotropy in the sampled directions is divided out by inverting `Z'Z` (a matrix of `z_i * z_j`). The linear system `M \ nabla` is solved to give the final answer. This approach is more accurate for smaller values of `m`
