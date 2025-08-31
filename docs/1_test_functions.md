# Test Functions

`namespace optimization::test_functions`

There are a number of test functions available in this codebase. The set includes algorithms from Algorithms for Optimization (Kochenderfer, Wheeler) as well as standard functions.

There are some additional helper functions that are largely there for experimental purposes, that operate based on a FunctionID class and allow a generic call to be made (get_name, evaluate, get_bounds, get_dimensions etc.) that selects functions based on their associated ID.

## Complex

Ackley, Booth, Branin, Flower, Michalewicz, Rosenbrock (2d and nd), Wheeler, and Circle functions. Most return doubles and are appropriate for single-variable optimization, except for Circle, which return a two-dimensional vector and can be used for multivariable optimization.

## Simple

Relatively simple canonical test functions e.g. sum of squares, linear, quadratic, cubic, sine, cosine, and exponential. Also includes complex versions of these functions to test implementations that use complex numbers to find derivatives, for example.
