#pragma once
#include "Tensor.hpp"
#include <vector>

// Ordinary least squares linear regression, solved in closed form.
//
// Part 1 - one variable:   y = theta0 + theta1 * x
//     theta1 = cov(x, y) / var(x)
//     theta0 = mean(y) - theta1 * mean(x)
//
// Part 2 - goodness of fit:
//     SS_res = sum (y_i - yhat_i)^2      residual (unexplained) sum of squares
//     SS_tot = sum (y_i - mean(y))^2     total sum of squares
//     R^2    = 1 - SS_res / SS_tot
//
// Part 3 - k variables, X is the n x (k+1) design matrix (first column all ones):
//     theta = (X^T X)^-1 X^T y           normal equations, theta has k+1 entries
//
// Inputs are float (like the rest of the project); maths is done in double.
// Every function throws std::invalid_argument on bad shapes or a degenerate problem.

namespace LinearRegression{

    // ---- Part 1: one variable ----
    struct SimpleModel{
        double theta0; // intercept
        double theta1; // slope
    };

    // Helpers, using the population (1/n) form. The 1/n cancels in theta1 anyway.
    double mean(const std::vector<float>& v);
    double variance(const std::vector<float>& x);
    double covariance(const std::vector<float>& x, const std::vector<float>& y);

    SimpleModel fit_simple(const std::vector<float>& x, const std::vector<float>& y);
    double predict(const SimpleModel& m, double x);
    std::vector<double> predict(const SimpleModel& m, const std::vector<float>& x);

    // ---- Part 2: R^2 and its two parts ----
    double ss_res(const std::vector<float>& y, const std::vector<double>& y_pred);
    double ss_tot(const std::vector<float>& y);
    // Throws if y is constant (SS_tot = 0), where R^2 is undefined.
    double r2_score(const std::vector<float>& y, const std::vector<double>& y_pred);

    // ---- Part 3: k variables via the n x (k+1) design matrix ----
    // Turns an n x k feature tensor into the n x (k+1) design matrix by prepending a column of ones.
    Tensor add_bias_column(const Tensor& features);

    // X: n x (k+1) design matrix (already has the ones column). y: n targets.
    // Returns theta = (X^T X)^-1 X^T y, so theta[0] is the intercept.
    // Throws if X^T X is singular (e.g. a repeated or constant feature, or n < k+1).
    std::vector<double> fit_normal_equation(const Tensor& X, const std::vector<float>& y);

    // Same theta, computed literally as  theta = (X^T X)^-1 X^T Y :
    //   1. Xt   = X^T                 (k+1) x n
    //   2. XtX  = Xt * X              (k+1) x (k+1)
    //   3. inv  = XtX^-1              (k+1) x (k+1)
    //   4. XtY  = Xt * Y              (k+1) x 1
    //   5. theta = inv * XtY          (k+1) x 1
    // Matches fit_normal_equation; that one skips building the inverse, so prefer it in practice.
    std::vector<double> fit_normal_equation_inverse(const Tensor& X, const std::vector<float>& y);

    // ---- Matrix helpers on 2D tensors (used by the explicit form above) ----
    Tensor transpose(const Tensor& A);                 // {r, c} -> {c, r}
    Tensor matmul(const Tensor& A, const Tensor& B);   // {r, m} x {m, c} -> {r, c}
    Tensor inverse(const Tensor& A);                   // {d, d}, throws if singular

    // yhat = X * theta, with X the n x (k+1) design matrix.
    std::vector<double> predict(const Tensor& X, const std::vector<double>& theta);

    // ---- Part 4: batch gradient descent ----
    // Cost  J(theta) = 1/(2n) * sum (X theta - y)^2
    // Grad  dJ/dtheta = 1/n * X^T (X theta - y)
    // Step  theta <- theta - learning_rate * grad
    //
    // Cost per fit:  gradient descent  O(T * n * d)   (T = iterations)
    //                normal equation   O(n * d^2 + d^3)
    // so gradient descent wins when the number of features d is large.
    struct GDOptions{
        double learning_rate = 0.01;
        int    max_iters     = 10000;
        double tolerance     = 1e-10; // stop when |J_prev - J| <= tolerance * max(1, J_prev)
    };
    struct GDResult{
        std::vector<double> theta;
        std::vector<double> cost_history; // J at each iteration, starting from theta = 0
        int  iterations = 0;              // number of updates applied
        bool converged  = false;          // false means max_iters was hit first
    };
    double mse_cost(const Tensor& X, const std::vector<float>& y, const std::vector<double>& theta);
    // Throws std::runtime_error if the cost blows up (learning rate too large).
    GDResult fit_gradient_descent(const Tensor& X, const std::vector<float>& y, const GDOptions& opt = {});

    // Gradient descent converges far faster on features with similar scales.
    // Returns z = (x - mean) / stddev per column (population stddev; constant columns become 0).
    struct Standardized{
        Tensor scaled;              // n x k
        std::vector<double> mean;   // k
        std::vector<double> stddev; // k
    };
    Standardized standardize(const Tensor& features);
}
