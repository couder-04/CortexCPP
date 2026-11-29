#pragma once
#include "Tensor.hpp"
#include <functional>
#include <vector>

// Bias-variance decomposition of the expected squared error.
//
// Data: y = f(x) + noise, noise with variance sigma^2. Train the same model on R independent
// training sets; model r predicts yhat_r(x) at each test point x. With ybar(x) = mean_r yhat_r(x):
//
//     E[(y - yhat)^2] = (ybar - f)^2       bias^2   : how far the AVERAGE model is from the truth
//                     + E[(yhat - ybar)^2] variance : how much the model moves between training sets
//                     + sigma^2            noise    : irreducible
//
// averaged over the test points. A simple model has high bias and low variance; a flexible
// model has low bias and high variance. Test error is lowest in between.

namespace BiasVariance{

    struct Decomposition{
        double bias_squared   = 0.0;
        double variance       = 0.0;
        double noise          = 0.0;
        double expected_error = 0.0; // bias^2 + variance + noise
    };

    // predictions[r][j]: model from round r at test point j. f_true[j]: noise-free target f(x_j).
    Decomposition decompose(const std::vector<std::vector<double>>& predictions,
                            const std::vector<double>& f_true, double noise_variance);

    // mean over rounds and points of (yhat - f)^2. Equals bias^2 + variance exactly.
    double mse_vs_truth(const std::vector<std::vector<double>>& predictions, const std::vector<double>& f_true);

    // ---- Polynomial regression experiment ----
    // n x (degree+1) design matrix of Chebyshev polynomials T_0(x) .. T_degree(x), x in [-1, 1].
    // T_0 = 1 is the bias column. They span the same functions as 1, x, ..., x^degree, but
    // X^T X stays well conditioned, so high degrees still solve with normal equations.
    Tensor chebyshev_features(const std::vector<double>& x, int degree);

    struct PolyResult{
        int degree = 0;
        Decomposition d;
        double train_mse = 0.0; // average over rounds, on each round's own training set
        double test_mse  = 0.0; // average over rounds, on fresh noisy test targets
    };

    // Each round draws n_train points x ~ U(-1, 1), y = f(x) + N(0, noise_sd^2), fits a
    // polynomial of the given degree by the normal equation, and predicts at x_test.
    // Throws if degree + 1 > n_train (the fit would be underdetermined).
    PolyResult polynomial_experiment(int degree, int n_train, int rounds, double noise_sd,
                                     const std::vector<double>& x_test,
                                     const std::function<double(double)>& f, unsigned seed = 1);
}
