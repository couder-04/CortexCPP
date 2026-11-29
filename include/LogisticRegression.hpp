#pragma once
#include "LinearRegression.hpp"
#include "Tensor.hpp"
#include <vector>

// Logistic regression for binary and multiclass classification, trained by batch gradient descent.
//
// X is always the n x (k+1) design matrix (first column all ones); build it with
// LinearRegression::add_bias_column. Gradient-descent settings reuse LinearRegression::GDOptions.
//
// Binary model:   p(y=1 | x) = sigmoid(theta^T x)
//   Loss  J = -(1/n) sum [ y log p + (1-y) log(1-p) ]       (binary cross-entropy)
//   Grad  dJ/dtheta = (1/n) X^T (sigmoid(X theta) - y)
//
// Threshold t: predict 1 when p >= t. Because sigmoid is monotone that is the same as
//   theta^T x >= logit(t),   so the class boundary is the hyperplane  theta^T x = logit(t).
//   With 2 features:  x2 = (logit(t) - theta0 - theta1 * x1) / theta2.

namespace LogisticRegression{

    // ---- Sigmoid ----
    double sigmoid(double z);                         // 1 / (1 + e^-z), stable for large |z|
    std::vector<double> sigmoid(const std::vector<double>& z);
    double logit(double p);                           // inverse of sigmoid: ln(p / (1-p)), p in (0,1)

    // ---- Binary classification ----
    struct BinaryResult{
        std::vector<double> theta;        // k+1 weights, theta[0] is the bias
        std::vector<double> cost_history; // cross-entropy per iteration
        int  iterations = 0;
        bool converged  = false;
    };
    // y holds 0/1 labels. Throws on any other value.
    BinaryResult fit_binary(const Tensor& X, const std::vector<int>& y,
                            const LinearRegression::GDOptions& opt = {});
    double binary_cross_entropy(const Tensor& X, const std::vector<int>& y, const std::vector<double>& theta);
    std::vector<double> predict_proba(const Tensor& X, const std::vector<double>& theta);
    std::vector<int> predict_class(const Tensor& X, const std::vector<double>& theta, double threshold = 0.5);

    // ---- Thresholds ----
    struct Confusion{
        int tp = 0, fp = 0, tn = 0, fn = 0;
        double accuracy() const;
        double precision() const;  // tp / (tp + fp), 0 if nothing predicted positive
        double recall() const;     // tp / (tp + fn), also called true positive rate
        double fpr() const;        // fp / (fp + tn), false positive rate
        double f1() const;
    };
    Confusion confusion_at(const std::vector<int>& y, const std::vector<double>& proba, double threshold);
    struct ThresholdRow{
        double threshold;
        Confusion c;
    };
    std::vector<ThresholdRow> threshold_sweep(const std::vector<int>& y, const std::vector<double>& proba,
                                              const std::vector<double>& thresholds);
    // Threshold from the candidates with the highest F1.
    double best_f1_threshold(const std::vector<int>& y, const std::vector<double>& proba,
                             const std::vector<double>& thresholds);

    // ---- Class boundary ----
    // theta^T x for one design-matrix row (x[0] must be 1).
    double decision_value(const std::vector<double>& theta, const std::vector<double>& x);
    // For a 2-feature model: the x2 on the boundary at x1 for this threshold. Throws if theta2 == 0.
    double boundary_x2(const std::vector<double>& theta, double x1, double threshold = 0.5);

    // ---- Multiclass: one-vs-rest ----
    // Trains one binary model per class c (class c vs everything else). labels are 0..num_classes-1.
    std::vector<std::vector<double>> fit_one_vs_rest(const Tensor& X, const std::vector<int>& labels,
                                                     int num_classes,
                                                     const LinearRegression::GDOptions& opt = {});
    // Picks the class whose model gives the highest probability.
    std::vector<int> predict_one_vs_rest(const Tensor& X, const std::vector<std::vector<double>>& thetas);

    // ---- Multiclass: softmax (multinomial) regression ----
    // p(y=c | x) = exp(theta_c^T x) / sum_j exp(theta_j^T x)
    // Loss  J = -(1/n) sum log p(y_i | x_i)      Grad_c = (1/n) X^T (p_c - [y == c])
    struct SoftmaxResult{
        std::vector<std::vector<double>> theta; // num_classes rows of k+1 weights
        std::vector<double> cost_history;
        int  iterations = 0;
        bool converged  = false;
    };
    SoftmaxResult fit_softmax(const Tensor& X, const std::vector<int>& labels, int num_classes,
                              const LinearRegression::GDOptions& opt = {});
    std::vector<std::vector<double>> predict_proba_softmax(const Tensor& X,
                                                           const std::vector<std::vector<double>>& theta);
    std::vector<int> predict_softmax(const Tensor& X, const std::vector<std::vector<double>>& theta);

    // Boundary between classes a and b (where their scores tie): (theta_a - theta_b)^T x = 0.
    // Works for both one-vs-rest and softmax weights. 2-feature models only; throws if vertical.
    double pairwise_boundary_x2(const std::vector<double>& theta_a, const std::vector<double>& theta_b, double x1);

    double accuracy(const std::vector<int>& y_true, const std::vector<int>& y_pred);
}
