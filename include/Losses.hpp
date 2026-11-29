#pragma once
#include <string>
#include <vector>

// Loss functions and their gradients with respect to the predictions.
//
// All take flat vectors of equal length (for a batch of multi-output samples, flatten row by row)
// and return the MEAN over elements, except the cross-entropies, which average over samples.
//
//   MAE      (1/n) sum |yhat - y|                       grad: sign(yhat - y) / n
//   MSE      (1/n) sum (yhat - y)^2                     grad: 2 (yhat - y) / n
//   Huber    r = yhat - y,  |r| <= d : r^2 / 2           grad: r / n
//                           |r| >  d : d (|r| - d/2)          d sign(r) / n
//            (MSE near 0, MAE-like for outliers)
//   Hinge    labels y in {-1, +1}, raw scores s:
//            (1/n) sum max(0, 1 - y s)                   grad: -y / n where y s < 1, else 0
//   Binary cross-entropy   y in {0,1}, probabilities p:
//            -(1/n) sum [y log p + (1-y) log(1-p)]       grad: (p - y) / (p (1-p) n)
//   Cross-entropy (multiclass)  one-hot y, probabilities p, num_classes per sample:
//            -(1/N) sum_samples sum_c y_c log p_c        grad: -y_c / (p_c N)
//
// Probabilities are clipped to [1e-12, 1 - 1e-12] so log(0) never happens.

namespace Losses{

    enum class Kind{ MAE, MSE, Huber, Hinge, BinaryCrossEntropy, CrossEntropy };

    // A loss choice plus its parameter. Converts implicitly from Kind.
    struct Loss{
        Kind kind;
        double huber_delta = 1.0;
        Loss(Kind k, double delta = 1.0) : kind(k), huber_delta(delta) {}
    };

    double mae(const std::vector<double>& y, const std::vector<double>& yhat);
    double mse(const std::vector<double>& y, const std::vector<double>& yhat);
    double huber(const std::vector<double>& y, const std::vector<double>& yhat, double delta = 1.0);
    double hinge(const std::vector<double>& y, const std::vector<double>& scores);
    double binary_cross_entropy(const std::vector<double>& y, const std::vector<double>& p);
    double cross_entropy(const std::vector<double>& y_onehot, const std::vector<double>& p, int num_classes);

    // Dispatch on the loss kind. num_classes is only used by CrossEntropy.
    double value(const Loss& loss, const std::vector<double>& y, const std::vector<double>& yhat, int num_classes = 1);
    // d(loss)/d(yhat), same length as yhat.
    std::vector<double> gradient(const Loss& loss, const std::vector<double>& y, const std::vector<double>& yhat,
                                 int num_classes = 1);

    std::string name(Kind k);
}
