#pragma once
#include <string>
#include <vector>

// Activation functions and their derivatives, for backprop.
// (The Layer classes sigmoid / Tanh / ReLU in this repo are forward-only Tensor layers;
//  these are the scalar maths the neural-net module differentiates through.)
//
//   sigmoid(z) = 1 / (1 + e^-z)        sigmoid'(z) = s (1 - s)
//   tanh(z)                             tanh'(z)    = 1 - tanh(z)^2
//   relu(z)    = max(0, z)              relu'(z)    = 1 if z > 0 else 0   (0 at z = 0 by convention)
//   identity(z) = z                     identity'(z) = 1
//   softmax(z)_i = e^z_i / sum_j e^z_j  (vector-valued; only used as an output paired with cross-entropy)

namespace Activations{

    enum class Kind{ Identity, Sigmoid, Tanh, ReLU, Softmax };

    double sigmoid(double z);
    double sigmoid_derivative(double z);
    double tanh(double z);
    double tanh_derivative(double z);
    double relu(double z);
    double relu_derivative(double z);

    // Elementwise kinds only (throws for Softmax, which needs the whole vector).
    double apply(Kind k, double z);
    double derivative(Kind k, double z);

    // Applies k to a whole vector; this is where Softmax is handled.
    std::vector<double> apply(Kind k, const std::vector<double>& z);
    std::vector<double> softmax(const std::vector<double>& z);

    std::string name(Kind k);
}
