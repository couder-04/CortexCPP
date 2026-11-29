#pragma once
#include "Activations.hpp"
#include "Losses.hpp"
#include "Optimizer.hpp"
#include "Tensor.hpp"
#include <string>
#include <vector>

// A small fully connected neural network (multi-layer perceptron) with hand-written backprop.
//
//   NeuralNet net({2, 8, 1}, {Activations::Kind::Tanh, Activations::Kind::Sigmoid});
//   Optim::Adam opt(0.01);
//   net.train(X, Y, Losses::Kind::BinaryCrossEntropy, opt, 500);
//
// This is separate from the Layer / sequential classes, which are forward-only for now
// (PLAN.md plans an autograd engine for those).
//
// Forward, for layer l = 1..L:
//     z_l = W_l a_{l-1} + b_l          a_0 = x
//     a_l = f_l(z_l)
//
// Backward (the chain rule, from the output back to the input):
//     delta_L = dLoss/da_L * f_L'(z_L)
//     delta_l = (W_{l+1}^T delta_{l+1}) * f_l'(z_l)          (* is elementwise)
//     dLoss/dW_l = delta_l a_{l-1}^T        dLoss/db_l = delta_l
// summed over the samples in the batch.
//
// Two output pairings use the simplified, numerically stable form delta_L = (a_L - y) / N:
//     sigmoid + binary cross-entropy,  softmax + cross-entropy.
// Softmax with any other loss goes through its full Jacobian.
//
// X is a {n, inputs} tensor (no bias column; each layer has its own bias).
// Y is a {n, outputs} tensor: one-hot rows for CrossEntropy, -1/+1 for Hinge, 0/1 for BCE.

class NeuralNet{
    public:
        // layer_sizes = {inputs, hidden..., outputs}; one activation per weight layer.
        // Weights start random: He init for ReLU layers, Xavier/Glorot for the rest. Biases start at 0.
        NeuralNet(const std::vector<int>& layer_sizes, const std::vector<Activations::Kind>& activations,
                  unsigned seed = 42);

        std::vector<double> forward(const std::vector<double>& x) const;   // one sample
        std::vector<std::vector<double>> predict(const Tensor& X) const;  // n rows of outputs

        double loss(const Tensor& X, const Tensor& Y, const Losses::Loss& loss) const;

        // Backprop. Fills grad (same layout as parameters()) and returns the loss.
        double gradients(const Tensor& X, const Tensor& Y, const Losses::Loss& loss,
                         std::vector<double>& grad) const;

        // One optimizer step on the whole of (X, Y). Returns the loss before the step.
        double train_step(const Tensor& X, const Tensor& Y, const Losses::Loss& loss, Optim::Optimizer& opt);

        // Mini-batch training. batch_size <= 0 means full batch. Rows are reshuffled every epoch.
        // Returns the loss on all of (X, Y) after each epoch.
        std::vector<double> train(const Tensor& X, const Tensor& Y, const Losses::Loss& loss,
                                  Optim::Optimizer& opt, int epochs, int batch_size = 0, unsigned seed = 7);

        // All weights and biases in one flat vector: layer by layer, W (row-major, out x in) then b.
        std::vector<double>& parameters() { return params_; }
        const std::vector<double>& parameters() const { return params_; }
        std::size_t parameter_count() const { return params_.size(); }

        int num_layers() const { return static_cast<int>(acts_.size()); }
        std::string summary() const;

    private:
        std::vector<int> sizes_;
        std::vector<Activations::Kind> acts_;
        std::vector<double> params_;
        std::vector<std::size_t> w_offset_, b_offset_;

        void check_data(const Tensor& X, const Tensor& Y, const char* fn) const;
        // Runs one sample forward, keeping every layer's z and a for backprop.
        void forward_cache(const float* x, std::vector<std::vector<double>>& zs,
                           std::vector<std::vector<double>>& as) const;
        double batch_gradients(const Tensor& X, const Tensor& Y, const std::vector<int>& rows,
                               const Losses::Loss& loss, std::vector<double>* grad) const;
};
