#include "SGD.hpp"

Optim::SGD::SGD(double learning_rate) : Optimizer(learning_rate) {}

void Optim::SGD::update(std::vector<double>& params, const std::vector<double>& grads, double lr){
    for(std::size_t i = 0; i < params.size(); ++i) params[i] -= lr * grads[i];
}
