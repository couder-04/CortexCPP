#include "Adagrad.hpp"
#include <cmath>
#include <stdexcept>

Optim::Adagrad::Adagrad(double learning_rate, double eps) : Optimizer(learning_rate), eps_(eps){
    if(!(eps > 0.0)) throw std::invalid_argument("Adagrad: eps must be > 0");
}

void Optim::Adagrad::update(std::vector<double>& params, const std::vector<double>& grads, double lr){
    ensure_state(G_, params.size());
    for(std::size_t i = 0; i < params.size(); ++i){
        G_[i] += grads[i] * grads[i];
        params[i] -= lr * grads[i] / (std::sqrt(G_[i]) + eps_);
    }
}
