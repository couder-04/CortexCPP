#include "RMSProp.hpp"
#include <cmath>
#include <stdexcept>

Optim::RMSProp::RMSProp(double learning_rate, double rho, double eps)
    : Optimizer(learning_rate), rho_(rho), eps_(eps){
    if(!(rho >= 0.0 && rho < 1.0)) throw std::invalid_argument("RMSProp: rho must be in [0, 1)");
    if(!(eps > 0.0)) throw std::invalid_argument("RMSProp: eps must be > 0");
}

void Optim::RMSProp::update(std::vector<double>& params, const std::vector<double>& grads, double lr){
    ensure_state(E_, params.size());
    for(std::size_t i = 0; i < params.size(); ++i){
        E_[i] = rho_ * E_[i] + (1.0 - rho_) * grads[i] * grads[i];
        params[i] -= lr * grads[i] / (std::sqrt(E_[i]) + eps_);
    }
}
