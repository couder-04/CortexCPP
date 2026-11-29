#include "Optimizer.hpp"
#include <cmath>
#include <stdexcept>
#include <string>

namespace{
    void check_positive(double v, const char* what){
        if(!(v > 0.0)) throw std::invalid_argument(std::string(what) + " must be > 0");
    }
}

// ---------------- Schedules ----------------

Optim::Schedule Optim::constant_lr(double lr){
    check_positive(lr, "constant_lr: lr");
    return [lr](int){ return lr; };
}

Optim::Schedule Optim::exponential_decay(double lr0, double decay_rate, int decay_steps, bool staircase){
    check_positive(lr0, "exponential_decay: lr0");
    if(!(decay_rate > 0.0 && decay_rate <= 1.0)) throw std::invalid_argument("exponential_decay: decay_rate must be in (0, 1]");
    if(decay_steps <= 0) throw std::invalid_argument("exponential_decay: decay_steps must be > 0");
    return [=](int t){
        double e = static_cast<double>(t) / decay_steps;
        if(staircase) e = std::floor(e);
        return lr0 * std::pow(decay_rate, e);
    };
}

Optim::Schedule Optim::exponential_decay_continuous(double lr0, double k){
    check_positive(lr0, "exponential_decay_continuous: lr0");
    if(k < 0.0) throw std::invalid_argument("exponential_decay_continuous: k must be >= 0");
    return [=](int t){ return lr0 * std::exp(-k * t); };
}

Optim::Schedule Optim::step_decay(double lr0, double factor, int every){
    check_positive(lr0, "step_decay: lr0");
    if(!(factor > 0.0 && factor <= 1.0)) throw std::invalid_argument("step_decay: factor must be in (0, 1]");
    if(every <= 0) throw std::invalid_argument("step_decay: every must be > 0");
    return [=](int t){ return lr0 * std::pow(factor, t / every); };
}

Optim::Schedule Optim::inverse_time_decay(double lr0, double k){
    check_positive(lr0, "inverse_time_decay: lr0");
    if(k < 0.0) throw std::invalid_argument("inverse_time_decay: k must be >= 0");
    return [=](int t){ return lr0 / (1.0 + k * t); };
}

// ---------------- Optimizer base ----------------

Optim::Optimizer::Optimizer(double learning_rate) : lr_(learning_rate){
    check_positive(learning_rate, "Optimizer: learning_rate");
}

void Optim::Optimizer::step(std::vector<double>& params, const std::vector<double>& grads){
    if(params.size() != grads.size()){
        throw std::invalid_argument(name() + ": params and grads differ in size ("
            + std::to_string(params.size()) + " vs " + std::to_string(grads.size()) + ")");
    }
    update(params, grads, current_lr());
    ++t_;
}

void Optim::Optimizer::reset(){
    t_ = 0;
    reset_state();
}

void Optim::Optimizer::set_schedule(Schedule s){ schedule_ = std::move(s); }

double Optim::Optimizer::current_lr() const { return schedule_ ? schedule_(t_) : lr_; }

int Optim::Optimizer::steps() const { return t_; }

void Optim::Optimizer::ensure_state(std::vector<double>& state, std::size_t n){
    if(state.empty()) state.assign(n, 0.0);
    else if(state.size() != n){
        throw std::invalid_argument(name() + ": parameter count changed between steps; call reset() first");
    }
}
