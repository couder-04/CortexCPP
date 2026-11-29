#pragma once
#include <functional>
#include <string>
#include <vector>

// Gradient-based optimizers that work on a flat parameter vector.
//
// Usage:
//     Optim::Adam opt(0.001);
//     for(...){ grads = compute_gradients(params); opt.step(params, grads); }
//
// Every optimizer can take a learning-rate schedule. Without one the rate is constant.
// The step counter t starts at 0 and goes up by one per step().

namespace Optim{

    // ---- Learning-rate schedules: lr as a function of step t ----
    using Schedule = std::function<double(int t)>;

    Schedule constant_lr(double lr);
    // Exponential decay  lr_t = lr0 * decay_rate^(t / decay_steps).
    // With staircase = true the exponent is floored, so the rate drops in steps.
    Schedule exponential_decay(double lr0, double decay_rate, int decay_steps = 1, bool staircase = false);
    // Continuous form  lr_t = lr0 * e^(-k t)
    Schedule exponential_decay_continuous(double lr0, double k);
    // lr_t = lr0 * factor^floor(t / every)
    Schedule step_decay(double lr0, double factor, int every);
    // lr_t = lr0 / (1 + k t)
    Schedule inverse_time_decay(double lr0, double k);

    class Optimizer{
        public:
            explicit Optimizer(double learning_rate);
            virtual ~Optimizer() = default;

            // params -= (optimizer's update). Sizes must match and stay the same between steps.
            void step(std::vector<double>& params, const std::vector<double>& grads);

            // Clears the optimizer's memory (velocity, squared-gradient sums, ...) and t.
            void reset();

            // Overrides the constant learning rate. The schedule receives t.
            void set_schedule(Schedule s);
            double current_lr() const;   // the rate the next step() will use
            int steps() const;           // number of step() calls so far

            virtual std::string name() const = 0;

        protected:
            // Called by step() with the learning rate for this step. t_ is the 0-based step index.
            virtual void update(std::vector<double>& params, const std::vector<double>& grads, double lr) = 0;
            virtual void reset_state() {}
            // Sizes a state buffer to n zeros on the first step; throws if n changes later.
            void ensure_state(std::vector<double>& state, std::size_t n);

            int t_ = 0;

        private:
            double lr_;
            Schedule schedule_;
    };
}
