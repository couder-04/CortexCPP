#include "Adagrad.hpp"
#include "Adam.hpp"
#include "Momentum.hpp"
#include "Nesterov.hpp"
#include "RMSProp.hpp"
#include "SGD.hpp"
#include <cmath>
#include <functional>
#include <iostream>
#include <memory>
#include <stdexcept>

static int failures = 0;

static void check(const std::string& name, double got, double expected, double tol = 1e-9){
    bool ok = std::fabs(got - expected) <= tol;
    std::cout << (ok ? "[PASS] " : "[FAIL] ") << name << ": got " << got << ", expected " << expected << "\n";
    if(!ok) ++failures;
}

static void check_throws(const std::string& name, const std::function<void()>& fn){
    bool threw = false;
    try{ fn(); } catch(const std::invalid_argument&){ threw = true; }
    std::cout << (threw ? "[PASS] " : "[FAIL] ") << name << " throws invalid_argument\n";
    if(!threw) ++failures;
}

// f(x, y) = 0.5 * (x^2 + 50 y^2): curvature differs 50x between the axes.
static double quad(const std::vector<double>& p){ return 0.5 * (p[0] * p[0] + 50 * p[1] * p[1]); }
static std::vector<double> quad_grad(const std::vector<double>& p){ return {p[0], 50 * p[1]}; }

int main(){
    using namespace Optim;

    std::cout << "--- Learning-rate schedules ---\n";
    check("exponential t=0", exponential_decay(0.1, 0.5, 10)(0), 0.1);
    check("exponential t=10", exponential_decay(0.1, 0.5, 10)(10), 0.05);
    check("exponential t=5 smooth", exponential_decay(0.1, 0.5, 10)(5), 0.1 * std::sqrt(0.5));
    check("exponential t=5 staircase", exponential_decay(0.1, 0.5, 10, true)(5), 0.1);
    check("continuous e^-kt", exponential_decay_continuous(1.0, 0.1)(10), std::exp(-1.0));
    check("step decay t=25", step_decay(1.0, 0.1, 10)(25), 0.01);
    check("inverse time t=4", inverse_time_decay(1.0, 0.25)(4), 0.5);
    SGD sched(0.1);
    sched.set_schedule(exponential_decay(0.1, 0.5));
    std::vector<double> p1 = {0.0};
    sched.step(p1, {1.0});   // lr 0.1
    sched.step(p1, {1.0});   // lr 0.05
    check("SGD follows the schedule", p1[0], -0.15);
    check("current_lr after 2 steps", sched.current_lr(), 0.025);

    std::cout << "\n--- SGD and momentum ---\n";
    SGD sgd(0.1);
    std::vector<double> ps = {1.0, 2.0};
    sgd.step(ps, {1.0, -1.0});
    check("SGD step [0]", ps[0], 0.9);
    check("SGD step [1]", ps[1], 2.1);

    Momentum mom(0.1, 0.9);
    std::vector<double> pm = {0.0};
    mom.step(pm, {1.0});                 // v = -0.1
    check("momentum step 1", pm[0], -0.1);
    mom.step(pm, {1.0});                 // v = 0.9*-0.1 - 0.1 = -0.19
    check("momentum step 2", pm[0], -0.29);
    check("momentum velocity", mom.velocity()[0], -0.19);

    std::cout << "\n--- Sutskever momentum schedule ---\n";
    check("beta t=0", sutskever_beta(0, 0.999), 0.5);
    check("beta t=249", sutskever_beta(249, 0.999), 0.5);
    check("beta t=250", sutskever_beta(250, 0.999), 0.75);
    check("beta t=500", sutskever_beta(500, 0.999), 1.0 - 1.0 / 6.0);
    check("beta t=750", sutskever_beta(750, 0.999), 0.875);
    check("capped at beta_max=0.9", sutskever_beta(100000, 0.9), 0.9);
    check("beta_max=0 disables momentum", sutskever_beta(1000, 0.0), 0.0);
    Momentum ms(0.1);
    ms.use_sutskever_schedule(0.99);
    check("Momentum uses schedule", ms.beta_at(260), 0.75);

    std::cout << "\n--- Nesterov ---\n";
    // Reference: textbook NAG, gradient at the look-ahead point, with the Sutskever schedule.
    for(bool scheduled : {false, true}){
        Nesterov nag(0.01, 0.9);
        if(scheduled) nag.use_sutskever_schedule(0.99);
        std::vector<double> phi = {3.0, 1.0};       // look-ahead params the class steps
        std::vector<double> theta = {3.0, 1.0}, v = {0.0, 0.0};
        for(int t = 0; t < 600; ++t){
            double beta = nag.beta_at(t);
            std::vector<double> look = {theta[0] + beta * v[0], theta[1] + beta * v[1]};
            std::vector<double> g = quad_grad(look);
            for(int i = 0; i < 2; ++i){ v[i] = beta * v[i] - 0.01 * g[i]; theta[i] += v[i]; }
            nag.step(phi, quad_grad(phi));
        }
        std::vector<double> got = nag.true_params(phi);
        std::string tag = scheduled ? " (Sutskever schedule)" : " (fixed beta)";
        check("NAG matches textbook x" + tag, got[0], theta[0], 1e-12);
        check("NAG matches textbook y" + tag, got[1], theta[1], 1e-12);
    }

    std::cout << "\n--- Adagrad / RMSProp ---\n";
    Adagrad ada(0.1);
    std::vector<double> pa = {0.0, 0.0};
    ada.step(pa, {4.0, -0.01});
    check("Adagrad first step is lr*sign(g) [0]", pa[0], -0.1, 1e-6);
    check("Adagrad first step is lr*sign(g) [1]", pa[1], 0.1, 1e-5);
    ada.step(pa, {4.0, 0.0});
    check("Adagrad second step shrinks: lr*4/sqrt(32)", pa[0], -0.1 - 0.1 * 4.0 / std::sqrt(32.0), 1e-6);

    RMSProp rms(0.01, 0.9);
    std::vector<double> pr = {0.0};
    rms.step(pr, {2.0});
    check("RMSProp first step", pr[0], -0.01 * 2.0 / std::sqrt(0.1 * 4.0), 1e-8);

    std::cout << "\n--- Adam and bias correction ---\n";
    Adam adam(0.01);
    std::vector<double> pd = {0.0};
    adam.step(pd, {3.0});
    // With correction m_hat = g, v_hat = g^2, so the first step is lr * sign(g).
    check("Adam first step = lr", pd[0], -0.01, 1e-8);
    check("first moment m = (1-b1) g", adam.first_moment()[0], 0.3, 1e-12);
    check("second moment v = (1-b2) g^2", adam.second_moment()[0], 0.009, 1e-12);

    Adam raw(0.01, 0.9, 0.999, 1e-8, false);
    std::vector<double> pn = {0.0};
    raw.step(pn, {3.0});
    // Without correction: 0.1 g / sqrt(0.001 g^2) = 0.1 / sqrt(0.001) ~ 3.16 times larger
    check("no bias correction: first step", pn[0], -0.01 * 0.1 / std::sqrt(0.001), 1e-8);

    std::cout << "\n--- All optimizers minimise an ill-conditioned quadratic ---\n";
    std::vector<std::unique_ptr<Optimizer>> opts;
    opts.emplace_back(new SGD(0.03));
    opts.emplace_back(new Momentum(0.01, 0.9));
    opts.emplace_back(new Nesterov(0.01, 0.9));
    opts.emplace_back(new Adagrad(0.5));
    opts.emplace_back(new RMSProp(0.01));
    opts.back()->set_schedule(exponential_decay(0.01, 0.998)); // see the RMSProp note below
    opts.emplace_back(new Adam(0.05));
    for(auto& o : opts){
        std::vector<double> p = {3.0, 1.0};
        double start = quad(p);
        for(int t = 0; t < 2000; ++t) o->step(p, quad_grad(p));
        check(o->name() + " reaches the minimum", quad(p) < 1e-6 * start ? 1 : 0, 1);
    }

    // RMSProp's step is ~lr * g/|g| near the optimum, so with a constant rate it keeps
    // bouncing around the minimum at roughly lr/2 instead of settling. A decaying rate fixes it.
    {
        RMSProp flat(0.01);
        std::vector<double> p = {3.0, 1.0};
        for(int t = 0; t < 2000; ++t) flat.step(p, quad_grad(p));
        check("RMSProp constant lr: stuck within lr of the minimum",
              (std::fabs(p[0]) <= 0.01 && std::fabs(p[0]) > 1e-3) ? 1 : 0, 1);
    }

    std::cout << "\n--- Errors and reset ---\n";
    check_throws("size mismatch", []{ SGD s; std::vector<double> p = {1}; s.step(p, {1, 2}); });
    check_throws("param count changes", []{
        Adam a; std::vector<double> p = {1}; a.step(p, {1});
        std::vector<double> q = {1, 2}; a.step(q, {1, 1});
    });
    check_throws("beta >= 1", []{ Momentum m(0.1, 1.0); });
    check_throws("negative learning rate", []{ SGD s(-0.1); });
    Adam ar(0.01);
    std::vector<double> pq = {0.0};
    ar.step(pq, {1.0});
    ar.reset();
    check("reset clears step count", ar.steps(), 0);
    std::vector<double> pq2 = {0.0, 0.0};
    ar.step(pq2, {1.0, 1.0}); // new size is fine after reset
    check("after reset, first step is lr again", pq2[0], -0.01, 1e-8);

    std::cout << "\n" << (failures == 0 ? "All optimizer tests passed." : "Some optimizer tests FAILED.")
              << " (" << failures << " failures)\n";
    return failures == 0 ? 0 : 1;
}
