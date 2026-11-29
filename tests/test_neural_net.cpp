#include "Activations.hpp"
#include "Adam.hpp"
#include "BiasVariance.hpp"
#include "Losses.hpp"
#include "NeuralNet.hpp"
#include "SGD.hpp"
#include <cmath>
#include <functional>
#include <iostream>
#include <stdexcept>

static int failures = 0;

static void check(const std::string& name, double got, double expected, double tol = 1e-6){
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

static Tensor make(const std::vector<std::vector<float>>& rows){
    Tensor t({(int)rows.size(), (int)rows[0].size()});
    for(int i = 0; i < (int)rows.size(); ++i)
        for(int j = 0; j < (int)rows[0].size(); ++j) t.at({i, j}) = rows[i][j];
    return t;
}

// Largest relative difference between backprop and central finite differences.
static double grad_check(NeuralNet& net, const Tensor& X, const Tensor& Y, const Losses::Loss& loss){
    std::vector<double> g;
    net.gradients(X, Y, loss, g);
    auto& p = net.parameters();
    double worst = 0.0;
    for(std::size_t i = 0; i < p.size(); ++i){
        double old = p[i], h = 1e-6;
        p[i] = old + h; double up = net.loss(X, Y, loss);
        p[i] = old - h; double dn = net.loss(X, Y, loss);
        p[i] = old;
        double num = (up - dn) / (2 * h);
        double diff = std::fabs(num - g[i]);
        // Below ~1e-9 the finite difference itself is rounding noise (loss ~1e-16 / h ~1e-6),
        // so a relative error on a near-zero gradient would mean nothing.
        if(diff < 1e-9) continue;
        double rel = diff / (std::fabs(num) + std::fabs(g[i]));
        worst = std::max(worst, rel);
    }
    return worst;
}

int main(){
    using A = Activations::Kind;
    using L = Losses::Kind;

    std::cout << "--- Activations ---\n";
    check("sigmoid(0)", Activations::sigmoid(0), 0.5);
    check("tanh(0.5)", Activations::tanh(0.5), std::tanh(0.5));
    check("relu(-2)", Activations::relu(-2), 0.0);
    check("relu(3)", Activations::relu(3), 3.0);
    for(A k : {A::Sigmoid, A::Tanh, A::ReLU, A::Identity}){
        for(double z : {-1.3, 0.4, 2.1}){
            double num = (Activations::apply(k, z + 1e-6) - Activations::apply(k, z - 1e-6)) / 2e-6;
            check(Activations::name(k) + "' matches finite difference", Activations::derivative(k, z), num, 1e-6);
        }
    }
    auto sm = Activations::softmax({1.0, 2.0, 3.0});
    check("softmax sums to 1", sm[0] + sm[1] + sm[2], 1.0, 1e-12);
    check("softmax shift-invariant", Activations::softmax({1001.0, 1002.0, 1003.0})[2], sm[2], 1e-12);
    check_throws("elementwise softmax", []{ Activations::apply(A::Softmax, 1.0); });

    std::cout << "\n--- Losses (hand values) ---\n";
    std::vector<double> y = {1, 2, 3}, yh = {2, 2, 5};
    check("MAE", Losses::mae(y, yh), 1.0);
    check("MSE", Losses::mse(y, yh), 5.0 / 3.0);
    check("Huber delta=1", Losses::huber(y, yh, 1.0), (0.5 + 0 + 1.5) / 3.0);
    check("Huber big delta == MSE/2", Losses::huber(y, yh, 100.0), Losses::mse(y, yh) / 2.0);
    check("Hinge", Losses::hinge({1, -1, 1}, {2, 0.5, 0.2}), (0 + 1.5 + 0.8) / 3.0);
    check("BCE", Losses::binary_cross_entropy({1, 0}, {0.8, 0.4}), -(std::log(0.8) + std::log(0.6)) / 2.0);
    check("CE one-hot", Losses::cross_entropy({0, 1, 0, 0, 0, 1}, {0.2, 0.7, 0.1, 0.1, 0.1, 0.8}, 3),
          -(std::log(0.7) + std::log(0.8)) / 2.0);
    check("BCE at p=0 is finite", std::isfinite(Losses::binary_cross_entropy({1}, {0.0})) ? 1 : 0, 1);
    check_throws("hinge label 0", []{ Losses::hinge({0}, {1}); });

    std::cout << "\n--- Loss gradients vs finite differences ---\n";
    struct Case{ Losses::Loss loss; std::vector<double> y, yhat; int classes; };
    std::vector<Case> cases = {
        {L::MAE, {1, 2, 3}, {1.5, 1.2, 3.7}, 1},
        {L::MSE, {1, 2, 3}, {1.5, 1.2, 3.7}, 1},
        {{L::Huber, 0.5}, {1, 2, 3}, {1.2, 0.9, 3.7}, 1},
        {L::Hinge, {1, -1, 1}, {0.3, 0.2, -0.4}, 1},
        {L::BinaryCrossEntropy, {1, 0, 1}, {0.7, 0.2, 0.4}, 1},
        {L::CrossEntropy, {0, 1, 0, 1, 0, 0}, {0.2, 0.5, 0.3, 0.6, 0.3, 0.1}, 3},
    };
    for(auto& c : cases){
        auto g = Losses::gradient(c.loss, c.y, c.yhat, c.classes);
        double worst = 0.0;
        for(std::size_t i = 0; i < c.yhat.size(); ++i){
            auto up = c.yhat, dn = c.yhat;
            up[i] += 1e-6; dn[i] -= 1e-6;
            double num = (Losses::value(c.loss, c.y, up, c.classes) - Losses::value(c.loss, c.y, dn, c.classes)) / 2e-6;
            worst = std::max(worst, std::fabs(num - g[i]));
        }
        check(Losses::name(c.loss.kind) + " gradient", worst, 0.0, 1e-6);
    }

    std::cout << "\n--- Backprop gradient check (every parameter) ---\n";
    Tensor X = make({{0.5f, -1.2f}, {1.5f, 0.3f}, {-0.7f, 0.8f}, {0.1f, -0.4f}});
    Tensor Yreg = make({{0.3f}, {-1.0f}, {0.8f}, {0.1f}});
    Tensor Ybin = make({{1}, {0}, {1}, {0}});
    Tensor Ypm  = make({{1}, {-1}, {1}, {-1}});
    Tensor Yoh  = make({{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0, 1, 0}});
    struct NetCase{ std::string label; std::vector<A> acts; int out; Losses::Loss loss; const Tensor* Y; };
    std::vector<NetCase> nets = {
        {"tanh -> sigmoid, BCE (fused)",       {A::Tanh, A::Sigmoid},          1, L::BinaryCrossEntropy, &Ybin},
        {"relu -> relu -> identity, MSE",      {A::ReLU, A::ReLU, A::Identity}, 1, L::MSE,               &Yreg},
        {"sigmoid -> identity, Huber",         {A::Sigmoid, A::Identity},      1, {L::Huber, 0.5},       &Yreg},
        {"tanh -> identity, MAE",              {A::Tanh, A::Identity},         1, L::MAE,                &Yreg},
        {"tanh -> identity, hinge",            {A::Tanh, A::Identity},         1, L::Hinge,              &Ypm},
        {"tanh -> softmax, cross-entropy (fused)", {A::Tanh, A::Softmax},      3, L::CrossEntropy,       &Yoh},
        {"tanh -> softmax, MSE (Jacobian)",    {A::Tanh, A::Softmax},          3, L::MSE,                &Yoh},
    };
    for(auto& c : nets){
        std::vector<int> sizes = {2};
        for(std::size_t l = 0; l + 1 < c.acts.size(); ++l) sizes.push_back(5);
        sizes.push_back(c.out);
        NeuralNet net(sizes, c.acts, 3);
        // Biases start at 0, so a sample whose ReLUs are all off feeds exactly z = 0 into the
        // next layer: the ReLU kink, where the derivative isn't defined and finite differences
        // disagree with relu'(0) = 0. Shifting every parameter moves pre-activations off it.
        for(double& p : net.parameters()) p += 0.05;
        check(c.label, grad_check(net, X, *c.Y, c.loss), 0.0, 1e-5);
    }

    std::cout << "\n--- Training ---\n";
    // XOR is not linearly separable; it needs the hidden layer.
    Tensor Xx = make({{0, 0}, {0, 1}, {1, 0}, {1, 1}});
    Tensor Yx = make({{0}, {1}, {1}, {0}});
    NeuralNet xnet({2, 4, 1}, {A::Tanh, A::Sigmoid}, 1);
    Optim::Adam adam(0.05);
    auto hist = xnet.train(Xx, Yx, L::BinaryCrossEntropy, adam, 1000);
    check("XOR loss falls below 0.05", hist.back() < 0.05 ? 1 : 0, 1);
    auto out = xnet.predict(Xx);
    int correct = 0;
    for(int i = 0; i < 4; ++i) correct += (out[i][0] >= 0.5) == (Yx.at({i, 0}) == 1);
    check("XOR all 4 correct", correct, 4);

    // Fit y = sin(3x) with MSE and mini-batches of 8.
    std::vector<std::vector<float>> xs, ys;
    for(int i = 0; i < 40; ++i){ float x = -1 + 2.0f * i / 39; xs.push_back({x}); ys.push_back({std::sin(3 * x)}); }
    Tensor Xs = make(xs), Ys = make(ys);
    NeuralNet snet({1, 16, 1}, {A::Tanh, A::Identity}, 2);
    Optim::Adam adam2(0.01);
    auto sh = snet.train(Xs, Ys, L::MSE, adam2, 1500, 8);
    check("sin(3x) MSE below 0.005", sh.back() < 0.005 ? 1 : 0, 1);

    NeuralNet pnet({3, 4, 2}, {A::ReLU, A::Softmax});
    check("parameter count", pnet.parameter_count(), 3 * 4 + 4 + 4 * 2 + 2);
    check_throws("softmax in a hidden layer", []{ NeuralNet n({2, 3, 1}, {A::Softmax, A::Identity}); });
    check_throws("wrong activation count", []{ NeuralNet n({2, 3, 1}, {A::Tanh}); });
    check_throws("CE without softmax", [&]{
        NeuralNet n({2, 3}, {A::Sigmoid}); std::vector<double> g; n.gradients(X, Yoh, L::CrossEntropy, g);
    });

    std::cout << "\n--- Bias-variance ---\n";
    // Two rounds, two points: means {2,4} vs truth {2,2} -> bias^2 = 2, variance = 1.
    std::vector<std::vector<double>> preds = {{1, 3}, {3, 5}};
    auto d = BiasVariance::decompose(preds, {2, 2}, 0.25);
    check("bias^2", d.bias_squared, 2.0);
    check("variance", d.variance, 1.0);
    check("expected error", d.expected_error, 3.25);
    check("bias^2 + variance == MSE vs truth", BiasVariance::mse_vs_truth(preds, {2, 2}), 3.0);

    auto f = [](double x){ return std::sin(M_PI * x); };
    std::vector<double> xt;
    for(int i = 0; i < 50; ++i) xt.push_back(-0.95 + 1.9 * i / 49);
    auto low  = BiasVariance::polynomial_experiment(1, 30, 200, 0.3, xt, f);
    auto mid  = BiasVariance::polynomial_experiment(5, 30, 200, 0.3, xt, f);
    auto high = BiasVariance::polynomial_experiment(15, 30, 200, 0.3, xt, f);
    check("degree 1 has more bias than degree 5", low.d.bias_squared > mid.d.bias_squared ? 1 : 0, 1);
    check("degree 15 has more variance than degree 5", high.d.variance > mid.d.variance ? 1 : 0, 1);
    check("train error keeps falling with degree", high.train_mse < mid.train_mse ? 1 : 0, 1);
    check("test error is lowest in the middle",
          (mid.test_mse < low.test_mse && mid.test_mse < high.test_mse) ? 1 : 0, 1);
    check("measured test MSE ~ bias^2 + variance + noise", mid.test_mse / mid.d.expected_error, 1.0, 0.05);
    check_throws("degree too high for n_train", [&]{ BiasVariance::polynomial_experiment(30, 20, 5, 0.1, xt, f); });

    std::cout << "\n" << (failures == 0 ? "All neural net tests passed." : "Some neural net tests FAILED.")
              << " (" << failures << " failures)\n";
    return failures == 0 ? 0 : 1;
}
