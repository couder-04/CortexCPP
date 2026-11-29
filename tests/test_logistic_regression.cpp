#include "LogisticRegression.hpp"
#include "LinearRegression.hpp"
#include "Tensor.hpp"
#include <cmath>
#include <functional>
#include <iostream>
#include <stdexcept>

static int failures = 0;

static void check(const char* name, double got, double expected, double tol = 1e-6){
    bool ok = std::fabs(got - expected) <= tol;
    std::cout << (ok ? "[PASS] " : "[FAIL] ") << name << ": got " << got << ", expected " << expected << "\n";
    if(!ok) ++failures;
}

static void check_throws(const char* name, const std::function<void()>& fn){
    bool threw = false;
    try{ fn(); } catch(const std::invalid_argument&){ threw = true; }
    std::cout << (threw ? "[PASS] " : "[FAIL] ") << name << " throws invalid_argument\n";
    if(!threw) ++failures;
}

static Tensor design(const std::vector<std::vector<float>>& rows){
    Tensor f({static_cast<int>(rows.size()), static_cast<int>(rows[0].size())});
    for(int i = 0; i < (int)rows.size(); ++i)
        for(int j = 0; j < (int)rows[0].size(); ++j) f.at({i, j}) = rows[i][j];
    return LinearRegression::add_bias_column(f);
}

int main(){
    namespace LG = LogisticRegression;

    std::cout << "--- Sigmoid ---\n";
    check("sigmoid(0)", LG::sigmoid(0.0), 0.5);
    check("sigmoid(2)", LG::sigmoid(2.0), 1.0 / (1.0 + std::exp(-2.0)));
    check("sigmoid(-z) = 1 - sigmoid(z)", LG::sigmoid(-1.7), 1.0 - LG::sigmoid(1.7), 1e-12);
    check("sigmoid(800) no overflow", LG::sigmoid(800.0), 1.0);
    check("sigmoid(-800) no overflow", LG::sigmoid(-800.0), 0.0);
    check("logit(sigmoid(1.3))", LG::logit(LG::sigmoid(1.3)), 1.3, 1e-12);
    check_throws("logit(1)", []{ LG::logit(1.0); });

    std::cout << "\n--- Binary fit ---\n";
    // Overlapping classes, so the best theta is finite.
    Tensor Xb = design({{-3}, {-2}, {-1}, {-0.5f}, {0.5f}, {1}, {2}, {3}});
    std::vector<int> yb = {0, 0, 0, 1, 0, 1, 1, 1};
    LinearRegression::GDOptions opt;
    opt.learning_rate = 0.5;
    opt.max_iters = 200000;
    opt.tolerance = 1e-14;
    LG::BinaryResult fit = LG::fit_binary(Xb, yb, opt);
    check("converged", fit.converged ? 1 : 0, 1);
    check("starting loss is ln 2", fit.cost_history.front(), std::log(2.0), 1e-12);
    // At the optimum the gradient is zero; check with finite differences of the loss.
    for(int j = 0; j < 2; ++j){
        std::vector<double> up = fit.theta, dn = fit.theta;
        up[j] += 1e-5; dn[j] -= 1e-5;
        double g = (LG::binary_cross_entropy(Xb, yb, up) - LG::binary_cross_entropy(Xb, yb, dn)) / 2e-5;
        check("gradient ~ 0 at optimum", g, 0.0, 1e-6);
    }
    check("slope is positive", fit.theta[1] > 0 ? 1 : 0, 1);
    check("accuracy at 0.5", LG::accuracy(yb, LG::predict_class(Xb, fit.theta)), 6.0 / 8.0);
    check_throws("label 2 in binary", [&]{ LG::fit_binary(Xb, {0, 0, 0, 1, 0, 1, 1, 2}, opt); });

    std::cout << "\n--- Thresholds ---\n";
    std::vector<int> yt = {1, 1, 0, 0};
    std::vector<double> pt = {0.9, 0.4, 0.6, 0.1};
    LG::Confusion c5 = LG::confusion_at(yt, pt, 0.5);
    check("t=0.5 tp", c5.tp, 1); check("t=0.5 fn", c5.fn, 1);
    check("t=0.5 fp", c5.fp, 1); check("t=0.5 tn", c5.tn, 1);
    check("t=0.5 precision", c5.precision(), 0.5);
    LG::Confusion c3 = LG::confusion_at(yt, pt, 0.3);
    check("t=0.3 recall", c3.recall(), 1.0);
    check("t=0.3 precision", c3.precision(), 2.0 / 3.0);
    check("t=0.3 fpr", c3.fpr(), 0.5);
    check("t=0.95 nothing positive, precision 0", LG::confusion_at(yt, pt, 0.95).precision(), 0.0);
    check("best F1 threshold", LG::best_f1_threshold(yt, pt, {0.3, 0.5, 0.7}), 0.3);
    // Lower threshold never loses recall
    auto sweep = LG::threshold_sweep(yb, LG::predict_proba(Xb, fit.theta), {0.1, 0.3, 0.5, 0.7, 0.9});
    bool monotone = true;
    for(std::size_t i = 1; i < sweep.size(); ++i) if(sweep[i].c.recall() > sweep[i - 1].c.recall()) monotone = false;
    check("recall falls as threshold rises", monotone ? 1 : 0, 1);

    std::cout << "\n--- Class boundary ---\n";
    std::vector<double> th = {1.0, 2.0, 4.0};
    for(double t : {0.3, 0.5, 0.8}){
        double x2 = LG::boundary_x2(th, 0.7, t);
        check("p on boundary == threshold", LG::sigmoid(LG::decision_value(th, {1.0, 0.7, x2})), t, 1e-12);
    }
    check("boundary at t=0.5", LG::boundary_x2(th, 1.0), -0.75);
    check_throws("vertical boundary", []{ LG::boundary_x2({1.0, 2.0, 0.0}, 0.0); });

    std::cout << "\n--- Multiclass ---\n";
    // Three separated clusters around (0,0), (4,0), (2,4)
    std::vector<std::vector<float>> pts;
    std::vector<int> labels;
    float centers[3][2] = {{0, 0}, {4, 0}, {2, 4}};
    float offs[5][2] = {{0, 0}, {0.5f, 0.3f}, {-0.4f, 0.5f}, {0.3f, -0.5f}, {-0.5f, -0.3f}};
    for(int c = 0; c < 3; ++c)
        for(auto& o : offs){ pts.push_back({centers[c][0] + o[0], centers[c][1] + o[1]}); labels.push_back(c); }
    Tensor Xm = design(pts);

    LinearRegression::GDOptions mopt;
    mopt.learning_rate = 0.1;
    mopt.max_iters = 5000;
    auto ovr = LG::fit_one_vs_rest(Xm, labels, 3, mopt);
    check("one-vs-rest models", ovr.size(), 3);
    check("one-vs-rest accuracy", LG::accuracy(labels, LG::predict_one_vs_rest(Xm, ovr)), 1.0);

    LG::SoftmaxResult sm = LG::fit_softmax(Xm, labels, 3, mopt);
    check("softmax accuracy", LG::accuracy(labels, LG::predict_softmax(Xm, sm.theta)), 1.0);
    check("softmax starting loss is ln 3", sm.cost_history.front(), std::log(3.0), 1e-12);
    auto probs = LG::predict_proba_softmax(Xm, sm.theta);
    check("softmax probabilities sum to 1", probs[7][0] + probs[7][1] + probs[7][2], 1.0, 1e-12);
    double x2 = LG::pairwise_boundary_x2(sm.theta[0], sm.theta[1], 2.0);
    check("scores tie on pairwise boundary",
          LG::decision_value(sm.theta[0], {1, 2.0, x2}) - LG::decision_value(sm.theta[1], {1, 2.0, x2}), 0.0, 1e-9);
    check_throws("label out of range", [&]{ LG::fit_softmax(Xm, std::vector<int>(15, 3), 3, mopt); });

    std::cout << "\n" << (failures == 0 ? "All logistic regression tests passed." : "Some logistic regression tests FAILED.")
              << " (" << failures << " failures)\n";
    return failures == 0 ? 0 : 1;
}
