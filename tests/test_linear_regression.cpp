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

int main(){
    namespace LR = LinearRegression;

    // Hand-worked data set:
    //   x = 1..5, y = {2,4,5,4,5}
    //   mean x = 3, mean y = 4
    //   cov(x,y) = 6/5, var(x) = 10/5  ->  theta1 = 0.6, theta0 = 4 - 0.6*3 = 2.2
    //   yhat = {2.8,3.4,4.0,4.6,5.2}
    //   SS_res = 0.64+0.36+1+0.36+0.04 = 2.4,  SS_tot = 4+0+1+0+1 = 6,  R^2 = 0.6
    std::vector<float> x = {1, 2, 3, 4, 5};
    std::vector<float> y = {2, 4, 5, 4, 5};

    std::cout << "--- Part 1: one variable (cov / var) ---\n";
    check("mean(x)", LR::mean(x), 3.0);
    check("variance(x)", LR::variance(x), 2.0);
    check("covariance(x,y)", LR::covariance(x, y), 1.2);
    LR::SimpleModel m = LR::fit_simple(x, y);
    check("theta1 (slope)", m.theta1, 0.6);
    check("theta0 (intercept)", m.theta0, 2.2);
    check("predict(x=6)", LR::predict(m, 6.0), 5.8);
    check_throws("constant x", []{ LR::fit_simple({3, 3, 3}, {1, 2, 3}); });
    check_throws("size mismatch", []{ LR::fit_simple({1, 2}, {1}); });

    std::cout << "\n--- Part 2: R^2 and its parts ---\n";
    std::vector<double> yhat = LR::predict(m, x);
    check("SS_res", LR::ss_res(y, yhat), 2.4);
    check("SS_tot", LR::ss_tot(y), 6.0);
    check("R^2", LR::r2_score(y, yhat), 0.6);
    check("R^2 perfect fit", LR::r2_score({1, 2, 3}, {1, 2, 3}), 1.0);
    // Predicting the mean every time scores exactly 0
    check("R^2 mean predictor", LR::r2_score(y, {4, 4, 4, 4, 4}), 0.0);
    // A model worse than the mean goes negative
    check("R^2 worse than mean", LR::r2_score({1, 2, 3}, {3, 2, 1}), 1.0 - 8.0 / 2.0);
    check_throws("R^2 constant y", []{ LR::r2_score({5, 5, 5}, {5, 5, 5}); });

    std::cout << "\n--- Part 3: n x (k+1) design matrix, normal equations ---\n";
    // Same 1-variable data through the matrix path must give the same thetas.
    Tensor x_feat({5, 1});
    for(int i = 0; i < 5; ++i) x_feat.at({i, 0}) = x[i];
    Tensor X1 = LR::add_bias_column(x_feat);
    check("design matrix shape rows", X1.get_shape()[0], 5);
    check("design matrix shape cols (k+1)", X1.get_shape()[1], 2);
    check("bias column is 1", X1.at({3, 0}), 1.0);
    std::vector<double> th1 = LR::fit_normal_equation(X1, y);
    check("theta[0] matches cov/var", th1[0], m.theta0, 1e-9);
    check("theta[1] matches cov/var", th1[1], m.theta1, 1e-9);

    // Two variables, exact plane y = 1 + 2*x1 + 3*x2
    float pts[6][2] = {{0, 0}, {1, 0}, {0, 1}, {1, 1}, {2, 1}, {1, 3}};
    Tensor feats({6, 2});
    std::vector<float> y2(6);
    for(int i = 0; i < 6; ++i){
        feats.at({i, 0}) = pts[i][0];
        feats.at({i, 1}) = pts[i][1];
        y2[i] = 1 + 2 * pts[i][0] + 3 * pts[i][1];
    }
    Tensor X2 = LR::add_bias_column(feats);
    std::vector<double> th2 = LR::fit_normal_equation(X2, y2);
    check("plane theta[0]", th2[0], 1.0, 1e-9);
    check("plane theta[1]", th2[1], 2.0, 1e-9);
    check("plane theta[2]", th2[2], 3.0, 1e-9);
    check("plane R^2", LR::r2_score(y2, LR::predict(X2, th2)), 1.0, 1e-9);

    // Noisy data: least squares must beat any nudged theta (it is the minimum of SS_res).
    std::vector<float> y3 = {1.1f, 2.9f, 4.2f, 5.8f, 7.1f, 11.3f};
    std::vector<double> th3 = LR::fit_normal_equation(X2, y3);
    double best = LR::ss_res(y3, LR::predict(X2, th3));
    bool is_min = true;
    for(int j = 0; j < 3; ++j){
        for(double eps : {-0.01, 0.01}){
            std::vector<double> t = th3;
            t[j] += eps;
            if(LR::ss_res(y3, LR::predict(X2, t)) < best) is_min = false;
        }
    }
    check("noisy fit is the SS_res minimum", is_min ? 1 : 0, 1);

    std::cout << "\n--- Part 3b: explicit theta = (X^T X)^-1 X^T Y ---\n";
    std::vector<double> inv1 = LR::fit_normal_equation_inverse(X1, y);
    check("1-var theta[0] via inverse", inv1[0], 2.2, 1e-9);
    check("1-var theta[1] via inverse", inv1[1], 0.6, 1e-9);
    std::vector<double> inv2 = LR::fit_normal_equation_inverse(X2, y2);
    check("plane theta[0] via inverse", inv2[0], 1.0, 1e-9);
    check("plane theta[1] via inverse", inv2[1], 2.0, 1e-9);
    check("plane theta[2] via inverse", inv2[2], 3.0, 1e-9);
    std::vector<double> inv3 = LR::fit_normal_equation_inverse(X2, y3);
    for(int j = 0; j < 3; ++j) check("noisy: inverse form == solve form", inv3[j], th3[j], 1e-9);

    // Matrix helpers
    Tensor A({2, 3});
    float av[2][3] = {{1, 2, 3}, {4, 5, 6}};
    for(int r = 0; r < 2; ++r) for(int c = 0; c < 3; ++c) A.at({r, c}) = av[r][c];
    Tensor At = LR::transpose(A);
    check("transpose shape {3,2} rows", At.get_shape()[0], 3);
    check("transpose value [2][1]", At.at({2, 1}), 6.0);
    Tensor AAt = LR::matmul(A, At); // [[14,32],[32,77]]
    check("matmul [0][0]", AAt.at({0, 0}), 14.0);
    check("matmul [0][1]", AAt.at({0, 1}), 32.0);
    check("matmul [1][1]", AAt.at({1, 1}), 77.0);
    Tensor M({2, 2});
    M.at({0, 0}) = 4; M.at({0, 1}) = 7; M.at({1, 0}) = 2; M.at({1, 1}) = 6; // det = 10
    Tensor Minv = LR::inverse(M);
    check("inverse [0][0]", Minv.at({0, 0}), 0.6, 1e-6);
    check("inverse [0][1]", Minv.at({0, 1}), -0.7, 1e-6);
    check("inverse [1][0]", Minv.at({1, 0}), -0.2, 1e-6);
    check("inverse [1][1]", Minv.at({1, 1}), 0.4, 1e-6);
    Tensor I = LR::matmul(M, Minv);
    check("M * M^-1 = I [0][0]", I.at({0, 0}), 1.0, 1e-6);
    check("M * M^-1 = I [0][1]", I.at({0, 1}), 0.0, 1e-6);
    check_throws("matmul shape mismatch", [&]{ LR::matmul(A, A); });
    check_throws("inverse non-square", [&]{ LR::inverse(A); });

    std::cout << "\n--- Part 4: gradient descent ---\n";
    LR::GDOptions opt;
    opt.learning_rate = 0.05;
    opt.max_iters = 100000;
    opt.tolerance = 1e-15;
    LR::GDResult gd1 = LR::fit_gradient_descent(X1, y, opt);
    check("GD converged (1-var)", gd1.converged ? 1 : 0, 1);
    check("GD theta[0] -> 2.2", gd1.theta[0], 2.2, 1e-5);
    check("GD theta[1] -> 0.6", gd1.theta[1], 0.6, 1e-5);
    check("GD cost starts at J(0)", gd1.cost_history.front(), LR::mse_cost(X1, y, {0.0, 0.0}));
    bool non_increasing = true;
    for(std::size_t i = 1; i < gd1.cost_history.size(); ++i)
        if(gd1.cost_history[i] > gd1.cost_history[i - 1] + 1e-12) non_increasing = false;
    check("GD cost never increases", non_increasing ? 1 : 0, 1);
    check("GD final cost == normal-eq cost", gd1.cost_history.back(), LR::mse_cost(X1, y, th1), 1e-9);

    LR::GDResult gd3 = LR::fit_gradient_descent(X2, y3, opt);
    for(int j = 0; j < 3; ++j) check("GD noisy theta == normal eq", gd3.theta[j], th3[j], 1e-4);

    LR::GDOptions few = opt;
    few.max_iters = 5;
    LR::GDResult gd_few = LR::fit_gradient_descent(X1, y, few);
    check("GD stops at max_iters", gd_few.iterations, 5);
    check("GD not converged at max_iters", gd_few.converged ? 1 : 0, 0);

    LR::GDOptions huge = opt;
    huge.learning_rate = 10.0;
    bool diverged = false;
    try{ LR::fit_gradient_descent(X1, y, huge); } catch(const std::runtime_error&){ diverged = true; }
    check("GD too-large learning rate is reported", diverged ? 1 : 0, 1);

    LR::Standardized st = LR::standardize(x_feat);
    check("standardize mean", st.mean[0], 3.0);
    check("standardize stddev", st.stddev[0], std::sqrt(2.0));
    check("standardized value", st.scaled.at({4, 0}), 2.0 / std::sqrt(2.0), 1e-6);

    std::cout << "\n--- Error cases ---\n";
    // Collinear feature (x2 = 2*x1) makes X^T X singular.
    Tensor coll({4, 2});
    for(int i = 0; i < 4; ++i){ coll.at({i, 0}) = i; coll.at({i, 1}) = 2 * i; }
    Tensor Xc = LR::add_bias_column(coll);
    check_throws("collinear features", [&]{ LR::fit_normal_equation(Xc, {1, 2, 3, 4}); });
    check_throws("collinear features (inverse form)", [&]{ LR::fit_normal_equation_inverse(Xc, {1, 2, 3, 4}); });
    check_throws("y length mismatch", [&]{ LR::fit_normal_equation(X2, {1, 2}); });
    check_throws("predict theta size mismatch", [&]{ LR::predict(X2, {1.0, 2.0}); });

    std::cout << "\n" << (failures == 0 ? "All linear regression tests passed." : "Some linear regression tests FAILED.")
              << " (" << failures << " failures)\n";
    return failures == 0 ? 0 : 1;
}
