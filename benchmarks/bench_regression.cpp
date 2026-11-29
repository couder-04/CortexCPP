// Times linear regression fitted by the normal equation vs batch gradient descent.
//
// Build (from the repo root, with optimisation on so timings mean something):
//   clang++ -std=c++17 -O2 -Iinclude benchmarks/bench_regression.cpp \
//       src/regression/LinearRegression.cpp src/tensor/Tensor.cpp -o bench_regression
// Run:
//   ./bench_regression [output_dir]      (default: benchmarks/results)
//
// Writes three CSV files:
//   sweep_features.csv  n fixed, number of features k varies
//   sweep_samples.csv   k fixed, number of samples n varies
//   gd_convergence.csv  cost per iteration for several learning rates, plus the normal-equation cost
//
// Expected costs (d = k + 1 columns, T = gradient-descent iterations):
//   normal equation   O(n d^2 + d^3)    build X^T X, then solve
//   gradient descent  O(T n d)          T passes over the data
// Features are drawn from N(0, 1), so they are already on one scale and T stays small.

#include "LinearRegression.hpp"
#include "Tensor.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <sys/stat.h>

namespace LR = LinearRegression;

struct Problem{
    Tensor X;
    std::vector<float> y;
};

static Problem make_problem(int n, int k, unsigned seed){
    std::mt19937 gen(seed);
    std::normal_distribution<float> N01(0.0f, 1.0f);
    Tensor feats({n, k});
    for(float& v : feats.raw_data()) v = N01(gen);
    std::vector<float> theta(k + 1);
    for(float& t : theta) t = N01(gen);
    Problem p{LR::add_bias_column(feats), std::vector<float>(n)};
    const float* X = p.X.raw_data().data();
    for(int i = 0; i < n; ++i){
        double s = 0.0;
        for(int j = 0; j <= k; ++j) s += X[static_cast<std::size_t>(i) * (k + 1) + j] * theta[j];
        p.y[i] = static_cast<float>(s + 0.5 * N01(gen));
    }
    return p;
}

template <class F>
static double best_ms(int reps, F&& fn){
    double best = 1e300;
    for(int r = 0; r < reps; ++r){
        auto t0 = std::chrono::steady_clock::now();
        fn();
        auto t1 = std::chrono::steady_clock::now();
        best = std::min(best, std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    return best;
}

static LR::GDOptions sweep_options(){
    LR::GDOptions o;
    o.learning_rate = 0.5;
    o.max_iters = 10000;
    o.tolerance = 1e-10;
    return o;
}

// One row: time both methods on the same problem and check they agree.
static void time_row(std::ofstream& out, int n, int k, int reps){
    Problem p = make_problem(n, k, 1234u + n + 7 * k);
    std::vector<double> th_ne;
    LR::GDResult gd;
    double ne_ms = best_ms(reps, [&]{ th_ne = LR::fit_normal_equation(p.X, p.y); });
    double gd_ms = best_ms(reps, [&]{ gd = LR::fit_gradient_descent(p.X, p.y, sweep_options()); });
    double cost_ne = LR::mse_cost(p.X, p.y, th_ne);
    double cost_gd = LR::mse_cost(p.X, p.y, gd.theta);
    out << n << ',' << k << ',' << ne_ms << ',' << gd_ms << ',' << gd.iterations << ','
        << (gd.converged ? 1 : 0) << ',' << cost_ne << ',' << cost_gd << '\n';
    std::printf("n=%7d k=%4d  normal eq %9.3f ms   gradient descent %9.3f ms (%d iters)   cost %.6f vs %.6f\n",
                n, k, ne_ms, gd_ms, gd.iterations, cost_ne, cost_gd);
}

int main(int argc, char** argv){
    std::string dir = argc > 1 ? argv[1] : "benchmarks/results";
    ::mkdir(dir.c_str(), 0755);
    const char* header = "n,k,normal_eq_ms,grad_descent_ms,gd_iterations,gd_converged,cost_normal_eq,cost_grad_descent\n";

    std::cout << "--- Features sweep (n = 2000) ---\n";
    std::ofstream fk(dir + "/sweep_features.csv");
    fk << header;
    for(int k : {2, 5, 10, 20, 50, 100, 150, 200, 300, 400, 600, 800}) time_row(fk, 2000, k, 7);

    std::cout << "\n--- Samples sweep (k = 20) ---\n";
    std::ofstream fn(dir + "/sweep_samples.csv");
    fn << header;
    for(int n : {500, 1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000}) time_row(fn, n, 20, 7);

    std::cout << "\n--- Gradient-descent convergence (n = 2000, k = 20) ---\n";
    Problem p = make_problem(2000, 20, 99u);
    double cost_ne = LR::mse_cost(p.X, p.y, LR::fit_normal_equation(p.X, p.y));
    std::ofstream fc(dir + "/gd_convergence.csv");
    fc << std::setprecision(17); // the gap to the optimum gets tiny; the default 6 digits rounds it to 0
    fc << "learning_rate,iteration,cost,cost_normal_eq,excess_cost\n";
    for(double lr : {0.01, 0.05, 0.2, 0.8}){
        LR::GDOptions o;
        o.learning_rate = lr;
        o.max_iters = 400;
        o.tolerance = 0.0; // run all 400 iterations so the curves line up
        LR::GDResult r = LR::fit_gradient_descent(p.X, p.y, o);
        for(std::size_t i = 0; i < r.cost_history.size(); ++i){
            fc << lr << ',' << i << ',' << r.cost_history[i] << ',' << cost_ne << ','
               << r.cost_history[i] - cost_ne << '\n';
        }
        std::printf("lr=%.2f  final cost %.6f  (normal equation %.6f)\n", lr, r.cost_history.back(), cost_ne);
    }
    std::cout << "\nWrote CSV files to " << dir << "\n";
    return 0;
}
