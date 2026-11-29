#include "LinearRegression.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace{
    void check_same_size(std::size_t a, std::size_t b, const char* fn){
        if(a != b){
            throw std::invalid_argument(std::string(fn) + ": size mismatch ("
                + std::to_string(a) + " vs " + std::to_string(b) + ")");
        }
    }

    void check_non_empty(std::size_t n, const char* fn){
        if(n == 0) throw std::invalid_argument(std::string(fn) + ": input must not be empty");
    }

    // Solves A x = b for a square d x d matrix (row-major) using Gaussian elimination
    // with partial pivoting. A and b are taken by value because they get overwritten.
    std::vector<double> solve(std::vector<double> A, std::vector<double> b, int d){
        // Scale for the singularity check, so the tolerance doesn't depend on data units.
        double scale = 0.0;
        for(double v : A) scale = std::max(scale, std::fabs(v));
        const double tol = 1e-12 * (scale > 0.0 ? scale : 1.0);

        for(int col = 0; col < d; ++col){
            // Pick the row with the largest entry in this column as the pivot.
            int pivot = col;
            for(int r = col + 1; r < d; ++r){
                if(std::fabs(A[r * d + col]) > std::fabs(A[pivot * d + col])) pivot = r;
            }
            if(std::fabs(A[pivot * d + col]) <= tol){
                throw std::invalid_argument(
                    "fit_normal_equation: X^T X is singular (collinear/constant features or too few samples)");
            }
            if(pivot != col){
                for(int c = 0; c < d; ++c) std::swap(A[col * d + c], A[pivot * d + c]);
                std::swap(b[col], b[pivot]);
            }
            // Eliminate this column from the rows below.
            for(int r = col + 1; r < d; ++r){
                double f = A[r * d + col] / A[col * d + col];
                for(int c = col; c < d; ++c) A[r * d + c] -= f * A[col * d + c];
                b[r] -= f * b[col];
            }
        }
        // Back substitution.
        std::vector<double> x(d);
        for(int r = d - 1; r >= 0; --r){
            double s = b[r];
            for(int c = r + 1; c < d; ++c) s -= A[r * d + c] * x[c];
            x[r] = s / A[r * d + r];
        }
        return x;
    }

    // Small row-major double matrix, so the explicit (X^T X)^-1 X^T Y form keeps
    // double precision (Tensor stores float).
    struct Mat{
        int rows = 0, cols = 0;
        std::vector<double> v;
        Mat(int r, int c) : rows(r), cols(c), v(static_cast<std::size_t>(r) * c, 0.0) {}
        double& operator()(int r, int c){ return v[static_cast<std::size_t>(r) * cols + c]; }
        double operator()(int r, int c) const { return v[static_cast<std::size_t>(r) * cols + c]; }
    };

    Mat from_tensor(const Tensor& t, const char* fn){
        const auto& s = t.get_shape();
        if(s.size() != 2) throw std::invalid_argument(std::string(fn) + ": expected a 2D tensor");
        Mat m(s[0], s[1]);
        for(int r = 0; r < s[0]; ++r)
            for(int c = 0; c < s[1]; ++c) m(r, c) = t.at({r, c});
        return m;
    }

    Tensor to_tensor(const Mat& m){
        Tensor t({m.rows, m.cols});
        for(int r = 0; r < m.rows; ++r)
            for(int c = 0; c < m.cols; ++c) t.at({r, c}) = static_cast<float>(m(r, c));
        return t;
    }

    Mat transpose_m(const Mat& A){
        Mat T(A.cols, A.rows);
        for(int r = 0; r < A.rows; ++r)
            for(int c = 0; c < A.cols; ++c) T(c, r) = A(r, c);
        return T;
    }

    Mat matmul_m(const Mat& A, const Mat& B){
        if(A.cols != B.rows){
            throw std::invalid_argument("matmul: inner dimensions differ ("
                + std::to_string(A.cols) + " vs " + std::to_string(B.rows) + ")");
        }
        Mat C(A.rows, B.cols);
        for(int i = 0; i < A.rows; ++i)
            for(int k = 0; k < A.cols; ++k){
                double a = A(i, k);
                for(int j = 0; j < B.cols; ++j) C(i, j) += a * B(k, j);
            }
        return C;
    }

    // Gauss-Jordan elimination with partial pivoting on [A | I] -> [I | A^-1].
    Mat inverse_m(Mat A){
        if(A.rows != A.cols) throw std::invalid_argument("inverse: matrix must be square");
        const int d = A.rows;
        double scale = 0.0;
        for(double x : A.v) scale = std::max(scale, std::fabs(x));
        const double tol = 1e-12 * (scale > 0.0 ? scale : 1.0);

        Mat inv(d, d);
        for(int i = 0; i < d; ++i) inv(i, i) = 1.0;

        for(int col = 0; col < d; ++col){
            int pivot = col;
            for(int r = col + 1; r < d; ++r)
                if(std::fabs(A(r, col)) > std::fabs(A(pivot, col))) pivot = r;
            if(std::fabs(A(pivot, col)) <= tol){
                throw std::invalid_argument("inverse: matrix is singular (e.g. X^T X with collinear features)");
            }
            if(pivot != col){
                for(int c = 0; c < d; ++c){
                    std::swap(A(col, c), A(pivot, c));
                    std::swap(inv(col, c), inv(pivot, c));
                }
            }
            double p = A(col, col);
            for(int c = 0; c < d; ++c){ A(col, c) /= p; inv(col, c) /= p; }
            for(int r = 0; r < d; ++r){
                if(r == col) continue;
                double f = A(r, col);
                if(f == 0.0) continue;
                for(int c = 0; c < d; ++c){
                    A(r, c)   -= f * A(col, c);
                    inv(r, c) -= f * inv(col, c);
                }
            }
        }
        return inv;
    }

    void check_design_matrix(const Tensor& X, const char* fn){
        if(X.get_shape().size() != 2){
            throw std::invalid_argument(std::string(fn) + ": X must be a 2D tensor of shape {n, k+1}");
        }
    }
}

// ---------------- Part 1: one variable ----------------

double LinearRegression::mean(const std::vector<float>& v){
    check_non_empty(v.size(), "mean");
    double s = 0.0;
    for(float x : v) s += x;
    return s / static_cast<double>(v.size());
}

double LinearRegression::variance(const std::vector<float>& x){
    return covariance(x, x);
}

double LinearRegression::covariance(const std::vector<float>& x, const std::vector<float>& y){
    check_same_size(x.size(), y.size(), "covariance");
    double mx = mean(x);
    double my = mean(y);
    double s = 0.0;
    for(std::size_t i = 0; i < x.size(); ++i) s += (x[i] - mx) * (y[i] - my);
    return s / static_cast<double>(x.size());
}

LinearRegression::SimpleModel LinearRegression::fit_simple(const std::vector<float>& x, const std::vector<float>& y){
    check_same_size(x.size(), y.size(), "fit_simple");
    check_non_empty(x.size(), "fit_simple");
    double vx = variance(x);
    if(vx == 0.0){
        throw std::invalid_argument("fit_simple: x has zero variance, slope is undefined");
    }
    SimpleModel m;
    m.theta1 = covariance(x, y) / vx;
    m.theta0 = mean(y) - m.theta1 * mean(x);
    return m;
}

double LinearRegression::predict(const SimpleModel& m, double x){
    return m.theta0 + m.theta1 * x;
}

std::vector<double> LinearRegression::predict(const SimpleModel& m, const std::vector<float>& x){
    std::vector<double> out(x.size());
    for(std::size_t i = 0; i < x.size(); ++i) out[i] = predict(m, x[i]);
    return out;
}

// ---------------- Part 2: R^2 ----------------

double LinearRegression::ss_res(const std::vector<float>& y, const std::vector<double>& y_pred){
    check_same_size(y.size(), y_pred.size(), "ss_res");
    double s = 0.0;
    for(std::size_t i = 0; i < y.size(); ++i){
        double r = y[i] - y_pred[i];
        s += r * r;
    }
    return s;
}

double LinearRegression::ss_tot(const std::vector<float>& y){
    double my = mean(y);
    double s = 0.0;
    for(float v : y){
        double d = v - my;
        s += d * d;
    }
    return s;
}

double LinearRegression::r2_score(const std::vector<float>& y, const std::vector<double>& y_pred){
    check_non_empty(y.size(), "r2_score");
    double tot = ss_tot(y);
    if(tot == 0.0){
        throw std::invalid_argument("r2_score: y is constant (SS_tot = 0), R^2 is undefined");
    }
    return 1.0 - ss_res(y, y_pred) / tot;
}

// ---------------- Part 3: n x (k+1) design matrix ----------------

Tensor LinearRegression::add_bias_column(const Tensor& features){
    const auto& shape = features.get_shape();
    if(shape.size() != 2){
        throw std::invalid_argument("add_bias_column: features must be a 2D tensor of shape {n, k}");
    }
    const int n = shape[0];
    const int k = shape[1];
    Tensor X({n, k + 1});
    for(int i = 0; i < n; ++i){
        X.at({i, 0}) = 1.0f;
        for(int j = 0; j < k; ++j) X.at({i, j + 1}) = features.at({i, j});
    }
    return X;
}

std::vector<double> LinearRegression::fit_normal_equation(const Tensor& X, const std::vector<float>& y){
    check_design_matrix(X, "fit_normal_equation");
    const int n = X.get_shape()[0];
    const int d = X.get_shape()[1]; // d = k + 1
    check_same_size(static_cast<std::size_t>(n), y.size(), "fit_normal_equation");

    // Build X^T X (d x d, symmetric) and X^T y (d).
    // Cost: O(n d^2) to build X^T X, then O(d^3) to solve.
    // Reads the row-major buffer directly; Tensor::at() allocates a vector per call.
    const float* Xd = X.raw_data().data();
    std::vector<double> XtX(static_cast<std::size_t>(d) * d, 0.0);
    std::vector<double> Xty(d, 0.0);
    for(int i = 0; i < n; ++i){
        const float* row = Xd + static_cast<std::size_t>(i) * d;
        for(int r = 0; r < d; ++r){
            double xr = row[r];
            Xty[r] += xr * y[i];
            double* out = &XtX[static_cast<std::size_t>(r) * d];
            for(int c = r; c < d; ++c) out[c] += xr * row[c];
        }
    }
    for(int r = 0; r < d; ++r)
        for(int c = 0; c < r; ++c) XtX[r * d + c] = XtX[c * d + r]; // fill lower half

    // Solve (X^T X) theta = X^T y rather than forming the inverse explicitly:
    // same answer, fewer operations and less rounding error.
    return solve(std::move(XtX), std::move(Xty), d);
}

std::vector<double> LinearRegression::fit_normal_equation_inverse(const Tensor& X, const std::vector<float>& y){
    check_design_matrix(X, "fit_normal_equation_inverse");
    const int n = X.get_shape()[0];
    check_same_size(static_cast<std::size_t>(n), y.size(), "fit_normal_equation_inverse");

    Mat Xm = from_tensor(X, "fit_normal_equation_inverse");
    Mat Y(n, 1);
    for(int i = 0; i < n; ++i) Y(i, 0) = y[i];

    Mat Xt    = transpose_m(Xm);      // X^T
    Mat XtX   = matmul_m(Xt, Xm);     // X^T X
    Mat inv   = inverse_m(XtX);       // (X^T X)^-1
    Mat XtY   = matmul_m(Xt, Y);      // X^T Y
    Mat theta = matmul_m(inv, XtY);   // (X^T X)^-1 X^T Y

    return theta.v; // (k+1) x 1 column, stored contiguously
}

Tensor LinearRegression::transpose(const Tensor& A){
    return to_tensor(transpose_m(from_tensor(A, "transpose")));
}

Tensor LinearRegression::matmul(const Tensor& A, const Tensor& B){
    return to_tensor(matmul_m(from_tensor(A, "matmul"), from_tensor(B, "matmul")));
}

Tensor LinearRegression::inverse(const Tensor& A){
    return to_tensor(inverse_m(from_tensor(A, "inverse")));
}

std::vector<double> LinearRegression::predict(const Tensor& X, const std::vector<double>& theta){
    check_design_matrix(X, "predict");
    const int n = X.get_shape()[0];
    const int d = X.get_shape()[1];
    check_same_size(static_cast<std::size_t>(d), theta.size(), "predict");

    const float* Xd = X.raw_data().data();
    std::vector<double> out(n, 0.0);
    for(int i = 0; i < n; ++i){
        const float* row = Xd + static_cast<std::size_t>(i) * d;
        double s = 0.0;
        for(int j = 0; j < d; ++j) s += row[j] * theta[j];
        out[i] = s;
    }
    return out;
}

// ---------------- Part 4: gradient descent ----------------

double LinearRegression::mse_cost(const Tensor& X, const std::vector<float>& y, const std::vector<double>& theta){
    std::vector<double> yhat = predict(X, theta);
    check_same_size(yhat.size(), y.size(), "mse_cost");
    double s = 0.0;
    for(std::size_t i = 0; i < y.size(); ++i){
        double r = yhat[i] - y[i];
        s += r * r;
    }
    return s / (2.0 * static_cast<double>(y.size()));
}

LinearRegression::GDResult LinearRegression::fit_gradient_descent(const Tensor& X, const std::vector<float>& y,
                                                                  const GDOptions& opt){
    check_design_matrix(X, "fit_gradient_descent");
    const int n = X.get_shape()[0];
    const int d = X.get_shape()[1];
    check_same_size(static_cast<std::size_t>(n), y.size(), "fit_gradient_descent");
    check_non_empty(static_cast<std::size_t>(n), "fit_gradient_descent");
    if(!(opt.learning_rate > 0.0)) throw std::invalid_argument("fit_gradient_descent: learning_rate must be > 0");
    if(opt.max_iters < 0) throw std::invalid_argument("fit_gradient_descent: max_iters must be >= 0");

    const float* Xd = X.raw_data().data();
    GDResult res;
    res.theta.assign(d, 0.0);
    std::vector<double> resid(n), grad(d);
    double prev = 0.0;

    // Each pass is O(n d): one product X theta and one product X^T r.
    for(int it = 0; ; ++it){
        // residual r = X theta - y, and cost J = (1/2n) sum r^2
        double cost = 0.0;
        for(int i = 0; i < n; ++i){
            const float* row = Xd + static_cast<std::size_t>(i) * d;
            double s = -static_cast<double>(y[i]);
            for(int j = 0; j < d; ++j) s += row[j] * res.theta[j];
            resid[i] = s;
            cost += s * s;
        }
        cost /= 2.0 * n;
        res.cost_history.push_back(cost);

        if(!std::isfinite(cost)){
            throw std::runtime_error("fit_gradient_descent: cost diverged; lower the learning rate or standardize features");
        }
        if(it > 0 && std::fabs(prev - cost) <= opt.tolerance * std::max(1.0, prev)){
            res.converged = true;
            break;
        }
        if(it == opt.max_iters) break;
        prev = cost;

        // gradient = (1/n) X^T r ;  theta <- theta - lr * gradient
        std::fill(grad.begin(), grad.end(), 0.0);
        for(int i = 0; i < n; ++i){
            const float* row = Xd + static_cast<std::size_t>(i) * d;
            double r = resid[i];
            for(int j = 0; j < d; ++j) grad[j] += row[j] * r;
        }
        for(int j = 0; j < d; ++j) res.theta[j] -= opt.learning_rate * grad[j] / n;
        res.iterations = it + 1;
    }
    return res;
}

LinearRegression::Standardized LinearRegression::standardize(const Tensor& features){
    const auto& shape = features.get_shape();
    if(shape.size() != 2){
        throw std::invalid_argument("standardize: features must be a 2D tensor of shape {n, k}");
    }
    const int n = shape[0];
    const int k = shape[1];
    const float* F = features.raw_data().data();

    Standardized out{Tensor({n, k}), std::vector<double>(k, 0.0), std::vector<double>(k, 0.0)};
    for(int i = 0; i < n; ++i)
        for(int j = 0; j < k; ++j) out.mean[j] += F[static_cast<std::size_t>(i) * k + j];
    for(int j = 0; j < k; ++j) out.mean[j] /= n;
    for(int i = 0; i < n; ++i)
        for(int j = 0; j < k; ++j){
            double dlt = F[static_cast<std::size_t>(i) * k + j] - out.mean[j];
            out.stddev[j] += dlt * dlt;
        }
    float* S = out.scaled.raw_data().data();
    for(int j = 0; j < k; ++j){
        out.stddev[j] = std::sqrt(out.stddev[j] / n);
        double sd = out.stddev[j] > 0.0 ? out.stddev[j] : 1.0; // constant column stays 0
        for(int i = 0; i < n; ++i){
            std::size_t idx = static_cast<std::size_t>(i) * k + j;
            S[idx] = static_cast<float>((F[idx] - out.mean[j]) / sd);
        }
    }
    return out;
}
