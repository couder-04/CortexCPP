#include "LinearRegression.hpp"
#include "detail/SimdKernels.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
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
    std::vector<double> solve_gepp(std::vector<double> A, std::vector<double> b, int d){
        const std::size_t ds = static_cast<std::size_t>(d);
        // Scale for the singularity check, so the tolerance doesn't depend on data units.
        double scale = 0.0;
        for(double v : A) scale = std::max(scale, std::fabs(v));
        const double tol = 1e-12 * (scale > 0.0 ? scale : 1.0);

        for(int col = 0; col < d; ++col){
            // Pick the row with the largest entry in this column as the pivot.
            int pivot = col;
            double max_abs = std::fabs(A[static_cast<std::size_t>(col) * ds + static_cast<std::size_t>(col)]);
            for(int r = col + 1; r < d; ++r){
                double v = std::fabs(A[static_cast<std::size_t>(r) * ds + static_cast<std::size_t>(col)]);
                if(v > max_abs){ max_abs = v; pivot = r; }
            }
            if(max_abs <= tol){
                throw std::invalid_argument(
                    "fit_normal_equation: X^T X is singular (collinear/constant features or too few samples)");
            }
            double* prow = &A[static_cast<std::size_t>(col) * ds];
            if(pivot != col){
                double* swap_row = &A[static_cast<std::size_t>(pivot) * ds];
                for(int c = col; c < d; ++c) std::swap(prow[c], swap_row[c]);
                std::swap(b[static_cast<std::size_t>(col)], b[static_cast<std::size_t>(pivot)]);
            }
            const double inv_piv = 1.0 / prow[col];
            const std::size_t rem = static_cast<std::size_t>(d - col - 1);
            // Eliminate this column from the rows below.
            for(int r = col + 1; r < d; ++r){
                double* rrow = &A[static_cast<std::size_t>(r) * ds];
                double f = rrow[col] * inv_piv;
                rrow[col] = 0.0;
                if(f != 0.0){
                    if(rem > 0){
                        cortex_simd::axpy_f64(rrow + col + 1, prow + col + 1, -f, rem);
                    }
                    b[static_cast<std::size_t>(r)] -= f * b[static_cast<std::size_t>(col)];
                }
            }
        }
        // Back substitution.
        std::vector<double> x(ds);
        for(int r = d - 1; r >= 0; --r){
            const double* rrow = &A[static_cast<std::size_t>(r) * ds];
            const std::size_t rem = static_cast<std::size_t>(d - r - 1);
            double s = b[static_cast<std::size_t>(r)];
            if(rem > 0){
                s -= cortex_simd::dot_f64(rrow + r + 1, x.data() + r + 1, rem);
            }
            x[static_cast<std::size_t>(r)] = s / rrow[r];
        }
        return x;
    }

    // Blocked Cholesky factorization (A = L L^T) and triangular solve on SPD normal equations.
    // L is initialized with the lower triangle of A (row-major). Returns false if any Schur
    // complement diagonal falls below chol_tol so the caller can fall back to partial-pivoting GEPP.
    bool try_cholesky_solve(std::vector<double>& L, const std::vector<double>& b, int d,
                            double chol_tol, std::vector<double>& x_out){
        const std::size_t ds = static_cast<std::size_t>(d);
        constexpr int NB = 64;
        std::vector<double> panel_buf(ds * static_cast<std::size_t>(std::min(d, NB)));

        for(int j = 0; j < d; j += NB){
            const int jb = std::min(NB, d - j);
            const std::size_t jbs = static_cast<std::size_t>(jb);

            // 1. Unblocked Cholesky on diagonal jb x jb block L[j:j+jb, j:j+jb].
            for(int ii = 0; ii < jb; ++ii){
                const int i = j + ii;
                double* Li = &L[static_cast<std::size_t>(i) * ds];
                for(int kk = 0; kk < ii; ++kk){
                    const int k = j + kk;
                    const double* Lk = &L[static_cast<std::size_t>(k) * ds];
                    double s = Li[k] - cortex_simd::dot_f64(Li + j, Lk + j, static_cast<std::size_t>(kk));
                    Li[k] = s / Lk[k];
                }
                double diag = Li[i] - cortex_simd::dot_f64(Li + j, Li + j, static_cast<std::size_t>(ii));
                if(!(diag > chol_tol) || !std::isfinite(diag)) return false;
                Li[i] = std::sqrt(diag);
            }

            const int rem = d - (j + jb);
            if(rem <= 0) break;

            // 2. Panel TRSM: solve L_21 * L_11^T = A_21 and pack L_21 contiguously for SYRK.
            for(int i = j + jb; i < d; ++i){
                double* Li = &L[static_cast<std::size_t>(i) * ds];
                double* Pi = &panel_buf[static_cast<std::size_t>(i - (j + jb)) * jbs];
                for(int kk = 0; kk < jb; ++kk){
                    const int k = j + kk;
                    const double* Lk = &L[static_cast<std::size_t>(k) * ds];
                    double s = Li[k] - cortex_simd::dot_f64(Li + j, Lk + j, static_cast<std::size_t>(kk));
                    double v = s / Lk[k];
                    Li[k] = v;
                    Pi[kk] = v;
                }
            }

            // 3. Trailing symmetric rank-jb update on lower triangle: A_22 -= L_21 * L_21^T.
            cortex_simd::syrk_nt_lower_f64(
                rem, jb, -1.0,
                panel_buf.data(), jbs,
                &L[static_cast<std::size_t>(j + jb) * ds + static_cast<std::size_t>(j + jb)], ds);
        }

        // Forward substitution: L y = b
        x_out.resize(ds);
        for(int r = 0; r < d; ++r){
            const double* Lr = &L[static_cast<std::size_t>(r) * ds];
            double s = b[static_cast<std::size_t>(r)];
            if(r > 0) s -= cortex_simd::dot_f64(Lr, x_out.data(), static_cast<std::size_t>(r));
            x_out[static_cast<std::size_t>(r)] = s / Lr[r];
        }

        // Backward substitution: L^T x = y (row-contiguous AXPY order)
        for(int r = d - 1; r >= 0; --r){
            const double* Lr = &L[static_cast<std::size_t>(r) * ds];
            const double xr = x_out[static_cast<std::size_t>(r)] / Lr[r];
            x_out[static_cast<std::size_t>(r)] = xr;
            if(r > 0) cortex_simd::axpy_f64(x_out.data(), Lr, -xr, static_cast<std::size_t>(r));
        }
        return true;
    }

    // Small row-major double matrix, so the explicit (X^T X)^-1 X^T Y form keeps
    // double precision (Tensor stores float).
    struct Mat{
        int rows = 0, cols = 0;
        std::vector<double> v;
        Mat(int r, int c) : rows(r), cols(c), v(static_cast<std::size_t>(r) * static_cast<std::size_t>(c), 0.0) {}
        double& operator()(int r, int c){ return v[static_cast<std::size_t>(r) * static_cast<std::size_t>(cols) + static_cast<std::size_t>(c)]; }
        double operator()(int r, int c) const { return v[static_cast<std::size_t>(r) * static_cast<std::size_t>(cols) + static_cast<std::size_t>(c)]; }
    };

    Mat from_tensor(const Tensor& t, const char* fn){
        const auto& s = t.get_shape();
        if(s.size() != 2) throw std::invalid_argument(std::string(fn) + ": expected a 2D tensor");
        Mat m(s[0], s[1]);
        const float* src = t.raw_data().data();
        const std::size_t total = m.v.size();
        for(std::size_t i = 0; i < total; ++i) m.v[i] = static_cast<double>(src[i]);
        return m;
    }

    Tensor to_tensor(const Mat& m){
        Tensor t({m.rows, m.cols});
        float* dst = t.raw_data().data();
        const std::size_t total = m.v.size();
        for(std::size_t i = 0; i < total; ++i) dst[i] = static_cast<float>(m.v[i]);
        return t;
    }

    Mat transpose_m(const Mat& A){
        Mat T(A.cols, A.rows);
        constexpr int TB = 32;
        for(int rb = 0; rb < A.rows; rb += TB){
            const int r_end = std::min(rb + TB, A.rows);
            for(int cb = 0; cb < A.cols; cb += TB){
                const int c_end = std::min(cb + TB, A.cols);
                for(int r = rb; r < r_end; ++r){
                    const double* src = &A.v[static_cast<std::size_t>(r) * static_cast<std::size_t>(A.cols)];
                    for(int c = cb; c < c_end; ++c){
                        T.v[static_cast<std::size_t>(c) * static_cast<std::size_t>(A.rows) + static_cast<std::size_t>(r)] = src[c];
                    }
                }
            }
        }
        return T;
    }

    Mat matmul_m(const Mat& A, const Mat& B){
        if(A.cols != B.rows){
            throw std::invalid_argument("matmul: inner dimensions differ ("
                + std::to_string(A.cols) + " vs " + std::to_string(B.rows) + ")");
        }
        Mat C(A.rows, B.cols);
        cortex_simd::gemm_nn_accum_f64(
            A.rows, B.cols, A.cols,
            A.v.data(), static_cast<std::size_t>(A.cols),
            B.v.data(), static_cast<std::size_t>(B.cols),
            C.v.data(), static_cast<std::size_t>(B.cols));
        return C;
    }

    // Gauss-Jordan elimination with partial pivoting on [A | I] -> [I | A^-1].
    Mat inverse_m(Mat A){
        if(A.rows != A.cols) throw std::invalid_argument("inverse: matrix must be square");
        const int d = A.rows;
        const std::size_t ds = static_cast<std::size_t>(d);
        double scale = 0.0;
        for(double x : A.v) scale = std::max(scale, std::fabs(x));
        const double tol = 1e-12 * (scale > 0.0 ? scale : 1.0);

        Mat inv(d, d);
        for(int i = 0; i < d; ++i) inv(i, i) = 1.0;

        for(int col = 0; col < d; ++col){
            int pivot = col;
            double max_abs = std::fabs(A(col, col));
            for(int r = col + 1; r < d; ++r){
                double v = std::fabs(A(r, col));
                if(v > max_abs){ max_abs = v; pivot = r; }
            }
            if(max_abs <= tol){
                throw std::invalid_argument("inverse: matrix is singular (e.g. X^T X with collinear features)");
            }
            double* a_col = &A.v[static_cast<std::size_t>(col) * ds];
            double* i_col = &inv.v[static_cast<std::size_t>(col) * ds];
            if(pivot != col){
                double* a_piv = &A.v[static_cast<std::size_t>(pivot) * ds];
                double* i_piv = &inv.v[static_cast<std::size_t>(pivot) * ds];
                for(int c = col; c < d; ++c) std::swap(a_col[c], a_piv[c]);
                for(int c = 0; c < d; ++c) std::swap(i_col[c], i_piv[c]);
            }
            const double inv_p = 1.0 / a_col[col];
            a_col[col] = 1.0;
            const std::size_t rem = static_cast<std::size_t>(d - col - 1);
            if(rem > 0) cortex_simd::scale_f64(a_col + col + 1, inv_p, rem);
            cortex_simd::scale_f64(i_col, inv_p, ds);

            for(int r = 0; r < d; ++r){
                if(r == col) continue;
                double* a_r = &A.v[static_cast<std::size_t>(r) * ds];
                double f = a_r[col];
                if(f == 0.0) continue;
                a_r[col] = 0.0;
                if(rem > 0) cortex_simd::axpy_f64(a_r + col + 1, a_col + col + 1, -f, rem);
                double* i_r = &inv.v[static_cast<std::size_t>(r) * ds];
                cortex_simd::axpy_f64(i_r, i_col, -f, ds);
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
    const float* src = features.raw_data().data();
    float* dst = X.raw_data().data();
    const std::size_t ks = static_cast<std::size_t>(k);
    const std::size_t row_bytes = ks * sizeof(float);
    for(int i = 0; i < n; ++i){
        dst[0] = 1.0f;
        std::memcpy(dst + 1, src, row_bytes);
        src += ks;
        dst += ks + 1;
    }
    return X;
}

std::vector<double> LinearRegression::fit_normal_equation(const Tensor& X, const std::vector<float>& y){
    check_design_matrix(X, "fit_normal_equation");
    const int n = X.get_shape()[0];
    const int d = X.get_shape()[1]; // d = k + 1
    check_same_size(static_cast<std::size_t>(n), y.size(), "fit_normal_equation");

    // Build X^T X (d x d, symmetric) and X^T y (d) using cache-blocked SYRK.
    // Packing NB rows into a transposed (d x NB) double panel turns X^T X into
    // contiguous dot products with 4x4 register-blocked SIMD FMA.
    const float* Xd = X.raw_data().data();
    const std::size_t ds = static_cast<std::size_t>(d);
    std::vector<double> XtX(ds * ds, 0.0);
    std::vector<double> Xty(ds, 0.0);

    constexpr int NB = 128;
    const int panel_cols = std::min(n, NB);
    std::vector<double> panel(ds * static_cast<std::size_t>(panel_cols));
    double yb[NB];

    for(int i0 = 0; i0 < n; i0 += NB){
        const int nb = std::min(NB, n - i0);
        const std::size_t nbs = static_cast<std::size_t>(nb);
        for(int p = 0; p < nb; ++p) yb[p] = static_cast<double>(y[static_cast<std::size_t>(i0 + p)]);

        // L1-friendly strip-mined transpose-pack of X[i0:i0+nb, :] -> panel[d x nb].
        constexpr int CS = 16;
        for(int c0 = 0; c0 < d; c0 += CS){
            const int c_end = std::min(c0 + CS, d);
            for(int p = 0; p < nb; ++p){
                const float* row = Xd + static_cast<std::size_t>(i0 + p) * ds;
                for(int r = c0; r < c_end; ++r){
                    panel[static_cast<std::size_t>(r) * nbs + static_cast<std::size_t>(p)] = static_cast<double>(row[r]);
                }
            }
        }

        for(int r = 0; r < d; ++r){
            Xty[static_cast<std::size_t>(r)] += cortex_simd::dot_f64(&panel[static_cast<std::size_t>(r) * nbs], yb, nbs);
        }
        cortex_simd::syrk_nt_lower_f64(d, nb, 1.0, panel.data(), nbs, XtX.data(), ds);
    }

    // Compute scale from lower triangle (matrix is symmetric).
    double scale = 0.0;
    for(int r = 0; r < d; ++r){
        const double* row = &XtX[static_cast<std::size_t>(r) * ds];
        for(int c = 0; c <= r; ++c) scale = std::max(scale, std::fabs(row[c]));
    }
    if(scale == 0.0){
        throw std::invalid_argument(
            "fit_normal_equation: X^T X is singular (collinear/constant features or too few samples)");
    }

    // Fast path: blocked Cholesky on SPD X^T X (half the FLOPs, no pivoting).
    // XtX already holds the lower triangle, so copying to L is a contiguous memcpy,
    // leaving XtX intact in case Cholesky detects near-singularity and falls back to GEPP.
    std::vector<double> L = XtX;
    std::vector<double> theta;
    if(try_cholesky_solve(L, Xty, d, 1e-10 * scale, theta)){
        return theta;
    }

    // Fallback for singular or severely ill-conditioned X^T X: mirror lower to upper
    // and run partial-pivoting Gaussian elimination with the exact 1e-12 * scale check.
    for(int r = 0; r < d; ++r){
        for(int c = 0; c < r; ++c){
            XtX[static_cast<std::size_t>(c) * ds + static_cast<std::size_t>(r)] =
                XtX[static_cast<std::size_t>(r) * ds + static_cast<std::size_t>(c)];
        }
    }
    return solve_gepp(std::move(XtX), std::move(Xty), d);
}

std::vector<double> LinearRegression::fit_normal_equation_inverse(const Tensor& X, const std::vector<float>& y){
    check_design_matrix(X, "fit_normal_equation_inverse");
    const int n = X.get_shape()[0];
    check_same_size(static_cast<std::size_t>(n), y.size(), "fit_normal_equation_inverse");

    Mat Xm = from_tensor(X, "fit_normal_equation_inverse");
    Mat Y(n, 1);
    for(int i = 0; i < n; ++i) Y(i, 0) = y[static_cast<std::size_t>(i)];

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
    const double* th = theta.data();
    const std::size_t ds = static_cast<std::size_t>(d);
    std::vector<double> out(static_cast<std::size_t>(n), 0.0);

    int i = 0;
    for(; i + 3 < n; i += 4){
        const float* r0 = Xd + static_cast<std::size_t>(i) * ds;
        cortex_simd::dot4_f32_f64(r0, r0 + ds, r0 + 2 * ds, r0 + 3 * ds, th, ds,
                                  out[static_cast<std::size_t>(i)],
                                  out[static_cast<std::size_t>(i + 1)],
                                  out[static_cast<std::size_t>(i + 2)],
                                  out[static_cast<std::size_t>(i + 3)]);
    }
    for(; i < n; ++i){
        out[static_cast<std::size_t>(i)] = cortex_simd::dot_f32_f64(Xd + static_cast<std::size_t>(i) * ds, th, ds);
    }
    return out;
}

// ---------------- Part 4: gradient descent ----------------

double LinearRegression::mse_cost(const Tensor& X, const std::vector<float>& y, const std::vector<double>& theta){
    check_design_matrix(X, "predict");
    const int n = X.get_shape()[0];
    const int d = X.get_shape()[1];
    check_same_size(static_cast<std::size_t>(d), theta.size(), "predict");
    check_same_size(static_cast<std::size_t>(n), y.size(), "mse_cost");

    const float* Xd = X.raw_data().data();
    const double* th = theta.data();
    const std::size_t ds = static_cast<std::size_t>(d);
    double s = 0.0;
    int i = 0;
    for(; i + 3 < n; i += 4){
        const float* r0 = Xd + static_cast<std::size_t>(i) * ds;
        double p0, p1, p2, p3;
        cortex_simd::dot4_f32_f64(r0, r0 + ds, r0 + 2 * ds, r0 + 3 * ds, th, ds, p0, p1, p2, p3);
        double d0 = p0 - static_cast<double>(y[static_cast<std::size_t>(i)]);
        double d1 = p1 - static_cast<double>(y[static_cast<std::size_t>(i + 1)]);
        double d2 = p2 - static_cast<double>(y[static_cast<std::size_t>(i + 2)]);
        double d3 = p3 - static_cast<double>(y[static_cast<std::size_t>(i + 3)]);
        s += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
    }
    for(; i < n; ++i){
        double r = cortex_simd::dot_f32_f64(Xd + static_cast<std::size_t>(i) * ds, th, ds)
                 - static_cast<double>(y[static_cast<std::size_t>(i)]);
        s += r * r;
    }
    return s / (2.0 * static_cast<double>(n));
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
    const float* yd = y.data();
    const std::size_t ds = static_cast<std::size_t>(d);
    const double inv_2n = 1.0 / (2.0 * static_cast<double>(n));
    const double neg_lr_over_n = -opt.learning_rate / static_cast<double>(n);

    GDResult res;
    res.theta.assign(ds, 0.0);
    std::vector<double> grad(ds, 0.0);
    double prev = 0.0;

    // Each pass is O(n d): fused single pass computing residual, cost, and X^T r
    // in 4-row chunks so each row of X is streamed from memory only once per iteration.
    for(int it = 0; ; ++it){
        const bool need_grad = (it < opt.max_iters);
        double cost = 0.0;
        if(need_grad) std::fill(grad.begin(), grad.end(), 0.0);

        if(it == 0){
            // Initial theta is all zeros, so residual r_i = -y_i.
            int i = 0;
            if(need_grad){
                for(; i + 3 < n; i += 4){
                    const float* r0 = Xd + static_cast<std::size_t>(i) * ds;
                    const double s0 = -static_cast<double>(yd[i]);
                    const double s1 = -static_cast<double>(yd[i + 1]);
                    const double s2 = -static_cast<double>(yd[i + 2]);
                    const double s3 = -static_cast<double>(yd[i + 3]);
                    cost += s0 * s0 + s1 * s1 + s2 * s2 + s3 * s3;
                    cortex_simd::axpy4_f32_f64(grad.data(), r0, r0 + ds, r0 + 2 * ds, r0 + 3 * ds,
                                               s0, s1, s2, s3, ds);
                }
                for(; i < n; ++i){
                    const double s = -static_cast<double>(yd[i]);
                    cost += s * s;
                    cortex_simd::axpy_f32_f64(grad.data(), Xd + static_cast<std::size_t>(i) * ds, s, ds);
                }
            } else {
                for(; i < n; ++i){
                    const double s = static_cast<double>(yd[i]);
                    cost += s * s;
                }
            }
        } else {
            const double* th = res.theta.data();
            int i = 0;
            if(need_grad){
                for(; i + 3 < n; i += 4){
                    const float* r0 = Xd + static_cast<std::size_t>(i) * ds;
                    const float* r1 = r0 + ds;
                    const float* r2 = r1 + ds;
                    const float* r3 = r2 + ds;
                    double s0, s1, s2, s3;
                    cortex_simd::dot4_f32_f64(r0, r1, r2, r3, th, ds, s0, s1, s2, s3);
                    s0 -= static_cast<double>(yd[i]);
                    s1 -= static_cast<double>(yd[i + 1]);
                    s2 -= static_cast<double>(yd[i + 2]);
                    s3 -= static_cast<double>(yd[i + 3]);
                    cost += s0 * s0 + s1 * s1 + s2 * s2 + s3 * s3;
                    cortex_simd::axpy4_f32_f64(grad.data(), r0, r1, r2, r3, s0, s1, s2, s3, ds);
                }
                for(; i < n; ++i){
                    const float* row = Xd + static_cast<std::size_t>(i) * ds;
                    double s = cortex_simd::dot_f32_f64(row, th, ds) - static_cast<double>(yd[i]);
                    cost += s * s;
                    cortex_simd::axpy_f32_f64(grad.data(), row, s, ds);
                }
            } else {
                for(; i + 3 < n; i += 4){
                    const float* r0 = Xd + static_cast<std::size_t>(i) * ds;
                    double s0, s1, s2, s3;
                    cortex_simd::dot4_f32_f64(r0, r0 + ds, r0 + 2 * ds, r0 + 3 * ds, th, ds, s0, s1, s2, s3);
                    s0 -= static_cast<double>(yd[i]);
                    s1 -= static_cast<double>(yd[i + 1]);
                    s2 -= static_cast<double>(yd[i + 2]);
                    s3 -= static_cast<double>(yd[i + 3]);
                    cost += s0 * s0 + s1 * s1 + s2 * s2 + s3 * s3;
                }
                for(; i < n; ++i){
                    double s = cortex_simd::dot_f32_f64(Xd + static_cast<std::size_t>(i) * ds, th, ds)
                             - static_cast<double>(yd[i]);
                    cost += s * s;
                }
            }
        }
        cost *= inv_2n;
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

        cortex_simd::axpy_f64(res.theta.data(), grad.data(), neg_lr_over_n, ds);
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
    const std::size_t ks = static_cast<std::size_t>(k);
    const float* F = features.raw_data().data();

    Standardized out{Tensor({n, k}), std::vector<double>(ks, 0.0), std::vector<double>(ks, 0.0)};
    for(int i = 0; i < n; ++i){
        const float* row = F + static_cast<std::size_t>(i) * ks;
        for(int j = 0; j < k; ++j) out.mean[static_cast<std::size_t>(j)] += row[j];
    }
    for(int j = 0; j < k; ++j) out.mean[static_cast<std::size_t>(j)] /= n;
    for(int i = 0; i < n; ++i){
        const float* row = F + static_cast<std::size_t>(i) * ks;
        for(int j = 0; j < k; ++j){
            double dlt = static_cast<double>(row[j]) - out.mean[static_cast<std::size_t>(j)];
            out.stddev[static_cast<std::size_t>(j)] += dlt * dlt;
        }
    }
    std::vector<double> inv_sd(ks);
    for(int j = 0; j < k; ++j){
        out.stddev[static_cast<std::size_t>(j)] = std::sqrt(out.stddev[static_cast<std::size_t>(j)] / n);
        double sd = out.stddev[static_cast<std::size_t>(j)] > 0.0 ? out.stddev[static_cast<std::size_t>(j)] : 1.0;
        inv_sd[static_cast<std::size_t>(j)] = 1.0 / sd;
    }
    float* S = out.scaled.raw_data().data();
    for(int i = 0; i < n; ++i){
        const float* src = F + static_cast<std::size_t>(i) * ks;
        float* dst = S + static_cast<std::size_t>(i) * ks;
        for(int j = 0; j < k; ++j){
            dst[j] = static_cast<float>((static_cast<double>(src[j]) - out.mean[static_cast<std::size_t>(j)])
                                        * inv_sd[static_cast<std::size_t>(j)]);
        }
    }
    return out;
}
