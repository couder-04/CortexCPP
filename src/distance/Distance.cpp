#include "Distance.hpp"
#include "detail/SimdKernels.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace{
    void check_same_size(const std::vector<float>& a, const std::vector<float>& b, const char* fn){
        if(a.size() != b.size()){
            throw std::invalid_argument(std::string(fn) + ": vectors must have the same size ("
                + std::to_string(a.size()) + " vs " + std::to_string(b.size()) + ")");
        }
    }

    void check_non_empty(const std::vector<float>& a, const char* fn){
        if(a.empty()){
            throw std::invalid_argument(std::string(fn) + ": vectors must not be empty");
        }
    }

    constexpr double PI = 3.14159265358979323846;
    double deg_to_rad(double d){ return d * PI / 180.0; }

    // Counts |A ∩ B|, |A|, |B| for binary vectors (non-zero = present).
    void binary_counts(const std::vector<float>& a, const std::vector<float>& b,
                       std::size_t& both, std::size_t& in_a, std::size_t& in_b){
        both = in_a = in_b = 0;
        for(std::size_t i = 0; i < a.size(); ++i){
            bool pa = a[i] != 0.0f;
            bool pb = b[i] != 0.0f;
            in_a += pa;
            in_b += pb;
            both += (pa && pb);
        }
    }

    std::size_t set_intersection_size(const std::set<int>& a, const std::set<int>& b){
        std::size_t n = 0;
        auto ia = a.begin();
        auto ib = b.begin();
        while(ia != a.end() && ib != b.end()){ // both sets are sorted
            if(*ia < *ib) ++ia;
            else if(*ib < *ia) ++ib;
            else { ++n; ++ia; ++ib; }
        }
        return n;
    }

    double dice_from_counts(std::size_t both, std::size_t na, std::size_t nb){
        if(na + nb == 0) return 1.0;
        return 2.0 * static_cast<double>(both) / static_cast<double>(na + nb);
    }

    double jaccard_from_counts(std::size_t both, std::size_t na, std::size_t nb){
        std::size_t uni = na + nb - both;
        if(uni == 0) return 1.0;
        return static_cast<double>(both) / static_cast<double>(uni);
    }

    double checked_sum(const std::vector<float>& p, const char* fn){
        double s = 0.0;
        for(float v : p){
            if(v < 0.0f || !std::isfinite(v)){
                throw std::invalid_argument(std::string(fn) + ": distribution entries must be finite and non-negative");
            }
            s += v;
        }
        if(s <= 0.0){
            throw std::invalid_argument(std::string(fn) + ": distribution must have a positive sum");
        }
        return s;
    }
}

// ---------------- Lp family ----------------

double Distance::euclidean(const std::vector<float>& a, const std::vector<float>& b){
    check_same_size(a, b, "euclidean");
    return std::sqrt(cortex_simd::l2_sq_f32_f64(a.data(), b.data(), a.size()));
}

double Distance::manhattan(const std::vector<float>& a, const std::vector<float>& b){
    check_same_size(a, b, "manhattan");
    return cortex_simd::l1_f32_f64(a.data(), b.data(), a.size());
}

double Distance::cityblock(const std::vector<float>& a, const std::vector<float>& b){ return manhattan(a, b); }
double Distance::taxicab(const std::vector<float>& a, const std::vector<float>& b){ return manhattan(a, b); }

double Distance::chebyshev(const std::vector<float>& a, const std::vector<float>& b){
    check_same_size(a, b, "chebyshev");
    return cortex_simd::linf_f32_f64(a.data(), b.data(), a.size());
}

double Distance::minkowski(const std::vector<float>& a, const std::vector<float>& b, double p){
    check_same_size(a, b, "minkowski");
    if(std::isnan(p) || p <= 0.0){
        throw std::invalid_argument("minkowski: p must be > 0");
    }
    if(std::isinf(p)) return chebyshev(a, b);
    if(p == 1.0) return manhattan(a, b);
    if(p == 2.0) return euclidean(a, b);

    double s = 0.0;
    for(std::size_t i = 0; i < a.size(); ++i){
        s += std::pow(std::fabs(static_cast<double>(a[i]) - b[i]), p);
    }
    return std::pow(s, 1.0 / p);
}

// ---------------- Quaternions ----------------

double Distance::l1_norm(const Quaternion& q){
    return std::fabs(q.w) + std::fabs(q.x) + std::fabs(q.y) + std::fabs(q.z);
}

double Distance::quaternion_l1(const Quaternion& a, const Quaternion& b){
    return l1_norm({a.w - b.w, a.x - b.x, a.y - b.y, a.z - b.z});
}

double Distance::quaternion_rotation_l1(const Quaternion& a, const Quaternion& b){
    double minus = quaternion_l1(a, b);
    double plus  = l1_norm({a.w + b.w, a.x + b.x, a.y + b.y, a.z + b.z});
    return std::min(minus, plus);
}

// ---------------- Angular ----------------

double Distance::cosine_similarity(const std::vector<float>& a, const std::vector<float>& b){
    check_same_size(a, b, "cosine_similarity");
    double dot = 0.0, na = 0.0, nb = 0.0;
    cortex_simd::cosine_parts_f32_f64(a.data(), b.data(), a.size(), dot, na, nb);
    if(na == 0.0 || nb == 0.0){
        throw std::invalid_argument("cosine_similarity: undefined for a zero vector");
    }
    double c = dot / (std::sqrt(na) * std::sqrt(nb));
    return std::clamp(c, -1.0, 1.0); // guard against rounding just outside [-1, 1]
}

double Distance::cosine_distance(const std::vector<float>& a, const std::vector<float>& b){
    return 1.0 - cosine_similarity(a, b);
}

// ---------------- Geographic ----------------

double Distance::haversine(double lat1, double lon1, double lat2, double lon2, double radius){
    if(lat1 < -90.0 || lat1 > 90.0 || lat2 < -90.0 || lat2 > 90.0){
        throw std::invalid_argument("haversine: latitude must be in [-90, 90] degrees");
    }
    if(radius <= 0.0){
        throw std::invalid_argument("haversine: radius must be > 0");
    }
    double phi1 = deg_to_rad(lat1);
    double phi2 = deg_to_rad(lat2);
    double dphi = deg_to_rad(lat2 - lat1);
    double dlam = deg_to_rad(lon2 - lon1);

    double s1 = std::sin(dphi / 2.0);
    double s2 = std::sin(dlam / 2.0);
    double h  = s1 * s1 + std::cos(phi1) * std::cos(phi2) * s2 * s2;
    h = std::clamp(h, 0.0, 1.0); // rounding can push antipodal points past 1
    return 2.0 * radius * std::asin(std::sqrt(h));
}

// ---------------- Hamming ----------------

std::size_t Distance::hamming(const std::vector<float>& a, const std::vector<float>& b){
    check_same_size(a, b, "hamming");
    std::size_t n = 0;
    for(std::size_t i = 0; i < a.size(); ++i) n += (a[i] != b[i]);
    return n;
}

std::size_t Distance::hamming(const std::string& a, const std::string& b){
    if(a.size() != b.size()){
        throw std::invalid_argument("hamming: strings must have the same length");
    }
    std::size_t n = 0;
    for(std::size_t i = 0; i < a.size(); ++i) n += (a[i] != b[i]);
    return n;
}

std::size_t Distance::hamming(unsigned long long a, unsigned long long b){
    unsigned long long x = a ^ b;
#if defined(__GNUC__) || defined(__clang__)
    return static_cast<std::size_t>(__builtin_popcountll(x));
#else
    std::size_t n = 0;
    while(x){ x &= x - 1; ++n; } // clears the lowest set bit each step
    return n;
#endif
}

double Distance::normalized_hamming(const std::vector<float>& a, const std::vector<float>& b){
    std::size_t n = hamming(a, b);
    if(a.empty()) return 0.0;
    return static_cast<double>(n) / static_cast<double>(a.size());
}

// ---------------- Set overlap ----------------

double Distance::sorensen_dice_index(const std::vector<float>& a, const std::vector<float>& b){
    check_same_size(a, b, "sorensen_dice_index");
    std::size_t both, na, nb;
    binary_counts(a, b, both, na, nb);
    return dice_from_counts(both, na, nb);
}

double Distance::sorensen_dice_index(const std::set<int>& a, const std::set<int>& b){
    return dice_from_counts(set_intersection_size(a, b), a.size(), b.size());
}

double Distance::sorensen_dice_distance(const std::vector<float>& a, const std::vector<float>& b){
    return 1.0 - sorensen_dice_index(a, b);
}

double Distance::sorensen_dice_distance(const std::set<int>& a, const std::set<int>& b){
    return 1.0 - sorensen_dice_index(a, b);
}

double Distance::jaccard_index(const std::vector<float>& a, const std::vector<float>& b){
    check_same_size(a, b, "jaccard_index");
    std::size_t both, na, nb;
    binary_counts(a, b, both, na, nb);
    return jaccard_from_counts(both, na, nb);
}

double Distance::jaccard_index(const std::set<int>& a, const std::set<int>& b){
    return jaccard_from_counts(set_intersection_size(a, b), a.size(), b.size());
}

double Distance::jaccard_distance(const std::vector<float>& a, const std::vector<float>& b){
    return 1.0 - jaccard_index(a, b);
}

double Distance::jaccard_distance(const std::set<int>& a, const std::set<int>& b){
    return 1.0 - jaccard_index(a, b);
}

// ---------------- Probability distributions ----------------

double Distance::bhattacharyya_coefficient(const std::vector<float>& p, const std::vector<float>& q){
    check_same_size(p, q, "bhattacharyya_coefficient");
    check_non_empty(p, "bhattacharyya_coefficient");
    double sp = checked_sum(p, "bhattacharyya_coefficient");
    double sq = checked_sum(q, "bhattacharyya_coefficient");

    const double inv_sp = 1.0 / sp;
    const double inv_sq = 1.0 / sq;
    double bc = 0.0;
    for(std::size_t i = 0; i < p.size(); ++i){
        bc += std::sqrt((static_cast<double>(p[i]) * inv_sp) * (static_cast<double>(q[i]) * inv_sq));
    }
    return std::min(bc, 1.0);
}

double Distance::bhattacharyya_distance(const std::vector<float>& p, const std::vector<float>& q){
    double bc = bhattacharyya_coefficient(p, q);
    if(bc <= 0.0) return std::numeric_limits<double>::infinity(); // no overlap
    if(bc >= 1.0) return 0.0;                                     // avoid -0 from -log(1)
    return -std::log(bc);
}

// ---------------- Sequences ----------------

double Distance::dtw(const std::vector<float>& a, const std::vector<float>& b, int window){
    if(a.empty() || b.empty()){
        throw std::invalid_argument("dtw: sequences must not be empty");
    }
    const long n = static_cast<long>(a.size());
    const long m = static_cast<long>(b.size());

    // A band narrower than the length difference cannot reach the end cell.
    long w = (window < 0) ? std::max(n, m) : std::max<long>(window, std::labs(n - m));

    const double INF = std::numeric_limits<double>::infinity();
    // Two rolling rows of the (n+1) x (m+1) cost matrix, so memory is O(m).
    // Only reset boundary guard cells per row so banded DTW runs in O(n * w).
    std::vector<double> prev(static_cast<std::size_t>(m + 1), INF);
    std::vector<double> curr(static_cast<std::size_t>(m + 1), INF);
    prev[0] = 0.0;
    const float* ad = a.data();
    const float* bd = b.data();

    for(long i = 1; i <= n; ++i){
        const double ai = static_cast<double>(ad[i - 1]);
        const long j_lo = std::max<long>(1, i - w);
        const long j_hi = std::min<long>(m, i + w);
        curr[static_cast<std::size_t>(j_lo - 1)] = INF;
        if(j_hi < m) curr[static_cast<std::size_t>(j_hi + 1)] = INF;

        double left = INF;
        double diag = prev[static_cast<std::size_t>(j_lo - 1)];
        const double* p = prev.data();
        double* c = curr.data();
        for(long j = j_lo; j <= j_hi; ++j){
            const double up = p[j];
            double best = up < left ? up : left;
            if(diag < best) best = diag;
            diag = up;
            left = std::fabs(ai - static_cast<double>(bd[j - 1])) + best;
            c[j] = left;
        }
        std::swap(prev, curr);
    }
    return prev[static_cast<std::size_t>(m)];
}

// ---------------- Statistical ----------------

Tensor Distance::covariance(const Tensor& samples){
    const auto& shape = samples.get_shape();
    if(shape.size() != 2){
        throw std::invalid_argument("covariance: samples must be a 2D tensor {n_samples, n_features}");
    }
    const int n = shape[0];
    const int d = shape[1];
    if(n < 2){
        throw std::invalid_argument("covariance: need at least 2 samples");
    }

    const float* S = samples.raw_data().data();
    const std::size_t ds = static_cast<std::size_t>(d);
    std::vector<double> mean(ds, 0.0);
    for(int i = 0; i < n; ++i){
        const float* row = S + static_cast<std::size_t>(i) * ds;
        for(int j = 0; j < d; ++j) mean[static_cast<std::size_t>(j)] += static_cast<double>(row[j]);
    }
    const double inv_n = 1.0 / static_cast<double>(n);
    for(int j = 0; j < d; ++j) mean[static_cast<std::size_t>(j)] *= inv_n;

    // Accumulate upper triangle of centered X^T X via cache-blocked SIMD SYRK.
    std::vector<double> acc(ds * ds, 0.0);
    constexpr int NB = 64;
    const int panel_cols = std::min(n, NB);
    std::vector<double> panel(ds * static_cast<std::size_t>(panel_cols));

    for(int i0 = 0; i0 < n; i0 += NB){
        const int nb = std::min(NB, n - i0);
        const std::size_t nbs = static_cast<std::size_t>(nb);
        constexpr int CS = 16;
        for(int c0 = 0; c0 < d; c0 += CS){
            const int c_end = std::min(c0 + CS, d);
            for(int p = 0; p < nb; ++p){
                const float* row = S + static_cast<std::size_t>(i0 + p) * ds;
                for(int r = c0; r < c_end; ++r){
                    panel[static_cast<std::size_t>(r) * nbs + static_cast<std::size_t>(p)] =
                        static_cast<double>(row[r]) - mean[static_cast<std::size_t>(r)];
                }
            }
        }
        cortex_simd::syrk_nt_upper_f64(d, nb, 1.0, panel.data(), nbs, acc.data(), ds);
    }

    Tensor cov({d, d});
    float* out = cov.raw_data().data();
    const double inv_nm1 = 1.0 / static_cast<double>(n - 1);
    for(int r = 0; r < d; ++r){
        const double* src = &acc[static_cast<std::size_t>(r) * ds];
        for(int c = r; c < d; ++c){
            float v = static_cast<float>(src[c] * inv_nm1);
            out[static_cast<std::size_t>(r) * ds + static_cast<std::size_t>(c)] = v;
            out[static_cast<std::size_t>(c) * ds + static_cast<std::size_t>(r)] = v;
        }
    }
    return cov;
}

double Distance::mahalanobis(const std::vector<float>& x, const std::vector<float>& y, const Tensor& cov){
    check_same_size(x, y, "mahalanobis");
    check_non_empty(x, "mahalanobis");
    const int d = static_cast<int>(x.size());
    const std::size_t ds = static_cast<std::size_t>(d);
    const auto& shape = cov.get_shape();
    if(shape.size() != 2 || shape[0] != d || shape[1] != d){
        throw std::invalid_argument("mahalanobis: cov must be a {d, d} tensor matching the vector size");
    }

    const float* C = cov.raw_data().data();

    // Cholesky factorisation cov = L * L^T (fails unless cov is symmetric positive definite).
    std::vector<double> L(ds * ds, 0.0);
    for(int i = 0; i < d; ++i){
        double* Li = &L[static_cast<std::size_t>(i) * ds];
        const float* Ci = C + static_cast<std::size_t>(i) * ds;
        for(int j = 0; j <= i; ++j){
            const double cij = static_cast<double>(Ci[j]);
            const double cji = static_cast<double>(C[static_cast<std::size_t>(j) * ds + static_cast<std::size_t>(i)]);
            if(std::fabs(cij - cji) > 1e-5 * (1.0 + std::fabs(cij))){
                throw std::invalid_argument("mahalanobis: covariance matrix must be symmetric");
            }
            const double* Lj = &L[static_cast<std::size_t>(j) * ds];
            double s = cij - cortex_simd::dot_f64(Li, Lj, static_cast<std::size_t>(j));
            if(i == j){
                if(s <= 0.0){
                    throw std::invalid_argument("mahalanobis: covariance matrix must be positive definite");
                }
                Li[i] = std::sqrt(s);
            } else {
                Li[j] = s / Lj[j];
            }
        }
    }

    // Solve L z = (x - y) by forward substitution; then distance = ||z||_2.
    // (x-y)^T cov^-1 (x-y) = (L^-1 (x-y))^T (L^-1 (x-y)), so no explicit inverse is needed.
    std::vector<double> z(ds);
    double sq = 0.0;
    for(int i = 0; i < d; ++i){
        const double* Li = &L[static_cast<std::size_t>(i) * ds];
        double s = (static_cast<double>(x[static_cast<std::size_t>(i)]) - static_cast<double>(y[static_cast<std::size_t>(i)]))
                 - cortex_simd::dot_f64(Li, z.data(), static_cast<std::size_t>(i));
        double zi = s / Li[i];
        z[static_cast<std::size_t>(i)] = zi;
        sq += zi * zi;
    }
    return std::sqrt(sq);
}
