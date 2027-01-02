#pragma once

#include <cmath>
#include <cstddef>
#include <algorithm>

// Portable SIMD detection with explicit override (-DCORTEX_DISABLE_SIMD) for
// testing/benchmarking the scalar fallback path on any architecture.
#if !defined(CORTEX_DISABLE_SIMD) && defined(__ARM_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
#define CORTEX_USE_NEON 1
#include <arm_neon.h>
#else
#define CORTEX_USE_NEON 0
#endif

#if !defined(CORTEX_DISABLE_SIMD) && !CORTEX_USE_NEON && defined(__AVX2__)
#define CORTEX_USE_AVX2 1
#include <immintrin.h>
#else
#define CORTEX_USE_AVX2 0
#endif

namespace cortex_simd {

#if CORTEX_USE_AVX2
inline __m256d fmadd_pd(__m256d a, __m256d b, __m256d c) {
#if defined(__FMA__)
    return _mm256_fmadd_pd(a, b, c);
#else
    return _mm256_add_pd(_mm256_mul_pd(a, b), c);
#endif
}

inline __m256 fmadd_ps(__m256 a, __m256 b, __m256 c) {
#if defined(__FMA__)
    return _mm256_fmadd_ps(a, b, c);
#else
    return _mm256_add_ps(_mm256_mul_ps(a, b), c);
#endif
}

inline double hsum_pd(__m256d v) {
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    __m128d s = _mm_add_pd(lo, hi);
    __m128d shuf = _mm_unpackhi_pd(s, s);
    return _mm_cvtsd_f64(_mm_add_sd(s, shuf));
}

inline float hsum_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s);
    __m128 sums = _mm_add_ps(s, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    return _mm_cvtss_f32(_mm_add_ss(sums, shuf));
}
#endif

// ============================================================================
// 1. Float32 GEMV: y[i] = b[i] + sum_j W[i * in + j] * x[j]
//    4-row register-blocked microkernel sharing x loads across 4 output rows.
// ============================================================================
inline void gemv_f32(int out_features, int in_features,
                     const float* W, const float* x, const float* b, float* y) {
    const std::size_t in = static_cast<std::size_t>(in_features);
    int i = 0;

#if CORTEX_USE_NEON
    for (; i + 3 < out_features; i += 4) {
        const float* w0 = W + static_cast<std::size_t>(i) * in;
        const float* w1 = w0 + in;
        const float* w2 = w1 + in;
        const float* w3 = w2 + in;

        float32x4_t a0 = vdupq_n_f32(0.0f);
        float32x4_t a1 = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f);
        float32x4_t a3 = vdupq_n_f32(0.0f);
        float32x4_t b0 = vdupq_n_f32(0.0f);
        float32x4_t b1 = vdupq_n_f32(0.0f);
        float32x4_t b2 = vdupq_n_f32(0.0f);
        float32x4_t b3 = vdupq_n_f32(0.0f);

        std::size_t j = 0;
        for (; j + 7 < in; j += 8) {
            float32x4_t xv0 = vld1q_f32(x + j);
            float32x4_t xv1 = vld1q_f32(x + j + 4);
            a0 = vfmaq_f32(a0, vld1q_f32(w0 + j), xv0);
            b0 = vfmaq_f32(b0, vld1q_f32(w0 + j + 4), xv1);
            a1 = vfmaq_f32(a1, vld1q_f32(w1 + j), xv0);
            b1 = vfmaq_f32(b1, vld1q_f32(w1 + j + 4), xv1);
            a2 = vfmaq_f32(a2, vld1q_f32(w2 + j), xv0);
            b2 = vfmaq_f32(b2, vld1q_f32(w2 + j + 4), xv1);
            a3 = vfmaq_f32(a3, vld1q_f32(w3 + j), xv0);
            b3 = vfmaq_f32(b3, vld1q_f32(w3 + j + 4), xv1);
        }
        a0 = vaddq_f32(a0, b0);
        a1 = vaddq_f32(a1, b1);
        a2 = vaddq_f32(a2, b2);
        a3 = vaddq_f32(a3, b3);
        for (; j + 3 < in; j += 4) {
            float32x4_t xv = vld1q_f32(x + j);
            a0 = vfmaq_f32(a0, vld1q_f32(w0 + j), xv);
            a1 = vfmaq_f32(a1, vld1q_f32(w1 + j), xv);
            a2 = vfmaq_f32(a2, vld1q_f32(w2 + j), xv);
            a3 = vfmaq_f32(a3, vld1q_f32(w3 + j), xv);
        }

        float s0 = b[i] + vaddvq_f32(a0);
        float s1 = b[i + 1] + vaddvq_f32(a1);
        float s2 = b[i + 2] + vaddvq_f32(a2);
        float s3 = b[i + 3] + vaddvq_f32(a3);
        for (; j < in; ++j) {
            float xj = x[j];
            s0 += w0[j] * xj;
            s1 += w1[j] * xj;
            s2 += w2[j] * xj;
            s3 += w3[j] * xj;
        }
        y[i] = s0;
        y[i + 1] = s1;
        y[i + 2] = s2;
        y[i + 3] = s3;
    }
    for (; i < out_features; ++i) {
        const float* w0 = W + static_cast<std::size_t>(i) * in;
        float32x4_t a0 = vdupq_n_f32(0.0f);
        float32x4_t a1 = vdupq_n_f32(0.0f);
        std::size_t j = 0;
        for (; j + 7 < in; j += 8) {
            a0 = vfmaq_f32(a0, vld1q_f32(w0 + j), vld1q_f32(x + j));
            a1 = vfmaq_f32(a1, vld1q_f32(w0 + j + 4), vld1q_f32(x + j + 4));
        }
        a0 = vaddq_f32(a0, a1);
        for (; j + 3 < in; j += 4) {
            a0 = vfmaq_f32(a0, vld1q_f32(w0 + j), vld1q_f32(x + j));
        }
        float s = b[i] + vaddvq_f32(a0);
        for (; j < in; ++j) s += w0[j] * x[j];
        y[i] = s;
    }
#elif CORTEX_USE_AVX2
    for (; i + 3 < out_features; i += 4) {
        const float* w0 = W + static_cast<std::size_t>(i) * in;
        const float* w1 = w0 + in;
        const float* w2 = w1 + in;
        const float* w3 = w2 + in;

        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        std::size_t j = 0;
        for (; j + 7 < in; j += 8) {
            __m256 xv = _mm256_loadu_ps(x + j);
            a0 = fmadd_ps(_mm256_loadu_ps(w0 + j), xv, a0);
            a1 = fmadd_ps(_mm256_loadu_ps(w1 + j), xv, a1);
            a2 = fmadd_ps(_mm256_loadu_ps(w2 + j), xv, a2);
            a3 = fmadd_ps(_mm256_loadu_ps(w3 + j), xv, a3);
        }
        float s0 = b[i] + hsum_ps(a0);
        float s1 = b[i + 1] + hsum_ps(a1);
        float s2 = b[i + 2] + hsum_ps(a2);
        float s3 = b[i + 3] + hsum_ps(a3);
        for (; j < in; ++j) {
            float xj = x[j];
            s0 += w0[j] * xj;
            s1 += w1[j] * xj;
            s2 += w2[j] * xj;
            s3 += w3[j] * xj;
        }
        y[i] = s0;
        y[i + 1] = s1;
        y[i + 2] = s2;
        y[i + 3] = s3;
    }
    for (; i < out_features; ++i) {
        const float* w0 = W + static_cast<std::size_t>(i) * in;
        __m256 a0 = _mm256_setzero_ps();
        std::size_t j = 0;
        for (; j + 7 < in; j += 8) {
            a0 = fmadd_ps(_mm256_loadu_ps(w0 + j), _mm256_loadu_ps(x + j), a0);
        }
        float s = b[i] + hsum_ps(a0);
        for (; j < in; ++j) s += w0[j] * x[j];
        y[i] = s;
    }
#else
    for (; i + 3 < out_features; i += 4) {
        const float* w0 = W + static_cast<std::size_t>(i) * in;
        const float* w1 = w0 + in;
        const float* w2 = w1 + in;
        const float* w3 = w2 + in;
        float s0 = b[i], s1 = b[i + 1], s2 = b[i + 2], s3 = b[i + 3];
        for (std::size_t j = 0; j < in; ++j) {
            float xj = x[j];
            s0 += w0[j] * xj;
            s1 += w1[j] * xj;
            s2 += w2[j] * xj;
            s3 += w3[j] * xj;
        }
        y[i] = s0;
        y[i + 1] = s1;
        y[i + 2] = s2;
        y[i + 3] = s3;
    }
    for (; i < out_features; ++i) {
        const float* w0 = W + static_cast<std::size_t>(i) * in;
        float s = b[i];
        for (std::size_t j = 0; j < in; ++j) s += w0[j] * x[j];
        y[i] = s;
    }
#endif
}

// ============================================================================
// 2. Float64 dot product & AXPY
// ============================================================================
inline double dot_f64(const double* a, const double* b, std::size_t n) {
    std::size_t i = 0;
#if CORTEX_USE_NEON
    float64x2_t acc0 = vdupq_n_f64(0.0);
    float64x2_t acc1 = vdupq_n_f64(0.0);
    float64x2_t acc2 = vdupq_n_f64(0.0);
    float64x2_t acc3 = vdupq_n_f64(0.0);
    for (; i + 7 < n; i += 8) {
        acc0 = vfmaq_f64(acc0, vld1q_f64(a + i), vld1q_f64(b + i));
        acc1 = vfmaq_f64(acc1, vld1q_f64(a + i + 2), vld1q_f64(b + i + 2));
        acc2 = vfmaq_f64(acc2, vld1q_f64(a + i + 4), vld1q_f64(b + i + 4));
        acc3 = vfmaq_f64(acc3, vld1q_f64(a + i + 6), vld1q_f64(b + i + 6));
    }
    acc0 = vaddq_f64(vaddq_f64(acc0, acc1), vaddq_f64(acc2, acc3));
    for (; i + 1 < n; i += 2) {
        acc0 = vfmaq_f64(acc0, vld1q_f64(a + i), vld1q_f64(b + i));
    }
    double s = vaddvq_f64(acc0);
    if (i < n) s += a[i] * b[i];
    return s;
#elif CORTEX_USE_AVX2
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    for (; i + 7 < n; i += 8) {
        acc0 = fmadd_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i), acc0);
        acc1 = fmadd_pd(_mm256_loadu_pd(a + i + 4), _mm256_loadu_pd(b + i + 4), acc1);
    }
    acc0 = _mm256_add_pd(acc0, acc1);
    for (; i + 3 < n; i += 4) {
        acc0 = fmadd_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i), acc0);
    }
    double s = hsum_pd(acc0);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
#else
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    for (; i + 3 < n; i += 4) {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    double s = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
#endif
}

inline void axpy_f64(double* y, const double* x, double alpha, std::size_t n) {
    std::size_t i = 0;
#if CORTEX_USE_NEON
    float64x2_t av = vdupq_n_f64(alpha);
    for (; i + 7 < n; i += 8) {
        vst1q_f64(y + i,     vfmaq_f64(vld1q_f64(y + i),     vld1q_f64(x + i),     av));
        vst1q_f64(y + i + 2, vfmaq_f64(vld1q_f64(y + i + 2), vld1q_f64(x + i + 2), av));
        vst1q_f64(y + i + 4, vfmaq_f64(vld1q_f64(y + i + 4), vld1q_f64(x + i + 4), av));
        vst1q_f64(y + i + 6, vfmaq_f64(vld1q_f64(y + i + 6), vld1q_f64(x + i + 6), av));
    }
    for (; i + 1 < n; i += 2) {
        vst1q_f64(y + i, vfmaq_f64(vld1q_f64(y + i), vld1q_f64(x + i), av));
    }
    if (i < n) y[i] += alpha * x[i];
#elif CORTEX_USE_AVX2
    __m256d av = _mm256_set1_pd(alpha);
    for (; i + 7 < n; i += 8) {
        _mm256_storeu_pd(y + i,     fmadd_pd(_mm256_loadu_pd(x + i),     av, _mm256_loadu_pd(y + i)));
        _mm256_storeu_pd(y + i + 4, fmadd_pd(_mm256_loadu_pd(x + i + 4), av, _mm256_loadu_pd(y + i + 4)));
    }
    for (; i + 3 < n; i += 4) {
        _mm256_storeu_pd(y + i, fmadd_pd(_mm256_loadu_pd(x + i), av, _mm256_loadu_pd(y + i)));
    }
    for (; i < n; ++i) y[i] += alpha * x[i];
#else
    for (; i + 3 < n; i += 4) {
        y[i]     += alpha * x[i];
        y[i + 1] += alpha * x[i + 1];
        y[i + 2] += alpha * x[i + 2];
        y[i + 3] += alpha * x[i + 3];
    }
    for (; i < n; ++i) y[i] += alpha * x[i];
#endif
}

inline void add_f64(double* y, const double* x, std::size_t n) {
    std::size_t i = 0;
#if CORTEX_USE_NEON
    for (; i + 7 < n; i += 8) {
        vst1q_f64(y + i,     vaddq_f64(vld1q_f64(y + i),     vld1q_f64(x + i)));
        vst1q_f64(y + i + 2, vaddq_f64(vld1q_f64(y + i + 2), vld1q_f64(x + i + 2)));
        vst1q_f64(y + i + 4, vaddq_f64(vld1q_f64(y + i + 4), vld1q_f64(x + i + 4)));
        vst1q_f64(y + i + 6, vaddq_f64(vld1q_f64(y + i + 6), vld1q_f64(x + i + 6)));
    }
    for (; i + 1 < n; i += 2) {
        vst1q_f64(y + i, vaddq_f64(vld1q_f64(y + i), vld1q_f64(x + i)));
    }
    if (i < n) y[i] += x[i];
#elif CORTEX_USE_AVX2
    for (; i + 7 < n; i += 8) {
        _mm256_storeu_pd(y + i,     _mm256_add_pd(_mm256_loadu_pd(y + i),     _mm256_loadu_pd(x + i)));
        _mm256_storeu_pd(y + i + 4, _mm256_add_pd(_mm256_loadu_pd(y + i + 4), _mm256_loadu_pd(x + i + 4)));
    }
    for (; i + 3 < n; i += 4) {
        _mm256_storeu_pd(y + i, _mm256_add_pd(_mm256_loadu_pd(y + i), _mm256_loadu_pd(x + i)));
    }
    for (; i < n; ++i) y[i] += x[i];
#else
    for (; i + 3 < n; i += 4) {
        y[i]     += x[i];
        y[i + 1] += x[i + 1];
        y[i + 2] += x[i + 2];
        y[i + 3] += x[i + 3];
    }
    for (; i < n; ++i) y[i] += x[i];
#endif
}

inline void scale_f64(double* x, double alpha, std::size_t n) {
    std::size_t i = 0;
#if CORTEX_USE_NEON
    float64x2_t av = vdupq_n_f64(alpha);
    for (; i + 7 < n; i += 8) {
        vst1q_f64(x + i,     vmulq_f64(vld1q_f64(x + i),     av));
        vst1q_f64(x + i + 2, vmulq_f64(vld1q_f64(x + i + 2), av));
        vst1q_f64(x + i + 4, vmulq_f64(vld1q_f64(x + i + 4), av));
        vst1q_f64(x + i + 6, vmulq_f64(vld1q_f64(x + i + 6), av));
    }
    for (; i + 1 < n; i += 2) {
        vst1q_f64(x + i, vmulq_f64(vld1q_f64(x + i), av));
    }
    if (i < n) x[i] *= alpha;
#elif CORTEX_USE_AVX2
    __m256d av = _mm256_set1_pd(alpha);
    for (; i + 3 < n; i += 4) {
        _mm256_storeu_pd(x + i, _mm256_mul_pd(_mm256_loadu_pd(x + i), av));
    }
    for (; i < n; ++i) x[i] *= alpha;
#else
    for (; i < n; ++i) x[i] *= alpha;
#endif
}

// ============================================================================
// 3. Mixed Float32 * Float64 dot product & AXPY (accumulated in double)
// ============================================================================
inline double dot_f32_f64(const float* a, const double* b, std::size_t n) {
    std::size_t i = 0;
#if CORTEX_USE_NEON
    float64x2_t acc0 = vdupq_n_f64(0.0);
    float64x2_t acc1 = vdupq_n_f64(0.0);
    float64x2_t acc2 = vdupq_n_f64(0.0);
    float64x2_t acc3 = vdupq_n_f64(0.0);
    for (; i + 7 < n; i += 8) {
        float32x4_t f0 = vld1q_f32(a + i);
        float32x4_t f1 = vld1q_f32(a + i + 4);
        acc0 = vfmaq_f64(acc0, vcvt_f64_f32(vget_low_f32(f0)), vld1q_f64(b + i));
        acc1 = vfmaq_f64(acc1, vcvt_high_f64_f32(f0),          vld1q_f64(b + i + 2));
        acc2 = vfmaq_f64(acc2, vcvt_f64_f32(vget_low_f32(f1)), vld1q_f64(b + i + 4));
        acc3 = vfmaq_f64(acc3, vcvt_high_f64_f32(f1),          vld1q_f64(b + i + 6));
    }
    acc0 = vaddq_f64(vaddq_f64(acc0, acc1), vaddq_f64(acc2, acc3));
    for (; i + 3 < n; i += 4) {
        float32x4_t f0 = vld1q_f32(a + i);
        acc0 = vfmaq_f64(acc0, vcvt_f64_f32(vget_low_f32(f0)), vld1q_f64(b + i));
        acc0 = vfmaq_f64(acc0, vcvt_high_f64_f32(f0),          vld1q_f64(b + i + 2));
    }
    double s = vaddvq_f64(acc0);
    for (; i < n; ++i) s += static_cast<double>(a[i]) * b[i];
    return s;
#elif CORTEX_USE_AVX2
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    for (; i + 7 < n; i += 8) {
        __m256d d0 = _mm256_cvtps_pd(_mm_loadu_ps(a + i));
        __m256d d1 = _mm256_cvtps_pd(_mm_loadu_ps(a + i + 4));
        acc0 = fmadd_pd(d0, _mm256_loadu_pd(b + i), acc0);
        acc1 = fmadd_pd(d1, _mm256_loadu_pd(b + i + 4), acc1);
    }
    acc0 = _mm256_add_pd(acc0, acc1);
    for (; i + 3 < n; i += 4) {
        __m256d d0 = _mm256_cvtps_pd(_mm_loadu_ps(a + i));
        acc0 = fmadd_pd(d0, _mm256_loadu_pd(b + i), acc0);
    }
    double s = hsum_pd(acc0);
    for (; i < n; ++i) s += static_cast<double>(a[i]) * b[i];
    return s;
#else
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    for (; i + 3 < n; i += 4) {
        s0 += static_cast<double>(a[i])     * b[i];
        s1 += static_cast<double>(a[i + 1]) * b[i + 1];
        s2 += static_cast<double>(a[i + 2]) * b[i + 2];
        s3 += static_cast<double>(a[i + 3]) * b[i + 3];
    }
    double s = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) s += static_cast<double>(a[i]) * b[i];
    return s;
#endif
}

// 4-row simultaneous dot(r_k, b) sharing loads of b across 4 float rows.
inline void dot4_f32_f64(const float* r0, const float* r1, const float* r2, const float* r3,
                         const double* b, std::size_t n,
                         double& s0, double& s1, double& s2, double& s3) {
    std::size_t i = 0;
#if CORTEX_USE_NEON
    float64x2_t a0_lo = vdupq_n_f64(0.0), a0_hi = vdupq_n_f64(0.0);
    float64x2_t a1_lo = vdupq_n_f64(0.0), a1_hi = vdupq_n_f64(0.0);
    float64x2_t a2_lo = vdupq_n_f64(0.0), a2_hi = vdupq_n_f64(0.0);
    float64x2_t a3_lo = vdupq_n_f64(0.0), a3_hi = vdupq_n_f64(0.0);
    for (; i + 3 < n; i += 4) {
        float64x2_t b0 = vld1q_f64(b + i);
        float64x2_t b1 = vld1q_f64(b + i + 2);
        float32x4_t f0 = vld1q_f32(r0 + i);
        float32x4_t f1 = vld1q_f32(r1 + i);
        float32x4_t f2 = vld1q_f32(r2 + i);
        float32x4_t f3 = vld1q_f32(r3 + i);
        a0_lo = vfmaq_f64(a0_lo, vcvt_f64_f32(vget_low_f32(f0)), b0);
        a0_hi = vfmaq_f64(a0_hi, vcvt_high_f64_f32(f0),          b1);
        a1_lo = vfmaq_f64(a1_lo, vcvt_f64_f32(vget_low_f32(f1)), b0);
        a1_hi = vfmaq_f64(a1_hi, vcvt_high_f64_f32(f1),          b1);
        a2_lo = vfmaq_f64(a2_lo, vcvt_f64_f32(vget_low_f32(f2)), b0);
        a2_hi = vfmaq_f64(a2_hi, vcvt_high_f64_f32(f2),          b1);
        a3_lo = vfmaq_f64(a3_lo, vcvt_f64_f32(vget_low_f32(f3)), b0);
        a3_hi = vfmaq_f64(a3_hi, vcvt_high_f64_f32(f3),          b1);
    }
    s0 = vaddvq_f64(vaddq_f64(a0_lo, a0_hi));
    s1 = vaddvq_f64(vaddq_f64(a1_lo, a1_hi));
    s2 = vaddvq_f64(vaddq_f64(a2_lo, a2_hi));
    s3 = vaddvq_f64(vaddq_f64(a3_lo, a3_hi));
    for (; i < n; ++i) {
        double bi = b[i];
        s0 += static_cast<double>(r0[i]) * bi;
        s1 += static_cast<double>(r1[i]) * bi;
        s2 += static_cast<double>(r2[i]) * bi;
        s3 += static_cast<double>(r3[i]) * bi;
    }
#elif CORTEX_USE_AVX2
    __m256d a0 = _mm256_setzero_pd();
    __m256d a1 = _mm256_setzero_pd();
    __m256d a2 = _mm256_setzero_pd();
    __m256d a3 = _mm256_setzero_pd();
    for (; i + 3 < n; i += 4) {
        __m256d bv = _mm256_loadu_pd(b + i);
        a0 = fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(r0 + i)), bv, a0);
        a1 = fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(r1 + i)), bv, a1);
        a2 = fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(r2 + i)), bv, a2);
        a3 = fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(r3 + i)), bv, a3);
    }
    s0 = hsum_pd(a0);
    s1 = hsum_pd(a1);
    s2 = hsum_pd(a2);
    s3 = hsum_pd(a3);
    for (; i < n; ++i) {
        double bi = b[i];
        s0 += static_cast<double>(r0[i]) * bi;
        s1 += static_cast<double>(r1[i]) * bi;
        s2 += static_cast<double>(r2[i]) * bi;
        s3 += static_cast<double>(r3[i]) * bi;
    }
#else
    s0 = s1 = s2 = s3 = 0.0;
    for (; i < n; ++i) {
        double bi = b[i];
        s0 += static_cast<double>(r0[i]) * bi;
        s1 += static_cast<double>(r1[i]) * bi;
        s2 += static_cast<double>(r2[i]) * bi;
        s3 += static_cast<double>(r3[i]) * bi;
    }
#endif
}

inline void axpy_f32_f64(double* y, const float* x, double alpha, std::size_t n) {
    std::size_t i = 0;
#if CORTEX_USE_NEON
    float64x2_t av = vdupq_n_f64(alpha);
    for (; i + 3 < n; i += 4) {
        float32x4_t xf = vld1q_f32(x + i);
        vst1q_f64(y + i,     vfmaq_f64(vld1q_f64(y + i),     vcvt_f64_f32(vget_low_f32(xf)), av));
        vst1q_f64(y + i + 2, vfmaq_f64(vld1q_f64(y + i + 2), vcvt_high_f64_f32(xf),          av));
    }
    for (; i < n; ++i) y[i] += static_cast<double>(x[i]) * alpha;
#elif CORTEX_USE_AVX2
    __m256d av = _mm256_set1_pd(alpha);
    for (; i + 3 < n; i += 4) {
        __m256d xd = _mm256_cvtps_pd(_mm_loadu_ps(x + i));
        _mm256_storeu_pd(y + i, fmadd_pd(xd, av, _mm256_loadu_pd(y + i)));
    }
    for (; i < n; ++i) y[i] += static_cast<double>(x[i]) * alpha;
#else
    for (; i < n; ++i) y[i] += static_cast<double>(x[i]) * alpha;
#endif
}

inline void axpy4_f32_f64(double* y,
                          const float* r0, const float* r1, const float* r2, const float* r3,
                          double a0, double a1, double a2, double a3, std::size_t n) {
    std::size_t i = 0;
#if CORTEX_USE_NEON
    float64x2_t v0 = vdupq_n_f64(a0);
    float64x2_t v1 = vdupq_n_f64(a1);
    float64x2_t v2 = vdupq_n_f64(a2);
    float64x2_t v3 = vdupq_n_f64(a3);
    for (; i + 3 < n; i += 4) {
        float64x2_t y0 = vld1q_f64(y + i);
        float64x2_t y1 = vld1q_f64(y + i + 2);
        float32x4_t f0 = vld1q_f32(r0 + i);
        float32x4_t f1 = vld1q_f32(r1 + i);
        float32x4_t f2 = vld1q_f32(r2 + i);
        float32x4_t f3 = vld1q_f32(r3 + i);
        y0 = vfmaq_f64(y0, vcvt_f64_f32(vget_low_f32(f0)), v0);
        y1 = vfmaq_f64(y1, vcvt_high_f64_f32(f0),          v0);
        y0 = vfmaq_f64(y0, vcvt_f64_f32(vget_low_f32(f1)), v1);
        y1 = vfmaq_f64(y1, vcvt_high_f64_f32(f1),          v1);
        y0 = vfmaq_f64(y0, vcvt_f64_f32(vget_low_f32(f2)), v2);
        y1 = vfmaq_f64(y1, vcvt_high_f64_f32(f2),          v2);
        y0 = vfmaq_f64(y0, vcvt_f64_f32(vget_low_f32(f3)), v3);
        y1 = vfmaq_f64(y1, vcvt_high_f64_f32(f3),          v3);
        vst1q_f64(y + i,     y0);
        vst1q_f64(y + i + 2, y1);
    }
    for (; i < n; ++i) {
        y[i] += static_cast<double>(r0[i]) * a0 + static_cast<double>(r1[i]) * a1
              + static_cast<double>(r2[i]) * a2 + static_cast<double>(r3[i]) * a3;
    }
#elif CORTEX_USE_AVX2
    __m256d v0 = _mm256_set1_pd(a0);
    __m256d v1 = _mm256_set1_pd(a1);
    __m256d v2 = _mm256_set1_pd(a2);
    __m256d v3 = _mm256_set1_pd(a3);
    for (; i + 3 < n; i += 4) {
        __m256d yv = _mm256_loadu_pd(y + i);
        yv = fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(r0 + i)), v0, yv);
        yv = fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(r1 + i)), v1, yv);
        yv = fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(r2 + i)), v2, yv);
        yv = fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(r3 + i)), v3, yv);
        _mm256_storeu_pd(y + i, yv);
    }
    for (; i < n; ++i) {
        y[i] += static_cast<double>(r0[i]) * a0 + static_cast<double>(r1[i]) * a1
              + static_cast<double>(r2[i]) * a2 + static_cast<double>(r3[i]) * a3;
    }
#else
    for (; i < n; ++i) {
        y[i] += static_cast<double>(r0[i]) * a0 + static_cast<double>(r1[i]) * a1
              + static_cast<double>(r2[i]) * a2 + static_cast<double>(r3[i]) * a3;
    }
#endif
}

// ============================================================================
// 4. Float64 GEMM / SYRK kernels
// ============================================================================

// Microkernel: accumulate C[0..3, 0..3] += alpha * (A[0..3, 0..K-1] * B[0..3, 0..K-1]^T)
// where A has stride lda, B has stride ldb, C has stride ldc.
inline void gemm_nt_4x4_accum_f64(int K, double alpha,
                                  const double* A, std::size_t lda,
                                  const double* B, std::size_t ldb,
                                  double* C, std::size_t ldc) {
    const double* a0 = A;
    const double* a1 = a0 + lda;
    const double* a2 = a1 + lda;
    const double* a3 = a2 + lda;
    const double* b0 = B;
    const double* b1 = b0 + ldb;
    const double* b2 = b1 + ldb;
    const double* b3 = b2 + ldb;

#if CORTEX_USE_NEON
    float64x2_t c00 = vdupq_n_f64(0.0), c01 = vdupq_n_f64(0.0), c02 = vdupq_n_f64(0.0), c03 = vdupq_n_f64(0.0);
    float64x2_t c10 = vdupq_n_f64(0.0), c11 = vdupq_n_f64(0.0), c12 = vdupq_n_f64(0.0), c13 = vdupq_n_f64(0.0);
    float64x2_t c20 = vdupq_n_f64(0.0), c21 = vdupq_n_f64(0.0), c22 = vdupq_n_f64(0.0), c23 = vdupq_n_f64(0.0);
    float64x2_t c30 = vdupq_n_f64(0.0), c31 = vdupq_n_f64(0.0), c32 = vdupq_n_f64(0.0), c33 = vdupq_n_f64(0.0);

    int k = 0;
    for (; k + 1 < K; k += 2) {
        float64x2_t av0 = vld1q_f64(a0 + k);
        float64x2_t av1 = vld1q_f64(a1 + k);
        float64x2_t av2 = vld1q_f64(a2 + k);
        float64x2_t av3 = vld1q_f64(a3 + k);
        float64x2_t bv0 = vld1q_f64(b0 + k);
        float64x2_t bv1 = vld1q_f64(b1 + k);
        float64x2_t bv2 = vld1q_f64(b2 + k);
        float64x2_t bv3 = vld1q_f64(b3 + k);

        c00 = vfmaq_f64(c00, av0, bv0); c01 = vfmaq_f64(c01, av0, bv1);
        c02 = vfmaq_f64(c02, av0, bv2); c03 = vfmaq_f64(c03, av0, bv3);

        c10 = vfmaq_f64(c10, av1, bv0); c11 = vfmaq_f64(c11, av1, bv1);
        c12 = vfmaq_f64(c12, av1, bv2); c13 = vfmaq_f64(c13, av1, bv3);

        c20 = vfmaq_f64(c20, av2, bv0); c21 = vfmaq_f64(c21, av2, bv1);
        c22 = vfmaq_f64(c22, av2, bv2); c23 = vfmaq_f64(c23, av2, bv3);

        c30 = vfmaq_f64(c30, av3, bv0); c31 = vfmaq_f64(c31, av3, bv1);
        c32 = vfmaq_f64(c32, av3, bv2); c33 = vfmaq_f64(c33, av3, bv3);
    }

    float64x2_t r0_lo = vpaddq_f64(c00, c01), r0_hi = vpaddq_f64(c02, c03);
    float64x2_t r1_lo = vpaddq_f64(c10, c11), r1_hi = vpaddq_f64(c12, c13);
    float64x2_t r2_lo = vpaddq_f64(c20, c21), r2_hi = vpaddq_f64(c22, c23);
    float64x2_t r3_lo = vpaddq_f64(c30, c31), r3_hi = vpaddq_f64(c32, c33);

    if (k < K) {
        const double blo_arr[2] = {b0[k], b1[k]};
        const double bhi_arr[2] = {b2[k], b3[k]};
        float64x2_t blo = vld1q_f64(blo_arr);
        float64x2_t bhi = vld1q_f64(bhi_arr);
        r0_lo = vfmaq_f64(r0_lo, vdupq_n_f64(a0[k]), blo);
        r0_hi = vfmaq_f64(r0_hi, vdupq_n_f64(a0[k]), bhi);
        r1_lo = vfmaq_f64(r1_lo, vdupq_n_f64(a1[k]), blo);
        r1_hi = vfmaq_f64(r1_hi, vdupq_n_f64(a1[k]), bhi);
        r2_lo = vfmaq_f64(r2_lo, vdupq_n_f64(a2[k]), blo);
        r2_hi = vfmaq_f64(r2_hi, vdupq_n_f64(a2[k]), bhi);
        r3_lo = vfmaq_f64(r3_lo, vdupq_n_f64(a3[k]), blo);
        r3_hi = vfmaq_f64(r3_hi, vdupq_n_f64(a3[k]), bhi);
    }

    float64x2_t av = vdupq_n_f64(alpha);
    double* cr0 = C;
    double* cr1 = cr0 + ldc;
    double* cr2 = cr1 + ldc;
    double* cr3 = cr2 + ldc;
    vst1q_f64(cr0,     vfmaq_f64(vld1q_f64(cr0),     r0_lo, av));
    vst1q_f64(cr0 + 2, vfmaq_f64(vld1q_f64(cr0 + 2), r0_hi, av));
    vst1q_f64(cr1,     vfmaq_f64(vld1q_f64(cr1),     r1_lo, av));
    vst1q_f64(cr1 + 2, vfmaq_f64(vld1q_f64(cr1 + 2), r1_hi, av));
    vst1q_f64(cr2,     vfmaq_f64(vld1q_f64(cr2),     r2_lo, av));
    vst1q_f64(cr2 + 2, vfmaq_f64(vld1q_f64(cr2 + 2), r2_hi, av));
    vst1q_f64(cr3,     vfmaq_f64(vld1q_f64(cr3),     r3_lo, av));
    vst1q_f64(cr3 + 2, vfmaq_f64(vld1q_f64(cr3 + 2), r3_hi, av));
#elif CORTEX_USE_AVX2
    // Two 2x4 passes to stay within 16 YMM registers without spills.
    const double* ap[4] = {a0, a1, a2, a3};
    for (int pair = 0; pair < 4; pair += 2) {
        const double* pa = ap[pair];
        const double* pb = ap[pair + 1];
        __m256d c00 = _mm256_setzero_pd(), c01 = _mm256_setzero_pd();
        __m256d c02 = _mm256_setzero_pd(), c03 = _mm256_setzero_pd();
        __m256d c10 = _mm256_setzero_pd(), c11 = _mm256_setzero_pd();
        __m256d c12 = _mm256_setzero_pd(), c13 = _mm256_setzero_pd();
        int k = 0;
        for (; k + 3 < K; k += 4) {
            __m256d av0 = _mm256_loadu_pd(pa + k);
            __m256d av1 = _mm256_loadu_pd(pb + k);
            __m256d bv0 = _mm256_loadu_pd(b0 + k);
            __m256d bv1 = _mm256_loadu_pd(b1 + k);
            __m256d bv2 = _mm256_loadu_pd(b2 + k);
            __m256d bv3 = _mm256_loadu_pd(b3 + k);
            c00 = fmadd_pd(av0, bv0, c00); c01 = fmadd_pd(av0, bv1, c01);
            c02 = fmadd_pd(av0, bv2, c02); c03 = fmadd_pd(av0, bv3, c03);
            c10 = fmadd_pd(av1, bv0, c10); c11 = fmadd_pd(av1, bv1, c11);
            c12 = fmadd_pd(av1, bv2, c12); c13 = fmadd_pd(av1, bv3, c13);
        }
        double s00 = hsum_pd(c00), s01 = hsum_pd(c01), s02 = hsum_pd(c02), s03 = hsum_pd(c03);
        double s10 = hsum_pd(c10), s11 = hsum_pd(c11), s12 = hsum_pd(c12), s13 = hsum_pd(c13);
        for (; k < K; ++k) {
            double ak0 = pa[k], ak1 = pb[k];
            double bk0 = b0[k], bk1 = b1[k], bk2 = b2[k], bk3 = b3[k];
            s00 += ak0 * bk0; s01 += ak0 * bk1; s02 += ak0 * bk2; s03 += ak0 * bk3;
            s10 += ak1 * bk0; s11 += ak1 * bk1; s12 += ak1 * bk2; s13 += ak1 * bk3;
        }
        double* cr0 = C + static_cast<std::size_t>(pair) * ldc;
        double* cr1 = cr0 + ldc;
        cr0[0] += alpha * s00; cr0[1] += alpha * s01; cr0[2] += alpha * s02; cr0[3] += alpha * s03;
        cr1[0] += alpha * s10; cr1[1] += alpha * s11; cr1[2] += alpha * s12; cr1[3] += alpha * s13;
    }
#else
    double s00 = 0, s01 = 0, s02 = 0, s03 = 0;
    double s10 = 0, s11 = 0, s12 = 0, s13 = 0;
    double s20 = 0, s21 = 0, s22 = 0, s23 = 0;
    double s30 = 0, s31 = 0, s32 = 0, s33 = 0;
    for (int k = 0; k < K; ++k) {
        double ak0 = a0[k], ak1 = a1[k], ak2 = a2[k], ak3 = a3[k];
        double bk0 = b0[k], bk1 = b1[k], bk2 = b2[k], bk3 = b3[k];
        s00 += ak0 * bk0; s01 += ak0 * bk1; s02 += ak0 * bk2; s03 += ak0 * bk3;
        s10 += ak1 * bk0; s11 += ak1 * bk1; s12 += ak1 * bk2; s13 += ak1 * bk3;
        s20 += ak2 * bk0; s21 += ak2 * bk1; s22 += ak2 * bk2; s23 += ak2 * bk3;
        s30 += ak3 * bk0; s31 += ak3 * bk1; s32 += ak3 * bk2; s33 += ak3 * bk3;
    }
    double* cr0 = C;
    double* cr1 = cr0 + ldc;
    double* cr2 = cr1 + ldc;
    double* cr3 = cr2 + ldc;
    cr0[0] += alpha * s00; cr0[1] += alpha * s01; cr0[2] += alpha * s02; cr0[3] += alpha * s03;
    cr1[0] += alpha * s10; cr1[1] += alpha * s11; cr1[2] += alpha * s12; cr1[3] += alpha * s13;
    cr2[0] += alpha * s20; cr2[1] += alpha * s21; cr2[2] += alpha * s22; cr2[3] += alpha * s23;
    cr3[0] += alpha * s30; cr3[1] += alpha * s31; cr3[2] += alpha * s32; cr3[3] += alpha * s33;
#endif
}

// Symmetric rank-K update on upper triangle of C (d x d):
//   C[r, c] += alpha * sum_{k=0}^{K-1} P[r, k] * P[c, k]   for 0 <= r <= c < d
inline void syrk_nt_upper_f64(int d, int K, double alpha,
                              const double* P, std::size_t ldp,
                              double* C, std::size_t ldc) {
    constexpr int BLOCK = 64;
    for (int rb = 0; rb < d; rb += BLOCK) {
        int r_end = std::min(rb + BLOCK, d);
        for (int cb = rb; cb < d; cb += BLOCK) {
            int c_end = std::min(cb + BLOCK, d);
            int r = rb;
            for (; r + 3 < r_end; r += 4) {
                int c_start = (cb == rb) ? r : cb;
                int c = c_start;
                if (cb == rb) {
                    // Diagonal 4x4 triangle (r <= c < r + 4)
                    for (int rr = r; rr < r + 4; ++rr) {
                        const double* pr = P + static_cast<std::size_t>(rr) * ldp;
                        double* cr = C + static_cast<std::size_t>(rr) * ldc;
                        for (int cc = rr; cc < r + 4; ++cc) {
                            cr[cc] += alpha * dot_f64(pr, P + static_cast<std::size_t>(cc) * ldp, static_cast<std::size_t>(K));
                        }
                    }
                    c = r + 4;
                }
                for (; c + 3 < c_end; c += 4) {
                    gemm_nt_4x4_accum_f64(K, alpha,
                                          P + static_cast<std::size_t>(r) * ldp, ldp,
                                          P + static_cast<std::size_t>(c) * ldp, ldp,
                                          C + static_cast<std::size_t>(r) * ldc + c, ldc);
                }
                for (; c < c_end; ++c) {
                    const double* pc = P + static_cast<std::size_t>(c) * ldp;
                    for (int rr = r; rr < r + 4; ++rr) {
                        C[static_cast<std::size_t>(rr) * ldc + c] +=
                            alpha * dot_f64(P + static_cast<std::size_t>(rr) * ldp, pc, static_cast<std::size_t>(K));
                    }
                }
            }
            for (; r < r_end; ++r) {
                const double* pr = P + static_cast<std::size_t>(r) * ldp;
                double* cr = C + static_cast<std::size_t>(r) * ldc;
                int c_start = (cb == rb) ? r : cb;
                for (int c = c_start; c < c_end; ++c) {
                    cr[c] += alpha * dot_f64(pr, P + static_cast<std::size_t>(c) * ldp, static_cast<std::size_t>(K));
                }
            }
        }
    }
}

// Symmetric rank-K update on lower triangle of C (d x d):
//   C[r, c] += alpha * sum_{k=0}^{K-1} P[r, k] * P[c, k]   for 0 <= c <= r < d
inline void syrk_nt_lower_f64(int d, int K, double alpha,
                              const double* P, std::size_t ldp,
                              double* C, std::size_t ldc) {
    constexpr int BLOCK = 64;
    for (int rb = 0; rb < d; rb += BLOCK) {
        int r_end = std::min(rb + BLOCK, d);
        for (int cb = 0; cb <= rb; cb += BLOCK) {
            int c_end = std::min(cb + BLOCK, d);
            int r = rb;
            for (; r + 3 < r_end; r += 4) {
                int c_limit = (cb == rb) ? r : c_end;
                int c = cb;
                for (; c + 3 < c_limit; c += 4) {
                    gemm_nt_4x4_accum_f64(K, alpha,
                                          P + static_cast<std::size_t>(r) * ldp, ldp,
                                          P + static_cast<std::size_t>(c) * ldp, ldp,
                                          C + static_cast<std::size_t>(r) * ldc + c, ldc);
                }
                for (; c < c_limit; ++c) {
                    const double* pc = P + static_cast<std::size_t>(c) * ldp;
                    for (int rr = r; rr < r + 4; ++rr) {
                        C[static_cast<std::size_t>(rr) * ldc + c] +=
                            alpha * dot_f64(P + static_cast<std::size_t>(rr) * ldp, pc, static_cast<std::size_t>(K));
                    }
                }
                if (cb == rb) {
                    // Diagonal 4x4 lower triangle (r <= c <= rr < r + 4)
                    for (int rr = r; rr < r + 4; ++rr) {
                        const double* pr = P + static_cast<std::size_t>(rr) * ldp;
                        double* cr = C + static_cast<std::size_t>(rr) * ldc;
                        for (int cc = r; cc <= rr; ++cc) {
                            cr[cc] += alpha * dot_f64(pr, P + static_cast<std::size_t>(cc) * ldp, static_cast<std::size_t>(K));
                        }
                    }
                }
            }
            for (; r < r_end; ++r) {
                const double* pr = P + static_cast<std::size_t>(r) * ldp;
                double* cr = C + static_cast<std::size_t>(r) * ldc;
                int c_lim = (cb == rb) ? (r + 1) : c_end;
                for (int c = cb; c < c_lim; ++c) {
                    cr[c] += alpha * dot_f64(pr, P + static_cast<std::size_t>(c) * ldp, static_cast<std::size_t>(K));
                }
            }
        }
    }
}

// General C[M x N] = (bias ? bias[n] : 0) + A[M x K] * B[N x K]^T
// (both A and B are row-major with inner dimension K contiguous).
inline void gemm_nt_bias_f64(int M, int N, int K,
                             const double* A, std::size_t lda,
                             const double* B, std::size_t ldb,
                             const double* bias,
                             double* C, std::size_t ldc) {
    // Initialize C with bias (or 0)
    for (int m = 0; m < M; ++m) {
        double* cm = C + static_cast<std::size_t>(m) * ldc;
        if (bias) {
            std::copy(bias, bias + N, cm);
        } else {
            std::fill(cm, cm + N, 0.0);
        }
    }
    constexpr int BLOCK = 64;
    for (int mb = 0; mb < M; mb += BLOCK) {
        int m_end = std::min(mb + BLOCK, M);
        for (int nb = 0; nb < N; nb += BLOCK) {
            int n_end = std::min(nb + BLOCK, N);
            int m = mb;
            for (; m + 3 < m_end; m += 4) {
                int n = nb;
                for (; n + 3 < n_end; n += 4) {
                    gemm_nt_4x4_accum_f64(K, 1.0,
                                          A + static_cast<std::size_t>(m) * lda, lda,
                                          B + static_cast<std::size_t>(n) * ldb, ldb,
                                          C + static_cast<std::size_t>(m) * ldc + n, ldc);
                }
                for (; n < n_end; ++n) {
                    const double* bn = B + static_cast<std::size_t>(n) * ldb;
                    for (int mm = m; mm < m + 4; ++mm) {
                        C[static_cast<std::size_t>(mm) * ldc + n] +=
                            dot_f64(A + static_cast<std::size_t>(mm) * lda, bn, static_cast<std::size_t>(K));
                    }
                }
            }
            for (; m < m_end; ++m) {
                const double* am = A + static_cast<std::size_t>(m) * lda;
                double* cm = C + static_cast<std::size_t>(m) * ldc;
                for (int n = nb; n < n_end; ++n) {
                    cm[n] += dot_f64(am, B + static_cast<std::size_t>(n) * ldb, static_cast<std::size_t>(K));
                }
            }
        }
    }
}

// General C[M x N] += A[M x K] * B[K x N] (row-major; C must be pre-initialized).
// Uses a 4x4 register-blocked outer-product microkernel over N-contiguous rows.
inline void gemm_nn_accum_f64(int M, int N, int K,
                              const double* A, std::size_t lda,
                              const double* B, std::size_t ldb,
                              double* C, std::size_t ldc) {
    constexpr int KB = 64;
    constexpr int NB = 64;
    for (int kb = 0; kb < K; kb += KB) {
        int k_end = std::min(kb + KB, K);
        for (int nb = 0; nb < N; nb += NB) {
            int n_end = std::min(nb + NB, N);
            int m = 0;
            for (; m + 3 < M; m += 4) {
                const double* a0 = A + static_cast<std::size_t>(m) * lda;
                const double* a1 = a0 + lda;
                const double* a2 = a1 + lda;
                const double* a3 = a2 + lda;
                double* c0 = C + static_cast<std::size_t>(m) * ldc;
                double* c1 = c0 + ldc;
                double* c2 = c1 + ldc;
                double* c3 = c2 + ldc;

                int n = nb;
#if CORTEX_USE_NEON
                for (; n + 7 < n_end; n += 8) {
                    float64x2_t c00 = vld1q_f64(c0 + n), c01 = vld1q_f64(c0 + n + 2);
                    float64x2_t c02 = vld1q_f64(c0 + n + 4), c03 = vld1q_f64(c0 + n + 6);
                    float64x2_t c10 = vld1q_f64(c1 + n), c11 = vld1q_f64(c1 + n + 2);
                    float64x2_t c12 = vld1q_f64(c1 + n + 4), c13 = vld1q_f64(c1 + n + 6);
                    float64x2_t c20 = vld1q_f64(c2 + n), c21 = vld1q_f64(c2 + n + 2);
                    float64x2_t c22 = vld1q_f64(c2 + n + 4), c23 = vld1q_f64(c2 + n + 6);
                    float64x2_t c30 = vld1q_f64(c3 + n), c31 = vld1q_f64(c3 + n + 2);
                    float64x2_t c32 = vld1q_f64(c3 + n + 4), c33 = vld1q_f64(c3 + n + 6);
                    for (int k = kb; k < k_end; ++k) {
                        const double* bk = B + static_cast<std::size_t>(k) * ldb + n;
                        float64x2_t b0 = vld1q_f64(bk);
                        float64x2_t b1 = vld1q_f64(bk + 2);
                        float64x2_t b2 = vld1q_f64(bk + 4);
                        float64x2_t b3 = vld1q_f64(bk + 6);
                        float64x2_t av0 = vdupq_n_f64(a0[k]);
                        float64x2_t av1 = vdupq_n_f64(a1[k]);
                        float64x2_t av2 = vdupq_n_f64(a2[k]);
                        float64x2_t av3 = vdupq_n_f64(a3[k]);
                        c00 = vfmaq_f64(c00, av0, b0); c01 = vfmaq_f64(c01, av0, b1);
                        c02 = vfmaq_f64(c02, av0, b2); c03 = vfmaq_f64(c03, av0, b3);
                        c10 = vfmaq_f64(c10, av1, b0); c11 = vfmaq_f64(c11, av1, b1);
                        c12 = vfmaq_f64(c12, av1, b2); c13 = vfmaq_f64(c13, av1, b3);
                        c20 = vfmaq_f64(c20, av2, b0); c21 = vfmaq_f64(c21, av2, b1);
                        c22 = vfmaq_f64(c22, av2, b2); c23 = vfmaq_f64(c23, av2, b3);
                        c30 = vfmaq_f64(c30, av3, b0); c31 = vfmaq_f64(c31, av3, b1);
                        c32 = vfmaq_f64(c32, av3, b2); c33 = vfmaq_f64(c33, av3, b3);
                    }
                    vst1q_f64(c0 + n, c00); vst1q_f64(c0 + n + 2, c01);
                    vst1q_f64(c0 + n + 4, c02); vst1q_f64(c0 + n + 6, c03);
                    vst1q_f64(c1 + n, c10); vst1q_f64(c1 + n + 2, c11);
                    vst1q_f64(c1 + n + 4, c12); vst1q_f64(c1 + n + 6, c13);
                    vst1q_f64(c2 + n, c20); vst1q_f64(c2 + n + 2, c21);
                    vst1q_f64(c2 + n + 4, c22); vst1q_f64(c2 + n + 6, c23);
                    vst1q_f64(c3 + n, c30); vst1q_f64(c3 + n + 2, c31);
                    vst1q_f64(c3 + n + 4, c32); vst1q_f64(c3 + n + 6, c33);
                }
                for (; n + 3 < n_end; n += 4) {
                    float64x2_t c00 = vld1q_f64(c0 + n), c01 = vld1q_f64(c0 + n + 2);
                    float64x2_t c10 = vld1q_f64(c1 + n), c11 = vld1q_f64(c1 + n + 2);
                    float64x2_t c20 = vld1q_f64(c2 + n), c21 = vld1q_f64(c2 + n + 2);
                    float64x2_t c30 = vld1q_f64(c3 + n), c31 = vld1q_f64(c3 + n + 2);
                    for (int k = kb; k < k_end; ++k) {
                        const double* bk = B + static_cast<std::size_t>(k) * ldb + n;
                        float64x2_t b0 = vld1q_f64(bk);
                        float64x2_t b1 = vld1q_f64(bk + 2);
                        float64x2_t av0 = vdupq_n_f64(a0[k]);
                        float64x2_t av1 = vdupq_n_f64(a1[k]);
                        float64x2_t av2 = vdupq_n_f64(a2[k]);
                        float64x2_t av3 = vdupq_n_f64(a3[k]);
                        c00 = vfmaq_f64(c00, av0, b0); c01 = vfmaq_f64(c01, av0, b1);
                        c10 = vfmaq_f64(c10, av1, b0); c11 = vfmaq_f64(c11, av1, b1);
                        c20 = vfmaq_f64(c20, av2, b0); c21 = vfmaq_f64(c21, av2, b1);
                        c30 = vfmaq_f64(c30, av3, b0); c31 = vfmaq_f64(c31, av3, b1);
                    }
                    vst1q_f64(c0 + n, c00); vst1q_f64(c0 + n + 2, c01);
                    vst1q_f64(c1 + n, c10); vst1q_f64(c1 + n + 2, c11);
                    vst1q_f64(c2 + n, c20); vst1q_f64(c2 + n + 2, c21);
                    vst1q_f64(c3 + n, c30); vst1q_f64(c3 + n + 2, c31);
                }
#elif CORTEX_USE_AVX2
                for (; n + 3 < n_end; n += 4) {
                    __m256d cv0 = _mm256_loadu_pd(c0 + n);
                    __m256d cv1 = _mm256_loadu_pd(c1 + n);
                    __m256d cv2 = _mm256_loadu_pd(c2 + n);
                    __m256d cv3 = _mm256_loadu_pd(c3 + n);
                    for (int k = kb; k < k_end; ++k) {
                        __m256d bv = _mm256_loadu_pd(B + static_cast<std::size_t>(k) * ldb + n);
                        cv0 = fmadd_pd(_mm256_set1_pd(a0[k]), bv, cv0);
                        cv1 = fmadd_pd(_mm256_set1_pd(a1[k]), bv, cv1);
                        cv2 = fmadd_pd(_mm256_set1_pd(a2[k]), bv, cv2);
                        cv3 = fmadd_pd(_mm256_set1_pd(a3[k]), bv, cv3);
                    }
                    _mm256_storeu_pd(c0 + n, cv0);
                    _mm256_storeu_pd(c1 + n, cv1);
                    _mm256_storeu_pd(c2 + n, cv2);
                    _mm256_storeu_pd(c3 + n, cv3);
                }
#else
                for (; n + 3 < n_end; n += 4) {
                    double t00 = c0[n], t01 = c0[n + 1], t02 = c0[n + 2], t03 = c0[n + 3];
                    double t10 = c1[n], t11 = c1[n + 1], t12 = c1[n + 2], t13 = c1[n + 3];
                    double t20 = c2[n], t21 = c2[n + 1], t22 = c2[n + 2], t23 = c2[n + 3];
                    double t30 = c3[n], t31 = c3[n + 1], t32 = c3[n + 2], t33 = c3[n + 3];
                    for (int k = kb; k < k_end; ++k) {
                        const double* bk = B + static_cast<std::size_t>(k) * ldb + n;
                        double b0 = bk[0], b1 = bk[1], b2 = bk[2], b3 = bk[3];
                        double av0 = a0[k], av1 = a1[k], av2 = a2[k], av3 = a3[k];
                        t00 += av0 * b0; t01 += av0 * b1; t02 += av0 * b2; t03 += av0 * b3;
                        t10 += av1 * b0; t11 += av1 * b1; t12 += av1 * b2; t13 += av1 * b3;
                        t20 += av2 * b0; t21 += av2 * b1; t22 += av2 * b2; t23 += av2 * b3;
                        t30 += av3 * b0; t31 += av3 * b1; t32 += av3 * b2; t33 += av3 * b3;
                    }
                    c0[n] = t00; c0[n + 1] = t01; c0[n + 2] = t02; c0[n + 3] = t03;
                    c1[n] = t10; c1[n + 1] = t11; c1[n + 2] = t12; c1[n + 3] = t13;
                    c2[n] = t20; c2[n + 1] = t21; c2[n + 2] = t22; c2[n + 3] = t23;
                    c3[n] = t30; c3[n + 1] = t31; c3[n + 2] = t32; c3[n + 3] = t33;
                }
#endif
                for (; n < n_end; ++n) {
                    double s0 = c0[n], s1 = c1[n], s2 = c2[n], s3 = c3[n];
                    for (int k = kb; k < k_end; ++k) {
                        double bkn = B[static_cast<std::size_t>(k) * ldb + n];
                        s0 += a0[k] * bkn;
                        s1 += a1[k] * bkn;
                        s2 += a2[k] * bkn;
                        s3 += a3[k] * bkn;
                    }
                    c0[n] = s0; c1[n] = s1; c2[n] = s2; c3[n] = s3;
                }
            }
            for (; m < M; ++m) {
                const double* am = A + static_cast<std::size_t>(m) * lda;
                double* cm = C + static_cast<std::size_t>(m) * ldc;
                for (int k = kb; k < k_end; ++k) {
                    axpy_f64(cm + nb, B + static_cast<std::size_t>(k) * ldb + nb,
                             am[k], static_cast<std::size_t>(n_end - nb));
                }
            }
        }
    }
}

// General C[M x N] += A[K x M]^T * B[K x N] (row-major; C must be pre-initialized).
// Used by NeuralNet backward: dW[out x in] += delta[B x out]^T * A_in[B x in].
inline void gemm_tn_accum_f64(int M, int N, int K,
                              const double* A, std::size_t lda,
                              const double* B, std::size_t ldb,
                              double* C, std::size_t ldc) {
    constexpr int KB = 64;
    constexpr int NB = 64;
    for (int kb = 0; kb < K; kb += KB) {
        int k_end = std::min(kb + KB, K);
        for (int nb = 0; nb < N; nb += NB) {
            int n_end = std::min(nb + NB, N);
            int m = 0;
            for (; m + 3 < M; m += 4) {
                double* c0 = C + static_cast<std::size_t>(m) * ldc;
                double* c1 = c0 + ldc;
                double* c2 = c1 + ldc;
                double* c3 = c2 + ldc;

                int n = nb;
#if CORTEX_USE_NEON
                for (; n + 7 < n_end; n += 8) {
                    float64x2_t c00 = vld1q_f64(c0 + n), c01 = vld1q_f64(c0 + n + 2);
                    float64x2_t c02 = vld1q_f64(c0 + n + 4), c03 = vld1q_f64(c0 + n + 6);
                    float64x2_t c10 = vld1q_f64(c1 + n), c11 = vld1q_f64(c1 + n + 2);
                    float64x2_t c12 = vld1q_f64(c1 + n + 4), c13 = vld1q_f64(c1 + n + 6);
                    float64x2_t c20 = vld1q_f64(c2 + n), c21 = vld1q_f64(c2 + n + 2);
                    float64x2_t c22 = vld1q_f64(c2 + n + 4), c23 = vld1q_f64(c2 + n + 6);
                    float64x2_t c30 = vld1q_f64(c3 + n), c31 = vld1q_f64(c3 + n + 2);
                    float64x2_t c32 = vld1q_f64(c3 + n + 4), c33 = vld1q_f64(c3 + n + 6);
                    for (int k = kb; k < k_end; ++k) {
                        const double* ak = A + static_cast<std::size_t>(k) * lda + m;
                        const double* bk = B + static_cast<std::size_t>(k) * ldb + n;
                        float64x2_t b0 = vld1q_f64(bk);
                        float64x2_t b1 = vld1q_f64(bk + 2);
                        float64x2_t b2 = vld1q_f64(bk + 4);
                        float64x2_t b3 = vld1q_f64(bk + 6);
                        float64x2_t av0 = vdupq_n_f64(ak[0]);
                        float64x2_t av1 = vdupq_n_f64(ak[1]);
                        float64x2_t av2 = vdupq_n_f64(ak[2]);
                        float64x2_t av3 = vdupq_n_f64(ak[3]);
                        c00 = vfmaq_f64(c00, av0, b0); c01 = vfmaq_f64(c01, av0, b1);
                        c02 = vfmaq_f64(c02, av0, b2); c03 = vfmaq_f64(c03, av0, b3);
                        c10 = vfmaq_f64(c10, av1, b0); c11 = vfmaq_f64(c11, av1, b1);
                        c12 = vfmaq_f64(c12, av1, b2); c13 = vfmaq_f64(c13, av1, b3);
                        c20 = vfmaq_f64(c20, av2, b0); c21 = vfmaq_f64(c21, av2, b1);
                        c22 = vfmaq_f64(c22, av2, b2); c23 = vfmaq_f64(c23, av2, b3);
                        c30 = vfmaq_f64(c30, av3, b0); c31 = vfmaq_f64(c31, av3, b1);
                        c32 = vfmaq_f64(c32, av3, b2); c33 = vfmaq_f64(c33, av3, b3);
                    }
                    vst1q_f64(c0 + n, c00); vst1q_f64(c0 + n + 2, c01);
                    vst1q_f64(c0 + n + 4, c02); vst1q_f64(c0 + n + 6, c03);
                    vst1q_f64(c1 + n, c10); vst1q_f64(c1 + n + 2, c11);
                    vst1q_f64(c1 + n + 4, c12); vst1q_f64(c1 + n + 6, c13);
                    vst1q_f64(c2 + n, c20); vst1q_f64(c2 + n + 2, c21);
                    vst1q_f64(c2 + n + 4, c22); vst1q_f64(c2 + n + 6, c23);
                    vst1q_f64(c3 + n, c30); vst1q_f64(c3 + n + 2, c31);
                    vst1q_f64(c3 + n + 4, c32); vst1q_f64(c3 + n + 6, c33);
                }
                for (; n + 3 < n_end; n += 4) {
                    float64x2_t c00 = vld1q_f64(c0 + n), c01 = vld1q_f64(c0 + n + 2);
                    float64x2_t c10 = vld1q_f64(c1 + n), c11 = vld1q_f64(c1 + n + 2);
                    float64x2_t c20 = vld1q_f64(c2 + n), c21 = vld1q_f64(c2 + n + 2);
                    float64x2_t c30 = vld1q_f64(c3 + n), c31 = vld1q_f64(c3 + n + 2);
                    for (int k = kb; k < k_end; ++k) {
                        const double* ak = A + static_cast<std::size_t>(k) * lda + m;
                        const double* bk = B + static_cast<std::size_t>(k) * ldb + n;
                        float64x2_t b0 = vld1q_f64(bk);
                        float64x2_t b1 = vld1q_f64(bk + 2);
                        float64x2_t av0 = vdupq_n_f64(ak[0]);
                        float64x2_t av1 = vdupq_n_f64(ak[1]);
                        float64x2_t av2 = vdupq_n_f64(ak[2]);
                        float64x2_t av3 = vdupq_n_f64(ak[3]);
                        c00 = vfmaq_f64(c00, av0, b0); c01 = vfmaq_f64(c01, av0, b1);
                        c10 = vfmaq_f64(c10, av1, b0); c11 = vfmaq_f64(c11, av1, b1);
                        c20 = vfmaq_f64(c20, av2, b0); c21 = vfmaq_f64(c21, av2, b1);
                        c30 = vfmaq_f64(c30, av3, b0); c31 = vfmaq_f64(c31, av3, b1);
                    }
                    vst1q_f64(c0 + n, c00); vst1q_f64(c0 + n + 2, c01);
                    vst1q_f64(c1 + n, c10); vst1q_f64(c1 + n + 2, c11);
                    vst1q_f64(c2 + n, c20); vst1q_f64(c2 + n + 2, c21);
                    vst1q_f64(c3 + n, c30); vst1q_f64(c3 + n + 2, c31);
                }
#elif CORTEX_USE_AVX2
                for (; n + 3 < n_end; n += 4) {
                    __m256d cv0 = _mm256_loadu_pd(c0 + n);
                    __m256d cv1 = _mm256_loadu_pd(c1 + n);
                    __m256d cv2 = _mm256_loadu_pd(c2 + n);
                    __m256d cv3 = _mm256_loadu_pd(c3 + n);
                    for (int k = kb; k < k_end; ++k) {
                        const double* ak = A + static_cast<std::size_t>(k) * lda + m;
                        __m256d bv = _mm256_loadu_pd(B + static_cast<std::size_t>(k) * ldb + n);
                        cv0 = fmadd_pd(_mm256_set1_pd(ak[0]), bv, cv0);
                        cv1 = fmadd_pd(_mm256_set1_pd(ak[1]), bv, cv1);
                        cv2 = fmadd_pd(_mm256_set1_pd(ak[2]), bv, cv2);
                        cv3 = fmadd_pd(_mm256_set1_pd(ak[3]), bv, cv3);
                    }
                    _mm256_storeu_pd(c0 + n, cv0);
                    _mm256_storeu_pd(c1 + n, cv1);
                    _mm256_storeu_pd(c2 + n, cv2);
                    _mm256_storeu_pd(c3 + n, cv3);
                }
#else
                for (; n + 3 < n_end; n += 4) {
                    double t00 = c0[n], t01 = c0[n + 1], t02 = c0[n + 2], t03 = c0[n + 3];
                    double t10 = c1[n], t11 = c1[n + 1], t12 = c1[n + 2], t13 = c1[n + 3];
                    double t20 = c2[n], t21 = c2[n + 1], t22 = c2[n + 2], t23 = c2[n + 3];
                    double t30 = c3[n], t31 = c3[n + 1], t32 = c3[n + 2], t33 = c3[n + 3];
                    for (int k = kb; k < k_end; ++k) {
                        const double* ak = A + static_cast<std::size_t>(k) * lda + m;
                        const double* bk = B + static_cast<std::size_t>(k) * ldb + n;
                        double b0 = bk[0], b1 = bk[1], b2 = bk[2], b3 = bk[3];
                        double av0 = ak[0], av1 = ak[1], av2 = ak[2], av3 = ak[3];
                        t00 += av0 * b0; t01 += av0 * b1; t02 += av0 * b2; t03 += av0 * b3;
                        t10 += av1 * b0; t11 += av1 * b1; t12 += av1 * b2; t13 += av1 * b3;
                        t20 += av2 * b0; t21 += av2 * b1; t22 += av2 * b2; t23 += av2 * b3;
                        t30 += av3 * b0; t31 += av3 * b1; t32 += av3 * b2; t33 += av3 * b3;
                    }
                    c0[n] = t00; c0[n + 1] = t01; c0[n + 2] = t02; c0[n + 3] = t03;
                    c1[n] = t10; c1[n + 1] = t11; c1[n + 2] = t12; c1[n + 3] = t13;
                    c2[n] = t20; c2[n + 1] = t21; c2[n + 2] = t22; c2[n + 3] = t23;
                    c3[n] = t30; c3[n + 1] = t31; c3[n + 2] = t32; c3[n + 3] = t33;
                }
#endif
                for (; n < n_end; ++n) {
                    double s0 = c0[n], s1 = c1[n], s2 = c2[n], s3 = c3[n];
                    for (int k = kb; k < k_end; ++k) {
                        const double* ak = A + static_cast<std::size_t>(k) * lda + m;
                        double bkn = B[static_cast<std::size_t>(k) * ldb + n];
                        s0 += ak[0] * bkn;
                        s1 += ak[1] * bkn;
                        s2 += ak[2] * bkn;
                        s3 += ak[3] * bkn;
                    }
                    c0[n] = s0; c1[n] = s1; c2[n] = s2; c3[n] = s3;
                }
            }
            for (; m < M; ++m) {
                double* cm = C + static_cast<std::size_t>(m) * ldc;
                for (int k = kb; k < k_end; ++k) {
                    axpy_f64(cm + nb, B + static_cast<std::size_t>(k) * ldb + nb,
                             A[static_cast<std::size_t>(k) * lda + m],
                             static_cast<std::size_t>(n_end - nb));
                }
            }
        }
    }
}

// ============================================================================
// 5. Distance kernels (float inputs accumulated in double)
// ============================================================================
inline double l2_sq_f32_f64(const float* a, const float* b, std::size_t n) {
    std::size_t i = 0;
#if CORTEX_USE_NEON
    float64x2_t acc0 = vdupq_n_f64(0.0);
    float64x2_t acc1 = vdupq_n_f64(0.0);
    float64x2_t acc2 = vdupq_n_f64(0.0);
    float64x2_t acc3 = vdupq_n_f64(0.0);
    for (; i + 7 < n; i += 8) {
        float32x4_t a0 = vld1q_f32(a + i),     b0 = vld1q_f32(b + i);
        float32x4_t a1 = vld1q_f32(a + i + 4), b1 = vld1q_f32(b + i + 4);
        float64x2_t d0 = vsubq_f64(vcvt_f64_f32(vget_low_f32(a0)), vcvt_f64_f32(vget_low_f32(b0)));
        float64x2_t d1 = vsubq_f64(vcvt_high_f64_f32(a0),          vcvt_high_f64_f32(b0));
        float64x2_t d2 = vsubq_f64(vcvt_f64_f32(vget_low_f32(a1)), vcvt_f64_f32(vget_low_f32(b1)));
        float64x2_t d3 = vsubq_f64(vcvt_high_f64_f32(a1),          vcvt_high_f64_f32(b1));
        acc0 = vfmaq_f64(acc0, d0, d0);
        acc1 = vfmaq_f64(acc1, d1, d1);
        acc2 = vfmaq_f64(acc2, d2, d2);
        acc3 = vfmaq_f64(acc3, d3, d3);
    }
    acc0 = vaddq_f64(vaddq_f64(acc0, acc1), vaddq_f64(acc2, acc3));
    for (; i + 3 < n; i += 4) {
        float32x4_t a0 = vld1q_f32(a + i), b0 = vld1q_f32(b + i);
        float64x2_t d0 = vsubq_f64(vcvt_f64_f32(vget_low_f32(a0)), vcvt_f64_f32(vget_low_f32(b0)));
        float64x2_t d1 = vsubq_f64(vcvt_high_f64_f32(a0),          vcvt_high_f64_f32(b0));
        acc0 = vfmaq_f64(acc0, d0, d0);
        acc0 = vfmaq_f64(acc0, d1, d1);
    }
    double s = vaddvq_f64(acc0);
    for (; i < n; ++i) {
        double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        s += d * d;
    }
    return s;
#elif CORTEX_USE_AVX2
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    for (; i + 7 < n; i += 8) {
        __m256d d0 = _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(a + i)),     _mm256_cvtps_pd(_mm_loadu_ps(b + i)));
        __m256d d1 = _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(a + i + 4)), _mm256_cvtps_pd(_mm_loadu_ps(b + i + 4)));
        acc0 = fmadd_pd(d0, d0, acc0);
        acc1 = fmadd_pd(d1, d1, acc1);
    }
    acc0 = _mm256_add_pd(acc0, acc1);
    for (; i + 3 < n; i += 4) {
        __m256d d0 = _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(a + i)), _mm256_cvtps_pd(_mm_loadu_ps(b + i)));
        acc0 = fmadd_pd(d0, d0, acc0);
    }
    double s = hsum_pd(acc0);
    for (; i < n; ++i) {
        double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        s += d * d;
    }
    return s;
#else
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    for (; i + 3 < n; i += 4) {
        double d0 = static_cast<double>(a[i])     - static_cast<double>(b[i]);
        double d1 = static_cast<double>(a[i + 1]) - static_cast<double>(b[i + 1]);
        double d2 = static_cast<double>(a[i + 2]) - static_cast<double>(b[i + 2]);
        double d3 = static_cast<double>(a[i + 3]) - static_cast<double>(b[i + 3]);
        s0 += d0 * d0; s1 += d1 * d1; s2 += d2 * d2; s3 += d3 * d3;
    }
    double s = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) {
        double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        s += d * d;
    }
    return s;
#endif
}

inline double l1_f32_f64(const float* a, const float* b, std::size_t n) {
    std::size_t i = 0;
#if CORTEX_USE_NEON
    float64x2_t acc0 = vdupq_n_f64(0.0);
    float64x2_t acc1 = vdupq_n_f64(0.0);
    float64x2_t acc2 = vdupq_n_f64(0.0);
    float64x2_t acc3 = vdupq_n_f64(0.0);
    for (; i + 7 < n; i += 8) {
        float32x4_t a0 = vld1q_f32(a + i),     b0 = vld1q_f32(b + i);
        float32x4_t a1 = vld1q_f32(a + i + 4), b1 = vld1q_f32(b + i + 4);
        acc0 = vaddq_f64(acc0, vabsq_f64(vsubq_f64(vcvt_f64_f32(vget_low_f32(a0)), vcvt_f64_f32(vget_low_f32(b0)))));
        acc1 = vaddq_f64(acc1, vabsq_f64(vsubq_f64(vcvt_high_f64_f32(a0),          vcvt_high_f64_f32(b0))));
        acc2 = vaddq_f64(acc2, vabsq_f64(vsubq_f64(vcvt_f64_f32(vget_low_f32(a1)), vcvt_f64_f32(vget_low_f32(b1)))));
        acc3 = vaddq_f64(acc3, vabsq_f64(vsubq_f64(vcvt_high_f64_f32(a1),          vcvt_high_f64_f32(b1))));
    }
    acc0 = vaddq_f64(vaddq_f64(acc0, acc1), vaddq_f64(acc2, acc3));
    for (; i + 3 < n; i += 4) {
        float32x4_t a0 = vld1q_f32(a + i), b0 = vld1q_f32(b + i);
        acc0 = vaddq_f64(acc0, vabsq_f64(vsubq_f64(vcvt_f64_f32(vget_low_f32(a0)), vcvt_f64_f32(vget_low_f32(b0)))));
        acc0 = vaddq_f64(acc0, vabsq_f64(vsubq_f64(vcvt_high_f64_f32(a0),          vcvt_high_f64_f32(b0))));
    }
    double s = vaddvq_f64(acc0);
    for (; i < n; ++i) s += std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
    return s;
#elif CORTEX_USE_AVX2
    const __m256d sign_mask = _mm256_set1_pd(-0.0);
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    for (; i + 7 < n; i += 8) {
        __m256d d0 = _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(a + i)),     _mm256_cvtps_pd(_mm_loadu_ps(b + i)));
        __m256d d1 = _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(a + i + 4)), _mm256_cvtps_pd(_mm_loadu_ps(b + i + 4)));
        acc0 = _mm256_add_pd(acc0, _mm256_andnot_pd(sign_mask, d0));
        acc1 = _mm256_add_pd(acc1, _mm256_andnot_pd(sign_mask, d1));
    }
    acc0 = _mm256_add_pd(acc0, acc1);
    for (; i + 3 < n; i += 4) {
        __m256d d0 = _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(a + i)), _mm256_cvtps_pd(_mm_loadu_ps(b + i)));
        acc0 = _mm256_add_pd(acc0, _mm256_andnot_pd(sign_mask, d0));
    }
    double s = hsum_pd(acc0);
    for (; i < n; ++i) s += std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
    return s;
#else
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    for (; i + 3 < n; i += 4) {
        s0 += std::fabs(static_cast<double>(a[i])     - static_cast<double>(b[i]));
        s1 += std::fabs(static_cast<double>(a[i + 1]) - static_cast<double>(b[i + 1]));
        s2 += std::fabs(static_cast<double>(a[i + 2]) - static_cast<double>(b[i + 2]));
        s3 += std::fabs(static_cast<double>(a[i + 3]) - static_cast<double>(b[i + 3]));
    }
    double s = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) s += std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
    return s;
#endif
}

inline double linf_f32_f64(const float* a, const float* b, std::size_t n) {
    std::size_t i = 0;
#if CORTEX_USE_NEON
    float64x2_t m0 = vdupq_n_f64(0.0);
    float64x2_t m1 = vdupq_n_f64(0.0);
    for (; i + 3 < n; i += 4) {
        float32x4_t a0 = vld1q_f32(a + i), b0 = vld1q_f32(b + i);
        m0 = vmaxnmq_f64(m0, vabsq_f64(vsubq_f64(vcvt_f64_f32(vget_low_f32(a0)), vcvt_f64_f32(vget_low_f32(b0)))));
        m1 = vmaxnmq_f64(m1, vabsq_f64(vsubq_f64(vcvt_high_f64_f32(a0),          vcvt_high_f64_f32(b0))));
    }
    double m = vmaxnmvq_f64(vmaxnmq_f64(m0, m1));
    for (; i < n; ++i) m = std::max(m, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    return m;
#elif CORTEX_USE_AVX2
    const __m256d sign_mask = _mm256_set1_pd(-0.0);
    __m256d mv = _mm256_setzero_pd();
    for (; i + 3 < n; i += 4) {
        __m256d d0 = _mm256_andnot_pd(sign_mask,
            _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(a + i)), _mm256_cvtps_pd(_mm_loadu_ps(b + i))));
        mv = _mm256_max_pd(d0, mv);
    }
    double lanes[4];
    _mm256_storeu_pd(lanes, mv);
    double m = std::max(std::max(lanes[0], lanes[1]), std::max(lanes[2], lanes[3]));
    for (; i < n; ++i) m = std::max(m, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    return m;
#else
    double m = 0.0;
    for (; i < n; ++i) m = std::max(m, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    return m;
#endif
}

inline void cosine_parts_f32_f64(const float* a, const float* b, std::size_t n,
                                 double& dot_out, double& na_out, double& nb_out) {
    std::size_t i = 0;
#if CORTEX_USE_NEON
    float64x2_t d0 = vdupq_n_f64(0.0), d1 = vdupq_n_f64(0.0), d2 = vdupq_n_f64(0.0), d3 = vdupq_n_f64(0.0);
    float64x2_t a0 = vdupq_n_f64(0.0), a1 = vdupq_n_f64(0.0), a2 = vdupq_n_f64(0.0), a3 = vdupq_n_f64(0.0);
    float64x2_t b0 = vdupq_n_f64(0.0), b1 = vdupq_n_f64(0.0), b2 = vdupq_n_f64(0.0), b3 = vdupq_n_f64(0.0);
    for (; i + 7 < n; i += 8) {
        float32x4_t af0 = vld1q_f32(a + i),     bf0 = vld1q_f32(b + i);
        float32x4_t af1 = vld1q_f32(a + i + 4), bf1 = vld1q_f32(b + i + 4);
        float64x2_t al0 = vcvt_f64_f32(vget_low_f32(af0)), ah0 = vcvt_high_f64_f32(af0);
        float64x2_t bl0 = vcvt_f64_f32(vget_low_f32(bf0)), bh0 = vcvt_high_f64_f32(bf0);
        float64x2_t al1 = vcvt_f64_f32(vget_low_f32(af1)), ah1 = vcvt_high_f64_f32(af1);
        float64x2_t bl1 = vcvt_f64_f32(vget_low_f32(bf1)), bh1 = vcvt_high_f64_f32(bf1);
        d0 = vfmaq_f64(d0, al0, bl0); d1 = vfmaq_f64(d1, ah0, bh0);
        d2 = vfmaq_f64(d2, al1, bl1); d3 = vfmaq_f64(d3, ah1, bh1);
        a0 = vfmaq_f64(a0, al0, al0); a1 = vfmaq_f64(a1, ah0, ah0);
        a2 = vfmaq_f64(a2, al1, al1); a3 = vfmaq_f64(a3, ah1, ah1);
        b0 = vfmaq_f64(b0, bl0, bl0); b1 = vfmaq_f64(b1, bh0, bh0);
        b2 = vfmaq_f64(b2, bl1, bl1); b3 = vfmaq_f64(b3, bh1, bh1);
    }
    d0 = vaddq_f64(vaddq_f64(d0, d1), vaddq_f64(d2, d3));
    a0 = vaddq_f64(vaddq_f64(a0, a1), vaddq_f64(a2, a3));
    b0 = vaddq_f64(vaddq_f64(b0, b1), vaddq_f64(b2, b3));
    for (; i + 3 < n; i += 4) {
        float32x4_t af = vld1q_f32(a + i), bf = vld1q_f32(b + i);
        float64x2_t al = vcvt_f64_f32(vget_low_f32(af)), ah = vcvt_high_f64_f32(af);
        float64x2_t bl = vcvt_f64_f32(vget_low_f32(bf)), bh = vcvt_high_f64_f32(bf);
        d0 = vfmaq_f64(d0, al, bl); d0 = vfmaq_f64(d0, ah, bh);
        a0 = vfmaq_f64(a0, al, al); a0 = vfmaq_f64(a0, ah, ah);
        b0 = vfmaq_f64(b0, bl, bl); b0 = vfmaq_f64(b0, bh, bh);
    }
    double dot = vaddvq_f64(d0);
    double na  = vaddvq_f64(a0);
    double nb  = vaddvq_f64(b0);
    for (; i < n; ++i) {
        double av = static_cast<double>(a[i]);
        double bv = static_cast<double>(b[i]);
        dot += av * bv;
        na  += av * av;
        nb  += bv * bv;
    }
    dot_out = dot;
    na_out  = na;
    nb_out  = nb;
#elif CORTEX_USE_AVX2
    __m256d dv0 = _mm256_setzero_pd(), dv1 = _mm256_setzero_pd();
    __m256d av0 = _mm256_setzero_pd(), av1 = _mm256_setzero_pd();
    __m256d bv0 = _mm256_setzero_pd(), bv1 = _mm256_setzero_pd();
    for (; i + 7 < n; i += 8) {
        __m256d ad0 = _mm256_cvtps_pd(_mm_loadu_ps(a + i));
        __m256d bd0 = _mm256_cvtps_pd(_mm_loadu_ps(b + i));
        __m256d ad1 = _mm256_cvtps_pd(_mm_loadu_ps(a + i + 4));
        __m256d bd1 = _mm256_cvtps_pd(_mm_loadu_ps(b + i + 4));
        dv0 = fmadd_pd(ad0, bd0, dv0); dv1 = fmadd_pd(ad1, bd1, dv1);
        av0 = fmadd_pd(ad0, ad0, av0); av1 = fmadd_pd(ad1, ad1, av1);
        bv0 = fmadd_pd(bd0, bd0, bv0); bv1 = fmadd_pd(bd1, bd1, bv1);
    }
    dv0 = _mm256_add_pd(dv0, dv1);
    av0 = _mm256_add_pd(av0, av1);
    bv0 = _mm256_add_pd(bv0, bv1);
    for (; i + 3 < n; i += 4) {
        __m256d ad = _mm256_cvtps_pd(_mm_loadu_ps(a + i));
        __m256d bd = _mm256_cvtps_pd(_mm_loadu_ps(b + i));
        dv0 = fmadd_pd(ad, bd, dv0);
        av0 = fmadd_pd(ad, ad, av0);
        bv0 = fmadd_pd(bd, bd, bv0);
    }
    double dot = hsum_pd(dv0);
    double na  = hsum_pd(av0);
    double nb  = hsum_pd(bv0);
    for (; i < n; ++i) {
        double x = static_cast<double>(a[i]);
        double y = static_cast<double>(b[i]);
        dot += x * y;
        na  += x * x;
        nb  += y * y;
    }
    dot_out = dot;
    na_out  = na;
    nb_out  = nb;
#else
    double d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0;
    double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
    double b0 = 0.0, b1 = 0.0, b2 = 0.0, b3 = 0.0;
    for (; i + 3 < n; i += 4) {
        double x0 = a[i],     y0 = b[i];
        double x1 = a[i + 1], y1 = b[i + 1];
        double x2 = a[i + 2], y2 = b[i + 2];
        double x3 = a[i + 3], y3 = b[i + 3];
        d0 += x0 * y0; d1 += x1 * y1; d2 += x2 * y2; d3 += x3 * y3;
        a0 += x0 * x0; a1 += x1 * x1; a2 += x2 * x2; a3 += x3 * x3;
        b0 += y0 * y0; b1 += y1 * y1; b2 += y2 * y2; b3 += y3 * y3;
    }
    double dot = (d0 + d1) + (d2 + d3);
    double na  = (a0 + a1) + (a2 + a3);
    double nb  = (b0 + b1) + (b2 + b3);
    for (; i < n; ++i) {
        double x = static_cast<double>(a[i]);
        double y = static_cast<double>(b[i]);
        dot += x * y;
        na  += x * x;
        nb  += y * y;
    }
    dot_out = dot;
    na_out  = na;
    nb_out  = nb;
#endif
}

} // namespace cortex_simd
