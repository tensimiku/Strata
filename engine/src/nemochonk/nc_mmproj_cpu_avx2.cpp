// engine/src/nemochonk/nc_mmproj_cpu_avx2.cpp - Isolated AVX2+FMA+F16C CPU vision microkernels.
// Compiled strictly with -mavx2 -mfma -mf16c; called only after CPUID dispatch.
#include "nc_mmproj_cpu.hpp"

#include <immintrin.h>

#include <cstdint>
#include <cstring>

namespace strata::nemochonk {

// 6 x 16 FP32 register tile unpacking packed BF16 panels directly in YMM registers (12 YMM accumulators).
static inline void ukr_avx2_6(const float* X, size_t ldx, const uint16_t* wp, int kp_pairs,
                              float* C, size_t ldc, bool acc) {
    __m256 a0, b0, a1, b1, a2, b2, a3, b3, a4, b4, a5, b5;
    if (acc) {
        a0 = _mm256_loadu_ps(C + 0 * ldc), b0 = _mm256_loadu_ps(C + 0 * ldc + 8);
        a1 = _mm256_loadu_ps(C + 1 * ldc), b1 = _mm256_loadu_ps(C + 1 * ldc + 8);
        a2 = _mm256_loadu_ps(C + 2 * ldc), b2 = _mm256_loadu_ps(C + 2 * ldc + 8);
        a3 = _mm256_loadu_ps(C + 3 * ldc), b3 = _mm256_loadu_ps(C + 3 * ldc + 8);
        a4 = _mm256_loadu_ps(C + 4 * ldc), b4 = _mm256_loadu_ps(C + 4 * ldc + 8);
        a5 = _mm256_loadu_ps(C + 5 * ldc), b5 = _mm256_loadu_ps(C + 5 * ldc + 8);
    } else {
        a0 = b0 = a1 = b1 = a2 = b2 = a3 = b3 = a4 = b4 = a5 = b5 = _mm256_setzero_ps();
    }
    const float *x0 = X, *x1 = X + ldx, *x2 = X + 2 * ldx, *x3 = X + 3 * ldx, *x4 = X + 4 * ldx, *x5 = X + 5 * ldx;
    const __m256i mask_hi = _mm256_set1_epi32((int)0xFFFF0000u);
    for (int kp = 0; kp < kp_pairs; ++kp) {
        const __m256i rlo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + (size_t)kp * 32));
        const __m256i rhi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + (size_t)kp * 32 + 16));
        const int k = kp * 2;
        {
            const __m256 w0 = _mm256_castsi256_ps(_mm256_slli_epi32(rlo, 16));
            const __m256 w1 = _mm256_castsi256_ps(_mm256_slli_epi32(rhi, 16));
            __m256 x;
            x = _mm256_broadcast_ss(x0 + k), a0 = _mm256_fmadd_ps(x, w0, a0), b0 = _mm256_fmadd_ps(x, w1, b0);
            x = _mm256_broadcast_ss(x1 + k), a1 = _mm256_fmadd_ps(x, w0, a1), b1 = _mm256_fmadd_ps(x, w1, b1);
            x = _mm256_broadcast_ss(x2 + k), a2 = _mm256_fmadd_ps(x, w0, a2), b2 = _mm256_fmadd_ps(x, w1, b2);
            x = _mm256_broadcast_ss(x3 + k), a3 = _mm256_fmadd_ps(x, w0, a3), b3 = _mm256_fmadd_ps(x, w1, b3);
            x = _mm256_broadcast_ss(x4 + k), a4 = _mm256_fmadd_ps(x, w0, a4), b4 = _mm256_fmadd_ps(x, w1, b4);
            x = _mm256_broadcast_ss(x5 + k), a5 = _mm256_fmadd_ps(x, w0, a5), b5 = _mm256_fmadd_ps(x, w1, b5);
        }
        {
            const __m256 w0 = _mm256_castsi256_ps(_mm256_and_si256(rlo, mask_hi));
            const __m256 w1 = _mm256_castsi256_ps(_mm256_and_si256(rhi, mask_hi));
            __m256 x;
            x = _mm256_broadcast_ss(x0 + k + 1), a0 = _mm256_fmadd_ps(x, w0, a0), b0 = _mm256_fmadd_ps(x, w1, b0);
            x = _mm256_broadcast_ss(x1 + k + 1), a1 = _mm256_fmadd_ps(x, w0, a1), b1 = _mm256_fmadd_ps(x, w1, b1);
            x = _mm256_broadcast_ss(x2 + k + 1), a2 = _mm256_fmadd_ps(x, w0, a2), b2 = _mm256_fmadd_ps(x, w1, b2);
            x = _mm256_broadcast_ss(x3 + k + 1), a3 = _mm256_fmadd_ps(x, w0, a3), b3 = _mm256_fmadd_ps(x, w1, b3);
            x = _mm256_broadcast_ss(x4 + k + 1), a4 = _mm256_fmadd_ps(x, w0, a4), b4 = _mm256_fmadd_ps(x, w1, b4);
            x = _mm256_broadcast_ss(x5 + k + 1), a5 = _mm256_fmadd_ps(x, w0, a5), b5 = _mm256_fmadd_ps(x, w1, b5);
        }
    }
    _mm256_storeu_ps(C + 0 * ldc, a0), _mm256_storeu_ps(C + 0 * ldc + 8, b0);
    _mm256_storeu_ps(C + 1 * ldc, a1), _mm256_storeu_ps(C + 1 * ldc + 8, b1);
    _mm256_storeu_ps(C + 2 * ldc, a2), _mm256_storeu_ps(C + 2 * ldc + 8, b2);
    _mm256_storeu_ps(C + 3 * ldc, a3), _mm256_storeu_ps(C + 3 * ldc + 8, b3);
    _mm256_storeu_ps(C + 4 * ldc, a4), _mm256_storeu_ps(C + 4 * ldc + 8, b4);
    _mm256_storeu_ps(C + 5 * ldc, a5), _mm256_storeu_ps(C + 5 * ldc + 8, b5);
}

void nc_mmproj_gemm_tile_avx2(int mr, const float* X, size_t ldx,
                              const uint16_t* wp, int kp_pairs,
                              float* C, size_t ldc, bool acc) {
    if (mr == 6) {
        ukr_avx2_6(X, ldx, wp, kp_pairs, C, ldc, acc);
        return;
    }
    const int k_elems = kp_pairs * 2;
    alignas(32) float xt[6 * 512];
    alignas(32) float ct[6 * 16];
    for (int i = 0; i < 6; ++i) {
        if (i < mr) {
            std::memcpy(xt + (size_t)i * 512, X + (size_t)i * ldx, (size_t)k_elems * sizeof(float));
            if (acc) std::memcpy(ct + (size_t)i * 16, C + (size_t)i * ldc, 16 * sizeof(float));
        } else {
            std::memset(xt + (size_t)i * 512, 0, (size_t)k_elems * sizeof(float));
        }
    }
    ukr_avx2_6(xt, 512, wp, kp_pairs, ct, 16, acc);
    for (int i = 0; i < mr; ++i) {
        std::memcpy(C + (size_t)i * ldc, ct + (size_t)i * 16, 16 * sizeof(float));
    }
}

// Pure FP32 6 x 16 register tile for exact FP32 SDPA attention GEMMs.
static inline void ukr_pure_f32_avx2_6(const float* X, size_t ldx, const float* wp, int kc,
                                       float* C, size_t ldc, bool acc) {
    __m256 a0, b0, a1, b1, a2, b2, a3, b3, a4, b4, a5, b5;
    if (acc) {
        a0 = _mm256_loadu_ps(C + 0 * ldc), b0 = _mm256_loadu_ps(C + 0 * ldc + 8);
        a1 = _mm256_loadu_ps(C + 1 * ldc), b1 = _mm256_loadu_ps(C + 1 * ldc + 8);
        a2 = _mm256_loadu_ps(C + 2 * ldc), b2 = _mm256_loadu_ps(C + 2 * ldc + 8);
        a3 = _mm256_loadu_ps(C + 3 * ldc), b3 = _mm256_loadu_ps(C + 3 * ldc + 8);
        a4 = _mm256_loadu_ps(C + 4 * ldc), b4 = _mm256_loadu_ps(C + 4 * ldc + 8);
        a5 = _mm256_loadu_ps(C + 5 * ldc), b5 = _mm256_loadu_ps(C + 5 * ldc + 8);
    } else {
        a0 = b0 = a1 = b1 = a2 = b2 = a3 = b3 = a4 = b4 = a5 = b5 = _mm256_setzero_ps();
    }
    const float *x0 = X, *x1 = X + ldx, *x2 = X + 2 * ldx, *x3 = X + 3 * ldx, *x4 = X + 4 * ldx, *x5 = X + 5 * ldx;
    for (int k = 0; k < kc; ++k) {
        const __m256 w0 = _mm256_loadu_ps(wp + (size_t)k * 16);
        const __m256 w1 = _mm256_loadu_ps(wp + (size_t)k * 16 + 8);
        __m256 x;
        x = _mm256_broadcast_ss(x0 + k), a0 = _mm256_fmadd_ps(x, w0, a0), b0 = _mm256_fmadd_ps(x, w1, b0);
        x = _mm256_broadcast_ss(x1 + k), a1 = _mm256_fmadd_ps(x, w0, a1), b1 = _mm256_fmadd_ps(x, w1, b1);
        x = _mm256_broadcast_ss(x2 + k), a2 = _mm256_fmadd_ps(x, w0, a2), b2 = _mm256_fmadd_ps(x, w1, b2);
        x = _mm256_broadcast_ss(x3 + k), a3 = _mm256_fmadd_ps(x, w0, a3), b3 = _mm256_fmadd_ps(x, w1, b3);
        x = _mm256_broadcast_ss(x4 + k), a4 = _mm256_fmadd_ps(x, w0, a4), b4 = _mm256_fmadd_ps(x, w1, b4);
        x = _mm256_broadcast_ss(x5 + k), a5 = _mm256_fmadd_ps(x, w0, a5), b5 = _mm256_fmadd_ps(x, w1, b5);
    }
    _mm256_storeu_ps(C + 0 * ldc, a0), _mm256_storeu_ps(C + 0 * ldc + 8, b0);
    _mm256_storeu_ps(C + 1 * ldc, a1), _mm256_storeu_ps(C + 1 * ldc + 8, b1);
    _mm256_storeu_ps(C + 2 * ldc, a2), _mm256_storeu_ps(C + 2 * ldc + 8, b2);
    _mm256_storeu_ps(C + 3 * ldc, a3), _mm256_storeu_ps(C + 3 * ldc + 8, b3);
    _mm256_storeu_ps(C + 4 * ldc, a4), _mm256_storeu_ps(C + 4 * ldc + 8, b4);
    _mm256_storeu_ps(C + 5 * ldc, a5), _mm256_storeu_ps(C + 5 * ldc + 8, b5);
}

void nc_mmproj_gemm_f32_tile_avx2(int mr, const float* X, size_t ldx,
                                  const float* wp, int kc,
                                  float* C, size_t ldc, bool acc) {
    if (mr == 6) {
        ukr_pure_f32_avx2_6(X, ldx, wp, kc, C, ldc, acc);
        return;
    }
    alignas(32) float xt[6 * 256];
    alignas(32) float ct[6 * 16];
    for (int i = 0; i < 6; ++i) {
        if (i < mr) {
            std::memcpy(xt + (size_t)i * 256, X + (size_t)i * ldx, (size_t)kc * sizeof(float));
            if (acc) std::memcpy(ct + (size_t)i * 16, C + (size_t)i * ldc, 16 * sizeof(float));
        } else {
            std::memset(xt + (size_t)i * 256, 0, (size_t)kc * sizeof(float));
        }
    }
    ukr_pure_f32_avx2_6(xt, 256, wp, kc, ct, 16, acc);
    for (int i = 0; i < mr; ++i) {
        std::memcpy(C + (size_t)i * ldc, ct + (size_t)i * 16, 16 * sizeof(float));
    }
}

float nc_mmproj_dot_f32_avx2(const float* a, const float* b, int n) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    }
    for (; i + 8 <= n; i += 8) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    }
    s0 = _mm256_add_ps(s0, s1);
    __m128 h = _mm_add_ps(_mm256_castps256_ps128(s0), _mm256_extractf128_ps(s0, 1));
    h = _mm_add_ps(h, _mm_movehl_ps(h, h));
    h = _mm_add_ss(h, _mm_shuffle_ps(h, h, 1));
    float sum = _mm_cvtss_f32(h);
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

void nc_mmproj_axpy_f32_avx2(float a, const float* x, float* y, int n) {
    const __m256 av = _mm256_set1_ps(a);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(av, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
    }
    for (; i < n; ++i) y[i] += a * x[i];
}

}  // namespace strata::nemochonk
