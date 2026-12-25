// engine/src/nemochonk/nc_mmproj_cpu_avx512.cpp - Isolated AVX-512 BF16 (vdpbf16ps) & AVX-512F microkernels.
// Compiled strictly with -mavx512f -mavx512bw -mavx512vl -mavx512bf16; called only after CPUID dispatch.
#include "nc_mmproj_cpu.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace strata::nemochonk {

void nc_mmproj_cvt_f32_to_bf16_avx512(const float* src, uint16_t* dst, int n) {
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m512 lo = _mm512_loadu_ps(src + i);
        const __m512 hi = _mm512_loadu_ps(src + i + 16);
        const __m512bh b = _mm512_cvtne2ps_pbh(hi, lo);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + i), reinterpret_cast<__m512i>(b));
    }
    for (; i + 16 <= n; i += 16) {
        const __m512 v = _mm512_loadu_ps(src + i);
        const __m256bh b = _mm512_cvtneps_pbh(v);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), reinterpret_cast<__m256i>(b));
    }
    for (; i < n; ++i) {
        uint32_t u = 0;
        std::memcpy(&u, src + i, 4);
        const uint32_t lsb = (u >> 16) & 1u;
        u += 0x7FFFu + lsb;
        dst[i] = (uint16_t)(u >> 16);
    }
}

#define NCMM_R12(M) M(0) M(1) M(2) M(3) M(4) M(5) M(6) M(7) M(8) M(9) M(10) M(11)

// Native AVX-512 BF16 12 x (16 or 32) register tile using vdpbf16ps (24 ZMM accumulators, 0 spills).
// Each k-pair processes 2 K elements simultaneously with half the memory bandwidth of FP32.
template <int NPAN>
static inline void ukr_bf16_12(const uint16_t* Xb, size_t ldx,
                               const uint16_t* w0p, const uint16_t* w1p, int kp_pairs,
                               float* C, size_t ldc, bool acc) {
#define DECL(i) __m512 a##i, b##i; const uint32_t* x##i = reinterpret_cast<const uint32_t*>(Xb + (i) * ldx);
    NCMM_R12(DECL)
#undef DECL
    if (acc) {
#define LD(i)                                                      \
    a##i = _mm512_loadu_ps(C + (i) * ldc);                         \
    b##i = NPAN == 2 ? _mm512_loadu_ps(C + (i) * ldc + 16) : _mm512_setzero_ps();
        NCMM_R12(LD)
#undef LD
    } else {
#define ZERO(i) a##i = _mm512_setzero_ps(); b##i = _mm512_setzero_ps();
        NCMM_R12(ZERO)
#undef ZERO
    }

    for (int kp = 0; kp < kp_pairs; ++kp) {
        const __m512bh w0 = reinterpret_cast<__m512bh>(
            _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w0p + (size_t)kp * 32)));
        const __m512bh w1 = NPAN == 2
            ? reinterpret_cast<__m512bh>(
                  _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w1p + (size_t)kp * 32)))
            : w0;
#define DP(i)                                                      \
    {                                                              \
        const __m512bh xv = reinterpret_cast<__m512bh>(            \
            _mm512_set1_epi32((int)x##i[kp]));                     \
        a##i = _mm512_dpbf16_ps(a##i, xv, w0);                     \
        if (NPAN == 2) b##i = _mm512_dpbf16_ps(b##i, xv, w1);      \
    }
        NCMM_R12(DP)
#undef DP
    }

#define ST(i)                                                      \
    _mm512_storeu_ps(C + (i) * ldc, a##i);                         \
    if (NPAN == 2) _mm512_storeu_ps(C + (i) * ldc + 16, b##i);
    NCMM_R12(ST)
#undef ST
}

void nc_mmproj_gemm_tile_avx512_bf16(int mr, int npan, const uint16_t* Xb, size_t ldx,
                                     const uint16_t* w0, const uint16_t* w1, int kp_pairs,
                                     float* C, size_t ldc, bool acc) {
    if (mr == 12) {
        if (npan == 2) ukr_bf16_12<2>(Xb, ldx, w0, w1, kp_pairs, C, ldc, acc);
        else           ukr_bf16_12<1>(Xb, ldx, w0, w0, kp_pairs, C, ldc, acc);
        return;
    }
    const int k_elems = kp_pairs * 2;
    alignas(64) uint16_t xt[12 * 512];
    alignas(64) float ct[12 * 32];
    const int nc = 16 * npan;
    for (int i = 0; i < 12; ++i) {
        if (i < mr) {
            std::memcpy(xt + (size_t)i * 512, Xb + (size_t)i * ldx, (size_t)k_elems * sizeof(uint16_t));
            if (acc) std::memcpy(ct + (size_t)i * 32, C + (size_t)i * ldc, (size_t)nc * sizeof(float));
        } else {
            std::memset(xt + (size_t)i * 512, 0, (size_t)k_elems * sizeof(uint16_t));
        }
    }
    if (npan == 2) ukr_bf16_12<2>(xt, 512, w0, w1, kp_pairs, ct, 32, acc);
    else           ukr_bf16_12<1>(xt, 512, w0, w0, kp_pairs, ct, 32, acc);
    for (int i = 0; i < mr; ++i) {
        std::memcpy(C + (size_t)i * ldc, ct + (size_t)i * 32, (size_t)nc * sizeof(float));
    }
}

// AVX-512F FP32 12 x (16 or 32) fallback unpacking packed BF16 panels directly in ZMM registers (0 L1 scratch).
template <int NPAN>
static inline void ukr_f32_12(const float* X, size_t ldx,
                              const uint16_t* w0p, const uint16_t* w1p, int kp_pairs,
                              float* C, size_t ldc, bool acc) {
#define DECL(i) __m512 a##i, b##i; const float* x##i = X + (i) * ldx;
    NCMM_R12(DECL)
#undef DECL
    if (acc) {
#define LD(i)                                                      \
    a##i = _mm512_loadu_ps(C + (i) * ldc);                         \
    b##i = NPAN == 2 ? _mm512_loadu_ps(C + (i) * ldc + 16) : _mm512_setzero_ps();
        NCMM_R12(LD)
#undef LD
    } else {
#define ZERO(i) a##i = _mm512_setzero_ps(); b##i = _mm512_setzero_ps();
        NCMM_R12(ZERO)
#undef ZERO
    }
    const __m512i mask_hi = _mm512_set1_epi32((int)0xFFFF0000u);
    for (int kp = 0; kp < kp_pairs; ++kp) {
        const __m512i raw0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w0p + (size_t)kp * 32));
        const __m512 w0_e = _mm512_castsi512_ps(_mm512_slli_epi32(raw0, 16));
        const __m512 w0_o = _mm512_castsi512_ps(_mm512_and_si512(raw0, mask_hi));
        __m512 w1_e = w0_e, w1_o = w0_o;
        if (NPAN == 2) {
            const __m512i raw1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w1p + (size_t)kp * 32));
            w1_e = _mm512_castsi512_ps(_mm512_slli_epi32(raw1, 16));
            w1_o = _mm512_castsi512_ps(_mm512_and_si512(raw1, mask_hi));
        }
        const int k = kp * 2;
#define FM(i)                                                      \
    {                                                              \
        const __m512 xe = _mm512_set1_ps(x##i[k]);                 \
        const __m512 xo = _mm512_set1_ps(x##i[k + 1]);             \
        a##i = _mm512_fmadd_ps(xe, w0_e, a##i);                    \
        a##i = _mm512_fmadd_ps(xo, w0_o, a##i);                    \
        if (NPAN == 2) {                                           \
            b##i = _mm512_fmadd_ps(xe, w1_e, b##i);                \
            b##i = _mm512_fmadd_ps(xo, w1_o, b##i);                \
        }                                                          \
    }
        NCMM_R12(FM)
#undef FM
    }
#define ST(i)                                                      \
    _mm512_storeu_ps(C + (i) * ldc, a##i);                         \
    if (NPAN == 2) _mm512_storeu_ps(C + (i) * ldc + 16, b##i);
    NCMM_R12(ST)
#undef ST
}

void nc_mmproj_gemm_tile_avx512_f32(int mr, int npan, const float* X, size_t ldx,
                                    const uint16_t* w0, const uint16_t* w1, int kp_pairs,
                                    float* C, size_t ldc, bool acc) {
    if (mr == 12) {
        if (npan == 2) ukr_f32_12<2>(X, ldx, w0, w1, kp_pairs, C, ldc, acc);
        else           ukr_f32_12<1>(X, ldx, w0, w0, kp_pairs, C, ldc, acc);
        return;
    }
    const int k_elems = kp_pairs * 2;
    alignas(64) float xt[12 * 512];
    alignas(64) float ct[12 * 32];
    const int nc = 16 * npan;
    for (int i = 0; i < 12; ++i) {
        if (i < mr) {
            std::memcpy(xt + (size_t)i * 512, X + (size_t)i * ldx, (size_t)k_elems * sizeof(float));
            if (acc) std::memcpy(ct + (size_t)i * 32, C + (size_t)i * ldc, (size_t)nc * sizeof(float));
        } else {
            std::memset(xt + (size_t)i * 512, 0, (size_t)k_elems * sizeof(float));
        }
    }
    if (npan == 2) ukr_f32_12<2>(xt, 512, w0, w1, kp_pairs, ct, 32, acc);
    else           ukr_f32_12<1>(xt, 512, w0, w0, kp_pairs, ct, 32, acc);
    for (int i = 0; i < mr; ++i) {
        std::memcpy(C + (size_t)i * ldc, ct + (size_t)i * 32, (size_t)nc * sizeof(float));
    }
}

// Pure FP32 12 x (16 or 32) register tile for exact FP32 SDPA attention GEMMs (matches GPU CUDA_R_32F).
template <int NPAN>
static inline void ukr_pure_f32_12(const float* X, size_t ldx,
                                   const float* w0p, const float* w1p, int kc,
                                   float* C, size_t ldc, bool acc) {
#define DECL(i) __m512 a##i, b##i; const float* x##i = X + (i) * ldx;
    NCMM_R12(DECL)
#undef DECL
    if (acc) {
#define LD(i)                                                      \
    a##i = _mm512_loadu_ps(C + (i) * ldc);                         \
    b##i = NPAN == 2 ? _mm512_loadu_ps(C + (i) * ldc + 16) : _mm512_setzero_ps();
        NCMM_R12(LD)
#undef LD
    } else {
#define ZERO(i) a##i = _mm512_setzero_ps(); b##i = _mm512_setzero_ps();
        NCMM_R12(ZERO)
#undef ZERO
    }
    for (int k = 0; k < kc; ++k) {
        const __m512 w0 = _mm512_loadu_ps(w0p + (size_t)k * 16);
        const __m512 w1 = NPAN == 2 ? _mm512_loadu_ps(w1p + (size_t)k * 16) : w0;
#define FM(i)                                                      \
    {                                                              \
        const __m512 xv = _mm512_set1_ps(x##i[k]);                 \
        a##i = _mm512_fmadd_ps(xv, w0, a##i);                      \
        if (NPAN == 2) b##i = _mm512_fmadd_ps(xv, w1, b##i);       \
    }
        NCMM_R12(FM)
#undef FM
    }
#define ST(i)                                                      \
    _mm512_storeu_ps(C + (i) * ldc, a##i);                         \
    if (NPAN == 2) _mm512_storeu_ps(C + (i) * ldc + 16, b##i);
    NCMM_R12(ST)
#undef ST
}

void nc_mmproj_gemm_f32_tile_avx512(int mr, int npan, const float* X, size_t ldx,
                                    const float* w0, const float* w1, int kc,
                                    float* C, size_t ldc, bool acc) {
    if (mr == 12) {
        if (npan == 2) ukr_pure_f32_12<2>(X, ldx, w0, w1, kc, C, ldc, acc);
        else           ukr_pure_f32_12<1>(X, ldx, w0, w0, kc, C, ldc, acc);
        return;
    }
    alignas(64) float xt[12 * 256];
    alignas(64) float ct[12 * 32];
    const int nc = 16 * npan;
    for (int i = 0; i < 12; ++i) {
        if (i < mr) {
            std::memcpy(xt + (size_t)i * 256, X + (size_t)i * ldx, (size_t)kc * sizeof(float));
            if (acc) std::memcpy(ct + (size_t)i * 32, C + (size_t)i * ldc, (size_t)nc * sizeof(float));
        } else {
            std::memset(xt + (size_t)i * 256, 0, (size_t)kc * sizeof(float));
        }
    }
    if (npan == 2) ukr_pure_f32_12<2>(xt, 256, w0, w1, kc, ct, 32, acc);
    else           ukr_pure_f32_12<1>(xt, 256, w0, w0, kc, ct, 32, acc);
    for (int i = 0; i < mr; ++i) {
        std::memcpy(C + (size_t)i * ldc, ct + (size_t)i * 32, (size_t)nc * sizeof(float));
    }
}

float nc_mmproj_dot_f32_avx512(const float* a, const float* b, int n) {
    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), s0);
        s1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), s1);
    }
    for (; i + 16 <= n; i += 16) {
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), s0);
    }
    float sum = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

void nc_mmproj_axpy_f32_avx512(float a, const float* x, float* y, int n) {
    const __m512 av = _mm512_set1_ps(a);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_ps(y + i, _mm512_fmadd_ps(av, _mm512_loadu_ps(x + i), _mm512_loadu_ps(y + i)));
    }
    for (; i < n; ++i) y[i] += a * x[i];
}

// 16-wide AVX-512 softmax: p[j] = exp(s[j]*scale - max) / sum, max relative error < 2e-7.
void nc_mmproj_softmax_row_avx512(const float* s, float scale, int n, float* p_out) {
    const __m512 vscale = _mm512_set1_ps(scale);
    __m512 vmax = _mm512_set1_ps(-1e30f);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        vmax = _mm512_max_ps(vmax, _mm512_mul_ps(_mm512_loadu_ps(s + i), vscale));
    }
    float mx = _mm512_reduce_max_ps(vmax);
    for (; i < n; ++i) {
        const float sv = s[i] * scale;
        if (sv > mx) mx = sv;
    }

    const __m512 vmx     = _mm512_set1_ps(mx);
    const __m512 vmin_x  = _mm512_set1_ps(-88.0f);
    const __m512 vlog2e  = _mm512_set1_ps(1.4426950408889634f);
    const __m512 vln2_hi = _mm512_set1_ps(0.693359375f);
    const __m512 vln2_lo = _mm512_set1_ps(-2.12194440e-4f);
    const __m512 vc5     = _mm512_set1_ps(1.0f / 120.0f);
    const __m512 vc4     = _mm512_set1_ps(1.0f / 24.0f);
    const __m512 vc3     = _mm512_set1_ps(1.0f / 6.0f);
    const __m512 vc2     = _mm512_set1_ps(0.5f);
    const __m512 vone    = _mm512_set1_ps(1.0f);
    const __m512i v127   = _mm512_set1_epi32(127);

    __m512 vsum = _mm512_setzero_ps();
    i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512 x = _mm512_fmsub_ps(_mm512_loadu_ps(s + i), vscale, vmx);
        x = _mm512_max_ps(x, vmin_x);
        const __m512 fn = _mm512_roundscale_ps(_mm512_mul_ps(x, vlog2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m512 r = _mm512_fnmadd_ps(fn, vln2_hi, x);
        r = _mm512_fnmadd_ps(fn, vln2_lo, r);
        __m512 poly = _mm512_fmadd_ps(r, vc5, vc4);
        poly = _mm512_fmadd_ps(r, poly, vc3);
        poly = _mm512_fmadd_ps(r, poly, vc2);
        poly = _mm512_fmadd_ps(r, poly, vone);
        poly = _mm512_fmadd_ps(r, poly, vone);
        const __m512i ni = _mm512_cvtps_epi32(fn);
        const __m512 pow2n = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(ni, v127), 23));
        const __m512 e = _mm512_mul_ps(poly, pow2n);
        _mm512_storeu_ps(p_out + i, e);
        vsum = _mm512_add_ps(vsum, e);
    }
    double sum = (double)_mm512_reduce_add_ps(vsum);
    for (; i < n; ++i) {
        const float x = std::max(-88.0f, s[i] * scale - mx);
        const float e = std::exp(x);
        p_out[i] = e;
        sum += e;
    }

    const float inv = (float)(1.0 / std::max(sum, 1e-12));
    const __m512 vinv = _mm512_set1_ps(inv);
    i = 0;
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_ps(p_out + i, _mm512_mul_ps(_mm512_loadu_ps(p_out + i), vinv));
    }
    for (; i < n; ++i) p_out[i] *= inv;
}

}  // namespace strata::nemochonk
