// engine/src/nemochonk/nc_mmproj_cpu.cpp - Baseline-ISA coordinator for native CPU Pixtral vision encoder.
// Supports runtime CPUID dispatch: AVX-512 BF16 (vdpbf16ps) -> AVX-512F -> AVX2+FMA -> portable scalar.
// Zero GPU VRAM (permanent or temporary); preloads weights as compact packed BF16 panels in host RAM.
#include "nc_mmproj_cpu.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#endif

namespace strata::nemochonk {

namespace {

// ---- Runtime CPUID detection (safe on baseline x86-64 / ARM / RISC-V) ----
NcMmprojCpuIsa detect_cpu_isa() {
    if (const char* env = std::getenv("STRATA_MMPROJ_CPU_ISA")) {
        if (std::strcmp(env, "scalar") == 0) return NcMmprojCpuIsa::SCALAR;
#if defined(NC_HAVE_AVX2_TU)
        if (std::strcmp(env, "avx2") == 0) return NcMmprojCpuIsa::AVX2;
#endif
#if defined(NC_HAVE_AVX512_TU)
        if (std::strcmp(env, "avx512") == 0 || std::strcmp(env, "avx512f") == 0) return NcMmprojCpuIsa::AVX512F;
        if (std::strcmp(env, "avx512_bf16") == 0 || std::strcmp(env, "avx512bf16") == 0) return NcMmprojCpuIsa::AVX512_BF16;
#endif
    }
#if defined(__x86_64__) || defined(_M_X64)
#if defined(_MSC_VER) && !defined(__clang__)
    int r[4];
    __cpuid(r, 0);
    if (r[0] < 7) return NcMmprojCpuIsa::SCALAR;
    __cpuid(r, 1);
    const bool fma = (r[2] >> 12) & 1;
    const bool osx = (r[2] >> 27) & 1;
    __cpuidex(r, 7, 0);
    const bool avx2 = (r[1] >> 5) & 1;
    if (!(fma && osx && avx2) || ((_xgetbv(0) & 6) != 6)) return NcMmprojCpuIsa::SCALAR;
#if defined(NC_HAVE_AVX512_TU)
    const bool avx512f = (r[1] >> 16) & 1;
    const bool avx512bw = (r[1] >> 30) & 1;
    const bool avx512vl = (r[1] >> 31) & 1;
    if (avx512f && avx512bw && avx512vl && ((_xgetbv(0) & 0xE6) == 0xE6)) {
        __cpuidex(r, 7, 1);
        const bool bf16 = (r[0] >> 5) & 1;
        return bf16 ? NcMmprojCpuIsa::AVX512_BF16 : NcMmprojCpuIsa::AVX512F;
    }
#endif
#if defined(NC_HAVE_AVX2_TU)
    return NcMmprojCpuIsa::AVX2;
#else
    return NcMmprojCpuIsa::SCALAR;
#endif
#else
    __builtin_cpu_init();
#if defined(NC_HAVE_AVX512_TU)
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl")) {
        if (__builtin_cpu_supports("avx512bf16")) return NcMmprojCpuIsa::AVX512_BF16;
        return NcMmprojCpuIsa::AVX512F;
    }
#endif
#if defined(NC_HAVE_AVX2_TU)
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) return NcMmprojCpuIsa::AVX2;
#endif
    return NcMmprojCpuIsa::SCALAR;
#endif
#else
    return NcMmprojCpuIsa::SCALAR;
#endif
}

const char* isa_to_str(NcMmprojCpuIsa isa) {
    switch (isa) {
        case NcMmprojCpuIsa::AVX512_BF16: return "avx512-bf16";
        case NcMmprojCpuIsa::AVX512F:     return "avx512f";
        case NcMmprojCpuIsa::AVX2:        return "avx2";
        default:                          return "scalar";
    }
}

static inline uint16_t f32_to_bf16_rn(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static inline float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

// Lightweight persistent thread pool (0% idle CPU via condition_variable; spins briefly only during work)
class VisionPool {
public:
    explicit VisionPool(int nthreads) : nth_(std::max(1, nthreads)) {
        for (int i = 1; i < nth_; ++i) {
            workers_.emplace_back([this, i]() { worker_loop(i); });
        }
    }
    ~VisionPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_.notify_all();
        for (auto& t : workers_) t.join();
    }

    int size() const { return nth_; }

    void run(int ntasks, const std::function<void(int, int)>& f) {
        if (ntasks <= 0) return;
        if (nth_ == 1 || ntasks == 1) {
            for (int t = 0; t < ntasks; ++t) f(t, 0);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            fn_ = &f;
            total_ = ntasks;
            next_.store(0, std::memory_order_relaxed);
            busy_ = nth_ - 1;
            ++gen_;
        }
        cv_.notify_all();
        for (int t = next_.fetch_add(1, std::memory_order_relaxed); t < ntasks;
             t = next_.fetch_add(1, std::memory_order_relaxed)) {
            f(t, 0);
        }
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() { return busy_ == 0; });
    }

private:
    void worker_loop(int tid) {
        int seen = 0;
        for (;;) {
            const std::function<void(int, int)>* f = nullptr;
            int n = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() { return gen_ != seen; });
                seen = gen_;
                if (stop_) return;
                f = fn_;
                n = total_;
            }
            for (int t = next_.fetch_add(1, std::memory_order_relaxed); t < n;
                 t = next_.fetch_add(1, std::memory_order_relaxed)) {
                (*f)(t, tid);
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (--busy_ == 0) cv_done_.notify_one();
            }
        }
    }

    int nth_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable cv_done_;
    bool stop_ = false;
    int gen_ = 0;
    int total_ = 0;
    int busy_ = 0;
    std::atomic<int> next_{0};
    const std::function<void(int, int)>* fn_ = nullptr;
};

// Pack row-major F32 matrix [N, K] into [Np/16, Kp/2, 16, 2] BF16 panel layout.
void pack_f32_to_bf16_panels(const float* src, int N, int K, NcMmprojPackedBf16& out) {
    out.N = N;
    out.Np = (N + 15) / 16 * 16;
    out.K = K;
    out.Kp = (K + 15) / 16 * 16;
    const int npan = out.Np / 16;
    const int kpairs = out.Kp / 2;
    out.w.assign((size_t)npan * kpairs * 32, 0u);
    for (int p = 0; p < npan; ++p) {
        uint16_t* dst_p = out.w.data() + (size_t)p * kpairs * 32;
        const int n_lo = p * 16;
        const int n_cnt = std::min(16, N - n_lo);
        for (int kp = 0; kp < kpairs; ++kp) {
            const int k0 = kp * 2;
            const int k1 = k0 + 1;
            uint16_t* dst = dst_p + (size_t)kp * 32;
            for (int j = 0; j < n_cnt; ++j) {
                const float* row = src + (size_t)(n_lo + j) * K;
                dst[2 * j + 0] = (k0 < K) ? f32_to_bf16_rn(row[k0]) : 0u;
                dst[2 * j + 1] = (k1 < K) ? f32_to_bf16_rn(row[k1]) : 0u;
            }
        }
    }
}

// Pack row-major raw BF16 matrix [N, K] directly into [Np/16, Kp/2, 16, 2] BF16 panel layout (zero FP32 roundtrip).
void pack_bf16_to_bf16_panels(const uint16_t* src, int N, int K, NcMmprojPackedBf16& out) {
    out.N = N;
    out.Np = (N + 15) / 16 * 16;
    out.K = K;
    out.Kp = (K + 15) / 16 * 16;
    const int npan = out.Np / 16;
    const int kpairs = out.Kp / 2;
    out.w.assign((size_t)npan * kpairs * 32, 0u);
    for (int p = 0; p < npan; ++p) {
        uint16_t* dst_p = out.w.data() + (size_t)p * kpairs * 32;
        const int n_lo = p * 16;
        const int n_cnt = std::min(16, N - n_lo);
        for (int kp = 0; kp < kpairs; ++kp) {
            const int k0 = kp * 2;
            const int k1 = k0 + 1;
            uint16_t* dst = dst_p + (size_t)kp * 32;
            for (int j = 0; j < n_cnt; ++j) {
                const uint16_t* row = src + (size_t)(n_lo + j) * K;
                dst[2 * j + 0] = (k0 < K) ? row[k0] : 0u;
                dst[2 * j + 1] = (k1 < K) ? row[k1] : 0u;
            }
        }
    }
}

void gemm_tile_scalar(int mr, const float* X, size_t ldx, const uint16_t* wp, int kp_pairs,
                      float* C, size_t ldc, bool acc) {
    for (int i = 0; i < mr; ++i) {
        float acc_row[16];
        for (int j = 0; j < 16; ++j) acc_row[j] = acc ? C[(size_t)i * ldc + j] : 0.0f;
        const float* xi = X + (size_t)i * ldx;
        for (int kp = 0; kp < kp_pairs; ++kp) {
            const float x0 = xi[2 * kp + 0];
            const float x1 = xi[2 * kp + 1];
            const uint16_t* w = wp + (size_t)kp * 32;
            for (int j = 0; j < 16; ++j) {
                acc_row[j] += x0 * bf16_to_f32(w[2 * j + 0]) + x1 * bf16_to_f32(w[2 * j + 1]);
            }
        }
        for (int j = 0; j < 16; ++j) C[(size_t)i * ldc + j] = acc_row[j];
    }
}

// Multi-threaded tiled GEMM: Y[M, N] = X[M, K] @ W^T (W packed as [Np/16, Kp/2, 16, 2] BF16).
// Writes Y with stride Np (or exact N when N == Np, which holds for all Pixtral projections: 2048, 3072, 6144).
void cpu_linear(VisionPool& pool, NcMmprojCpuIsa isa,
                const NcMmprojPackedBf16& W, const float* X, int M, size_t ldx,
                float* Y, size_t ldy,
                std::vector<float>& x_f32_pad, std::vector<uint16_t>& x_bf16) {
    const int K = W.K, Kp = W.Kp, Np = W.Np;
    const int npan = Np / 16;
    const int kpairs_total = Kp / 2;

    const bool use_bf16_kernel = (isa == NcMmprojCpuIsa::AVX512_BF16);
    const bool use_avx512 = (isa == NcMmprojCpuIsa::AVX512_BF16 || isa == NcMmprojCpuIsa::AVX512F);

    if (use_bf16_kernel) {
        x_bf16.resize((size_t)M * Kp);
        pool.run(M, [&](int m, int) {
            const float* src = X + (size_t)m * ldx;
            uint16_t* dst = x_bf16.data() + (size_t)m * Kp;
#if defined(NC_HAVE_AVX512_TU)
            nc_mmproj_cvt_f32_to_bf16_avx512(src, dst, K);
#else
            for (int k = 0; k < K; ++k) dst[k] = f32_to_bf16_rn(src[k]);
#endif
            for (int k = K; k < Kp; ++k) dst[k] = 0u;
        });
    } else if (Kp != K || ldx != (size_t)K) {
        x_f32_pad.resize((size_t)M * Kp);
        pool.run(M, [&](int m, int) {
            float* dst = x_f32_pad.data() + (size_t)m * Kp;
            std::memcpy(dst, X + (size_t)m * ldx, (size_t)K * sizeof(float));
            for (int k = K; k < Kp; ++k) dst[k] = 0.0f;
        });
    }

    const float* Xp = (Kp != K || ldx != (size_t)K) ? x_f32_pad.data() : X;
    const size_t ldp = (size_t)Kp;

    // L1/L2 cache-blocked tiling:
    //   KC = 256 (128 k-pairs -> 8 KiB per 16-col BF16 panel, 16 KiB per 32-col pair -> L1D resident!)
    //   MB <= 192 rows -> X tile (192*256*2 = 96 KiB) + C tile (24 KiB) -> 100% private L2 resident!
    //   Loop j (panel pair) OUTSIDE m0 so w0/w1 stay pinned in L1D across all rows in [mlo, mhi).
    constexpr int KC = 256;
    constexpr int KP_BLOCK = KC / 2;
    constexpr int NP = 4;  // 64 output cols per task
    const int ngrp = (npan + NP - 1) / NP;
    const int MR = use_avx512 ? 12 : 6;
    const int MB_MAX = use_avx512 ? 192 : 144;
    const int nth = pool.size();
    const int min_mch = (M + MB_MAX - 1) / MB_MAX;
    int mch = std::max(min_mch, std::min((3 * nth + ngrp - 1) / ngrp, (M + MR - 1) / MR));
    const int MB = std::max(MR, ((M + mch - 1) / mch + MR - 1) / MR * MR);
    mch = (M + MB - 1) / MB;

    pool.run(ngrp * mch, [&](int task, int) {
        const int g = task / mch;
        const int mc = task % mch;
        const int p0 = g * NP;
        const int np = std::min(NP, npan - p0);
        const int mlo = mc * MB;
        const int mhi = std::min(M, mlo + MB);

        for (int kp0 = 0; kp0 < kpairs_total; kp0 += KP_BLOCK) {
            const int kpc = std::min(KP_BLOCK, kpairs_total - kp0);
            const bool acc = (kp0 > 0);
            const int k0 = kp0 * 2;
#if defined(NC_HAVE_AVX512_TU)
            if (use_bf16_kernel) {
                for (int j = 0; j < np; j += 2) {
                    const int n2 = std::min(2, np - j);
                    const uint16_t* w0 = W.w.data() + ((size_t)(p0 + j) * kpairs_total + kp0) * 32;
                    const uint16_t* w1 = (n2 == 2)
                        ? (W.w.data() + ((size_t)(p0 + j + 1) * kpairs_total + kp0) * 32)
                        : w0;
                    for (int m0 = mlo; m0 < mhi; m0 += MR) {
                        const int mr = std::min(MR, mhi - m0);
                        const uint16_t* xt = x_bf16.data() + (size_t)m0 * ldp + k0;
                        nc_mmproj_gemm_tile_avx512_bf16(
                            mr, n2, xt, ldp, w0, w1, kpc,
                            Y + (size_t)m0 * ldy + (size_t)(p0 + j) * 16, ldy, acc);
                    }
                }
                continue;
            }
            if (isa == NcMmprojCpuIsa::AVX512F) {
                for (int j = 0; j < np; j += 2) {
                    const int n2 = std::min(2, np - j);
                    const uint16_t* w0 = W.w.data() + ((size_t)(p0 + j) * kpairs_total + kp0) * 32;
                    const uint16_t* w1 = (n2 == 2)
                        ? (W.w.data() + ((size_t)(p0 + j + 1) * kpairs_total + kp0) * 32)
                        : w0;
                    for (int m0 = mlo; m0 < mhi; m0 += MR) {
                        const int mr = std::min(MR, mhi - m0);
                        const float* xt = Xp + (size_t)m0 * ldp + k0;
                        nc_mmproj_gemm_tile_avx512_f32(
                            mr, n2, xt, ldp, w0, w1, kpc,
                            Y + (size_t)m0 * ldy + (size_t)(p0 + j) * 16, ldy, acc);
                    }
                }
                continue;
            }
#endif
            for (int j = 0; j < np; ++j) {
                const uint16_t* w0 = W.w.data() + ((size_t)(p0 + j) * kpairs_total + kp0) * 32;
                for (int m0 = mlo; m0 < mhi; m0 += MR) {
                    const int mr = std::min(MR, mhi - m0);
                    const float* xt = Xp + (size_t)m0 * ldp + k0;
                    float* c_dst = Y + (size_t)m0 * ldy + (size_t)(p0 + j) * 16;
#if defined(NC_HAVE_AVX2_TU)
                    if (isa == NcMmprojCpuIsa::AVX2) {
                        nc_mmproj_gemm_tile_avx2(mr, xt, ldp, w0, kpc, c_dst, ldy, acc);
                        continue;
                    }
#endif
                    gemm_tile_scalar(mr, xt, ldp, w0, kpc, c_dst, ldy, acc);
                }
            }
        }
    });
}

inline float dot_f32(NcMmprojCpuIsa isa, const float* a, const float* b, int n) {
#if defined(NC_HAVE_AVX512_TU)
    if (isa == NcMmprojCpuIsa::AVX512_BF16 || isa == NcMmprojCpuIsa::AVX512F) {
        return nc_mmproj_dot_f32_avx512(a, b, n);
    }
#endif
#if defined(NC_HAVE_AVX2_TU)
    if (isa == NcMmprojCpuIsa::AVX2) {
        return nc_mmproj_dot_f32_avx2(a, b, n);
    }
#endif
    float s = 0.0f;
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

inline void axpy_f32(NcMmprojCpuIsa isa, float a, const float* x, float* y, int n) {
#if defined(NC_HAVE_AVX512_TU)
    if (isa == NcMmprojCpuIsa::AVX512_BF16 || isa == NcMmprojCpuIsa::AVX512F) {
        nc_mmproj_axpy_f32_avx512(a, x, y, n);
        return;
    }
#endif
#if defined(NC_HAVE_AVX2_TU)
    if (isa == NcMmprojCpuIsa::AVX2) {
        nc_mmproj_axpy_f32_avx2(a, x, y, n);
        return;
    }
#endif
    for (int i = 0; i < n; ++i) y[i] += a * x[i];
}

void rmsnorm_rows(VisionPool& pool, const float* x, const float* w, int M, int D, float eps, float* y) {
    pool.run(M, [&](int m, int) {
        const float* r = x + (size_t)m * D;
        float* o = y + (size_t)m * D;
        double ss = 0.0;
        for (int c = 0; c < D; ++c) ss += (double)r[c] * r[c];
        const float inv = 1.0f / std::sqrt((float)(ss / D) + eps);
        for (int c = 0; c < D; ++c) o[c] = r[c] * inv * w[c];
    });
}

void build_2d_rope(int nh, int nw, int hd, float base, float* out_cos, float* out_sin) {
    const int half = hd / 2;
    const int qtr = half / 2;
    std::vector<float> inv_h((size_t)qtr), inv_w((size_t)qtr);
    for (int i = 0; i < qtr; ++i) {
        inv_h[(size_t)i] = 1.0f / std::pow(base, (4.0f * i) / (float)hd);
        inv_w[(size_t)i] = 1.0f / std::pow(base, (4.0f * i + 2.0f) / (float)hd);
    }
    for (int py = 0; py < nh; ++py) {
        for (int px = 0; px < nw; ++px) {
            float* c = out_cos + (size_t)(py * nw + px) * hd;
            float* s = out_sin + (size_t)(py * nw + px) * hd;
            for (int i = 0; i < qtr; ++i) {
                const float th = py * inv_h[(size_t)i];
                const float tw = px * inv_w[(size_t)i];
                const float ch = std::cos(th), sh = std::sin(th);
                const float cw = std::cos(tw), sw = std::sin(tw);
                c[2 * i]            = ch; c[2 * i + 1]        = ch;
                s[2 * i]            = sh; s[2 * i + 1]        = sh;
                c[half + 2 * i]     = cw; c[half + 2 * i + 1] = cw;
                s[half + 2 * i]     = sw; s[half + 2 * i + 1] = sw;
            }
        }
    }
}

void apply_2d_rope_rows(VisionPool& pool, float* t, int N, int n_heads, int hd,
                        const float* rcos, const float* rsin) {
    const int half = hd / 2;
    pool.run(N, [&](int tok, int) {
        const float* c = rcos + (size_t)tok * hd;
        const float* s = rsin + (size_t)tok * hd;
        for (int h = 0; h < n_heads; ++h) {
            float* v = t + ((size_t)tok * n_heads + h) * hd;
            for (int i = 0; i < half; ++i) {
                const float x0 = v[2 * i];
                const float x1 = v[2 * i + 1];
                v[2 * i]     = x0 * c[2 * i] - x1 * s[2 * i];
                v[2 * i + 1] = x0 * s[2 * i] + x1 * c[2 * i];
            }
        }
    });
}

// Direct per-head multi-threaded SDPA for small N (< 256)
void attention_direct(VisionPool& pool, NcMmprojCpuIsa isa,
                      const float* Q, const float* K, const float* V,
                      int N, int n_heads, int hd, float* O) {
    const int H = n_heads * hd;
    const int QB = 4;
    const int nqb = (N + QB - 1) / QB;
    const float scale = 1.0f / std::sqrt((float)hd);
    pool.run(n_heads * nqb, [&](int task, int) {
        static thread_local std::vector<float> sc;
        static thread_local std::vector<float> acc;
        sc.resize((size_t)N);
        acc.resize((size_t)hd);
        const int h = task / nqb;
        const int qb = task % nqb;
        const int i_end = std::min(N, (qb + 1) * QB);
        for (int i = qb * QB; i < i_end; ++i) {
            const float* q = Q + (size_t)i * H + h * hd;
            float mx = -1e30f;
            for (int j = 0; j < N; ++j) {
                const float s = dot_f32(isa, q, K + (size_t)j * H + h * hd, hd) * scale;
                sc[(size_t)j] = s;
                if (s > mx) mx = s;
            }
            double sum = 0.0;
            for (int j = 0; j < N; ++j) {
                const float e = std::exp(sc[(size_t)j] - mx);
                sc[(size_t)j] = e;
                sum += e;
            }
            const float inv = (float)(1.0 / std::max(sum, 1e-12));
            std::fill(acc.begin(), acc.end(), 0.0f);
            for (int j = 0; j < N; ++j) {
                axpy_f32(isa, sc[(size_t)j] * inv, V + (size_t)j * H + h * hd, acc.data(), hd);
            }
            std::memcpy(O + (size_t)i * H + h * hd, acc.data(), (size_t)hd * sizeof(float));
        }
    });
}

void gemm_f32_tile_scalar(int mr, const float* X, size_t ldx, const float* wp, int kc,
                          float* C, size_t ldc, bool acc) {
    for (int i = 0; i < mr; ++i) {
        float acc_row[16];
        for (int j = 0; j < 16; ++j) acc_row[j] = acc ? C[(size_t)i * ldc + j] : 0.0f;
        const float* xi = X + (size_t)i * ldx;
        for (int k = 0; k < kc; ++k) {
            const float xv = xi[k];
            const float* w = wp + (size_t)k * 16;
            for (int j = 0; j < 16; ++j) acc_row[j] += xv * w[j];
        }
        for (int j = 0; j < 16; ++j) C[(size_t)i * ldc + j] = acc_row[j];
    }
}

// Single-thread cache-blocked pure FP32 GEMM: Y[M, Np] = X[M, K] @ W_panels^T (W_panels: [Np/16, K, 16]).
void gemm_f32_serial(NcMmprojCpuIsa isa, const float* X, size_t ldx, int M, int K,
                     const float* W_panels, int Np, float* Y, size_t ldy) {
    const int npan = Np / 16;
    const bool use_avx512 = (isa == NcMmprojCpuIsa::AVX512_BF16 || isa == NcMmprojCpuIsa::AVX512F);
    const int MR = use_avx512 ? 12 : 6;
    constexpr int KC = 256;
    for (int k0 = 0; k0 < K; k0 += KC) {
        const int kc = std::min(KC, K - k0);
        const bool acc = (k0 > 0);
#if defined(NC_HAVE_AVX512_TU)
        if (use_avx512) {
            for (int p = 0; p < npan; p += 2) {
                const int n2 = std::min(2, npan - p);
                const float* w0 = W_panels + ((size_t)p * K + k0) * 16;
                const float* w1 = (n2 == 2) ? (W_panels + ((size_t)(p + 1) * K + k0) * 16) : w0;
                for (int m0 = 0; m0 < M; m0 += MR) {
                    const int mr = std::min(MR, M - m0);
                    nc_mmproj_gemm_f32_tile_avx512(mr, n2, X + (size_t)m0 * ldx + k0, ldx,
                                                   w0, w1, kc, Y + (size_t)m0 * ldy + (size_t)p * 16, ldy, acc);
                }
            }
            continue;
        }
#endif
        for (int p = 0; p < npan; ++p) {
            const float* w0 = W_panels + ((size_t)p * K + k0) * 16;
            for (int m0 = 0; m0 < M; m0 += MR) {
                const int mr = std::min(MR, M - m0);
                float* c_dst = Y + (size_t)m0 * ldy + (size_t)p * 16;
#if defined(NC_HAVE_AVX2_TU)
                if (isa == NcMmprojCpuIsa::AVX2) {
                    nc_mmproj_gemm_f32_tile_avx2(mr, X + (size_t)m0 * ldx + k0, ldx, w0, kc, c_dst, ldy, acc);
                    continue;
                }
#endif
                gemm_f32_tile_scalar(mr, X + (size_t)m0 * ldx + k0, ldx, w0, kc, c_dst, ldy, acc);
            }
        }
    }
}

#if defined(NC_HAVE_AVX512_TU)
// Single-thread cache-blocked AVX-512 BF16 GEMM: Y[M, Np] = Xb[M, Kp] @ W_panels^T (W_panels: [Np/16, Kp/2, 16, 2] BF16).
void gemm_bf16_serial_avx512(const uint16_t* Xb, size_t ldx, int M, int Kp,
                             const uint16_t* W_panels, int Np, float* Y, size_t ldy) {
    const int npan = Np / 16;
    const int kpairs_total = Kp / 2;
    constexpr int KP_BLOCK = 128;  // KC = 256 -> 16 KiB per 32-col BF16 panel pair (L1D resident)
    constexpr int MR = 12;
    for (int kp0 = 0; kp0 < kpairs_total; kp0 += KP_BLOCK) {
        const int kpc = std::min(KP_BLOCK, kpairs_total - kp0);
        const bool acc = (kp0 > 0);
        const int k0 = kp0 * 2;
        for (int p = 0; p < npan; p += 2) {
            const int n2 = std::min(2, npan - p);
            const uint16_t* w0 = W_panels + ((size_t)p * kpairs_total + kp0) * 32;
            const uint16_t* w1 = (n2 == 2) ? (W_panels + ((size_t)(p + 1) * kpairs_total + kp0) * 32) : w0;
            for (int m0 = 0; m0 < M; m0 += MR) {
                const int mr = std::min(MR, M - m0);
                nc_mmproj_gemm_tile_avx512_bf16(mr, n2, Xb + (size_t)m0 * ldx + k0, ldx,
                                                w0, w1, kpc, Y + (size_t)m0 * ldy + (size_t)p * 16, ldy, acc);
            }
        }
    }
}
#endif

// Per-head parallel tiled GEMM SDPA for larger N (>= 256):
// 1 single pool.run(n_heads) per layer (zero inner barriers!), 16-wide AVX-512 softmax,
// and native AVX-512 BF16 vdpbf16ps GEMMs (with pure-FP32 fallback on AVX-512F/AVX2/scalar).
void attention_gemm(VisionPool& pool, NcMmprojCpuIsa isa,
                    const float* Q, const float* K, const float* V,
                    int N, int n_heads, int hd, float* O) {
    const int H = n_heads * hd;
    const int Np = (N + 15) / 16 * 16;
    const int hdp = (hd + 15) / 16 * 16;
    const int npan_n = Np / 16;
    const int npan_d = hdp / 16;
    const float scale = 1.0f / std::sqrt((float)hd);
    const int QB = std::min(N, 96);  // multiple of 6 and 12; keeps Q/S/P tiles L2-resident per core

#if defined(NC_HAVE_AVX512_TU)
    if (isa == NcMmprojCpuIsa::AVX512_BF16) {
        const int kh_kpairs = hdp / 2;
        const int vt_kpairs = Np / 2;
        pool.run(n_heads, [&](int h, int) {
            static thread_local std::vector<uint16_t> Kh_b, Vt_b, Qblk_b, Pm_b;
            static thread_local std::vector<float> S, Pm, Oh;
            Kh_b.assign((size_t)npan_n * kh_kpairs * 32, 0u);
            Vt_b.assign((size_t)npan_d * vt_kpairs * 32, 0u);
            Qblk_b.resize((size_t)QB * hdp);
            Pm_b.resize((size_t)QB * Np);
            S.resize((size_t)QB * Np);
            Pm.resize((size_t)QB * Np);
            Oh.resize((size_t)QB * hdp);

            // Pack Kh [N, hd] -> [Np/16, hdp/2, 16, 2] BF16
            for (int p = 0; p < npan_n; ++p) {
                uint16_t* dp = Kh_b.data() + (size_t)p * kh_kpairs * 32;
                const int n_lo = p * 16;
                const int n_cnt = std::min(16, N - n_lo);
                for (int kp = 0; kp < kh_kpairs; ++kp) {
                    const int k0 = kp * 2, k1 = k0 + 1;
                    uint16_t* dst = dp + (size_t)kp * 32;
                    for (int j = 0; j < n_cnt; ++j) {
                        const float* kr = K + (size_t)(n_lo + j) * H + h * hd;
                        dst[2 * j + 0] = (k0 < hd) ? f32_to_bf16_rn(kr[k0]) : 0u;
                        dst[2 * j + 1] = (k1 < hd) ? f32_to_bf16_rn(kr[k1]) : 0u;
                    }
                }
            }
            // Pack Vt [hd, N] -> [hdp/16, Np/2, 16, 2] BF16
            for (int p = 0; p < npan_d; ++p) {
                uint16_t* dp = Vt_b.data() + (size_t)p * vt_kpairs * 32;
                const int d_lo = p * 16;
                const int d_cnt = std::min(16, hd - d_lo);
                for (int kp = 0; kp < vt_kpairs; ++kp) {
                    const int j0 = kp * 2, j1 = j0 + 1;
                    uint16_t* dst = dp + (size_t)kp * 32;
                    const float* v0 = (j0 < N) ? (V + (size_t)j0 * H + h * hd + d_lo) : nullptr;
                    const float* v1 = (j1 < N) ? (V + (size_t)j1 * H + h * hd + d_lo) : nullptr;
                    for (int j = 0; j < d_cnt; ++j) {
                        dst[2 * j + 0] = v0 ? f32_to_bf16_rn(v0[j]) : 0u;
                        dst[2 * j + 1] = v1 ? f32_to_bf16_rn(v1[j]) : 0u;
                    }
                }
            }

            for (int q0 = 0; q0 < N; q0 += QB) {
                const int qb = std::min(QB, N - q0);
                for (int i = 0; i < qb; ++i) {
                    uint16_t* qd = Qblk_b.data() + (size_t)i * hdp;
                    nc_mmproj_cvt_f32_to_bf16_avx512(Q + (size_t)(q0 + i) * H + h * hd, qd, hd);
                    for (int d = hd; d < hdp; ++d) qd[d] = 0u;
                }
                gemm_bf16_serial_avx512(Qblk_b.data(), (size_t)hdp, qb, hdp, Kh_b.data(), Np, S.data(), (size_t)Np);
                for (int i = 0; i < qb; ++i) {
                    float* pr = Pm.data() + (size_t)i * Np;
                    nc_mmproj_softmax_row_avx512(S.data() + (size_t)i * Np, scale, N, pr);
                    uint16_t* pb = Pm_b.data() + (size_t)i * Np;
                    nc_mmproj_cvt_f32_to_bf16_avx512(pr, pb, N);
                    for (int j = N; j < Np; ++j) pb[j] = 0u;
                }
                gemm_bf16_serial_avx512(Pm_b.data(), (size_t)Np, qb, Np, Vt_b.data(), hdp, Oh.data(), (size_t)hdp);
                for (int i = 0; i < qb; ++i) {
                    std::memcpy(O + (size_t)(q0 + i) * H + h * hd, Oh.data() + (size_t)i * hdp, (size_t)hd * sizeof(float));
                }
            }
        });
        return;
    }
#endif

    pool.run(n_heads, [&](int h, int) {
        static thread_local std::vector<float> Kh, Vt, Qblk, S, Pm, Oh;
        Kh.assign((size_t)npan_n * hd * 16, 0.0f);
        Vt.assign((size_t)npan_d * N * 16, 0.0f);
        Qblk.resize((size_t)QB * hd);
        S.resize((size_t)QB * Np);
        Pm.resize((size_t)QB * N);
        Oh.resize((size_t)QB * hdp);

        // Pack Kh [N, hd] -> [Np/16, hd, 16] FP32
        for (int p = 0; p < npan_n; ++p) {
            float* dp = Kh.data() + (size_t)p * hd * 16;
            const int n_lo = p * 16;
            const int n_cnt = std::min(16, N - n_lo);
            for (int d = 0; d < hd; ++d) {
                float* dst = dp + (size_t)d * 16;
                for (int j = 0; j < n_cnt; ++j) dst[j] = K[(size_t)(n_lo + j) * H + h * hd + d];
            }
        }
        // Pack Vt [hd, N] -> [hdp/16, N, 16] FP32
        for (int p = 0; p < npan_d; ++p) {
            float* dp = Vt.data() + (size_t)p * N * 16;
            const int d_lo = p * 16;
            const int d_cnt = std::min(16, hd - d_lo);
            for (int j = 0; j < N; ++j) {
                const float* vr = V + (size_t)j * H + h * hd + d_lo;
                float* dst = dp + (size_t)j * 16;
                for (int d = 0; d < d_cnt; ++d) dst[d] = vr[d];
            }
        }

        for (int q0 = 0; q0 < N; q0 += QB) {
            const int qb = std::min(QB, N - q0);
            for (int i = 0; i < qb; ++i) {
                std::memcpy(Qblk.data() + (size_t)i * hd, Q + (size_t)(q0 + i) * H + h * hd, (size_t)hd * sizeof(float));
            }
            gemm_f32_serial(isa, Qblk.data(), (size_t)hd, qb, hd, Kh.data(), Np, S.data(), (size_t)Np);
            for (int i = 0; i < qb; ++i) {
#if defined(NC_HAVE_AVX512_TU)
                if (isa == NcMmprojCpuIsa::AVX512F) {
                    nc_mmproj_softmax_row_avx512(S.data() + (size_t)i * Np, scale, N, Pm.data() + (size_t)i * N);
                    continue;
                }
#endif
                const float* s = S.data() + (size_t)i * Np;
                float* p = Pm.data() + (size_t)i * N;
                float mx = -1e30f;
                for (int j = 0; j < N; ++j) {
                    const float sv = s[j] * scale;
                    if (sv > mx) mx = sv;
                }
                double sum = 0.0;
                for (int j = 0; j < N; ++j) {
                    const float e = std::exp(s[j] * scale - mx);
                    p[j] = e;
                    sum += e;
                }
                const float inv = (float)(1.0 / std::max(sum, 1e-12));
                for (int j = 0; j < N; ++j) p[j] *= inv;
            }
            gemm_f32_serial(isa, Pm.data(), (size_t)N, qb, N, Vt.data(), hdp, Oh.data(), (size_t)hdp);
            for (int i = 0; i < qb; ++i) {
                std::memcpy(O + (size_t)(q0 + i) * H + h * hd, Oh.data() + (size_t)i * hdp, (size_t)hd * sizeof(float));
            }
        }
    });
}

struct CpuBlock {
    std::vector<float> ln1;
    std::vector<float> ln2;
    NcMmprojPackedBf16 wq, wk, wv, wo;
    NcMmprojPackedBf16 gate, up, down;
};

}  // namespace

struct NcMmprojCpuEngine::Impl {
    bool loaded = false;
    NcMmprojConfig cfg;
    NcMmprojCpuIsa isa = NcMmprojCpuIsa::SCALAR;
    std::unique_ptr<VisionPool> pool;

    NcMmprojPackedBf16 patch_embd;
    std::vector<float> pre_ln;
    std::vector<CpuBlock> blocks;
    std::vector<float> mm_input_norm;
    NcMmprojPackedBf16 mm_patch_merger;
    NcMmprojPackedBf16 mm1;
    NcMmprojPackedBf16 mm2;
    std::vector<float> img_break;
    size_t weight_bytes = 0;
};

NcMmprojCpuEngine::NcMmprojCpuEngine() : impl_(std::make_unique<Impl>()) {}
NcMmprojCpuEngine::~NcMmprojCpuEngine() = default;

bool NcMmprojCpuEngine::is_loaded() const { return impl_ && impl_->loaded; }
NcMmprojCpuIsa NcMmprojCpuEngine::isa() const { return impl_ ? impl_->isa : NcMmprojCpuIsa::SCALAR; }
const char* NcMmprojCpuEngine::isa_name() const { return isa_to_str(isa()); }
int NcMmprojCpuEngine::num_threads() const { return (impl_ && impl_->pool) ? impl_->pool->size() : 0; }
size_t NcMmprojCpuEngine::ram_bytes() const { return impl_ ? impl_->weight_bytes : 0; }

void NcMmprojCpuEngine::unload() {
    if (!impl_) return;
    impl_->loaded = false;
    impl_->blocks.clear();
    impl_->patch_embd = {};
    impl_->mm_patch_merger = {};
    impl_->mm1 = {};
    impl_->mm2 = {};
    impl_->pre_ln.clear();
    impl_->mm_input_norm.clear();
    impl_->img_break.clear();
    impl_->weight_bytes = 0;
    impl_->pool.reset();
}

bool NcMmprojCpuEngine::load(const NcGgufDir& gguf, const NcMmprojConfig& cfg, int num_threads, std::string& err) {
    unload();
    const auto t0 = std::chrono::steady_clock::now();
    impl_->cfg = cfg;
    impl_->isa = detect_cpu_isa();

    const int hw = std::max(1, (int)std::thread::hardware_concurrency());
    const int nth = nc_mmproj_cpu_select_threads(
        num_threads, std::getenv("STRATA_MMPROJ_THREADS"), std::getenv("NCXV_THREADS"), hw);
    impl_->pool = std::make_unique<VisionPool>(nth);

    const int H = cfg.hidden_size;
    const int F = cfg.ffn_size;
    const int P = cfg.projection_dim;
    const int ps = cfg.patch_size;
    const int sm = cfg.spatial_merge_size;

    if (!gguf.read_tensor_f32("v.pre_ln.weight", impl_->pre_ln, err)) return false;
    if (!gguf.read_tensor_f32("mm.input_norm.weight", impl_->mm_input_norm, err)) return false;
    if (gguf.has("v.token_embd.img_break")) {
        if (!gguf.read_tensor_f32("v.token_embd.img_break", impl_->img_break, err)) return false;
    }

    struct LoadJob {
        std::string name;
        int N;
        int K;
        NcMmprojPackedBf16* dst;
    };
    std::vector<LoadJob> jobs;
    jobs.push_back({"v.patch_embd.weight", H, 3 * ps * ps, &impl_->patch_embd});
    jobs.push_back({"mm.patch_merger.weight", H, sm * sm * H, &impl_->mm_patch_merger});
    jobs.push_back({"mm.1.weight", P, H, &impl_->mm1});
    jobs.push_back({"mm.2.weight", P, P, &impl_->mm2});

    impl_->blocks.resize((size_t)cfg.block_count);
    for (int i = 0; i < cfg.block_count; ++i) {
        const std::string p = "v.blk." + std::to_string(i);
        auto& b = impl_->blocks[(size_t)i];
        if (!gguf.read_tensor_f32(p + ".ln1.weight", b.ln1, err)) return false;
        if (!gguf.read_tensor_f32(p + ".ln2.weight", b.ln2, err)) return false;
        jobs.push_back({p + ".attn_q.weight", H, H, &b.wq});
        jobs.push_back({p + ".attn_k.weight", H, H, &b.wk});
        jobs.push_back({p + ".attn_v.weight", H, H, &b.wv});
        jobs.push_back({p + ".attn_out.weight", H, H, &b.wo});
        jobs.push_back({p + ".ffn_gate.weight", F, H, &b.gate});
        jobs.push_back({p + ".ffn_up.weight", F, H, &b.up});
        jobs.push_back({p + ".ffn_down.weight", H, F, &b.down});
    }

    // Read & pack weights in parallel (each job reads its own file slice safely via NcGgufDir::read_raw/read_tensor_f32)
    std::mutex err_mu;
    std::atomic<bool> failed{false};
    impl_->pool->run((int)jobs.size(), [&](int idx, int) {
        if (failed.load(std::memory_order_relaxed)) return;
        const auto& j = jobs[(size_t)idx];
        std::string lerr;
        const auto* ti = gguf.find(j.name);
        if (!ti) {
            std::lock_guard<std::mutex> lk(err_mu);
            if (err.empty()) err = "missing GGUF tensor: " + j.name;
            failed.store(true, std::memory_order_relaxed);
            return;
        }
        const size_t expected_elems = (size_t)j.N * (size_t)j.K;
        if (ti->qtype == NcQuantType::BF16) {
            std::vector<uint16_t> raw(expected_elems);
            if (!gguf.read_tensor(j.name, raw.data(), raw.size() * sizeof(uint16_t), lerr)) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (err.empty()) err = lerr;
                failed.store(true, std::memory_order_relaxed);
                return;
            }
            pack_bf16_to_bf16_panels(raw.data(), j.N, j.K, *j.dst);
        } else {
            std::vector<float> wf;
            if (!gguf.read_tensor_f32(j.name, wf, lerr)) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (err.empty()) err = lerr;
                failed.store(true, std::memory_order_relaxed);
                return;
            }
            if (wf.size() != expected_elems) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (err.empty()) err = "mmproj CPU tensor dim mismatch for " + j.name;
                failed.store(true, std::memory_order_relaxed);
                return;
            }
            pack_f32_to_bf16_panels(wf.data(), j.N, j.K, *j.dst);
        }
    });

    if (failed.load()) {
        unload();
        return false;
    }

    size_t bytes = impl_->patch_embd.bytes() + impl_->mm_patch_merger.bytes() +
                   impl_->mm1.bytes() + impl_->mm2.bytes() +
                   (impl_->pre_ln.size() + impl_->mm_input_norm.size() + impl_->img_break.size()) * sizeof(float);
    for (const auto& b : impl_->blocks) {
        bytes += b.wq.bytes() + b.wk.bytes() + b.wv.bytes() + b.wo.bytes() +
                 b.gate.bytes() + b.up.bytes() + b.down.bytes() +
                 (b.ln1.size() + b.ln2.size()) * sizeof(float);
    }
    impl_->weight_bytes = bytes;
    impl_->loaded = true;

    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[mmproj-cpu] Loaded Pixtral vision on CPU (%s, %d thr, %.2f GiB RAM, 0 VRAM) in %.0f ms\n",
                 isa_to_str(impl_->isa), impl_->pool->size(), (double)bytes / (1024.0 * 1024.0 * 1024.0), ms);
    return true;
}

bool NcMmprojCpuEngine::encode_rgb(const uint8_t* rgb, int src_w, int src_h,
                                   std::vector<uint16_t>& out_bf16, int& out_tokens, std::string& err,
                                   const std::function<bool()>& cancel_fn) const {
    if (!impl_ || !impl_->loaded) {
        err = "mmproj CPU encoder not loaded";
        return false;
    }
    if (!rgb || src_w <= 0 || src_h <= 0) {
        err = "invalid RGB image";
        return false;
    }
    if (cancel_fn && cancel_fn()) {
        err = "cancelled";
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const auto& cfg = impl_->cfg;
    VisionPool& pool = *impl_->pool;
    const NcMmprojCpuIsa isa = impl_->isa;

    const int ps = cfg.patch_size;
    const int sm = cfg.spatial_merge_size;
    const int unit = ps * sm;

    // Exact same bicubic resize + normalization as nc_mmproj.hpp GPU path, parallelized across rows
    const double ratio = std::max(1.0, (double)std::max(src_w, src_h) / (double)cfg.image_size);
    auto align_up = [&](int n) {
        int v = std::max(1, (int)std::nearbyint((double)n / ratio));
        return (v + unit - 1) / unit * unit;
    };
    const int dst_w = align_up(src_w);
    const int dst_h = align_up(src_h);
    struct Tap { int p[4]; float w[4]; };
    auto build_taps = [](int n, int m) {
        std::vector<Tap> t((size_t)m);
        constexpr float A = -0.75f;
        for (int i = 0; i < m; ++i) {
            const double z = (i + 0.5) * ((double)n / m) - 0.5;
            const int b0 = (int)std::floor(z);
            const float x = (float)(z - b0), y = 1.0f - x;
            for (int j = 0; j < 4; ++j) t[(size_t)i].p[j] = std::clamp(b0 + j - 1, 0, n - 1);
            float* w = t[(size_t)i].w;
            w[0] = A * x * y * y;
            w[1] = ((A + 2) * x - (A + 3)) * x * x + 1;
            w[2] = ((A + 2) * y - (A + 3)) * y * y + 1;
            w[3] = 1.0f - w[0] - w[1] - w[2];
        }
        return t;
    };
    const auto TX = build_taps(src_w, dst_w);
    const auto TY = build_taps(src_h, dst_h);

    std::vector<float> img((size_t)3 * dst_h * dst_w);
    pool.run(dst_h, [&](int y, int) {
        const Tap& ty = TY[(size_t)y];
        for (int x = 0; x < dst_w; ++x) {
            const Tap& tx = TX[(size_t)x];
            for (int c = 0; c < 3; ++c) {
                float v = 0.0f;
                for (int j = 0; j < 4; ++j) {
                    const uint8_t* row = rgb + (size_t)ty.p[j] * src_w * 3 + c;
                    const float wy = ty.w[j];
                    for (int i = 0; i < 4; ++i) {
                        v += (float)row[(size_t)tx.p[i] * 3] * (tx.w[i] * wy);
                    }
                }
                img[(size_t)c * dst_h * dst_w + (size_t)y * dst_w + x] =
                    (v / 255.0f - cfg.image_mean[c]) / cfg.image_std[c];
            }
        }
    });

    const int nh = dst_h / ps;
    const int nw = dst_w / ps;
    const int N = nh * nw;
    const int H = cfg.hidden_size;
    const int F = cfg.ffn_size;
    const int P = cfg.projection_dim;
    const int n_heads = cfg.head_count;
    const int hd = H / n_heads;
    const int patch_elems = 3 * ps * ps;

    std::vector<float> x_f32_pad;
    std::vector<uint16_t> x_bf16;

    // 1. Patch embedding conv2d via GEMM: patches [N, 3*ps*ps] @ patch_embd^T -> [N, H]
    std::vector<float> patches((size_t)N * patch_elems);
    pool.run(N, [&](int p, int) {
        const int py = p / nw, px = p % nw;
        float* dst = patches.data() + (size_t)p * patch_elems;
        for (int c = 0; c < 3; ++c) {
            for (int ky = 0; ky < ps; ++ky) {
                const float* im_row = img.data() + ((size_t)c * dst_h + py * ps + ky) * dst_w + px * ps;
                std::memcpy(dst + ((size_t)c * ps + ky) * ps, im_row, (size_t)ps * sizeof(float));
            }
        }
    });
    img.clear();
    img.shrink_to_fit();

    std::vector<float> x((size_t)N * H);
    std::vector<float> hnorm((size_t)N * H);
    cpu_linear(pool, isa, impl_->patch_embd, patches.data(), N, (size_t)patch_elems,
               x.data(), (size_t)H, x_f32_pad, x_bf16);
    patches.clear();
    patches.shrink_to_fit();
    rmsnorm_rows(pool, x.data(), impl_->pre_ln.data(), N, H, cfg.norm_eps, x.data());

    // 2. 2D RoPE cos/sin [N, hd]
    std::vector<float> rope_cos((size_t)N * hd), rope_sin((size_t)N * hd);
    build_2d_rope(nh, nw, hd, cfg.rope_freq_base, rope_cos.data(), rope_sin.data());

    // 3. 30 Pixtral ViT blocks
    std::vector<float> q((size_t)N * H), k((size_t)N * H), v((size_t)N * H), attn_out((size_t)N * H);
    std::vector<float> gate((size_t)N * F), up((size_t)N * F);
    constexpr int ATTN_GEMM_MIN_N = 256;

    double linear_ms = 0.0, attn_ms = 0.0;
    for (int bi = 0; bi < cfg.block_count; ++bi) {
        if (cancel_fn && cancel_fn()) {
            err = "cancelled";
            return false;
        }
        const auto& blk = impl_->blocks[(size_t)bi];
        rmsnorm_rows(pool, x.data(), blk.ln1.data(), N, H, cfg.norm_eps, hnorm.data());

        const auto tl0 = std::chrono::steady_clock::now();
        cpu_linear(pool, isa, blk.wq, hnorm.data(), N, (size_t)H, q.data(), (size_t)H, x_f32_pad, x_bf16);
        cpu_linear(pool, isa, blk.wk, hnorm.data(), N, (size_t)H, k.data(), (size_t)H, x_f32_pad, x_bf16);
        cpu_linear(pool, isa, blk.wv, hnorm.data(), N, (size_t)H, v.data(), (size_t)H, x_f32_pad, x_bf16);
        linear_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();

        apply_2d_rope_rows(pool, q.data(), N, n_heads, hd, rope_cos.data(), rope_sin.data());
        apply_2d_rope_rows(pool, k.data(), N, n_heads, hd, rope_cos.data(), rope_sin.data());

        const auto ta0 = std::chrono::steady_clock::now();
        if (N >= ATTN_GEMM_MIN_N) {
            attention_gemm(pool, isa, q.data(), k.data(), v.data(), N, n_heads, hd, attn_out.data());
        } else {
            attention_direct(pool, isa, q.data(), k.data(), v.data(), N, n_heads, hd, attn_out.data());
        }
        attn_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta0).count();

        const auto tl1 = std::chrono::steady_clock::now();
        cpu_linear(pool, isa, blk.wo, attn_out.data(), N, (size_t)H, q.data(), (size_t)H, x_f32_pad, x_bf16);
        linear_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl1).count();

        pool.run(N, [&](int r, int) {
            float* xd = x.data() + (size_t)r * H;
            const float* pr = q.data() + (size_t)r * H;
            for (int c = 0; c < H; ++c) xd[c] += pr[c];
        });

        rmsnorm_rows(pool, x.data(), blk.ln2.data(), N, H, cfg.norm_eps, hnorm.data());
        const auto tl2 = std::chrono::steady_clock::now();
        cpu_linear(pool, isa, blk.gate, hnorm.data(), N, (size_t)H, gate.data(), (size_t)F, x_f32_pad, x_bf16);
        cpu_linear(pool, isa, blk.up,   hnorm.data(), N, (size_t)H, up.data(),   (size_t)F, x_f32_pad, x_bf16);
        linear_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl2).count();

        pool.run(N, [&](int r, int) {
            float* g = gate.data() + (size_t)r * F;
            const float* u = up.data() + (size_t)r * F;
            for (int c = 0; c < F; ++c) {
                const float gv = g[c];
                g[c] = (gv / (1.0f + std::exp(-gv))) * u[c];
            }
        });

        const auto tl3 = std::chrono::steady_clock::now();
        cpu_linear(pool, isa, blk.down, gate.data(), N, (size_t)F, q.data(), (size_t)H, x_f32_pad, x_bf16);
        linear_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl3).count();

        pool.run(N, [&](int r, int) {
            float* xd = x.data() + (size_t)r * H;
            const float* ff = q.data() + (size_t)r * H;
            for (int c = 0; c < H; ++c) xd[c] += ff[c];
        });
    }

    if (cancel_fn && cancel_fn()) {
        err = "cancelled";
        return false;
    }

    // 4. Pre-projector RMSNorm + 2x2 spatial patch merger + MLP adapter (mm.1 -> GELU -> mm.2)
    rmsnorm_rows(pool, x.data(), impl_->mm_input_norm.data(), N, H, cfg.norm_eps, x.data());
    const int mh = nh / sm;
    const int mw = nw / sm;
    const int M = mh * mw;
    const int merge_in_dim = sm * sm * H;

    std::vector<float> cat((size_t)M * merge_in_dim);
    pool.run(M, [&](int idx, int) {
        const int my = idx / mw, mx = idx % mw;
        float* dst = cat.data() + (size_t)idx * merge_in_dim;
        for (int dy = 0; dy < sm; ++dy) {
            for (int dx = 0; dx < sm; ++dx) {
                const float* src = x.data() + (size_t)((my * sm + dy) * nw + (mx * sm + dx)) * H;
                for (int c = 0; c < H; ++c) {
                    dst[(size_t)(c * sm * sm + dy * sm + dx)] = src[c];
                }
            }
        }
    });

    std::vector<float> merged((size_t)M * H);
    cpu_linear(pool, isa, impl_->mm_patch_merger, cat.data(), M, (size_t)merge_in_dim,
               merged.data(), (size_t)H, x_f32_pad, x_bf16);

    std::vector<float> p1((size_t)M * P), p2((size_t)M * P);
    cpu_linear(pool, isa, impl_->mm1, merged.data(), M, (size_t)H, p1.data(), (size_t)P, x_f32_pad, x_bf16);
    pool.run(M, [&](int r, int) {
        float* row = p1.data() + (size_t)r * P;
        for (int c = 0; c < P; ++c) {
            const float v_i = row[c];
            row[c] = 0.5f * v_i * (1.0f + std::erff(v_i * 0.7071067811865475f));
        }
    });
    cpu_linear(pool, isa, impl_->mm2, p1.data(), M, (size_t)P, p2.data(), (size_t)P, x_f32_pad, x_bf16);

    // 5. Pack output BF16 embeddings with [IMG_BREAK] rows between grid rows
    const bool has_brk = !impl_->img_break.empty() && (int)impl_->img_break.size() == P;
    out_tokens = has_brk ? (mh * mw + std::max(0, mh - 1)) : M;
    out_bf16.resize((size_t)out_tokens * P);
    size_t wpos = 0;
    for (int my = 0; my < mh; ++my) {
        for (int mx = 0; mx < mw; ++mx) {
            const float* src = p2.data() + (size_t)(my * mw + mx) * P;
            for (int d = 0; d < P; ++d) out_bf16[wpos++] = f32_to_bf16_rn(src[d]);
        }
        if (has_brk && my + 1 < mh) {
            for (int d = 0; d < P; ++d) out_bf16[wpos++] = f32_to_bf16_rn(impl_->img_break[(size_t)d]);
        }
    }

    double sum2 = 0.0;
    int nans = 0;
    for (float v_i : p2) {
        if (!std::isfinite(v_i)) nans++;
        else sum2 += (double)v_i * v_i;
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[mmproj-cpu] %dx%d -> %dx%d patches -> %d vision tokens (rms=%.4f, nans=%d, %s, %.0f ms: lin=%.0f attn=%.0f)\n",
                 dst_w, dst_h, nw, nh, out_tokens, std::sqrt(sum2 / std::max<size_t>(1, p2.size())), nans,
                 isa_to_str(isa), ms, linear_ms, attn_ms);
    return true;
}

}  // namespace strata::nemochonk
