// engine/src/nemochonk/nc_mmproj_cpu.hpp - Native CPU Pixtral vision encoder (AVX-512 BF16 / AVX-512F / AVX2 / scalar)
// Zero GPU VRAM (permanent and temporary); weights stored in compact packed BF16 panels in host RAM.
#pragma once

#include "nc_gguf.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace strata::nemochonk {

struct NcMmprojConfig {
    std::string projector_type = "pixtral";
    int projection_dim = 3072;
    int image_size = 1540;
    int patch_size = 14;
    int hidden_size = 2048;
    int ffn_size = 6144;
    int block_count = 30;
    int head_count = 16;
    int spatial_merge_size = 2;
    float norm_eps = 1e-5f;
    float rope_freq_base = 10000.0f;
    bool use_silu = true;
    float image_mean[3] = {0.48145467f, 0.45782751f, 0.40821072f};
    float image_std[3]  = {0.26862955f, 0.26130259f, 0.27577710f};
};

enum class NcMmprojCpuIsa : int {
    SCALAR = 0,
    AVX2 = 1,
    AVX512F = 2,
    AVX512_BF16 = 3,
};

struct NcMmprojPackedBf16 {
    int N = 0;   // logical output rows
    int Np = 0;  // padded to multiple of 16
    int K = 0;   // logical input cols
    int Kp = 0;  // padded to multiple of 16 (even for VNNI-2 BF16 pairs)
    // Packed layout: [Np/16, Kp/2, 16, 2] of uint16_t (BF16).
    // For panel p, k-pair kp, lane j in 0..15:
    //   [0] = W[16*p + j, 2*kp + 0],  [1] = W[16*p + j, 2*kp + 1]
    std::vector<uint16_t> w;

    size_t bytes() const { return w.size() * sizeof(uint16_t); }
};

// Select CPU thread count for mmproj vision encoding:
// Priority: STRATA_MMPROJ_THREADS env > explicit --mmproj-threads > NCXV_THREADS (set by serve/server.py v0.2.45+
// at ~70% effective CPUs) > auto min(16, max(1, hw * 7 / 10)). Always clamped to [1, max(1, hw)].
inline int nc_mmproj_cpu_select_threads(int requested, const char* strata_env, const char* ncxv_env, int hw) {
    const int avail = std::max(1, hw);
    auto parse_pos = [](const char* s) -> int {
        if (!s || !*s) return 0;
        const int v = std::atoi(s);
        return v > 0 ? v : 0;
    };
    int nth = 0;
    if (const int v = parse_pos(strata_env); v > 0) {
        nth = v;
    } else if (requested > 0) {
        nth = requested;
    } else if (const int v = parse_pos(ncxv_env); v > 0) {
        nth = v;
    } else {
        nth = std::min(16, std::max(1, (avail * 7) / 10));
    }
    return std::max(1, std::min(nth, avail));
}

class NcMmprojCpuEngine {
public:
    NcMmprojCpuEngine();
    ~NcMmprojCpuEngine();
    NcMmprojCpuEngine(const NcMmprojCpuEngine&) = delete;
    NcMmprojCpuEngine& operator=(const NcMmprojCpuEngine&) = delete;

    // Preloads and packs all Pixtral vision weights from `gguf` into host RAM (0 GPU VRAM).
    bool load(const NcGgufDir& gguf, const NcMmprojConfig& cfg, int num_threads, std::string& err);
    void unload();

    bool is_loaded() const;
    NcMmprojCpuIsa isa() const;
    const char* isa_name() const;
    int num_threads() const;
    size_t ram_bytes() const;

    // Encode raw RGB [src_h, src_w, 3] entirely on CPU (bicubic resize -> patch_conv -> 30 ViT blocks -> merger -> adapter).
    bool encode_rgb(const uint8_t* rgb, int src_w, int src_h,
                    std::vector<uint16_t>& out_bf16, int& out_tokens, std::string& err,
                    const std::function<bool()>& cancel_fn = {}) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Runtime-dispatched SIMD microkernels (isolated in per-ISA TUs)
#if defined(NC_HAVE_AVX2_TU)
void nc_mmproj_gemm_tile_avx2(int mr, const float* X, size_t ldx,
                              const uint16_t* wp, int kp_pairs,
                              float* C, size_t ldc, bool acc);
void nc_mmproj_gemm_f32_tile_avx2(int mr, const float* X, size_t ldx,
                                  const float* wp, int kc,
                                  float* C, size_t ldc, bool acc);
float nc_mmproj_dot_f32_avx2(const float* a, const float* b, int n);
void  nc_mmproj_axpy_f32_avx2(float a, const float* x, float* y, int n);
#endif

#if defined(NC_HAVE_AVX512_TU)
void nc_mmproj_cvt_f32_to_bf16_avx512(const float* src, uint16_t* dst, int n);
void nc_mmproj_gemm_tile_avx512_bf16(int mr, int npan, const uint16_t* Xb, size_t ldx,
                                     const uint16_t* w0, const uint16_t* w1, int kp_pairs,
                                     float* C, size_t ldc, bool acc);
void nc_mmproj_gemm_tile_avx512_f32(int mr, int npan, const float* X, size_t ldx,
                                    const uint16_t* w0, const uint16_t* w1, int kp_pairs,
                                    float* C, size_t ldc, bool acc);
void nc_mmproj_gemm_f32_tile_avx512(int mr, int npan, const float* X, size_t ldx,
                                    const float* w0, const float* w1, int kc,
                                    float* C, size_t ldc, bool acc);
float nc_mmproj_dot_f32_avx512(const float* a, const float* b, int n);
void  nc_mmproj_axpy_f32_avx512(float a, const float* x, float* y, int n);
void  nc_mmproj_softmax_row_avx512(const float* s, float scale, int n, float* p_out);
#endif

}  // namespace strata::nemochonk
