// SPDX-License-Identifier: MIT
// The int8 tensor-core dot products over shared-memory tiles.
// llama.cpp commit 3cf03257f219afbe7334045ff7c6a06ac68c627d (https://github.com/ggml-org/llama.cpp),
// ggml/src/ggml-cuda/mmq-vec-dot.cuh.  Copyright (c) 2023-2026 The ggml authors.  MIT licence: see THIRD_PARTY_LICENSES.
#pragma once

#include "vecdotq.cuh"
#include "mma.cuh"

using namespace ggml_cuda_mma;

#include "mmq.cuh"

#if defined(__HIPCC__) && (defined(BASALT_HIP_GFX11) || defined(BASALT_HIP_GFX12) || defined(BASALT_HIP_GFX103))
#define BASALT_MMQ_HIP_WMMA 1
#if defined(BASALT_HIP_GFX12)
#define BASALT_MMQ_HIP_GFX12 1
#endif

typedef int mmq_v2i32 __attribute__((ext_vector_type(2)));
typedef int mmq_v4i32 __attribute__((ext_vector_type(4)));
typedef int mmq_v8i32 __attribute__((ext_vector_type(8)));

template <ggml_type type, int J, bool fallback, mmq_q8_1_ds_layout ds_layout>
static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_q8_0_q8_1_wmma(
    const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {
    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback);
    constexpr int ntx           = rows_per_warp / 16;

    const int lane = threadIdx.x;
    const int l16  = lane & 15;
    const int lh   = lane >> 4;

    y += (threadIdx.y % ntx) * (16 * MMQ_TILE_Y_K);

    const int   * x_qs = (const int   *) x;
    const float * x_df = (const float *) x_qs + 2 * MMQ_TILE_NE_K;
    const int   * y_qs = (const int   *) y + 4;
    const float * y_df = (const float *) y;
    const half2 * y_ds = (const half2 *) y;

    const int i0 = (threadIdx.y / ntx) * rows_per_warp;

    // One group of 8 K ints a pass, as in the variants below: unrolled whole, the weights' scales and the products of
    // all four groups are live at once and spill to scratch memory.
#pragma unroll 1
    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
        const int k0 = k00 + k01;
        const int kb = k01 / QI8_1;
        float dA[ntx][8];
#if defined(BASALT_MMQ_HIP_GFX12)
        mmq_v2i32 va0[ntx], va1[ntx];
#else
        mmq_v4i32 va0[ntx], va1[ntx];
#endif
#pragma unroll
        for (int n = 0; n < ntx; ++n) {
            const int * xp = x_qs + (i0 + n * 16 + l16) * sram_stride + k0;
#if defined(BASALT_MMQ_HIP_GFX12)
            va0[n] = {xp[lh * 2 + 0], xp[lh * 2 + 1]};
            va1[n] = {xp[4 + lh * 2 + 0], xp[4 + lh * 2 + 1]};
#else
            va0[n] = {xp[0], xp[1], xp[2], xp[3]};
            va1[n] = {xp[4], xp[5], xp[6], xp[7]};
#endif
#pragma unroll
            for (int r = 0; r < 8; ++r) {
#if defined(BASALT_MMQ_HIP_GFX12)
                const int i = i0 + n * 16 + lh * 8 + r;
#else
                const int i = i0 + n * 16 + lh + 2 * r;
#endif
                dA[n][r] = x_df[i * sram_stride + k0 / QI8_0];
            }
        }

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += ntx * 16) {
            const int * yp = y_qs + (j0 + l16) * MMQ_TILE_Y_K + k01;
            const float dB = (ds_layout == MMQ_Q8_1_DS_LAYOUT_D4)
                ?             y_df[(j0 + l16) * MMQ_TILE_Y_K + kb]
                : __low2float(y_ds[(j0 + l16) * MMQ_TILE_Y_K + kb]);
#if defined(BASALT_MMQ_HIP_GFX12)
            const mmq_v2i32 vb0 = {yp[lh * 2 + 0], yp[lh * 2 + 1]};
            const mmq_v2i32 vb1 = {yp[4 + lh * 2 + 0], yp[4 + lh * 2 + 1]};
#else
            const mmq_v4i32 vb0 = {yp[0], yp[1], yp[2], yp[3]};
            const mmq_v4i32 vb1 = {yp[4], yp[5], yp[6], yp[7]};
#endif
#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                mmq_v8i32 ci = {0, 0, 0, 0, 0, 0, 0, 0};
#if defined(BASALT_MMQ_HIP_GFX12)
                ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, va0[n], true, vb0, ci, false);
                ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, va1[n], true, vb1, ci, false);
#else
                ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, va0[n], true, vb0, ci, false);
                ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, va1[n], true, vb1, ci, false);
#endif
                float * sp = sum + ((j0 / 16) + n) * 8;
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    sp[r] += (float) ci[r] * dA[n][r] * dB;
                }
            }
        }
    }
}

template <ggml_type type, int J, bool fallback>
static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_q8_1_q8_1_wmma(
    const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {
    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback);
    constexpr int ntx           = rows_per_warp / 16;

    const int lane = threadIdx.x;
    const int l16  = lane & 15;
    const int lh   = lane >> 4;

    y += (threadIdx.y % ntx) * (16 * MMQ_TILE_Y_K);

    const int   * x_qs = (const int   *) x;
    const half2 * x_dm = (const half2 *) x_qs + 2 * MMQ_TILE_NE_K;
    const int   * y_qs = (const int   *) y + 4;
    const half2 * y_dm = (const half2 *) y;

    const int i0 = (threadIdx.y / ntx) * rows_per_warp;

#pragma unroll 1
    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1) {
        const int k0 = k00 + k01;
        const int kb = k01 / QI8_1;
        half2 dmA[ntx][8];
#if defined(BASALT_MMQ_HIP_GFX12)
        mmq_v2i32 va0[ntx], va1[ntx];
#else
        mmq_v4i32 va0[ntx], va1[ntx];
#endif
#pragma unroll
        for (int n = 0; n < ntx; ++n) {
            const int * xp = x_qs + (i0 + n * 16 + l16) * sram_stride + k0;
#if defined(BASALT_MMQ_HIP_GFX12)
            va0[n] = {xp[lh * 2 + 0], xp[lh * 2 + 1]};
            va1[n] = {xp[4 + lh * 2 + 0], xp[4 + lh * 2 + 1]};
#else
            va0[n] = {xp[0], xp[1], xp[2], xp[3]};
            va1[n] = {xp[4], xp[5], xp[6], xp[7]};
#endif
#pragma unroll
            for (int r = 0; r < 8; ++r) {
#if defined(BASALT_MMQ_HIP_GFX12)
                const int i = i0 + n * 16 + lh * 8 + r;
#else
                const int i = i0 + n * 16 + lh + 2 * r;
#endif
                dmA[n][r] = x_dm[i * sram_stride + k0 / QI8_1];
            }
        }

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += ntx * 16) {
            const int * yp = y_qs + (j0 + l16) * MMQ_TILE_Y_K + k01;
            const float2 dsB = __half22float2(y_dm[(j0 + l16) * MMQ_TILE_Y_K + kb]);
#if defined(BASALT_MMQ_HIP_GFX12)
            const mmq_v2i32 vb0 = {yp[lh * 2 + 0], yp[lh * 2 + 1]};
            const mmq_v2i32 vb1 = {yp[4 + lh * 2 + 0], yp[4 + lh * 2 + 1]};
#else
            const mmq_v4i32 vb0 = {yp[0], yp[1], yp[2], yp[3]};
            const mmq_v4i32 vb1 = {yp[4], yp[5], yp[6], yp[7]};
#endif
#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                mmq_v8i32 ci = {0, 0, 0, 0, 0, 0, 0, 0};
#if defined(BASALT_MMQ_HIP_GFX12)
                ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, va0[n], true, vb0, ci, false);
                ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, va1[n], true, vb1, ci, false);
#else
                ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, va0[n], true, vb0, ci, false);
                ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, va1[n], true, vb1, ci, false);
#endif
                float * sp = sum + ((j0 / 16) + n) * 8;
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const float2 dm = __half22float2(dmA[n][r]);
                    sp[r] += dm.x * dsB.x * (float) ci[r];
                    sp[r] += dm.y * dsB.y;
                }
            }
        }
    }
}

template <ggml_type type, int J, bool fallback>
static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_q2_K_q8_1_wmma(
    const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {
    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback);
    constexpr int ntx           = rows_per_warp / 16;

    const int lane = threadIdx.x;
    const int l16  = lane & 15;
    const int lh   = lane >> 4;

    y += (threadIdx.y % ntx) * (16 * MMQ_TILE_Y_K);

    const int   * x_qs = (const int   *) x;
    const half2 * x_dm = (const half2 *) x_qs + 2 * MMQ_TILE_NE_K;
    const int   * y_qs = (const int   *) y + 4;
    const half2 * y_ds = (const half2 *) y;

    const int i0 = (threadIdx.y / ntx) * rows_per_warp;

#pragma unroll 1
    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1) {
        const int k0 = k00 + k01;
        half2 dm0A[ntx][8], dm1A[ntx][8];
#if defined(BASALT_MMQ_HIP_GFX12)
        mmq_v2i32 va0[ntx], va1[ntx];
#else
        mmq_v4i32 va0[ntx], va1[ntx];
#endif
#pragma unroll
        for (int n = 0; n < ntx; ++n) {
            const int * xp = x_qs + (i0 + n * 16 + l16) * sram_stride + k0;
#if defined(BASALT_MMQ_HIP_GFX12)
            va0[n] = {xp[lh * 2 + 0], xp[lh * 2 + 1]};
            va1[n] = {xp[4 + lh * 2 + 0], xp[4 + lh * 2 + 1]};
#else
            va0[n] = {xp[0], xp[1], xp[2], xp[3]};
            va1[n] = {xp[4], xp[5], xp[6], xp[7]};
#endif
#pragma unroll
            for (int r = 0; r < 8; ++r) {
#if defined(BASALT_MMQ_HIP_GFX12)
                const int i = i0 + n * 16 + lh * 8 + r;
#else
                const int i = i0 + n * 16 + lh + 2 * r;
#endif
                dm0A[n][r] = x_dm[i * sram_stride + (k0 + 0) / (QI8_1 / 2)];
                dm1A[n][r] = x_dm[i * sram_stride + (k0 + 4) / (QI8_1 / 2)];
            }
        }

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += ntx * 16) {
            const int * yp = y_qs + (j0 + l16) * MMQ_TILE_Y_K + k01;
            const half2 dB_h2 = y_ds[(j0 + l16) * MMQ_TILE_Y_K];
            const float dB = (k01 < MMQ_TILE_NE_K / 2) ? __low2float(dB_h2) : __high2float(dB_h2);
#if defined(BASALT_MMQ_HIP_GFX12)
            const mmq_v2i32 vb0 = {yp[lh * 2 + 0], yp[lh * 2 + 1]};
            const mmq_v2i32 vb1 = {yp[4 + lh * 2 + 0], yp[4 + lh * 2 + 1]};
#else
            const mmq_v4i32 vb0 = {yp[0], yp[1], yp[2], yp[3]};
            const mmq_v4i32 vb1 = {yp[4], yp[5], yp[6], yp[7]};
#endif
            mmq_v8i32 cm0 = {0, 0, 0, 0, 0, 0, 0, 0};
            mmq_v8i32 cm1 = {0, 0, 0, 0, 0, 0, 0, 0};
            float2 sB = make_float2(0.0f, 0.0f);
            if (k01 >= MMQ_TILE_NE_K * 3 / 4) {
#if defined(BASALT_MMQ_HIP_GFX12)
                const mmq_v2i32 va_ones = {0x01010101, 0x01010101};
                cm0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, va_ones, true, vb0, cm0, false);
                cm1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, va_ones, true, vb1, cm1, false);
#else
                const mmq_v4i32 va_ones = {0x01010101, 0x01010101, 0x01010101, 0x01010101};
                cm0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, va_ones, true, vb0, cm0, false);
                cm1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, va_ones, true, vb1, cm1, false);
#endif
            } else {
                sB = __half22float2(y_ds[(j0 + l16) * MMQ_TILE_Y_K + 1 + k01 / QI8_1]);
            }
#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                mmq_v8i32 ci0 = {0, 0, 0, 0, 0, 0, 0, 0};
                mmq_v8i32 ci1 = {0, 0, 0, 0, 0, 0, 0, 0};
#if defined(BASALT_MMQ_HIP_GFX12)
                ci0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, va0[n], true, vb0, ci0, false);
                ci1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, va1[n], true, vb1, ci1, false);
#else
                ci0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, va0[n], true, vb0, ci0, false);
                ci1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, va1[n], true, vb1, ci1, false);
#endif
                float * sp = sum + ((j0 / 16) + n) * 8;
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const float2 dm0 = __half22float2(dm0A[n][r]);
                    const float2 dm1 = __half22float2(dm1A[n][r]);
                    float tmp = (float) ci0[r] * dm0.x + (float) ci1[r] * dm1.x;
                    if (k01 >= MMQ_TILE_NE_K * 3 / 4) {
                        tmp -= (float) cm0[r] * dm0.y + (float) cm1[r] * dm1.y;
                        sp[r] += dB * tmp;
                    } else {
                        sp[r] += dB * tmp - (dm0.y * sB.x + dm1.y * sB.y);
                    }
                }
            }
        }
    }
}


template <ggml_type type, int J, bool fallback>
static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_wmma(
    const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {
    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback);
    constexpr int ntx           = rows_per_warp / 16;

    const int lane = threadIdx.x;
    const int l16  = lane & 15;
    const int lh   = lane >> 4;

    y += (threadIdx.y % ntx) * (16 * MMQ_TILE_Y_K);

    const int   * x_qs = (const int   *) x;
    const float * x_df = (const float *) x_qs + 2 * MMQ_TILE_NE_K;
    const int   * y_qs = (const int   *) y + 4;
    const float * y_df = (const float *) y;

    const int i0 = (threadIdx.y / ntx) * rows_per_warp;

#pragma unroll 1
    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QR3_K * VDR_Q3_K_Q8_1_MMQ) {
        const int k0 = k00 + k01;
        const int kb = k01 / QI8_1;
        float dA0[ntx][8], dA1[ntx][8];
#if defined(BASALT_MMQ_HIP_GFX12)
        mmq_v2i32 va0[ntx], va1[ntx];
#else
        mmq_v4i32 va0[ntx], va1[ntx];
#endif
#pragma unroll
        for (int n = 0; n < ntx; ++n) {
            const int * xp = x_qs + (i0 + n * 16 + l16) * sram_stride + k0;
#if defined(BASALT_MMQ_HIP_GFX12)
            va0[n] = {xp[lh * 2 + 0], xp[lh * 2 + 1]};
            va1[n] = {xp[4 + lh * 2 + 0], xp[4 + lh * 2 + 1]};
#else
            va0[n] = {xp[0], xp[1], xp[2], xp[3]};
            va1[n] = {xp[4], xp[5], xp[6], xp[7]};
#endif
#pragma unroll
            for (int r = 0; r < 8; ++r) {
#if defined(BASALT_MMQ_HIP_GFX12)
                const int i = i0 + n * 16 + lh * 8 + r;
#else
                const int i = i0 + n * 16 + lh + 2 * r;
#endif
                dA0[n][r] = x_df[i * sram_stride + (k0 + 0) / 4];
                dA1[n][r] = x_df[i * sram_stride + (k0 + 4) / 4];
            }
        }

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += ntx * 16) {
            const int * yp = y_qs + (j0 + l16) * MMQ_TILE_Y_K + k01;
            const float dB = y_df[(j0 + l16) * MMQ_TILE_Y_K + kb];
#if defined(BASALT_MMQ_HIP_GFX12)
            const mmq_v2i32 vb0 = {yp[lh * 2 + 0], yp[lh * 2 + 1]};
            const mmq_v2i32 vb1 = {yp[4 + lh * 2 + 0], yp[4 + lh * 2 + 1]};
#else
            const mmq_v4i32 vb0 = {yp[0], yp[1], yp[2], yp[3]};
            const mmq_v4i32 vb1 = {yp[4], yp[5], yp[6], yp[7]};
#endif
#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                mmq_v8i32 ci0 = {0, 0, 0, 0, 0, 0, 0, 0};
                mmq_v8i32 ci1 = {0, 0, 0, 0, 0, 0, 0, 0};
#if defined(BASALT_MMQ_HIP_GFX12)
                ci0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, va0[n], true, vb0, ci0, false);
                ci1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, va1[n], true, vb1, ci1, false);
#else
                ci0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, va0[n], true, vb0, ci0, false);
                ci1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, va1[n], true, vb1, ci1, false);
#endif
                float * sp = sum + ((j0 / 16) + n) * 8;
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    sp[r] += dB * ((float) ci0[r] * dA0[n][r] + (float) ci1[r] * dA1[n][r]);
                }
            }
        }
    }
}
#endif

template <ggml_type type, int J, bool fallback, mmq_q8_1_ds_layout ds_layout>
static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma(
    const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {
    typedef tile<16, 8, int> tile_A;
    typedef tile< 8, 8, int> tile_B;
    typedef tile<16, 8, int> tile_C;

    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback);
    constexpr int ntx           = rows_per_warp/tile_C::I; // Number of x minitiles per warp.

    y += (threadIdx.y % ntx) * (tile_C::J*MMQ_TILE_Y_K);

    const int   * x_qs = (const int   *) x;
    const float * x_df = (const float *) x_qs + 2*MMQ_TILE_NE_K;
    const int   * y_qs = (const int   *) y + 4;
    const float * y_df = (const float *) y;
    const half2 * y_ds = (const half2 *) y;

    tile_A A[ntx][MMQ_TILE_NE_K/QI8_0];
    float dA[ntx][tile_C::ne/2][MMQ_TILE_NE_K/QI8_0];

    const int i0 = (threadIdx.y/ntx)*rows_per_warp;

#pragma unroll
    for (int n = 0; n < ntx; ++n) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
            const int k0 = k00 + k01;

            load_ldmatrix(A[n][k01/QI8_0], x_qs + (i0 + n*tile_A::I)*sram_stride + k0, sram_stride);
        }

#pragma unroll
        for (int l = 0; l < tile_C::ne/2; ++l) {
            const int i = i0 + n*tile_A::I + tile_C::get_i(2*l);

#pragma unroll
            for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
                const int k0 = k00 + k01;

                dA[n][l][k01/QI8_0] = x_df[i*sram_stride + k0/QI8_0];
            }
        }
    }

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx*tile_C::J) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
            tile_B B;
            float dB[tile_C::ne/2];

            load_generic(B, y_qs + j0*MMQ_TILE_Y_K + k01, MMQ_TILE_Y_K); // faster than load_ldmatrix

#pragma unroll
            for (int l = 0; l < tile_C::ne/2; ++l) {
                const int j = j0 + tile_C::get_j(l);

                if (ds_layout == MMQ_Q8_1_DS_LAYOUT_D4) {
                    dB[l] =             y_df[j*MMQ_TILE_Y_K + k01/QI8_1];
                } else {
                    dB[l] = __low2float(y_ds[j*MMQ_TILE_Y_K + k01/QI8_1]);
                }
            }

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C;
                mma(C, A[n][k01/QI8_0], B);

#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] += C.x[l]*dA[n][l/2][k01/QI8_0]*dB[l%2];
                }
            }
        }
    }
}


// RDNA1 (gfx1010): ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma with the A minitiles loaded one at a time
// (n outer) instead of all upfront. The upfront form holds ntx * (MMQ_TILE_NE_K/QI8_0) tiles plus
// their scales in registers (256+ values at J=128) and spills to scratch on RDNA1; this form keeps
// one minitile live and re-reads the B fragments per minitile from LDS. Same mma fragments, same
// per-output accumulation order: bitwise identical results.
template <ggml_type type, int J, bool fallback, mmq_q8_1_ds_layout ds_layout>
static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma_rdna1(
    const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {
    typedef tile<16, 8, int> tile_A;
    typedef tile< 8, 8, int> tile_B;
    typedef tile<16, 8, int> tile_C;

    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback);
    constexpr int ntx           = rows_per_warp/tile_C::I; // Number of x minitiles per warp.

    y += (threadIdx.y % ntx) * (tile_C::J*MMQ_TILE_Y_K);

    const int   * x_qs = (const int   *) x;
    const float * x_df = (const float *) x_qs + 2*MMQ_TILE_NE_K;
    const int   * y_qs = (const int   *) y + 4;
    const float * y_df = (const float *) y;
    const half2 * y_ds = (const half2 *) y;

    const int i0 = (threadIdx.y/ntx)*rows_per_warp;

#pragma unroll 1
    for (int n = 0; n < ntx; ++n) {
        tile_A A[MMQ_TILE_NE_K/QI8_0];
        float dA[tile_C::ne/2][MMQ_TILE_NE_K/QI8_0];

#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
            const int k0 = k00 + k01;

            load_ldmatrix(A[k01/QI8_0], x_qs + (i0 + n*tile_A::I)*sram_stride + k0, sram_stride);
        }

#pragma unroll
        for (int l = 0; l < tile_C::ne/2; ++l) {
            const int i = i0 + n*tile_A::I + tile_C::get_i(2*l);

#pragma unroll
            for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
                const int k0 = k00 + k01;

                dA[l][k01/QI8_0] = x_df[i*sram_stride + k0/QI8_0];
            }
        }

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += ntx*tile_C::J) {
#pragma unroll
            for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
                tile_B B;
                float dB[tile_C::ne/2];

                load_generic(B, y_qs + j0*MMQ_TILE_Y_K + k01, MMQ_TILE_Y_K); // faster than load_ldmatrix

#pragma unroll
                for (int l = 0; l < tile_C::ne/2; ++l) {
                    const int j = j0 + tile_C::get_j(l);

                    if (ds_layout == MMQ_Q8_1_DS_LAYOUT_D4) {
                        dB[l] =             y_df[j*MMQ_TILE_Y_K + k01/QI8_1];
                    } else {
                        dB[l] = __low2float(y_ds[j*MMQ_TILE_Y_K + k01/QI8_1]);
                    }
                }

                tile_C C;
                mma(C, A[k01/QI8_0], B);

#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] += C.x[l]*dA[l/2][k01/QI8_0]*dB[l%2];
                }
            }
        }
    }
}

// RDNA1 direct formulation of ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma_rdna1: lane
// (g = lane>>2, t = lane&3) owns C entries (row g / g+8, col 2t / 2t+1) of each
// m16n8k32 tile and reads its A/B int32 packs straight from the staged tiles.
// Integer accumulation is exact in any order, and the per-chunk float scaling
// (sum += C*dA*dB, chunks ascending) matches the mma path bitwise -- verified
// against a copy of the fragment path (2048/2048 outputs). No ldmatrix loads,
// no fragment shuffles.
template <ggml_type type, int J, bool fallback, mmq_q8_1_ds_layout ds_layout>
static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma_direct_rdna1(
    const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {
    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback);
    constexpr int ntx           = rows_per_warp / 16;

    y += (threadIdx.y % ntx) * (8 * MMQ_TILE_Y_K);

    const int   * x_qs = (const int   *) x;
    const float * x_df = (const float *) x_qs + 2*MMQ_TILE_NE_K;
    const int   * y_qs = (const int   *) y + 4;
    const float * y_df = (const float *) y;
    const half2 * y_ds = (const half2 *) y;

    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int i0 = (threadIdx.y / ntx) * rows_per_warp;

#pragma unroll 1
    for (int n = 0; n < ntx; ++n) {
        const int R0 = i0 + n * 16 + g;
        const int R1 = R0 + 8;
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
            const int k0 = k00 + k01;
            uint32_t aw0[8], aw1[8];
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                aw0[w] = (uint32_t) x_qs[R0 * sram_stride + k0 + w];
                aw1[w] = (uint32_t) x_qs[R1 * sram_stride + k0 + w];
            }
            const float dA0 = x_df[R0 * sram_stride + k0 / QI8_0];
            const float dA1 = x_df[R1 * sram_stride + k0 / QI8_0];
#pragma unroll 1
            for (int j0 = 0; j0 < J; j0 += ntx * 8) {
                const int col0 = j0 + 2 * t, col1 = col0 + 1;
                int C0 = 0, C1 = 0, C2 = 0, C3 = 0;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    const int bw0 = y_qs[col0 * MMQ_TILE_Y_K + k01 + w];
                    const int bw1 = y_qs[col1 * MMQ_TILE_Y_K + k01 + w];
                    C0 = __dp4a((int) aw0[w], bw0, C0);
                    C1 = __dp4a((int) aw0[w], bw1, C1);
                    C2 = __dp4a((int) aw1[w], bw0, C2);
                    C3 = __dp4a((int) aw1[w], bw1, C3);
                }
                float dB0, dB1;
                if (ds_layout == MMQ_Q8_1_DS_LAYOUT_D4) {
                    dB0 = y_df[col0 * MMQ_TILE_Y_K + k01 / QI8_1];
                    dB1 = y_df[col1 * MMQ_TILE_Y_K + k01 / QI8_1];
                } else {
                    dB0 = __low2float(y_ds[col0 * MMQ_TILE_Y_K + k01 / QI8_1]);
                    dB1 = __low2float(y_ds[col1 * MMQ_TILE_Y_K + k01 / QI8_1]);
                }
                sum[(j0 / 8 + n) * 4 + 0] += C0 * dA0 * dB0;
                sum[(j0 / 8 + n) * 4 + 1] += C1 * dA0 * dB1;
                sum[(j0 / 8 + n) * 4 + 2] += C2 * dA1 * dB0;
                sum[(j0 / 8 + n) * 4 + 3] += C3 * dA1 * dB1;
            }
        }
    }
}

// Formats with a per-block scale and minimum (Q5_1, Q4_K, Q5_K) against DS4 activations: d_x*d_y*dot + m_x*s_y.
template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_q8_1_q8_1_mma(
        const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {
    typedef tile<16,  8, int> tile_A;
    typedef tile< 8,  8, int> tile_B;
    typedef tile<16,  8, int> tile_C;

    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback);
    constexpr int ntx           = rows_per_warp/tile_C::I; // Number of x minitiles per warp.

    y += (threadIdx.y % ntx) * (tile_C::J*MMQ_TILE_Y_K);

    const int   * x_qs = (const int   *) x;
    const half2 * x_dm = (const half2 *) x_qs + 2*MMQ_TILE_NE_K;
    const int   * y_qs = (const int   *) y + 4;
    const half2 * y_dm = (const half2 *) y;

    tile_A   A[ntx][MMQ_TILE_NE_K/QI8_1];
    float2 dmA[ntx][tile_C::ne/2][MMQ_TILE_NE_K/QI8_1];

    const int i0 = (threadIdx.y/ntx)*rows_per_warp;

#pragma unroll
    for (int n = 0; n < ntx; ++n) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1) {
            const int k0 = k00 + k01;

            load_ldmatrix(A[n][k01/QI8_1], x_qs + (i0 + n*tile_A::I)*sram_stride + k0, sram_stride);
        }

#pragma unroll
        for (int l = 0; l < tile_C::ne/2; ++l) {
            const int i = i0 + n*tile_A::I + tile_C::get_i(2*l);

#pragma unroll
            for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1) {
                const int k0 = k00 + k01;

                dmA[n][l][k01/QI8_1] = __half22float2(x_dm[i*sram_stride + k0/QI8_1]);
            }
        }
    }

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx*tile_C::J) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1) {
            tile_B   B;
            float2 dsB[tile_C::ne/2];

            load_generic(B, y_qs + j0*MMQ_TILE_Y_K + k01, MMQ_TILE_Y_K); // faster than load_ldmatrix

#pragma unroll
            for (int l = 0; l < tile_C::ne/2; ++l) {
                const int j = j0 + tile_C::get_j(l);

                dsB[l] = __half22float2(y_dm[j*MMQ_TILE_Y_K + k01/QI8_1]);
            }

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C;
                mma(C, A[n][k01/QI8_1], B);

#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] += dmA[n][l/2][k01/QI8_1].x*dsB[l%2].x*C.x[l];
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] += dmA[n][l/2][k01/QI8_1].y*dsB[l%2].y;
                }
            }
        }
    }
}

// Q2_K: a scale and a minimum per 16 values, against D2S6 activations
template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_q2_K_q8_1_mma(
        const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {

    typedef tile<16, 4, int> tile_A;
    typedef tile<16, 8, int> tile_A_8;
    typedef tile< 8, 4, int> tile_B;
    typedef tile<16, 8, int> tile_C;

    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback);
    constexpr int ntx           = rows_per_warp/tile_C::I; // Number of x minitiles per warp.

    y += (threadIdx.y % ntx) * (tile_C::J*MMQ_TILE_Y_K);

    const int   * x_qs = (const int   *) x;
    const half2 * x_dm = (const half2 *) x_qs + MMQ_TILE_NE_K*2;
    const int   * y_qs = (const int   *) y + 4;
    const half2 * y_ds = (const half2 *) y;

    const int i0 = (threadIdx.y / ntx) * (ntx*tile_A::I);

    tile_A  A[ntx][8];
    float  dA[ntx][tile_C::ne/2][8];
    float  mA[ntx][tile_C::ne/2][8];

#pragma unroll
    for (int n = 0; n < ntx; ++n) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1) {
            const int k0 = k00 + k01;

            load_ldmatrix(((tile_A_8 *) A[n])[k01/QI8_1], x_qs + (i0 + n*tile_A::I)*sram_stride + k0, sram_stride);
        }
    }

#pragma unroll
    for (int n = 0; n < ntx; ++n) {
#pragma unroll
        for (int l = 0; l < tile_C::ne/2; ++l) {
            const int i = i0 + n*tile_C::I + tile_C::get_i(2*l);

#pragma unroll
            for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1/2) {
                const int k0 = k00 + k01;

                const float2 dm = __half22float2(x_dm[i*sram_stride + k0/(QI8_1/2)]);

                dA[n][l][k01/(QI8_1/2)] = dm.x;
                mA[n][l][k01/(QI8_1/2)] = dm.y;
            }
        }
    }

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx*tile_C::J) {
        float2 dB[tile_C::ne/2];

#pragma unroll
        for (int l = 0; l < tile_C::ne/2; ++l) {
            const int j = j0 + tile_C::get_j(l);

            dB[l] = __half22float2(y_ds[j*MMQ_TILE_Y_K]);
        }

#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1) {
            tile_B B[2];

            // Here load_generic is faster than load_ldmatrix.
            load_generic(B[0], y_qs + j0*MMQ_TILE_Y_K + (k01 + 0),         MMQ_TILE_Y_K);
            load_generic(B[1], y_qs + j0*MMQ_TILE_Y_K + (k01 + tile_B::J), MMQ_TILE_Y_K);

            tile_C Cm[2];
            if (k01 >= MMQ_TILE_NE_K * 3/4) {
                tile_A A1;
                A1.x[0] = 0x01010101;
                A1.x[1] = 0x01010101;
                mma(Cm[0], A1, B[0]);
                mma(Cm[1], A1, B[1]);
            }

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C Cd[2];

                mma(Cd[0], A[n][k01/4 + 0], B[0]);
                mma(Cd[1], A[n][k01/4 + 1], B[1]);

#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    float tmp = Cd[0].x[l]*dA[n][l/2][k01/4 + 0] + Cd[1].x[l]*dA[n][l/2][k01/4 + 1];
                    if (k01 >= MMQ_TILE_NE_K * 3/4) {
                        tmp -= Cm[0].x[l]*mA[n][l/2][k01/4 + 0] + Cm[1].x[l]*mA[n][l/2][k01/4 + 1];
                    }
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] += tmp*(k01 < MMQ_TILE_NE_K/2 ? dB[l%2].x : dB[l%2].y);
                }
            }
        }

#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K * 3/4; k01 += QI8_1) {
            float2 sB[tile_C::ne/2];

#pragma unroll
            for (int l = 0; l < tile_C::ne/2; ++l) {
                const int j = j0 + tile_C::get_j(l);

                sB[l] = __half22float2(y_ds[j*MMQ_TILE_Y_K + (1 + k01/QI8_1)]);
            }

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] -= mA[n][l/2][k01/4 + 0]*sB[l%2].x;
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] -= mA[n][l/2][k01/4 + 1]*sB[l%2].y;
                }
            }
        }
    }
}

// Used for Q3_K, IQ2_S, and IQ2_XS:
template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_mma(
        const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {

    typedef tile<16, 4, int> tile_A;
    typedef tile<16, 8, int> tile_A_8;
    typedef tile< 8, 4, int> tile_B;
    typedef tile<16, 8, int> tile_C;

    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback);
    constexpr int ntx           = rows_per_warp/tile_C::I; // Number of x minitiles per warp.

    y += (threadIdx.y % ntx) * (tile_C::J*MMQ_TILE_Y_K);

    const int   * x_qs = (const int   *) x;
    const float * x_df = (const float *) x_qs + MMQ_TILE_NE_K*2;
    const int   * y_qs = (const int   *) y + 4;
    const float * y_df = (const float *) y;

    const int i0 = (threadIdx.y / ntx) * (ntx*tile_A::I);

#if defined(__HIPCC__)
#pragma unroll 1
    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QR3_K*VDR_Q3_K_Q8_1_MMQ) {
        tile_A A0[ntx], A1[ntx];
        float dA0[ntx][tile_C::ne/2], dA1[ntx][tile_C::ne/2];
        const int k0 = k00 + k01;
#pragma unroll
        for (int n = 0; n < ntx; ++n) {
            tile_A_8 a8;
            load_ldmatrix(a8, x_qs + (i0 + n*tile_A::I)*sram_stride + k0, sram_stride);
            A0[n].x[0] = a8.x[0]; A0[n].x[1] = a8.x[1];
            A1[n].x[0] = a8.x[2]; A1[n].x[1] = a8.x[3];
#pragma unroll
            for (int l = 0; l < tile_C::ne/2; ++l) {
                const int i = i0 + n*tile_C::I + tile_C::get_i(2*l);
                dA0[n][l] = x_df[i*sram_stride + (k0 + 0)/4];
                dA1[n][l] = x_df[i*sram_stride + (k0 + 4)/4];
            }
        }

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += ntx*tile_C::J) {
            tile_B B[2];
            float dB[tile_C::ne/2];

            load_generic(B[0], y_qs + j0*MMQ_TILE_Y_K + (k01 + 0),         MMQ_TILE_Y_K);
            load_generic(B[1], y_qs + j0*MMQ_TILE_Y_K + (k01 + tile_B::J), MMQ_TILE_Y_K);

#pragma unroll
            for (int l = 0; l < tile_C::ne/2; ++l) {
                const int j = j0 + tile_C::get_j(l);
                dB[l] = y_df[j*MMQ_TILE_Y_K + k01/QI8_1];
            }

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C[2];
                mma(C[0], A0[n], B[0]);
                mma(C[1], A1[n], B[1]);

#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] += dB[l%2]*(C[0].x[l]*dA0[n][l/2] + C[1].x[l]*dA1[n][l/2]);
                }
            }
        }
    }
#else
    tile_A  A[ntx][8];
    float  dA[ntx][tile_C::ne/2][8];

#pragma unroll
    for (int n = 0; n < ntx; ++n) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 8) {
            const int k0 = k00 + k01;

            load_ldmatrix(((tile_A_8 *) A[n])[k01/8], x_qs + (i0 + n*tile_A::I)*sram_stride + k0, sram_stride);
        }

#pragma unroll
        for (int l = 0; l < tile_C::ne/2; ++l) {
            const int i = i0 + n*tile_C::I + tile_C::get_i(2*l);

#pragma unroll
            for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 4) {
                const int k0 = k00 + k01;

                dA[n][l][k01/4] = x_df[i*sram_stride + k0/4];
            }
        }
    }

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx*tile_C::J) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QR3_K*VDR_Q3_K_Q8_1_MMQ) {
            tile_B B[2];
            float dB[tile_C::ne/2];

            // Here load_generic is faster than load_ldmatrix.
            load_generic(B[0], y_qs + j0*MMQ_TILE_Y_K + (k01 + 0),         MMQ_TILE_Y_K);
            load_generic(B[1], y_qs + j0*MMQ_TILE_Y_K + (k01 + tile_B::J), MMQ_TILE_Y_K);

#pragma unroll
            for (int l = 0; l < tile_C::ne/2; ++l) {
                const int j = j0 + tile_C::get_j(l);

                dB[l] = y_df[j*MMQ_TILE_Y_K + k01/QI8_1];
            }

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C[2];
                mma(C[0], A[n][k01/4 + 0], B[0]);
                mma(C[1], A[n][k01/4 + 1], B[1]);

#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] += dB[l%2]*(C[0].x[l]*dA[n][l/2][k01/4 + 0] + C[1].x[l]*dA[n][l/2][k01/4 + 1]);
                }
            }
        }
    }
#endif
}
