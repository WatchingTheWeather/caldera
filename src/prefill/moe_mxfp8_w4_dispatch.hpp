#pragma once

#include "basalt/prefill/moe_mxfp8.hpp"

#include <cmath>
#include <limits>
#include <string_view>

namespace basalt::prefill::mxfp8::detail {

constexpr int kW4WmmaRows = 16;
constexpr int kW4WmmaCols = 32;
constexpr int kW4WmmaTiles = kBlockTokensW4 / kW4WmmaRows;
static_assert(kBlockTokensW4 % kW4WmmaRows == 0);

constexpr int kGfx12Rows = 32;
constexpr int kGfx12Cols = 128;
constexpr int kGfx12Depth = 64;
static_assert(kBlockTokensW4 % kGfx12Rows == 0 && kBlockTokens % kGfx12Rows == 0);

/// A kernel's launch granularity: output rows and columns of one tile, and the values of K in one step.
struct WmmaTile {
    int rows, cols, depth;
};
constexpr WmmaTile kW4Gfx1101{kW4WmmaRows, kW4WmmaCols, 32};
constexpr WmmaTile kW4Gfx12{kGfx12Rows, kGfx12Cols, kGfx12Depth};
constexpr WmmaTile kW4FastGfx1030{16, 64, 32};   // tiled scalar W4A8 kernel: 16-row x 64-col tiles, K step one MX group
constexpr WmmaTile kW4BigGfx1030{32, 128, 32};   // big-tile form: 32-row x 128-col tiles, 4x4 register blocking
constexpr WmmaTile kRelu2Mx8Gfx12{kGfx12Rows, kGfx12Cols, 128};   // K in whole block_mxfp8 blocks

inline bool is_gfx1101_arch(std::string_view arch) {
    return arch == "gfx1101" || arch.starts_with("gfx1101:");
}
inline bool is_gfx120x_arch(std::string_view arch) {
    const std::string_view id = arch.substr(0, arch.find(':'));
    return id == "gfx1200" || id == "gfx1201";
}
inline bool is_gfx103x_arch(std::string_view arch) {
    const std::string_view id = arch.substr(0, arch.find(':'));
    return id == "gfx1010" || id == "gfx1030" || id == "gfx1031" || id == "gfx1032" || id == "gfx1033" || id == "gfx1034" ||
           id == "gfx1035" || id == "gfx1036";  // gfx1010 (RDNA1) shares the gfx103x scalar-emulator paths
}

// The kernels use whole output tiles and whole K steps. These are host-visible checks only: as in the scalar path,
// the caller supplies valid device-side bounds, gather and scatter.
inline bool wmma_eligible(const Product& p, const WmmaTile& t) {
    constexpr int64_t kMaxGridDim = 65535;
    constexpr int64_t kMaxRows = std::numeric_limits<int32_t>::max();
    const int tiles = (p.w_mxfp4 ? kBlockTokensW4 : kBlockTokens) / t.rows;
    if (p.swiglu || p.dst_f16 || p.w_off != 0 ||
        p.w_rows <= 0 || p.w_rows % t.cols != 0 || p.w_rows / t.cols > kMaxGridDim ||
        p.w_cols <= 0 || p.w_cols % t.depth != 0 || p.w_cols > kMaxRows ||
        p.n <= 0 || p.n > 1024 || p.blocks <= 0 || p.blocks > kMaxGridDim / tiles ||
        !p.act || p.act_rows <= 0 || p.act_rows > kMaxRows || !p.bounds || !p.blk_off)
        return false;
    const size_t row_bytes = p.w_mxfp4 ? (size_t)(p.w_cols / 32) * 17 : (size_t)(p.w_cols / 128) * 132;
    if (!p.blobs && (!p.base || (p.n > 1 && p.stride < (size_t)p.w_rows * row_bytes))) return false;
    if (p.relu2_act)
        return p.relu2_rows > 0 && p.relu2_rows <= kMaxRows && p.relu2_cap > 0.0f && std::isfinite(p.relu2_cap);
    return p.dst && p.ld_dst >= p.w_rows && p.ld_dst <= kMaxRows;
}
inline bool w4_wmma_eligible(const Product& p, const WmmaTile& t) {
    if (p.w_by_cols && (p.relu2_act || t.cols != kGfx12Cols)) return false;
    return p.prefer_w4_wmma && p.w_mxfp4 && wmma_eligible(p, t);
}
inline bool w4_fast_eligible(const Product& p) {
    return !p.w_by_cols && p.w_mxfp4 && wmma_eligible(p, kW4FastGfx1030);
}
inline bool mx8_fast_eligible(const Product& p) {
    // The tiled kernel's MXFP8 form: ReLU2 dense/shared products (the plain products have the WMMA kernel).
    return !p.w_by_cols && !p.w_mxfp4 && p.relu2_act && p.w_cols % 128 == 0 && wmma_eligible(p, kW4FastGfx1030);
}
inline bool w4_big_eligible(const Product& p) {
    return !p.w_by_cols && p.w_mxfp4 && wmma_eligible(p, kW4BigGfx1030);
}
inline bool mx8_big_eligible(const Product& p) {
    return !p.w_by_cols && !p.w_mxfp4 && p.relu2_act && p.w_cols % 128 == 0 && wmma_eligible(p, kW4BigGfx1030);
}
/// Rows per expert (estimate): the big tile pays off once experts carry enough rows to fill it.
inline bool w4_big_worth(const Product& p) {
    const int64_t pairs = p.relu2_act ? p.relu2_rows : p.act_rows;
    return p.n > 0 && pairs >= 24 * (int64_t) p.n;
}
inline bool relu2_mx8_wmma_eligible(const Product& p) {
    return p.relu2_act && !p.w_mxfp4 && wmma_eligible(p, kRelu2Mx8Gfx12);
}

/// Shared by the product dispatcher and the direct parity test. True only when they dispatch a WMMA kernel.
bool try_run_w4_wmma(const Product& p, void* stream);
/// The tiled scalar W4A8 kernel for RDNA2 (gfx103x), which has no WMMA.
bool try_run_w4_fast(const Product& p, void* stream);
/// The same tiled kernel's MXFP8 form for ReLU2 dense products on RDNA2.
bool try_run_mx8_fast(const Product& p, void* stream);
bool try_run_relu2_mx8_wmma(const Product& p, void* stream);
/// The scalar kernel, on every target: the dispatcher's fallback and the parity test's control.
void run_scalar(const Product& p, void* stream);

}  // namespace basalt::prefill::mxfp8::detail
