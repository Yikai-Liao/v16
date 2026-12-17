// SPDX-License-Identifier: MIT
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "cpp/src/substrate/tile_kernels.cpp"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>

#include "substrate/tile_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

#if defined(__APPLE__)
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK 1
#endif
#include <Accelerate/Accelerate.h>
#endif

HWY_BEFORE_NAMESPACE();
namespace v16::substrate::HWY_NAMESPACE {
namespace hn = hwy::HWY_NAMESPACE;

HWY_ATTR bool gather_typed_f64_impl(
    void* const* HWY_RESTRICT items,
    size_t                    type_off,
    uintptr_t                 exp_type,
    size_t                    val_off,
    double* HWY_RESTRICT      dst,
    size_t                    n
) noexcept {
    for (size_t i = 0; i < n; ++i) {
        const auto* p = static_cast<const char*>(items[i]);
        uintptr_t   t = 0;
        std::memcpy(&t, p + type_off, sizeof(t));
        if (HWY_UNLIKELY(t != exp_type)) return false;
        std::memcpy(dst + i, p + val_off, sizeof(double));
    }
    return true;
}

HWY_ATTR void scale_bias_f64_impl(
    double* HWY_RESTRICT dst, const double* x, double sc, double bias, size_t n
) noexcept {
    const hn::ScalableTag<double> d;
    const size_t                  L  = hn::Lanes(d);
    const auto                    vs = hn::Set(d, sc);
    const auto                    vb = hn::Set(d, bias);
    size_t                        i  = 0;
    for (; i + L <= n; i += L)
        hn::StoreU(hn::Add(hn::Mul(hn::LoadU(d, x + i), vs), vb), d, dst + i);
    for (; i < n; ++i) dst[i] = x[i] * sc + bias;
}

HWY_ATTR double sum_f64_impl(const double* HWY_RESTRICT a, size_t n) noexcept {
    const hn::ScalableTag<double> d;
    const size_t                  L  = hn::Lanes(d);
    auto                          v0 = hn::Zero(d);
    auto                          v1 = hn::Zero(d);
    size_t                        i  = 0;
    for (; i + L * 2 <= n; i += L * 2) {
        v0 = hn::Add(v0, hn::LoadU(d, a + i));
        v1 = hn::Add(v1, hn::LoadU(d, a + i + L));
    }
    v0 = hn::Add(v0, v1);
    for (; i + L <= n; i += L) v0 = hn::Add(v0, hn::LoadU(d, a + i));
    double s = hn::ReduceSum(d, v0);
    for (; i < n; ++i) s += a[i];
    return s;
}

HWY_ATTR double dot_f64_impl(
    const double* HWY_RESTRICT a, const double* HWY_RESTRICT b, size_t n
) noexcept {
#if defined(__APPLE__) && defined(__aarch64__)
    if (n >= 4096 && n <= 0x40000000u) return cblas_ddot(int(n), a, 1, b, 1);
#endif
    const hn::ScalableTag<double> d;
    const size_t                  L  = hn::Lanes(d);
    auto                          v0 = hn::Zero(d);
    auto                          v1 = hn::Zero(d);
    size_t                        i  = 0;
    for (; i + L * 2 <= n; i += L * 2) {
        v0 = hn::Add(v0, hn::Mul(hn::LoadU(d, a + i), hn::LoadU(d, b + i)));
        v1 = hn::Add(v1, hn::Mul(hn::LoadU(d, a + i + L), hn::LoadU(d, b + i + L)));
    }
    v0 = hn::Add(v0, v1);
    for (; i + L <= n; i += L) v0 = hn::Add(v0, hn::Mul(hn::LoadU(d, a + i), hn::LoadU(d, b + i)));
    double s = hn::ReduceSum(d, v0);
    for (; i < n; ++i) s = s + a[i] * b[i];
    return s;
}

HWY_ATTR TileKernelTable make_table() {
    return {
        hwy::TargetName(HWY_TARGET),
        &gather_typed_f64_impl,
        &scale_bias_f64_impl,
        &sum_f64_impl,
        &dot_f64_impl
    };
}

}   // namespace v16::substrate::HWY_NAMESPACE
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace v16::substrate {

HWY_EXPORT(make_table);
const TileKernelTable& tile_kernels() noexcept {
    static const TileKernelTable table = HWY_DYNAMIC_DISPATCH(make_table)();
    return table;
}

strip_mode classify_stream_views(std::span<stream_view> views) noexcept {
    if (views.empty()) return V16_STRIP_MODE_NONE;
    constexpr uint8_t CLR = uint8_t(
        V16_STREAM_CONTIGUOUS | V16_STREAM_EXACT_INPLACE_ALIAS | V16_STREAM_STRIDED_GATHER_SAFE
        | V16_STREAM_SHIFTED_HAZARD_OVERLAP
    );
    for (auto& v : views) v.stream_flags = uint8_t(v.stream_flags & ~CLR);
    auto fail = [&](size_t idx) noexcept -> strip_mode {
        views[idx].stream_flags
            = uint8_t(views[idx].stream_flags | V16_STREAM_SHIFTED_HAZARD_OVERLAP);
        return V16_STRIP_MODE_HAZARD_SCALAR;
    };
    if (views.size() > V16_MAX_STREAMS) return fail(0);

    struct extent {
        const uint8_t* base     = nullptr;
        uintptr_t      lo       = 0;
        uintptr_t      hi       = 0;
        bool           writable = false;
        bool           gather   = false;
    } ext[V16_MAX_STREAMS]{};

    const size_t n           = views[0].elem_count;
    bool         has_gather  = false;
    bool         has_inplace = false;
    for (size_t i = 0; i < views.size(); ++i) {
        auto&      v  = views[i];
        const bool ro = (v.stream_flags & V16_STREAM_READONLY) != 0u;
        const bool wr = v.rw_base != nullptr;
        if (v.elem_count != n || v.elem_size == 0u || v.elem_size > 8u
            || (v.elem_size & (v.elem_size - 1u)) != 0u || (wr && ro)
            || (wr && v.ro_base && v.ro_base != v.rw_base)) {
            return fail(i);
        }
        if (!wr) v.stream_flags = uint8_t(v.stream_flags | V16_STREAM_READONLY);
        const uint8_t* base = wr ? v.rw_base : v.ro_base;
        const auto     b    = reinterpret_cast<uintptr_t>(base);
        const auto     es   = static_cast<ptrdiff_t>(v.elem_size);
        if ((n > 0u && !base) || (b & (v.elem_size - 1u)) != 0u) return fail(i);
        if (wr) {
            if (v.stride != es) return fail(i);
            v.stream_flags = uint8_t(v.stream_flags | V16_STREAM_CONTIGUOUS);
        } else if (v.stride < 0) {
            return fail(i);
        } else if (v.stride == es) {
            v.stream_flags = uint8_t(v.stream_flags | V16_STREAM_CONTIGUOUS);
        } else if (v.stride != 0) {
            if (v.stride < es || (v.stride % es) != 0 || v.elem_size < 4u) return fail(i);
            const uint64_t step  = uint64_t(v.stride) / v.elem_size;
            const uint64_t max_i = v.elem_size == 8u ? uint64_t(INT64_MAX) : uint64_t(INT32_MAX);
            if (n > 1u && uint64_t(n - 1u) > max_i / step) return fail(i);
            ext[i].gather = has_gather = true;
        }
        ext[i].base     = base;
        ext[i].writable = wr;
        if (n > 0u) {
            const auto es_u = uintptr_t(v.elem_size);
            const auto st_u = uint64_t(v.stride);
            if (b > UINTPTR_MAX - es_u
                || (st_u && uint64_t(n - 1u) > uint64_t(UINTPTR_MAX - es_u - b) / st_u)) {
                return fail(i);
            }
            ext[i].lo = b;
            ext[i].hi = b + uintptr_t(uint64_t(n - 1u) * st_u) + (es_u - 1u);
        }
    }
    for (size_t w = 0; n > 0u && w < views.size(); ++w) {
        if (!ext[w].writable) continue;
        for (size_t j = 0; j < views.size(); ++j) {
            if (j == w || ext[w].lo > ext[j].hi || ext[j].lo > ext[w].hi) continue;
            const auto es_w = ptrdiff_t(views[w].elem_size);
            if (ext[j].writable || ext[w].base != ext[j].base
                || views[w].elem_size != views[j].elem_size || views[w].stride != es_w
                || views[j].stride != es_w) {
                views[w].stream_flags |= V16_STREAM_SHIFTED_HAZARD_OVERLAP;
                views[j].stream_flags |= V16_STREAM_SHIFTED_HAZARD_OVERLAP;
                return V16_STRIP_MODE_HAZARD_SCALAR;
            }
            views[w].stream_flags |= V16_STREAM_EXACT_INPLACE_ALIAS;
            views[j].stream_flags |= V16_STREAM_EXACT_INPLACE_ALIAS;
            has_inplace = true;
        }
    }
    for (size_t i = 0; i < views.size(); ++i) {
        if (ext[i].gather) views[i].stream_flags |= V16_STREAM_STRIDED_GATHER_SAFE;
    }
    return has_gather ? V16_STRIP_MODE_STRIDED_GATHER :
                        (has_inplace ? V16_STRIP_MODE_INPLACE_SIMD : V16_STRIP_MODE_FULL_SIMD);
}

}   // namespace v16::substrate
#endif
