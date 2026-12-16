// SPDX-License-Identifier: MIT
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "cpp/src/substrate/tile_kernels.cpp"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>

#include "substrate/tile_kernels.hpp"

#include <cmath>
#include <cstdint>

HWY_BEFORE_NAMESPACE();
namespace v16::substrate::HWY_NAMESPACE {
namespace hn = hwy::HWY_NAMESPACE;

/// Vectorized scale-and-bias kernel keeping multi-target Google Highway active in substrate.
HWY_ATTR void scale_bias_f64_impl(double* HWY_RESTRICT dst, const double* x, double scale,
                                  double bias, size_t n) noexcept {
    const hn::ScalableTag<double> d;
    const size_t lanes = hn::Lanes(d);
    const auto vs = hn::Set(d, scale);
    const auto vb = hn::Set(d, bias);
    size_t i = 0;
    for (; i + lanes <= n; i += lanes) {
        hn::StoreU(hn::MulAdd(hn::LoadU(d, x + i), vs, vb), d, dst + i);
    }
    for (; i < n; ++i) dst[i] = std::fma(x[i], scale, bias);
}

/// Build the Highway dispatch table for the active ISA target.
HWY_ATTR TileKernelTable make_table() {
    return TileKernelTable{hwy::TargetName(HWY_TARGET), &scale_bias_f64_impl};
}

} // namespace v16::substrate::HWY_NAMESPACE
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace v16::substrate {

HWY_EXPORT(make_table);

const TileKernelTable& tile_kernels() noexcept {
    static const TileKernelTable TABLE = HWY_DYNAMIC_DISPATCH(make_table)();
    return TABLE;
}

strip_mode classify_stream_views(std::span<stream_view> views) noexcept {
    if (views.empty()) return V16_STRIP_MODE_NONE;

    constexpr uint8_t CLEAR_ROUTE_FLAGS = static_cast<uint8_t>(
        V16_STREAM_CONTIGUOUS | V16_STREAM_EXACT_INPLACE_ALIAS |
        V16_STREAM_STRIDED_GATHER_SAFE | V16_STREAM_SHIFTED_HAZARD_OVERLAP);
    for (auto& v : views) {
        v.stream_flags = static_cast<uint8_t>(v.stream_flags & ~CLEAR_ROUTE_FLAGS);
    }
    auto fail_view = [&](size_t idx) noexcept -> strip_mode {
        views[idx].stream_flags =
            static_cast<uint8_t>(views[idx].stream_flags | V16_STREAM_SHIFTED_HAZARD_OVERLAP);
        return V16_STRIP_MODE_HAZARD_SCALAR;
    };

    if (views.size() > V16_MAX_STREAMS) return fail_view(0);

    struct StreamExtent {
        const uint8_t* base = nullptr;
        uintptr_t lo = 0;
        uintptr_t hi_incl = 0;
        bool writable = false;
        bool strided_read = false;
    };
    StreamExtent ext[V16_MAX_STREAMS]{};

    const size_t n = views[0].elem_count;
    bool has_strided_gather = false;
    bool has_inplace_alias = false;

    for (size_t i = 0; i < views.size(); ++i) {
        auto& v = views[i];
        if (v.elem_count != n) return fail_view(i);
        if (v.elem_size == 0u || v.elem_size > 8u || (v.elem_size & (v.elem_size - 1u)) != 0u) {
            return fail_view(i);
        }

        const bool marked_ro = (v.stream_flags & V16_STREAM_READONLY) != 0u;
        if (v.rw_base != nullptr && marked_ro) return fail_view(i);
        if (v.rw_base != nullptr && v.ro_base != nullptr && v.ro_base != v.rw_base) {
            return fail_view(i);
        }

        const bool writable = (v.rw_base != nullptr);
        if (!writable) {
            v.stream_flags = static_cast<uint8_t>(v.stream_flags | V16_STREAM_READONLY);
        }
        const uint8_t* base = writable ? v.rw_base : v.ro_base;
        if (n > 0u && base == nullptr) return fail_view(i);
        const auto b = reinterpret_cast<uintptr_t>(base);
        if ((b & (v.elem_size - 1u)) != 0u) return fail_view(i);

        const auto es_ptrdiff = static_cast<ptrdiff_t>(v.elem_size);
        if (writable) {
            if (v.stride != es_ptrdiff) return fail_view(i);
            v.stream_flags = static_cast<uint8_t>(v.stream_flags | V16_STREAM_CONTIGUOUS);
        } else {
            if (v.stride < 0) return fail_view(i);
            if (v.stride == es_ptrdiff) {
                v.stream_flags = static_cast<uint8_t>(v.stream_flags | V16_STREAM_CONTIGUOUS);
            } else if (v.stride != 0) {
                if (v.stride < es_ptrdiff || (v.stride % es_ptrdiff) != 0 || v.elem_size < 4u) {
                    return fail_view(i);
                }
                const auto step_elems =
                    static_cast<uint64_t>(v.stride) / static_cast<uint64_t>(v.elem_size);
                const uint64_t max_gather_idx =
                    (v.elem_size == 8u) ? static_cast<uint64_t>(INT64_MAX)
                                        : static_cast<uint64_t>(INT32_MAX);
                if (n > 1u && static_cast<uint64_t>(n - 1u) > max_gather_idx / step_elems) {
                    return fail_view(i);
                }
                ext[i].strided_read = true;
                has_strided_gather = true;
            }
        }

        ext[i].base = base;
        ext[i].writable = writable;
        if (n > 0u) {
            const auto es = static_cast<uintptr_t>(v.elem_size);
            if (b > UINTPTR_MAX - es) return fail_view(i);
            const auto st_u = static_cast<uint64_t>(v.stride);
            const auto last_steps = static_cast<uint64_t>(n - 1u);
            if (st_u > 0u && last_steps > static_cast<uint64_t>(UINTPTR_MAX - es - b) / st_u) {
                return fail_view(i);
            }
            ext[i].lo = b;
            ext[i].hi_incl = b + static_cast<uintptr_t>(last_steps * st_u) + (es - 1u);
        }
    }

    if (n > 0u) {
        for (size_t w = 0; w < views.size(); ++w) {
            if (!ext[w].writable) continue;
            for (size_t j = 0; j < views.size(); ++j) {
                if (j == w) continue;
                const bool overlaps = (ext[w].lo <= ext[j].hi_incl) && (ext[j].lo <= ext[w].hi_incl);
                if (!overlaps) continue;

                const auto es_w = static_cast<ptrdiff_t>(views[w].elem_size);
                const bool exact_inplace =
                    !ext[j].writable && ext[w].base == ext[j].base &&
                    views[w].elem_size == views[j].elem_size && views[w].stride == es_w &&
                    views[j].stride == es_w;
                if (!exact_inplace) {
                    views[w].stream_flags = static_cast<uint8_t>(
                        views[w].stream_flags | V16_STREAM_SHIFTED_HAZARD_OVERLAP);
                    views[j].stream_flags = static_cast<uint8_t>(
                        views[j].stream_flags | V16_STREAM_SHIFTED_HAZARD_OVERLAP);
                    return V16_STRIP_MODE_HAZARD_SCALAR;
                }
                views[w].stream_flags =
                    static_cast<uint8_t>(views[w].stream_flags | V16_STREAM_EXACT_INPLACE_ALIAS);
                views[j].stream_flags =
                    static_cast<uint8_t>(views[j].stream_flags | V16_STREAM_EXACT_INPLACE_ALIAS);
                has_inplace_alias = true;
            }
        }
    }

    for (size_t i = 0; i < views.size(); ++i) {
        if (ext[i].strided_read) {
            views[i].stream_flags =
                static_cast<uint8_t>(views[i].stream_flags | V16_STREAM_STRIDED_GATHER_SAFE);
        }
    }

    if (has_strided_gather) return V16_STRIP_MODE_STRIDED_GATHER;
    if (has_inplace_alias) return V16_STRIP_MODE_INPLACE_SIMD;
    return V16_STRIP_MODE_FULL_SIMD;
}

} // namespace v16::substrate
#endif
