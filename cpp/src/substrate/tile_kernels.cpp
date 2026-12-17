#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "cpp/src/substrate/tile_kernels.cpp"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>

#include "substrate/simd_witness.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize ("fp-contract=off")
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
    void* const* HWY_RESTRICT items, size_t type_off, uintptr_t expected_type,
    size_t val_off, double* HWY_RESTRICT dst, size_t n) noexcept {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const auto* p0 = static_cast<const char*>(items[i]);
        const auto* p1 = static_cast<const char*>(items[i + 1]);
        const auto* p2 = static_cast<const char*>(items[i + 2]);
        const auto* p3 = static_cast<const char*>(items[i + 3]);
        uintptr_t t0 = 0, t1 = 0, t2 = 0, t3 = 0;
        std::memcpy(&t0, p0 + type_off, sizeof(uintptr_t));
        std::memcpy(&t1, p1 + type_off, sizeof(uintptr_t));
        std::memcpy(&t2, p2 + type_off, sizeof(uintptr_t));
        std::memcpy(&t3, p3 + type_off, sizeof(uintptr_t));
        if (HWY_UNLIKELY(((t0 ^ expected_type) | (t1 ^ expected_type) |
                          (t2 ^ expected_type) | (t3 ^ expected_type)) != 0)) {
            return false;
        }
        std::memcpy(dst + i, p0 + val_off, sizeof(double));
        std::memcpy(dst + i + 1, p1 + val_off, sizeof(double));
        std::memcpy(dst + i + 2, p2 + val_off, sizeof(double));
        std::memcpy(dst + i + 3, p3 + val_off, sizeof(double));
    }
    for (; i < n; ++i) {
        const auto* p = static_cast<const char*>(items[i]);
        uintptr_t t = 0;
        std::memcpy(&t, p + type_off, sizeof(uintptr_t));
        if (HWY_UNLIKELY(t != expected_type)) return false;
        std::memcpy(dst + i, p + val_off, sizeof(double));
    }
    return true;
}

HWY_ATTR void scale_bias_f64_impl(double* HWY_RESTRICT dst, const double* x, double scale,
                                  double bias, size_t n) noexcept {
    const hn::ScalableTag<double> d;
    const size_t L = hn::Lanes(d);
    const auto vs = hn::Set(d, scale), vb = hn::Set(d, bias);
    size_t i = 0;
    for (; i + L <= n; i += L) {
        hn::StoreU(hn::Add(hn::Mul(hn::LoadU(d, x + i), vs), vb), d, dst + i);
    }
    for (; i < n; ++i) dst[i] = x[i] * scale + bias;
}
HWY_ATTR double sum_f64_impl(const double* HWY_RESTRICT a, size_t n) noexcept {
    const hn::ScalableTag<double> d; const size_t L = hn::Lanes(d), s4 = L * 4;
    auto v0 = hn::Zero(d), v1 = hn::Zero(d), v2 = hn::Zero(d), v3 = hn::Zero(d); size_t i = 0;
    for (; i + s4 <= n; i += s4) {
        v0 = hn::Add(v0, hn::LoadU(d, a + i)); v1 = hn::Add(v1, hn::LoadU(d, a + i + L));
        v2 = hn::Add(v2, hn::LoadU(d, a + i + L * 2)); v3 = hn::Add(v3, hn::LoadU(d, a + i + L * 3));
    }
    v0 = hn::Add(hn::Add(v0, v1), hn::Add(v2, v3));
    for (; i + L <= n; i += L) v0 = hn::Add(v0, hn::LoadU(d, a + i));
    double s = hn::ReduceSum(d, v0);
    for (; i < n; ++i) s += a[i];
    return s;
}
HWY_ATTR double dot_f64_impl(const double* HWY_RESTRICT a, const double* HWY_RESTRICT b, size_t n) noexcept {
#if defined(__APPLE__) && defined(__aarch64__)
    if (n >= 4096 && n <= 0x40000000u) {
        return cblas_ddot(static_cast<int>(n), a, 1, b, 1);
    }
#endif
    const hn::ScalableTag<double> d; const size_t L = hn::Lanes(d), s4 = L * 4;
    auto v0 = hn::Zero(d), v1 = hn::Zero(d), v2 = hn::Zero(d), v3 = hn::Zero(d); size_t i = 0;
    for (; i + s4 <= n; i += s4) {
        v0 = hn::Add(v0, hn::Mul(hn::LoadU(d, a + i), hn::LoadU(d, b + i)));
        v1 = hn::Add(v1, hn::Mul(hn::LoadU(d, a + i + L), hn::LoadU(d, b + i + L)));
        v2 = hn::Add(v2, hn::Mul(hn::LoadU(d, a + i + L * 2), hn::LoadU(d, b + i + L * 2)));
        v3 = hn::Add(v3, hn::Mul(hn::LoadU(d, a + i + L * 3), hn::LoadU(d, b + i + L * 3)));
    }
    v0 = hn::Add(hn::Add(v0, v1), hn::Add(v2, v3));
    for (; i + L <= n; i += L) v0 = hn::Add(v0, hn::Mul(hn::LoadU(d, a + i), hn::LoadU(d, b + i)));
    double s = hn::ReduceSum(d, v0);
    for (; i < n; ++i) s = s + a[i] * b[i];
    return s;
}

HWY_ATTR uint8_t query_lanes_f64() {
    const hn::ScalableTag<double> d;
    return static_cast<uint8_t>(hn::Lanes(d));
}

HWY_ATTR int64_t query_target_id() {
    return HWY_TARGET;
}

HWY_ATTR TileKernelTable make_table() {
    return TileKernelTable{
        hwy::TargetName(HWY_TARGET),
        &gather_typed_f64_impl,
        &scale_bias_f64_impl,
        &sum_f64_impl,
        &dot_f64_impl,
    };
}

} // namespace v16::substrate::HWY_NAMESPACE
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace v16::substrate {

HWY_EXPORT(make_table);
HWY_EXPORT(query_lanes_f64);
HWY_EXPORT(query_target_id);

const HostSimdWitness& host_simd_witness() noexcept {
    static const HostSimdWitness kWitness = []() noexcept {
        HostSimdWitness w;
        w.arch = host_arch();
        static const TileKernelTable kDyn = HWY_DYNAMIC_DISPATCH(make_table)();
        w.primary_reduction_kernels = &kDyn;
        w.large_reduction_kernels = &kDyn;
        const int64_t tid = HWY_DYNAMIC_DISPATCH(query_target_id)();
        const uint8_t hw_lanes = HWY_DYNAMIC_DISPATCH(query_lanes_f64)();

#if defined(__x86_64__) || defined(_M_X64)
        const bool is_avx3_fast =
#if defined(HWY_AVX3_DL)
            (tid == HWY_AVX3_DL) ||
#endif
#if defined(HWY_AVX3_ZEN4)
            (tid == HWY_AVX3_ZEN4) ||
#endif
#if defined(HWY_AVX3_SPR)
            (tid == HWY_AVX3_SPR) ||
#endif
            false;

        if (is_avx3_fast) {
            w.tier = SimdTier::Avx512;
            w.lanes_f64 = 8;
            w.unroll_factor = 1;
            return w;
        }
        if (tid == HWY_AVX3) {
#if (HWY_TARGETS & HWY_AVX2) != 0
            // Skylake-X / Cascade Lake policy: avoid 512-bit ZMM downclock below 4096 elements.
            static const TileKernelTable kAvx2 = N_AVX2::make_table();
            w.tier = SimdTier::Avx2;
            w.lanes_f64 = 4;
            w.unroll_factor = 2;
            w.wide_threshold = 4096;
            w.primary_reduction_kernels = &kAvx2;
            return w;
#else
            w.tier = SimdTier::Avx512;
            w.lanes_f64 = 8;
            w.unroll_factor = 1;
            return w;
#endif
        }
        if (tid == HWY_AVX2) {
            w.tier = SimdTier::Avx2;
            w.lanes_f64 = 4;
            w.unroll_factor = 2;
            return w;
        }
        if (tid == HWY_SSE4 || hw_lanes >= 2) {
            w.tier = SimdTier::Sse4;
            w.lanes_f64 = (hw_lanes >= 2) ? hw_lanes : 2;
            w.unroll_factor = 1;
            return w;
        }
        w.tier = SimdTier::Scalar;
        w.lanes_f64 = 1;
        w.unroll_factor = 1;
        return w;
#else
        const bool is_sve =
#if defined(HWY_SVE)
            (tid == HWY_SVE) ||
#endif
#if defined(HWY_SVE2)
            (tid == HWY_SVE2) ||
#endif
#if defined(HWY_SVE_256)
            (tid == HWY_SVE_256) ||
#endif
#if defined(HWY_SVE2_128)
            (tid == HWY_SVE2_128) ||
#endif
            false;
        if (is_sve) {
            w.tier = SimdTier::Sve;
            w.lanes_f64 = (hw_lanes >= 2) ? hw_lanes : 2;
            w.unroll_factor = (w.lanes_f64 == 2) ? 4 : ((w.lanes_f64 == 4) ? 2 : 1);
        }
#if defined(HWY_RVV)
        else if (tid == HWY_RVV) {
            w.tier = SimdTier::Rvv;
            w.lanes_f64 = (hw_lanes >= 2) ? hw_lanes : 2;
            w.unroll_factor = (w.lanes_f64 == 2) ? 2 : 1;
        }
#endif
        else {
            w.tier = (hw_lanes >= 2) ? SimdTier::Neon : SimdTier::Scalar;
            w.lanes_f64 = (hw_lanes >= 2) ? hw_lanes : 1;
#if defined(__APPLE__)
            w.unroll_factor = (w.lanes_f64 == 2) ? 4 : 1;
#else
            w.unroll_factor = (w.lanes_f64 == 2) ? 2 : 1;
#endif
        }
        return w;
#endif
    }();
    return kWitness;
}

const TileKernelTable& tile_kernels() noexcept {
    return host_simd_witness().select_reduction_kernels();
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
