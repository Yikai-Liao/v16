#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "cpp/src/substrate/tile_kernels.cpp"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>

#include "substrate/hwy_stencils_gen.hpp"
#include "substrate/simd_witness.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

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
        hn::StoreU(hn::MulAdd(hn::LoadU(d, x + i), vs, vb), d, dst + i);
    }
    for (; i < n; ++i) dst[i] = std::fma(x[i], scale, bias);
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
        v0 = hn::MulAdd(hn::LoadU(d, a + i), hn::LoadU(d, b + i), v0);
        v1 = hn::MulAdd(hn::LoadU(d, a + i + L), hn::LoadU(d, b + i + L), v1);
        v2 = hn::MulAdd(hn::LoadU(d, a + i + L * 2), hn::LoadU(d, b + i + L * 2), v2);
        v3 = hn::MulAdd(hn::LoadU(d, a + i + L * 3), hn::LoadU(d, b + i + L * 3), v3);
    }
    v0 = hn::Add(hn::Add(v0, v1), hn::Add(v2, v3));
    for (; i + L <= n; i += L) v0 = hn::MulAdd(hn::LoadU(d, a + i), hn::LoadU(d, b + i), v0);
    double s = hn::ReduceSum(d, v0);
    for (; i < n; ++i) s = std::fma(a[i], b[i], s);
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
            w.needs_vzeroupper = true;
            w.wide_threshold = 0;
            w.primary_stencils = stencils::kTable_x86_64;
            w.large_buf_stencils = stencils::kTable_x86_64;
            w.primary_reduction_kernels = &kDyn;
            w.large_reduction_kernels = &kDyn;
            return w;
        }
        if (tid == HWY_AVX3) {
#if (HWY_TARGETS & HWY_AVX2) != 0
            // Skylake-X / Cascade Lake policy: avoid 512-bit ZMM downclock below 4096 elements.
            static const TileKernelTable kAvx2 = N_AVX2::make_table();
            w.tier = SimdTier::Avx2;
            w.lanes_f64 = 4;
            w.unroll_factor = 2;
            w.needs_vzeroupper = true;
            w.wide_threshold = 4096;
            w.primary_stencils = stencils::kTable_x86_64;
            w.large_buf_stencils = stencils::kTable_x86_64;
            w.primary_reduction_kernels = &kAvx2;
            w.large_reduction_kernels = &kDyn;
            return w;
#else
            w.tier = SimdTier::Avx512;
            w.lanes_f64 = 8;
            w.unroll_factor = 1;
            w.needs_vzeroupper = true;
            w.primary_stencils = stencils::kTable_x86_64;
            w.large_buf_stencils = stencils::kTable_x86_64;
            w.primary_reduction_kernels = &kDyn;
            w.large_reduction_kernels = &kDyn;
            return w;
#endif
        }
        if (tid == HWY_AVX2) {
            w.tier = SimdTier::Avx2;
            w.lanes_f64 = 4;
            w.unroll_factor = 2;
            w.needs_vzeroupper = true;
            w.wide_threshold = 0;
            w.primary_stencils = stencils::kTable_x86_64;
            w.large_buf_stencils = stencils::kTable_x86_64;
            w.primary_reduction_kernels = &kDyn;
            w.large_reduction_kernels = &kDyn;
            return w;
        }
        if (tid == HWY_SSE4 || hw_lanes >= 2) {
            w.tier = SimdTier::Sse4;
            w.lanes_f64 = (hw_lanes >= 2) ? hw_lanes : 2;
            w.unroll_factor = 1;
            w.needs_vzeroupper = false;
            w.primary_reduction_kernels = &kDyn;
            w.large_reduction_kernels = &kDyn;
            return w;
        }
        w.tier = SimdTier::Scalar;
        w.lanes_f64 = 1;
        w.unroll_factor = 1;
        w.primary_reduction_kernels = &kDyn;
        w.large_reduction_kernels = &kDyn;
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
        w.needs_vzeroupper = false;
        w.wide_threshold = 0;
        w.primary_stencils = (w.arch == TargetArch::ARM64 && w.tier != SimdTier::Scalar) ? stencils::kTable_arm64 : nullptr;
        w.large_buf_stencils = w.primary_stencils;
        w.primary_reduction_kernels = &kDyn;
        w.large_reduction_kernels = &kDyn;
        return w;
#endif
    }();
    return kWitness;
}

const HostSimdWitness& witness_for_arch(TargetArch arch) noexcept {
    const auto& hw = host_simd_witness();
    if (arch == hw.arch) return hw;
    if (arch == TargetArch::X86_64) {
        static const HostSimdWitness kCrossX64 = HostSimdWitness::for_testing(
            SimdTier::Avx2, TargetArch::X86_64, 4, 2, true, 0,
            stencils::kTable_x86_64, stencils::kTable_x86_64, hw.primary_reduction_kernels);
        return kCrossX64;
    }
    static const HostSimdWitness kCrossArm = HostSimdWitness::for_testing(
        SimdTier::Neon, TargetArch::ARM64, 2, 4, false, 0,
        stencils::kTable_arm64, stencils::kTable_arm64, hw.primary_reduction_kernels);
    return kCrossArm;
}

const TileKernelTable& tile_kernels() noexcept {
    return host_simd_witness().select_reduction_kernels();
}

} // namespace v16::substrate
#endif
