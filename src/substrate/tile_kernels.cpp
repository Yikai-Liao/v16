#ifndef HWY_DISABLED_TARGETS
#define HWY_DISABLED_TARGETS ((1LL << 4) | (1LL << 6) | (1LL << 7) | (1LL << 12))
#endif

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "src/substrate/tile_kernels.cpp"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>

#include "substrate/hwy_stencils_gen.hpp"
#include "substrate/simd_witness.hpp"
#include <cmath>
#include <cstring>
#if defined(__APPLE__)
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK 1
#endif
#include <Accelerate/Accelerate.h>
#endif

HWY_BEFORE_NAMESPACE();
namespace fulmen::substrate::HWY_NAMESPACE {
namespace hn = hwy::HWY_NAMESPACE;

HWY_ATTR bool gather_pyfloat_f64_impl(void* const* HWY_RESTRICT items, uintptr_t pyfloat_tp, double* HWY_RESTRICT dst, size_t n) noexcept {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const auto* p0 = static_cast<const char*>(items[i]);
        const auto* p1 = static_cast<const char*>(items[i + 1]);
        const auto* p2 = static_cast<const char*>(items[i + 2]);
        const auto* p3 = static_cast<const char*>(items[i + 3]);
        uintptr_t t0, t1, t2, t3;
        std::memcpy(&t0, p0 + 8, 8); std::memcpy(&t1, p1 + 8, 8);
        std::memcpy(&t2, p2 + 8, 8); std::memcpy(&t3, p3 + 8, 8);
        if (HWY_UNLIKELY(((t0 ^ pyfloat_tp) | (t1 ^ pyfloat_tp) | (t2 ^ pyfloat_tp) | (t3 ^ pyfloat_tp)) != 0))
            return false;
        std::memcpy(dst + i, p0 + 16, 8); std::memcpy(dst + i + 1, p1 + 16, 8);
        std::memcpy(dst + i + 2, p2 + 16, 8); std::memcpy(dst + i + 3, p3 + 16, 8);
    }
    for (; i < n; ++i) {
        const auto* p = static_cast<const char*>(items[i]);
        uintptr_t t; std::memcpy(&t, p + 8, 8);
        if (HWY_UNLIKELY(t != pyfloat_tp)) return false;
        std::memcpy(dst + i, p + 16, 8);
    }
    return true;
}

HWY_ATTR void add_f64_impl(double* HWY_RESTRICT dst, const double* a, const double* b, size_t n) noexcept {
    const hn::ScalableTag<double> d; const size_t L = hn::Lanes(d); size_t i = 0;
    for (; i + L <= n; i += L) hn::StoreU(hn::Add(hn::LoadU(d, a + i), hn::LoadU(d, b + i)), d, dst + i);
    for (; i < n; ++i) dst[i] = a[i] + b[i];
}
HWY_ATTR void sub_f64_impl(double* HWY_RESTRICT dst, const double* a, const double* b, size_t n) noexcept {
    const hn::ScalableTag<double> d; const size_t L = hn::Lanes(d); size_t i = 0;
    for (; i + L <= n; i += L) hn::StoreU(hn::Sub(hn::LoadU(d, a + i), hn::LoadU(d, b + i)), d, dst + i);
    for (; i < n; ++i) dst[i] = a[i] - b[i];
}
HWY_ATTR void mul_f64_impl(double* HWY_RESTRICT dst, const double* a, const double* b, size_t n) noexcept {
    const hn::ScalableTag<double> d; const size_t L = hn::Lanes(d); size_t i = 0;
    for (; i + L <= n; i += L) hn::StoreU(hn::Mul(hn::LoadU(d, a + i), hn::LoadU(d, b + i)), d, dst + i);
    for (; i < n; ++i) dst[i] = a[i] * b[i];
}
HWY_ATTR void div_f64_impl(double* HWY_RESTRICT dst, const double* a, const double* b, size_t n) noexcept {
    const hn::ScalableTag<double> d; const size_t L = hn::Lanes(d); size_t i = 0;
    for (; i + L <= n; i += L) hn::StoreU(hn::Div(hn::LoadU(d, a + i), hn::LoadU(d, b + i)), d, dst + i);
    for (; i < n; ++i) dst[i] = a[i] / b[i];
}
HWY_ATTR void scale_bias_f64_impl(double* HWY_RESTRICT dst, const double* x, double scale, double bias, size_t n) noexcept {
    const hn::ScalableTag<double> d; const size_t L = hn::Lanes(d);
    const auto vs = hn::Set(d, scale), vb = hn::Set(d, bias); size_t i = 0;
    for (; i + L <= n; i += L) hn::StoreU(hn::MulAdd(hn::LoadU(d, x + i), vs, vb), d, dst + i);
    for (; i < n; ++i) dst[i] = std::fma(x[i], scale, bias);
}
HWY_ATTR void fma_f64_impl(double* HWY_RESTRICT dst, const double* a, const double* b, const double* c, size_t n) noexcept {
    const hn::ScalableTag<double> d; const size_t L = hn::Lanes(d); size_t i = 0;
    for (; i + L <= n; i += L) hn::StoreU(hn::MulAdd(hn::LoadU(d, a + i), hn::LoadU(d, b + i), hn::LoadU(d, c + i)), d, dst + i);
    for (; i < n; ++i) dst[i] = std::fma(a[i], b[i], c[i]);
}
HWY_ATTR void sqrt_f64_impl(double* HWY_RESTRICT dst, const double* a, size_t n) noexcept {
    const hn::ScalableTag<double> d; const size_t L = hn::Lanes(d); size_t i = 0;
    for (; i + L <= n; i += L) hn::StoreU(hn::Sqrt(hn::LoadU(d, a + i)), d, dst + i);
    for (; i < n; ++i) dst[i] = std::sqrt(a[i]);
}
HWY_ATTR void abs_f64_impl(double* HWY_RESTRICT dst, const double* a, size_t n) noexcept {
    const hn::ScalableTag<double> d; const size_t L = hn::Lanes(d); size_t i = 0;
    for (; i + L <= n; i += L) hn::StoreU(hn::Abs(hn::LoadU(d, a + i)), d, dst + i);
    for (; i < n; ++i) dst[i] = std::fabs(a[i]);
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
HWY_ATTR int64_t sum_i64_impl(const int64_t* HWY_RESTRICT a, size_t n) noexcept {
    const hn::ScalableTag<int64_t> d; const size_t L = hn::Lanes(d);
    auto v0 = hn::Zero(d); size_t i = 0;
    for (; i + L <= n; i += L) v0 = hn::Add(v0, hn::LoadU(d, a + i));
    uint64_t s = uint64_t(hn::ReduceSum(d, v0));
    for (; i < n; ++i) s += uint64_t(a[i]);
    return int64_t(s);
}

HWY_ATTR uint8_t query_lanes_f64() noexcept {
    const hn::ScalableTag<double> d;
    return static_cast<uint8_t>(hn::Lanes(d));
}

inline TileKernelTable make_table() noexcept {
    return TileKernelTable{
        hwy::TargetName(HWY_TARGET), &gather_pyfloat_f64_impl,
        &add_f64_impl, &sub_f64_impl, &mul_f64_impl, &div_f64_impl,
        &scale_bias_f64_impl, &fma_f64_impl, &sqrt_f64_impl, &abs_f64_impl,
        &sum_f64_impl, &dot_f64_impl, &sum_i64_impl,
    };
}

} // namespace fulmen::substrate::HWY_NAMESPACE
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace fulmen::substrate {

const HostSimdWitness& host_simd_witness() noexcept {
    static const HostSimdWitness kWitness = []() noexcept {
        HostSimdWitness w;
        w.arch = host_arch();
#if defined(__x86_64__) || defined(_M_X64)
#if (HWY_TARGETS & HWY_AVX3) != 0
        static const TileKernelTable kAvx3 = N_AVX3::make_table();
#endif
#if (HWY_TARGETS & HWY_AVX2) != 0
        static const TileKernelTable kAvx2 = N_AVX2::make_table();
#endif
#if (HWY_TARGETS & HWY_SSE4) != 0
        static const TileKernelTable kSse4 = N_SSE4::make_table();
#endif
        static const TileKernelTable kFallback = HWY_STATIC_DISPATCH(make_table)();

#if (HWY_TARGETS & HWY_AVX3) != 0
        const bool has_avx3 = __builtin_cpu_supports("avx512f") &&
                              __builtin_cpu_supports("avx512vl") &&
                              __builtin_cpu_supports("avx512dq");
        const bool downclock_free = __builtin_cpu_supports("avx512vbmi2") ||
                                    __builtin_cpu_supports("avx512vnni");
        if (has_avx3 && downclock_free) {
            w.tier = SimdTier::Avx512;
            w.lanes_f64 = 8;
            w.unroll_factor = 1; // step_f64 = 8 (2 x 4-lane stencil blocks)
            w.needs_vzeroupper = true;
            w.wide_threshold = 0;
            w.primary_stencils = stencils::kTable_x86_64;
            w.large_buf_stencils = stencils::kTable_x86_64;
            w.primary_reduction_kernels = &kAvx3;
            w.large_reduction_kernels = &kAvx3;
            return w;
        }
#if (HWY_TARGETS & HWY_AVX2) != 0
        if (has_avx3 && !downclock_free) {
            // Skylake-X / Cascade Lake policy: avoid 512-bit ZMM downclock on < 4096 elements!
            w.tier = SimdTier::Avx2;
            w.lanes_f64 = 4;
            w.unroll_factor = 2; // step_f64 = 8
            w.needs_vzeroupper = true;
            w.wide_threshold = 4096;
            w.primary_stencils = stencils::kTable_x86_64;
            w.large_buf_stencils = stencils::kTable_x86_64;
            w.primary_reduction_kernels = &kAvx2;
            w.large_reduction_kernels = &kAvx3;
            return w;
        }
#endif
#endif
#if (HWY_TARGETS & HWY_AVX2) != 0
        if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
            w.tier = SimdTier::Avx2;
            w.lanes_f64 = 4;
            w.unroll_factor = 2; // step_f64 = 8
            w.needs_vzeroupper = true;
            w.wide_threshold = 0;
            w.primary_stencils = stencils::kTable_x86_64;
            w.large_buf_stencils = stencils::kTable_x86_64;
            w.primary_reduction_kernels = &kAvx2;
            w.large_reduction_kernels = &kAvx2;
            return w;
        }
#endif
#if (HWY_TARGETS & HWY_SSE4) != 0
        if (__builtin_cpu_supports("sse4.2")) {
            w.tier = SimdTier::Sse4;
            w.lanes_f64 = 2;
            w.unroll_factor = 1;
            w.needs_vzeroupper = false;
            w.wide_threshold = 0;
            w.primary_stencils = nullptr;
            w.large_buf_stencils = nullptr;
            w.primary_reduction_kernels = &kSse4;
            w.large_reduction_kernels = &kSse4;
            return w;
        }
#endif
        w.tier = SimdTier::Scalar;
        w.lanes_f64 = 1;
        w.unroll_factor = 1;
        w.primary_reduction_kernels = &kFallback;
        w.large_reduction_kernels = &kFallback;
        return w;
#else
        static const TileKernelTable kHost = HWY_STATIC_DISPATCH(make_table)();
        const uint8_t hw_lanes = HWY_STATIC_DISPATCH(query_lanes_f64)();
#if HWY_TARGET_IS_SVE
        w.tier = SimdTier::Sve;
        w.lanes_f64 = (hw_lanes >= 2) ? hw_lanes : 2;
        w.unroll_factor = (w.lanes_f64 == 2) ? 4 : ((w.lanes_f64 == 4) ? 2 : 1);
#elif HWY_TARGET == HWY_RVV
        w.tier = SimdTier::Rvv;
        w.lanes_f64 = (hw_lanes >= 2) ? hw_lanes : 2;
        w.unroll_factor = (w.lanes_f64 == 2) ? 2 : 1;
#else
        // ARM64 NEON (e.g. Apple M1-M5 4-pipe 128b SIMD -> lanes_f64 = 2, unroll = 4 -> step_f64 = 8 = 64B cache line)
        w.tier = (hw_lanes >= 2) ? SimdTier::Neon : SimdTier::Scalar;
        w.lanes_f64 = (hw_lanes >= 2) ? hw_lanes : 1;
#if defined(__APPLE__)
        w.unroll_factor = (w.lanes_f64 == 2) ? 4 : 1;
#else
        w.unroll_factor = (w.lanes_f64 == 2) ? 2 : 1;
#endif
#endif
        w.needs_vzeroupper = false;
        w.wide_threshold = 0;
        w.primary_stencils = (w.arch == TargetArch::ARM64 && w.tier != SimdTier::Scalar) ? stencils::kTable_arm64 : nullptr;
        w.large_buf_stencils = w.primary_stencils;
        w.primary_reduction_kernels = &kHost;
        w.large_reduction_kernels = &kHost;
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

} // namespace fulmen::substrate
#endif
