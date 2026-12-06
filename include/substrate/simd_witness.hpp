#pragma once

// ============================================================================
// HostSimdWitness: Immutable Capability Token (`fearless_simd` + Highway)
// ----------------------------------------------------------------------------
// Hides CPUID / HWCAP / Highway `Lanes()` probing, Skylake-X/Cascade Lake
// AVX-512 downclock avoidance (`wide_threshold`), Apple M-series 4-pipe NEON
// unroll sizing, `vzeroupper` emission rules, and stencil/kernel bank dispatch.
//
// Contract:
//   - Minted once at startup via `host_simd_witness()` (and `witness_for_arch`
//     for cross-ISA dry-run compilation). Default construction is private so
//     callers cannot forge hardware capabilities outside `for_testing(...)`.
//   - `step_f64() = lanes_f64 * unroll_factor` is folded directly as a machine
//     immediate into JIT loop induction steps and tail masks.
//   - `select_stencils(n)` and `select_reduction_kernels(n)` transparently
//     route `< wide_threshold` buffers to frequency-safe primary kernels and
//     `>= wide_threshold` buffers to maximum-width throughput kernels.
// ============================================================================

#include "substrate/arch_traits.hpp"
#include "substrate/tile_kernels.hpp"

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace fulmen::substrate {

namespace stencils { struct StencilSpan; }

enum class SimdTier : uint8_t {
    Scalar = 0,
    Sse4,
    Avx2,
    Avx512,
    Neon,
    Sve,
    Rvv,
};

constexpr std::string_view simd_tier_name(SimdTier t) noexcept {
    switch (t) {
        case SimdTier::Scalar: return "scalar";
        case SimdTier::Sse4:   return "sse4";
        case SimdTier::Avx2:   return "avx2";
        case SimdTier::Avx512: return "avx512";
        case SimdTier::Neon:   return "neon";
        case SimdTier::Sve:    return "sve";
        case SimdTier::Rvv:    return "rvv";
    }
    return "scalar";
}

class HostSimdWitness {
    HostSimdWitness() = default;

public:
    SimdTier tier = SimdTier::Scalar;
    TargetArch arch = TargetArch::ARM64;
    uint8_t lanes_f64 = 1;
    uint8_t unroll_factor = 1;
    bool needs_vzeroupper = false;
    uint32_t wide_threshold = 0;

    const stencils::StencilSpan* primary_stencils = nullptr;
    const stencils::StencilSpan* large_buf_stencils = nullptr;
    const TileKernelTable* primary_reduction_kernels = nullptr;
    const TileKernelTable* large_reduction_kernels = nullptr;

    constexpr size_t step_f64() const noexcept {
        return static_cast<size_t>(lanes_f64) * static_cast<size_t>(unroll_factor);
    }

    constexpr intptr_t step_bytes_f64() const noexcept {
        return static_cast<intptr_t>(step_f64() * sizeof(double));
    }

    constexpr bool can_splice_f64() const noexcept {
        const size_t s = step_f64();
        return tier != SimdTier::Scalar && primary_stencils != nullptr &&
               s >= 4 && (s % 4 == 0) && (s & (s - 1)) == 0;
    }

    constexpr const stencils::StencilSpan* select_stencils(size_t est_elems = 0) const noexcept {
        if (wide_threshold > 0 && est_elems >= wide_threshold && large_buf_stencils != nullptr)
            return large_buf_stencils;
        return primary_stencils;
    }

    constexpr const TileKernelTable& select_reduction_kernels(size_t est_elems = 0) const noexcept {
        if (wide_threshold > 0 && est_elems >= wide_threshold && large_reduction_kernels != nullptr)
            return *large_reduction_kernels;
        return *primary_reduction_kernels;
    }

    static HostSimdWitness for_testing(
        SimdTier tier, TargetArch arch, uint8_t lanes_f64, uint8_t unroll_factor,
        bool needs_vzeroupper, uint32_t wide_threshold,
        const stencils::StencilSpan* primary_stencils,
        const stencils::StencilSpan* large_buf_stencils,
        const TileKernelTable* primary_reductions,
        const TileKernelTable* large_reductions = nullptr) noexcept {
        HostSimdWitness w;
        w.tier = tier;
        w.arch = arch;
        w.lanes_f64 = lanes_f64;
        w.unroll_factor = unroll_factor;
        w.needs_vzeroupper = needs_vzeroupper;
        w.wide_threshold = wide_threshold;
        w.primary_stencils = primary_stencils;
        w.large_buf_stencils = large_buf_stencils ? large_buf_stencils : primary_stencils;
        w.primary_reduction_kernels = primary_reductions;
        w.large_reduction_kernels = large_reductions ? large_reductions : primary_reductions;
        return w;
    }

    friend const HostSimdWitness& host_simd_witness() noexcept;
    friend const HostSimdWitness& witness_for_arch(TargetArch arch) noexcept;
};

const HostSimdWitness& host_simd_witness() noexcept;
const HostSimdWitness& witness_for_arch(TargetArch arch) noexcept;

} // namespace fulmen::substrate
