// SPDX-License-Identifier: MIT
#pragma once

// ============================================================================
// Highway Vector Copy-and-Patch Loop Synthesizer (`HostSimdWitness` Driven)
// ----------------------------------------------------------------------------
// Hides ISA-specific SIMD encoding (ARM64 NEON dual-128b `v0..v7` vs x86_64
// AVX2 256b `ymm0..ymm3`), `[[clang::musttail]]` register-pinned stencils,
// multi-pass cache-line unrolling (`witness.step_f64()`), and `vzeroupper`.
//
// Contract:
//   - `body` describes one 4-double (`32-byte`) register block over slots `0..3`;
//     `splice_vec_*` unrolls `witness.step_f64() / 4` blocks per loop branch.
//   - Each `LoadF64` / `StoreF64` / `BcastF64` step consumes one 8-byte entry
//     from `tape_base` in execution order (`const double*`, `double*`, or
//     bitcast `double` scalar respectively).
//   - Callers pass `end_bytes = (n & ~(witness.step_f64() - 1)) * sizeof(double)`
//     and execute their scalar loop for the remaining tail elements.
//   - Returned `CompiledArtifact::raw_buffer` is arena-backed by `arena`.
//   - Returns non-empty `CompiledArtifact::error` if `!witness.can_splice_f64()`,
//     `arena.oom()`, or if `body` contains an invalid `(op, dst, lhs, rhs)` tuple.
// ============================================================================

#include <cstdint>
#include <span>

#include "substrate/compile_arena.hpp"
#include "substrate/executable_pool.hpp"
#include "substrate/simd_witness.hpp"

namespace v16::substrate {

enum class VecOp : uint8_t {
    LoadF64 = 0,   // S[dst] = LoadU((const double*)(*tape++) + off/8)
    BcastF64,      // S[dst] = Broadcast(*(const double*)(tape++))
    StoreF64,      // StoreU(S[dst], (double*)(*tape++) + off/8)
    MovF64,        // S[dst] = S[lhs]
    NegF64,        // S[dst] = -S[dst]
    AbsF64,        // S[dst] = abs(S[dst])
    SqrtF64,       // S[dst] = sqrt(S[dst])
    AddF64,        // S[dst] = S[lhs] + S[rhs]
    SubF64,        // S[dst] = S[lhs] - S[rhs]
    MulF64,        // S[dst] = S[lhs] * S[rhs]
    DivF64,        // S[dst] = S[lhs] / S[rhs]
    MinF64,        // S[dst] = min(S[lhs], S[rhs])
    MaxF64,        // S[dst] = max(S[lhs], S[rhs])
    FmaF64,        // S[dst] = S[dst] + S[lhs] * S[rhs]
    FnmaF64,       // S[dst] = S[dst] - S[lhs] * S[rhs]
};

struct VecStep {
    VecOp op = VecOp::LoadF64;
    uint8_t dst = 0;
    uint8_t lhs = 0;
    uint8_t rhs = 0;
};

using VecLoopFn = void (*)(intptr_t end_bytes, const uint64_t* tape_base) noexcept;
using VecReduceF64Fn = double (*)(intptr_t end_bytes, const uint64_t* tape_base, double init_acc) noexcept;

[[nodiscard]] CompiledArtifact splice_vec_loop(
    CompileArena& arena, std::span<const VecStep> body,
    const HostSimdWitness& witness = host_simd_witness()) noexcept;
[[nodiscard]] CompiledArtifact splice_vec_reduce_f64(
    CompileArena& arena, std::span<const VecStep> body,
    const HostSimdWitness& witness = host_simd_witness()) noexcept;

[[nodiscard]] inline CompiledArtifact splice_vec_loop(
    CompileArena& arena, std::span<const VecStep> body, TargetArch arch) noexcept {
    return splice_vec_loop(arena, body, witness_for_arch(arch));
}
[[nodiscard]] inline CompiledArtifact splice_vec_reduce_f64(
    CompileArena& arena, std::span<const VecStep> body, TargetArch arch) noexcept {
    return splice_vec_reduce_f64(arena, body, witness_for_arch(arch));
}

} // namespace v16::substrate
