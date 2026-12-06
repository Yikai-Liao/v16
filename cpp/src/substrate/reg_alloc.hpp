// SPDX-License-Identifier: MIT
#pragma once

// ============================================================================
// Unified64 IR Verifier, Hot/Cold Layout, CFG Liveness & Register Allocator
// ----------------------------------------------------------------------------
// Thin internal header declaring the separately compiled `reg_alloc.cpp` TU:
//   1. `verify_mach_program`: bank typing, vreg/label/const_pool/call_arg_pool
//      and scratch-frame validation before code emission.
//   2. `allocate_registers`: exact CFG backward dataflow liveness, Hot/Cold
//      two-pass block layout, pinned `R_TLS` (`x19`/`rbx`), x86_64 2-address &
//      `rcx`-shift-aware coloring, and exact per-call caller-save masks.
//
// All scratch structures are arena-backed via `CompileArena` (zero heap allocs
// in Production).
// ============================================================================

#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>

#include "substrate/mach_ir.hpp"

namespace v16::substrate::detail {

struct CallSaveMasks {
    uint32_t gpr = 0;
    uint32_t fpr64 = 0;
    uint32_t vec = 0;
};
static_assert(std::is_trivially_copyable_v<CallSaveMasks> &&
              std::is_trivially_destructible_v<CallSaveMasks>);

struct Fixup {
    uint32_t off = 0, di = 0;
    uint16_t lbl = 0;
    uint8_t kind = 0;
};
static_assert(std::is_trivially_copyable_v<Fixup> && std::is_trivially_destructible_v<Fixup>);

struct LayoutBlock {
    uint32_t start = 0;
    uint32_t end = 0;
    uint16_t fallthrough_lbl = 0xFFFF;
    bool is_cold = false;
};
static_assert(std::is_trivially_copyable_v<LayoutBlock> &&
              std::is_trivially_destructible_v<LayoutBlock>);

struct AllocPlan {
    ArenaVec<VRegAllocationInfo> vregs;
    ArenaVec<CallSaveMasks> call_saves;
    ArenaVec<LayoutBlock> layout;
    uint32_t num_spill_slots = 0;
    uint32_t max_call_save_slots = 0;
    uint32_t max_stage_slots = 8;
    uint32_t max_out_stack_args = 0;
    uint32_t used_callee_gpr = 0;
    uint32_t used_callee_fpr = 0;

    explicit AllocPlan(CompileArena& arena) noexcept
        : vregs(arena), call_saves(arena), layout(arena) {}
};

std::string hex_enc(const uint8_t* p, size_t n);

[[nodiscard]] constexpr uint16_t call_dst2(const MachInst& ins) noexcept {
    return (mach_op_dst2_bank(ins) != OpBank::None) ? ins.fn_vreg : kInvalidVReg;
}

bool verify_mach_program(const MachProgram& prog, const char*& err) noexcept;
void allocate_registers(const MachProgram& prog, const RuntimeArchSpec& spec, AllocPlan& plan) noexcept;

void compile_arm64(const MachProgram& prog, const RuntimeArchSpec& spec, const AllocPlan& plan,
                   CompiledArtifact& out, InspectArtifact* inspect_out) noexcept;
void compile_x86_64(const MachProgram& prog, const RuntimeArchSpec& spec, const AllocPlan& plan,
                    CompiledArtifact& out, InspectArtifact* inspect_out) noexcept;

} // namespace v16::substrate::detail
