// SPDX-License-Identifier: MIT
#pragma once

// Language-neutral lowering contract bridging verified v16::prim graphs to Unified64
// machine programs and executable code_pool units (D1, D4, D7, D20).
// Leaks zero <Python.h>, zero <hwy/highway.h>, zero MachIR internals, and zero OS headers.

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

#include "substrate/prim/stepper.hpp"

namespace v16::substrate {
enum class TargetArch : uint8_t;
class MachProgram;
struct deopt_spill_frame;
struct CompileOptions;
struct InspectArtifact;
struct compiled_unit;
} // namespace v16::substrate

namespace v16::prim {

enum class entry_abi : uint8_t {
    c_scalar        = 0, // Direct C-ABI (arg0..argN) -> int64_t / double
    prim_status_out = 1, // Specialized (arg0..argN, prim_call_out* out) -> uint32_t status
};

struct prim_call_out {
    uint32_t status      = V16_STATUS_OK;
    uint16_t cutpoint_id = 0;
    uint16_t fault_kind  = V16_FAULT_NONE;
    val_slot rets[4]{};
};

constexpr uint8_t K_MAX_DIRECT_ARITY = 15u;
constexpr uint8_t K_MAX_DIRECT_RETS  = 4u;

constexpr v16_sig_key compute_sig_key(
    std::span<const val_rep> param_reps, uint8_t call_flags = 0
) noexcept {
    v16_sig_key key{};
    key.arity      = static_cast<uint8_t>(param_reps.size());
    key.call_flags = call_flags;
    for (size_t i = 0; i < param_reps.size(); ++i) {
        const uint8_t rep = static_cast<uint8_t>(param_reps[i]);
        if (i < 8u)
            key.first8_reps |= static_cast<uint32_t>(rep) << (i * 4u);
        else
            key.overflow_hash = static_cast<uint16_t>(key.overflow_hash * 33u + rep);
    }
    return key;
}

enum class direct_callee_kind : uint8_t {
    direct_entry      = 0,
    self_recurse      = 1,
    indirect_sig_slot = 2
};

struct direct_callee_desc {
    uint64_t           entry_pc   = 0;
    uint8_t            arity      = 0;
    uint8_t            ret_count  = 1;
    direct_callee_kind kind       = direct_callee_kind::direct_entry;
    bool               check_sig  = false;
    uint8_t            call_flags = 0;
    v16_sig_key        expected_sig{};
    val_rep            param_reps[K_MAX_DIRECT_ARITY]{};
    val_rep            ret_reps[K_MAX_DIRECT_RETS]{};
};

using direct_call_status_fn = uint32_t (*)(
    uint32_t call_id, const uint64_t* args, uint32_t argc, prim_call_out* out, void* ctx
);

using cs_enter_slot_fn     = void (*)(void*, uint64_t, uint64_t, uint32_t);
using cs_exit_slot_fn      = void (*)(void*);
using span_acquire_slot_fn = int32_t (*)(void*, uint64_t, uint32_t, uint32_t, void*);
using span_release_slot_fn = void (*)(void*, void*);

struct host_res_layout {
    uint16_t                         cs_slot_bytes   = 0;
    uint16_t                         span_slot_bytes = 0;
    uint8_t                          cs_slot_count   = 0;
    uint8_t                          span_slot_count = 0;
    uint16_t                         reserved_u16    = 0;
    [[nodiscard]] constexpr uint32_t total_bytes() const noexcept {
        return static_cast<uint32_t>(cs_slot_bytes) * cs_slot_count
               + static_cast<uint32_t>(span_slot_bytes) * span_slot_count;
    }
    [[nodiscard]] void* cs_slot_ptr(void* base, uint16_t slot) const noexcept {
        return base != nullptr && slot < cs_slot_count ?
                   static_cast<void*>(static_cast<std::byte*>(base) + slot * cs_slot_bytes) :
                   nullptr;
    }
    [[nodiscard]] void* span_slot_ptr(void* base, uint8_t slot) const noexcept {
        return base != nullptr && slot < span_slot_count ?
                   static_cast<void*>(
                       static_cast<std::byte*>(base)
                       + static_cast<uint32_t>(cs_slot_bytes) * cs_slot_count
                       + slot * span_slot_bytes
                   ) :
                   nullptr;
    }
};
static_assert(sizeof(host_res_layout) == 8);

using deopt_spill_fn = int32_t (*)(uint32_t cutpoint_id,
                                   uint32_t fault_kind,
                                   const val_slot* live_slots,
                                   uint32_t slot_count,
                                   void* deopt_ctx);
using deopt_frame_spill_fn
    = uint32_t (*)(const substrate::deopt_spill_frame* frame, void* deopt_ctx);

struct lower_env {
    rc_contract                         rc{};
    int_layout_desc                     int_layout{};
    std::span<const field_desc>         fields{};
    std::span<const direct_callee_desc> direct_callees{};
    const uint8_t*                      detached_flag_addr = nullptr;
    const uintptr_t*                    eval_breaker_addr  = nullptr;
    uintptr_t                           clean_eval_breaker = 0;
    uint64_t (*box_int_fn)(int64_t)                        = nullptr;
    uint64_t (*box_f64_fn)(double)                         = nullptr;
    int64_t  (*unbox_int_fn)(uint64_t, int32_t*)           = nullptr;
    double   (*unbox_f64_fn)(uint64_t, int32_t*)           = nullptr;
    direct_call_status_fn               direct_call_fn     = nullptr;
    int64_t  (*direct_call_i64_fn)(uint32_t, const uint64_t*, uint32_t, int32_t*) = nullptr;
    int32_t  (*span_acquire_fn)(uint64_t, uint32_t, uint32_t, void*)              = nullptr;
    void     (*span_release_fn)(uint32_t, void*)                                  = nullptr;
    int64_t  (*stream_exec_fn)(uint32_t, const uint64_t*, uint32_t, uint64_t)     = nullptr;
    void     (*cs_enter_fn)(uint64_t, uint64_t, uint32_t)                         = nullptr;
    void     (*cs_exit_fn)(uint32_t)                                              = nullptr;
    uint16_t                            cs_slot_bytes                             = 0;
    uint16_t                            span_slot_bytes                           = 0;
    cs_enter_slot_fn                    cs_enter_slot_fn                          = nullptr;
    cs_exit_slot_fn                     cs_exit_slot_fn                           = nullptr;
    span_acquire_slot_fn                span_acquire_slot_fn                      = nullptr;
    span_release_slot_fn                span_release_slot_fn                      = nullptr;
    deopt_spill_fn                      on_deopt_spill     = nullptr;
    deopt_frame_spill_fn                on_deopt_spill_frame                      = nullptr;
    void*                               deopt_ctx          = nullptr;
    int64_t                             deopt_sentinel_i64 = -1;
};

struct lower_config {
    entry_abi       abi             = entry_abi::c_scalar;
    bool            allow_pmost_abi = true;
    bool            run_verifier    = true;
    const prim_graph* resume_g      = nullptr;
    std::string_view qualname       = "v16_prim_unit";
    std::string_view filename       = "<prim>";
};

struct lower_result {
    verify_report    verify{};
    const char*      error = nullptr;
    host_res_layout  res_layout{};

    [[nodiscard]] constexpr bool ok() const noexcept {
        return verify.ok() && (error == nullptr || error[0] == '\0');
    }
};

// Lowers a verified prim_graph to a target-neutral Unified64 MachProgram.
[[nodiscard]] lower_result lower_prim_to_mach(const prim_graph& opt_g,
                                              const lower_env& env,
                                              const lower_config& cfg,
                                              substrate::MachProgram& out_prog) noexcept;

// Verifies, lowers, register-allocates, emits machine code for target arch, and installs
// an executable compiled_unit in code_pool (or dry-run compiles when install_exec == false).
[[nodiscard]] substrate::compiled_unit* compile_prim_unit(
    const prim_graph& opt_g,
    const lower_env& env,
    const lower_config& cfg,
    substrate::TargetArch arch,
    lower_result* out_res = nullptr,
    compile_metrics* out_metrics = nullptr,
    substrate::InspectArtifact* out_inspect = nullptr) noexcept;

} // namespace v16::prim
