// SPDX-License-Identifier: MIT
#pragma once

// Language-neutral lowering contract bridging verified v16::prim graphs to Unified64 units.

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
}   // namespace v16::substrate

namespace v16::prim {

enum class entry_abi : uint8_t { c_scalar = 0, prim_status_out = 1 };

struct prim_call_out {
    uint32_t status      = V16_STATUS_OK;
    uint16_t cutpoint_id = 0, fault_kind = V16_FAULT_NONE;
    val_slot rets[4]{};
};

constexpr uint8_t K_MAX_DIRECT_ARITY = 15u, K_MAX_DIRECT_RETS = 4u;

/// Compute the 64-bit signature guard key for a direct parameter representation tuple.
constexpr v16_sig_key compute_sig_key(std::span<const val_rep> reps, uint8_t flags = 0) noexcept {
    v16_sig_key key{uint8_t(reps.size()), flags, 0, 0};
    for (size_t i = 0; i < reps.size(); ++i) {
        const auto r = static_cast<uint8_t>(reps[i]);
        if (i < 8u)
            key.first8_reps |= static_cast<uint32_t>(r) << (i * 4u);
        else
            key.overflow_hash = static_cast<uint16_t>(key.overflow_hash * 33u + r);
    }
    return key;
}

enum class direct_callee_kind : uint8_t {
    direct_entry      = 0,
    self_recurse      = 1,
    indirect_sig_slot = 2
};

struct direct_callee_desc {
    uint64_t           entry_pc = 0;
    uint8_t            arity = 0, ret_count = 1;
    direct_callee_kind kind       = direct_callee_kind::direct_entry;
    bool               check_sig  = false;
    uint8_t            call_flags = 0;
    v16_sig_key        expected_sig{};
    val_rep            param_reps[K_MAX_DIRECT_ARITY]{}, ret_reps[K_MAX_DIRECT_RETS]{};
};

using direct_call_status_fn
    = uint32_t (*)(uint32_t, const uint64_t*, uint32_t, prim_call_out*, void*);
using cs_enter_slot_callback     = void (*)(void*, uint64_t, uint64_t, uint32_t);
using cs_exit_slot_callback      = void (*)(void*);
using span_acquire_slot_callback = int32_t (*)(void*, uint64_t, uint32_t, uint32_t, void*);
using span_release_slot_callback = void (*)(void*, void*);
using deopt_frame_spill_fn = uint32_t (*)(const substrate::deopt_spill_frame*, void*);

struct host_res_layout {
    uint16_t cs_slot_bytes = 0, span_slot_bytes = 0;
    uint8_t  cs_slot_count = 0, span_slot_count = 0;
    uint16_t reserved_u16 = 0;

    [[nodiscard]] constexpr uint32_t total_bytes() const noexcept {
        return uint32_t(cs_slot_bytes) * cs_slot_count
               + uint32_t(span_slot_bytes) * span_slot_count;
    }
};
static_assert(sizeof(host_res_layout) == 8);

struct lower_env {
    rc_contract                         rc{};
    int_layout_desc                     int_layout{};
    std::span<const field_desc>         fields{};
    std::span<const direct_callee_desc> direct_callees{};
    const uint8_t*                      detached_flag_addr                   = nullptr;
    const uintptr_t*                    eval_breaker_addr                    = nullptr;
    const uintptr_t*                    clean_eval_breaker_addr              = nullptr;
    uintptr_t                           clean_eval_breaker                   = 0;
    uint64_t (*box_int_fn)(int64_t)                                          = nullptr;
    uint64_t (*box_f64_fn)(double)                                           = nullptr;
    int64_t (*unbox_int_fn)(uint64_t, int32_t*)                              = nullptr;
    double (*unbox_f64_fn)(uint64_t, int32_t*)                               = nullptr;
    direct_call_status_fn direct_call_fn                                     = nullptr;
    int64_t (*stream_exec_fn)(uint32_t, const uint64_t*, uint32_t, uint64_t) = nullptr;
    uint16_t             cs_slot_bytes = 0, span_slot_bytes = 0;
    cs_enter_slot_callback     cs_enter_slot_fn     = nullptr;
    cs_exit_slot_callback      cs_exit_slot_fn      = nullptr;
    span_acquire_slot_callback span_acquire_slot_fn = nullptr;
    span_release_slot_callback span_release_slot_fn = nullptr;
    deopt_frame_spill_fn on_deopt_spill_frame = nullptr;
    void*                deopt_ctx            = nullptr;
    int64_t              deopt_sentinel_i64   = -1;
};

struct lower_config {
    entry_abi         abi             = entry_abi::c_scalar;
    bool              allow_pmost_abi = true, run_verifier = true;
    const prim_graph* resume_g = nullptr;
    std::string_view  qualname = "v16_prim_unit", filename = "<prim>";
};

struct lower_result {
    verify_report                verify{};
    const char*                  error = nullptr;
    host_res_layout              res_layout{};
    [[nodiscard]] constexpr bool ok() const noexcept {
        return verify.ok() && (!error || !error[0]);
    }
};

[[nodiscard]] lower_result lower_prim_to_mach(
    const prim_graph&       opt_g,
    const lower_env&        env,
    const lower_config&     cfg,
    substrate::MachProgram& out_prog
) noexcept;

[[nodiscard]] substrate::compiled_unit* compile_prim_unit(
    const prim_graph&           opt_g,
    const lower_env&            env,
    const lower_config&         cfg,
    substrate::TargetArch       arch,
    lower_result*               out_res     = nullptr,
    compile_metrics*            out_metrics = nullptr,
    substrate::InspectArtifact* out_inspect = nullptr
) noexcept;

}   // namespace v16::prim
