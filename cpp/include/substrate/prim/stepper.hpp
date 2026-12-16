// SPDX-License-Identifier: MIT
#pragma once

// Middle-end optimization pipeline, pre-codegen theorem verifier (D1, D7, D20),
// varint slot_map codec, and language-neutral prim::resume_boxed continuation ABI (D5, D10).

#include <cstdint>
#include <span>

#include "substrate/prim/ssa_builder.hpp"

namespace v16::prim {

// Provenance modifier bit in prim_node::policy: marks a pre-effect proven BRC-queue-free,
// container-free atomic leaf (NULL, immortal, None, bool, exact int/float/str/bytes).
inline constexpr uint8_t MEM_PROVEN_ATOMIC_LEAF = 1u << 7;

// Modifier bit on call_direct / call_frame_pure policy: callee steals +1 reference on all
// outcomes (including error exits, matching PyList_SetItem failure semantics).
inline constexpr uint8_t CALL_STEALS_ARG_REFS   = 1u << 6;

enum class verify_err : uint8_t {
    ok                         = 0,
    oom_or_corrupt_id          = 1,
    unterminated_block         = 2,
    edge_arity_or_rep_mismatch = 3,
    cs_unbalanced_or_escaped   = 4,
    span_mask_inconsistent     = 5,
    post_effect_may_run_py     = 6,
    exit_coords_non_monotone   = 7,
    unproved_null_deref        = 8,
    missing_owner_or_anchor    = 9,
};

struct verify_report {
    verify_err err     = verify_err::ok;
    uint32_t   bb_id   = 0;
    uint32_t   node_id = UINT32_MAX;

    [[nodiscard]] constexpr bool ok() const noexcept { return err == verify_err::ok; }
};

struct slot_binding {
    uint32_t ssa_val_id = 0;
    uint16_t slot_idx   = 0;
    val_rep  rep        = val_rep::void_;
};

[[nodiscard]] uint32_t encode_slot_map(prim_graph& g,
                                       std::span<const slot_binding> bindings) noexcept;

[[nodiscard]] bool decode_slot_map(std::span<const uint8_t> stream,
                                   uint32_t offset,
                                   uint16_t count,
                                   std::span<slot_binding> out) noexcept;

// Projects a selected-block subset (or all reachable blocks when selected_blocks is empty) of
// resume_g into a fresh opt_graph in compile_arena, synthesizing boundary deopt_continue blocks
// and writing back their boundary cutpoint descriptors into resume_g.
[[nodiscard]] prim_graph* project_opt_graph(
    prim_graph& resume_g,
    std::span<const uint8_t> selected_blocks = {}) noexcept;

// Clones an immutable resume_graph inside its compile_arena so optimization passes never
// mutate or alias source recovery coordinates.
[[nodiscard]] prim_graph* clone_opt_graph(const prim_graph& resume_g) noexcept;

// Template-firewall constant folding, D1 reverse-order deferred val_subst, identity-safe
// rep_pair lookup, GVN, and single-preheader guard_epoch LICM.
[[nodiscard]] bool simplify_graph(prim_graph& opt_g,
                                  compile_metrics* metrics = nullptr) noexcept;

// Non-escaping alloc_virt field forwarding, dead virtual-object SROA, and dominated
// singleton commit_virt deduplication.
[[nodiscard]] bool sroa_containers(prim_graph& opt_g,
                                   compile_metrics* metrics = nullptr) noexcept;

// Backward edge-demand liveness, aliasing-store survival protection, three-domain
// borrow_join promotion, and Edge-Kill retain_ref / release_ref insertion.
[[nodiscard]] bool materialize_ownership(prim_graph& opt_g,
                                         bool is_free_threaded = false,
                                         compile_metrics* metrics = nullptr) noexcept;

// O(N) pre-codegen theorem verifier enforcing critical-section / locked_scope lifetimes,
// post-effect atomic-leaf restriction, bit-exact resource masks, exit_ok coordinate
// monotonicity, unsplittable LOCAL_EV_DEFER_RELEASE pairs, and non_null dereferences.
[[nodiscard]] verify_report verify_graph(const prim_graph& opt_g,
                                         const prim_graph* resume_g = nullptr,
                                         bool is_free_threaded = false) noexcept;

// Resolves canonical ownership root and returns true through out_owned when val_id carries an
// owned (+1) object reference in opt_g according to substrate's single ownership authority.
[[nodiscard]] uint32_t resolve_owned_root(const prim_graph& opt_g, uint32_t val_id,
                                          bool& out_owned) noexcept;

enum class resume_status : uint8_t {
    returned = 0,
    raised   = 1,
    aborted  = 2,
    at_block = 3,
};

struct resume_result {
    resume_status status  = resume_status::returned;
    uint32_t      bb_id   = 0;
    uint64_t      obj_ref = 0;
};

struct resume_host {
    void*     ctx                = nullptr;
    // Caller-owned uint64_t[64] handle table; when nullptr (ephemeral_vm), materialized handles
    // stay invocation-local, virt_materialized_mask clears on exit, and at_block handoff is
    // refused whenever virt_materialized_mask != 0.
    uint64_t* virt_handles       = nullptr;
    bool      entry_is_post_call = false;   // True iff entry_cp continues a completed native call.
    int (*on_local_event)(void* ctx,
                          const local_event& ev,
                          val_slot* ssa_vals,
                          step_cursor* cur) = nullptr;
    int (*on_host_prim)(void* ctx,
                        uint32_t node_id,
                        const prim_node& node,
                        std::span<const uint32_t> extra_args,
                        val_slot* ssa_vals,
                        step_cursor* cur) = nullptr;
    int (*on_lock_cs)(void* ctx,
                      uint16_t cs_slot,
                      uint64_t lhs_obj,
                      uint64_t rhs_obj,
                      step_cursor* cur) = nullptr;
    int (*on_unlock_cs)(void* ctx, uint16_t cs_slot, step_cursor* cur) = nullptr;
    void (*on_release_span)(void* ctx, uint8_t stream_slot, step_cursor* cur) = nullptr;
    int (*on_materialize_virt)(void* ctx,
                               const virt_obj_plan& plan,
                               const val_slot* fields,
                               uint64_t* out_obj) = nullptr;
    int (*on_host_block_action)(void* ctx,
                                uint16_t act_id,
                                uint32_t bb_id,
                                val_slot* ssa_vals,
                                uint32_t* next_bb_out) = nullptr;
    // Checked block-entry native handoff (>0: accept at_block & disarm span_guard; 0: stay boxed;
    // <0: unwind error). ssa_vals borrows invocation-local scratch and is post-param-binding.
    int (*on_try_enter_block)(void* ctx,
                              uint32_t bb_id,
                              const val_slot* ssa_vals,
                              step_cursor* cur) = nullptr;
    int (*on_return)(void* ctx,
                     std::span<const val_slot> ret_vals,
                     std::span<const val_rep> ret_reps,
                     uint64_t* out_obj) = nullptr;
    int (*on_unhandled_exc)(void* ctx, uint32_t bc_offset) = nullptr;
};

[[nodiscard]] resume_result resume_boxed(const prim_graph& resume_g,
                                         step_cursor& cursor,
                                         const cutpoint_desc& entry_cp,
                                         const resume_host& host,
                                         const step_observer* observer = nullptr) noexcept;

} // namespace v16::prim
