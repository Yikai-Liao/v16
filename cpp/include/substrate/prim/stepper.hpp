// SPDX-License-Identifier: MIT
#pragma once

// Middle-end optimization pipeline, pre-codegen theorem verifier,
// varint slot_map codec, and language-neutral prim::resume_boxed continuation ABI.

#include <cstdint>
#include <span>

#include "substrate/prim/edge_ownership.hpp"
#include "substrate/prim/ssa_builder.hpp"

namespace v16::prim {

inline constexpr uint8_t HOST_PRIM_LHS_PROMOTED = 1u << 6, HOST_PRIM_RHS_PROMOTED = 1u << 7;
inline constexpr uint8_t MEM_PROVEN_ATOMIC_LEAF = 1u << 7, CALL_STEALS_ARG_REFS = 1u << 6;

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
    verify_err                   err   = verify_err::ok;
    uint32_t                     bb_id = 0, node_id = UINT32_MAX;
    [[nodiscard]] constexpr bool ok() const noexcept { return err == verify_err::ok; }
};

struct slot_binding {
    uint32_t ssa_val_id = 0;
    uint16_t slot_idx   = 0;
    val_rep  rep        = val_rep::void_;
};

[[nodiscard]] uint32_t encode_slot_map(
    prim_graph& g, std::span<const slot_binding> bindings
) noexcept;
[[nodiscard]] bool decode_slot_map(
    std::span<const uint8_t> stream, uint32_t offset, uint16_t count, std::span<slot_binding> out
) noexcept;

/// Decode cutpoint cp's slot bindings into reusable buffer sb.
[[nodiscard]] inline bool decode_cp_slots(
    const prim_graph& g, const cutpoint_desc& cp, substrate::arena_vec<slot_binding>& sb
) noexcept {
    if (cp.slot_count == 0u) return sb.clear(), true;
    return sb.resize_uninit(cp.slot_count)
           && decode_slot_map(
               g.slot_map_bytes.span(), cp.slot_map_offset, cp.slot_count, sb.span()
           );
}

/// Remap cutpoint cp's slot bindings in-place through fn and re-encode into g.
template<typename Fn>
[[nodiscard]] bool remap_cp_slots(
    prim_graph& g, cutpoint_desc& cp, substrate::arena_vec<slot_binding>& sb, Fn&& fn
) noexcept {
    if (cp.slot_count == 0u) return true;
    if (!decode_cp_slots(g, cp, sb)) return false;
    for (auto& b : sb) b.ssa_val_id = fn(b.ssa_val_id);
    cp.slot_map_offset = encode_slot_map(g, sb.span());
    return !g.oom();
}

/// Apply compressed payload substitution across all graph operands, events, rep_pairs, and
/// cutpoints.
[[nodiscard]] inline bool apply_subst_to_graph(prim_graph& g, payload_subst_table& subst) noexcept {
    if (subst.retired_count == 0u) return true;
    subst.compress();
    subst.resolve_payload_slots({g.arg_pool.data(), g.arg_pool.size()});
    for (auto& bb : g.blocks) {
        subst.resolve_payload_slots(bb.edge_args[0].span());
        subst.resolve_payload_slots(bb.edge_args[1].span());
    }
    for (auto& n : g.nodes)
        remap_node_operands(g, n, [&](uint32_t& v) noexcept { v = subst.lookup(v); });
    for (auto& ev : g.local_events)
        if (ev.ssa_val_id != UINT32_MAX) ev.ssa_val_id = subst.lookup(ev.ssa_val_id);
    for (auto& rp : g.rep_pairs) {
        rp.boxed_id   = subst.lookup(rp.boxed_id);
        rp.unboxed_id = subst.lookup(rp.unboxed_id);
    }
    if (!g.cutpoints.empty() && g.arena) {
        substrate::arena_vec<slot_binding> sb(*g.arena);
        for (auto& cp : g.cutpoints)
            if (!remap_cp_slots(g, cp, sb, [&](uint32_t id) { return subst.lookup(id); }))
                return false;
    }
    return !g.oom();
}

[[nodiscard]] prim_graph* project_opt_graph(
    prim_graph& resume_g, std::span<const uint8_t> selected_blocks = {}
) noexcept;
[[nodiscard]] bool simplify_graph(prim_graph& opt_g, compile_metrics* metrics = nullptr) noexcept;
[[nodiscard]] bool sroa_containers(prim_graph& opt_g, compile_metrics* metrics = nullptr) noexcept;
[[nodiscard]] bool materialize_ownership(
    prim_graph& opt_g, bool is_free_threaded = false, compile_metrics* metrics = nullptr
) noexcept;
[[nodiscard]] verify_report verify_graph(
    const prim_graph& opt_g, const prim_graph* resume_g = nullptr, bool is_free_threaded = false
) noexcept;

enum class resume_status : uint8_t { returned = 0, raised = 1, aborted = 2, at_block = 3 };

struct resume_result {
    resume_status status  = resume_status::returned;
    uint32_t      bb_id   = 0;
    uint64_t      obj_ref = 0;
};

struct resume_host {
    void*     ctx                                                             = nullptr;
    uint64_t* virt_handles                                                    = nullptr;
    bool      entry_is_post_call                                              = false;
    int (*on_local_event)(void*, const local_event&, val_slot*, step_cursor*) = nullptr;
    int (*on_host_prim)(
        void*, uint32_t, const prim_node&, std::span<const uint32_t>, val_slot*, step_cursor*
    )                                                                                   = nullptr;
    int (*on_lock_cs)(void*, uint16_t, uint64_t, uint64_t, step_cursor*)                = nullptr;
    int (*on_unlock_cs)(void*, uint16_t, step_cursor*)                                  = nullptr;
    void (*on_release_span)(void*, uint8_t, step_cursor*)                               = nullptr;
    int (*on_materialize_virt)(void*, const virt_obj_plan&, const val_slot*, uint64_t*) = nullptr;
    int (*on_host_block_action)(void*, uint16_t, uint32_t, val_slot*, uint32_t*)        = nullptr;
    int (*on_try_enter_block)(void*, uint32_t, const val_slot*, step_cursor*)           = nullptr;
    int (*on_return)(void*, std::span<const val_slot>, std::span<const val_rep>, uint64_t*)
        = nullptr;
    int (*on_unhandled_exc)(void*, uint32_t) = nullptr;
};

[[nodiscard]] const prim_graph* freeze_prim_graph(const prim_graph& src) noexcept;
void                            free_frozen_prim_graph(void* frozen_graph_ctx) noexcept;
[[nodiscard]] resume_result     resume_boxed(
    const prim_graph&    resume_g,
    step_cursor&         cursor,
    const cutpoint_desc& entry_cp,
    const resume_host&   host,
    const step_observer* observer = nullptr
) noexcept;

}   // namespace v16::prim
