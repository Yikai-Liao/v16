// SPDX-License-Identifier: MIT
#pragma once

// Typed 32-primitive emitter and Braun et al. (CC 2013) single-pass on-the-fly sealing
// block-argument SSA builder (D1, D5, D10).

#include <bit>
#include <cstdint>
#include <cstring>
#include <span>

#include "substrate/prim/ir.hpp"

namespace v16::prim {

class graph_builder {
public:
    explicit graph_builder(prim_graph& g) noexcept : graph_(&g) {}

    [[nodiscard]] prim_graph& graph() noexcept { return *graph_; }
    [[nodiscard]] const prim_graph& graph() const noexcept { return *graph_; }
    [[nodiscard]] uint32_t active_block() const noexcept { return active_bb_; }
    [[nodiscard]] prim_loc loc() const noexcept { return loc_; }

    void set_block(uint32_t bb_id) noexcept {
        active_bb_ = bb_id;
        (void)graph_->ensure_block(bb_id);
    }

    void set_loc(uint32_t bc_offset, int32_t py_lineno) noexcept {
        loc_ = {bc_offset, py_lineno};
    }

    template <prim_val T>
    requires (scalar_val<T> || std::same_as<T, obj_ref>)
    [[nodiscard]] val<T> constant(T v, borrow_kind bk = borrow_kind::none) noexcept {
        val_slot slot{};
        if constexpr (std::same_as<T, bool>) slot.u64 = v ? 1ULL : 0ULL;
        else if constexpr (std::same_as<T, float>) slot.u64 = std::bit_cast<uint32_t>(v);
        else if constexpr (std::same_as<T, double>) slot.f64 = v;
        else if constexpr (std::same_as<T, obj_ref>) slot.obj_ref = v.raw;
        else if constexpr (std::is_signed_v<T>) slot.i64 = static_cast<int64_t>(v);
        else slot.u64 = static_cast<uint64_t>(v);
        return {emit_node(prim_op::constant, rep_of<T>(),
                          graph_->intern_const(slot, rep_of<T>()), UINT32_MAX, 0u,
                          static_cast<uint8_t>(const_kind::literal), static_cast<uint8_t>(bk))};
    }

    [[nodiscard]] val<exact_acc> constant_exact(const uint64_t limbs[8]) noexcept {
        val_slot slot{};
        std::memcpy(slot.exact_limbs, limbs, sizeof(slot.exact_limbs));
        return {emit_node(prim_op::constant, val_rep::exact_acc,
                          graph_->intern_const(slot, val_rep::exact_acc), UINT32_MAX, 0u,
                          static_cast<uint8_t>(const_kind::literal))};
    }

    template <scalar_val T>
    [[nodiscard]] val<T> unary(unary_kind kind, val<T> x,
                               ovf_policy pol = ovf_policy::wrap, uint16_t cp_id = 0) noexcept {
        return {emit_node(prim_op::unary, rep_of<T>(), x.id, UINT32_MAX, cp_id,
                          static_cast<uint8_t>(kind), static_cast<uint8_t>(pol))};
    }

    template <typename T>
    requires (scalar_val<T> || std::same_as<T, exact_acc>)
    [[nodiscard]] val<T> binary(binary_kind kind, val<T> lhs, val<T> rhs,
                                ovf_policy pol = ovf_policy::wrap, uint16_t cp_id = 0) noexcept {
        return {emit_node(prim_op::binary, rep_of<T>(), lhs.id, rhs.id, cp_id,
                          static_cast<uint8_t>(kind), static_cast<uint8_t>(pol))};
    }

    template <scalar_val T>
    [[nodiscard]] val<T> divmod_floor(divmod_kind kind, val<T> lhs, val<T> rhs,
                                      uint16_t cp_id) noexcept {
        return {emit_node(prim_op::divmod_floor, rep_of<T>(), lhs.id, rhs.id, cp_id,
                          static_cast<uint8_t>(kind),
                          static_cast<uint8_t>(ovf_policy::deopt_on_zero_or_neg))};
    }

    template <typename T>
    requires (scalar_val<T> || std::same_as<T, obj_ref>)
    [[nodiscard]] val<bool> compare(cmp_pred pred, val<T> lhs, val<T> rhs) noexcept {
        return {emit_node(prim_op::compare, val_rep::bool_, lhs.id, rhs.id, 0u,
                          static_cast<uint8_t>(pred), static_cast<uint8_t>(rep_of<T>()))};
    }

    template <prim_val T>
    [[nodiscard]] val<T> select(val<bool> cond, val<T> t_val, val<T> f_val) noexcept {
        prim_node n{};
        n.op  = static_cast<uint8_t>(prim_op::select);
        n.rep = rep_of<T>();
        pack_node_aux_u32(n, cond.id);
        n.lhs = t_val.id;
        n.rhs = f_val.id;
        return {graph_->emit_inst(active_bb_, n, loc_)};
    }

    template <prim_val Dst, prim_val Src>
    [[nodiscard]] val<Dst> cast(cast_kind kind, val<Src> x, uint16_t cp_id = 0) noexcept {
        return {emit_node(prim_op::cast, rep_of<Dst>(), x.id, UINT32_MAX, cp_id,
                          static_cast<uint8_t>(kind), static_cast<uint8_t>(rep_of<Src>()))};
    }

    template <scalar_val T>
    [[nodiscard]] val<T> unbox(val<obj_ref> obj, uint16_t cp_id) noexcept {
        const uint32_t id = emit_node(prim_op::unbox, rep_of<T>(), obj.id, UINT32_MAX, cp_id);
        if (id != UINT32_MAX) (void)graph_->rep_pairs.push_back(rep_pair{obj.id, id});
        return {id};
    }

    template <typename T>
    requires (scalar_val<T> || std::same_as<T, exact_acc>)
    [[nodiscard]] val<obj_ref> box(val<T> v) noexcept {
        return {emit_node(prim_op::box, val_rep::obj_ref, v.id, UINT32_MAX, 0u, 0u,
                          static_cast<uint8_t>(rep_of<T>()))};
    }

    void depend_watch(uint32_t watch_tok) noexcept {
        (void)emit_node(prim_op::depend_watch, val_rep::void_, watch_tok);
    }

    void guard_pred(val<bool> cond, uint16_t cp_id) noexcept {
        (void)emit_node(prim_op::guard_pred, val_rep::void_, cond.id, UINT32_MAX, cp_id);
    }

    void guard_epoch(val<obj_ref> base, uint16_t desc_id, uint32_t exp_epoch_const,
                     uint16_t cp_id) noexcept {
        (void)emit_node(prim_op::guard_epoch, val_rep::void_, base.id, exp_epoch_const, cp_id,
                        static_cast<uint8_t>(epoch_rhs_kind::imm_u32), 0u, desc_id);
    }

    void guard_epoch(val<obj_ref> base, uint16_t desc_id, val<uint64_t> exp_epoch,
                     uint16_t cp_id) noexcept {
        (void)emit_node(prim_op::guard_epoch, val_rep::void_, base.id, exp_epoch.id, cp_id,
                        static_cast<uint8_t>(epoch_rhs_kind::ssa_u64), 0u, desc_id);
    }

    template <prim_val T>
    [[nodiscard]] val<T> load_field(val<obj_ref> base, uint16_t desc_id,
                                    mem_order ord = mem_order::plain,
                                    val<locked_tok> tok = {}) noexcept {
        return {emit_node(prim_op::load_field, rep_of<T>(), base.id, tok.id, desc_id, 0u,
                          static_cast<uint8_t>(ord))};
    }

    template <prim_val T>
    void store_field(val<obj_ref> base, uint16_t desc_id, val<T> v,
                     mem_order ord = mem_order::plain, val<locked_tok> tok = {}) noexcept {
        const uint32_t pair[2] = {v.id, tok.id};
        const uint32_t rhs = tok.valid() ? graph_->append_args(pair) : v.id;
        (void)emit_node(prim_op::store_field, val_rep::void_, base.id, rhs, desc_id, 0u,
                        static_cast<uint8_t>(ord), tok.valid() ? 2u : 0u);
    }

    template <prim_val T>
    [[nodiscard]] val<T> load_indexed(val<any_rep> base, val<any_rep> idx, uint16_t desc_id,
                                      mem_order ord = mem_order::plain,
                                      val<locked_tok> tok = {}) noexcept {
        const uint32_t pair[2] = {idx.id, tok.id};
        const uint32_t rhs = tok.valid() ? graph_->append_args(pair) : idx.id;
        return {emit_node(prim_op::load_indexed, rep_of<T>(), base.id, rhs, desc_id, 0u,
                          static_cast<uint8_t>(ord), tok.valid() ? 2u : 0u)};
    }

    template <prim_val T>
    void store_indexed(val<any_rep> base, val<any_rep> idx, uint16_t desc_id, val<T> v,
                       mem_order ord = mem_order::plain, val<locked_tok> tok = {}) noexcept {
        const uint32_t triple[3] = {idx.id, v.id, tok.id};
        const uint16_t cnt = tok.valid() ? 3u : 2u;
        (void)emit_node(prim_op::store_indexed, val_rep::void_, base.id,
                        graph_->append_args({triple, cnt}), desc_id, 0u,
                        static_cast<uint8_t>(ord), cnt);
    }

    [[nodiscard]] val<obj_ref> alloc_virt(uint16_t shape_id,
                                          std::span<const val<any_rep>> slots) noexcept;
    [[nodiscard]] val<obj_ref> commit_virt(val<obj_ref> vref, uint16_t ctor_id,
                                           std::span<const val<any_rep>> fields) noexcept;

    [[nodiscard]] val<obj_ref> retain_ref(val<obj_ref> v) noexcept {
        return {emit_node(prim_op::retain_ref, val_rep::obj_ref, v.id)};
    }

    void release_ref(val<obj_ref> v) noexcept {
        (void)emit_node(prim_op::release_ref, val_rep::void_, v.id);
    }

    [[nodiscard]] val<obj_ref> borrow_pin(val<obj_ref> v, val<obj_ref> owner = {},
                                          borrow_subop sub = borrow_subop::anchor,
                                          borrow_kind bk = borrow_kind::none) noexcept {
        return {emit_node(prim_op::borrow_pin, val_rep::obj_ref, v.id, owner.id, 0u,
                          static_cast<uint8_t>(sub), static_cast<uint8_t>(bk))};
    }

    [[nodiscard]] val<locked_tok> critical_enter(val<obj_ref> a, val<obj_ref> opt_b,
                                                 uint16_t cs_slot) noexcept {
        return {emit_node(prim_op::critical_enter, val_rep::locked_tok, a.id, opt_b.id, cs_slot)};
    }

    void critical_exit(val<locked_tok> tok) noexcept {
        (void)emit_node(prim_op::critical_exit, val_rep::void_, tok.id);
    }

    void region_branch(val<bool> cond, uint32_t t_bb, uint32_t f_bb,
                       std::span<const val<any_rep>> t_args = {},
                       std::span<const val<any_rep>> f_args = {}) noexcept;
    void region_jump(uint32_t target_bb, std::span<const val<any_rep>> args = {}) noexcept;
    void emit_return(std::span<const val<any_rep>> ret_vals = {}) noexcept {
        region_jump(PRIM_RETURN_BB, ret_vals);
    }

    template <typename T>
    requires (std::same_as<T, void> || prim_val<T>)
    [[nodiscard]] val<T> call_direct(uint32_t target_id, std::span<const val<any_rep>> args,
                                     uint16_t cp_id = 0) noexcept {
        return {emit_call_raw(prim_op::call_direct, rep_of<T>(), 0u, target_id, args, cp_id)};
    }

    template <typename T>
    requires (std::same_as<T, void> || prim_val<T>)
    [[nodiscard]] val<T> call_frame_pure(uint64_t fn_addr, pure_call_eff eff,
                                         std::span<const val<any_rep>> args,
                                         uint16_t cp_id = 0) noexcept {
        val_slot s{};
        s.u64 = fn_addr;
        return {emit_call_raw(prim_op::call_frame_pure, rep_of<T>(), static_cast<uint8_t>(eff),
                              graph_->intern_const(s, val_rep::u64), args, cp_id)};
    }

    void safepoint_poll(uint16_t cp_id) noexcept {
        (void)emit_node(prim_op::safepoint_poll, val_rep::void_, UINT32_MAX, UINT32_MAX, cp_id);
    }

    void deopt_continue(uint16_t cp_id, uint8_t fault = V16_FAULT_NONE) noexcept {
        (void)emit_node(prim_op::deopt_continue, val_rep::void_, UINT32_MAX, UINT32_MAX,
                        cp_id, fault);
    }

    [[nodiscard]] val<span_view> span_acquire(val<obj_ref> owner, uint8_t stream_slot,
                                              uint16_t elem_spec, uint16_t cp_id) noexcept {
        return {emit_node(prim_op::span_acquire, val_rep::span_view, owner.id, UINT32_MAX,
                          cp_id, stream_slot, 0u, elem_spec)};
    }

    void span_release(val<span_view> tok) noexcept {
        (void)emit_node(prim_op::span_release, val_rep::void_, tok.id);
    }

    template <typename T>
    requires (std::same_as<T, void> || prim_val<T>)
    [[nodiscard]] val<T> stream_kernel(uint16_t dag_id, std::span<const val<any_rep>> ins,
                                       val<span_view> out = {}) noexcept {
        return {emit_stream_raw(rep_of<T>(), dag_id, ins, out.id)};
    }

private:
    /// Construct and emit a prim_node into active_bb_ at the current source location.
    [[nodiscard]] uint32_t emit_node(prim_op op, val_rep rep, uint32_t lhs = UINT32_MAX,
                                     uint32_t rhs = UINT32_MAX, uint16_t aux = 0u,
                                     uint8_t sub = 0u, uint8_t pol = 0u,
                                     uint16_t ex = 0u) noexcept {
        prim_node n{static_cast<uint8_t>(op), rep, sub, pol, aux, ex, lhs, rhs};
        return graph_->emit_inst(active_bb_, n, loc_);
    }

    [[nodiscard]] uint32_t emit_call_raw(prim_op op, val_rep rep, uint8_t subop,
                                         uint32_t target_or_const,
                                         std::span<const val<any_rep>> args,
                                         uint16_t cp_id) noexcept;
    [[nodiscard]] uint32_t emit_stream_raw(val_rep rep, uint16_t dag_id,
                                           std::span<const val<any_rep>> ins,
                                           uint32_t out_id) noexcept;

    prim_graph* graph_     = nullptr;
    uint32_t    active_bb_ = 0;
    prim_loc    loc_{0, V16_NO_LINE};
};

// Braun et al. (CC 2013) single-pass on-the-fly block-argument SSA builder.
class slot_ssa_builder {
public:
    explicit slot_ssa_builder(prim_graph& graph, uint16_t local_count,
                              uint16_t eval_cap = 64) noexcept;

    [[nodiscard]] graph_builder& emit() noexcept { return builder_; }
    [[nodiscard]] const graph_builder& emit() const noexcept { return builder_; }

    val<any_rep> bind_entry_param(uint16_t slot_idx, val_rep rep,
                                  borrow_kind bk = borrow_kind::call_arg) noexcept;
    void set_loc(uint32_t bc_offset, int32_t py_lineno) noexcept;
    void set_entry_eval_depth(uint32_t bb_id, uint16_t depth) noexcept;
    void begin_block(uint32_t bb_id) noexcept;
    void seal_block(uint32_t bb_id) noexcept;

    val<any_rep> read_local(uint32_t bb_id, uint16_t slot_idx, val_rep rep) noexcept;
    val<obj_ref> load_and_clear_local(uint32_t bb_id, uint16_t slot_idx) noexcept;
    void write_local(uint32_t bb_id, uint16_t slot_idx, val<any_rep> v,
                     uint8_t ev_flags = LOCAL_EV_NONE) noexcept;
    void delete_local(uint32_t bb_id, uint16_t slot_idx) noexcept;

    void push_eval(uint32_t bb_id, val<any_rep> v) noexcept;
    val<any_rep> pop_eval(uint32_t bb_id) noexcept;
    [[nodiscard]] uint16_t eval_depth(uint32_t bb_id) const noexcept;
    [[nodiscard]] uint32_t lookup_slot(uint32_t bb_id, uint16_t slot_idx, val_rep rep) noexcept;
    [[nodiscard]] uint32_t resolve_alias(uint32_t id) const noexcept;

    void emit_branch(val<bool> cond, uint32_t t_bb, uint32_t f_bb) noexcept;
    void emit_jump(uint32_t target_bb) noexcept;
    void emit_return(std::span<const val<any_rep>> ret_vals = {}) noexcept;

    [[nodiscard]] bool finalize() noexcept;

private:
    struct incomplete_param {
        uint32_t bb_id    = 0;
        uint16_t slot_idx = 0;
        uint16_t pad      = 0;
        uint32_t param_id = UINT32_MAX;
    };

    [[nodiscard]] bool ensure_block_state(uint32_t bb_id) noexcept;
    [[nodiscard]] bool record_alias(uint32_t old_id, uint32_t new_id) noexcept;
    [[nodiscard]] uint32_t unbound_sentinel(val_rep rep) noexcept;
    [[nodiscard]] uint32_t make_block_param(uint32_t bb_id, val_rep rep,
                                            borrow_kind bk = borrow_kind::none) noexcept;
    [[nodiscard]] uint32_t coerce_edge_val(uint32_t succ_bb, uint32_t in_edge_idx,
                                           uint32_t val_id, val_rep target_rep) noexcept;
    [[nodiscard]] uint32_t lookup_via_preds(uint32_t bb_id, uint16_t slot_idx,
                                            val_rep rep) noexcept;
    [[nodiscard]] uint32_t fill_param_operands(uint32_t bb_id, uint16_t slot_idx,
                                               uint32_t param_id) noexcept;
    [[nodiscard]] uint32_t try_remove_trivial_param(uint32_t bb_id, uint32_t param_id) noexcept;
    void append_local_event(uint32_t bb_id, uint16_t slot_idx, local_op op,
                            uint32_t ssa_val_id, uint8_t flags,
                            uint32_t at_pc = UINT32_MAX) noexcept;
    void propagate_eval_stack(uint32_t target_bb, uint16_t depth) noexcept;

    prim_graph*                            graph_          = nullptr;
    graph_builder                          builder_;
    uint16_t                               local_count_    = 0;
    uint16_t                               eval_cap_       = 0;
    uint32_t                               total_slots_    = 0;
    uint32_t                               tracked_blocks_ = 0;
    uint32_t                               unbound_ids_[V16_REP_COUNT]{};
    bool                                   stack_mismatch_ = false;
    substrate::arena_vec<uint32_t>         defs_;
    substrate::arena_vec<incomplete_param> incomplete_;
    substrate::arena_vec<uint16_t>         eval_depth_;
    substrate::arena_vec<uint8_t>          eval_seeded_;
    substrate::arena_vec<uint32_t>         alias_next_;
    substrate::arena_vec<uint32_t>         alias_retired_;
};

} // namespace v16::prim
