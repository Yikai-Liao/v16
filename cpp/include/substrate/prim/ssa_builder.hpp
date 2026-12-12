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
        if constexpr (std::same_as<T, bool>) {
            slot.u64 = v ? 1ULL : 0ULL;
        } else if constexpr (std::same_as<T, float>) {
            slot.u64 = static_cast<uint64_t>(std::bit_cast<uint32_t>(v));
        } else if constexpr (std::same_as<T, double>) {
            slot.f64 = v;
        } else if constexpr (std::same_as<T, obj_ref>) {
            slot.obj_ref = v.raw;
        } else if constexpr (std::is_signed_v<T>) {
            slot.i64 = static_cast<int64_t>(v);
        } else {
            slot.u64 = static_cast<uint64_t>(v);
        }
        const uint32_t cidx = graph_->intern_const(slot, rep_of<T>());
        prim_node n{};
        n.op = static_cast<uint8_t>(prim_op::constant);
        n.rep = rep_of<T>();
        n.subop = static_cast<uint8_t>(const_kind::literal);
        n.policy = static_cast<uint8_t>(bk);
        n.lhs = cidx;
        return {graph_->emit_inst(active_bb_, n, loc_)};
    }

    [[nodiscard]] val<exact_acc> constant_exact(const uint64_t limbs[8]) noexcept {
        val_slot slot{};
        std::memcpy(slot.exact_limbs, limbs, sizeof(slot.exact_limbs));
        const uint32_t cidx = graph_->intern_const(slot, val_rep::exact_acc);
        prim_node n{};
        n.op = static_cast<uint8_t>(prim_op::constant);
        n.rep = val_rep::exact_acc;
        n.subop = static_cast<uint8_t>(const_kind::literal);
        n.lhs = cidx;
        return {graph_->emit_inst(active_bb_, n, loc_)};
    }

    template <scalar_val T>
    [[nodiscard]] val<T> unary(unary_kind kind,
                               val<T> x,
                               ovf_policy pol = ovf_policy::wrap,
                               uint16_t cp_id = 0) noexcept {
        prim_node n{};
        n.op = static_cast<uint8_t>(prim_op::unary);
        n.rep = rep_of<T>();
        n.subop = static_cast<uint8_t>(kind);
        n.policy = static_cast<uint8_t>(pol);
        n.aux_id = cp_id;
        n.lhs = x.id;
        return {graph_->emit_inst(active_bb_, n, loc_)};
    }

    template <typename T>
    requires (scalar_val<T> || std::same_as<T, exact_acc>)
    [[nodiscard]] val<T> binary(binary_kind kind,
                                val<T> lhs,
                                val<T> rhs,
                                ovf_policy pol = ovf_policy::wrap,
                                uint16_t cp_id = 0) noexcept {
        prim_node n{};
        n.op = static_cast<uint8_t>(prim_op::binary);
        n.rep = rep_of<T>();
        n.subop = static_cast<uint8_t>(kind);
        n.policy = static_cast<uint8_t>(pol);
        n.aux_id = cp_id;
        n.lhs = lhs.id;
        n.rhs = rhs.id;
        return {graph_->emit_inst(active_bb_, n, loc_)};
    }

    template <scalar_val T>
    [[nodiscard]] val<T> divmod_floor(divmod_kind kind,
                                      val<T> lhs,
                                      val<T> rhs,
                                      uint16_t cp_id) noexcept {
        prim_node n{};
        n.op = static_cast<uint8_t>(prim_op::divmod_floor);
        n.rep = rep_of<T>();
        n.subop = static_cast<uint8_t>(kind);
        n.policy = static_cast<uint8_t>(ovf_policy::deopt_on_zero_or_neg);
        n.aux_id = cp_id;
        n.lhs = lhs.id;
        n.rhs = rhs.id;
        return {graph_->emit_inst(active_bb_, n, loc_)};
    }

    template <typename T>
    requires (scalar_val<T> || std::same_as<T, obj_ref>)
    [[nodiscard]] val<bool> compare(cmp_pred pred, val<T> lhs, val<T> rhs) noexcept {
        prim_node n{};
        n.op = static_cast<uint8_t>(prim_op::compare);
        n.rep = val_rep::bool_;
        n.subop = static_cast<uint8_t>(pred);
        n.policy = static_cast<uint8_t>(rep_of<T>());
        n.lhs = lhs.id;
        n.rhs = rhs.id;
        return {graph_->emit_inst(active_bb_, n, loc_)};
    }

    template <prim_val T>
    [[nodiscard]] val<T> select(val<bool> cond, val<T> t_val, val<T> f_val) noexcept {
        prim_node n{};
        n.op = static_cast<uint8_t>(prim_op::select);
        n.rep = rep_of<T>();
        pack_node_aux_u32(n, cond.id);
        n.lhs = t_val.id;
        n.rhs = f_val.id;
        return {graph_->emit_inst(active_bb_, n, loc_)};
    }

    template <prim_val Dst, prim_val Src>
    [[nodiscard]] val<Dst> cast(cast_kind kind, val<Src> x, uint16_t cp_id = 0) noexcept {
        prim_node n{};
        n.op = static_cast<uint8_t>(prim_op::cast);
        n.rep = rep_of<Dst>();
        n.subop = static_cast<uint8_t>(kind);
        n.policy = static_cast<uint8_t>(rep_of<Src>());
        n.aux_id = cp_id;
        n.lhs = x.id;
        return {graph_->emit_inst(active_bb_, n, loc_)};
    }

    template <scalar_val T>
    [[nodiscard]] val<T> unbox(val<obj_ref> obj, uint16_t cp_id) noexcept {
        prim_node n{};
        n.op = static_cast<uint8_t>(prim_op::unbox);
        n.rep = rep_of<T>();
        n.aux_id = cp_id;
        n.lhs = obj.id;
        const uint32_t id = graph_->emit_inst(active_bb_, n, loc_);
        if (id != UINT32_MAX) {
            (void)graph_->rep_pairs.push_back(rep_pair{obj.id, id});
        }
        return {id};
    }

    template <typename T>
    requires (scalar_val<T> || std::same_as<T, exact_acc>)
    [[nodiscard]] val<obj_ref> box(val<T> v) noexcept {
        prim_node n{};
        n.op = static_cast<uint8_t>(prim_op::box);
        n.rep = val_rep::obj_ref;
        n.policy = static_cast<uint8_t>(rep_of<T>());
        n.lhs = v.id;
        return {graph_->emit_inst(active_bb_, n, loc_)};
    }

    void depend_watch(uint32_t watch_tok) noexcept {
        prim_node n{};
        n.op = static_cast<uint8_t>(prim_op::depend_watch);
        n.rep = val_rep::void_;
        n.lhs = watch_tok;
        (void)graph_->emit_inst(active_bb_, n, loc_);
    }

    void guard_pred(val<bool> cond, uint16_t cp_id) noexcept {
        prim_node n{};
        n.op = static_cast<uint8_t>(prim_op::guard_pred);
        n.rep = val_rep::void_;
        n.aux_id = cp_id;
        n.lhs = cond.id;
        (void)graph_->emit_inst(active_bb_, n, loc_);
    }

    void guard_epoch(val<obj_ref> base,
                     uint16_t desc_id,
                     uint32_t exp_epoch_const,
                     uint16_t cp_id) noexcept {
        prim_node n{};
        n.op = static_cast<uint8_t>(prim_op::guard_epoch);
        n.rep = val_rep::void_;
        n.subop = static_cast<uint8_t>(epoch_rhs_kind::imm_u32);
        n.aux_id = cp_id;
        n.extra_u16 = desc_id;
        n.lhs = base.id;
        n.rhs = exp_epoch_const;
        (void)graph_->emit_inst(active_bb_, n, loc_);
    }

    void guard_epoch(val<obj_ref> base,
                     uint16_t desc_id,
                     val<uint64_t> exp_epoch,
                     uint16_t cp_id) noexcept {
        prim_node n{};
        n.op = static_cast<uint8_t>(prim_op::guard_epoch);
        n.rep = val_rep::void_;
        n.subop = static_cast<uint8_t>(epoch_rhs_kind::ssa_u64);
        n.aux_id = cp_id;
        n.extra_u16 = desc_id;
        n.lhs = base.id;
        n.rhs = exp_epoch.id;
        (void)graph_->emit_inst(active_bb_, n, loc_);
    }

    template <prim_val T>
    [[nodiscard]] val<T> load_field(val<obj_ref> base,
                                    uint16_t desc_id,
                                    mem_order ord = mem_order::plain,
                                    val<locked_tok> tok = {}) noexcept {
        prim_node n{};
        n.op = static_cast<uint8_t>(prim_op::load_field);
        n.rep = rep_of<T>();
        n.policy = static_cast<uint8_t>(ord);
        n.aux_id = desc_id;
        n.lhs = base.id;
        n.rhs = tok.id;
        return {graph_->emit_inst(active_bb_, n, loc_)};
    }

    template <prim_val T>
    void store_field(val<obj_ref> base,
                     uint16_t desc_id,
                     val<T> v,
                     mem_order ord = mem_order::plain,
                     val<locked_tok> tok = {}) noexcept {
        prim_node n{};
        n.op = static_cast<uint8_t>(prim_op::store_field);
        n.rep = val_rep::void_;
        n.policy = static_cast<uint8_t>(ord);
        n.aux_id = desc_id;
        n.lhs = base.id;
        if (tok.valid()) {
            const uint32_t pair[2] = {v.id, tok.id};
            n.extra_u16 = 2u;
            n.rhs = graph_->append_args(pair);
        } else {
            n.extra_u16 = 0u;
            n.rhs = v.id;
        }
        (void)graph_->emit_inst(active_bb_, n, loc_);
    }

    template <prim_val T>
    [[nodiscard]] val<T> load_indexed(val<any_rep> base,
                                      val<any_rep> idx,
                                      uint16_t desc_id,
                                      mem_order ord = mem_order::plain,
                                      val<locked_tok> tok = {}) noexcept {
        prim_node n{};
        n.op = static_cast<uint8_t>(prim_op::load_indexed);
        n.rep = rep_of<T>();
        n.policy = static_cast<uint8_t>(ord);
        n.aux_id = desc_id;
        n.lhs = base.id;
        if (tok.valid()) {
            const uint32_t pair[2] = {idx.id, tok.id};
            n.extra_u16 = 2u;
            n.rhs = graph_->append_args(pair);
        } else {
            n.extra_u16 = 0u;
            n.rhs = idx.id;
        }
        return {graph_->emit_inst(active_bb_, n, loc_)};
    }

    template <prim_val T>
    void store_indexed(val<any_rep> base,
                       val<any_rep> idx,
                       uint16_t desc_id,
                       val<T> v,
                       mem_order ord = mem_order::plain,
                       val<locked_tok> tok = {}) noexcept {
        prim_node n{};
        n.op = static_cast<uint8_t>(prim_op::store_indexed);
        n.rep = val_rep::void_;
        n.policy = static_cast<uint8_t>(ord);
        n.aux_id = desc_id;
        n.lhs = base.id;
        if (tok.valid()) {
            const uint32_t triple[3] = {idx.id, v.id, tok.id};
            n.extra_u16 = 3u;
            n.rhs = graph_->append_args(triple);
        } else {
            const uint32_t pair[2] = {idx.id, v.id};
            n.extra_u16 = 2u;
            n.rhs = graph_->append_args(pair);
        }
        (void)graph_->emit_inst(active_bb_, n, loc_);
    }

    [[nodiscard]] val<obj_ref> alloc_virt(uint16_t shape_id,
                                          std::span<const val<any_rep>> slots) noexcept;

    [[nodiscard]] val<obj_ref> commit_virt(val<obj_ref> vref,
                                           uint16_t ctor_id,
                                           std::span<const val<any_rep>> fields) noexcept;

    [[nodiscard]] val<obj_ref> retain_ref(val<obj_ref> v) noexcept {
        prim_node n{};
        n.op = static_cast<uint8_t>(prim_op::retain_ref);
        n.rep = val_rep::obj_ref;
        n.lhs = v.id;
        return {graph_->emit_inst(active_bb_, n, loc_)};
    }

    void release_ref(val<obj_ref> v) noexcept {
        prim_node n{};
        n.op = static_cast<uint8_t>(prim_op::release_ref);
        n.rep = val_rep::void_;
        n.lhs = v.id;
        (void)graph_->emit_inst(active_bb_, n, loc_);
    }

    [[nodiscard]] val<obj_ref> borrow_pin(val<obj_ref> v,
                                          val<obj_ref> owner = {},
                                          borrow_subop sub = borrow_subop::anchor,
                                          borrow_kind bk = borrow_kind::none) noexcept {
        prim_node n{};
        n.op = static_cast<uint8_t>(prim_op::borrow_pin);
        n.rep = val_rep::obj_ref;
        n.subop = static_cast<uint8_t>(sub);
        n.policy = static_cast<uint8_t>(bk);
        n.lhs = v.id;
        n.rhs = owner.id;
        return {graph_->emit_inst(active_bb_, n, loc_)};
    }

    [[nodiscard]] val<locked_tok> critical_enter(val<obj_ref> a,
                                                 val<obj_ref> opt_b,
                                                 uint16_t cs_slot) noexcept {
        prim_node n{};
        n.op = static_cast<uint8_t>(prim_op::critical_enter);
        n.rep = val_rep::locked_tok;
        n.aux_id = cs_slot;
        n.lhs = a.id;
        n.rhs = opt_b.id;
        return {graph_->emit_inst(active_bb_, n, loc_)};
    }

    void critical_exit(val<locked_tok> tok) noexcept {
        prim_node n{};
        n.op = static_cast<uint8_t>(prim_op::critical_exit);
        n.rep = val_rep::void_;
        n.lhs = tok.id;
        (void)graph_->emit_inst(active_bb_, n, loc_);
    }

    void region_branch(val<bool> cond,
                       uint32_t t_bb,
                       uint32_t f_bb,
                       std::span<const val<any_rep>> t_args = {},
                       std::span<const val<any_rep>> f_args = {}) noexcept;

    void region_jump(uint32_t target_bb,
                     std::span<const val<any_rep>> args = {}) noexcept;

    void emit_return(std::span<const val<any_rep>> ret_vals = {}) noexcept {
        region_jump(PRIM_RETURN_BB, ret_vals);
    }

    template <typename T>
    requires (std::same_as<T, void> || prim_val<T>)
    [[nodiscard]] val<T> call_direct(uint32_t target_id,
                                     std::span<const val<any_rep>> args,
                                     uint16_t cp_id = 0) noexcept {
        return {emit_call_raw(prim_op::call_direct, rep_of<T>(), 0u, target_id, args, cp_id)};
    }

    template <typename T>
    requires (std::same_as<T, void> || prim_val<T>)
    [[nodiscard]] val<T> call_frame_pure(uint64_t fn_addr,
                                         pure_call_eff eff,
                                         std::span<const val<any_rep>> args,
                                         uint16_t cp_id = 0) noexcept {
        val_slot s{};
        s.u64 = fn_addr;
        const uint32_t cidx = graph_->intern_const(s, val_rep::u64);
        return {emit_call_raw(
            prim_op::call_frame_pure, rep_of<T>(), static_cast<uint8_t>(eff), cidx, args, cp_id)};
    }

    void safepoint_poll(uint16_t cp_id) noexcept {
        prim_node n{};
        n.op = static_cast<uint8_t>(prim_op::safepoint_poll);
        n.rep = val_rep::void_;
        n.aux_id = cp_id;
        (void)graph_->emit_inst(active_bb_, n, loc_);
    }

    void deopt_continue(uint16_t cp_id, uint8_t fault = V16_FAULT_NONE) noexcept {
        prim_node n{};
        n.op = static_cast<uint8_t>(prim_op::deopt_continue);
        n.rep = val_rep::void_;
        n.subop = fault;
        n.aux_id = cp_id;
        (void)graph_->emit_inst(active_bb_, n, loc_);
    }

    [[nodiscard]] val<span_view> span_acquire(val<obj_ref> owner,
                                              uint8_t stream_slot,
                                              uint16_t elem_spec,
                                              uint16_t cp_id) noexcept {
        prim_node n{};
        n.op = static_cast<uint8_t>(prim_op::span_acquire);
        n.rep = val_rep::span_view;
        n.subop = stream_slot;
        n.aux_id = cp_id;
        n.extra_u16 = elem_spec;
        n.lhs = owner.id;
        return {graph_->emit_inst(active_bb_, n, loc_)};
    }

    void span_release(val<span_view> tok) noexcept {
        prim_node n{};
        n.op = static_cast<uint8_t>(prim_op::span_release);
        n.rep = val_rep::void_;
        n.lhs = tok.id;
        (void)graph_->emit_inst(active_bb_, n, loc_);
    }

    template <typename T>
    requires (std::same_as<T, void> || prim_val<T>)
    [[nodiscard]] val<T> stream_kernel(uint16_t dag_id,
                                       std::span<const val<any_rep>> ins,
                                       val<span_view> out = {}) noexcept {
        return {emit_stream_raw(rep_of<T>(), dag_id, ins, out.id)};
    }

private:
    [[nodiscard]] uint32_t emit_call_raw(prim_op op,
                                         val_rep rep,
                                         uint8_t subop,
                                         uint32_t target_or_const,
                                         std::span<const val<any_rep>> args,
                                         uint16_t cp_id) noexcept;

    [[nodiscard]] uint32_t emit_stream_raw(val_rep rep,
                                           uint16_t dag_id,
                                           std::span<const val<any_rep>> ins,
                                           uint32_t out_id) noexcept;

    prim_graph* graph_     = nullptr;
    uint32_t    active_bb_ = 0;
    prim_loc    loc_{0, V16_NO_LINE};
};

// Braun et al. (CC 2013) single-pass on-the-fly block-argument SSA builder.
class slot_ssa_builder {
public:
    explicit slot_ssa_builder(prim_graph& graph,
                              uint16_t local_count,
                              uint16_t eval_cap = 64) noexcept;

    [[nodiscard]] graph_builder& emit() noexcept { return builder_; }
    [[nodiscard]] const graph_builder& emit() const noexcept { return builder_; }

    val<any_rep> bind_entry_param(uint16_t slot_idx,
                                  val_rep rep,
                                  borrow_kind bk = borrow_kind::call_arg) noexcept;

    void set_loc(uint32_t bc_offset, int32_t py_lineno) noexcept;
    void set_entry_eval_depth(uint32_t bb_id, uint16_t depth) noexcept;
    void begin_block(uint32_t bb_id) noexcept;
    void seal_block(uint32_t bb_id) noexcept;

    val<any_rep> read_local(uint32_t bb_id, uint16_t slot_idx, val_rep rep) noexcept;
    val<obj_ref> load_and_clear_local(uint32_t bb_id, uint16_t slot_idx) noexcept;
    void write_local(uint32_t bb_id,
                     uint16_t slot_idx,
                     val<any_rep> v,
                     uint8_t ev_flags = LOCAL_EV_NONE) noexcept;
    void delete_local(uint32_t bb_id, uint16_t slot_idx) noexcept;

    void push_eval(uint32_t bb_id, val<any_rep> v) noexcept;
    val<any_rep> pop_eval(uint32_t bb_id) noexcept;
    [[nodiscard]] uint16_t eval_depth(uint32_t bb_id) const noexcept;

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
    [[nodiscard]] uint32_t resolve_alias(uint32_t id) const noexcept;
    [[nodiscard]] bool record_alias(uint32_t old_id, uint32_t new_id) noexcept;
    [[nodiscard]] uint32_t unbound_sentinel(val_rep rep) noexcept;
    [[nodiscard]] uint32_t make_block_param(uint32_t bb_id,
                                            val_rep rep,
                                            borrow_kind bk = borrow_kind::none) noexcept;
    [[nodiscard]] uint32_t coerce_edge_val(uint32_t succ_bb,
                                           uint32_t in_edge_idx,
                                           uint32_t val_id,
                                           val_rep target_rep) noexcept;
    [[nodiscard]] uint32_t lookup_slot(uint32_t bb_id,
                                       uint16_t slot_idx,
                                       val_rep rep) noexcept;
    [[nodiscard]] uint32_t lookup_via_preds(uint32_t bb_id,
                                            uint16_t slot_idx,
                                            val_rep rep) noexcept;
    [[nodiscard]] uint32_t fill_param_operands(uint32_t bb_id,
                                               uint16_t slot_idx,
                                               uint32_t param_id) noexcept;
    [[nodiscard]] uint32_t try_remove_trivial_param(uint32_t bb_id, uint32_t param_id) noexcept;
    void append_local_event(uint32_t bb_id,
                            uint16_t slot_idx,
                            local_op op,
                            uint32_t ssa_val_id,
                            uint8_t flags,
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
