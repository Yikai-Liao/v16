// SPDX-License-Identifier: MIT
#pragma once

// Typed 32-primitive emitter and Braun et al. (CC 2013) single-pass block-argument SSA builder.

#include <bit>
#include <cstdint>
#include <span>

#include "substrate/prim/ir.hpp"

namespace v16::prim {

class graph_builder {
    uint32_t put(
        prim_op  op,
        val_rep  r,
        uint32_t a   = 0,
        uint32_t b   = 0,
        uint8_t  s   = 0,
        uint8_t  p   = 0,
        uint16_t aux = 0,
        uint16_t ext = 0
    ) noexcept {
        return graph_->emit_inst(active_bb_, {uint8_t(op), r, s, p, aux, ext, a, b}, loc_);
    }

public:
    explicit graph_builder(prim_graph& g) noexcept : graph_(&g) {}

    [[nodiscard]] prim_graph&       graph() noexcept { return *graph_; }
    [[nodiscard]] const prim_graph& graph() const noexcept { return *graph_; }
    [[nodiscard]] uint32_t          active_block() const noexcept { return active_bb_; }
    [[nodiscard]] prim_loc          loc() const noexcept { return loc_; }

    void set_block(uint32_t bb) noexcept {
        active_bb_ = bb;
        (void)graph_->ensure_block(bb);
    }
    void set_loc(uint32_t bc, int32_t ln) noexcept { loc_ = {bc, ln}; }

    template<prim_val T>
        requires(scalar_val<T> || std::same_as<T, obj_ref>)
    [[nodiscard]] val<T> constant(T v, borrow_kind bk = borrow_kind::none) noexcept {
        val_slot s{};
        if constexpr (std::same_as<T, bool>)
            s.u64 = v ? 1ULL : 0ULL;
        else if constexpr (std::same_as<T, float>)
            s.u64 = std::bit_cast<uint32_t>(v);
        else if constexpr (std::same_as<T, double>)
            s.f64 = v;
        else if constexpr (std::same_as<T, obj_ref>)
            s.obj_ref = v.raw;
        else if constexpr (std::is_signed_v<T>)
            s.i64 = static_cast<int64_t>(v);
        else
            s.u64 = static_cast<uint64_t>(v);
        const uint32_t ci = graph_->intern_const(s, rep_of<T>());
        return {
            put(prim_op::constant, rep_of<T>(), ci, 0, uint8_t(const_kind::literal), uint8_t(bk))
        };
    }

    template<scalar_val T>
    [[nodiscard]] val<T> unary(
        unary_kind k, val<T> x, ovf_policy p = ovf_policy::wrap, uint16_t cp = 0
    ) noexcept {
        return {put(prim_op::unary, rep_of<T>(), x.id, 0, uint8_t(k), uint8_t(p), cp)};
    }

    template<typename T>
        requires(scalar_val<T> || std::same_as<T, exact_acc>)
    [[nodiscard]] val<T> binary(
        binary_kind k, val<T> l, val<T> r, ovf_policy p = ovf_policy::wrap, uint16_t cp = 0
    ) noexcept {
        return {put(prim_op::binary, rep_of<T>(), l.id, r.id, uint8_t(k), uint8_t(p), cp)};
    }

    template<scalar_val T>
    [[nodiscard]] val<T> divmod_floor(divmod_kind k, val<T> l, val<T> r, uint16_t cp) noexcept {
        const auto pol = uint8_t(ovf_policy::deopt_on_zero_or_neg);
        return {put(prim_op::divmod_floor, rep_of<T>(), l.id, r.id, uint8_t(k), pol, cp)};
    }

    template<typename T>
        requires(scalar_val<T> || std::same_as<T, obj_ref>)
    [[nodiscard]] val<bool> compare(cmp_pred pr, val<T> l, val<T> r) noexcept {
        return {
            put(prim_op::compare, val_rep::bool_, l.id, r.id, uint8_t(pr), uint8_t(rep_of<T>()))
        };
    }

    template<prim_val T>
    [[nodiscard]] val<T> select(val<bool> c, val<T> t, val<T> f) noexcept {
        return {put(
            prim_op::select, rep_of<T>(), t.id, f.id, 0, 0, uint16_t(c.id), uint16_t(c.id >> 16u)
        )};
    }

    template<prim_val Dst, prim_val Src>
    [[nodiscard]] val<Dst> cast(cast_kind k, val<Src> x, uint16_t cp = 0) noexcept {
        return {put(prim_op::cast, rep_of<Dst>(), x.id, 0, uint8_t(k), uint8_t(rep_of<Src>()), cp)};
    }

    template<scalar_val T>
    [[nodiscard]] val<T> unbox(val<obj_ref> obj, uint16_t cp) noexcept {
        const uint32_t id = put(prim_op::unbox, rep_of<T>(), obj.id, 0, 0, 0, cp);
        if (id != UINT32_MAX) (void)graph_->rep_pairs.push_back({obj.id, id});
        return {id};
    }

    template<typename T>
        requires(scalar_val<T> || std::same_as<T, exact_acc>)
    [[nodiscard]] val<obj_ref> box(val<T> v) noexcept {
        return {put(prim_op::box, val_rep::obj_ref, v.id, 0, 0, uint8_t(rep_of<T>()))};
    }

    void depend_watch(uint32_t tok) noexcept {
        (void)put(prim_op::depend_watch, val_rep::void_, tok);
    }
    void guard_pred(val<bool> c, uint16_t cp) noexcept {
        (void)put(prim_op::guard_pred, val_rep::void_, c.id, 0, 0, 0, cp);
    }
    void guard_epoch(val<obj_ref> b, uint16_t d, uint32_t exp, uint16_t cp) noexcept {
        (void)put(
            prim_op::guard_epoch,
            val_rep::void_,
            b.id,
            exp,
            uint8_t(epoch_rhs_kind::imm_u32),
            0,
            cp,
            d
        );
    }
    void guard_epoch(val<obj_ref> b, uint16_t d, val<uint64_t> exp, uint16_t cp) noexcept {
        (void)put(
            prim_op::guard_epoch,
            val_rep::void_,
            b.id,
            exp.id,
            uint8_t(epoch_rhs_kind::ssa_u64),
            0,
            cp,
            d
        );
    }

    template<prim_val T>
    [[nodiscard]] val<T> load_field(
        val<obj_ref> b, uint16_t d, mem_order o = mem_order::plain, val<locked_tok> t = {}
    ) noexcept {
        return {put(prim_op::load_field, rep_of<T>(), b.id, t.id, 0, uint8_t(o), d)};
    }

    template<prim_val T>
    void store_field(
        val<obj_ref> b, uint16_t d, val<T> v, mem_order o = mem_order::plain, val<locked_tok> t = {}
    ) noexcept {
        const uint32_t pair[2] = {v.id, t.id};
        const uint32_t rhs     = t.valid() ? graph_->append_args(pair) : v.id;
        (void)put(
            prim_op::store_field, val_rep::void_, b.id, rhs, 0, uint8_t(o), d, t.valid() ? 2u : 0u
        );
    }

    template<prim_val T>
    [[nodiscard]] val<T> load_indexed(
        val<any_rep>    b,
        val<any_rep>    i,
        uint16_t        d,
        mem_order       o = mem_order::plain,
        val<locked_tok> t = {}
    ) noexcept {
        const uint32_t pair[2] = {i.id, t.id};
        const uint32_t rhs     = t.valid() ? graph_->append_args(pair) : i.id;
        return {put(
            prim_op::load_indexed, rep_of<T>(), b.id, rhs, 0, uint8_t(o), d, t.valid() ? 2u : 0u
        )};
    }

    template<prim_val T>
    void store_indexed(
        val<any_rep>    b,
        val<any_rep>    i,
        uint16_t        d,
        val<T>          v,
        mem_order       o = mem_order::plain,
        val<locked_tok> t = {}
    ) noexcept {
        const uint32_t ids[3] = {i.id, v.id, t.id};
        const uint16_t cnt    = t.valid() ? 3u : 2u;
        (void)put(
            prim_op::store_indexed,
            val_rep::void_,
            b.id,
            graph_->append_args({ids, cnt}),
            0,
            uint8_t(o),
            d,
            cnt
        );
    }

    [[nodiscard]] val<obj_ref> alloc_virt(
        uint16_t shape_id, std::span<const val<any_rep>> slots
    ) noexcept;
    [[nodiscard]] val<obj_ref> commit_virt(
        val<obj_ref> vref, uint16_t ctor_id, std::span<const val<any_rep>> fields
    ) noexcept;

    [[nodiscard]] val<obj_ref> retain_ref(val<obj_ref> v) noexcept {
        return {put(prim_op::retain_ref, val_rep::obj_ref, v.id)};
    }
    void release_ref(val<obj_ref> v) noexcept {
        (void)put(prim_op::release_ref, val_rep::void_, v.id);
    }

    [[nodiscard]] val<obj_ref> borrow_pin(
        val<obj_ref> v,
        val<obj_ref> ow = {},
        borrow_subop s  = borrow_subop::anchor,
        borrow_kind  k  = borrow_kind::none
    ) noexcept {
        return {put(prim_op::borrow_pin, val_rep::obj_ref, v.id, ow.id, uint8_t(s), uint8_t(k))};
    }

    [[nodiscard]] val<locked_tok> critical_enter(
        val<obj_ref> a, val<obj_ref> b, uint16_t s
    ) noexcept {
        return {put(prim_op::critical_enter, val_rep::locked_tok, a.id, b.id, 0, 0, s)};
    }
    void critical_exit(val<locked_tok> tok) noexcept {
        (void)put(prim_op::critical_exit, val_rep::void_, tok.id);
    }

    void region_branch(
        val<bool>                     cond,
        uint32_t                      t_bb,
        uint32_t                      f_bb,
        std::span<const val<any_rep>> ta = {},
        std::span<const val<any_rep>> fa = {}
    ) noexcept;
    void region_jump(uint32_t target_bb, std::span<const val<any_rep>> args = {}) noexcept;
    void emit_return(std::span<const val<any_rep>> rv = {}) noexcept {
        region_jump(PRIM_RETURN_BB, rv);
    }

    template<typename T>
        requires(std::same_as<T, void> || prim_val<T>)
    [[nodiscard]] val<T> call_direct(
        uint32_t tgt, std::span<const val<any_rep>> args, uint16_t cp = 0
    ) noexcept {
        return {emit_call_raw(prim_op::call_direct, rep_of<T>(), 0u, tgt, args, cp)};
    }

    template<typename T>
        requires(std::same_as<T, void> || prim_val<T>)
    [[nodiscard]] val<T> call_frame_pure(
        uint64_t fn, pure_call_eff eff, std::span<const val<any_rep>> args, uint16_t cp = 0
    ) noexcept {
        const uint32_t ci = graph_->intern_const({.u64 = fn}, val_rep::u64);
        return {emit_call_raw(prim_op::call_frame_pure, rep_of<T>(), uint8_t(eff), ci, args, cp)};
    }

    void safepoint_poll(uint16_t cp) noexcept {
        (void)put(prim_op::safepoint_poll, val_rep::void_, 0, 0, 0, 0, cp);
    }
    void deopt_continue(uint16_t cp, uint8_t fk = V16_FAULT_NONE) noexcept {
        (void)put(prim_op::deopt_continue, val_rep::void_, 0, 0, fk, 0, cp);
    }

    [[nodiscard]] val<span_view> span_acquire(
        val<obj_ref> ow, uint8_t sl, uint16_t sp, uint16_t cp
    ) noexcept {
        return {put(prim_op::span_acquire, val_rep::span_view, ow.id, 0, sl, 0, cp, sp)};
    }
    void span_release(val<span_view> tok) noexcept {
        (void)put(prim_op::span_release, val_rep::void_, tok.id);
    }

    template<typename T>
        requires(std::same_as<T, void> || prim_val<T>)
    [[nodiscard]] val<T> stream_kernel(
        uint16_t dag, std::span<const val<any_rep>> ins, val<span_view> out = {}
    ) noexcept {
        return {emit_stream_raw(rep_of<T>(), dag, ins, out.id)};
    }

private:
    [[nodiscard]] uint32_t emit_call_raw(
        prim_op                       op,
        val_rep                       rep,
        uint8_t                       sub,
        uint32_t                      tgt,
        std::span<const val<any_rep>> args,
        uint16_t                      cp
    ) noexcept;
    [[nodiscard]] uint32_t emit_stream_raw(
        val_rep rep, uint16_t dag_id, std::span<const val<any_rep>> ins, uint32_t out_id
    ) noexcept;

    prim_graph* graph_     = nullptr;
    uint32_t    active_bb_ = 0;
    prim_loc    loc_{0, V16_NO_LINE};
};

class slot_ssa_builder {
public:
    explicit slot_ssa_builder(prim_graph& g, uint16_t locals, uint16_t eval_cap = 64) noexcept;

    [[nodiscard]] graph_builder&       emit() noexcept { return builder_; }
    [[nodiscard]] const graph_builder& emit() const noexcept { return builder_; }

    val<any_rep> bind_entry_param(
        uint16_t slot, val_rep rep, borrow_kind bk = borrow_kind::call_arg
    ) noexcept;
    void set_loc(uint32_t bc_offset, int32_t py_lineno) noexcept;
    void set_entry_eval_depth(uint32_t bb_id, uint16_t depth) noexcept;
    void begin_block(uint32_t bb_id) noexcept;
    void seal_block(uint32_t bb_id) noexcept;

    val<any_rep> read_local(uint32_t bb_id, uint16_t slot, val_rep rep) noexcept;
    val<obj_ref> load_and_clear_local(uint32_t bb_id, uint16_t slot) noexcept;
    void         write_local(
        uint32_t bb_id, uint16_t slot, val<any_rep> v, uint8_t fl = LOCAL_EV_NONE
    ) noexcept;
    void delete_local(uint32_t bb_id, uint16_t slot) noexcept;

    void                   push_eval(uint32_t bb_id, val<any_rep> v) noexcept;
    val<any_rep>           pop_eval(uint32_t bb_id) noexcept;
    [[nodiscard]] uint16_t eval_depth(uint32_t bb_id) const noexcept;

    void               emit_branch(val<bool> cond, uint32_t t_bb, uint32_t f_bb) noexcept;
    void               emit_jump(uint32_t target_bb) noexcept;
    void               emit_return(std::span<const val<any_rep>> ret_vals = {}) noexcept;
    [[nodiscard]] bool finalize() noexcept;

private:
    struct incomplete_param {
        uint32_t bb_id    = 0;
        uint16_t slot_idx = 0;
        uint16_t pad      = 0;
        uint32_t param_id = UINT32_MAX;
    };

    [[nodiscard]] bool     ensure_block_state(uint32_t bb_id) noexcept;
    [[nodiscard]] uint32_t resolve_alias(uint32_t id) const noexcept;
    [[nodiscard]] bool     record_alias(uint32_t old_id, uint32_t new_id) noexcept;
    [[nodiscard]] uint32_t unbound_sentinel(val_rep rep) noexcept;
    [[nodiscard]] uint32_t make_block_param(
        uint32_t bb_id, val_rep rep, borrow_kind bk = borrow_kind::none
    ) noexcept;
    [[nodiscard]] uint32_t coerce_edge_val(
        uint32_t succ, uint32_t eidx, uint32_t vid, val_rep rep
    ) noexcept;
    [[nodiscard]] uint32_t lookup_slot(uint32_t bb_id, uint16_t slot, val_rep rep) noexcept;
    [[nodiscard]] uint32_t lookup_via_preds(uint32_t bb_id, uint16_t slot, val_rep rep) noexcept;
    [[nodiscard]] uint32_t fill_param_operands(
        uint32_t bb_id, uint16_t slot, uint32_t pid
    ) noexcept;
    [[nodiscard]] uint32_t try_remove_trivial_param(uint32_t bb_id, uint32_t pid) noexcept;
    void                   append_local_event(
        uint32_t bb, uint16_t s, local_op op, uint32_t v, uint8_t fl, uint32_t pc = UINT32_MAX
    ) noexcept;
    void propagate_eval_stack(uint32_t target_bb, uint16_t depth) noexcept;

    prim_graph*                            graph_ = nullptr;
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

}   // namespace v16::prim
