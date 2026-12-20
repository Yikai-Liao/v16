// SPDX-License-Identifier: MIT
#pragma once

// Typed 32-primitive emitter and Braun et al. (CC 2013) single-pass block-argument SSA builder.

#include <bit>
#include <cstdint>
#include <span>

#include "substrate/prim/ir.hpp"

namespace v16::prim {

class graph_builder {
    using any_v                       = val<any_rep>;
    using obj_v                       = val<obj_ref>;
    using lck_v                       = val<locked_tok>;
    using any_sp                      = std::span<const any_v>;
    using u32                         = uint32_t;
    using u16                         = uint16_t;
    using u8                          = uint8_t;
    static constexpr mem_order kPlain = mem_order::plain;

    u32 put(
        prim_op o, val_rep r, u32 a = 0, u32 b = 0, u8 s = 0, u8 p = 0, u16 x = 0, u16 e = 0
    ) noexcept {
        return graph_->emit_inst(active_bb_, {u8(o), r, s, p, x, e, a, b}, loc_);
    }

public:
    explicit graph_builder(prim_graph& g) noexcept : graph_(&g) {}

    [[nodiscard]] prim_graph&       graph() noexcept { return *graph_; }
    [[nodiscard]] const prim_graph& graph() const noexcept { return *graph_; }
    [[nodiscard]] u32               active_block() const noexcept { return active_bb_; }
    [[nodiscard]] prim_loc          loc() const noexcept { return loc_; }

    void set_block(u32 bb) noexcept {
        active_bb_ = bb;
        (void)graph_->ensure_block(bb);
    }
    void set_loc(u32 bc, int32_t ln) noexcept { loc_ = {bc, ln}; }

    template<prim_val T>
        requires(scalar_val<T> || std::same_as<T, obj_ref>)
    [[nodiscard]] val<T> constant(T v, borrow_kind bk = borrow_kind::none) noexcept {
        val_slot s{};
        if constexpr (std::same_as<T, bool>)
            s.u64 = v ? 1ULL : 0ULL;
        else if constexpr (std::same_as<T, float>)
            s.u64 = std::bit_cast<u32>(v);
        else if constexpr (std::same_as<T, double>)
            s.f64 = v;
        else if constexpr (std::same_as<T, obj_ref>)
            s.obj_ref = v.raw;
        else if constexpr (std::is_signed_v<T>)
            s.i64 = static_cast<int64_t>(v);
        else
            s.u64 = static_cast<uint64_t>(v);
        const u32 ci = graph_->intern_const(s, rep_of<T>());
        return {put(prim_op::constant, rep_of<T>(), ci, 0, u8(const_kind::literal), u8(bk))};
    }

    template<scalar_val T>
    [[nodiscard]] val<T> unary(
        unary_kind k, val<T> x, ovf_policy p = ovf_policy::wrap, u16 cp = 0
    ) {
        return {put(prim_op::unary, rep_of<T>(), x.id, 0, u8(k), u8(p), cp)};
    }
    template<typename T>
        requires(scalar_val<T> || std::same_as<T, exact_acc>)
    [[nodiscard]] val<T> binary(
        binary_kind k, val<T> l, val<T> r, ovf_policy p = ovf_policy::wrap, u16 cp = 0
    ) {
        return {put(prim_op::binary, rep_of<T>(), l.id, r.id, u8(k), u8(p), cp)};
    }
    template<scalar_val T>
    [[nodiscard]] val<T> divmod_floor(divmod_kind k, val<T> l, val<T> r, u16 cp) {
        return {
            put(prim_op::divmod_floor,
                rep_of<T>(),
                l.id,
                r.id,
                u8(k),
                u8(ovf_policy::deopt_on_zero_or_neg),
                cp)
        };
    }
    template<typename T>
        requires(scalar_val<T> || std::same_as<T, obj_ref>)
    [[nodiscard]] val<bool> compare(cmp_pred pr, val<T> l, val<T> r) {
        return {put(prim_op::compare, val_rep::bool_, l.id, r.id, u8(pr), u8(rep_of<T>()))};
    }
    template<prim_val T>
    [[nodiscard]] val<T> select(val<bool> c, val<T> t, val<T> f) {
        return {put(prim_op::select, rep_of<T>(), t.id, f.id, 0, 0, u16(c.id), u16(c.id >> 16u))};
    }
    template<prim_val Dst, prim_val Src>
    [[nodiscard]] val<Dst> cast(cast_kind k, val<Src> x, u16 cp = 0) {
        return {put(prim_op::cast, rep_of<Dst>(), x.id, 0, u8(k), u8(rep_of<Src>()), cp)};
    }
    template<scalar_val T>
    [[nodiscard]] val<T> unbox(obj_v obj, u16 cp) {
        const u32 id = put(prim_op::unbox, rep_of<T>(), obj.id, 0, 0, 0, cp);
        if (id != UINT32_MAX) (void)graph_->rep_pairs.push_back({obj.id, id});
        return {id};
    }
    template<typename T>
        requires(scalar_val<T> || std::same_as<T, exact_acc>)
    [[nodiscard]] obj_v box(val<T> v) {
        return {put(prim_op::box, val_rep::obj_ref, v.id, 0, 0, u8(rep_of<T>()))};
    }

    void depend_watch(u32 tok) { (void)put(prim_op::depend_watch, val_rep::void_, tok); }
    void guard_pred(val<bool> c, u16 cp) {
        (void)put(prim_op::guard_pred, val_rep::void_, c.id, 0, 0, 0, cp);
    }
    void guard_epoch(obj_v b, u16 d, u32 exp, u16 cp) {
        (void)put(
            prim_op::guard_epoch, val_rep::void_, b.id, exp, u8(epoch_rhs_kind::imm_u32), 0, cp, d
        );
    }
    void guard_epoch(obj_v b, u16 d, val<uint64_t> exp, u16 cp) {
        (void)put(
            prim_op::guard_epoch,
            val_rep::void_,
            b.id,
            exp.id,
            u8(epoch_rhs_kind::ssa_u64),
            0,
            cp,
            d
        );
    }

    template<prim_val T>
    [[nodiscard]] val<T> load_field(obj_v b, u16 d, mem_order o = kPlain, lck_v t = {}) {
        return {put(prim_op::load_field, rep_of<T>(), b.id, t.id, 0, u8(o), d)};
    }
    template<prim_val T>
    void store_field(obj_v b, u16 d, val<T> v, mem_order o = kPlain, lck_v t = {}) {
        const u32 pair[2] = {v.id, t.id}, rhs = t.valid() ? graph_->append_args(pair) : v.id;
        (void)put(
            prim_op::store_field, val_rep::void_, b.id, rhs, 0, u8(o), d, t.valid() ? 2u : 0u
        );
    }
    template<prim_val T>
    [[nodiscard]] val<T> load_indexed(any_v b, any_v i, u16 d, mem_order o = kPlain, lck_v t = {}) {
        const u32 pair[2] = {i.id, t.id}, rhs = t.valid() ? graph_->append_args(pair) : i.id;
        return {
            put(prim_op::load_indexed, rep_of<T>(), b.id, rhs, 0, u8(o), d, t.valid() ? 2u : 0u)
        };
    }
    template<prim_val T>
    void store_indexed(any_v b, any_v i, u16 d, val<T> v, mem_order o = kPlain, lck_v t = {}) {
        const u32 ids[3] = {i.id, v.id, t.id};
        const u16 cnt    = t.valid() ? 3u : 2u;
        (void)put(
            prim_op::store_indexed,
            val_rep::void_,
            b.id,
            graph_->append_args({ids, cnt}),
            0,
            u8(o),
            d,
            cnt
        );
    }

    [[nodiscard]] obj_v alloc_virt(u16 shape_id, any_sp slots) noexcept;
    [[nodiscard]] obj_v commit_virt(obj_v vref, u16 ctor_id, any_sp fields) noexcept;
    [[nodiscard]] obj_v retain_ref(obj_v v) {
        return {put(prim_op::retain_ref, val_rep::obj_ref, v.id)};
    }
    void release_ref(obj_v v) { (void)put(prim_op::release_ref, val_rep::void_, v.id); }
    [[nodiscard]] obj_v borrow_pin(
        obj_v        v,
        obj_v        ow = {},
        borrow_subop s  = borrow_subop::anchor,
        borrow_kind  k  = borrow_kind::none
    ) {
        return {put(prim_op::borrow_pin, val_rep::obj_ref, v.id, ow.id, u8(s), u8(k))};
    }
    [[nodiscard]] lck_v critical_enter(obj_v a, obj_v b, u16 s) {
        return {put(prim_op::critical_enter, val_rep::locked_tok, a.id, b.id, 0, 0, s)};
    }
    void critical_exit(lck_v tok) { (void)put(prim_op::critical_exit, val_rep::void_, tok.id); }

    void region_branch(val<bool> cond, u32 t_bb, u32 f_bb, any_sp ta = {}, any_sp fa = {}) noexcept;
    void region_jump(u32 target_bb, any_sp args = {}) noexcept;
    void emit_return(any_sp rv = {}) noexcept { region_jump(PRIM_RETURN_BB, rv); }

    template<typename T>
        requires(std::same_as<T, void> || prim_val<T>)
    [[nodiscard]] val<T> call_direct(u32 tgt, any_sp args, u16 cp = 0) {
        return {emit_call_raw(prim_op::call_direct, rep_of<T>(), 0u, tgt, args, cp)};
    }
    template<typename T>
        requires(std::same_as<T, void> || prim_val<T>)
    [[nodiscard]] val<T> call_frame_pure(uint64_t fn, pure_call_eff eff, any_sp args, u16 cp = 0) {
        const u32 ci = graph_->intern_const({.u64 = fn}, val_rep::u64);
        return {emit_call_raw(prim_op::call_frame_pure, rep_of<T>(), u8(eff), ci, args, cp)};
    }

    [[nodiscard]] val<double> call_libm1(double (*fn)(double), val<double> x) {
        const any_v args[] = {x};
        return call_frame_pure<double>(
            reinterpret_cast<uint64_t>(fn), pure_call_eff::pure_total, args
        );
    }
    [[nodiscard]] val<double> call_libm2(
        double (*fn)(double, double), val<double> x, val<double> y
    ) {
        const any_v args[] = {x, y};
        return call_frame_pure<double>(
            reinterpret_cast<uint64_t>(fn), pure_call_eff::pure_total, args
        );
    }

    void safepoint_poll(u16 cp) {
        (void)put(prim_op::safepoint_poll, val_rep::void_, 0, 0, 0, 0, cp);
    }
    void deopt_continue(u16 cp, u8 fk = V16_FAULT_NONE) {
        (void)put(prim_op::deopt_continue, val_rep::void_, 0, 0, fk, 0, cp);
    }
    [[nodiscard]] val<span_view> span_acquire(obj_v ow, u8 sl, u16 sp, u16 cp) {
        return {put(prim_op::span_acquire, val_rep::span_view, ow.id, 0, sl, 0, cp, sp)};
    }
    void span_release(val<span_view> tok) {
        (void)put(prim_op::span_release, val_rep::void_, tok.id);
    }

    template<typename T>
        requires(std::same_as<T, void> || prim_val<T>)
    [[nodiscard]] val<T> stream_kernel(u16 dag, any_sp ins, val<span_view> out = {}) {
        return {emit_stream_raw(rep_of<T>(), dag, ins, out.id)};
    }

private:
    [[nodiscard]] u32 emit_call_raw(
        prim_op op, val_rep r, u8 sub, u32 tgt, any_sp args, u16 cp
    ) noexcept;
    [[nodiscard]] u32 emit_stream_raw(val_rep r, u16 dag, any_sp ins, u32 out_id) noexcept;

    prim_graph* graph_     = nullptr;
    u32         active_bb_ = 0;
    prim_loc    loc_{0, V16_NO_LINE};
};

class slot_ssa_builder {
    using u32 = uint32_t;
    using u16 = uint16_t;

public:
    explicit slot_ssa_builder(prim_graph& g, u16 locals, u16 eval_cap = 64) noexcept;

    [[nodiscard]] graph_builder&       emit() noexcept { return builder_; }
    [[nodiscard]] const graph_builder& emit() const noexcept { return builder_; }

    val<any_rep> bind_entry_param(
        u16 slot, val_rep r, borrow_kind bk = borrow_kind::call_arg
    ) noexcept;
    void set_loc(u32 bc_offset, int32_t py_lineno) noexcept;
    void set_entry_eval_depth(u32 bb_id, u16 depth) noexcept;
    void begin_block(u32 bb_id) noexcept;
    void seal_block(u32 bb_id) noexcept;

    val<any_rep> read_local(u32 bb_id, u16 slot, val_rep rep) noexcept;
    val<obj_ref> load_and_clear_local(u32 bb_id, u16 slot) noexcept;
    void write_local(u32 bb_id, u16 slot, val<any_rep> v, uint8_t fl = LOCAL_EV_NONE) noexcept;
    void delete_local(u32 bb_id, u16 slot) noexcept;

    void              push_eval(u32 bb_id, val<any_rep> v) noexcept;
    val<any_rep>      pop_eval(u32 bb_id, val_rep rep = val_rep::void_) noexcept;
    [[nodiscard]] u16 eval_depth(u32 bb_id) const noexcept;

    void               emit_branch(val<bool> cond, u32 t_bb, u32 f_bb) noexcept;
    void               emit_jump(u32 target_bb) noexcept;
    void               emit_return(std::span<const val<any_rep>> ret_vals = {}) noexcept;
    [[nodiscard]] bool finalize() noexcept;

private:
    struct incomplete_param {
        u32 bb_id    = 0;
        u16 slot_idx = 0, pad = 0;
        u32 param_id = UINT32_MAX;
    };

    [[nodiscard]] bool ensure_block_state(u32 bb_id) noexcept;
    [[nodiscard]] u32  resolve_alias(u32 id) const noexcept;
    [[nodiscard]] bool record_alias(u32 old_id, u32 new_id) noexcept;
    [[nodiscard]] u32  unbound_sentinel(val_rep rep) noexcept;
    [[nodiscard]] u32  make_block_param(
        u32 bb, val_rep r, borrow_kind bk = borrow_kind::none
    ) noexcept;
    [[nodiscard]] u32 coerce_edge_val(u32 succ, u32 eidx, u32 vid, val_rep rep) noexcept;
    [[nodiscard]] u32 lookup_slot(u32 bb_id, u16 slot, val_rep rep) noexcept;
    [[nodiscard]] u32 lookup_via_preds(u32 bb_id, u16 slot, val_rep rep) noexcept;
    [[nodiscard]] u32 fill_param_operands(u32 bb_id, u16 slot, u32 pid) noexcept;
    [[nodiscard]] u32 try_remove_trivial_param(u32 bb_id, u32 pid) noexcept;
    void append_local_event(u32 bb, u16 s, local_op op, u32 v, uint8_t fl, u32 pc = ~0u) noexcept;
    void propagate_eval_stack(u32 target_bb, u16 depth) noexcept;

    prim_graph*               graph_ = nullptr;
    graph_builder             builder_;
    u16                       local_count_ = 0, eval_cap_ = 0;
    u32                       total_slots_ = 0, tracked_blocks_ = 0, unbound_ids_[V16_REP_COUNT]{};
    bool                      stack_mismatch_ = false;
    substrate::arena_vec<u32> defs_;
    substrate::arena_vec<incomplete_param> incomplete_;
    substrate::arena_vec<u16>              eval_depth_;
    substrate::arena_vec<uint8_t>          eval_seeded_;
    substrate::arena_vec<u32>              alias_next_, alias_retired_;
};

}   // namespace v16::prim
