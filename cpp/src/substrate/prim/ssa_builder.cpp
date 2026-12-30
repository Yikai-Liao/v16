// SPDX-License-Identifier: MIT
#include "substrate/prim/ssa_builder.hpp"

#include "substrate/prim/edge_ownership.hpp"
#include "substrate/prim/stepper.hpp"

namespace v16::prim {
namespace {

inline constexpr uint32_t K_ACTIVE = UINT32_MAX - 1u;

[[nodiscard]] bool pack_span(
    prim_graph& g, std::span<const val<any_rep>> sp, uint32_t& out
) noexcept {
    if (sp.size() > UINT16_MAX) return g.arena->fail_oom();
    if (sp.empty()) {
        out = 0u;
        return true;
    }
    uint32_t ids[32];
    if (sp.size() <= 32u) {
        for (size_t i = 0; i < sp.size(); ++i) ids[i] = sp[i].id;
        out = g.append_args({ids, sp.size()});
        return !g.oom();
    }
    if (g.oom()) return false;
    auto tmp = g.arena->alloc_array<uint32_t>(sp.size());
    if (tmp.empty()) return false;
    for (size_t i = 0; i < sp.size(); ++i) tmp[i] = sp[i].id;
    out = g.append_args(tmp);
    return !g.oom();
}

[[nodiscard]] int32_t find_param_idx(const prim_block& bb, uint32_t pid) noexcept {
    for (uint32_t i = 0; i < bb.params.size; ++i)
        if (bb.params.data[i] == pid) return int32_t(i);
    return -1;
}

[[nodiscard]] bool wire_edge(
    prim_graph& g, uint32_t src_bb, uint8_t arm, uint32_t dst_bb, std::span<const val<any_rep>> args
) noexcept {
    auto* a = g.arena;
    for (const auto& v : args) (void)g.blocks[src_bb].edge_args[arm].push(*a, v.id);
    if (dst_bb == PRIM_RETURN_BB) return true;
    if (!g.ensure_block(dst_bb)) return false;
    const uint32_t need = g.blocks[dst_bb].params.size;
    while (g.blocks[src_bb].edge_args[arm].size < need)
        if (!g.blocks[src_bb].edge_args[arm].push(*a, UINT32_MAX)) break;
    (void)g.blocks[dst_bb].in_edges.push(*a, cfg_edge{src_bb, arm});
    return true;
}

}   // namespace

/// Allocate a new virtual container value with initial field slots.
val<obj_ref> graph_builder::alloc_virt(
    uint16_t shape_id, std::span<const val<any_rep>> slots
) noexcept {
    uint32_t start = 0u;
    if (graph_->virt_count == UINT16_MAX || !pack_span(*graph_, slots, start)) {
        graph_->arena->mark_oom();
        return {};
    }
    const uint16_t vid = graph_->virt_count++;
    return {
        put(prim_op::alloc_virt, val_rep::obj_ref, start, vid, 0, 0, shape_id, u16(slots.size()))
    };
}

/// Materialize a virtual container into a concrete heap object using constructor ctor_id.
val<obj_ref> graph_builder::commit_virt(
    val<obj_ref> vref, uint16_t ctor_id, std::span<const val<any_rep>> fields
) noexcept {
    uint32_t start = 0u;
    if (!pack_span(*graph_, fields, start)) return {};
    return {put(
        prim_op::commit_virt, val_rep::obj_ref, vref.id, start, 0, 0, ctor_id, u16(fields.size())
    )};
}

/// Emit conditional terminator branching to t_bb or f_bb with block arguments.
void graph_builder::region_branch(
    val<bool> cond, uint32_t t_bb, uint32_t f_bb, any_sp ta, any_sp fa
) noexcept {
    if (!graph_->ensure_block(active_bb_) || !graph_->ensure_block(t_bb)
        || !graph_->ensure_block(f_bb))
        return;
    if (!wire_edge(*graph_, active_bb_, 0u, t_bb, ta)
        || !wire_edge(*graph_, active_bb_, 1u, f_bb, fa))
        return;
    (void)put(
        prim_op::region_branch, val_rep::void_, cond.id, active_bb_, 0, 0, u16(t_bb), u16(f_bb)
    );
}

/// Emit unconditional jump (or PRIM_RETURN_BB return) carrying block arguments.
void graph_builder::region_jump(uint32_t target_bb, any_sp args) noexcept {
    if (!graph_->ensure_block(active_bb_) || !wire_edge(*graph_, active_bb_, 0u, target_bb, args))
        return;
    const auto sz = u16(graph_->blocks[active_bb_].edge_args[0].size);
    (void)put(prim_op::region_jump, val_rep::void_, 0, active_bb_, 0, 0, u16(target_bb), sz);
}

uint32_t graph_builder::emit_call_raw(
    prim_op op, val_rep r, uint8_t sub, uint32_t tgt, any_sp args, uint16_t cp
) noexcept {
    uint32_t start = 0u;
    if (!pack_span(*graph_, args, start)) return UINT32_MAX;
    return put(op, r, tgt, start, sub, 0, cp, u16(args.size()));
}

uint32_t graph_builder::emit_stream_raw(
    val_rep r, uint16_t dag, any_sp ins, uint32_t out_id
) noexcept {
    uint32_t start = 0u;
    if (!pack_span(*graph_, ins, start)) return UINT32_MAX;
    return put(prim_op::stream_kernel, r, start, out_id, 0, 0, dag, u16(ins.size()));
}

/// Initialize single-pass Braun et al. block-argument SSA builder over graph g.
slot_ssa_builder::slot_ssa_builder(prim_graph& g, uint16_t locals, uint16_t eval_cap) noexcept :
    graph_(&g), builder_(g), local_count_(locals), eval_cap_(eval_cap),
    total_slots_(u32(locals) + u32(eval_cap)), defs_(*g.arena), incomplete_(*g.arena),
    eval_depth_(*g.arena), eval_seeded_(*g.arena), alias_next_(*g.arena), alias_retired_(*g.arena) {
    for (u32& id : unbound_ids_) id = UINT32_MAX;
    graph_->local_count = locals;
    if (ensure_block_state(0u)) {
        graph_->blocks[0u].flags |= PRIM_BB_SEALED;
        eval_seeded_[0u] = 1u;
    }
}

bool slot_ssa_builder::ensure_block_state(u32 bb) noexcept {
    if (!graph_->ensure_block(bb)) return false;
    if (bb < tracked_blocks_) return true;
    const u32 nb = bb + 1u;
    if ((total_slots_ > 0u && !defs_.resize(size_t(nb) * total_slots_, UINT32_MAX))
        || !eval_depth_.resize(nb, 0u) || !eval_seeded_.resize(nb, 0u))
        return false;
    tracked_blocks_ = nb;
    return true;
}

uint32_t slot_ssa_builder::resolve_alias(u32 id) const noexcept {
    while (id < alias_next_.size() && alias_next_[id] != id) id = alias_next_[id];
    return id;
}

bool slot_ssa_builder::record_alias(u32 old_id, u32 new_id) noexcept {
    const u32 src = resolve_alias(old_id), dst = resolve_alias(new_id);
    if (src == dst || src == UINT32_MAX || dst == UINT32_MAX) return true;
    for (const u32 need = (src > dst ? src : dst) + 1u; alias_next_.size() < need;)
        if (!alias_next_.push_back(u32(alias_next_.size()))) return false;
    alias_next_[src] = dst;
    return alias_retired_.push_back(src);
}

uint32_t slot_ssa_builder::unbound_sentinel(val_rep rep) noexcept {
    const auto ri = uint8_t(rep);
    if (ri < V16_REP_COUNT && unbound_ids_[ri] != UINT32_MAX) return unbound_ids_[ri];
    const u32       ci = graph_->intern_const(val_slot{}, rep);
    const prim_node n{
        uint8_t(prim_op::constant), rep, uint8_t(const_kind::unbound), 0, 0, 0, ci, 0
    };
    const u32 id = graph_->insert_before_term(0u, n, {0u, V16_NO_LINE});
    if (ri < V16_REP_COUNT) unbound_ids_[ri] = id;
    return id;
}

uint32_t slot_ssa_builder::make_block_param(u32 bb_id, val_rep rep, borrow_kind bk) noexcept {
    if (!ensure_block_state(bb_id)) return UINT32_MAX;
    auto&           bb  = graph_->blocks[bb_id];
    const auto      idx = u16(bb.params.size);
    const prim_node n{
        uint8_t(prim_op::constant),
        rep,
        uint8_t(const_kind::block_param),
        uint8_t(bk),
        u16(bb_id),
        idx,
        0,
        0
    };
    const u32 id = graph_->add_node(n, builder_.loc());
    if (id == UINT32_MAX || !bb.params.push(*graph_->arena, id)) return UINT32_MAX;
    for (const cfg_edge e : bb.in_edges.span())
        if (!graph_->blocks[e.pred_bb].edge_args[e.branch_arm].push(*graph_->arena, UINT32_MAX))
            return UINT32_MAX;
    return id;
}

uint32_t slot_ssa_builder::coerce_edge_val(u32 succ, u32 eidx, u32 vid, val_rep rep) noexcept {
    const u32 res = resolve_alias(vid);
    if (res == UINT32_MAX || res >= graph_->nodes.size() || succ >= graph_->blocks.size()
        || eidx >= graph_->blocks[succ].in_edges.size)
        return res;
    const auto& rn = graph_->nodes[res];
    if (prim_op(rn.op) == prim_op::constant && const_kind(rn.subop) == const_kind::unbound)
        return rn.rep == rep ? res : unbound_sentinel(rep);
    if (rn.rep == rep) return res;
    if (rep == val_rep::obj_ref && (is_scalar_rep(rn.rep) || rn.rep == val_rep::exact_acc)) {
        const cfg_edge e  = graph_->blocks[succ].in_edges.data[eidx];
        const u32      eb = graph_->split_branch_edge(e.pred_bb, e.branch_arm, succ);
        if (eb == UINT32_MAX || !ensure_block_state(eb)) return UINT32_MAX;
        if (eb != e.pred_bb) {
            const size_t doff = size_t(eb) * total_slots_, soff = size_t(e.pred_bb) * total_slots_;
            for (u32 s = 0; s < total_slots_; ++s) {
                const u32 dv    = defs_[soff + s];
                defs_[doff + s] = (dv == K_ACTIVE) ? UINT32_MAX : dv;
            }
            eval_depth_[eb]  = eval_depth_[e.pred_bb];
            eval_seeded_[eb] = eval_seeded_[e.pred_bb];
        }
        const prim_node bn{
            uint8_t(prim_op::box), val_rep::obj_ref, 0, uint8_t(rn.rep), 0, 0, res, 0
        };
        return graph_->insert_before_term(eb, bn, graph_->locs[res]);
    }
    return res;
}

val<any_rep> slot_ssa_builder::bind_entry_param(u16 slot, val_rep r, borrow_kind bk) noexcept {
    if (slot >= local_count_ || !ensure_block_state(0u)) return {};
    const u32 id = make_block_param(0u, r, bk);
    if (id != UINT32_MAX) defs_[slot] = id;
    return {id};
}

void slot_ssa_builder::set_loc(u32 bc_offset, int32_t py_lineno) noexcept {
    builder_.set_loc(bc_offset, py_lineno);
}

void slot_ssa_builder::set_entry_eval_depth(u32 bb, u16 depth) noexcept {
    if (!ensure_block_state(bb)) return;
    if (depth > eval_cap_) return graph_->arena->mark_oom();
    if (eval_seeded_[bb] && eval_depth_[bb] != depth) {
        stack_mismatch_ = true;
        return;
    }
    eval_depth_[bb]  = depth;
    eval_seeded_[bb] = 1u;
}

void slot_ssa_builder::begin_block(u32 bb_id) noexcept {
    if (!ensure_block_state(bb_id)) return;
    builder_.set_block(bb_id);
    auto& bb = graph_->blocks[bb_id];
    if (bb.insts.empty() && !bb.ev_begin && !bb.ev_end)
        bb.ev_begin = bb.ev_end = u32(graph_->local_events.size());
}

void slot_ssa_builder::seal_block(u32 bb_id) noexcept {
    if (!ensure_block_state(bb_id) || (graph_->blocks[bb_id].flags & PRIM_BB_SEALED)) return;
    auto& bb = graph_->blocks[bb_id];
    bb.flags |= PRIM_BB_SEALED;
    if (bb.in_edges.size > 1u) {
        for (const cfg_edge e : bb.in_edges.span())
            if (e.pred_bb >= bb_id) {
                bb.flags |= PRIM_BB_LOOP_HDR;
                break;
            }
    }
    for (size_t i = 0, n = incomplete_.size(); i < n; ++i)
        if (const auto it = incomplete_[i]; it.bb_id == bb_id)
            (void)fill_param_operands(bb_id, it.slot_idx, it.param_id);
}

uint32_t slot_ssa_builder::lookup_slot(u32 bb, u16 slot, val_rep rep) noexcept {
    if (!ensure_block_state(bb) || slot >= total_slots_) return UINT32_MAX;
    const size_t cell = size_t(bb) * total_slots_ + slot;
    if (defs_[cell] == K_ACTIVE) return unbound_sentinel(rep);
    return defs_[cell] != UINT32_MAX ? resolve_alias(defs_[cell]) : lookup_via_preds(bb, slot, rep);
}

uint32_t slot_ssa_builder::lookup_via_preds(u32 bb, u16 slot, val_rep rep) noexcept {
    substrate::arena_vec<u32> chain(*graph_->arena);
    auto                      unwind = [&](u32 val, bool clear_only = false) noexcept {
        for (size_t i = chain.size(); i-- > 0u;) {
            const u32 b = chain[i];
            if (clear_only) {
                defs_[size_t(b) * total_slots_ + slot] = UINT32_MAX;
                continue;
            }
            val = (val == UINT32_MAX) ? UINT32_MAX : coerce_edge_val(b, 0u, val, rep);
            defs_[size_t(b) * total_slots_ + slot] = val;
        }
        return val;
    };
    u32 cur = bb;
    while (true) {
        if (!ensure_block_state(cur)) return unwind(UINT32_MAX, true);
        const size_t cur_cell = size_t(cur) * total_slots_ + slot;
        if (defs_[cur_cell] == K_ACTIVE) return unwind(unbound_sentinel(rep));
        if (defs_[cur_cell] != UINT32_MAX) return unwind(resolve_alias(defs_[cur_cell]));
        if (!(graph_->blocks[cur].flags & PRIM_BB_SEALED)) {
            const u32 p = make_block_param(cur, rep);
            if (p != UINT32_MAX) (void)incomplete_.push_back({cur, slot, 0u, p});
            return unwind(defs_[cur_cell] = p);
        }
        const u32 ec = graph_->blocks[cur].in_edges.size;
        if (ec == 0u) return unwind(defs_[cur_cell] = unbound_sentinel(rep));
        if (ec == 1u) {
            if (!chain.push_back(cur)) return unwind(UINT32_MAX, true);
            defs_[cur_cell] = K_ACTIVE;
            cur             = graph_->blocks[cur].in_edges.data[0].pred_bb;
            continue;
        }
        // Clear temporary K_ACTIVE marks before recursing into multi-pred header fill so sibling
        // backedges/continue edges resolve to the header block param instead of unbound_sentinel.
        (void)unwind(UINT32_MAX, true);
        const u32 p = make_block_param(cur, rep);
        if (p == UINT32_MAX) return UINT32_MAX;
        defs_[cur_cell] = p;
        return unwind(fill_param_operands(cur, slot, p));
    }
}

uint32_t slot_ssa_builder::fill_param_operands(u32 bb, u16 slot, u32 pid) noexcept {
    if (pid >= graph_->nodes.size()) return pid;
    const val_rep rep = graph_->nodes[pid].rep;
    for (u32 e = 0; e < graph_->blocks[bb].in_edges.size; ++e) {
        const u32 raw = lookup_slot(graph_->blocks[bb].in_edges.data[e].pred_bb, slot, rep);
        if (raw == UINT32_MAX) return UINT32_MAX;
        const u32 arg = coerce_edge_val(bb, e, raw, rep);
        if (arg == UINT32_MAX) return UINT32_MAX;
        const cfg_edge ce   = graph_->blocks[bb].in_edges.data[e];
        const int32_t  pidx = find_param_idx(graph_->blocks[bb], pid);
        auto&          ea   = graph_->blocks[ce.pred_bb].edge_args[ce.branch_arm];
        if (pidx >= 0 && u32(pidx) < ea.size) ea.data[pidx] = arg;
    }
    return try_remove_trivial_param(bb, pid);
}

uint32_t slot_ssa_builder::try_remove_trivial_param(u32 bb_id, u32 param_id) noexcept {
    struct cand {
        u32 bb, pid;
    };
    substrate::arena_vec<cand> wl(*graph_->arena);
    (void)wl.push_back({bb_id, param_id});
    u32 primary = param_id;

    for (size_t head = 0; head < wl.size(); ++head) {
        const cand cur = wl[head];
        auto&      bb  = graph_->blocks[cur.bb];
        if (!(bb.flags & PRIM_BB_SEALED)) continue;
        const int32_t pidx = find_param_idx(bb, cur.pid);
        if (pidx < 0) continue;

        u32  same = UINT32_MAX;
        bool keep = false;
        for (const cfg_edge e : bb.in_edges.span()) {
            const auto& ea = graph_->blocks[e.pred_bb].edge_args[e.branch_arm];
            if (u32(pidx) >= ea.size || ea.data[pidx] == UINT32_MAX) {
                keep = true;
                break;
            }
            const u32 op = resolve_alias(ea.data[pidx]);
            if (op == cur.pid) continue;
            if (same != UINT32_MAX && op != same) {
                keep = true;
                break;
            }
            same = op;
        }
        if (keep) continue;
        if (same == UINT32_MAX) same = unbound_sentinel(graph_->nodes[cur.pid].rep);

        const auto ui = u32(pidx);
        bb.params.erase_at(ui);
        for (u32 p = ui; p < bb.params.size; ++p)
            graph_->nodes[bb.params.data[p]].extra_u16 = u16(p);
        for (const cfg_edge e : bb.in_edges.span())
            graph_->blocks[e.pred_bb].edge_args[e.branch_arm].erase_at(ui);
        (void)record_alias(cur.pid, same);
        if (cur.pid == param_id) primary = same;

        for (u32 ob = 0; ob < u32(graph_->blocks.size()); ++ob) {
            auto& obb = graph_->blocks[ob];
            if (!(obb.flags & PRIM_BB_SEALED) || obb.params.empty()) continue;
            for (u32 p = 0; p < obb.params.size; ++p) {
                bool hit = false;
                for (const cfg_edge e : obb.in_edges.span()) {
                    auto& ea = graph_->blocks[e.pred_bb].edge_args[e.branch_arm];
                    if (p < ea.size && resolve_alias(ea.data[p]) == same && ea.data[p] != same) {
                        ea.data[p] = same;
                        hit        = true;
                    }
                }
                if (hit) (void)wl.push_back({ob, obb.params.data[p]});
            }
        }
    }
    return resolve_alias(primary);
}

void slot_ssa_builder::append_local_event(
    u32 bb, u16 s, local_op op, u32 v, uint8_t fl, u32 pc
) noexcept {
    if (!ensure_block_state(bb)) return;
    const prim_loc loc = builder_.loc();
    if (graph_->local_events.push_back({pc, v, loc.bc_offset, loc.py_lineno, s, op, fl}))
        graph_->blocks[bb].ev_end = u32(graph_->local_events.size());
}

val<any_rep> slot_ssa_builder::read_local(u32 bb, u16 slot, val_rep rep) noexcept {
    if (slot >= local_count_ || !ensure_block_state(bb)) return {};
    builder_.set_block(bb);
    const u32 src = lookup_slot(bb, slot, rep);
    if (src == UINT32_MAX) return {};
    const prim_node n{
        uint8_t(prim_op::borrow_pin),
        rep,
        uint8_t(borrow_subop::checked_local),
        0,
        0,
        0,
        src,
        UINT32_MAX
    };
    const u32 proj = graph_->emit_inst(bb, n, builder_.loc());
    if (proj == UINT32_MAX) return {};
    append_local_event(bb, slot, local_op::load, proj, LOCAL_EV_NONE, proj);
    return {proj};
}

val<obj_ref> slot_ssa_builder::load_and_clear_local(u32 bb, u16 slot) noexcept {
    if (slot >= local_count_ || !ensure_block_state(bb)) return {};
    builder_.set_block(bb);
    const u32 src = lookup_slot(bb, slot, val_rep::obj_ref);
    if (src == UINT32_MAX) return {};
    const auto proj
        = builder_.borrow_pin({src}, {}, borrow_subop::nullable_local, borrow_kind::none);
    if (!proj.valid()) return {};
    append_local_event(bb, slot, local_op::load_and_clear, proj.id, LOCAL_EV_NONE, proj.id);
    defs_[size_t(bb) * total_slots_ + slot] = unbound_sentinel(val_rep::obj_ref);
    return proj;
}

void slot_ssa_builder::write_local(u32 bb, u16 slot, val<any_rep> v, uint8_t fl) noexcept {
    if (slot >= local_count_ || !ensure_block_state(bb)) return;
    builder_.set_block(bb);
    const u32 res                           = resolve_alias(v.id);
    defs_[size_t(bb) * total_slots_ + slot] = res;
    append_local_event(bb, slot, local_op::store, res, fl, UINT32_MAX);
}

void slot_ssa_builder::delete_local(u32 bb, u16 slot) noexcept {
    if (slot >= local_count_ || !ensure_block_state(bb)) return;
    builder_.set_block(bb);
    defs_[size_t(bb) * total_slots_ + slot] = unbound_sentinel(val_rep::obj_ref);
    append_local_event(bb, slot, local_op::del, UINT32_MAX, LOCAL_EV_NONE, UINT32_MAX);
}

void slot_ssa_builder::push_eval(u32 bb, val<any_rep> v) noexcept {
    if (!ensure_block_state(bb)) return;
    const u16 d = eval_depth_[bb];
    if (d >= eval_cap_) return graph_->arena->mark_oom();
    defs_[size_t(bb) * total_slots_ + local_count_ + d] = resolve_alias(v.id);
    eval_depth_[bb]                                     = u16(d + 1u);
}

val<any_rep> slot_ssa_builder::pop_eval(u32 bb_id, val_rep rep) noexcept {
    if (!ensure_block_state(bb_id) || eval_depth_[bb_id] == 0u) {
        graph_->arena->mark_oom();
        return {};
    }
    const auto   d = u16(--eval_depth_[bb_id]), slot = u16(local_count_ + d);
    const size_t cell = size_t(bb_id) * total_slots_ + slot;
    if (defs_[cell] < K_ACTIVE) return {resolve_alias(defs_[cell])};
    if (rep != val_rep::void_) return {lookup_slot(bb_id, slot, rep)};
    rep = val_rep::obj_ref;
    for (const cfg_edge e : graph_->blocks[bb_id].in_edges.span()) {
        if (e.pred_bb >= tracked_blocks_) continue;
        const u32 pv = defs_[size_t(e.pred_bb) * total_slots_ + slot];
        if (pv < K_ACTIVE) {
            const u32 res = resolve_alias(pv);
            if (res < graph_->nodes.size()) {
                rep = graph_->nodes[res].rep;
                break;
            }
        }
    }
    return {lookup_slot(bb_id, slot, rep)};
}

uint16_t slot_ssa_builder::eval_depth(u32 bb) const noexcept {
    return bb < tracked_blocks_ ? eval_depth_[bb] : 0u;
}

void slot_ssa_builder::propagate_eval_stack(u32 tgt, u16 depth) noexcept {
    if (tgt == PRIM_RETURN_BB || !ensure_block_state(tgt)) return;
    if (!eval_seeded_[tgt]) {
        eval_depth_[tgt]  = depth;
        eval_seeded_[tgt] = 1u;
    } else if (eval_depth_[tgt] != depth) {
        stack_mismatch_ = true;
    }
}

void slot_ssa_builder::emit_branch(val<bool> cond, u32 t_bb, u32 f_bb) noexcept {
    const u16 d = eval_depth(builder_.active_block());
    propagate_eval_stack(t_bb, d);
    propagate_eval_stack(f_bb, d);
    builder_.region_branch(cond, t_bb, f_bb);
}

void slot_ssa_builder::emit_jump(u32 tgt) noexcept {
    propagate_eval_stack(tgt, eval_depth(builder_.active_block()));
    builder_.region_jump(tgt);
}

void slot_ssa_builder::emit_return(std::span<const val<any_rep>> rv) noexcept {
    builder_.emit_return(rv);
}

bool slot_ssa_builder::finalize() noexcept {
    for (u32 b = 0; b < u32(graph_->blocks.size()); ++b)
        if (!(graph_->blocks[b].flags & PRIM_BB_SEALED)) seal_block(b);
    if (stack_mismatch_ || graph_->oom()) return false;
    if (!alias_retired_.empty()) {
        payload_subst_table subst{
            alias_next_.span(), alias_retired_.span(), u32(alias_retired_.size()), false
        };
        if (!apply_subst_to_graph(*graph_, subst)) return false;
        for (auto& bb : graph_->blocks) {
            if (bb.insts.empty()) continue;
            auto& term = graph_->nodes[bb.insts.data[bb.insts.size - 1u]];
            if (prim_op(term.op) == prim_op::region_jump)
                term.extra_u16 = u16(bb.edge_args[0].size);
        }
    }
    for (const auto& ev : graph_->local_events)
        if (ev.at_prim_pc == UINT32_MAX) return false;
    return !graph_->oom();
}

}   // namespace v16::prim
