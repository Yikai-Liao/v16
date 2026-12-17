// SPDX-License-Identifier: MIT
#include "substrate/prim/stepper.hpp"

#include <cstring>
#include <new>
#include <limits>

#include "substrate/prim/edge_ownership.hpp"
#include "substrate/prim/scalar_eval.hpp"

namespace v16::prim {
namespace {
struct slab_layout {
    size_t offset = sizeof(prim_graph);
    bool   add(size_t count, size_t elem, size_t alignment = 8u) noexcept {
        const size_t mask = alignment - 1u;
        if (offset > SIZE_MAX - mask) return false;
        offset = (offset + mask) & ~mask;
        if (count > (SIZE_MAX - offset) / elem) return false;
        offset += count * elem;
        return true;
    }
    template<class T>
    T* take(void*& base, size_t count) noexcept {
        constexpr uintptr_t mask = alignof(T) - 1u;
        uintptr_t           p    = (reinterpret_cast<uintptr_t>(base) + mask) & ~mask;
        T*                  out  = reinterpret_cast<T*>(p);
        base                     = reinterpret_cast<void*>(p + count * sizeof(T));
        return out;
    }
};
template<class T>
bool account(slab_layout& l, const substrate::arena_vec<T>& v) noexcept {
    return l.add(v.size(), sizeof(T), alignof(T));
}
template<class T>
void copy_frozen_vec(
    slab_layout& l, void*& cur, const substrate::arena_vec<T>& src, substrate::arena_vec<T>& dst
) noexcept {
    auto* p = l.take<T>(cur, src.size());
    if (src.size()) std::memcpy(p, src.data(), src.size() * sizeof(T));
    dst = substrate::arena_vec<T>::from_frozen_span(p, src.size());
}
template<class T, class List>
void copy_frozen_list(slab_layout& l, void*& cur, const List& src, List& dst) noexcept {
    auto* p = l.take<T>(cur, src.size);
    if (src.size) std::memcpy(p, src.data, src.size * sizeof(T));
    dst = {p, src.size, src.size};
}
}   // namespace

const prim_graph* freeze_prim_graph(const prim_graph& src) noexcept {
    slab_layout l;
    if (!account(l, src.nodes) || !account(l, src.locs) || !account(l, src.consts)
        || !account(l, src.const_reps) || !account(l, src.blocks) || !account(l, src.arg_pool)
        || !account(l, src.rep_pairs) || !account(l, src.local_events) || !account(l, src.cutpoints)
        || !account(l, src.slot_map_bytes) || !account(l, src.exc_ranges)
        || !account(l, src.opt_to_resume_pc))
        return nullptr;
    for (const auto& b : src.blocks)
        if (!l.add(b.params.size, sizeof(uint32_t)) || !l.add(b.insts.size, sizeof(uint32_t))
            || !l.add(b.in_edges.size, sizeof(cfg_edge))
            || !l.add(b.edge_args[0].size, sizeof(uint32_t))
            || !l.add(b.edge_args[1].size, sizeof(uint32_t)))
            return nullptr;
    for (const auto& cp : src.cutpoints)
        if (cp.virt_obj_count && !l.add(cp.virt_obj_count, sizeof(v16_virt_obj_plan)))
            return nullptr;
    void* mem = ::operator new(l.offset, std::align_val_t{64}, std::nothrow);
    if (!mem) return nullptr;
    auto* dst = new (mem) prim_graph();
    void* cur = static_cast<char*>(mem) + sizeof(prim_graph);
    copy_frozen_vec(l, cur, src.nodes, dst->nodes);
    copy_frozen_vec(l, cur, src.locs, dst->locs);
    copy_frozen_vec(l, cur, src.consts, dst->consts);
    copy_frozen_vec(l, cur, src.const_reps, dst->const_reps);
    copy_frozen_vec(l, cur, src.blocks, dst->blocks);
    copy_frozen_vec(l, cur, src.arg_pool, dst->arg_pool);
    copy_frozen_vec(l, cur, src.rep_pairs, dst->rep_pairs);
    copy_frozen_vec(l, cur, src.local_events, dst->local_events);
    copy_frozen_vec(l, cur, src.cutpoints, dst->cutpoints);
    copy_frozen_vec(l, cur, src.slot_map_bytes, dst->slot_map_bytes);
    copy_frozen_vec(l, cur, src.exc_ranges, dst->exc_ranges);
    copy_frozen_vec(l, cur, src.opt_to_resume_pc, dst->opt_to_resume_pc);
    for (size_t i = 0; i < src.blocks.size(); ++i) {
        const auto& a = src.blocks[i];
        auto&       b = dst->blocks[i];
        copy_frozen_list<uint32_t>(l, cur, a.params, b.params);
        copy_frozen_list<uint32_t>(l, cur, a.insts, b.insts);
        copy_frozen_list<cfg_edge>(l, cur, a.in_edges, b.in_edges);
        copy_frozen_list<uint32_t>(l, cur, a.edge_args[0], b.edge_args[0]);
        copy_frozen_list<uint32_t>(l, cur, a.edge_args[1], b.edge_args[1]);
    }
    for (size_t i = 0; i < src.cutpoints.size(); ++i)
        if (src.cutpoints[i].virt_obj_count && src.cutpoints[i].virt_plans) {
            auto* p = l.take<v16_virt_obj_plan>(cur, src.cutpoints[i].virt_obj_count);
            std::memcpy(
                p, src.cutpoints[i].virt_plans, src.cutpoints[i].virt_obj_count * sizeof(*p)
            );
            dst->cutpoints[i].virt_plans = p;
        }
    dst->arena       = nullptr;
    dst->is_frozen   = true;
    dst->local_count = src.local_count;
    dst->virt_count  = src.virt_count;
    return dst;
}
void free_frozen_prim_graph(void* ctx) noexcept {
    if (ctx) {
        static_cast<prim_graph*>(ctx)->~prim_graph();
        ::operator delete(ctx, std::align_val_t{64});
    }
}
namespace {

struct span_guard {
    step_cursor*       cur          = nullptr;
    const resume_host* host         = nullptr;
    bool               armed        = true;
    bool               ephemeral_vm = false;

    void disarm() noexcept { armed = false; }

    ~span_guard() noexcept {
        if (!armed || cur == nullptr) return;
        if (ephemeral_vm) cur->virt_materialized_mask = 0ULL;
        for (uint8_t s = 0; s < V16_MAX_STREAMS; ++s) {
            const uint16_t bit = static_cast<uint16_t>(1u << s);
            if ((cur->active_span_mask & bit) != 0u) {
                cur->active_span_mask = static_cast<uint16_t>(cur->active_span_mask & ~bit);
                if (host != nullptr && host->on_release_span != nullptr)
                    host->on_release_span(host->ctx, s, cur);
            }
        }
    }
};

struct cs_guard {
    step_cursor*       cur   = nullptr;
    const resume_host* host  = nullptr;
    bool               armed = true;
    uint8_t            order[16]{};
    uint8_t            depth = 0;

    void disarm() noexcept { armed = false; }

    void unlock_lifo() noexcept {
        while (cur != nullptr && depth != 0u) {
            const uint8_t  s   = order[--depth];
            const uint16_t bit = static_cast<uint16_t>(1u << s);
            if ((cur->active_cs_mask & bit) == 0u) continue;
            cur->active_cs_mask = static_cast<uint16_t>(cur->active_cs_mask & ~bit);
            if (host != nullptr && host->on_unlock_cs != nullptr)
                (void)host->on_unlock_cs(host->ctx, s, cur);
        }
    }
    ~cs_guard() noexcept {
        if (armed) unlock_lifo();
    }
};

[[nodiscard]] val_slot* resolve_cursor_slot(
    step_cursor& cur, uint16_t idx, bool* out_bound = nullptr, uint16_t span_len = 1u
) noexcept {
    if (idx < V16_HOT_SLOTS) {
        if (static_cast<uint32_t>(idx) + span_len > V16_HOT_SLOTS) return nullptr;
        if (out_bound != nullptr) *out_bound = ((cur.assigned_mask_lo >> idx) & 1u) != 0u;
        return &cur.slots[idx];
    }
    const uint32_t eidx = static_cast<uint32_t>(idx - V16_HOT_SLOTS);
    if (cur.ext_locals != nullptr && eidx + span_len <= cur.ext_locals_count
        && (out_bound == nullptr || cur.ext_assigned != nullptr)) {
        if (out_bound != nullptr) *out_bound = cur.ext_assigned[eidx] != 0u;
        return &cur.ext_locals[eidx];
    }
    return nullptr;
}

[[nodiscard]] int default_local_event(
    const prim_graph&  g,
    const local_event& ev,
    val_slot*          ssa_vals,
    step_cursor*       cur,
    bitword_view&      val_promoted,
    bitword_view&      slot_promoted
) noexcept {
    bool      is_bound = false;
    val_slot* target   = resolve_cursor_slot(*cur, ev.slot_idx, &is_bound);
    if (target == nullptr) return -1;

    auto set_bound = [&](bool b) noexcept {
        if (ev.slot_idx < V16_HOT_SLOTS) {
            const uint32_t bit = (1u << ev.slot_idx);
            cur->assigned_mask_lo
                = b ? (cur->assigned_mask_lo | bit) : (cur->assigned_mask_lo & ~bit);
        } else {
            cur->ext_assigned[ev.slot_idx - V16_HOT_SLOTS] = b ? 1u : 0u;
        }
    };

    switch (ev.op) {
    case local_op::load:
        if (!is_bound) return -1;
        ssa_vals[ev.ssa_val_id] = *target;
        if (slot_promoted.test(ev.slot_idx))
            val_promoted.set(ev.ssa_val_id);
        else
            val_promoted.reset(ev.ssa_val_id);
        return 0;
    case local_op::load_and_clear:
        ssa_vals[ev.ssa_val_id] = is_bound ? *target : val_slot{};
        if (is_bound && slot_promoted.test(ev.slot_idx))
            val_promoted.set(ev.ssa_val_id);
        else
            val_promoted.reset(ev.ssa_val_id);
        *target = val_slot{};
        set_bound(false);
        return 0;
    case local_op::store: {
        *target = ssa_vals[ev.ssa_val_id];
        if (val_promoted.test(ev.ssa_val_id))
            slot_promoted.set(ev.slot_idx);
        else
            slot_promoted.reset(ev.slot_idx);
        const bool is_obj
            = ev.ssa_val_id < g.nodes.size() && g.nodes[ev.ssa_val_id].rep == val_rep::obj_ref;
        set_bound(!is_obj || target->obj_ref != 0ULL);
        return 0;
    }
    case local_op::del:
        if (!is_bound) return -1;
        *target = val_slot{};
        slot_promoted.reset(ev.slot_idx);
        set_bound(false);
        return 0;
    }
    return -1;
}

[[nodiscard]] bool cfg_reaches(
    const prim_graph& g, uint32_t start_bb, uint32_t goal_bb, uint8_t* vis, uint32_t* q
) noexcept {
    const auto bcnt = static_cast<uint32_t>(g.blocks.size());
    if (start_bb >= bcnt || goal_bb >= bcnt) return false;
    if (start_bb == goal_bb) return true;
    std::memset(vis, 0, bcnt);
    uint32_t head = 0u, tail = 0u;
    vis[start_bb] = 1u;
    q[tail++]     = start_bb;
    while (head < tail) {
        const auto& bb = g.blocks[q[head++]];
        if (bb.insts.empty()) continue;
        const auto&    term = g.nodes[bb.insts.data[bb.insts.size - 1u]];
        const auto     top  = static_cast<prim_op>(term.op);
        const uint32_t s0   = (top == prim_op::region_jump || top == prim_op::region_branch) ?
                                  term.aux_id :
                                  UINT32_MAX;
        const uint32_t s1   = (top == prim_op::region_branch) ? term.extra_u16 : UINT32_MAX;
        for (uint32_t s : {s0, s1}) {
            if (s == goal_bb) return true;
            if (s < bcnt && vis[s] == 0u) {
                vis[s]    = 1u;
                q[tail++] = s;
            }
        }
    }
    return false;
}

[[nodiscard]] bool is_pure_jump_trampoline(const prim_graph& g, const prim_block& bb) noexcept {
    if (bb.insts.empty() || bb.ev_begin != bb.ev_end || bb.host_act_id != UINT16_MAX) return false;
    for (uint32_t i = 0u; i + 1u < bb.insts.size; ++i) {
        const auto op = static_cast<prim_op>(g.nodes[bb.insts.data[i]].op);
        if (op != prim_op::retain_ref && op != prim_op::release_ref) return false;
    }
    const auto& n = g.nodes[bb.insts.data[bb.insts.size - 1u]];
    return static_cast<prim_op>(n.op) == prim_op::region_jump && n.aux_id != PRIM_RETURN_BB;
}

[[nodiscard]] uint32_t block_head_bc(
    const prim_graph& g, uint32_t bb_id, uint32_t fallback
) noexcept {
    const auto& bb = g.blocks[bb_id];
    return (!bb.insts.empty() && bb.insts.data[0] < g.locs.size()) ?
               g.locs[bb.insts.data[0]].bc_offset :
               fallback;
}

}   // namespace

resume_result resume_boxed(
    const prim_graph&    resume_g,
    step_cursor&         cursor,
    const cutpoint_desc& entry_cp,
    const resume_host&   host,
    const step_observer* observer
) noexcept {
    constexpr resume_result K_RAISED{resume_status::raised, 0u, 0ULL};
    cursor.active_cs_mask   = static_cast<uint16_t>(entry_cp.active_cs_mask);
    cursor.active_span_mask = static_cast<uint16_t>(entry_cp.active_span_mask);

    span_guard sg{&cursor, &host, true, host.virt_handles == nullptr};
    cs_guard   cg{&cursor, &host};
    for (uint8_t s = 0; s < 16u; ++s) {
        if ((cursor.active_cs_mask & (1u << s)) != 0u) cg.order[cg.depth++] = s;
    }
    cg.unlock_lifo();

    if (resume_g.oom() || resume_g.blocks.empty() || resume_g.nodes.empty()) return K_RAISED;

    dct8::lexical_scope      scratch_scope;
    substrate::compile_arena scratch(scratch_scope);
    const size_t             ncount = resume_g.nodes.size();
    const size_t             bcount = resume_g.blocks.size();
    size_t                   max_p  = 0u;
    for (const auto& blk : resume_g.blocks)
        if (blk.params.size > max_p) max_p = blk.params.size;

    auto         ssa_buf       = scratch.alloc_array<val_slot>(ncount);
    auto         reach_vis     = scratch.alloc_array<uint8_t>(bcount);
    auto         reach_q       = scratch.alloc_array<uint32_t>(bcount);
    bitword_view val_defined   = alloc_bitwords(scratch, static_cast<uint32_t>(ncount));
    bitword_view cp_prebound   = alloc_bitwords(scratch, static_cast<uint32_t>(ncount));
    bitword_view val_promoted  = alloc_bitwords(scratch, static_cast<uint32_t>(ncount));
    bitword_view slot_promoted = alloc_bitwords(scratch, V16_MAX_LOCALS);
    val_slot     stack_stage[32]{};
    val_slot*    param_stage = stack_stage;
    if (max_p > 32u) {
        auto wide = scratch.alloc_array<val_slot>(max_p);
        if (wide.empty()) return K_RAISED;
        param_stage = wide.data();
    }
    if (scratch.oom() || ssa_buf.empty() || reach_vis.empty() || reach_q.empty()) return K_RAISED;
    std::memset(ssa_buf.data(), 0, ncount * sizeof(val_slot));
    val_slot* ssa_vals = ssa_buf.data();

    for (size_t i = 0; i < ncount; ++i) {
        const auto& n = resume_g.nodes[i];
        if (static_cast<prim_op>(n.op) == prim_op::constant
            && static_cast<const_kind>(n.subop) == const_kind::literal
            && n.lhs < resume_g.consts.size()) {
            ssa_vals[i] = resume_g.consts[n.lhs];
            val_defined.set(static_cast<uint32_t>(i));
        }
    }

    if (entry_cp.slot_count > 0u) {
        auto bindings = scratch.alloc_array<slot_binding>(entry_cp.slot_count);
        if (bindings.empty()
            || !decode_slot_map(
                {resume_g.slot_map_bytes.data(), resume_g.slot_map_bytes.size()},
                entry_cp.slot_map_offset,
                entry_cp.slot_count,
                bindings
            ))
            return K_RAISED;
        for (const auto& b : bindings) {
            if (b.ssa_val_id < ncount) {
                if (const val_slot* s = resolve_cursor_slot(cursor, b.slot_idx)) {
                    ssa_vals[b.ssa_val_id] = *s;
                    val_defined.set(b.ssa_val_id);
                    cp_prebound.set(b.ssa_val_id);
                }
            }
        }
    }

    if (cursor.virt_materialized_mask != 0ULL && host.virt_handles == nullptr) return K_RAISED;
    uint64_t  local_virt[64]{};
    uint64_t* vhandles = (host.virt_handles != nullptr) ? host.virt_handles : local_virt;
    for (uint16_t v = 0; v < entry_cp.virt_obj_count && entry_cp.virt_plans != nullptr; ++v) {
        const virt_obj_plan& plan = entry_cp.virt_plans[v];
        if (plan.virt_obj_id >= 64u) return K_RAISED;
        const uint64_t vbit = (1ULL << plan.virt_obj_id);
        if ((cursor.virt_materialized_mask & vbit) != 0ULL) {
            if (vhandles[plan.virt_obj_id] == 0ULL) return K_RAISED;
            continue;
        }
        uint64_t        handle = 0ULL;
        const val_slot* fbase  = nullptr;
        if (plan.field_count != 0u) {
            fbase = resolve_cursor_slot(cursor, plan.field_start, nullptr, plan.field_count);
            if (fbase == nullptr) return K_RAISED;
        }
        if (host.on_materialize_virt != nullptr) {
            if (host.on_materialize_virt(host.ctx, plan, fbase, &handle) < 0 || handle == 0ULL)
                return K_RAISED;
        } else if (host.virt_handles != nullptr) {
            return K_RAISED;
        } else {
            handle = 0x70000000ULL + plan.virt_obj_id;
        }
        vhandles[plan.virt_obj_id] = handle;
        cursor.virt_materialized_mask |= vbit;
    }
    if (cursor.virt_materialized_mask != 0ULL) {
        for (size_t i = 0; i < ncount; ++i) {
            const auto& n = resume_g.nodes[i];
            if (static_cast<prim_op>(n.op) == prim_op::alloc_virt && n.rhs < 64u
                && ((cursor.virt_materialized_mask >> n.rhs) & 1ULL) != 0ULL) {
                if (vhandles[n.rhs] == 0ULL) return K_RAISED;
                ssa_vals[i].obj_ref = vhandles[n.rhs];
                val_defined.set(static_cast<uint32_t>(i));
            }
        }
    }
    for (bool prop = true; prop;) {
        prop = false;
        for (size_t i = 0; i < ncount; ++i) {
            const auto& n = resume_g.nodes[i];
            if (static_cast<prim_op>(n.op) == prim_op::borrow_pin
                && !val_defined.test(static_cast<uint32_t>(i)) && n.lhs < ncount
                && val_defined.test(n.lhs)) {
                ssa_vals[i] = ssa_vals[n.lhs];
                if (val_promoted.test(n.lhs))
                    val_promoted.set(i);
                else
                    val_promoted.reset(i);
                val_defined.set(static_cast<uint32_t>(i));
                prop = true;
            }
        }
    }

    uint32_t cur_bb = UINT32_MAX, inst_pos = 0u;
    for (uint32_t b = 0; b < static_cast<uint32_t>(bcount) && cur_bb == UINT32_MAX; ++b) {
        const auto insts = resume_g.blocks[b].insts.span();
        for (uint32_t k = 0; k < insts.size(); ++k) {
            if (insts[k] == entry_cp.resume_prim_pc) {
                cur_bb   = b;
                inst_pos = k;
                break;
            }
        }
    }
    if (cur_bb == UINT32_MAX) return K_RAISED;

    uint32_t ev_cur = entry_cp.resume_ev_idx;
    if (ev_cur < resume_g.blocks[cur_bb].ev_begin) ev_cur = resume_g.blocks[cur_bb].ev_begin;

    const bool    has_obs     = (observer != nullptr && observer->on_step != nullptr);
    const bool    can_handoff = !has_obs && host.on_try_enter_block != nullptr;
    int32_t       prev_lineno = V16_NO_LINE;
    uint32_t      last_src_bc = entry_cp.bc_offset, last_src_bb = cur_bb;
    uint32_t      edge_src_bc = 0u, edge_src_bb = 0u;
    bool          has_src_pos = false, edge_pending = false;
    bool          at_block_head = (inst_pos == 0u);
    resume_result exit_res      = K_RAISED;

    auto arm_edge = [&]() noexcept {
        if (has_src_pos && !edge_pending) {
            edge_pending = true;
            edge_src_bb  = last_src_bb;
            edge_src_bc  = last_src_bc;
        }
    };

    auto observe_at = [&](uint32_t pc, uint8_t op_code, prim_loc loc) noexcept -> bool {
        bool force_back = false;
        if (loc.py_lineno != V16_NO_LINE) {
            force_back = edge_pending
                         && (loc.bc_offset < edge_src_bc
                             || (loc.bc_offset == edge_src_bc
                                 && cfg_reaches(
                                     resume_g, cur_bb, edge_src_bb, reach_vis.data(), reach_q.data()
                                 )));
            edge_pending = false;
            last_src_bc  = loc.bc_offset;
            last_src_bb  = cur_bb;
            has_src_pos  = true;
        }
        if (!has_obs) return true;
        if (observer->granularity == V16_STEP_EVERY_PRIM) {
            cursor.prim_pc = pc;
            return observer->on_step(observer->ctx, pc, op_code, loc, &cursor) == V16_STEP_CONTINUE;
        }
        if (loc.py_lineno != V16_NO_LINE && (loc.py_lineno != prev_lineno || force_back)) {
            prev_lineno    = loc.py_lineno;
            cursor.prim_pc = pc;
            return observer->on_step(observer->ctx, pc, op_code, loc, &cursor) == V16_STEP_CONTINUE;
        }
        return true;
    };

    auto try_handoff = [&](uint32_t dst_bb) noexcept -> int {
        if (!can_handoff || (host.virt_handles == nullptr && cursor.virt_materialized_mask != 0ULL))
            return 0;
        const int hrc = host.on_try_enter_block(host.ctx, dst_bb, ssa_vals, &cursor);
        if (hrc > 0) {
            sg.disarm();
            cg.disarm();
        }
        return hrc;
    };

    auto try_enter_bb = [&](uint32_t dst_bb) noexcept -> int {
        cur_bb        = dst_bb;
        inst_pos      = 0u;
        ev_cur        = resume_g.blocks[cur_bb].ev_begin;
        at_block_head = true;
        const int hrc = try_handoff(cur_bb);
        if (hrc > 0) exit_res = {resume_status::at_block, cur_bb, 0ULL};
        return hrc;
    };

    auto unwind_or_exit = [&](uint32_t bc_off) noexcept -> bool {
        edge_pending = false;
        cg.unlock_lifo();
        std::memset(reach_vis.data(), 0, bcount);
        for (size_t depth = 0u; depth < bcount; ++depth) {
            bool matched = false;
            for (const exc_range& r : resume_g.exc_ranges) {
                if (r.start_bc_offset > bc_off || bc_off >= r.end_bc_offset
                    || r.handler_bb_id >= bcount || reach_vis[r.handler_bb_id] != 0u)
                    continue;
                reach_vis[r.handler_bb_id] = 1u;
                matched                    = true;
                const int hrc              = try_enter_bb(r.handler_bb_id);
                if (hrc >= 0) return hrc > 0;
                bc_off = block_head_bc(resume_g, cur_bb, bc_off);
                break;
            }
            if (!matched) break;
        }
        if (host.on_unhandled_exc != nullptr) (void)host.on_unhandled_exc(host.ctx, bc_off);
        exit_res = K_RAISED;
        return true;
    };

    auto enter_or_exit = [&](uint32_t dst_bb, uint32_t fallback_bc) noexcept -> bool {
        const int hrc = try_enter_bb(dst_bb);
        if (hrc > 0) return true;
        return (hrc < 0) ? unwind_or_exit(block_head_bc(resume_g, cur_bb, fallback_bc)) : false;
    };

    if (cursor.fault_kind == V16_FAULT_CALLEE_EXC) {
        cursor.fault_kind = V16_FAULT_NONE;
        if (unwind_or_exit(entry_cp.bc_offset)) return exit_res;
    } else if (
        host.entry_is_post_call && inst_pos == 0u && ev_cur == resume_g.blocks[cur_bb].ev_begin
    ) {
        const int hrc = try_handoff(cur_bb);
        if (hrc > 0) return {resume_status::at_block, cur_bb, 0ULL};
        if (hrc < 0 && unwind_or_exit(entry_cp.bc_offset)) return exit_res;
    }

    while (cur_bb < bcount) {
        const auto&    bb        = resume_g.blocks[cur_bb];
        const uint32_t head_boff = block_head_bc(resume_g, cur_bb, entry_cp.bc_offset);

        if (at_block_head && bb.host_act_id != UINT16_MAX && host.on_host_block_action != nullptr) {
            uint32_t  next_bb = UINT32_MAX;
            const int arc
                = host.on_host_block_action(host.ctx, bb.host_act_id, cur_bb, ssa_vals, &next_bb);
            if (arc < 0) {
                if (unwind_or_exit(head_boff)) return exit_res;
                continue;
            }
            if (next_bb != UINT32_MAX && next_bb < bcount) {
                arm_edge();
                if (enter_or_exit(next_bb, head_boff)) return exit_res;
                continue;
            }
        }
        at_block_head = false;
        if (inst_pos >= bb.insts.size) return K_RAISED;

        const uint32_t   node_id = bb.insts.data[inst_pos];
        const prim_node& n       = resume_g.nodes[node_id];
        const auto       op      = static_cast<prim_op>(n.op);
        const prim_loc   loc     = resume_g.locs[node_id];

        bool unwound       = false;
        bool ev_wrote_node = false;
        while (ev_cur < bb.ev_end && ev_cur < resume_g.local_events.size()
               && resume_g.local_events[ev_cur].at_prim_pc == node_id) {
            const local_event& ev = resume_g.local_events[ev_cur++];
            if (observer != nullptr && observer->granularity == V16_STEP_LINE_CHANGE
                && !observe_at(node_id, n.op, {ev.bc_offset, ev.py_lineno})) {
                return {resume_status::aborted, 0u, 0ULL};
            }
            const int erc = (host.on_local_event != nullptr) ?
                                host.on_local_event(host.ctx, ev, ssa_vals, &cursor) :
                                default_local_event(
                                    resume_g, ev, ssa_vals, &cursor, val_promoted, slot_promoted
                                );
            if (erc < 0) {
                if (unwind_or_exit(ev.bc_offset)) return exit_res;
                unwound = true;
                break;
            }
            if ((ev.op == local_op::load || ev.op == local_op::load_and_clear)
                && ev.ssa_val_id < ncount) {
                val_defined.set(ev.ssa_val_id);
                if (ev.ssa_val_id == node_id) ev_wrote_node = true;
            }
        }
        if (unwound) continue;

        const bool skip_tramp_line = has_obs && observer->granularity == V16_STEP_LINE_CHANGE
                                     && is_pure_jump_trampoline(resume_g, bb);
        if (!skip_tramp_line && !observe_at(node_id, n.op, loc))
            return {resume_status::aborted, 0u, 0ULL};
        const bool was_prebound = cp_prebound.test(node_id);
        cp_prebound.reset(node_id);

        if (op == prim_op::constant) {
            if (static_cast<const_kind>(n.subop) == const_kind::literal
                && n.lhs < resume_g.consts.size()) {
                ssa_vals[node_id] = resume_g.consts[n.lhs];
                val_defined.set(node_id);
            }
            inst_pos += 1u;
            continue;
        }
        if (op == prim_op::cast && n.lhs < ncount && !val_promoted.test(n.lhs)) {
            const auto src_rep = static_cast<val_rep>(n.policy & 0x3Fu);
            bool       handled = false;
            if (static_cast<cast_kind>(n.subop) == cast_kind::int_to_float_ieee
                && n.rep == val_rep::f64) {
                if (src_rep == val_rep::i64) {
                    ssa_vals[node_id].f64 = static_cast<double>(ssa_vals[n.lhs].i64);
                    handled               = true;
                } else if (src_rep == val_rep::bool_) {
                    ssa_vals[node_id].f64 = (ssa_vals[n.lhs].u64 & 1ULL) != 0ULL ? 1.0 : 0.0;
                    handled               = true;
                }
            } else if (
                static_cast<cast_kind>(n.subop) == cast_kind::widen_exact && n.rep == val_rep::i64
                && src_rep == val_rep::bool_
            ) {
                ssa_vals[node_id].i64 = (ssa_vals[n.lhs].u64 & 1ULL) != 0ULL ? 1 : 0;
                handled               = true;
            }
            if (handled) {
                val_defined.set(node_id);
                inst_pos += 1u;
                continue;
            }
        }
        if (op == prim_op::unary || op == prim_op::binary || op == prim_op::divmod_floor) {
            const val_slot lv = (n.lhs < ncount) ? ssa_vals[n.lhs] : val_slot{};
            const val_slot rv
                = (op != prim_op::unary && n.rhs < ncount) ? ssa_vals[n.rhs] : val_slot{};
            const bool promoted_operand
                = (n.lhs < ncount && val_promoted.test(n.lhs))
                  || (op != prim_op::unary && n.rhs < ncount && val_promoted.test(n.rhs));
            if (!promoted_operand && eval_prim_scalar_node(n, lv, rv, ssa_vals[node_id], true)) {
                val_defined.set(node_id);
                inst_pos += 1u;
                continue;
            }
            if (!is_scalar_rep(n.rep) || host.on_host_prim == nullptr) {
                if (unwind_or_exit(loc.bc_offset)) return exit_res;
                continue;
            }
        } else if (
            op == prim_op::compare
            && !(
                (n.lhs < ncount && val_promoted.test(n.lhs))
                || (n.rhs < ncount && val_promoted.test(n.rhs))
            )
            && eval_prim_scalar_cmp(
                n,
                (n.lhs < ncount) ? ssa_vals[n.lhs] : val_slot{},
                (n.rhs < ncount) ? ssa_vals[n.rhs] : val_slot{},
                ssa_vals[node_id],
                true
            )
        ) {
            val_defined.set(node_id);
            inst_pos += 1u;
            continue;
        } else if (
            op == prim_op::select || op == prim_op::borrow_pin || op == prim_op::depend_watch
            || op == prim_op::guard_pred || op == prim_op::guard_epoch
            || op == prim_op::critical_enter || op == prim_op::critical_exit
            || op == prim_op::span_release
        ) {
            if (op == prim_op::select) {
                const uint32_t cid      = unpack_node_aux_u32(n);
                const uint32_t selected = ((ssa_vals[cid].u64 & 1ULL) != 0ULL) ? n.lhs : n.rhs;
                ssa_vals[node_id]       = ssa_vals[selected];
                if (val_promoted.test(selected))
                    val_promoted.set(node_id);
                else
                    val_promoted.reset(node_id);
                val_defined.set(node_id);
            } else if (op == prim_op::borrow_pin) {
                if (!ev_wrote_node && !was_prebound && n.lhs < ncount
                    && (val_defined.test(n.lhs) || ssa_vals[n.lhs].u64 != 0ULL)) {
                    ssa_vals[node_id] = ssa_vals[n.lhs];
                    if (val_promoted.test(n.lhs))
                        val_promoted.set(node_id);
                    else
                        val_promoted.reset(node_id);
                    val_defined.set(node_id);
                }
            } else if (op == prim_op::guard_pred) {
                if (n.lhs < ncount && val_defined.test(n.lhs)) {
                    const bool pass = ((ssa_vals[n.lhs].u64 & 1ULL) != 0ULL) ^ (n.subop != 0u);
                    if (!pass) {
                        if (unwind_or_exit(loc.bc_offset)) return exit_res;
                        continue;
                    }
                }
            } else if (op == prim_op::critical_enter) {
                if (n.aux_id >= 16u || cg.depth >= 16u
                    || (cursor.active_cs_mask & (1u << n.aux_id)) != 0u)
                    return K_RAISED;
                const uint64_t lhs_obj = (n.lhs < ncount) ? ssa_vals[n.lhs].obj_ref : 0ULL;
                const uint64_t rhs_obj = (n.rhs < ncount) ? ssa_vals[n.rhs].obj_ref : 0ULL;
                if (host.on_lock_cs != nullptr
                    && host.on_lock_cs(host.ctx, n.aux_id, lhs_obj, rhs_obj, &cursor) < 0) {
                    if (unwind_or_exit(loc.bc_offset)) return exit_res;
                    continue;
                }
                cursor.active_cs_mask |= static_cast<uint16_t>(1u << n.aux_id);
                cg.order[cg.depth++]  = static_cast<uint8_t>(n.aux_id);
                ssa_vals[node_id].u64 = n.aux_id;
                val_defined.set(node_id);
            } else if (op == prim_op::critical_exit) {
                const auto s = static_cast<uint16_t>(ssa_vals[n.lhs].u64);
                if (cg.depth == 0u || cg.order[cg.depth - 1u] != s) return K_RAISED;
                --cg.depth;
                cursor.active_cs_mask = static_cast<uint16_t>(cursor.active_cs_mask & ~(1u << s));
                if (host.on_unlock_cs != nullptr) (void)host.on_unlock_cs(host.ctx, s, &cursor);
            } else if (op == prim_op::span_release) {
                const auto s = static_cast<uint8_t>(ssa_vals[n.lhs].u64);
                if (s < V16_MAX_STREAMS && (cursor.active_span_mask & (1u << s)) != 0u) {
                    cursor.active_span_mask
                        = static_cast<uint16_t>(cursor.active_span_mask & ~(1u << s));
                    if (host.on_release_span != nullptr) host.on_release_span(host.ctx, s, &cursor);
                }
            }
            inst_pos += 1u;
            continue;
        } else if (op == prim_op::region_branch || op == prim_op::region_jump) {
            const bool take_t
                = (op != prim_op::region_branch) || ((ssa_vals[n.lhs].u64 & 1ULL) != 0ULL);
            const uint32_t target_bb = take_t ? n.aux_id : n.extra_u16;
            const auto     eargs     = bb.edge_args[take_t ? 0u : 1u].span();
            if (target_bb == PRIM_RETURN_BB) {
                val_slot     rvals_stack[16]{};
                val_rep      rreps_stack[16]{};
                const size_t rcnt = eargs.size() <= 16u ? eargs.size() : 16u;
                for (size_t i = 0; i < rcnt; ++i) {
                    rvals_stack[i] = ssa_vals[eargs[i]];
                    rreps_stack[i] = val_promoted.test(eargs[i]) ? val_rep::obj_ref :
                                                                   resume_g.nodes[eargs[i]].rep;
                }
                uint64_t out_obj = (rcnt > 0u) ? rvals_stack[0].u64 : 0ULL;
                if (host.on_return != nullptr
                    && host.on_return(host.ctx, {rvals_stack, rcnt}, {rreps_stack, rcnt}, &out_obj)
                           < 0) {
                    if (unwind_or_exit(loc.bc_offset)) return exit_res;
                    continue;
                }
                return {resume_status::returned, 0u, out_obj};
            }
            if (target_bb >= bcount) return K_RAISED;
            const auto params = resume_g.blocks[target_bb].params.span();
            if (params.size() != eargs.size()) return K_RAISED;
            uint8_t  param_prom[32]{};
            uint8_t* param_promoted = param_prom;
            if (params.size() > 32u) {
                auto wide = scratch.alloc_array<uint8_t>(params.size());
                if (wide.empty()) return K_RAISED;
                param_promoted = wide.data();
            }
            for (size_t p = 0; p < params.size(); ++p) {
                param_stage[p]    = ssa_vals[eargs[p]];
                param_promoted[p] = val_promoted.test(eargs[p]) ? 1u : 0u;
            }
            for (size_t p = 0; p < params.size(); ++p) {
                ssa_vals[params[p]] = param_stage[p];
                if (param_promoted[p] != 0u)
                    val_promoted.set(params[p]);
                else
                    val_promoted.reset(params[p]);
                val_defined.set(params[p]);
            }
            arm_edge();
            if (enter_or_exit(target_bb, loc.bc_offset)) return exit_res;
            continue;
        } else if (op == prim_op::deopt_continue) {
            if (unwind_or_exit(loc.bc_offset)) return exit_res;
            continue;
        }

        if (op == prim_op::box && n.lhs < ncount && val_promoted.test(n.lhs)) {
            ssa_vals[node_id] = ssa_vals[n.lhs];
            val_promoted.set(node_id);
            val_defined.set(node_id);
            inst_pos += 1u;
            continue;
        }
        prim_node host_n = n;
        if (op == prim_op::unary || op == prim_op::cast || op == prim_op::binary
            || op == prim_op::divmod_floor || op == prim_op::compare) {
            host_n.policy = static_cast<uint8_t>(
                (n.policy & 0x3Fu)
                | ((n.lhs < ncount && val_promoted.test(n.lhs)) ? HOST_PRIM_LHS_PROMOTED : 0u)
                | ((op != prim_op::unary && op != prim_op::cast && n.rhs < ncount
                    && val_promoted.test(n.rhs)) ?
                       HOST_PRIM_RHS_PROMOTED :
                       0u)
            );
        }
        const int hrc
            = host.on_host_prim == nullptr ?
                  -1 :
                  host.on_host_prim(
                      host.ctx, node_id, host_n, resume_g.extra_args_of(n), ssa_vals, &cursor
                  );
        if (hrc < 0) {
            if (unwind_or_exit(loc.bc_offset)) return exit_res;
            continue;
        }
        if (n.rep != val_rep::void_) val_defined.set(node_id);
        if (hrc > 0)
            val_promoted.set(node_id);
        else
            val_promoted.reset(node_id);
        if (op == prim_op::alloc_virt && n.rhs < 64u) {
            const uint64_t h = ssa_vals[node_id].obj_ref;
            vhandles[n.rhs]  = h;
            if (h != 0ULL)
                cursor.virt_materialized_mask |= (1ULL << n.rhs);
            else
                cursor.virt_materialized_mask &= ~(1ULL << n.rhs);
        }
        inst_pos += 1u;
    }
    return K_RAISED;
}

}   // namespace v16::prim
