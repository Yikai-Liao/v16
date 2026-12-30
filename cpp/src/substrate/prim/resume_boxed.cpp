// SPDX-License-Identifier: MIT
#include "substrate/prim/stepper.hpp"

#include <algorithm>
#include <cstring>
#include <new>

#include "substrate/prim/edge_ownership.hpp"
#include "substrate/prim/scalar_eval.hpp"

namespace v16::prim {
namespace {

using substrate::arena_vec;
using substrate::compile_arena;

struct Freezer {
    uint8_t* base = nullptr;
    size_t   off  = sizeof(prim_graph);
    bool     ok   = true;

    template<class T>
    T* copy(const T* src, size_t cnt) noexcept {
        constexpr size_t mask = alignof(T) - 1u;
        if (!ok || off > SIZE_MAX - mask) {
            ok = false;
            return nullptr;
        }
        off = (off + mask) & ~mask;
        if (cnt > (SIZE_MAX - off) / sizeof(T)) {
            ok = false;
            return nullptr;
        }
        T* dst = base ? reinterpret_cast<T*>(base + off) : nullptr;
        if (dst && cnt) std::memcpy(dst, src, cnt * sizeof(T));
        off += cnt * sizeof(T);
        return dst;
    }

    template<class T>
    void vec(const arena_vec<T>& s, arena_vec<T>& d) noexcept {
        T* p = copy(s.data(), s.size());
        if (base) d = arena_vec<T>::from_frozen_span(p, s.size());
    }

    template<class T>
    void list(const pod_list<T>& s, pod_list<T>& d) noexcept {
        T* p = copy(s.data, s.size);
        if (base) d = {p, s.size, s.size};
    }

    void visit(const prim_graph& s, prim_graph& d) noexcept {
        vec(s.nodes, d.nodes);
        vec(s.locs, d.locs);
        vec(s.consts, d.consts);
        vec(s.const_reps, d.const_reps);
        vec(s.blocks, d.blocks);
        vec(s.arg_pool, d.arg_pool);
        vec(s.rep_pairs, d.rep_pairs);
        vec(s.local_events, d.local_events);
        vec(s.cutpoints, d.cutpoints);
        vec(s.slot_map_bytes, d.slot_map_bytes);
        vec(s.exc_ranges, d.exc_ranges);
        vec(s.opt_to_resume_pc, d.opt_to_resume_pc);
        for (size_t i = 0; i < s.blocks.size(); ++i) {
            prim_block dummy{};
            auto&      b = base ? d.blocks[i] : dummy;
            list(s.blocks[i].params, b.params);
            list(s.blocks[i].insts, b.insts);
            list(s.blocks[i].in_edges, b.in_edges);
            list(s.blocks[i].edge_args[0], b.edge_args[0]);
            list(s.blocks[i].edge_args[1], b.edge_args[1]);
        }
        for (size_t i = 0; i < s.cutpoints.size(); ++i) {
            const uint16_t cnt = s.cutpoints[i].virt_obj_count;
            if (cnt && s.cutpoints[i].virt_plans) {
                auto* p = copy(s.cutpoints[i].virt_plans, cnt);
                if (base) d.cutpoints[i].virt_plans = p;
            }
        }
    }
};

struct span_guard {
    step_cursor*       cur          = nullptr;
    const resume_host* host         = nullptr;
    bool               armed        = true;
    bool               ephemeral_vm = false;

    ~span_guard() noexcept {
        if (!armed || !cur) return;
        if (ephemeral_vm) cur->virt_materialized_mask = 0ULL;
        for (uint8_t s = 0; s < V16_MAX_STREAMS; ++s) {
            const auto bit = uint16_t(1u << s);
            if (cur->active_span_mask & bit) {
                cur->active_span_mask &= ~bit;
                if (host && host->on_release_span) host->on_release_span(host->ctx, s, cur);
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

    void unlock_lifo() noexcept {
        while (cur && depth) {
            const uint8_t s   = order[--depth];
            const auto    bit = uint16_t(1u << s);
            if (!(cur->active_cs_mask & bit)) continue;
            cur->active_cs_mask &= ~bit;
            if (host && host->on_unlock_cs) (void)host->on_unlock_cs(host->ctx, s, cur);
        }
    }
    ~cs_guard() noexcept {
        if (armed) unlock_lifo();
    }
};

/// Resolve a frame local or temporary slot inside step_cursor.
[[nodiscard]] val_slot* cursor_slot(
    step_cursor& cur, uint16_t idx, bool* bound = nullptr, uint16_t len = 1u
) noexcept {
    if (idx < V16_HOT_SLOTS) {
        if (uint32_t(idx) + len > V16_HOT_SLOTS) return nullptr;
        if (bound) *bound = ((cur.assigned_mask_lo >> idx) & 1u) != 0u;
        return &cur.slots[idx];
    }
    const uint32_t e = uint32_t(idx - V16_HOT_SLOTS);
    if (!cur.ext_locals || e + len > cur.ext_locals_count || (bound && !cur.ext_assigned))
        return nullptr;
    if (bound) *bound = cur.ext_assigned[e] != 0u;
    return &cur.ext_locals[e];
}

/// Return true if bb is an RC-only edge-split jump trampoline without user source events.
[[nodiscard]] bool is_jump_trampoline(const prim_graph& g, const prim_block& bb) noexcept {
    if (bb.insts.empty() || bb.ev_begin != bb.ev_end) return false;
    for (uint32_t i = 0u; i + 1u < bb.insts.size; ++i) {
        const auto op = prim_op(g.nodes[bb.insts.data[i]].op);
        if (op != prim_op::retain_ref && op != prim_op::release_ref) return false;
    }
    const auto& t = g.nodes[bb.insts.data[bb.insts.size - 1u]];
    return prim_op(t.op) == prim_op::region_jump && t.aux_id != PRIM_RETURN_BB;
}

/// Return block entry bytecode offset or fallback when bb has no located instruction.
[[nodiscard]] uint32_t head_bc(const prim_graph& g, uint32_t bb_id, uint32_t fb) noexcept {
    const auto& bb = g.blocks[bb_id];
    return (!bb.insts.empty() && bb.insts.data[0] < g.locs.size()) ?
               g.locs[bb.insts.data[0]].bc_offset :
               fb;
}

constexpr resume_result K_RAISED{resume_status::raised, 0u, 0ULL};
enum : uint8_t { F_DEF = 1u, F_PRE = 2u, F_PROM = 4u };

struct ResumeVM {
    const prim_graph&    g;
    step_cursor&         cur;
    const cutpoint_desc& cp;
    const resume_host&   host;
    const step_observer* obs;
    span_guard&          sg;
    cs_guard&            cg;
    compile_arena&       arena;
    size_t               ncnt;
    size_t               bcnt;
    val_slot*            vals     = nullptr;
    val_slot*            pstage   = nullptr;
    uint8_t*             vfl      = nullptr;
    uint8_t*             rvis     = nullptr;
    uint32_t*            rq       = nullptr;
    uint64_t*            vhandles = nullptr;
    uint8_t              sprom[V16_MAX_LOCALS]{};
    uint64_t             local_virt[64]{};
    val_slot             stk_stage[32]{};
    uint32_t             cur_bb    = UINT32_MAX;
    uint32_t             ip        = 0u;
    uint32_t             ev_cur    = 0u;
    uint32_t             last_bc   = 0u;
    uint32_t             last_bb   = 0u;
    uint32_t             edge_bc   = 0u;
    uint32_t             edge_bb   = 0u;
    int32_t              prev_ln   = V16_NO_LINE;
    bool                 has_obs   = false;
    bool                 can_ho    = false;
    bool                 has_pos   = false;
    bool                 edge_pend = false;
    uint64_t             steps     = 0u;
    resume_result        exit_res  = K_RAISED;

    bool def(uint32_t i) const noexcept { return i < ncnt && (vfl[i] & F_DEF) != 0u; }
    bool prom(uint32_t i) const noexcept { return i < ncnt && (vfl[i] & F_PROM) != 0u; }
    void set_prom(uint32_t i, bool p) noexcept {
        vfl[i] = p ? uint8_t(vfl[i] | F_PROM) : uint8_t(vfl[i] & ~F_PROM);
    }

    /// Execute default local_event transitions directly against cursor slots.
    [[nodiscard]] int exec_local_ev(const local_event& ev) noexcept {
        bool      bound = false;
        val_slot* tgt   = cursor_slot(cur, ev.slot_idx, &bound);
        if (!tgt || ev.slot_idx >= V16_MAX_LOCALS) return -1;
        auto set_b = [&](bool b) noexcept {
            if (ev.slot_idx < V16_HOT_SLOTS) {
                const uint32_t bit = 1u << ev.slot_idx;
                cur.assigned_mask_lo
                    = b ? (cur.assigned_mask_lo | bit) : (cur.assigned_mask_lo & ~bit);
            } else {
                cur.ext_assigned[ev.slot_idx - V16_HOT_SLOTS] = uint8_t{b};
            }
        };
        switch (ev.op) {
        case local_op::load:
            if (!bound) return -1;
            vals[ev.ssa_val_id] = *tgt;
            set_prom(ev.ssa_val_id, sprom[ev.slot_idx] != 0u);
            return 0;
        case local_op::load_and_clear:
            vals[ev.ssa_val_id] = bound ? *tgt : val_slot{};
            set_prom(ev.ssa_val_id, bound && sprom[ev.slot_idx] != 0u);
            *tgt = {};
            set_b(false);
            return 0;
        case local_op::store: {
            *tgt               = vals[ev.ssa_val_id];
            sprom[ev.slot_idx] = uint8_t{prom(ev.ssa_val_id)};
            const bool obj = ev.ssa_val_id < ncnt && g.nodes[ev.ssa_val_id].rep == val_rep::obj_ref;
            set_b(!obj || tgt->obj_ref != 0ULL);
            return 0;
        }
        case local_op::del:
            if (!bound) return -1;
            *tgt               = {};
            sprom[ev.slot_idx] = 0u;
            set_b(false);
            return 0;
        }
        return -1;
    }

    /// Return true if goal_bb is reachable from start_bb in g.
    [[nodiscard]] bool reaches(uint32_t start_bb, uint32_t goal_bb) noexcept {
        if (start_bb >= bcnt || goal_bb >= bcnt) return false;
        if (start_bb == goal_bb) return true;
        std::memset(rvis, 0, bcnt);
        uint32_t h     = 0u;
        uint32_t t     = 0u;
        rvis[start_bb] = 1u;
        rq[t++]        = start_bb;
        while (h < t) {
            bool hit = false;
            (void)for_each_term_edge(g, rq[h++], [&](uint32_t s, uint8_t) noexcept {
                if (s == goal_bb) return !(hit = true);
                if (s < bcnt && !rvis[s]) {
                    rvis[s] = 1u;
                    rq[t++] = s;
                }
                return true;
            });
            if (hit) return true;
        }
        return false;
    }

    /// Allocate scratch buffers, bind literal constants, cutpoint slots, and virtual objects.
    [[nodiscard]] bool init() noexcept {
        size_t max_p = 0u;
        for (const auto& blk : g.blocks) max_p = std::max<size_t>(max_p, blk.params.size);
        auto sbuf = arena.alloc_array<val_slot>(ncnt);
        auto fbuf = arena.alloc_array<uint8_t>(ncnt);
        auto vbuf = arena.alloc_array<uint8_t>(bcnt);
        auto qbuf = arena.alloc_array<uint32_t>(bcnt);
        pstage    = max_p > 32u ? arena.alloc_array<val_slot>(max_p).data() : stk_stage;
        if (arena.oom() || sbuf.empty() || fbuf.empty() || vbuf.empty() || qbuf.empty() || !pstage)
            return false;
        std::memset(sbuf.data(), 0, ncnt * sizeof(val_slot));
        std::memset(fbuf.data(), 0, ncnt);
        vals = sbuf.data();
        vfl  = fbuf.data();
        rvis = vbuf.data();
        rq   = qbuf.data();

        for (size_t i = 0; i < ncnt; ++i) {
            const auto& n = g.nodes[i];
            if (prim_op(n.op) == prim_op::constant && const_kind(n.subop) == const_kind::literal
                && n.lhs < g.consts.size()) {
                vals[i] = g.consts[n.lhs];
                vfl[i] |= F_DEF;
            }
        }
        arena_vec<slot_binding> binds(arena);
        if (!decode_cp_slots(g, cp, binds)) return false;
        for (const auto& b : binds) {
            if (b.ssa_val_id < ncnt)
                if (const val_slot* s = cursor_slot(cur, b.slot_idx)) {
                    vals[b.ssa_val_id] = *s;
                    vfl[b.ssa_val_id] |= F_DEF | F_PRE;
                }
        }
        if (cur.virt_materialized_mask && !host.virt_handles) return false;
        vhandles = host.virt_handles ? host.virt_handles : local_virt;
        for (uint16_t v = 0; v < cp.virt_obj_count && cp.virt_plans; ++v) {
            const auto& pl = cp.virt_plans[v];
            if (pl.virt_obj_id >= 64u) return false;
            const uint64_t bit = 1ULL << pl.virt_obj_id;
            if (cur.virt_materialized_mask & bit) {
                if (!vhandles[pl.virt_obj_id]) return false;
                continue;
            }
            const val_slot* fb = pl.field_count ?
                                     cursor_slot(cur, pl.field_start, nullptr, pl.field_count) :
                                     nullptr;
            if (pl.field_count && !fb) return false;
            uint64_t h = 0ULL;
            if (host.on_materialize_virt) {
                if (host.on_materialize_virt(host.ctx, pl, fb, &h) < 0 || !h) return false;
            } else if (host.virt_handles) {
                return false;
            } else {
                h = 0x70000000ULL + pl.virt_obj_id;
            }
            vhandles[pl.virt_obj_id] = h;
            cur.virt_materialized_mask |= bit;
        }
        if (cur.virt_materialized_mask) {
            for (size_t i = 0; i < ncnt; ++i) {
                const auto& n = g.nodes[i];
                if (prim_op(n.op) == prim_op::alloc_virt && n.rhs < 64u
                    && ((cur.virt_materialized_mask >> n.rhs) & 1ULL)) {
                    if (!vhandles[n.rhs]) return false;
                    vals[i].obj_ref = vhandles[n.rhs];
                    vfl[i] |= F_DEF;
                }
            }
        }
        for (bool chg = true; chg;) {
            chg = false;
            for (size_t i = 0; i < ncnt; ++i) {
                const auto& n = g.nodes[i];
                if (prim_op(n.op) == prim_op::borrow_pin && !def(uint32_t(i)) && def(n.lhs)) {
                    vals[i] = vals[n.lhs];
                    set_prom(uint32_t(i), prom(n.lhs));
                    vfl[i] |= F_DEF;
                    chg = true;
                }
            }
        }
        for (uint32_t b = 0; b < uint32_t(bcnt) && cur_bb == UINT32_MAX; ++b) {
            const auto sp = g.blocks[b].insts.span();
            for (uint32_t k = 0; k < sp.size(); ++k)
                if (sp[k] == cp.resume_prim_pc) {
                    cur_bb = b;
                    ip     = k;
                    break;
                }
        }
        if (cur_bb == UINT32_MAX) return false;
        ev_cur  = std::max(cp.resume_ev_idx, g.blocks[cur_bb].ev_begin);
        has_obs = obs && obs->on_step;
        can_ho  = !has_obs && host.on_try_enter_block;
        last_bc = cp.bc_offset;
        last_bb = cur_bb;
        return true;
    }

    [[nodiscard]] bool observe(uint32_t pc, uint8_t opc, prim_loc loc) noexcept {
        bool back = false;
        if (loc.py_lineno != V16_NO_LINE) {
            back      = edge_pend
                        && (loc.bc_offset < edge_bc
                            || (loc.bc_offset == edge_bc && reaches(cur_bb, edge_bb)));
            edge_pend = false;
            last_bc   = loc.bc_offset;
            last_bb   = cur_bb;
            has_pos   = true;
        }
        if (!has_obs) return true;
        if (obs->granularity == V16_STEP_EVERY_PRIM) {
            cur.prim_pc = pc;
            return obs->on_step(obs->ctx, pc, opc, loc, &cur) == V16_STEP_CONTINUE;
        }
        if (loc.py_lineno != V16_NO_LINE && (loc.py_lineno != prev_ln || back)) {
            prev_ln     = loc.py_lineno;
            cur.prim_pc = pc;
            return obs->on_step(obs->ctx, pc, opc, loc, &cur) == V16_STEP_CONTINUE;
        }
        return true;
    }

    [[nodiscard]] int handoff(uint32_t dst_bb) noexcept {
        if (!can_ho || (!host.virt_handles && cur.virt_materialized_mask)) return 0;
        const int rc = host.on_try_enter_block(host.ctx, dst_bb, vals, &cur);
        if (rc > 0) {
            sg.armed = false;
            cg.armed = false;
        }
        return rc;
    }

    [[nodiscard]] int enter_bb(uint32_t dst_bb) noexcept {
        cur_bb       = dst_bb;
        ip           = 0u;
        ev_cur       = g.blocks[cur_bb].ev_begin;
        const int rc = handoff(cur_bb);
        if (rc > 0) exit_res = {resume_status::at_block, cur_bb, 0ULL};
        return rc;
    }

    [[nodiscard]] bool unwind(uint32_t bc_off) noexcept {
        edge_pend = false;
        cg.unlock_lifo();
        std::memset(rvis, 0, bcnt);
        for (size_t d = 0u; d < bcnt; ++d) {
            bool hit = false;
            for (const exc_range& r : g.exc_ranges) {
                if (r.start_bc_offset > bc_off || bc_off >= r.end_bc_offset
                    || r.handler_bb_id >= bcnt || rvis[r.handler_bb_id])
                    continue;
                rvis[r.handler_bb_id] = 1u;
                hit                   = true;
                const int rc          = enter_bb(r.handler_bb_id);
                if (rc >= 0) return rc > 0;
                bc_off = head_bc(g, cur_bb, bc_off);
                break;
            }
            if (!hit) break;
        }
        if (host.on_unhandled_exc) (void)host.on_unhandled_exc(host.ctx, bc_off);
        exit_res = K_RAISED;
        return true;
    }

    /// Execute terminator jump/branch or function return.
    [[nodiscard]] bool step_term(const prim_block& bb, const prim_node& n, prim_loc loc) noexcept {
        const bool     take_t = prim_op(n.op) != prim_op::region_branch || (vals[n.lhs].u64 & 1ULL);
        const uint32_t tbb    = take_t ? n.aux_id : n.extra_u16;
        const auto     eargs  = bb.edge_args[take_t ? 0u : 1u].span();
        if (tbb == PRIM_RETURN_BB) {
            val_slot     rv[16]{};
            val_rep      rr[16]{};
            const size_t rcnt = std::min<size_t>(eargs.size(), 16u);
            for (size_t i = 0; i < rcnt; ++i) {
                rv[i] = vals[eargs[i]];
                rr[i] = prom(eargs[i]) ? val_rep::obj_ref : g.nodes[eargs[i]].rep;
            }
            uint64_t out = rcnt ? rv[0].u64 : 0ULL;
            if (host.on_return && host.on_return(host.ctx, {rv, rcnt}, {rr, rcnt}, &out) < 0)
                return unwind(loc.bc_offset);
            exit_res = {resume_status::returned, 0u, out};
            return true;
        }
        if (tbb >= bcnt || g.blocks[tbb].params.size != eargs.size()) {
            exit_res = K_RAISED;
            return true;
        }
        const auto ps = g.blocks[tbb].params.span();
        uint8_t    stk_p[32]{};
        uint8_t*   pp = ps.size() > 32u ? arena.alloc_array<uint8_t>(ps.size()).data() : stk_p;
        if (!pp) {
            exit_res = K_RAISED;
            return true;
        }
        for (size_t p = 0; p < ps.size(); ++p) {
            pstage[p] = vals[eargs[p]];
            pp[p]     = uint8_t{prom(eargs[p])};
        }
        for (size_t p = 0; p < ps.size(); ++p) {
            vals[ps[p]] = pstage[p];
            set_prom(ps[p], pp[p] != 0u);
            vfl[ps[p]] |= F_DEF;
        }
        if (has_pos && !edge_pend) {
            edge_pend = true;
            edge_bb   = last_bb;
            edge_bc   = last_bc;
        }
        const int rc = enter_bb(tbb);
        return rc > 0 || (rc < 0 && unwind(head_bc(g, cur_bb, loc.bc_offset)));
    }

    /// Run boxed continuation loop until return, unhandled exception, abort, or compiled handoff.
    [[nodiscard]] resume_result run() noexcept {
        using enum prim_op;
        if (cur.fault_kind == V16_FAULT_CALLEE_EXC) {
            cur.fault_kind = V16_FAULT_NONE;
            if (unwind(cp.bc_offset)) return exit_res;
        } else if (host.entry_is_post_call && ip == 0u && ev_cur == g.blocks[cur_bb].ev_begin) {
            const int rc = handoff(cur_bb);
            if (rc > 0) return {resume_status::at_block, cur_bb, 0ULL};
            if (rc < 0 && unwind(cp.bc_offset)) return exit_res;
        }

        while (cur_bb < bcnt) {
            const auto& bb = g.blocks[cur_bb];
            if (ip >= bb.insts.size) return K_RAISED;

            const uint32_t id       = bb.insts.data[ip];
            ++steps;
            const auto&    n        = g.nodes[id];
            const auto     op       = prim_op(n.op);
            const prim_loc loc      = g.locs[id];
            bool           unw      = false;
            bool           ev_wrote = false;

            while (ev_cur < bb.ev_end && ev_cur < g.local_events.size()
                   && g.local_events[ev_cur].at_prim_pc == id) {
                const auto& ev = g.local_events[ev_cur++];
                if (obs && obs->granularity == V16_STEP_LINE_CHANGE
                    && !observe(id, n.op, {ev.bc_offset, ev.py_lineno}))
                    return {resume_status::aborted, 0u, 0ULL};
                const int erc = host.on_local_event ?
                                    host.on_local_event(host.ctx, ev, vals, &cur) :
                                    exec_local_ev(ev);
                if (erc < 0) {
                    if (unwind(ev.bc_offset)) return exit_res;
                    unw = true;
                    break;
                }
                if ((ev.op == local_op::load || ev.op == local_op::load_and_clear)
                    && ev.ssa_val_id < ncnt) {
                    vfl[ev.ssa_val_id] |= F_DEF;
                    ev_wrote |= ev.ssa_val_id == id;
                }
            }
            if (unw) continue;

            const bool skip
                = has_obs && obs->granularity == V16_STEP_LINE_CHANGE && is_jump_trampoline(g, bb);
            if (!skip && !observe(id, n.op, loc)) return {resume_status::aborted, 0u, 0ULL};
            const bool was_pre = (vfl[id] & F_PRE) != 0u;
            vfl[id] &= ~F_PRE;

            if (op == constant) {
                if (const_kind(n.subop) == const_kind::literal && n.lhs < g.consts.size()) {
                    vals[id] = g.consts[n.lhs];
                    vfl[id] |= F_DEF;
                }
                ++ip;
                continue;
            }
            if (op == cast && n.lhs < ncnt && !prom(n.lhs)) {
                const auto sr = val_rep(n.policy & 0x3Fu);
                const auto ck = cast_kind(n.subop);
                if (ck == cast_kind::int_to_float_ieee && n.rep == val_rep::f64
                    && (sr == val_rep::i64 || sr == val_rep::bool_)) {
                    vals[id].f64 = sr == val_rep::i64 ? double(vals[n.lhs].i64) :
                                                        double(vals[n.lhs].u64 & 1ULL);
                    vfl[id] |= F_DEF;
                    ++ip;
                    continue;
                }
                if (ck == cast_kind::widen_exact && n.rep == val_rep::i64 && sr == val_rep::bool_) {
                    vals[id].i64 = int64_t(vals[n.lhs].u64 & 1ULL);
                    vfl[id] |= F_DEF;
                    ++ip;
                    continue;
                }
            }
            const val_slot lv = n.lhs < ncnt ? vals[n.lhs] : val_slot{};
            const val_slot rv = n.rhs < ncnt ? vals[n.rhs] : val_slot{};
            if (op == unary || op == binary || op == divmod_floor) {
                const bool p = prom(n.lhs) || (op != unary && prom(n.rhs));
                if (!p
                    && eval_prim_scalar_node(
                        n, lv, op == unary ? val_slot{} : rv, vals[id], true
                    )) {
                    vfl[id] |= F_DEF;
                    ++ip;
                    continue;
                }
                if (!is_scalar_rep(n.rep) || !host.on_host_prim) {
                    if (unwind(loc.bc_offset)) return exit_res;
                    continue;
                }
            } else if (
                op == compare && !prom(n.lhs) && !prom(n.rhs)
                && eval_prim_scalar_cmp(n, lv, rv, vals[id], true)
            ) {
                vfl[id] |= F_DEF;
                ++ip;
                continue;
            } else if (
                op == select || op == borrow_pin || op == depend_watch || op == guard_pred
                || op == guard_epoch || op == critical_enter || op == critical_exit
                || op == span_release
            ) {
                if (op == select) {
                    const uint32_t sel = (vals[unpack_node_aux_u32(n)].u64 & 1ULL) ? n.lhs : n.rhs;
                    vals[id]           = vals[sel];
                    set_prom(id, prom(sel));
                    vfl[id] |= F_DEF;
                } else if (
                    op == borrow_pin && !ev_wrote && !was_pre && n.lhs < ncnt
                    && (def(n.lhs) || vals[n.lhs].u64 != 0ULL)
                ) {
                    vals[id] = vals[n.lhs];
                    set_prom(id, prom(n.lhs));
                    vfl[id] |= F_DEF;
                } else if (
                    op == guard_pred && def(n.lhs)
                    && !(((vals[n.lhs].u64 & 1ULL) != 0ULL) ^ (n.subop != 0u))
                ) {
                    if (unwind(loc.bc_offset)) return exit_res;
                    continue;
                } else if (op == critical_enter) {
                    if (n.aux_id >= 16u || cg.depth >= 16u
                        || (cur.active_cs_mask & (1u << n.aux_id)))
                        return K_RAISED;
                    if (host.on_lock_cs
                        && host.on_lock_cs(host.ctx, n.aux_id, lv.obj_ref, rv.obj_ref, &cur) < 0) {
                        if (unwind(loc.bc_offset)) return exit_res;
                        continue;
                    }
                    cur.active_cs_mask |= uint16_t(1u << n.aux_id);
                    cg.order[cg.depth++] = uint8_t(n.aux_id);
                    vals[id].u64         = n.aux_id;
                    vfl[id] |= F_DEF;
                } else if (op == critical_exit) {
                    const auto s = uint16_t(lv.u64);
                    if (!cg.depth || cg.order[cg.depth - 1u] != s) return K_RAISED;
                    --cg.depth;
                    cur.active_cs_mask &= ~uint16_t(1u << s);
                    if (host.on_unlock_cs) (void)host.on_unlock_cs(host.ctx, s, &cur);
                } else if (op == span_release) {
                    const auto s = uint8_t(lv.u64);
                    if (s < V16_MAX_STREAMS && (cur.active_span_mask & (1u << s))) {
                        cur.active_span_mask &= ~uint16_t(1u << s);
                        if (host.on_release_span) host.on_release_span(host.ctx, s, &cur);
                    }
                }
                ++ip;
                continue;
            } else if (op == region_branch || op == region_jump) {
                if (step_term(bb, n, loc)) return exit_res;
                continue;
            } else if (op == deopt_continue) {
                if (unwind(loc.bc_offset)) return exit_res;
                continue;
            }

            if (op == box && prom(n.lhs)) {
                vals[id] = lv;
                vfl[id] |= F_DEF | F_PROM;
                ++ip;
                continue;
            }
            prim_node hn = n;
            if (op == unary || op == cast || op == binary || op == divmod_floor || op == compare) {
                const uint8_t lp = prom(n.lhs) ? HOST_PRIM_LHS_PROMOTED : 0u;
                const uint8_t rp
                    = (op != unary && op != cast && prom(n.rhs)) ? HOST_PRIM_RHS_PROMOTED : 0u;
                hn.policy = uint8_t((n.policy & 0x3Fu) | lp | rp);
            }
            const int hrc
                = host.on_host_prim ?
                      host.on_host_prim(host.ctx, id, hn, g.extra_args_of(n), vals, &cur) :
                      -1;
            if (hrc < 0) {
                if (unwind(loc.bc_offset)) return exit_res;
                continue;
            }
            if (n.rep != val_rep::void_) vfl[id] |= F_DEF;
            set_prom(id, hrc > 0);
            if (op == alloc_virt && n.rhs < 64u) {
                const uint64_t h           = vals[id].obj_ref;
                vhandles[n.rhs]            = h;
                cur.virt_materialized_mask = h ? (cur.virt_materialized_mask | (1ULL << n.rhs)) :
                                                 (cur.virt_materialized_mask & ~(1ULL << n.rhs));
            }
            ++ip;
        }
        return K_RAISED;
    }
};

}   // namespace

/// Deep-freeze src into a single 64B-aligned heap slab independent of compile_arena.
const prim_graph* freeze_prim_graph(const prim_graph& src) noexcept {
    prim_graph dummy;
    Freezer    fz;
    fz.visit(src, dummy);
    if (!fz.ok) return nullptr;
    void* mem = ::operator new(fz.off, std::align_val_t{64}, std::nothrow);
    if (!mem) return nullptr;
    auto* dst = new (mem) prim_graph();
    fz.base   = static_cast<uint8_t*>(mem);
    fz.off    = sizeof(prim_graph);
    fz.visit(src, *dst);
    dst->arena       = nullptr;
    dst->is_frozen   = true;
    dst->local_count = src.local_count;
    dst->virt_count  = src.virt_count;
    return dst;
}

/// Release a heap-frozen prim_graph created by freeze_prim_graph.
void free_frozen_prim_graph(void* ctx) noexcept {
    if (!ctx) return;
    static_cast<prim_graph*>(ctx)->~prim_graph();
    ::operator delete(ctx, std::align_val_t{64});
}

/// Execute resume_g from entry_cp with RAII critical-section and stream-span cleanup.
resume_result resume_boxed(
    const prim_graph&    resume_g,
    step_cursor&         cursor,
    const cutpoint_desc& entry_cp,
    const resume_host&   host,
    const step_observer* observer
) noexcept {
    cursor.active_cs_mask   = uint16_t(entry_cp.active_cs_mask);
    cursor.active_span_mask = uint16_t(entry_cp.active_span_mask);
    span_guard sg{&cursor, &host, true, host.virt_handles == nullptr};
    cs_guard   cg{&cursor, &host};
    for (uint8_t s = 0; s < 16u; ++s)
        if (cursor.active_cs_mask & (1u << s)) cg.order[cg.depth++] = s;
    cg.unlock_lifo();
    if (resume_g.oom() || resume_g.blocks.empty() || resume_g.nodes.empty()) return K_RAISED;

    dct8::lexical_scope scope;
    compile_arena       scratch(scope);
    ResumeVM            vm{
        resume_g,
        cursor,
        entry_cp,
        host,
        observer,
        sg,
        cg,
        scratch,
        resume_g.nodes.size(),
        resume_g.blocks.size()
    };
    auto res  = vm.init() ? vm.run() : K_RAISED;
    res.steps = vm.steps;
    return res;
}

}   // namespace v16::prim
