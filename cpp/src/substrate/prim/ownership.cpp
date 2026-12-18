// SPDX-License-Identifier: MIT
#include "substrate/prim/stepper.hpp"

#include <algorithm>
#include <array>

#include "substrate/prim/edge_ownership.hpp"

namespace v16::prim {
namespace {

using substrate::arena_vec;
using substrate::compile_arena;

struct obj_facts {
    arena_vec<uint8_t>     non_null, atomic_leaf;
    arena_vec<borrow_kind> bkind;

    explicit obj_facts(compile_arena& a) noexcept : non_null(a), atomic_leaf(a), bkind(a) {}
};

struct cs_state {
    uint32_t                 mask = 0u;
    std::array<uint32_t, 16> tok{};
    constexpr cs_state() noexcept { tok.fill(UINT32_MAX); }
    [[nodiscard]] bool operator==(const cs_state&) const noexcept = default;
};

/// Compute lattice meet of two borrow kinds.
[[nodiscard]] constexpr borrow_kind join_borrow(borrow_kind a, borrow_kind b) noexcept {
    return a == b ? a : borrow_kind::none;
}

/// Chase passthrough borrow pins and self-identical selects to their root SSA value.
[[nodiscard]] uint32_t owner_root(const prim_graph& g, uint32_t id) noexcept {
    const size_t n = g.nodes.size();
    for (size_t s = 0; s < n && id < n; ++s) {
        const auto& nd = g.nodes[id];
        const bool  pt = is_passthrough_borrow_pin(nd)
                         || (prim_op(nd.op) == prim_op::select && nd.lhs == nd.rhs);
        if (!pt || nd.lhs >= n) break;
        id = nd.lhs;
    }
    return id;
}

/// Return true if executing node n can suspend or exit an active critical section.
[[nodiscard]] constexpr bool op_may_suspend_cs(const prim_node& n) noexcept {
    using enum prim_op;
    const auto op = prim_op(n.op);
    return op == call_direct || op == safepoint_poll || op == commit_virt || op == box
           || op == span_acquire || op == span_release || (op == call_frame_pure && n.subop != 0u)
           || (op == release_ref && (n.policy & MEM_PROVEN_ATOMIC_LEAF) == 0u);
}

/// Return true if node n may overwrite object slots or alter critical-section state.
[[nodiscard]] constexpr bool node_clobbers_slot_or_cs(const prim_node& n) noexcept {
    using enum prim_op;
    switch (prim_op(n.op)) {
    case store_field:
    case store_indexed:
    case critical_exit:
    case critical_enter:
    case call_direct:
    case safepoint_poll: return true;
    case call_frame_pure: return pure_call_eff(n.subop) == pure_call_eff::frame_effect;
    default: return false;
    }
}

/// Return true if node n performs an observable heap, frame, or reference-stealing side effect.
[[nodiscard]] constexpr bool node_causes_side_effect(const prim_node& n) noexcept {
    using enum prim_op;
    switch (prim_op(n.op)) {
    case store_field:
    case store_indexed:
    case commit_virt:
    case call_direct:
    case span_acquire:
    case stream_kernel: return true;
    case call_frame_pure:
        return pure_call_eff(n.subop) == pure_call_eff::frame_effect
               || (n.policy & CALL_STEALS_ARG_REFS) != 0u;
    default: return false;
    }
}

/// Mark blocks reachable from entry block 0 via CFG terminators or exception handlers.
[[nodiscard]] bool compute_reachable(const prim_graph& g, arena_vec<uint8_t>& reach) noexcept {
    const size_t nb = g.blocks.size();
    if (!reach.resize(nb, 0u)) return false;
    if (nb == 0u) return true;
    arena_vec<uint32_t> stk(*g.arena);
    reach[0u] = 1u;
    if (!stk.push_back(0u)) return false;
    while (!stk.empty()) {
        const uint32_t b = stk[stk.size() - 1u];
        stk.pop_back();
        auto push = [&](uint32_t s) noexcept {
            return (s == PRIM_RETURN_BB || s >= nb || reach[s] != 0u)
                   || (reach[s] = 1u, stk.push_back(s));
        };
        if (!for_each_term_edge(g, b, [&](uint32_t s, uint8_t) noexcept { return push(s); }))
            return false;
        for (const auto& er : g.exc_ranges)
            if (er.handler_bb_id < nb && !push(er.handler_bb_id)) return false;
    }
    return true;
}

/// Propagate non-null, atomic-leaf, and borrow-kind facts over all obj_ref values.
[[nodiscard]] bool compute_obj_facts(const prim_graph& g, obj_facts& out) noexcept {
    using enum prim_op;
    using enum borrow_kind;
    const size_t nn_cnt = g.nodes.size();
    if (!out.non_null.resize(nn_cnt, 0u) || !out.atomic_leaf.resize(nn_cnt, 0u)
        || !out.bkind.resize(nn_cnt, none))
        return false;
    for (size_t i = 0; i < nn_cnt; ++i) {
        out.non_null[i] = out.atomic_leaf[i] = 0u;
        out.bkind[i]                         = none;
    }
    auto set = [&](size_t id, uint8_t nn, uint8_t lf, borrow_kind bk) noexcept {
        if (out.non_null[id] == nn && out.atomic_leaf[id] == lf && out.bkind[id] == bk)
            return false;
        return out.non_null[id] = nn, out.atomic_leaf[id] = lf, out.bkind[id] = bk, true;
    };

    for (size_t i = 0; i < nn_cnt; ++i) {
        const auto& n = g.nodes[i];
        if (n.rep != val_rep::obj_ref) continue;
        const auto    op  = prim_op(n.op);
        const uint8_t lf  = (n.policy & MEM_PROVEN_ATOMIC_LEAF) != 0u;
        const auto    rbk = node_borrow_kind(n);
        if (op == constant) {
            const auto ck = const_kind(n.subop);
            if (ck == const_kind::literal) {
                const uint64_t raw = n.lhs < g.consts.size() ? g.consts[n.lhs].obj_ref : 0ULL;
                const uint8_t  cl  = (raw == 0ULL || rbk == pinned_const) ? 1u : lf;
                (void)set(i, raw != 0ULL, cl, raw == 0ULL ? pinned_const : rbk);
            } else if (ck == const_kind::unbound) {
                (void)set(i, 0u, 1u, pinned_const);
            } else if (n.aux_id == 0u) {
                (void)set(i, 1u, lf, rbk);
            }
        } else if (op == box) {
            (void)set(i, 1u, 1u, none);
        } else if (op == alloc_virt) {
            (void)set(i, 1u, 0u, pinned_const);
        } else if (op == commit_virt || op == call_direct || op == call_frame_pure) {
            (void)set(i, 1u, lf, none);
        } else if (op == load_field) {
            const bool lk = node_mem_order(n) == mem_order::volatile_locked || n.rhs != UINT32_MAX;
            (void)set(i, lf, lf, lk ? locked_scope : call_arg);
        } else if (op == load_indexed) {
            const bool lk = node_mem_order(n) == mem_order::volatile_locked || n.extra_u16 >= 2u;
            (void)set(i, 1u, lf, lk ? locked_scope : call_arg);
        }
    }

    for (bool chg = true; chg;) {
        chg = false;
        for (size_t b = 0; b < g.blocks.size(); ++b) {
            const auto& bb = g.blocks[b];
            for (uint32_t p = 0; b > 0u && !bb.in_edges.empty() && p < bb.params.size; ++p) {
                const uint32_t pid = bb.params.data[p];
                if (pid >= nn_cnt || g.nodes[pid].rep != val_rep::obj_ref) continue;
                uint8_t     nn = 1u, lf = 1u;
                borrow_kind bk    = none;
                bool        first = true;
                for (const cfg_edge& e : bb.in_edges.span()) {
                    const auto& ea = g.blocks[e.pred_bb].edge_args[e.branch_arm];
                    if (p >= ea.size || ea.data[p] >= nn_cnt) {
                        nn = lf = 0u, bk = none;
                        break;
                    }
                    const uint32_t aid = ea.data[p];
                    if (aid == pid) continue;
                    nn &= out.non_null[aid];
                    lf &= out.atomic_leaf[aid];
                    bk    = first ? out.bkind[aid] : join_borrow(bk, out.bkind[aid]);
                    first = false;
                }
                if (node_borrow_kind(g.nodes[pid]) == none
                    && (g.nodes[pid].policy & MEM_PROVEN_ATOMIC_LEAF) != 0u)
                    lf = 1u;
                chg = set(pid, nn, lf, bk) || chg;
            }
            for (uint32_t id : bb.insts.span()) {
                const auto& n = g.nodes[id];
                if (n.rep != val_rep::obj_ref || n.lhs >= nn_cnt) continue;
                const auto    op = prim_op(n.op);
                const uint8_t fl = (n.policy & MEM_PROVEN_ATOMIC_LEAF) != 0u;
                if (op == borrow_pin) {
                    const auto    sub = borrow_subop(n.subop);
                    const uint8_t nn  = sub == borrow_subop::checked_local  ? 1u :
                                        sub == borrow_subop::nullable_local ? 0u :
                                                                              out.non_null[n.lhs];
                    const auto    rbk = node_borrow_kind(n);
                    const auto    bk  = rbk != none ? rbk : out.bkind[n.lhs];
                    chg               = set(id, nn, out.atomic_leaf[n.lhs] | fl, bk) || chg;
                } else if (op == retain_ref) {
                    chg = set(id, out.non_null[n.lhs], out.atomic_leaf[n.lhs] | fl, none) || chg;
                } else if (op == select && n.rhs < nn_cnt) {
                    const uint8_t nn = out.non_null[n.lhs] & out.non_null[n.rhs];
                    const uint8_t lf = out.atomic_leaf[n.lhs] & out.atomic_leaf[n.rhs];
                    chg = set(id, nn, lf, join_borrow(out.bkind[n.lhs], out.bkind[n.rhs])) || chg;
                }
            }
        }
    }
    return true;
}

/// Visit every SSA value referenced by node n's cutpoint slot bindings.
template<typename Fn>
[[nodiscard]] bool visit_cp(
    const prim_graph& g, const prim_node& n, arena_vec<slot_binding>& sb, Fn&& fn
) noexcept {
    uint16_t cp_id = 0u;
    if (!node_has_cutpoint(n, cp_id) || cp_id >= g.cutpoints.size()) return true;
    if (!decode_cp_slots(g, g.cutpoints[cp_id], sb)) return false;
    for (const auto& it : sb) fn(it.ssa_val_id);
    return true;
}

/// Extract the critical-section token operand attached to a locked memory node.
[[nodiscard]] uint32_t locked_mem_token(const prim_graph& g, const prim_node& n) noexcept {
    const auto op = prim_op(n.op);
    if (op == prim_op::load_field) return n.rhs;
    const auto sp = g.extra_args_of(n);
    if ((op == prim_op::store_field || op == prim_op::load_indexed) && sp.size() >= 2u)
        return sp[1];
    return (op == prim_op::store_indexed && sp.size() >= 3u) ? sp[2] : UINT32_MAX;
}

/// Verify that every owning destination slot receives a uniquely owned or pinned source.
template<typename OwningPred>
[[nodiscard]] bool check_unique_owning(
    const prim_graph& g, const obj_facts& facts, std::span<const uint32_t> args, OwningPred&& own_p
) noexcept {
    for (size_t i = 0; i < args.size(); ++i) {
        if (!own_p(i) || g.nodes[args[i]].rep != val_rep::obj_ref) continue;
        const auto bk = facts.bkind[args[i]];
        if (bk != borrow_kind::none && bk != borrow_kind::pinned_const) return false;
        if (bk != borrow_kind::none) continue;
        const uint32_t rt = owner_root(g, args[i]);
        for (size_t j = i + 1u; j < args.size(); ++j)
            if (own_p(j) && owner_root(g, args[j]) == rt) return false;
    }
    return true;
}

struct OwnershipCtx {
    prim_graph&             g;
    compile_arena&          arena;
    bool                    free_thr;
    arena_vec<uint8_t>      reach;
    obj_facts               facts;
    arena_vec<slot_binding> sb;
    uint32_t                rc_survived = 0u, rc_elided = 0u;

    OwnershipCtx(prim_graph& gr, bool ft) noexcept :
        g(gr), arena(*gr.arena), free_thr(ft), reach(*gr.arena), facts(*gr.arena), sb(*gr.arena) {}

    /// Emit a retain_ref at block index pos (or before critical_exit / terminator).
    [[nodiscard]] uint32_t emit_retain(
        uint32_t bb_id, uint32_t pos, uint32_t val, borrow_kind bk, prim_loc loc
    ) noexcept {
        prim_node rn{};
        rn.op      = uint8_t(prim_op::retain_ref);
        rn.rep     = val_rep::obj_ref;
        rn.policy  = facts.atomic_leaf[val] != 0u ? MEM_PROVEN_ATOMIC_LEAF : 0u;
        rn.lhs     = val;
        auto& inst = g.blocks[bb_id].insts;
        if (pos == UINT32_MAX && bk == borrow_kind::locked_scope) {
            for (uint32_t i = 0; i < inst.size; ++i)
                if (prim_op(g.nodes[inst.data[i]].op) == prim_op::critical_exit) {
                    pos = i;
                    break;
                }
        }
        if (pos == UINT32_MAX) return g.insert_before_term(bb_id, rn, loc);
        const uint32_t id = g.add_node(rn, loc);
        if (id == UINT32_MAX || !inst.push(arena, 0u)) return UINT32_MAX;
        for (uint32_t k = inst.size - 1u; k > pos; --k) inst.data[k] = inst.data[k - 1u];
        return inst.data[pos] = id;
    }

    /// Return true if node n's cutpoint bindings reference owner root rt.
    [[nodiscard]] bool cp_uses_root(const prim_node& n, uint32_t rt) noexcept {
        bool hit = false;
        (void)visit_cp(g, n, sb, [&](uint32_t u) noexcept { hit |= owner_root(g, u) == rt; });
        return hit;
    }

    /// Return true if node n or its cutpoint bindings reference owner root rt.
    [[nodiscard]] bool uses_root(const prim_node& n, uint32_t rt) noexcept {
        bool hit = cp_uses_root(n, rt);
        for_each_node_use(g, n, [&](uint32_t u) noexcept { hit |= owner_root(g, u) == rt; });
        return hit;
    }

    /// Retain a borrowed reference immediately when a later clobber precedes a live use.
    [[nodiscard]] bool promote_clobbered(uint32_t b, uint32_t id, uint32_t next_idx) noexcept {
        auto& bb   = g.blocks[b];
        bool  clob = false, used = false;
        for (uint32_t j = next_idx; j < bb.insts.size && !used; ++j) {
            const auto& ln = g.nodes[bb.insts.data[j]];
            if (clob && uses_root(ln, id)) used = true;
            if (node_clobbers_slot_or_cs(ln) || (free_thr && op_may_suspend_cs(ln))) {
                clob = true;
                if (cp_uses_root(ln, id)) used = true;
            }
        }
        for (size_t ob = 0; clob && !used && ob < g.blocks.size(); ++ob) {
            if (!reach[ob]) continue;
            for (const auto& ea : g.blocks[ob].edge_args)
                for (uint32_t a : ea.span()) used |= owner_root(g, a) == id;
            if (ob != b)
                for (uint32_t oid : g.blocks[ob].insts.span()) used |= uses_root(g.nodes[oid], id);
        }
        if (!used) return true;
        const uint32_t rid = emit_retain(b, next_idx, id, borrow_kind::none, g.locs[id]);
        if (rid == UINT32_MAX) return false;
        for (size_t ob = 0; ob < g.blocks.size(); ++ob) {
            if (!reach[ob]) continue;
            auto& obb = g.blocks[ob];
            for (uint32_t j = (ob == b ? next_idx + 1u : 0u); j < obb.insts.size; ++j)
                remap_node_operands(g, g.nodes[obb.insts.data[j]], [&](uint32_t& s) noexcept {
                    if (s == id) s = rid;
                });
            for (auto& ea : obb.edge_args)
                for (uint32_t& a : ea.span())
                    if (a == id) a = rid;
        }
        ++rc_survived;
        return compute_obj_facts(g, facts);
    }

    /// Materialize retain/release transfers along outgoing CFG edge (b, arm -> succ_bb).
    [[nodiscard]] bool apply_edge(
        uint32_t                      b,
        uint32_t                      succ_bb,
        uint8_t                       arm,
        uint32_t                      orig_ncount,
        size_t                        orig_bcount,
        bitword_view                  alive,
        std::span<const bitword_view> din_root,
        prim_loc                      tloc
    ) noexcept {
        arena_vec<edge_src_desc> srcs(arena);
        arena_vec<edge_dst_desc> dsts(arena);
        auto                     add_src = [&](uint32_t rt, edge_src_kind sk, bool dom) noexcept {
            for (const auto& s : srcs)
                if (s.val_id == rt) return true;
            return srcs.push_back({rt, sk, dom});
        };
        alive.for_each_set_bit([&](uint32_t rt) noexcept {
            const bool dom = succ_bb != PRIM_RETURN_BB && succ_bb < orig_bcount
                             && reach[succ_bb] != 0u && din_root[succ_bb].test(rt);
            (void)add_src(rt, edge_src_kind::owned, dom);
        });
        for (uint32_t p = 0; p < g.blocks[b].edge_args[arm].size; ++p) {
            const uint32_t aid = g.blocks[b].edge_args[arm].data[p];
            if (aid >= orig_ncount || g.nodes[aid].rep != val_rep::obj_ref) continue;
            edge_dst_kind dk = edge_dst_kind::owning;
            if (succ_bb != PRIM_RETURN_BB) {
                if (succ_bb >= orig_bcount || p >= g.blocks[succ_bb].params.size) continue;
                const uint32_t pid = g.blocks[succ_bb].params.data[p];
                dk = facts.bkind[pid] == borrow_kind::none ? edge_dst_kind::owning :
                                                             edge_dst_kind::borrowed;
            }
            const uint32_t rt = owner_root(g, aid);
            if (facts.bkind[rt] == borrow_kind::none) {
                if (!alive.test(rt)) return false;
            } else {
                const auto sk = facts.bkind[rt] == borrow_kind::pinned_const ?
                                    edge_src_kind::null_sentinel :
                                    edge_src_kind::anchored_borrow;
                if (!add_src(rt, sk, false)) return false;
            }
            if (!dsts.push_back({uint16_t(p), dk, rt})) return false;
        }
        if (g.oom() || (srcs.empty() && dsts.empty())) return !g.oom();

        auto acts = arena.alloc_array<transfer_action>(srcs.size() + dsts.size() * 2u + 4u);
        if (acts.empty()) return false;
        const auto plan = plan_edge_transfers(srcs.span(), dsts.span(), acts);
        if (plan.status != transfer_status::ok) return false;
        rc_survived += plan.retain_count;
        if (dsts.size() >= plan.retain_count)
            rc_elided += uint32_t(dsts.size()) - plan.retain_count;
        if (plan.retain_count == 0u && plan.release_count == 0u) return true;

        const uint32_t ebb = g.split_branch_edge(b, arm, succ_bb);
        if (ebb == UINT32_MAX) return false;
        const uint8_t earm = ebb == b ? arm : 0u;
        for (uint32_t ai = 0; ai < plan.action_count; ++ai) {
            const auto act = acts[ai];
            if (act.op == transfer_op::bind_param) {
                edge_dst_kind dk = edge_dst_kind::borrowed;
                for (const auto& d : dsts)
                    if (d.param_idx == act.dst_param_idx) dk = d.kind;
                if (dk != edge_dst_kind::owning || act.moved_owned != 0u
                    || facts.bkind[act.src_val_id] == borrow_kind::pinned_const)
                    continue;
                auto&          slot = g.blocks[ebb].edge_args[earm].data[act.dst_param_idx];
                const prim_loc loc  = slot < g.locs.size() ? g.locs[slot] : tloc;
                const uint32_t rid  = emit_retain(ebb, UINT32_MAX, slot, facts.bkind[slot], loc);
                if (rid == UINT32_MAX) return false;
                slot = rid;
            } else if (act.op == transfer_op::release_ref) {
                prim_node rel{};
                rel.op     = uint8_t(prim_op::release_ref);
                rel.rep    = val_rep::void_;
                rel.policy = facts.atomic_leaf[act.src_val_id] ? MEM_PROVEN_ATOMIC_LEAF : 0u;
                rel.lhs    = act.src_val_id;
                if (g.insert_before_term(ebb, rel, tloc) == UINT32_MAX) return false;
            }
        }
        return true;
    }

    /// Run clobber promotion, demand propagation, call-arg duplication, and edge transfers.
    [[nodiscard]] bool run(compile_metrics* metrics) noexcept {
        if (!compute_reachable(g, reach) || !compute_obj_facts(g, facts)) return false;
        for (uint32_t b = 0; b < uint32_t(g.blocks.size()); ++b) {
            if (!reach[b]) continue;
            for (uint32_t pid : g.blocks[b].params.span())
                if (g.nodes[pid].rep == val_rep::obj_ref
                    && facts.bkind[pid] == borrow_kind::locked_scope
                    && !promote_clobbered(b, pid, 0u))
                    return false;
            for (uint32_t i = 0; i < g.blocks[b].insts.size; ++i) {
                const uint32_t id = g.blocks[b].insts.data[i];
                const auto&    n  = g.nodes[id];
                const auto     op = prim_op(n.op);
                if (n.rep != val_rep::obj_ref || facts.bkind[id] == borrow_kind::none
                    || facts.bkind[id] == borrow_kind::pinned_const)
                    continue;
                if (op != prim_op::load_field && op != prim_op::load_indexed
                    && facts.bkind[id] != borrow_kind::locked_scope)
                    continue;
                const uint32_t prev = g.blocks[b].insts.size;
                if (!promote_clobbered(b, id, i + 1u)) return false;
                if (g.blocks[b].insts.size > prev) ++i;
            }
        }

        const auto   nc    = uint32_t(g.nodes.size());
        const size_t bc    = g.blocks.size();
        auto         blks  = arena.alloc_array<demand_block_desc>(bc);
        auto         din   = arena.alloc_array<bitword_view>(bc);
        auto         dout  = arena.alloc_array<bitword_view>(bc);
        auto         dinr  = arena.alloc_array<bitword_view>(bc);
        auto         doutr = arena.alloc_array<bitword_view>(bc);
        auto         sa    = alloc_bitwords(arena, nc);
        auto         sb_w  = alloc_bitwords(arena, nc);
        if (g.oom()) return false;

        for (size_t b = 0; b < bc; ++b) {
            const auto& bb = g.blocks[b];
            din[b]         = alloc_bitwords(arena, nc);
            dout[b]        = alloc_bitwords(arena, nc);
            dinr[b]        = alloc_bitwords(arena, nc);
            doutr[b]       = alloc_bitwords(arena, nc);
            if (!reach[b]) continue;
            auto edges = arena.alloc_array<demand_edge_desc>(2);
            if (g.oom()) return false;
            arena_vec<uint32_t> nuses(arena), ruses(arena);
            for (uint32_t pid : (b > 0u ? bb.params.span() : std::span<const uint32_t>{}))
                if (g.nodes[pid].rep == val_rep::obj_ref) (void)nuses.push_back(pid);
            for (uint32_t id : bb.insts.span()) {
                for_each_node_use(g, g.nodes[id], [&](uint32_t u) { (void)nuses.push_back(u); });
                (void)visit_cp(g, g.nodes[id], sb, [&](uint32_t u) { (void)ruses.push_back(u); });
            }
            size_t ecnt = 0;
            (void)for_each_term_edge(g, uint32_t(b), [&](uint32_t sbb, uint8_t arm) noexcept {
                if (sbb == PRIM_RETURN_BB) {
                    for (uint32_t a : bb.edge_args[arm].span()) {
                        (void)nuses.push_back(a);
                        dout[b].set(a);
                    }
                } else if (
                    sbb < bc && reach[sbb] && bb.edge_args[arm].size == g.blocks[sbb].params.size
                ) {
                    edges[ecnt++] = {sbb, bb.edge_args[arm].span(), {}};
                }
                return true;
            });
            blks[b] = {
                bb.params.span(), bb.insts.span(), nuses.span(), ruses.span(), edges.first(ecnt)
            };
        }
        if (g.oom() || !propagate_edge_demand(blks, din, sa, sb_w)) return false;

        for (size_t b = 0; b < bc; ++b) {
            if (!reach[b]) continue;
            if (!accum_demand_out_edges(blks, din, blks[b].out_edges, dout[b], sa)) return false;
            din[b].for_each_set_bit([&](uint32_t u) noexcept {
                const uint32_t rt = owner_root(g, u);
                for (uint32_t pid : g.blocks[b].params.span())
                    if (pid == rt) return;
                dinr[b].set(rt);
            });
            dout[b].for_each_set_bit([&](uint32_t u) noexcept { doutr[b].set(owner_root(g, u)); });
        }

        auto is_owner = [&](uint32_t r) noexcept {
            return r < nc && g.nodes[r].rep == val_rep::obj_ref
                   && facts.bkind[r] == borrow_kind::none && owner_root(g, r) == r;
        };
        bitword_view alive = alloc_bitwords(arena, nc);
        if (g.oom()) return false;

        for (uint32_t b = 0; b < uint32_t(bc); ++b) {
            if (!reach[b] || g.blocks[b].insts.empty()) continue;
            alive.clear();
            dinr[b].for_each_set_bit([&](uint32_t r) noexcept {
                if (is_owner(r)) alive.set(r);
            });
            for (uint32_t pid : g.blocks[b].params.span())
                if (is_owner(pid)) alive.set(pid);

            for (uint32_t idx = 0; idx < g.blocks[b].insts.size; ++idx) {
                const uint32_t  id = g.blocks[b].insts.data[idx];
                const prim_node n  = g.nodes[id];
                const auto      op = prim_op(n.op);
                if (op == prim_op::release_ref) {
                    alive.reset(owner_root(g, n.lhs));
                    continue;
                }
                if ((op == prim_op::call_direct || op == prim_op::call_frame_pure)
                    && (n.policy & CALL_STEALS_ARG_REFS) != 0u) {
                    for (uint16_t k = 0; k < n.extra_u16; ++k) {
                        const uint32_t aid = g.arg_pool[n.rhs + k];
                        if (aid >= nc || g.nodes[aid].rep != val_rep::obj_ref) continue;
                        if (facts.bkind[aid] == borrow_kind::pinned_const) {
                            ++rc_elided;
                            continue;
                        }
                        const uint32_t rt = owner_root(g, aid);
                        bool dup = !alive.test(rt) || doutr[b].test(rt) || cp_uses_root(n, rt);
                        for (uint16_t k2 = uint16_t(k + 1u); !dup && k2 < n.extra_u16; ++k2)
                            dup = owner_root(g, g.arg_pool[n.rhs + k2]) == rt;
                        for (uint32_t j = idx + 1u; !dup && j < g.blocks[b].insts.size; ++j)
                            dup = uses_root(g.nodes[g.blocks[b].insts.data[j]], rt);
                        if (!dup) {
                            alive.reset(rt), ++rc_elided;
                            continue;
                        }
                        const uint32_t rid
                            = emit_retain(b, idx, aid, borrow_kind::none, g.locs[id]);
                        if (rid == UINT32_MAX) return false;
                        g.arg_pool[n.rhs + k] = rid;
                        ++rc_survived, ++idx;
                    }
                }
                if (is_owner(id)) alive.set(id);
            }

            const uint32_t tid = g.blocks[b].insts.data[g.blocks[b].insts.size - 1u];
            const auto     top = prim_op(g.nodes[tid].op);
            const uint16_t s0 = g.nodes[tid].aux_id, s1 = g.nodes[tid].extra_u16;
            const prim_loc tloc = g.locs[tid];
            if (top == prim_op::region_jump && !apply_edge(b, s0, 0u, nc, bc, alive, dinr, tloc))
                return false;
            if (top == prim_op::region_branch
                && (!apply_edge(b, s0, 0u, nc, bc, alive, dinr, tloc)
                    || !apply_edge(b, s1, 1u, nc, bc, alive, dinr, tloc)))
                return false;
        }
        if (metrics != nullptr) {
            metrics->rc_ops_survived = uint16_t(std::min<uint32_t>(rc_survived, UINT16_MAX));
            metrics->rc_ops_elided   = uint16_t(std::min<uint32_t>(rc_elided, UINT16_MAX));
        }
        return !g.oom();
    }
};

struct VerifyCtx {
    const prim_graph&       g;
    const prim_graph&       src_g;
    compile_arena&          arena;
    bool                    free_thr;
    size_t                  ncount, bcount;
    cfg_dom_tree            dom;
    obj_facts               facts;
    arena_vec<slot_binding> sb;

    VerifyCtx(const prim_graph& opt, const prim_graph* res, bool ft) noexcept :
        g(opt), src_g(res ? *res : opt), arena(*opt.arena), free_thr(ft), ncount(opt.nodes.size()),
        bcount(opt.blocks.size()), dom(*opt.arena), facts(*opt.arena), sb(*opt.arena) {}

    /// Validate block termination and outgoing edge arity and representation types.
    [[nodiscard]] verify_report check_cfg() const noexcept {
        for (uint32_t b = 0; b < uint32_t(bcount); ++b) {
            const auto& bb = g.blocks[b];
            if (bb.insts.empty()) {
                if (b == 0u || !bb.in_edges.empty())
                    return {verify_err::unterminated_block, b, UINT32_MAX};
                continue;
            }
            const uint32_t last = bb.insts.data[bb.insts.size - 1u];
            if (last >= ncount || !is_terminator_op(prim_op(g.nodes[last].op)))
                return {verify_err::unterminated_block, b, last};
            for (uint32_t ii = 0; ii + 1u < bb.insts.size; ++ii) {
                const uint32_t id = bb.insts.data[ii];
                if (id >= ncount) return {verify_err::oom_or_corrupt_id, b, id};
                if (is_terminator_op(prim_op(g.nodes[id].op)))
                    return {verify_err::unterminated_block, b, id};
            }
            const bool ok = for_each_term_edge(g, b, [&](uint32_t s, uint8_t arm) noexcept {
                if (s == PRIM_RETURN_BB) {
                    for (uint32_t a : bb.edge_args[arm].span())
                        if (a >= ncount) return false;
                    return true;
                }
                if (s >= bcount || bb.edge_args[arm].size != g.blocks[s].params.size) return false;
                for (uint32_t p = 0; p < g.blocks[s].params.size; ++p) {
                    const uint32_t aid = bb.edge_args[arm].data[p],
                                   pid = g.blocks[s].params.data[p];
                    if (aid >= ncount || pid >= ncount || g.nodes[aid].rep != g.nodes[pid].rep)
                        return false;
                }
                return true;
            });
            if (!ok) return {verify_err::edge_arity_or_rep_mismatch, b, last};
        }
        return {};
    }

    /// Validate cutpoint masks, deopt boundary targets, and post-effect monotonicity.
    [[nodiscard]] verify_err check_cutpoint(
        uint32_t         id,
        const prim_node& n,
        const cs_state&  cs,
        uint32_t         span_mask,
        bool             has_eff,
        uint32_t         min_pc,
        uint32_t         min_ev
    ) noexcept {
        uint16_t cp_id = 0u;
        if (!node_has_cutpoint(n, cp_id)) return verify_err::ok;
        if (cp_id >= g.cutpoints.size()) {
            if (cs.mask != 0u) return verify_err::cs_unbalanced_or_escaped;
            return span_mask != 0u ? verify_err::span_mask_inconsistent : verify_err::ok;
        }
        const auto& cp = g.cutpoints[cp_id];
        if (cp.active_cs_mask != cs.mask) return verify_err::cs_unbalanced_or_escaped;
        if (cp.active_span_mask != span_mask) return verify_err::span_mask_inconsistent;

        bool boundary = false;
        if (prim_op(n.op) == prim_op::deopt_continue && id < g.opt_to_resume_pc.size()) {
            const uint32_t stid = g.opt_to_resume_pc[id];
            if (stid < src_g.nodes.size()) {
                const auto& stn   = src_g.nodes[stid];
                const auto  stop  = prim_op(stn.op);
                auto        match = [&](uint32_t sb_id) noexcept {
                    if (sb_id == PRIM_RETURN_BB || sb_id >= src_g.blocks.size()) return false;
                    const auto& ubb = src_g.blocks[sb_id];
                    return !ubb.insts.empty() && cp.resume_prim_pc == ubb.insts.data[0]
                           && cp.resume_ev_idx == ubb.ev_begin;
                };
                boundary = (stop == prim_op::region_jump && match(stn.aux_id))
                           || (stop == prim_op::region_branch
                               && (match(stn.aux_id) || match(stn.extra_u16)));
            }
        }
        if (has_eff && !boundary
            && (cp.resume_prim_pc < min_pc
                || (cp.resume_prim_pc == min_pc && cp.resume_ev_idx < min_ev)))
            return verify_err::exit_coords_non_monotone;
        if (cp.resume_ev_idx > 0u && cp.resume_ev_idx <= src_g.local_events.size()
            && (src_g.local_events[cp.resume_ev_idx - 1u].flags & LOCAL_EV_DEFER_RELEASE) != 0u) {
            for (const auto& sbb : src_g.blocks)
                if (cp.resume_ev_idx > sbb.ev_begin && cp.resume_ev_idx < sbb.ev_end)
                    return verify_err::exit_coords_non_monotone;
        }
        return visit_cp(g, n, sb, [](uint32_t) noexcept {}) ? verify_err::ok :
                                                              verify_err::oom_or_corrupt_id;
    }

    /// Execute full CFG, ownership, critical-section, span, and monotonicity verification.
    [[nodiscard]] verify_report run(const prim_graph* resume_ptr) noexcept {
        using enum prim_op;
        if (auto rep = check_cfg(); !rep.ok()) return rep;
        if (!dom.build(g) || !compute_obj_facts(g, facts))
            return {verify_err::oom_or_corrupt_id, 0u, UINT32_MAX};

        arena_vec<uint8_t>  vis(arena), in_eff(arena), tok_cs(arena), tok_sp(arena);
        arena_vec<cs_state> in_cs(arena);
        arena_vec<uint32_t> in_span(arena), in_pc(arena), in_ev(arena);
        const auto          nc_u32 = uint32_t(ncount);
        auto                in_lk  = arena.alloc_array<bitword_view>(bcount);
        bitword_view        lk     = alloc_bitwords(arena, nc_u32);
        for (size_t b = 0; b < bcount; ++b) in_lk[b] = alloc_bitwords(arena, nc_u32);
        if (g.oom() || !vis.resize(bcount, 0u) || !in_cs.resize(bcount, cs_state{})
            || !in_span.resize(bcount, 0u) || !in_eff.resize(bcount, 0u)
            || !in_pc.resize(bcount, 0u) || !in_ev.resize(bcount, 0u)
            || !tok_cs.resize(ncount, UINT8_MAX) || !tok_sp.resize(ncount, UINT8_MAX))
            return {verify_err::oom_or_corrupt_id, 0u, UINT32_MAX};

        vis[0u] = 1u;
        for (bool chg = true; chg;) {
            chg = false;
            for (uint32_t b = 0; b < uint32_t(bcount); ++b) {
                if (!vis[b] || g.blocks[b].insts.empty()) continue;
                const auto& bb      = g.blocks[b];
                cs_state    cs      = in_cs[b];
                uint32_t    sp_mask = in_span[b], min_pc = in_pc[b], min_ev = in_ev[b];
                bool        has_eff = in_eff[b] != 0u;

                lk.copy_from(in_lk[b]);
                if (cs.mask == 0u) {
                    lk.clear();
                } else {
                    for (uint32_t pid : bb.params.span())
                        if (facts.bkind[pid] == borrow_kind::locked_scope) lk.set(pid);
                }

                uint32_t ev_cur = bb.ev_begin;
                for (uint32_t id : bb.insts.span()) {
                    while (ev_cur < bb.ev_end && ev_cur < g.local_events.size()
                           && g.local_events[ev_cur].at_prim_pc == id) {
                        const auto& ev = g.local_events[ev_cur++];
                        if (ev.op == local_op::store || ev.op == local_op::del
                            || ev.op == local_op::load_and_clear) {
                            has_eff = true;
                            min_ev  = std::max(min_ev, ev_cur);
                        }
                    }

                    const auto& n       = g.nodes[id];
                    const auto  op      = prim_op(n.op);
                    bool        args_ok = true, bad_lk = false, bad_use = false;
                    (void)g.extra_args_of(n, &args_ok);
                    if (free_thr && op_may_suspend_cs(n)) lk.clear();
                    if (!args_ok) return {verify_err::oom_or_corrupt_id, b, id};
                    for_each_node_use(g, n, [&](uint32_t u) noexcept {
                        if (u >= ncount) {
                            bad_use = true;
                        } else if (
                            facts.bkind[u] == borrow_kind::locked_scope
                            && g.nodes[u].rep == val_rep::obj_ref && !lk.test(u)
                        ) {
                            bad_lk = true;
                        }
                    });
                    if (bad_use) return {verify_err::oom_or_corrupt_id, b, id};
                    if (bad_lk) return {verify_err::cs_unbalanced_or_escaped, b, id};
                    if (op == select && n.rep == val_rep::obj_ref
                        && facts.bkind[id] == borrow_kind::none
                        && owner_root(g, n.lhs) != owner_root(g, n.rhs))
                        return {verify_err::missing_owner_or_anchor, b, id};

                    if (op == unbox || op == load_field || op == store_field || op == load_indexed
                        || op == store_indexed || op == span_acquire || op == guard_epoch) {
                        if (n.lhs >= ncount) return {verify_err::oom_or_corrupt_id, b, id};
                        if (g.nodes[n.lhs].rep == val_rep::obj_ref && !facts.non_null[n.lhs])
                            return {verify_err::unproved_null_deref, b, id};
                    }
                    if (op == guard_epoch
                        && (n.subop > uint8_t(epoch_rhs_kind::ssa_u64)
                            || (guard_epoch_has_ssa_rhs(n)
                                && (n.rhs >= ncount || g.nodes[n.rhs].rep != val_rep::u64))))
                        return {verify_err::edge_arity_or_rep_mismatch, b, id};

                    if ((op == load_field || op == store_field || op == load_indexed
                         || op == store_indexed)
                        && node_mem_order(n) == mem_order::volatile_locked) {
                        const uint32_t tok = locked_mem_token(g, n);
                        if (tok >= ncount || tok_cs[tok] >= 16u || cs.tok[tok_cs[tok]] != tok)
                            return {verify_err::cs_unbalanced_or_escaped, b, id};
                    }

                    const auto cp_err = check_cutpoint(id, n, cs, sp_mask, has_eff, min_pc, min_ev);
                    if (cp_err != verify_err::ok) return {cp_err, b, id};

                    if (has_eff && op == release_ref && (n.policy & MEM_PROVEN_ATOMIC_LEAF) == 0u
                        && !(n.lhs < ncount && facts.atomic_leaf[n.lhs] != 0u))
                        return {verify_err::post_effect_may_run_py, b, id};
                    if (has_eff && (op == store_field || op == store_indexed)) {
                        const uint32_t vid = g.stored_val_id(n);
                        if (vid < ncount && g.nodes[vid].rep == val_rep::obj_ref
                            && (n.policy & MEM_PROVEN_ATOMIC_LEAF) == 0u)
                            return {verify_err::post_effect_may_run_py, b, id};
                    }

                    if (op == critical_enter) {
                        if (n.aux_id >= 16u || (cs.mask >> n.aux_id) != 0u)
                            return {verify_err::cs_unbalanced_or_escaped, b, id};
                        lk.clear();
                        cs.mask |= 1u << n.aux_id;
                        cs.tok[n.aux_id] = id;
                        tok_cs[id]       = uint8_t(n.aux_id);
                    } else if (op == critical_exit) {
                        if (n.lhs >= ncount || tok_cs[n.lhs] >= 16u
                            || (cs.mask >> tok_cs[n.lhs]) != 1u || cs.tok[tok_cs[n.lhs]] != n.lhs)
                            return {verify_err::cs_unbalanced_or_escaped, b, id};
                        cs.mask &= ~(1u << tok_cs[n.lhs]);
                        cs.tok[tok_cs[n.lhs]] = UINT32_MAX;
                        lk.clear();
                    } else if (
                        op == call_direct || op == safepoint_poll
                        || (op == call_frame_pure
                            && pure_call_eff(n.subop) == pure_call_eff::frame_effect)
                    ) {
                        lk.clear();
                    } else if (op == span_acquire) {
                        if (n.subop >= V16_MAX_STREAMS || (sp_mask & (1u << n.subop)) != 0u)
                            return {verify_err::span_mask_inconsistent, b, id};
                        sp_mask |= 1u << n.subop;
                        tok_sp[id] = n.subop;
                    } else if (op == span_release) {
                        if (n.lhs >= ncount || tok_sp[n.lhs] >= V16_MAX_STREAMS
                            || (sp_mask & (1u << tok_sp[n.lhs])) == 0u)
                            return {verify_err::span_mask_inconsistent, b, id};
                        sp_mask &= ~(1u << tok_sp[n.lhs]);
                    }

                    if (n.rep == val_rep::obj_ref && facts.bkind[id] == borrow_kind::locked_scope
                        && cs.mask != 0u)
                        lk.set(id);
                    if (node_causes_side_effect(n)) {
                        has_eff = true;
                        const uint32_t spc
                            = id < g.opt_to_resume_pc.size() ?
                                  g.opt_to_resume_pc[id] :
                                  ((!resume_ptr || resume_ptr == &g) ? id : UINT32_MAX);
                        if (spc != UINT32_MAX) min_pc = std::max(min_pc, spc + 1u);
                    }
                }

                const uint32_t tid      = bb.insts.data[bb.insts.size - 1u];
                verify_err     edge_err = verify_err::ok;
                (void)for_each_term_edge(g, b, [&](uint32_t sbb, uint8_t arm) noexcept {
                    const auto args = bb.edge_args[arm].span();
                    if (sbb == PRIM_RETURN_BB) {
                        if (cs.mask != 0u)
                            edge_err = verify_err::cs_unbalanced_or_escaped;
                        else if (sp_mask != 0u)
                            edge_err = verify_err::span_mask_inconsistent;
                        else if (!check_unique_owning(g, facts, args, [](size_t) { return true; }))
                            edge_err = verify_err::missing_owner_or_anchor;
                        return edge_err == verify_err::ok;
                    }
                    const auto& dst_bb = g.blocks[sbb];
                    for (uint32_t p = 0; p < dst_bb.params.size; ++p) {
                        const uint32_t pid = dst_bb.params.data[p];
                        if (g.nodes[pid].rep == val_rep::obj_ref
                            && facts.bkind[pid] == borrow_kind::locked_scope
                            && (cs.mask == 0u || !lk.test(args[p])))
                            return edge_err = verify_err::cs_unbalanced_or_escaped, false;
                    }
                    const bool own_ok = check_unique_owning(g, facts, args, [&](size_t p) {
                        return facts.bkind[dst_bb.params.data[p]] == borrow_kind::none;
                    });
                    if (!own_ok) return edge_err = verify_err::missing_owner_or_anchor, false;

                    const bool     back = dom.dominates(sbb, b);
                    const uint32_t epc = back ? 0u : min_pc, eev = back ? 0u : min_ev;
                    if (!vis[sbb]) {
                        vis[sbb]     = 1u;
                        in_cs[sbb]   = cs;
                        in_span[sbb] = sp_mask;
                        in_eff[sbb]  = uint8_t{has_eff};
                        in_pc[sbb]   = epc;
                        in_ev[sbb]   = eev;
                        in_lk[sbb].copy_from(lk);
                        return chg = true;
                    }
                    if (!(in_cs[sbb] == cs) || in_span[sbb] != sp_mask) {
                        edge_err = !(in_cs[sbb] == cs) ? verify_err::cs_unbalanced_or_escaped :
                                                         verify_err::span_mask_inconsistent;
                        return false;
                    }
                    if (in_lk[sbb].and_with(lk)) chg = true;
                    const uint8_t  neff = uint8_t(in_eff[sbb] | uint8_t{has_eff});
                    const uint32_t npc  = std::max(epc, in_pc[sbb]);
                    const uint32_t nev  = std::max(eev, in_ev[sbb]);
                    if (neff != in_eff[sbb] || npc != in_pc[sbb] || nev != in_ev[sbb]) {
                        in_eff[sbb] = neff, in_pc[sbb] = npc, in_ev[sbb] = nev;
                        chg = true;
                    }
                    return true;
                });
                if (edge_err != verify_err::ok) return {edge_err, b, tid};
            }
        }
        return {};
    }
};

}   // namespace

/// Insert minimal retain/release transfers and elide provably move-safe RC operations.
bool materialize_ownership(prim_graph& opt_g, bool is_free_threaded, compile_metrics* m) noexcept {
    if (opt_g.oom()) return false;
    OwnershipCtx ctx(opt_g, is_free_threaded);
    return ctx.run(m);
}

/// Verify CFG structure, reference ownership, critical sections, spans, and exit monotonicity.
verify_report verify_graph(
    const prim_graph& opt_g, const prim_graph* resume_g, bool is_free_threaded
) noexcept {
    if (opt_g.oom() || opt_g.blocks.empty()) return {verify_err::oom_or_corrupt_id, 0u, UINT32_MAX};
    VerifyCtx ctx(opt_g, resume_g, is_free_threaded);
    return ctx.run(resume_g);
}

/// Return true if block a dominates block b in the reachable CFG.
bool cfg_dom_tree::dominates(uint32_t a, uint32_t b) const noexcept {
    if (a >= reachable.size() || b >= reachable.size() || !reachable[a] || !reachable[b])
        return false;
    if (a == b) return true;
    for (uint32_t cur = b; cur != 0u;) {
        const uint32_t next = idom[cur];
        if (next == a) return true;
        if (next == cur || next == UINT32_MAX) break;
        cur = next;
    }
    return a == 0u;
}

/// Build reverse-postorder numbering, predecessor CSR table, and Cooper-Harvey-Kennedy idoms.
bool cfg_dom_tree::build(const prim_graph& g, const char** out_err) noexcept {
    auto fail = [&](const char* msg) noexcept {
        if (out_err && !*out_err) *out_err = msg;
        return false;
    };
    if (g.oom() || !g.arena || g.blocks.empty()) return fail("INVALID_PRIM_GRAPH");
    auto&      arena = *g.arena;
    const auto nb    = uint32_t(g.blocks.size());
    rpo.clear();
    if (!reachable.resize(nb, 0u) || !rpo_idx.resize(nb, UINT32_MAX) || !idom.resize(nb, UINT32_MAX)
        || !pred_off.resize(nb + 1u, 0u))
        return fail("COMPILE_ARENA_OOM");
    for (uint32_t i = 0; i < nb; ++i) {
        reachable[i] = 0u, pred_off[i] = 0u;
        rpo_idx[i] = idom[i] = UINT32_MAX;
    }
    pred_off[nb] = 0u;

    struct dfs_frame {
        uint32_t bb    = 0;
        uint8_t  stage = 0;
    };
    arena_vec<dfs_frame> stk(arena);
    arena_vec<uint32_t>  post(arena);
    if (!stk.push_back({0u, 0u})) return fail("COMPILE_ARENA_OOM");
    reachable[0u] = 1u;

    while (!stk.empty()) {
        auto&       top = stk[stk.size() - 1u];
        const auto& bb  = g.blocks[top.bb];
        if (bb.insts.empty()) return fail("EMPTY_PRIM_BLOCK");
        const uint32_t tid = bb.insts.data[bb.insts.size - 1u];
        if (tid >= g.nodes.size()) return fail("INVALID_PRIM_GRAPH");
        const auto&    term     = g.nodes[tid];
        const auto     op       = prim_op(term.op);
        const uint32_t succs[2] = {term.aux_id, term.extra_u16};
        const uint32_t nsucc
            = op == prim_op::region_branch ?
                  2u :
                  (op == prim_op::region_jump && term.aux_id != PRIM_RETURN_BB ? 1u : 0u);
        if (top.stage < nsucc) {
            const uint32_t s = succs[top.stage++];
            if (s == PRIM_RETURN_BB) continue;
            if (s >= nb) return fail("CFG_TARGET_OOB");
            if (!reachable[s] && (reachable[s] = 1u, !stk.push_back({s, 0u})))
                return fail("COMPILE_ARENA_OOM");
        } else {
            const uint32_t fin = top.bb;
            stk.pop_back();
            if (!post.push_back(fin)) return fail("COMPILE_ARENA_OOM");
        }
    }

    if (!rpo.reserve(post.size())) return fail("COMPILE_ARENA_OOM");
    for (size_t rev = post.size(); rev-- > 0u;) {
        rpo_idx[post[rev]] = uint32_t(rpo.size());
        (void)rpo.push_back(post[rev]);
    }

    uint32_t total = 0u;
    for (uint32_t p : rpo)
        (void)for_each_term_edge(g, p, [&](uint32_t s, uint8_t) noexcept {
            if (s != PRIM_RETURN_BB && s < nb) ++pred_off[s + 1u], ++total;
            return true;
        });
    for (uint32_t b = 1u; b <= nb; ++b) pred_off[b] += pred_off[b - 1u];
    arena_vec<uint32_t> cur(arena);
    if (!pred_list.resize(total, cfg_edge{}) || !cur.resize(nb, 0u))
        return fail("COMPILE_ARENA_OOM");
    for (uint32_t b = 0; b < nb; ++b) cur[b] = pred_off[b];
    for (uint32_t p : rpo)
        (void)for_each_term_edge(g, p, [&](uint32_t s, uint8_t arm) noexcept {
            if (s != PRIM_RETURN_BB && s < nb) pred_list[cur[s]++] = cfg_edge{p, arm};
            return true;
        });

    idom[0u]  = 0u;
    auto meet = [&](uint32_t b1, uint32_t b2) noexcept {
        while (b1 != b2) {
            while (rpo_idx[b1] > rpo_idx[b2]) b1 = idom[b1];
            while (rpo_idx[b2] > rpo_idx[b1]) b2 = idom[b2];
        }
        return b1;
    };
    for (bool chg = true; chg;) {
        chg = false;
        for (size_t i = 1u; i < rpo.size(); ++i) {
            const uint32_t b  = rpo[i];
            uint32_t       nd = UINT32_MAX;
            for (const cfg_edge& e : preds_of(b))
                if (idom[e.pred_bb] != UINT32_MAX)
                    nd = nd == UINT32_MAX ? e.pred_bb : meet(e.pred_bb, nd);
            if (nd != UINT32_MAX && idom[b] != nd) idom[b] = nd, chg = true;
        }
    }
    return true;
}

/// Union backward demand contributions across outgoing block edges into dst.
bool accum_demand_out_edges(
    std::span<const demand_block_desc> blocks,
    std::span<const bitword_view>      din,
    std::span<const demand_edge_desc>  outs,
    bitword_view                       dst,
    bitword_view                       tmp
) noexcept {
    for (const auto& e : outs) {
        if (e.target_bb >= blocks.size()
            || e.actual_args.size() != blocks[e.target_bb].params.size())
            return false;
        const auto sp = blocks[e.target_bb].params;
        const auto sd = din[e.target_bb];
        tmp.copy_from(sd);
        for (uint32_t p : sp) tmp.reset(p);
        for (size_t i = 0; i < sp.size(); ++i)
            if (sd.test(sp[i])) tmp.set(e.actual_args[i]);
        for (uint32_t u : e.edge_uses) tmp.set(u);
        dst.union_with(tmp);
    }
    return true;
}

/// Iterate backward edge-parameterized demand sets to fixpoint across blocks.
bool propagate_edge_demand(
    std::span<const demand_block_desc> blocks,
    std::span<bitword_view>            din,
    bitword_view                       sa,
    bitword_view                       sb
) noexcept {
    if (din.size() < blocks.size()) return false;
    const auto din_c = std::span<const bitword_view>{din.data(), blocks.size()};
    for (auto& d : din.first(blocks.size())) d.clear();
    for (bool chg = true; chg;) {
        chg = false;
        for (size_t bi = blocks.size(); bi-- > 0u;) {
            const auto& blk = blocks[bi];
            sa.clear();
            for (uint32_t u : blk.normal_uses) sa.set(u);
            for (uint32_t u : blk.recovery_uses) sa.set(u);
            if (!accum_demand_out_edges(blocks, din_c, blk.out_edges, sa, sb)) return false;
            for (uint32_t d : blk.inst_defs) sa.reset(d);
            chg = din[bi].union_with(sa) || chg;
        }
    }
    return true;
}

/// Plan exact retain, move-bind, and release actions across a single CFG edge.
transfer_plan_res plan_edge_transfers(
    std::span<const edge_src_desc> srcs,
    std::span<const edge_dst_desc> dsts,
    std::span<transfer_action>     out
) noexcept {
    using enum edge_src_kind;
    using enum edge_dst_kind;
    using enum transfer_op;
    using enum transfer_status;
    auto find_src = [&](uint32_t id) noexcept {
        for (size_t i = 0; i < srcs.size(); ++i)
            if (srcs[i].val_id == id) return i;
        return srcs.size();
    };
    auto own_need = [&](size_t s) noexcept {
        uint32_t n = srcs[s].dominating_live && srcs[s].kind == owned;
        for (const auto& d : dsts) n += (d.src_val_id == srcs[s].val_id && d.kind == owning);
        return n;
    };
    transfer_plan_res res{};
    auto              push = [&](transfer_action act) noexcept {
        if (res.action_count < out.size()) out[res.action_count] = act;
        ++res.action_count;
    };
    for (size_t s = 0; s < srcs.size(); ++s) {
        const auto& src = srcs[s];
        if (src.val_id == UINT32_MAX || find_src(src.val_id) != s) return {unknown_src};
        if (src.dominating_live && src.kind == unanchored_borrow) return {unanchored_borrow_dst};
        for (uint32_t r = (src.kind == owned); src.kind != null_sentinel && r < own_need(s); ++r)
            push({retain_ref, 0u, UINT16_MAX, src.val_id}), ++res.retain_count;
    }
    for (size_t di = 0; di < dsts.size(); ++di) {
        const auto&  d = dsts[di];
        const size_t s = find_src(d.src_val_id);
        if (s == srcs.size()) return {unknown_src};
        const auto k = srcs[s].kind;
        if (d.kind == borrowed && k != null_sentinel && k != anchored_borrow
            && !(k == owned && srcs[s].dominating_live))
            return {unanchored_borrow_dst};
        uint8_t m = d.kind == owning && k == owned && !srcs[s].dominating_live;
        for (size_t j = 0; m && j < di; ++j)
            if (dsts[j].src_val_id == d.src_val_id && dsts[j].kind == owning) m = 0u;
        res.move_count += m;
        push({bind_param, m, d.param_idx, d.src_val_id});
    }
    for (size_t s = 0; s < srcs.size(); ++s)
        if (srcs[s].kind == owned && own_need(s) == 0u)
            push({release_ref, 0u, UINT16_MAX, srcs[s].val_id}), ++res.release_count;
    return res.action_count > out.size() ? transfer_plan_res{out_of_space} : res;
}

}   // namespace v16::prim
