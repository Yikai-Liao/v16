// SPDX-License-Identifier: MIT
#include "substrate/prim/stepper.hpp"

#include <array>

#include "substrate/prim/edge_ownership.hpp"

namespace v16::prim {
namespace {

struct obj_facts {
    substrate::arena_vec<uint8_t>     non_null;
    substrate::arena_vec<uint8_t>     atomic_leaf;
    substrate::arena_vec<borrow_kind> bkind;

    explicit obj_facts(substrate::compile_arena& a) noexcept :
        non_null(a), atomic_leaf(a), bkind(a) {}
};

struct cs_state {
    uint32_t                 mask = 0u;
    std::array<uint32_t, 16> tok{};
    constexpr cs_state() noexcept { tok.fill(UINT32_MAX); }
    [[nodiscard]] bool operator==(const cs_state&) const noexcept = default;
};
static_assert(std::is_trivially_copyable_v<cs_state> && std::is_trivially_destructible_v<cs_state>);

[[nodiscard]] borrow_kind join_borrow(borrow_kind a, borrow_kind b) noexcept {
    return (a == b) ? a : borrow_kind::none;
}

[[nodiscard]] uint32_t owner_root(const prim_graph& g, uint32_t id) noexcept {
    for (size_t s = 0; s < g.nodes.size() && id < g.nodes.size(); ++s) {
        const auto& n = g.nodes[id];
        if ((is_passthrough_borrow_pin(n)
             || (static_cast<prim_op>(n.op) == prim_op::select && n.lhs == n.rhs))
            && n.lhs < g.nodes.size()) {
            id = n.lhs;
        } else {
            break;
        }
    }
    return id;
}

[[nodiscard]] bool op_may_suspend_cs(const prim_node& n) noexcept {
    const auto op = static_cast<prim_op>(n.op);
    return op == prim_op::call_direct || op == prim_op::safepoint_poll || op == prim_op::commit_virt
           || op == prim_op::box || op == prim_op::span_acquire || op == prim_op::span_release
           || (op == prim_op::call_frame_pure && n.subop != 0u)
           || (op == prim_op::release_ref && (n.policy & MEM_PROVEN_ATOMIC_LEAF) == 0u);
}

[[nodiscard]] bool compute_reachable(
    const prim_graph& g, substrate::arena_vec<uint8_t>& reach
) noexcept {
    const size_t bcount = g.blocks.size();
    if (!reach.resize(bcount, 0u)) return false;
    if (bcount == 0u) return true;
    substrate::arena_vec<uint32_t> stk(*g.arena);
    reach[0u] = 1u;
    if (!stk.push_back(0u)) return false;
    while (!stk.empty()) {
        const uint32_t b = stk[stk.size() - 1u];
        (void)stk.resize(stk.size() - 1u);
        const bool ok = for_each_term_edge(g, b, [&](uint32_t s, uint8_t) noexcept {
            if (s != PRIM_RETURN_BB && s < bcount && reach[s] == 0u) {
                reach[s] = 1u;
                return stk.push_back(s);
            }
            return true;
        });
        if (!ok) return false;
        for (const auto& er : g.exc_ranges) {
            const uint32_t h = er.handler_bb_id;
            if (h < bcount && reach[h] == 0u) {
                reach[h] = 1u;
                if (!stk.push_back(h)) return false;
            }
        }
    }
    return true;
}

[[nodiscard]] bool compute_obj_facts(const prim_graph& g, obj_facts& out) noexcept {
    const size_t ncount = g.nodes.size();
    if (!out.non_null.resize(ncount, 0u) || !out.atomic_leaf.resize(ncount, 0u)
        || !out.bkind.resize(ncount, borrow_kind::none))
        return false;

    auto set_fact = [&](size_t id, uint8_t nn, uint8_t lf, borrow_kind bk) noexcept -> bool {
        if (out.non_null[id] == nn && out.atomic_leaf[id] == lf && out.bkind[id] == bk)
            return false;
        out.non_null[id]    = nn;
        out.atomic_leaf[id] = lf;
        out.bkind[id]       = bk;
        return true;
    };

    for (size_t i = 0; i < ncount; ++i) {
        const auto& n = g.nodes[i];
        if (n.rep != val_rep::obj_ref) continue;
        const auto    op     = static_cast<prim_op>(n.op);
        const uint8_t lf     = (n.policy & MEM_PROVEN_ATOMIC_LEAF) != 0u ? 1u : 0u;
        const auto    raw_bk = node_borrow_kind(n);

        if (op == prim_op::constant) {
            const auto ck = static_cast<const_kind>(n.subop);
            if (ck == const_kind::literal) {
                const uint64_t raw = (n.lhs < g.consts.size()) ? g.consts[n.lhs].obj_ref : 0ULL;
                const uint8_t  cl  = (raw == 0ULL || raw_bk == borrow_kind::pinned_const) ? 1u : lf;
                (void)set_fact(
                    i, raw != 0ULL ? 1u : 0u, cl, raw == 0ULL ? borrow_kind::pinned_const : raw_bk
                );
            } else if (ck == const_kind::unbound) {
                (void)set_fact(i, 0u, 1u, borrow_kind::pinned_const);
            } else if (n.aux_id == 0u) {
                (void)set_fact(i, 1u, lf, raw_bk);
            }
        } else if (op == prim_op::box) {
            (void)set_fact(i, 1u, 1u, borrow_kind::none);
        } else if (op == prim_op::alloc_virt) {
            (void)set_fact(i, 1u, 0u, borrow_kind::pinned_const);
        } else if (
            op == prim_op::commit_virt || op == prim_op::call_direct
            || op == prim_op::call_frame_pure
        ) {
            (void)set_fact(i, 1u, lf, borrow_kind::none);
        } else if (op == prim_op::load_field) {
            const auto bk
                = (node_mem_order(n) == mem_order::volatile_locked || n.rhs != UINT32_MAX) ?
                      borrow_kind::locked_scope :
                      borrow_kind::call_arg;
            (void)set_fact(i, lf, lf, bk);
        } else if (op == prim_op::load_indexed) {
            const auto bk = (node_mem_order(n) == mem_order::volatile_locked || n.extra_u16 >= 2u) ?
                                borrow_kind::locked_scope :
                                borrow_kind::call_arg;
            (void)set_fact(i, 1u, lf, bk);
        }
    }

    for (bool changed = true; changed;) {
        changed = false;
        for (size_t b = 0; b < g.blocks.size(); ++b) {
            const auto& bb = g.blocks[b];
            if (b > 0u && !bb.in_edges.empty()) {
                for (uint32_t p = 0; p < bb.params.size; ++p) {
                    const uint32_t pid = bb.params.data[p];
                    if (pid >= ncount || g.nodes[pid].rep != val_rep::obj_ref) continue;
                    uint8_t     nn = 1u, lf = 1u;
                    borrow_kind bk    = borrow_kind::none;
                    bool        first = true;
                    for (const cfg_edge& e : bb.in_edges.span()) {
                        const auto& ea = g.blocks[e.pred_bb].edge_args[e.branch_arm];
                        if (p >= ea.size || ea.data[p] >= ncount) {
                            nn = lf = 0u;
                            bk      = borrow_kind::none;
                            break;
                        }
                        const uint32_t aid = ea.data[p];
                        if (aid == pid) continue;
                        nn    = static_cast<uint8_t>(nn & out.non_null[aid]);
                        lf    = static_cast<uint8_t>(lf & out.atomic_leaf[aid]);
                        bk    = first ? out.bkind[aid] : join_borrow(bk, out.bkind[aid]);
                        first = false;
                    }
                    if (node_borrow_kind(g.nodes[pid]) == borrow_kind::none
                        && (g.nodes[pid].policy & MEM_PROVEN_ATOMIC_LEAF) != 0u)
                        lf = 1u;
                    changed = set_fact(pid, nn, lf, bk) || changed;
                }
            }
            for (uint32_t id : bb.insts.span()) {
                const auto& n = g.nodes[id];
                if (n.rep != val_rep::obj_ref) continue;
                const auto    op = static_cast<prim_op>(n.op);
                const uint8_t fl = (n.policy & MEM_PROVEN_ATOMIC_LEAF) != 0u ? 1u : 0u;
                if (op == prim_op::borrow_pin && n.lhs < ncount) {
                    const auto    sub = static_cast<borrow_subop>(n.subop);
                    const uint8_t nn
                        = (sub == borrow_subop::checked_local) ?
                              1u :
                              (sub == borrow_subop::nullable_local ? 0u : out.non_null[n.lhs]);
                    const auto raw_bk = node_borrow_kind(n);
                    const auto bk     = (raw_bk != borrow_kind::none) ? raw_bk : out.bkind[n.lhs];
                    changed = set_fact(id, nn, out.atomic_leaf[n.lhs] | fl, bk) || changed;
                } else if (op == prim_op::retain_ref && n.lhs < ncount) {
                    changed = set_fact(
                                  id,
                                  out.non_null[n.lhs],
                                  out.atomic_leaf[n.lhs] | fl,
                                  borrow_kind::none
                              )
                              || changed;
                } else if (op == prim_op::select && n.lhs < ncount && n.rhs < ncount) {
                    changed
                        = set_fact(
                              id,
                              static_cast<uint8_t>(out.non_null[n.lhs] & out.non_null[n.rhs]),
                              static_cast<uint8_t>(out.atomic_leaf[n.lhs] & out.atomic_leaf[n.rhs]),
                              join_borrow(out.bkind[n.lhs], out.bkind[n.rhs])
                          )
                          || changed;
                }
            }
        }
    }
    return true;
}

[[nodiscard]] bool node_clobbers_slot_or_cs(const prim_node& n) noexcept {
    switch (static_cast<prim_op>(n.op)) {
    case prim_op::store_field:
    case prim_op::store_indexed:
    case prim_op::critical_exit:
    case prim_op::critical_enter:
    case prim_op::call_direct:
    case prim_op::safepoint_poll: return true;
    case prim_op::call_frame_pure:
        return static_cast<pure_call_eff>(n.subop) == pure_call_eff::frame_effect;
    default: return false;
    }
}

[[nodiscard]] bool node_causes_side_effect(const prim_node& n) noexcept {
    switch (static_cast<prim_op>(n.op)) {
    case prim_op::store_field:
    case prim_op::store_indexed:
    case prim_op::commit_virt:
    case prim_op::call_direct:
    case prim_op::span_acquire:
    case prim_op::stream_kernel: return true;
    case prim_op::call_frame_pure:
        return static_cast<pure_call_eff>(n.subop) == pure_call_eff::frame_effect
               || (n.policy & CALL_STEALS_ARG_REFS) != 0u;
    default: return false;
    }
}

template<typename Fn>
bool visit_node_cutpoint(const prim_graph& g, const prim_node& n, Fn&& fn) noexcept {
    uint16_t cp_id = 0u;
    if (!node_has_cutpoint(n, cp_id) || cp_id >= g.cutpoints.size()) return true;
    const auto& cp = g.cutpoints[cp_id];
    if (cp.slot_count == 0u) return true;
    auto binds = g.arena->alloc_array<slot_binding>(cp.slot_count);
    if (binds.empty()
        || !decode_slot_map(
            {g.slot_map_bytes.data(), g.slot_map_bytes.size()},
            cp.slot_map_offset,
            cp.slot_count,
            binds
        ))
        return false;
    for (const auto& it : binds) fn(it.ssa_val_id);
    return true;
}

[[nodiscard]] uint32_t emit_retain_at(
    prim_graph& g,
    uint32_t    bb_id,
    uint32_t    pos,
    uint32_t    val_id,
    borrow_kind bk,
    uint8_t     is_leaf,
    prim_loc    loc
) noexcept {
    prim_node rn{};
    rn.op       = static_cast<uint8_t>(prim_op::retain_ref);
    rn.rep      = val_rep::obj_ref;
    rn.policy   = is_leaf != 0u ? MEM_PROVEN_ATOMIC_LEAF : 0u;
    rn.lhs      = val_id;
    auto& insts = g.blocks[bb_id].insts;
    if (pos == UINT32_MAX && bk == borrow_kind::locked_scope) {
        for (uint32_t i = 0; i < insts.size; ++i) {
            if (static_cast<prim_op>(g.nodes[insts.data[i]].op) == prim_op::critical_exit) {
                pos = i;
                break;
            }
        }
    }
    if (pos == UINT32_MAX) return g.insert_before_term(bb_id, rn, loc);
    const uint32_t id = g.add_node(rn, loc);
    if (id == UINT32_MAX || !insts.push(*g.arena, 0u)) return UINT32_MAX;
    for (uint32_t k = insts.size - 1u; k > pos; --k) insts.data[k] = insts.data[k - 1u];
    insts.data[pos] = id;
    return id;
}

[[nodiscard]] uint32_t locked_mem_token(const prim_graph& g, const prim_node& n) noexcept {
    const auto op = static_cast<prim_op>(n.op);
    if (op == prim_op::load_field) return n.rhs;
    const auto sargs = g.extra_args_of(n);
    if ((op == prim_op::store_field || op == prim_op::load_indexed) && sargs.size() >= 2u)
        return sargs[1];
    return (op == prim_op::store_indexed && sargs.size() >= 3u) ? sargs[2] : UINT32_MAX;
}

template<typename IsOwningSlotFn>
[[nodiscard]] bool check_unique_owning_args(
    const prim_graph&         g,
    const obj_facts&          facts,
    std::span<const uint32_t> args,
    IsOwningSlotFn&&          is_owning_slot
) noexcept {
    for (size_t i = 0; i < args.size(); ++i) {
        if (!is_owning_slot(i)) continue;
        const uint32_t aid = args[i];
        if (g.nodes[aid].rep != val_rep::obj_ref) continue;
        if (facts.bkind[aid] != borrow_kind::none && facts.bkind[aid] != borrow_kind::pinned_const)
            return false;
        if (facts.bkind[aid] == borrow_kind::none) {
            const uint32_t rt = owner_root(g, aid);
            for (size_t j = i + 1u; j < args.size(); ++j)
                if (is_owning_slot(j) && owner_root(g, args[j]) == rt) return false;
        }
    }
    return true;
}

}   // namespace

bool materialize_ownership(
    prim_graph& opt_g, bool is_free_threaded, compile_metrics* metrics
) noexcept {
    if (opt_g.oom()) return false;
    auto* arena = opt_g.arena;

    substrate::arena_vec<uint8_t> reachable(*arena);
    obj_facts                     facts(*arena);
    if (!compute_reachable(opt_g, reachable) || !compute_obj_facts(opt_g, facts)) return false;

    uint32_t rc_survived = 0u, rc_elided = 0u;
    auto     cp_mentions_root = [&](const prim_node& n, uint32_t rt) noexcept -> bool {
        bool hit = false;
        (void)visit_node_cutpoint(opt_g, n, [&](uint32_t u) noexcept {
            hit = hit || (owner_root(opt_g, u) == rt);
        });
        return hit;
    };
    auto mentions_root = [&](const prim_node& n, uint32_t rt) noexcept -> bool {
        bool hit = cp_mentions_root(n, rt);
        for_each_node_use(opt_g, n, [&](uint32_t u) noexcept {
            hit = hit || (owner_root(opt_g, u) == rt);
        });
        return hit;
    };

    auto promote_clobbered = [&](uint32_t b, uint32_t id, uint32_t next_idx) noexcept -> bool {
        auto& bb        = opt_g.blocks[b];
        bool  clobbered = false, used_after = false;
        for (uint32_t j = next_idx; j < bb.insts.size && !used_after; ++j) {
            const auto& later = opt_g.nodes[bb.insts.data[j]];
            if (clobbered && mentions_root(later, id)) used_after = true;
            if (node_clobbers_slot_or_cs(later) || (is_free_threaded && op_may_suspend_cs(later))) {
                clobbered = true;
                if (cp_mentions_root(later, id)) used_after = true;
            }
        }
        for (size_t ob = 0; clobbered && !used_after && ob < opt_g.blocks.size(); ++ob) {
            if (reachable[ob] == 0u) continue;
            const auto& obb = opt_g.blocks[ob];
            for (const auto& ea : obb.edge_args)
                for (uint32_t a : ea.span())
                    if (owner_root(opt_g, a) == id) used_after = true;
            if (ob != b)
                for (uint32_t oid : obb.insts.span())
                    if (mentions_root(opt_g.nodes[oid], id)) used_after = true;
        }
        if (!used_after) return true;

        const uint32_t ret_id = emit_retain_at(
            opt_g, b, next_idx, id, borrow_kind::none, facts.atomic_leaf[id], opt_g.locs[id]
        );
        if (ret_id == UINT32_MAX) return false;
        for (size_t ob = 0; ob < opt_g.blocks.size(); ++ob) {
            if (reachable[ob] == 0u) continue;
            auto& obb = opt_g.blocks[ob];
            for (uint32_t j = (ob == b ? next_idx + 1u : 0u); j < obb.insts.size; ++j)
                remap_node_operands(
                    opt_g, opt_g.nodes[obb.insts.data[j]], [&](uint32_t& s) noexcept {
                        if (s == id) s = ret_id;
                    }
                );
            for (auto& ea : obb.edge_args)
                for (uint32_t& a : ea.span())
                    if (a == id) a = ret_id;
        }
        rc_survived += 1u;
        return compute_obj_facts(opt_g, facts);
    };

    for (uint32_t b = 0; b < static_cast<uint32_t>(opt_g.blocks.size()); ++b) {
        if (reachable[b] == 0u) continue;
        for (uint32_t pid : opt_g.blocks[b].params.span()) {
            if (opt_g.nodes[pid].rep == val_rep::obj_ref
                && facts.bkind[pid] == borrow_kind::locked_scope && !promote_clobbered(b, pid, 0u))
                return false;
        }
        for (uint32_t i = 0; i < opt_g.blocks[b].insts.size; ++i) {
            const uint32_t id = opt_g.blocks[b].insts.data[i];
            const auto&    n  = opt_g.nodes[id];
            const auto     op = static_cast<prim_op>(n.op);
            if (n.rep != val_rep::obj_ref || facts.bkind[id] == borrow_kind::none
                || facts.bkind[id] == borrow_kind::pinned_const)
                continue;
            if (op != prim_op::load_field && op != prim_op::load_indexed
                && facts.bkind[id] != borrow_kind::locked_scope)
                continue;
            const uint32_t prev_sz = opt_g.blocks[b].insts.size;
            if (!promote_clobbered(b, id, i + 1u)) return false;
            if (opt_g.blocks[b].insts.size > prev_sz) i += 1u;
        }
    }

    const auto   orig_ncount = static_cast<uint32_t>(opt_g.nodes.size());
    const size_t orig_bcount = opt_g.blocks.size();
    auto         blks        = arena->alloc_array<demand_block_desc>(orig_bcount);
    auto         din         = arena->alloc_array<bitword_view>(orig_bcount);
    auto         dout        = arena->alloc_array<bitword_view>(orig_bcount);
    auto         din_root    = arena->alloc_array<bitword_view>(orig_bcount);
    auto         dout_root   = arena->alloc_array<bitword_view>(orig_bcount);
    auto         sa          = alloc_bitwords(*arena, orig_ncount);
    auto         sb          = alloc_bitwords(*arena, orig_ncount);
    if (opt_g.oom()) return false;

    for (size_t b = 0; b < orig_bcount; ++b) {
        const auto& bb = opt_g.blocks[b];
        din[b]         = alloc_bitwords(*arena, orig_ncount);
        dout[b]        = alloc_bitwords(*arena, orig_ncount);
        din_root[b]    = alloc_bitwords(*arena, orig_ncount);
        dout_root[b]   = alloc_bitwords(*arena, orig_ncount);
        if (reachable[b] == 0u) continue;
        auto edges = arena->alloc_array<demand_edge_desc>(2);
        if (opt_g.oom()) return false;
        substrate::arena_vec<uint32_t> nuses(*arena), ruses(*arena);
        if (b > 0u) {
            for (uint32_t pid : bb.params.span())
                if (opt_g.nodes[pid].rep == val_rep::obj_ref) (void)nuses.push_back(pid);
        }
        for (uint32_t id : bb.insts.span()) {
            for_each_node_use(opt_g, opt_g.nodes[id], [&](uint32_t u) noexcept {
                (void)nuses.push_back(u);
            });
            (void)visit_node_cutpoint(opt_g, opt_g.nodes[id], [&](uint32_t u) noexcept {
                (void)ruses.push_back(u);
            });
        }
        size_t ecnt = 0;
        (void)for_each_term_edge(
            opt_g, static_cast<uint32_t>(b), [&](uint32_t sbb, uint8_t arm) noexcept {
                if (sbb == PRIM_RETURN_BB) {
                    for (uint32_t a : bb.edge_args[arm].span()) {
                        (void)nuses.push_back(a);
                        dout[b].set(a);
                    }
                } else if (
                    sbb < orig_bcount && reachable[sbb] != 0u
                    && bb.edge_args[arm].size == opt_g.blocks[sbb].params.size
                ) {
                    edges[ecnt++] = {sbb, bb.edge_args[arm].span(), {}};
                }
                return true;
            }
        );
        blks[b]
            = {bb.params.span(),
               bb.insts.span(),
               {nuses.data(), nuses.size()},
               {ruses.data(), ruses.size()},
               edges.first(ecnt)};
    }
    if (opt_g.oom() || !propagate_edge_demand(blks, din, sa, sb)) return false;

    for (size_t b = 0; b < orig_bcount; ++b) {
        if (reachable[b] == 0u) continue;
        if (!accum_demand_out_edges(
                blks, {din.data(), orig_bcount}, blks[b].out_edges, dout[b], sa
            ))
            return false;
        din[b].for_each_set_bit([&](uint32_t u) noexcept {
            const uint32_t rt = owner_root(opt_g, u);
            for (uint32_t pid : opt_g.blocks[b].params.span())
                if (pid == rt) return;
            din_root[b].set(rt);
        });
        dout[b].for_each_set_bit([&](uint32_t u) noexcept {
            dout_root[b].set(owner_root(opt_g, u));
        });
    }

    auto is_true_owner = [&](uint32_t r) noexcept -> bool {
        return r < orig_ncount && opt_g.nodes[r].rep == val_rep::obj_ref
               && facts.bkind[r] == borrow_kind::none && owner_root(opt_g, r) == r;
    };

    bitword_view alive_owned = alloc_bitwords(*arena, orig_ncount);
    if (opt_g.oom()) return false;

    for (uint32_t b = 0; b < static_cast<uint32_t>(orig_bcount); ++b) {
        if (reachable[b] == 0u || opt_g.blocks[b].insts.empty()) continue;
        alive_owned.clear();
        din_root[b].for_each_set_bit([&](uint32_t r) noexcept {
            if (is_true_owner(r)) alive_owned.set(r);
        });
        for (uint32_t pid : opt_g.blocks[b].params.span())
            if (is_true_owner(pid)) alive_owned.set(pid);

        for (uint32_t idx = 0; idx < opt_g.blocks[b].insts.size; ++idx) {
            const uint32_t  id = opt_g.blocks[b].insts.data[idx];
            const prim_node n  = opt_g.nodes[id];
            const auto      op = static_cast<prim_op>(n.op);
            if (op == prim_op::release_ref) {
                alive_owned.reset(owner_root(opt_g, n.lhs));
                continue;
            }
            if ((op == prim_op::call_direct || op == prim_op::call_frame_pure)
                && (n.policy & CALL_STEALS_ARG_REFS) != 0u) {
                for (uint16_t k = 0; k < n.extra_u16; ++k) {
                    const uint32_t aid = opt_g.arg_pool[n.rhs + k];
                    if (aid >= orig_ncount || opt_g.nodes[aid].rep != val_rep::obj_ref) continue;
                    if (facts.bkind[aid] == borrow_kind::pinned_const) {
                        rc_elided += 1u;
                        continue;
                    }
                    const uint32_t rt = owner_root(opt_g, aid);
                    bool           need_dup
                        = !alive_owned.test(rt) || dout_root[b].test(rt) || cp_mentions_root(n, rt);
                    for (uint16_t k2 = static_cast<uint16_t>(k + 1u); !need_dup && k2 < n.extra_u16;
                         ++k2)
                        need_dup = owner_root(opt_g, opt_g.arg_pool[n.rhs + k2]) == rt;
                    for (uint32_t j = idx + 1u; !need_dup && j < opt_g.blocks[b].insts.size; ++j)
                        need_dup = mentions_root(opt_g.nodes[opt_g.blocks[b].insts.data[j]], rt);
                    if (!need_dup) {
                        alive_owned.reset(rt);
                        rc_elided += 1u;
                        continue;
                    }
                    const uint32_t rid = emit_retain_at(
                        opt_g,
                        b,
                        idx,
                        aid,
                        borrow_kind::none,
                        facts.atomic_leaf[aid],
                        opt_g.locs[id]
                    );
                    if (rid == UINT32_MAX) return false;
                    opt_g.arg_pool[n.rhs + k] = rid;
                    rc_survived += 1u;
                    idx += 1u;
                }
            }
            if (is_true_owner(id)) alive_owned.set(id);
        }

        const uint32_t term_id = opt_g.blocks[b].insts.data[opt_g.blocks[b].insts.size - 1u];
        const auto     top     = static_cast<prim_op>(opt_g.nodes[term_id].op);
        const uint16_t succ0   = opt_g.nodes[term_id].aux_id;
        const uint16_t succ1   = opt_g.nodes[term_id].extra_u16;
        const prim_loc tloc    = opt_g.locs[term_id];

        auto apply_edge_plan = [&](uint32_t succ_bb, uint8_t arm) noexcept -> bool {
            substrate::arena_vec<edge_src_desc> srcs(*arena);
            substrate::arena_vec<edge_dst_desc> dsts(*arena);
            auto ensure_src = [&](uint32_t rt, edge_src_kind sk, bool dom_live) noexcept -> bool {
                for (const auto& s : srcs)
                    if (s.val_id == rt) return true;
                return srcs.push_back({rt, sk, dom_live});
            };
            alive_owned.for_each_set_bit([&](uint32_t rt) noexcept {
                const bool dom = (succ_bb != PRIM_RETURN_BB && succ_bb < orig_bcount
                                  && reachable[succ_bb] != 0u)
                                 && din_root[succ_bb].test(rt);
                (void)ensure_src(rt, edge_src_kind::owned, dom);
            });

            for (uint32_t p = 0; p < opt_g.blocks[b].edge_args[arm].size; ++p) {
                const uint32_t aid = opt_g.blocks[b].edge_args[arm].data[p];
                if (aid >= orig_ncount || opt_g.nodes[aid].rep != val_rep::obj_ref) continue;
                edge_dst_kind dk = edge_dst_kind::owning;
                if (succ_bb != PRIM_RETURN_BB) {
                    if (succ_bb >= orig_bcount || p >= opt_g.blocks[succ_bb].params.size) continue;
                    const uint32_t pid = opt_g.blocks[succ_bb].params.data[p];
                    dk = facts.bkind[pid] == borrow_kind::none ? edge_dst_kind::owning :
                                                                 edge_dst_kind::borrowed;
                }
                const uint32_t rt = owner_root(opt_g, aid);
                if (facts.bkind[rt] == borrow_kind::none) {
                    if (!alive_owned.test(rt)) return false;
                } else {
                    const auto sk = facts.bkind[rt] == borrow_kind::pinned_const ?
                                        edge_src_kind::null_sentinel :
                                        edge_src_kind::anchored_borrow;
                    if (!ensure_src(rt, sk, false)) return false;
                }
                if (!dsts.push_back({static_cast<uint16_t>(p), dk, rt})) return false;
            }
            if (opt_g.oom()) return false;
            if (srcs.empty() && dsts.empty()) return true;

            auto acts = arena->alloc_array<transfer_action>(srcs.size() + dsts.size() * 2u + 4u);
            if (acts.empty()) return false;
            const auto plan
                = plan_edge_transfers({srcs.data(), srcs.size()}, {dsts.data(), dsts.size()}, acts);
            if (plan.status != transfer_status::ok) return false;

            rc_survived += plan.retain_count;
            if (dsts.size() >= plan.retain_count)
                rc_elided += static_cast<uint32_t>(dsts.size()) - plan.retain_count;
            if (plan.retain_count == 0u && plan.release_count == 0u) return true;

            const uint32_t emit_bb = opt_g.split_branch_edge(b, arm, succ_bb);
            if (emit_bb == UINT32_MAX) return false;
            const uint8_t emit_arm = (emit_bb == b) ? arm : 0u;

            for (uint32_t ai = 0; ai < plan.action_count; ++ai) {
                const transfer_action act = acts[ai];
                if (act.op == transfer_op::bind_param) {
                    edge_dst_kind dk = edge_dst_kind::borrowed;
                    for (const auto& d : dsts)
                        if (d.param_idx == act.dst_param_idx) dk = d.kind;
                    if (dk != edge_dst_kind::owning || act.moved_owned != 0u
                        || facts.bkind[act.src_val_id] == borrow_kind::pinned_const)
                        continue;
                    const uint32_t aid
                        = opt_g.blocks[emit_bb].edge_args[emit_arm].data[act.dst_param_idx];
                    const prim_loc loc = aid < opt_g.locs.size() ? opt_g.locs[aid] : tloc;
                    const uint32_t rid = emit_retain_at(
                        opt_g,
                        emit_bb,
                        UINT32_MAX,
                        aid,
                        facts.bkind[aid],
                        facts.atomic_leaf[aid],
                        loc
                    );
                    if (rid == UINT32_MAX) return false;
                    opt_g.blocks[emit_bb].edge_args[emit_arm].data[act.dst_param_idx] = rid;
                } else if (act.op == transfer_op::release_ref) {
                    prim_node rel{};
                    rel.op  = static_cast<uint8_t>(prim_op::release_ref);
                    rel.rep = val_rep::void_;
                    rel.policy
                        = facts.atomic_leaf[act.src_val_id] != 0u ? MEM_PROVEN_ATOMIC_LEAF : 0u;
                    rel.lhs = act.src_val_id;
                    if (opt_g.insert_before_term(emit_bb, rel, tloc) == UINT32_MAX) return false;
                }
            }
            return true;
        };

        if (top == prim_op::region_jump && !apply_edge_plan(succ0, 0u)) return false;
        if (top == prim_op::region_branch
            && (!apply_edge_plan(succ0, 0u) || !apply_edge_plan(succ1, 1u)))
            return false;
    }

    if (metrics != nullptr) {
        metrics->rc_ops_survived
            = static_cast<uint16_t>(rc_survived > UINT16_MAX ? UINT16_MAX : rc_survived);
        metrics->rc_ops_elided
            = static_cast<uint16_t>(rc_elided > UINT16_MAX ? UINT16_MAX : rc_elided);
    }
    return !opt_g.oom();
}

verify_report verify_graph(
    const prim_graph& opt_g, const prim_graph* resume_g, bool is_free_threaded
) noexcept {
    if (opt_g.oom() || opt_g.blocks.empty()) return {verify_err::oom_or_corrupt_id, 0u, UINT32_MAX};
    auto*             arena  = opt_g.arena;
    const size_t      ncount = opt_g.nodes.size(), bcount = opt_g.blocks.size();
    const prim_graph* src_g = (resume_g != nullptr) ? resume_g : &opt_g;

    for (uint32_t b = 0; b < static_cast<uint32_t>(bcount); ++b) {
        const auto& bb = opt_g.blocks[b];
        if (bb.insts.empty()) {
            if (b == 0u || !bb.in_edges.empty())
                return {verify_err::unterminated_block, b, UINT32_MAX};
            continue;
        }
        const uint32_t last_id = bb.insts.data[bb.insts.size - 1u];
        if (last_id >= ncount || !is_terminator_op(static_cast<prim_op>(opt_g.nodes[last_id].op)))
            return {verify_err::unterminated_block, b, last_id};
        for (uint32_t ii = 0; ii + 1u < bb.insts.size; ++ii) {
            const uint32_t id = bb.insts.data[ii];
            if (id >= ncount) return {verify_err::oom_or_corrupt_id, b, id};
            if (is_terminator_op(static_cast<prim_op>(opt_g.nodes[id].op)))
                return {verify_err::unterminated_block, b, id};
        }
        const bool edges_ok
            = for_each_term_edge(opt_g, b, [&](uint32_t succ_bb, uint8_t arm) noexcept {
                  if (succ_bb == PRIM_RETURN_BB) {
                      for (uint32_t a : bb.edge_args[arm].span())
                          if (a >= ncount) return false;
                      return true;
                  }
                  if (succ_bb >= bcount) return false;
                  const auto& sbb = opt_g.blocks[succ_bb];
                  if (bb.edge_args[arm].size != sbb.params.size) return false;
                  for (uint32_t p = 0; p < sbb.params.size; ++p) {
                      const uint32_t aid = bb.edge_args[arm].data[p], pid = sbb.params.data[p];
                      if (aid >= ncount || pid >= ncount
                          || opt_g.nodes[aid].rep != opt_g.nodes[pid].rep)
                          return false;
                  }
                  return true;
              });
        if (!edges_ok) return {verify_err::edge_arity_or_rep_mismatch, b, last_id};
    }

    cfg_dom_tree dom(*arena);
    obj_facts    facts(*arena);
    if (!dom.build(opt_g) || !compute_obj_facts(opt_g, facts))
        return {verify_err::oom_or_corrupt_id, 0u, UINT32_MAX};

    substrate::arena_vec<uint8_t>  visited(*arena), in_eff(*arena);
    substrate::arena_vec<cs_state> in_cs(*arena);
    substrate::arena_vec<uint32_t> in_span(*arena), in_pc(*arena), in_ev(*arena);
    substrate::arena_vec<uint8_t>  tok_cs_slot(*arena), tok_span_slot(*arena);
    const auto                     ncount_u32   = static_cast<uint32_t>(ncount);
    auto                           in_locked    = arena->alloc_array<bitword_view>(bcount);
    bitword_view                   locked_valid = alloc_bitwords(*arena, ncount_u32);
    for (size_t b = 0; b < bcount; ++b) in_locked[b] = alloc_bitwords(*arena, ncount_u32);

    if (opt_g.oom() || !visited.resize(bcount, 0u) || !in_cs.resize(bcount, cs_state{})
        || !in_span.resize(bcount, 0u) || !in_eff.resize(bcount, 0u) || !in_pc.resize(bcount, 0u)
        || !in_ev.resize(bcount, 0u) || !tok_cs_slot.resize(ncount, UINT8_MAX)
        || !tok_span_slot.resize(ncount, UINT8_MAX))
        return {verify_err::oom_or_corrupt_id, 0u, UINT32_MAX};

    visited[0u] = 1u;
    for (bool changed = true; changed;) {
        changed = false;
        for (uint32_t b = 0; b < static_cast<uint32_t>(bcount); ++b) {
            if (visited[b] == 0u || opt_g.blocks[b].insts.empty()) continue;
            const auto& bb        = opt_g.blocks[b];
            cs_state    cs        = in_cs[b];
            uint32_t    span_mask = in_span[b], min_pc = in_pc[b], min_ev = in_ev[b];
            bool        has_eff = in_eff[b] != 0u;

            locked_valid.copy_from(in_locked[b]);
            if (cs.mask == 0u) locked_valid.clear();
            if (cs.mask != 0u) {
                for (uint32_t pid : bb.params.span())
                    if (facts.bkind[pid] == borrow_kind::locked_scope) locked_valid.set(pid);
            }

            uint32_t ev_cur = bb.ev_begin;
            for (uint32_t id : bb.insts.span()) {
                while (ev_cur < bb.ev_end && ev_cur < opt_g.local_events.size()
                       && opt_g.local_events[ev_cur].at_prim_pc == id) {
                    const auto& ev = opt_g.local_events[ev_cur++];
                    if (ev.op == local_op::store || ev.op == local_op::del
                        || ev.op == local_op::load_and_clear) {
                        has_eff = true;
                        if (ev_cur > min_ev) min_ev = ev_cur;
                    }
                }

                const auto& n       = opt_g.nodes[id];
                const auto  op      = static_cast<prim_op>(n.op);
                bool        args_ok = true, bad_locked = false, bad_use = false;
                (void)opt_g.extra_args_of(n, &args_ok);
                if (is_free_threaded && op_may_suspend_cs(n)) locked_valid.clear();
                if (!args_ok) return {verify_err::oom_or_corrupt_id, b, id};
                for_each_node_use(opt_g, n, [&](uint32_t u) noexcept {
                    if (u >= ncount) {
                        bad_use = true;
                        return;
                    }
                    if (facts.bkind[u] == borrow_kind::locked_scope
                        && opt_g.nodes[u].rep == val_rep::obj_ref && !locked_valid.test(u))
                        bad_locked = true;
                });
                if (bad_use) return {verify_err::oom_or_corrupt_id, b, id};
                if (bad_locked) return {verify_err::cs_unbalanced_or_escaped, b, id};

                if (op == prim_op::select && n.rep == val_rep::obj_ref
                    && facts.bkind[id] == borrow_kind::none
                    && owner_root(opt_g, n.lhs) != owner_root(opt_g, n.rhs))
                    return {verify_err::missing_owner_or_anchor, b, id};

                if (op == prim_op::unbox || op == prim_op::load_field || op == prim_op::store_field
                    || op == prim_op::load_indexed || op == prim_op::store_indexed
                    || op == prim_op::span_acquire || op == prim_op::guard_epoch) {
                    if (n.lhs >= ncount) return {verify_err::oom_or_corrupt_id, b, id};
                    if (opt_g.nodes[n.lhs].rep == val_rep::obj_ref && facts.non_null[n.lhs] == 0u)
                        return {verify_err::unproved_null_deref, b, id};
                }
                if (op == prim_op::guard_epoch
                    && (n.subop > static_cast<uint8_t>(epoch_rhs_kind::ssa_u64)
                        || (guard_epoch_has_ssa_rhs(n)
                            && (n.rhs >= ncount || opt_g.nodes[n.rhs].rep != val_rep::u64))))
                    return {verify_err::edge_arity_or_rep_mismatch, b, id};

                if ((op == prim_op::load_field || op == prim_op::store_field
                     || op == prim_op::load_indexed || op == prim_op::store_indexed)
                    && node_mem_order(n) == mem_order::volatile_locked) {
                    const uint32_t tok = locked_mem_token(opt_g, n);
                    if (tok >= ncount || tok_cs_slot[tok] >= 16u || cs.tok[tok_cs_slot[tok]] != tok)
                        return {verify_err::cs_unbalanced_or_escaped, b, id};
                }

                uint16_t cp_id = 0u;
                if (node_has_cutpoint(n, cp_id)) {
                    if (cp_id >= opt_g.cutpoints.size()) {
                        if (cs.mask != 0u) return {verify_err::cs_unbalanced_or_escaped, b, id};
                        if (span_mask != 0u) return {verify_err::span_mask_inconsistent, b, id};
                    } else {
                        const auto& cp = opt_g.cutpoints[cp_id];
                        if (cp.active_cs_mask != cs.mask)
                            return {verify_err::cs_unbalanced_or_escaped, b, id};
                        if (cp.active_span_mask != span_mask)
                            return {verify_err::span_mask_inconsistent, b, id};
                        bool verified_boundary = false;
                        if (op == prim_op::deopt_continue && id < opt_g.opt_to_resume_pc.size()) {
                            const uint32_t stid = opt_g.opt_to_resume_pc[id];
                            if (stid < src_g->nodes.size()) {
                                const auto& stn        = src_g->nodes[stid];
                                const auto  stop       = static_cast<prim_op>(stn.op);
                                auto        match_succ = [&](uint32_t sb_id) noexcept {
                                    if (sb_id == PRIM_RETURN_BB || sb_id >= src_g->blocks.size())
                                        return false;
                                    const auto& ubb = src_g->blocks[sb_id];
                                    return !ubb.insts.empty()
                                           && cp.resume_prim_pc == ubb.insts.data[0]
                                           && cp.resume_ev_idx == ubb.ev_begin;
                                };
                                verified_boundary
                                    = (stop == prim_op::region_jump && match_succ(stn.aux_id))
                                      || (stop == prim_op::region_branch
                                          && (match_succ(stn.aux_id) || match_succ(stn.extra_u16)));
                            }
                        }
                        if (has_eff && !verified_boundary
                            && (cp.resume_prim_pc < min_pc
                                || (cp.resume_prim_pc == min_pc && cp.resume_ev_idx < min_ev)))
                            return {verify_err::exit_coords_non_monotone, b, id};
                        if (cp.resume_ev_idx > 0u && cp.resume_ev_idx <= src_g->local_events.size()
                            && (src_g->local_events[cp.resume_ev_idx - 1u].flags
                                & LOCAL_EV_DEFER_RELEASE)
                                   != 0u) {
                            for (const auto& sbb : src_g->blocks) {
                                if (cp.resume_ev_idx > sbb.ev_begin
                                    && cp.resume_ev_idx < sbb.ev_end)
                                    return {verify_err::exit_coords_non_monotone, b, id};
                            }
                        }
                        if (!visit_node_cutpoint(opt_g, n, [](uint32_t) noexcept {}))
                            return {verify_err::oom_or_corrupt_id, b, id};
                    }
                }

                if (has_eff) {
                    if (op == prim_op::release_ref) {
                        const bool ok_leaf = (n.policy & MEM_PROVEN_ATOMIC_LEAF) != 0u
                                             || (n.lhs < ncount && facts.atomic_leaf[n.lhs] != 0u);
                        if (!ok_leaf) return {verify_err::post_effect_may_run_py, b, id};
                    } else if (op == prim_op::store_field || op == prim_op::store_indexed) {
                        const uint32_t vid = opt_g.stored_val_id(n);
                        if (vid < ncount && opt_g.nodes[vid].rep == val_rep::obj_ref
                            && (n.policy & MEM_PROVEN_ATOMIC_LEAF) == 0u)
                            return {verify_err::post_effect_may_run_py, b, id};
                    }
                }

                if (op == prim_op::critical_enter) {
                    if (n.aux_id >= 16u || (cs.mask >> n.aux_id) != 0u)
                        return {verify_err::cs_unbalanced_or_escaped, b, id};
                    locked_valid.clear();
                    cs.mask |= (1u << n.aux_id);
                    cs.tok[n.aux_id] = id;
                    tok_cs_slot[id]  = static_cast<uint8_t>(n.aux_id);
                } else if (op == prim_op::critical_exit) {
                    if (n.lhs >= ncount || tok_cs_slot[n.lhs] >= 16u
                        || (cs.mask >> tok_cs_slot[n.lhs]) != 1u
                        || cs.tok[tok_cs_slot[n.lhs]] != n.lhs)
                        return {verify_err::cs_unbalanced_or_escaped, b, id};
                    cs.mask &= ~(1u << tok_cs_slot[n.lhs]);
                    cs.tok[tok_cs_slot[n.lhs]] = UINT32_MAX;
                    locked_valid.clear();
                } else if (
                    op == prim_op::call_direct || op == prim_op::safepoint_poll
                    || (op == prim_op::call_frame_pure
                        && static_cast<pure_call_eff>(n.subop) == pure_call_eff::frame_effect)
                ) {
                    locked_valid.clear();
                } else if (op == prim_op::span_acquire) {
                    if (n.subop >= V16_MAX_STREAMS || (span_mask & (1u << n.subop)) != 0u)
                        return {verify_err::span_mask_inconsistent, b, id};
                    span_mask |= (1u << n.subop);
                    tok_span_slot[id] = n.subop;
                } else if (op == prim_op::span_release) {
                    if (n.lhs >= ncount || tok_span_slot[n.lhs] >= V16_MAX_STREAMS
                        || (span_mask & (1u << tok_span_slot[n.lhs])) == 0u)
                        return {verify_err::span_mask_inconsistent, b, id};
                    span_mask &= ~(1u << tok_span_slot[n.lhs]);
                }

                if (n.rep == val_rep::obj_ref && facts.bkind[id] == borrow_kind::locked_scope
                    && cs.mask != 0u)
                    locked_valid.set(id);
                if (node_causes_side_effect(n)) {
                    has_eff         = true;
                    uint32_t src_pc = UINT32_MAX;
                    if (id < opt_g.opt_to_resume_pc.size()) {
                        src_pc = opt_g.opt_to_resume_pc[id];
                    } else if (resume_g == nullptr || resume_g == &opt_g) {
                        src_pc = id;
                    }
                    if (src_pc != UINT32_MAX && src_pc + 1u > min_pc) min_pc = src_pc + 1u;
                }
            }

            const uint32_t term_id  = bb.insts.data[bb.insts.size - 1u];
            verify_err     edge_err = verify_err::ok;
            (void)for_each_term_edge(opt_g, b, [&](uint32_t succ_bb, uint8_t arm) noexcept {
                const auto args = bb.edge_args[arm].span();
                if (succ_bb == PRIM_RETURN_BB) {
                    if (cs.mask != 0u)
                        edge_err = verify_err::cs_unbalanced_or_escaped;
                    else if (span_mask != 0u)
                        edge_err = verify_err::span_mask_inconsistent;
                    else if (!check_unique_owning_args(opt_g, facts, args, [](size_t) noexcept {
                                 return true;
                             }))
                        edge_err = verify_err::missing_owner_or_anchor;
                    return edge_err == verify_err::ok;
                }

                const auto& sbb = opt_g.blocks[succ_bb];
                for (uint32_t p = 0; p < sbb.params.size; ++p) {
                    const uint32_t pid = sbb.params.data[p], aid = args[p];
                    if (opt_g.nodes[pid].rep == val_rep::obj_ref
                        && facts.bkind[pid] == borrow_kind::locked_scope
                        && (cs.mask == 0u || !locked_valid.test(aid))) {
                        edge_err = verify_err::cs_unbalanced_or_escaped;
                        return false;
                    }
                }
                if (!check_unique_owning_args(opt_g, facts, args, [&](size_t p) noexcept {
                        return facts.bkind[sbb.params.data[p]] == borrow_kind::none;
                    })) {
                    edge_err = verify_err::missing_owner_or_anchor;
                    return false;
                }

                const bool     is_backedge = dom.dominates(succ_bb, b);
                const uint32_t edge_pc     = is_backedge ? 0u : min_pc;
                const uint32_t edge_ev     = is_backedge ? 0u : min_ev;
                if (visited[succ_bb] == 0u) {
                    visited[succ_bb] = 1u;
                    in_cs[succ_bb]   = cs;
                    in_span[succ_bb] = span_mask;
                    in_eff[succ_bb]  = has_eff ? 1u : 0u;
                    in_pc[succ_bb]   = edge_pc;
                    in_ev[succ_bb]   = edge_ev;
                    in_locked[succ_bb].copy_from(locked_valid);
                    changed = true;
                } else {
                    if (!(in_cs[succ_bb] == cs) || in_span[succ_bb] != span_mask) {
                        edge_err = !(in_cs[succ_bb] == cs) ? verify_err::cs_unbalanced_or_escaped :
                                                             verify_err::span_mask_inconsistent;
                        return false;
                    }
                    if (in_locked[succ_bb].and_with(locked_valid)) changed = true;
                    const uint8_t  neff = static_cast<uint8_t>(in_eff[succ_bb] | uint8_t{has_eff});
                    const uint32_t npc  = std::max(edge_pc, in_pc[succ_bb]);
                    const uint32_t nev  = std::max(edge_ev, in_ev[succ_bb]);
                    if (neff != in_eff[succ_bb] || npc != in_pc[succ_bb] || nev != in_ev[succ_bb]) {
                        in_eff[succ_bb] = neff;
                        in_pc[succ_bb]  = npc;
                        in_ev[succ_bb]  = nev;
                        changed         = true;
                    }
                }
                return true;
            });
            if (edge_err != verify_err::ok) return {edge_err, b, term_id};
        }
    }
    return {};
}


bool cfg_dom_tree::dominates(uint32_t a, uint32_t b) const noexcept {
    if (a == b) return a < reachable.size() && reachable[a] != 0u;
    if (a >= reachable.size() || b >= reachable.size() || reachable[a] == 0u
        || reachable[b] == 0u) {
        return false;
    }
    for (uint32_t cur = b; cur != 0u;) {
        const uint32_t next = idom[cur];
        if (next == a) return true;
        if (next == cur || next == UINT32_MAX) break;
        cur = next;
    }
    return a == 0u;
}

bool cfg_dom_tree::build(const prim_graph& g, const char** out_err) noexcept {
    auto fail = [&](const char* msg) noexcept {
        if (out_err != nullptr && *out_err == nullptr) *out_err = msg;
        return false;
    };
    if (g.oom() || g.arena == nullptr || g.blocks.empty()) return fail("INVALID_PRIM_GRAPH");
    auto&      arena = *g.arena;
    const auto nb    = static_cast<uint32_t>(g.blocks.size());
    rpo.clear();
    if (!reachable.resize(nb, 0u) || !rpo_idx.resize(nb, UINT32_MAX) || !idom.resize(nb, UINT32_MAX)
        || !pred_off.resize(nb + 1u, 0u)) {
        return fail("COMPILE_ARENA_OOM");
    }
    for (uint32_t i = 0; i < nb; ++i) {
        reachable[i] = 0u;
        rpo_idx[i]   = UINT32_MAX;
        idom[i]      = UINT32_MAX;
        pred_off[i]  = 0u;
    }
    pred_off[nb] = 0u;

    struct dfs_frame {
        uint32_t bb    = 0;
        uint8_t  stage = 0;
    };
    substrate::arena_vec<dfs_frame> stk(arena);
    substrate::arena_vec<uint32_t>  post(arena);
    if (!stk.push_back({0u, 0u})) return fail("COMPILE_ARENA_OOM");
    reachable[0u] = 1u;

    while (!stk.empty()) {
        dfs_frame&  top = stk[stk.size() - 1u];
        const auto& bb  = g.blocks[top.bb];
        if (bb.insts.empty()) return fail("EMPTY_PRIM_BLOCK");
        const uint32_t tid = bb.insts.data[bb.insts.size - 1u];
        if (tid >= g.nodes.size()) return fail("INVALID_PRIM_GRAPH");
        const auto&    term     = g.nodes[tid];
        const auto     op       = static_cast<prim_op>(term.op);
        const uint32_t succs[2] = {term.aux_id, term.extra_u16};
        const uint32_t nsucc
            = (op == prim_op::region_branch) ?
                  2u :
                  ((op == prim_op::region_jump && term.aux_id != PRIM_RETURN_BB) ? 1u : 0u);
        if (top.stage < nsucc) {
            const uint32_t s = succs[top.stage++];
            if (s == PRIM_RETURN_BB) continue;
            if (s >= nb) return fail("CFG_TARGET_OOB");
            if (reachable[s] == 0u) {
                reachable[s] = 1u;
                if (!stk.push_back({s, 0u})) return fail("COMPILE_ARENA_OOM");
            }
        } else {
            const uint32_t fin = top.bb;
            stk.pop_back();
            if (!post.push_back(fin)) return fail("COMPILE_ARENA_OOM");
        }
    }

    if (!rpo.reserve(post.size())) return fail("COMPILE_ARENA_OOM");
    for (size_t rev = post.size(); rev-- > 0u;) {
        rpo_idx[post[rev]] = static_cast<uint32_t>(rpo.size());
        (void)rpo.push_back(post[rev]);
    }

    uint32_t total_preds = 0u;
    for (uint32_t p : rpo) {
        (void)for_each_term_edge(g, p, [&](uint32_t s, uint8_t) noexcept {
            if (s != PRIM_RETURN_BB && s < nb) {
                pred_off[s + 1u] += 1u;
                total_preds += 1u;
            }
            return true;
        });
    }
    for (uint32_t b = 1u; b <= nb; ++b) pred_off[b] += pred_off[b - 1u];
    substrate::arena_vec<uint32_t> cur_off(arena);
    if (!pred_list.resize(total_preds, cfg_edge{}) || !cur_off.resize(nb, 0u))
        return fail("COMPILE_ARENA_OOM");
    for (uint32_t b = 0; b < nb; ++b) cur_off[b] = pred_off[b];
    for (uint32_t p : rpo) {
        (void)for_each_term_edge(g, p, [&](uint32_t s, uint8_t arm) noexcept {
            if (s != PRIM_RETURN_BB && s < nb) pred_list[cur_off[s]++] = cfg_edge{p, arm};
            return true;
        });
    }

    idom[0u]      = 0u;
    auto meet_dom = [&](uint32_t b1, uint32_t b2) noexcept -> uint32_t {
        while (b1 != b2) {
            while (rpo_idx[b1] > rpo_idx[b2]) b1 = idom[b1];
            while (rpo_idx[b2] > rpo_idx[b1]) b2 = idom[b2];
        }
        return b1;
    };
    for (bool changed = true; changed;) {
        changed = false;
        for (size_t i = 1u; i < rpo.size(); ++i) {
            const uint32_t b  = rpo[i];
            uint32_t       nd = UINT32_MAX;
            for (const cfg_edge& e : preds_of(b)) {
                if (idom[e.pred_bb] != UINT32_MAX)
                    nd = (nd == UINT32_MAX) ? e.pred_bb : meet_dom(e.pred_bb, nd);
            }
            if (nd != UINT32_MAX && idom[b] != nd) idom[b] = nd, changed = true;
        }
    }
    return true;
}

bool accum_demand_out_edges(
    std::span<const demand_block_desc> blocks,
    std::span<const bitword_view>      demand_in,
    std::span<const demand_edge_desc>  out_edges,
    bitword_view                       dst,
    bitword_view                       scratch
) noexcept {
    for (const auto& e : out_edges) {
        if (e.target_bb >= blocks.size()
            || e.actual_args.size() != blocks[e.target_bb].params.size())
            return false;
        const auto sp = blocks[e.target_bb].params;
        const auto sd = demand_in[e.target_bb];
        scratch.clear();
        scratch.union_with(sd);
        for (const uint32_t p : sp) scratch.reset(p);
        for (size_t i = 0; i < sp.size(); ++i)
            if (sd.test(sp[i])) scratch.set(e.actual_args[i]);
        for (const uint32_t u : e.edge_uses) scratch.set(u);
        dst.union_with(scratch);
    }
    return true;
}

bool propagate_edge_demand(
    std::span<const demand_block_desc> blocks,
    std::span<bitword_view>            demand_in,
    bitword_view                       scratch_a,
    bitword_view                       scratch_b
) noexcept {
    if (demand_in.size() < blocks.size()) return false;
    const auto din_const = std::span<const bitword_view>{demand_in.data(), blocks.size()};
    for (auto& d : demand_in.first(blocks.size())) d.clear();
    for (bool changed = true; changed;) {
        changed = false;
        for (size_t bi = blocks.size(); bi > 0u;) {
            const auto& blk = blocks[--bi];
            scratch_a.clear();
            for (const uint32_t u : blk.normal_uses) scratch_a.set(u);
            for (const uint32_t u : blk.recovery_uses) scratch_a.set(u);
            if (!accum_demand_out_edges(blocks, din_const, blk.out_edges, scratch_a, scratch_b))
                return false;
            for (const uint32_t d : blk.inst_defs) scratch_a.reset(d);
            changed = demand_in[bi].union_with(scratch_a) || changed;
        }
    }
    return true;
}

transfer_plan_res plan_edge_transfers(
    std::span<const edge_src_desc> sources,
    std::span<const edge_dst_desc> dsts,
    std::span<transfer_action>     out_actions
) noexcept {
    using enum edge_src_kind;
    using enum edge_dst_kind;
    using enum transfer_op;
    using enum transfer_status;
    auto find_src = [&](uint32_t id) noexcept -> size_t {
        for (size_t i = 0; i < sources.size(); ++i)
            if (sources[i].val_id == id) return i;
        return sources.size();
    };
    auto own_need = [&](size_t s) noexcept -> uint32_t {
        uint32_t n = (sources[s].dominating_live && sources[s].kind == owned);
        for (const auto& d : dsts) n += (d.src_val_id == sources[s].val_id && d.kind == owning);
        return n;
    };
    transfer_plan_res res{};
    auto              push = [&](transfer_action act) noexcept {
        if (res.action_count < out_actions.size()) out_actions[res.action_count] = act;
        res.action_count += 1u;
    };
    for (size_t s = 0; s < sources.size(); ++s) {
        const auto& src = sources[s];
        if (src.val_id == UINT32_MAX || find_src(src.val_id) != s) return {unknown_src};
        if (src.dominating_live && src.kind == unanchored_borrow) return {unanchored_borrow_dst};
        for (uint32_t r = (src.kind == owned); src.kind != null_sentinel && r < own_need(s); ++r)
            push({retain_ref, 0u, UINT16_MAX, src.val_id}), ++res.retain_count;
    }
    for (size_t di = 0; di < dsts.size(); ++di) {
        const auto&  d = dsts[di];
        const size_t s = find_src(d.src_val_id);
        if (s == sources.size()) return {unknown_src};
        const auto k = sources[s].kind;
        if (d.kind == borrowed && k != null_sentinel && k != anchored_borrow
            && !(k == owned && sources[s].dominating_live))
            return {unanchored_borrow_dst};
        uint8_t m = (d.kind == owning && k == owned && !sources[s].dominating_live);
        for (size_t j = 0; m != 0u && j < di; ++j)
            if (dsts[j].src_val_id == d.src_val_id && dsts[j].kind == owning) m = 0u;
        res.move_count += m;
        push({bind_param, m, d.param_idx, d.src_val_id});
    }
    for (size_t s = 0; s < sources.size(); ++s)
        if (sources[s].kind == owned && own_need(s) == 0u)
            push({release_ref, 0u, UINT16_MAX, sources[s].val_id}), ++res.release_count;
    return (res.action_count > out_actions.size()) ? transfer_plan_res{out_of_space} : res;
}

}   // namespace v16::prim
