// SPDX-License-Identifier: MIT
#include "substrate/prim/stepper.hpp"
#include "substrate/prim/edge_ownership.hpp"

namespace v16::prim {

namespace {

struct obj_facts {
    substrate::arena_vec<uint8_t>     non_null;
    substrate::arena_vec<uint8_t>     atomic_leaf;
    substrate::arena_vec<borrow_kind> bkind;

    explicit obj_facts(substrate::compile_arena& a) noexcept
        : non_null(a), atomic_leaf(a), bkind(a) {}
};

[[nodiscard]] borrow_kind join_borrow(borrow_kind a, borrow_kind b) noexcept {
    return (a == b) ? a : borrow_kind::none;
}

[[nodiscard]] uint32_t owner_root(const prim_graph& g, uint32_t id) noexcept {
    for (size_t s = 0; s < g.nodes.size() && id < g.nodes.size(); s += 1u) {
        const auto& n = g.nodes[id];
        const auto op = static_cast<prim_op>(n.op);
        if (is_passthrough_borrow_pin(n) && n.lhs < g.nodes.size()) {
            id = n.lhs;
        } else if (op == prim_op::select && n.lhs == n.rhs && n.lhs < g.nodes.size()) {
            id = n.lhs;
        } else {
            break;
        }
    }
    return id;
}

template <typename Fn>
bool for_each_term_edge(const prim_graph& g, uint32_t b, Fn&& fn) noexcept {
    const auto& bb = g.blocks[b];
    if (bb.insts.empty()) return true;
    const auto& term = g.nodes[bb.insts.data[bb.insts.size - 1u]];
    const auto top = static_cast<prim_op>(term.op);
    if (top == prim_op::region_jump) return fn(uint32_t{term.aux_id}, uint8_t{0u});
    if (top == prim_op::region_branch) {
        return fn(uint32_t{term.aux_id}, uint8_t{0u}) &&
               fn(uint32_t{term.extra_u16}, uint8_t{1u});
    }
    return true;
}

[[nodiscard]] bool compute_reachable(const prim_graph& g,
                                     substrate::arena_vec<uint8_t>& reach) noexcept {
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
    }
    return true;
}

[[nodiscard]] bool compute_obj_facts(const prim_graph& g, obj_facts& out) noexcept {
    const size_t ncount = g.nodes.size();
    if (!out.non_null.resize(ncount, 0u) || !out.atomic_leaf.resize(ncount, 0u) ||
        !out.bkind.resize(ncount, borrow_kind::none)) {
        return false;
    }
    auto set_fact = [&](size_t id, uint8_t nn, uint8_t lf, borrow_kind bk) noexcept -> bool {
        if (out.non_null[id] == nn && out.atomic_leaf[id] == lf && out.bkind[id] == bk) {
            return false;
        }
        out.non_null[id] = nn;
        out.atomic_leaf[id] = lf;
        out.bkind[id] = bk;
        return true;
    };

    for (size_t i = 0; i < ncount; i += 1u) {
        const auto& n = g.nodes[i];
        if (n.rep != val_rep::obj_ref) continue;
        const auto op = static_cast<prim_op>(n.op);
        const uint8_t lf = (n.policy & MEM_PROVEN_ATOMIC_LEAF) != 0u ? 1u : 0u;
        const auto raw_bk = node_borrow_kind(n);

        if (op == prim_op::constant) {
            const auto ck = static_cast<const_kind>(n.subop);
            if (ck == const_kind::literal) {
                const uint64_t raw = (n.lhs < g.consts.size()) ? g.consts[n.lhs].obj_ref : 0ULL;
                const uint8_t cl = (raw == 0ULL || raw_bk == borrow_kind::pinned_const) ? 1u : lf;
                (void)set_fact(i, raw != 0ULL ? 1u : 0u, cl,
                               raw == 0ULL ? borrow_kind::pinned_const : raw_bk);
            } else if (ck == const_kind::unbound) {
                (void)set_fact(i, 0u, 1u, borrow_kind::pinned_const);
            } else if (n.aux_id == 0u) {
                (void)set_fact(i, 1u, lf, raw_bk);
            }
        } else if (op == prim_op::box) {
            (void)set_fact(i, 1u, 1u, borrow_kind::none);
        } else if (op == prim_op::alloc_virt) {
            (void)set_fact(i, 1u, 0u, borrow_kind::pinned_const);
        } else if (op == prim_op::commit_virt || op == prim_op::call_direct ||
                   op == prim_op::call_frame_pure) {
            (void)set_fact(i, 1u, lf, borrow_kind::none);
        } else if (op == prim_op::load_field) {
            const auto ord = node_mem_order(n);
            const auto bk = (ord == mem_order::volatile_locked || n.rhs != UINT32_MAX)
                ? borrow_kind::locked_scope
                : borrow_kind::call_arg;
            (void)set_fact(i, lf, lf, bk);
        } else if (op == prim_op::load_indexed) {
            const auto ord = node_mem_order(n);
            const auto bk = (ord == mem_order::volatile_locked || n.extra_u16 >= 2u)
                ? borrow_kind::locked_scope
                : borrow_kind::call_arg;
            (void)set_fact(i, 1u, lf, bk);
        }
    }

    for (bool changed = true; changed;) {
        changed = false;
        for (size_t b = 0; b < g.blocks.size(); b += 1u) {
            const auto& bb = g.blocks[b];
            if (b > 0u && !bb.in_edges.empty()) {
                for (uint32_t p = 0; p < bb.params.size; p += 1u) {
                    const uint32_t pid = bb.params.data[p];
                    if (pid >= ncount || g.nodes[pid].rep != val_rep::obj_ref) continue;
                    uint8_t nn = 1u, lf = 1u;
                    borrow_kind bk = borrow_kind::none;
                    bool first = true;
                    for (const cfg_edge& e : bb.in_edges.span()) {
                        const auto& ea = g.blocks[e.pred_bb].edge_args[e.branch_arm];
                        if (p >= ea.size || ea.data[p] >= ncount) {
                            nn = lf = 0u;
                            bk = borrow_kind::none;
                            break;
                        }
                        const uint32_t aid = ea.data[p];
                        if (aid == pid) continue;
                        nn = static_cast<uint8_t>(nn & out.non_null[aid]);
                        lf = static_cast<uint8_t>(lf & out.atomic_leaf[aid]);
                        bk = first ? out.bkind[aid] : join_borrow(bk, out.bkind[aid]);
                        first = false;
                    }
                    if (node_borrow_kind(g.nodes[pid]) == borrow_kind::none &&
                        (g.nodes[pid].policy & MEM_PROVEN_ATOMIC_LEAF) != 0u) {
                        lf = 1u;
                    }
                    changed = set_fact(pid, nn, lf, bk) || changed;
                }
            }
            for (uint32_t id : bb.insts.span()) {
                const auto& n = g.nodes[id];
                if (n.rep != val_rep::obj_ref) continue;
                const auto op = static_cast<prim_op>(n.op);
                const uint8_t fl = (n.policy & MEM_PROVEN_ATOMIC_LEAF) != 0u ? 1u : 0u;
                if (op == prim_op::borrow_pin && n.lhs < ncount) {
                    const auto sub = static_cast<borrow_subop>(n.subop);
                    const uint8_t nn = (sub == borrow_subop::checked_local)
                        ? 1u
                        : (sub == borrow_subop::nullable_local ? 0u : out.non_null[n.lhs]);
                    const auto raw_bk = node_borrow_kind(n);
                    const auto bk = (raw_bk != borrow_kind::none) ? raw_bk : out.bkind[n.lhs];
                    changed = set_fact(id, nn, out.atomic_leaf[n.lhs] | fl, bk) || changed;
                } else if (op == prim_op::retain_ref && n.lhs < ncount) {
                    changed = set_fact(id, out.non_null[n.lhs], out.atomic_leaf[n.lhs] | fl,
                                       borrow_kind::none) || changed;
                } else if (op == prim_op::select && n.lhs < ncount && n.rhs < ncount) {
                    changed = set_fact(id,
                                       static_cast<uint8_t>(out.non_null[n.lhs] &
                                                            out.non_null[n.rhs]),
                                       static_cast<uint8_t>(out.atomic_leaf[n.lhs] &
                                                            out.atomic_leaf[n.rhs]),
                                       join_borrow(out.bkind[n.lhs], out.bkind[n.rhs])) || changed;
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
            return static_cast<pure_call_eff>(n.subop) == pure_call_eff::frame_effect ||
                   (n.policy & CALL_STEALS_ARG_REFS) != 0u;
        default: return false;
    }
}

[[nodiscard]] bool node_has_cutpoint(const prim_node& n, uint16_t& cp_out) noexcept {
    switch (static_cast<prim_op>(n.op)) {
        case prim_op::divmod_floor:
        case prim_op::unbox:
        case prim_op::guard_pred:
        case prim_op::guard_epoch:
        case prim_op::safepoint_poll:
        case prim_op::deopt_continue:
        case prim_op::span_acquire:
        case prim_op::call_direct: cp_out = n.aux_id; return true;
        case prim_op::unary:
        case prim_op::binary:
            return static_cast<ovf_policy>(n.policy) != ovf_policy::wrap &&
                   (cp_out = n.aux_id, true);
        case prim_op::cast:
            return static_cast<cast_kind>(n.subop) == cast_kind::narrow_checked &&
                   (cp_out = n.aux_id, true);
        case prim_op::call_frame_pure:
            return static_cast<pure_call_eff>(n.subop) != pure_call_eff::pure_total &&
                   (cp_out = n.aux_id, true);
        default: return false;
    }
}

template <typename Fn>
bool visit_node_cutpoint(const prim_graph& g, const prim_node& n, Fn&& fn) noexcept {
    uint16_t cp_id = 0u;
    if (!node_has_cutpoint(n, cp_id) || cp_id >= g.cutpoints.size()) return true;
    const auto& cp = g.cutpoints[cp_id];
    if (cp.slot_count == 0u) return true;
    auto binds = g.arena->alloc_array<slot_binding>(cp.slot_count);
    if (binds.empty() ||
        !decode_slot_map({g.slot_map_bytes.data(), g.slot_map_bytes.size()},
                         cp.slot_map_offset, cp.slot_count, binds)) {
        return false;
    }
    for (const auto& it : binds) fn(it.ssa_val_id);
    return true;
}

[[nodiscard]] uint32_t emit_retain_at(prim_graph& g,
                                      uint32_t bb_id,
                                      uint32_t pos,
                                      uint32_t val_id,
                                      borrow_kind bk,
                                      uint8_t is_leaf,
                                      prim_loc loc) noexcept {
    prim_node rn{};
    rn.op = static_cast<uint8_t>(prim_op::retain_ref);
    rn.rep = val_rep::obj_ref;
    rn.policy = is_leaf != 0u ? MEM_PROVEN_ATOMIC_LEAF : 0u;
    rn.lhs = val_id;
    auto& insts = g.blocks[bb_id].insts;
    if (pos == UINT32_MAX && bk == borrow_kind::locked_scope) {
        for (uint32_t i = 0; i < insts.size; i += 1u) {
            if (static_cast<prim_op>(g.nodes[insts.data[i]].op) == prim_op::critical_exit) {
                pos = i;
                break;
            }
        }
    }
    if (pos == UINT32_MAX) return g.insert_before_term(bb_id, rn, loc);
    const uint32_t id = g.add_node(rn, loc);
    if (id == UINT32_MAX || !insts.push(*g.arena, 0u)) return UINT32_MAX;
    for (uint32_t k = insts.size - 1u; k > pos; k -= 1u) insts.data[k] = insts.data[k - 1u];
    insts.data[pos] = id;
    return id;
}

} // namespace

bool materialize_ownership(prim_graph& opt_g,
                           bool is_free_threaded,
                           compile_metrics* metrics) noexcept {
    (void)is_free_threaded;
    if (opt_g.oom()) return false;
    auto* arena = opt_g.arena;

    substrate::arena_vec<uint8_t> reachable(*arena);
    obj_facts facts(*arena);
    if (!compute_reachable(opt_g, reachable) || !compute_obj_facts(opt_g, facts)) return false;

    uint32_t rc_survived = 0u, rc_elided = 0u;
    auto mentions_root = [&](const prim_node& n, uint32_t rt) noexcept -> bool {
        bool hit = false;
        for_each_node_use(opt_g, n, [&](uint32_t u) noexcept {
            hit = hit || (owner_root(opt_g, u) == rt);
        });
        (void)visit_node_cutpoint(opt_g, n, [&](uint32_t u) noexcept {
            hit = hit || (owner_root(opt_g, u) == rt);
        });
        return hit;
    };
    auto cp_mentions_root = [&](const prim_node& n, uint32_t rt) noexcept -> bool {
        bool hit = false;
        (void)visit_node_cutpoint(opt_g, n, [&](uint32_t u) noexcept {
            hit = hit || (owner_root(opt_g, u) == rt);
        });
        return hit;
    };

    auto promote_clobbered = [&](uint32_t b, uint32_t id, uint32_t next_idx) noexcept -> bool {
        auto& bb = opt_g.blocks[b];
        bool clobbered = false, used_after = false;
        for (uint32_t j = next_idx; j < bb.insts.size && !used_after; j += 1u) {
            const auto& later = opt_g.nodes[bb.insts.data[j]];
            if (clobbered && mentions_root(later, id)) used_after = true;
            if (node_clobbers_slot_or_cs(later)) {
                clobbered = true;
                if (cp_mentions_root(later, id)) used_after = true;
            }
        }
        for (size_t ob = 0; clobbered && !used_after && ob < opt_g.blocks.size(); ob += 1u) {
            if (reachable[ob] == 0u) continue;
            const auto& obb = opt_g.blocks[ob];
            for (const auto& ea : obb.edge_args) {
                for (uint32_t a : ea.span()) if (owner_root(opt_g, a) == id) used_after = true;
            }
            if (ob != b) {
                for (uint32_t oid : obb.insts.span()) {
                    if (mentions_root(opt_g.nodes[oid], id)) used_after = true;
                }
            }
        }
        if (!used_after) return true;

        const uint32_t ret_id = emit_retain_at(
            opt_g, b, next_idx, id, borrow_kind::none, facts.atomic_leaf[id], opt_g.locs[id]);
        if (ret_id == UINT32_MAX) return false;
        for (size_t ob = 0; ob < opt_g.blocks.size(); ob += 1u) {
            if (reachable[ob] == 0u) continue;
            auto& obb = opt_g.blocks[ob];
            for (uint32_t j = (ob == b ? next_idx + 1u : 0u); j < obb.insts.size; j += 1u) {
                remap_node_operands(opt_g, opt_g.nodes[obb.insts.data[j]],
                                    [&](uint32_t& s) noexcept { if (s == id) s = ret_id; });
            }
            for (auto& ea : obb.edge_args) {
                for (uint32_t& a : ea.span()) if (a == id) a = ret_id;
            }
        }
        rc_survived += 1u;
        return compute_obj_facts(opt_g, facts);
    };

    // Step 1: Protect borrowed mutable-slot loads and locked_scope params across clobbers / CS.
    for (uint32_t b = 0; b < static_cast<uint32_t>(opt_g.blocks.size()); b += 1u) {
        if (reachable[b] == 0u) continue;
        for (uint32_t p = 0; p < opt_g.blocks[b].params.size; p += 1u) {
            const uint32_t pid = opt_g.blocks[b].params.data[p];
            if (opt_g.nodes[pid].rep == val_rep::obj_ref &&
                facts.bkind[pid] == borrow_kind::locked_scope &&
                !promote_clobbered(b, pid, 0u)) {
                return false;
            }
        }
        for (uint32_t i = 0; i < opt_g.blocks[b].insts.size; i += 1u) {
            const uint32_t id = opt_g.blocks[b].insts.data[i];
            const auto& n = opt_g.nodes[id];
            const auto op = static_cast<prim_op>(n.op);
            if (n.rep != val_rep::obj_ref || facts.bkind[id] == borrow_kind::none ||
                facts.bkind[id] == borrow_kind::pinned_const) {
                continue;
            }
            if (op != prim_op::load_field && op != prim_op::load_indexed &&
                facts.bkind[id] != borrow_kind::locked_scope) {
                continue;
            }
            const uint32_t prev_sz = opt_g.blocks[b].insts.size;
            if (!promote_clobbered(b, id, i + 1u)) return false;
            if (opt_g.blocks[b].insts.size > prev_sz) i += 1u;
        }
    }

    // Step 2: Backward edge-demand liveness with parallel parameter substitution.
    const auto   orig_ncount = static_cast<uint32_t>(opt_g.nodes.size());
    const size_t orig_bcount = opt_g.blocks.size();
    auto blks      = arena->alloc_array<demand_block_desc>(orig_bcount);
    auto din       = arena->alloc_array<bitword_view>(orig_bcount);
    auto dout      = arena->alloc_array<bitword_view>(orig_bcount);
    auto din_root  = arena->alloc_array<bitword_view>(orig_bcount);
    auto dout_root = arena->alloc_array<bitword_view>(orig_bcount);
    auto sa        = alloc_bitwords(*arena, orig_ncount);
    auto sb        = alloc_bitwords(*arena, orig_ncount);
    if (opt_g.oom()) return false;

    for (size_t b = 0; b < orig_bcount; b += 1u) {
        const auto& bb = opt_g.blocks[b];
        din[b]       = alloc_bitwords(*arena, orig_ncount);
        dout[b]      = alloc_bitwords(*arena, orig_ncount);
        din_root[b]  = alloc_bitwords(*arena, orig_ncount);
        dout_root[b] = alloc_bitwords(*arena, orig_ncount);
        if (reachable[b] == 0u) continue;
        auto edges = arena->alloc_array<demand_edge_desc>(2);
        if (opt_g.oom()) return false;
        substrate::arena_vec<uint32_t> nuses(*arena), ruses(*arena);
        for (uint32_t pid : (b > 0u ? bb.params.span() : std::span<const uint32_t>{})) {
            if (opt_g.nodes[pid].rep == val_rep::obj_ref) {
                (void)nuses.push_back(pid);
            }
        }
        for (uint32_t id : bb.insts.span()) {
            for_each_node_use(opt_g, opt_g.nodes[id],
                              [&](uint32_t u) noexcept { (void)nuses.push_back(u); });
            (void)visit_node_cutpoint(opt_g, opt_g.nodes[id],
                                      [&](uint32_t u) noexcept { (void)ruses.push_back(u); });
        }
        size_t ecnt = 0;
        (void)for_each_term_edge(opt_g, static_cast<uint32_t>(b),
                                 [&](uint32_t sbb, uint8_t arm) noexcept {
            if (sbb == PRIM_RETURN_BB) {
                for (uint32_t a : bb.edge_args[arm].span()) {
                    (void)nuses.push_back(a);
                    dout[b].set(a);
                }
            } else if (sbb < orig_bcount && reachable[sbb] != 0u &&
                       bb.edge_args[arm].size == opt_g.blocks[sbb].params.size) {
                edges[ecnt] = {sbb, bb.edge_args[arm].span(), {}};
                ecnt += 1u;
            }
            return true;
        });
        blks[b] = {bb.params.span(), bb.insts.span(),
                   {nuses.data(), nuses.size()}, {ruses.data(), ruses.size()}, edges.first(ecnt)};
    }
    if (opt_g.oom() || !propagate_edge_demand(blks, din, sa, sb)) return false;

    for (size_t b = 0; b < orig_bcount; b += 1u) {
        if (reachable[b] == 0u) continue;
        if (!accum_demand_out_edges(blks, {din.data(), orig_bcount}, blks[b].out_edges,
                                    dout[b], sa)) {
            return false;
        }
        din[b].for_each_set_bit([&](uint32_t u) noexcept {
            const uint32_t rt = owner_root(opt_g, u);
            for (uint32_t pid : opt_g.blocks[b].params.span()) if (pid == rt) return;
            din_root[b].set(rt);
        });
        dout[b].for_each_set_bit([&](uint32_t u) noexcept {
            dout_root[b].set(owner_root(opt_g, u));
        });
    }

    auto is_true_owner = [&](uint32_t r) noexcept -> bool {
        return r < orig_ncount && opt_g.nodes[r].rep == val_rep::obj_ref &&
               facts.bkind[r] == borrow_kind::none && owner_root(opt_g, r) == r;
    };

    // Step 3: In-block reference-stealing calls and per-edge plan_edge_transfers emission.
    bitword_view alive_owned = alloc_bitwords(*arena, orig_ncount);
    if (opt_g.oom()) return false;

    for (uint32_t b = 0; b < static_cast<uint32_t>(orig_bcount); b += 1u) {
        if (reachable[b] == 0u || opt_g.blocks[b].insts.empty()) continue;
        alive_owned.clear();
        din_root[b].for_each_set_bit([&](uint32_t r) noexcept {
            if (is_true_owner(r)) alive_owned.set(r);
        });
        for (uint32_t pid : opt_g.blocks[b].params.span()) {
            if (is_true_owner(pid)) alive_owned.set(pid);
        }

        for (uint32_t idx = 0; idx < opt_g.blocks[b].insts.size; idx += 1u) {
            const uint32_t id = opt_g.blocks[b].insts.data[idx];
            const prim_node n = opt_g.nodes[id];
            const auto op = static_cast<prim_op>(n.op);
            if (op == prim_op::release_ref) {
                alive_owned.reset(owner_root(opt_g, n.lhs));
                continue;
            }
            if ((op == prim_op::call_direct || op == prim_op::call_frame_pure) &&
                (n.policy & CALL_STEALS_ARG_REFS) != 0u) {
                for (uint16_t k = 0; k < n.extra_u16; k += 1u) {
                    const uint32_t aid = opt_g.arg_pool[n.rhs + k];
                    if (aid >= orig_ncount || opt_g.nodes[aid].rep != val_rep::obj_ref) continue;
                    if (facts.bkind[aid] == borrow_kind::pinned_const) {
                        rc_elided += 1u;
                        continue;
                    }
                    const uint32_t rt = owner_root(opt_g, aid);
                    bool need_dup = !alive_owned.test(rt) || dout_root[b].test(rt) ||
                        cp_mentions_root(n, rt);
                    for (uint16_t k2 = static_cast<uint16_t>(k + 1u);
                         !need_dup && k2 < n.extra_u16; k2 += 1u) {
                        need_dup = owner_root(opt_g, opt_g.arg_pool[n.rhs + k2]) == rt;
                    }
                    for (uint32_t j = idx + 1u;
                         !need_dup && j < opt_g.blocks[b].insts.size; j += 1u) {
                        need_dup = mentions_root(opt_g.nodes[opt_g.blocks[b].insts.data[j]], rt);
                    }
                    if (!need_dup) {
                        alive_owned.reset(rt);
                        rc_elided += 1u;
                        continue;
                    }
                    const uint32_t rid = emit_retain_at(
                        opt_g, b, idx, aid, borrow_kind::none, facts.atomic_leaf[aid],
                        opt_g.locs[id]);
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
                for (const auto& s : srcs) if (s.val_id == rt) return true;
                return srcs.push_back({rt, sk, dom_live});
            };
            alive_owned.for_each_set_bit([&](uint32_t rt) noexcept {
                const bool dom = (succ_bb != PRIM_RETURN_BB && succ_bb < orig_bcount &&
                                  reachable[succ_bb] != 0u) && din_root[succ_bb].test(rt);
                (void)ensure_src(rt, edge_src_kind::owned, dom);
            });

            for (uint32_t p = 0; p < opt_g.blocks[b].edge_args[arm].size; p += 1u) {
                const uint32_t aid = opt_g.blocks[b].edge_args[arm].data[p];
                if (aid >= orig_ncount || opt_g.nodes[aid].rep != val_rep::obj_ref) continue;
                edge_dst_kind dk = edge_dst_kind::owning;
                if (succ_bb != PRIM_RETURN_BB) {
                    if (succ_bb >= orig_bcount || p >= opt_g.blocks[succ_bb].params.size) continue;
                    const uint32_t pid = opt_g.blocks[succ_bb].params.data[p];
                    dk = facts.bkind[pid] == borrow_kind::none
                        ? edge_dst_kind::owning
                        : edge_dst_kind::borrowed;
                }
                const uint32_t rt = owner_root(opt_g, aid);
                if (facts.bkind[rt] == borrow_kind::none) {
                    if (!alive_owned.test(rt)) return false;
                } else {
                    const auto sk = facts.bkind[rt] == borrow_kind::pinned_const
                        ? edge_src_kind::null_sentinel
                        : edge_src_kind::anchored_borrow;
                    if (!ensure_src(rt, sk, false)) return false;
                }
                if (!dsts.push_back({static_cast<uint16_t>(p), dk, rt})) return false;
            }
            if (opt_g.oom()) return false;
            if (srcs.empty() && dsts.empty()) return true;

            auto acts = arena->alloc_array<transfer_action>(srcs.size() + dsts.size() * 2u + 4u);
            if (acts.empty()) return false;
            const auto plan = plan_edge_transfers(
                {srcs.data(), srcs.size()}, {dsts.data(), dsts.size()}, acts);
            if (plan.status != transfer_status::ok) return false;

            rc_survived += plan.retain_count;
            if (dsts.size() >= plan.retain_count) {
                rc_elided += static_cast<uint32_t>(dsts.size()) - plan.retain_count;
            }
            if (plan.retain_count == 0u && plan.release_count == 0u) return true;

            const uint32_t emit_bb = opt_g.split_branch_edge(b, arm, succ_bb);
            if (emit_bb == UINT32_MAX) return false;
            const uint8_t emit_arm = (emit_bb == b) ? arm : 0u;

            for (uint32_t ai = 0; ai < plan.action_count; ai += 1u) {
                const transfer_action act = acts[ai];
                if (act.op == transfer_op::bind_param) {
                    edge_dst_kind dk = edge_dst_kind::borrowed;
                    for (const auto& d : dsts) if (d.param_idx == act.dst_param_idx) dk = d.kind;
                    if (dk != edge_dst_kind::owning || act.moved_owned != 0u ||
                        facts.bkind[act.src_val_id] == borrow_kind::pinned_const) {
                        continue;
                    }
                    const uint32_t aid = opt_g.blocks[emit_bb].edge_args[emit_arm]
                                             .data[act.dst_param_idx];
                    const prim_loc loc = aid < opt_g.locs.size() ? opt_g.locs[aid] : tloc;
                    const uint32_t rid = emit_retain_at(
                        opt_g, emit_bb, UINT32_MAX, aid, facts.bkind[aid], facts.atomic_leaf[aid],
                        loc);
                    if (rid == UINT32_MAX) return false;
                    opt_g.blocks[emit_bb].edge_args[emit_arm].data[act.dst_param_idx] = rid;
                } else if (act.op == transfer_op::release_ref) {
                    prim_node rel{};
                    rel.op = static_cast<uint8_t>(prim_op::release_ref);
                    rel.rep = val_rep::void_;
                    rel.policy =
                        facts.atomic_leaf[act.src_val_id] != 0u ? MEM_PROVEN_ATOMIC_LEAF : 0u;
                    rel.lhs = act.src_val_id;
                    if (opt_g.insert_before_term(emit_bb, rel, tloc) == UINT32_MAX) return false;
                }
            }
            return true;
        };

        if (top == prim_op::region_jump && !apply_edge_plan(succ0, 0u)) return false;
        if (top == prim_op::region_branch &&
            (!apply_edge_plan(succ0, 0u) || !apply_edge_plan(succ1, 1u))) {
            return false;
        }
    }

    if (metrics != nullptr) {
        metrics->rc_ops_survived = static_cast<uint16_t>(
            rc_survived > UINT16_MAX ? UINT16_MAX : rc_survived);
        metrics->rc_ops_elided = static_cast<uint16_t>(
            rc_elided > UINT16_MAX ? UINT16_MAX : rc_elided);
    }
    return !opt_g.oom();
}

verify_report verify_graph(const prim_graph& opt_g,
                           const prim_graph* resume_g,
                           bool is_free_threaded) noexcept {
    if (opt_g.oom() || opt_g.blocks.empty()) return {verify_err::oom_or_corrupt_id, 0u, UINT32_MAX};
    auto* arena = opt_g.arena;
    const size_t ncount = opt_g.nodes.size(), bcount = opt_g.blocks.size();
    const prim_graph* src_g = (resume_g != nullptr) ? resume_g : &opt_g;

    for (uint32_t b = 0; b < static_cast<uint32_t>(bcount); b += 1u) {
        const auto& bb = opt_g.blocks[b];
        if (bb.insts.empty()) {
            if (b == 0u || !bb.in_edges.empty()) {
                return {verify_err::unterminated_block, b, UINT32_MAX};
            }
            continue;
        }
        const uint32_t last_id = bb.insts.data[bb.insts.size - 1u];
        if (last_id >= ncount || !is_terminator_op(static_cast<prim_op>(opt_g.nodes[last_id].op))) {
            return {verify_err::unterminated_block, b, last_id};
        }
        for (uint32_t ii = 0; ii + 1u < bb.insts.size; ii += 1u) {
            const uint32_t id = bb.insts.data[ii];
            if (id >= ncount) return {verify_err::oom_or_corrupt_id, b, id};
            if (is_terminator_op(static_cast<prim_op>(opt_g.nodes[id].op))) {
                return {verify_err::unterminated_block, b, id};
            }
        }
        const bool edges_ok = for_each_term_edge(opt_g, b, [&](uint32_t succ_bb,
                                                               uint8_t arm) noexcept {
            if (succ_bb == PRIM_RETURN_BB) {
                for (uint32_t a : bb.edge_args[arm].span()) if (a >= ncount) return false;
                return true;
            }
            if (succ_bb >= bcount) return false;
            const auto& sbb = opt_g.blocks[succ_bb];
            if (bb.edge_args[arm].size != sbb.params.size) return false;
            for (uint32_t p = 0; p < sbb.params.size; p += 1u) {
                const uint32_t aid = bb.edge_args[arm].data[p], pid = sbb.params.data[p];
                if (aid >= ncount || pid >= ncount || opt_g.nodes[aid].rep != opt_g.nodes[pid].rep)
                    return false;
            }
            return true;
        });
        if (!edges_ok) return {verify_err::edge_arity_or_rep_mismatch, b, last_id};
    }

    obj_facts facts(*arena);
    if (!compute_obj_facts(opt_g, facts)) return {verify_err::oom_or_corrupt_id, 0u, UINT32_MAX};

    substrate::arena_vec<uint8_t>  visited(*arena), in_eff(*arena);
    substrate::arena_vec<uint32_t> in_cs(*arena), in_span(*arena), in_pc(*arena), in_ev(*arena);
    substrate::arena_vec<uint8_t>  tok_cs_slot(*arena), tok_span_slot(*arena);
    const auto ncount_u32 = static_cast<uint32_t>(ncount);
    auto in_locked = arena->alloc_array<bitword_view>(bcount);
    bitword_view locked_valid = alloc_bitwords(*arena, ncount_u32);
    for (size_t b = 0; b < bcount; b += 1u) in_locked[b] = alloc_bitwords(*arena, ncount_u32);

    if (opt_g.oom() || !visited.resize(bcount, 0u) || !in_cs.resize(bcount, 0u) ||
        !in_span.resize(bcount, 0u) || !in_eff.resize(bcount, 0u) ||
        !in_pc.resize(bcount, 0u) || !in_ev.resize(bcount, 0u) ||
        !tok_cs_slot.resize(ncount, UINT8_MAX) || !tok_span_slot.resize(ncount, UINT8_MAX)) {
        return {verify_err::oom_or_corrupt_id, 0u, UINT32_MAX};
    }

    visited[0u] = 1u;
    for (bool changed = true; changed;) {
        changed = false;
        for (uint32_t b = 0; b < static_cast<uint32_t>(bcount); b += 1u) {
            if (visited[b] == 0u || opt_g.blocks[b].insts.empty()) continue;
            const auto& bb = opt_g.blocks[b];
            uint32_t cs_mask = in_cs[b], span_mask = in_span[b];
            bool has_eff = in_eff[b] != 0u;
            uint32_t min_pc = in_pc[b], min_ev = in_ev[b];

            locked_valid.copy_from(in_locked[b]);
            if (cs_mask == 0u) locked_valid.clear();
            for (uint32_t pid : (cs_mask != 0u ? bb.params.span() : std::span<const uint32_t>{})) {
                if (facts.bkind[pid] == borrow_kind::locked_scope) locked_valid.set(pid);
            }

            uint32_t ev_cur = bb.ev_begin;
            for (uint32_t id : bb.insts.span()) {
                while (ev_cur < bb.ev_end && ev_cur < opt_g.local_events.size() &&
                       opt_g.local_events[ev_cur].at_prim_pc == id) {
                    const auto& ev = opt_g.local_events[ev_cur];
                    if (ev.op == local_op::store || ev.op == local_op::del ||
                        ev.op == local_op::load_and_clear) {
                        has_eff = true;
                        if (ev_cur + 1u > min_ev) min_ev = ev_cur + 1u;
                    }
                    ev_cur += 1u;
                }

                const auto& n = opt_g.nodes[id];
                const auto op = static_cast<prim_op>(n.op);
                bool bad_locked = false;
                for_each_node_use(opt_g, n, [&](uint32_t u) noexcept {
                    if (u < ncount && facts.bkind[u] == borrow_kind::locked_scope &&
                        opt_g.nodes[u].rep == val_rep::obj_ref && !locked_valid.test(u)) {
                        bad_locked = true;
                    }
                });
                if (bad_locked) return {verify_err::cs_unbalanced_or_escaped, b, id};

                if (op == prim_op::select && n.rep == val_rep::obj_ref &&
                    facts.bkind[id] == borrow_kind::none &&
                    owner_root(opt_g, n.lhs) != owner_root(opt_g, n.rhs)) {
                    return {verify_err::missing_owner_or_anchor, b, id};
                }

                if (op == prim_op::unbox || op == prim_op::load_field ||
                    op == prim_op::store_field || op == prim_op::load_indexed ||
                    op == prim_op::store_indexed || op == prim_op::span_acquire ||
                    op == prim_op::guard_epoch) {
                    if (n.lhs >= ncount) return {verify_err::oom_or_corrupt_id, b, id};
                    if (opt_g.nodes[n.lhs].rep == val_rep::obj_ref && facts.non_null[n.lhs] == 0u) {
                        return {verify_err::unproved_null_deref, b, id};
                    }
                }
                if (op == prim_op::guard_epoch &&
                    (n.subop > static_cast<uint8_t>(epoch_rhs_kind::ssa_u64) ||
                     (guard_epoch_has_ssa_rhs(n) &&
                      (n.rhs >= ncount || opt_g.nodes[n.rhs].rep != val_rep::u64)))) {
                    return {verify_err::edge_arity_or_rep_mismatch, b, id};
                }

                if (is_free_threaded &&
                    (op == prim_op::load_field || op == prim_op::store_field ||
                     op == prim_op::load_indexed || op == prim_op::store_indexed) &&
                    node_mem_order(n) == mem_order::volatile_locked) {
                    uint32_t tok = UINT32_MAX;
                    if (op == prim_op::load_field) tok = n.rhs;
                    else if ((op == prim_op::store_field || op == prim_op::load_indexed) &&
                             n.extra_u16 >= 2u) {
                        tok = opt_g.node_args(n.rhs, n.extra_u16)[1];
                    } else if (op == prim_op::store_indexed && n.extra_u16 >= 3u) {
                        tok = opt_g.node_args(n.rhs, n.extra_u16)[2];
                    }
                    if (tok >= ncount || tok_cs_slot[tok] >= 16u ||
                        (cs_mask & (1u << tok_cs_slot[tok])) == 0u) {
                        return {verify_err::cs_unbalanced_or_escaped, b, id};
                    }
                }

                uint16_t cp_id = 0u;
                if (node_has_cutpoint(n, cp_id) && cp_id < opt_g.cutpoints.size()) {
                    const auto& cp = opt_g.cutpoints[cp_id];
                    if (cp.active_cs_mask != cs_mask) {
                        return {verify_err::cs_unbalanced_or_escaped, b, id};
                    }
                    if (cp.active_span_mask != span_mask) {
                        return {verify_err::span_mask_inconsistent, b, id};
                    }
                    if (has_eff && (cp.resume_prim_pc < min_pc ||
                                    (cp.resume_prim_pc == min_pc && cp.resume_ev_idx < min_ev))) {
                        return {verify_err::exit_coords_non_monotone, b, id};
                    }
                    if (cp.resume_ev_idx > 0u && cp.resume_ev_idx <= src_g->local_events.size() &&
                        (src_g->local_events[cp.resume_ev_idx - 1u].flags &
                         LOCAL_EV_DEFER_RELEASE) != 0u) {
                        return {verify_err::exit_coords_non_monotone, b, id};
                    }
                    if (!visit_node_cutpoint(opt_g, n, [](uint32_t) noexcept {})) {
                        return {verify_err::oom_or_corrupt_id, b, id};
                    }
                }

                if (has_eff) {
                    if (op == prim_op::release_ref) {
                        const bool ok_leaf = (n.policy & MEM_PROVEN_ATOMIC_LEAF) != 0u ||
                            (n.lhs < ncount && facts.atomic_leaf[n.lhs] != 0u);
                        if (!ok_leaf) return {verify_err::post_effect_may_run_py, b, id};
                    } else if (op == prim_op::store_field) {
                        const uint32_t vid = n.extra_u16 == 0u
                            ? n.rhs
                            : opt_g.node_args(n.rhs, n.extra_u16)[0];
                        if (vid < ncount && opt_g.nodes[vid].rep == val_rep::obj_ref &&
                            (n.policy & MEM_PROVEN_ATOMIC_LEAF) == 0u) {
                            return {verify_err::post_effect_may_run_py, b, id};
                        }
                    } else if (op == prim_op::store_indexed) {
                        const auto sargs = opt_g.node_args(n.rhs, n.extra_u16);
                        if (sargs.size() >= 2u && sargs[1] < ncount &&
                            opt_g.nodes[sargs[1]].rep == val_rep::obj_ref &&
                            (n.policy & MEM_PROVEN_ATOMIC_LEAF) == 0u) {
                            return {verify_err::post_effect_may_run_py, b, id};
                        }
                    }
                }

                if (op == prim_op::critical_enter) {
                    if (n.aux_id >= 16u || (cs_mask & (1u << n.aux_id)) != 0u) {
                        return {verify_err::cs_unbalanced_or_escaped, b, id};
                    }
                    locked_valid.clear();
                    cs_mask |= (1u << n.aux_id);
                    tok_cs_slot[id] = static_cast<uint8_t>(n.aux_id);
                } else if (op == prim_op::critical_exit) {
                    if (n.lhs >= ncount || tok_cs_slot[n.lhs] >= 16u ||
                        (cs_mask & (1u << tok_cs_slot[n.lhs])) == 0u) {
                        return {verify_err::cs_unbalanced_or_escaped, b, id};
                    }
                    cs_mask &= ~(1u << tok_cs_slot[n.lhs]);
                    locked_valid.clear();
                } else if (op == prim_op::call_direct || op == prim_op::safepoint_poll ||
                           (op == prim_op::call_frame_pure &&
                            static_cast<pure_call_eff>(n.subop) == pure_call_eff::frame_effect)) {
                    locked_valid.clear();
                } else if (op == prim_op::span_acquire) {
                    if (n.subop >= V16_MAX_STREAMS || (span_mask & (1u << n.subop)) != 0u) {
                        return {verify_err::span_mask_inconsistent, b, id};
                    }
                    span_mask |= (1u << n.subop);
                    tok_span_slot[id] = n.subop;
                } else if (op == prim_op::span_release) {
                    if (n.lhs >= ncount || tok_span_slot[n.lhs] >= V16_MAX_STREAMS ||
                        (span_mask & (1u << tok_span_slot[n.lhs])) == 0u) {
                        return {verify_err::span_mask_inconsistent, b, id};
                    }
                    span_mask &= ~(1u << tok_span_slot[n.lhs]);
                }

                if (n.rep == val_rep::obj_ref && facts.bkind[id] == borrow_kind::locked_scope &&
                    cs_mask != 0u) {
                    locked_valid.set(id);
                }
                if (node_causes_side_effect(n)) {
                    has_eff = true;
                    if (resume_g == nullptr && id + 1u > min_pc) min_pc = id + 1u;
                }
            }

            const uint32_t term_id = bb.insts.data[bb.insts.size - 1u];
            verify_err edge_err = verify_err::ok;
            (void)for_each_term_edge(opt_g, b, [&](uint32_t succ_bb, uint8_t arm) noexcept {
                const auto args = bb.edge_args[arm].span();
                if (succ_bb == PRIM_RETURN_BB) {
                    if (cs_mask != 0u) edge_err = verify_err::cs_unbalanced_or_escaped;
                    else if (span_mask != 0u) edge_err = verify_err::span_mask_inconsistent;
                    for (size_t i = 0; edge_err == verify_err::ok && i < args.size(); i += 1u) {
                        const uint32_t rv = args[i];
                        if (opt_g.nodes[rv].rep != val_rep::obj_ref) continue;
                        if (facts.bkind[rv] != borrow_kind::none &&
                            facts.bkind[rv] != borrow_kind::pinned_const) {
                            edge_err = verify_err::missing_owner_or_anchor;
                        } else if (facts.bkind[rv] == borrow_kind::none) {
                            const uint32_t rt = owner_root(opt_g, rv);
                            for (size_t j = i + 1u; j < args.size(); j += 1u) {
                                if (owner_root(opt_g, args[j]) == rt) {
                                    edge_err = verify_err::missing_owner_or_anchor;
                                }
                            }
                        }
                    }
                    return edge_err == verify_err::ok;
                }

                const auto& sbb = opt_g.blocks[succ_bb];
                for (uint32_t p = 0; p < sbb.params.size; p += 1u) {
                    const uint32_t pid = sbb.params.data[p], aid = args[p];
                    if (opt_g.nodes[pid].rep != val_rep::obj_ref) continue;
                    if (facts.bkind[pid] == borrow_kind::locked_scope &&
                        (cs_mask == 0u || !locked_valid.test(aid))) {
                        edge_err = verify_err::cs_unbalanced_or_escaped;
                        return false;
                    }
                    if (facts.bkind[pid] == borrow_kind::none) {
                        if (facts.bkind[aid] != borrow_kind::none &&
                            facts.bkind[aid] != borrow_kind::pinned_const) {
                            edge_err = verify_err::missing_owner_or_anchor;
                            return false;
                        }
                        if (facts.bkind[aid] == borrow_kind::none) {
                            const uint32_t rt = owner_root(opt_g, aid);
                            for (uint32_t q = p + 1u; q < sbb.params.size; q += 1u) {
                                if (facts.bkind[sbb.params.data[q]] == borrow_kind::none &&
                                    owner_root(opt_g, args[q]) == rt) {
                                    edge_err = verify_err::missing_owner_or_anchor;
                                    return false;
                                }
                            }
                        }
                    }
                }

                if (visited[succ_bb] == 0u) {
                    visited[succ_bb] = 1u;
                    in_cs[succ_bb] = cs_mask;
                    in_span[succ_bb] = span_mask;
                    in_eff[succ_bb] = has_eff ? 1u : 0u;
                    in_pc[succ_bb] = min_pc;
                    in_ev[succ_bb] = min_ev;
                    in_locked[succ_bb].copy_from(locked_valid);
                    changed = true;
                } else {
                    if (in_cs[succ_bb] != cs_mask) {
                        edge_err = verify_err::cs_unbalanced_or_escaped;
                        return false;
                    }
                    if (in_span[succ_bb] != span_mask) {
                        edge_err = verify_err::span_mask_inconsistent;
                        return false;
                    }
                    if (in_locked[succ_bb].and_with(locked_valid)) changed = true;
                    const uint8_t neff =
                        static_cast<uint8_t>(in_eff[succ_bb] | (has_eff ? 1u : 0u));
                    const uint32_t npc = min_pc > in_pc[succ_bb] ? min_pc : in_pc[succ_bb];
                    const uint32_t nev = min_ev > in_ev[succ_bb] ? min_ev : in_ev[succ_bb];
                    if (neff != in_eff[succ_bb] || npc != in_pc[succ_bb] || nev != in_ev[succ_bb]) {
                        in_eff[succ_bb] = neff;
                        in_pc[succ_bb] = npc;
                        in_ev[succ_bb] = nev;
                        changed = true;
                    }
                }
                return true;
            });
            if (edge_err != verify_err::ok) return {edge_err, b, term_id};
        }
    }
    return {};
}

} // namespace v16::prim
