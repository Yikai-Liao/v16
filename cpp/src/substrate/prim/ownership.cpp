// SPDX-License-Identifier: MIT
#include "substrate/prim/stepper.hpp"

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

[[nodiscard]] bool compute_obj_facts(const prim_graph& g, obj_facts& out) noexcept {
    const size_t ncount = g.nodes.size();
    if (!out.non_null.resize(ncount, 0u) ||
        !out.atomic_leaf.resize(ncount, 0u) ||
        !out.bkind.resize(ncount, borrow_kind::none)) {
        return false;
    }

    for (size_t i = 0; i < ncount; i += 1u) {
        const auto& n = g.nodes[i];
        if (n.rep != val_rep::obj_ref) continue;
        const auto op = static_cast<prim_op>(n.op);
        const bool leaf_flag = (n.policy & MEM_PROVEN_ATOMIC_LEAF) != 0u;
        const auto raw_bk = static_cast<borrow_kind>(n.policy & 0x3u);

        switch (op) {
            case prim_op::constant:
                if (static_cast<const_kind>(n.subop) == const_kind::literal) {
                    const uint64_t raw = (n.lhs < g.consts.size()) ? g.consts[n.lhs].obj_ref : 0ULL;
                    out.non_null[i] = (raw != 0ULL) ? 1u : 0u;
                    out.atomic_leaf[i] =
                        (raw == 0ULL || raw_bk == borrow_kind::pinned_const || leaf_flag) ? 1u : 0u;
                    out.bkind[i] = (raw == 0ULL) ? borrow_kind::pinned_const : raw_bk;
                } else if (n.aux_id == 0u) {
                    out.non_null[i] = 1u;
                    out.atomic_leaf[i] = leaf_flag ? 1u : 0u;
                    out.bkind[i] = raw_bk;
                }
                break;
            case prim_op::box:
                out.non_null[i] = 1u;
                out.atomic_leaf[i] = 1u;
                out.bkind[i] = borrow_kind::none;
                break;
            case prim_op::alloc_virt:
                out.non_null[i] = 1u;
                out.atomic_leaf[i] = 0u;
                out.bkind[i] = borrow_kind::pinned_const;
                break;
            case prim_op::commit_virt:
            case prim_op::call_direct:
            case prim_op::call_frame_pure:
                out.non_null[i] = 1u;
                out.atomic_leaf[i] = leaf_flag ? 1u : 0u;
                out.bkind[i] = borrow_kind::none;
                break;
            case prim_op::retain_ref:
                out.non_null[i] = (n.lhs < ncount) ? out.non_null[n.lhs] : 0u;
                out.atomic_leaf[i] =
                    ((n.lhs < ncount && out.atomic_leaf[n.lhs] != 0u) || leaf_flag) ? 1u : 0u;
                out.bkind[i] = borrow_kind::none;
                break;
            case prim_op::borrow_pin: {
                const auto sub = static_cast<borrow_subop>(n.subop);
                if (sub == borrow_subop::checked_local) out.non_null[i] = 1u;
                else if (sub == borrow_subop::nullable_local) out.non_null[i] = 0u;
                else out.non_null[i] = (n.lhs < ncount) ? out.non_null[n.lhs] : 0u;
                out.atomic_leaf[i] =
                    ((n.lhs < ncount && out.atomic_leaf[n.lhs] != 0u) || leaf_flag) ? 1u : 0u;
                out.bkind[i] = (raw_bk != borrow_kind::none)
                    ? raw_bk
                    : ((n.lhs < ncount) ? out.bkind[n.lhs] : borrow_kind::none);
                break;
            }
            case prim_op::load_field: {
                const auto ord = static_cast<mem_order>(n.policy & 0x3u);
                out.non_null[i] = leaf_flag ? 1u : 0u;
                out.atomic_leaf[i] = leaf_flag ? 1u : 0u;
                out.bkind[i] = (ord == mem_order::volatile_locked || n.rhs != UINT32_MAX)
                    ? borrow_kind::locked_scope
                    : borrow_kind::call_arg;
                break;
            }
            case prim_op::load_indexed: {
                const auto ord = static_cast<mem_order>(n.policy & 0x3u);
                out.non_null[i] = 1u;
                out.atomic_leaf[i] = leaf_flag ? 1u : 0u;
                out.bkind[i] = (ord == mem_order::volatile_locked || n.extra_u16 >= 2u)
                    ? borrow_kind::locked_scope
                    : borrow_kind::call_arg;
                break;
            }
            default:
                break;
        }
    }

    bool changed = true;
    while (changed) {
        changed = false;
        for (size_t b = 0; b < g.blocks.size(); b += 1u) {
            const auto& bb = g.blocks[b];
            if (b > 0u && !bb.in_edges.empty()) {
                for (uint32_t p = 0; p < bb.params.size; p += 1u) {
                    const uint32_t pid = bb.params.data[p];
                    if (pid >= ncount || g.nodes[pid].rep != val_rep::obj_ref) continue;
                    uint8_t nn = 1u;
                    uint8_t lf = 1u;
                    borrow_kind bk = borrow_kind::none;
                    bool first = true;
                    for (const cfg_edge& e : bb.in_edges.span()) {
                        const auto& ea = g.blocks[e.pred_bb].edge_args[e.branch_arm];
                        if (p >= ea.size || ea.data[p] >= ncount) {
                            nn = 0u;
                            lf = 0u;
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
                    if ((g.nodes[pid].policy & 0x3u) == 0u &&
                        g.nodes[pid].policy != 0u &&
                        (g.nodes[pid].policy & MEM_PROVEN_ATOMIC_LEAF) != 0u) {
                        lf = 1u;
                    }
                    if (out.non_null[pid] != nn || out.atomic_leaf[pid] != lf ||
                        out.bkind[pid] != bk) {
                        out.non_null[pid] = nn;
                        out.atomic_leaf[pid] = lf;
                        out.bkind[pid] = bk;
                        changed = true;
                    }
                }
            }
            for (uint32_t id : bb.insts.span()) {
                const auto& n = g.nodes[id];
                if (n.rep != val_rep::obj_ref) continue;
                const auto op = static_cast<prim_op>(n.op);
                if (op == prim_op::borrow_pin && n.lhs < ncount) {
                    const auto sub = static_cast<borrow_subop>(n.subop);
                    const uint8_t nn = (sub == borrow_subop::checked_local)
                        ? 1u
                        : (sub == borrow_subop::nullable_local ? 0u : out.non_null[n.lhs]);
                    const uint8_t lf = (out.atomic_leaf[n.lhs] != 0u ||
                                        (n.policy & MEM_PROVEN_ATOMIC_LEAF) != 0u)
                        ? 1u
                        : 0u;
                    const auto raw_bk = static_cast<borrow_kind>(n.policy & 0x3u);
                    const borrow_kind bk =
                        (raw_bk != borrow_kind::none) ? raw_bk : out.bkind[n.lhs];
                    if (out.non_null[id] != nn || out.atomic_leaf[id] != lf ||
                        out.bkind[id] != bk) {
                        out.non_null[id] = nn;
                        out.atomic_leaf[id] = lf;
                        out.bkind[id] = bk;
                        changed = true;
                    }
                } else if (op == prim_op::retain_ref && n.lhs < ncount) {
                    const uint8_t nn = out.non_null[n.lhs];
                    const uint8_t lf = (out.atomic_leaf[n.lhs] != 0u ||
                                        (n.policy & MEM_PROVEN_ATOMIC_LEAF) != 0u)
                        ? 1u
                        : 0u;
                    if (out.non_null[id] != nn || out.atomic_leaf[id] != lf) {
                        out.non_null[id] = nn;
                        out.atomic_leaf[id] = lf;
                        changed = true;
                    }
                } else if (op == prim_op::select && n.lhs < ncount && n.rhs < ncount) {
                    const uint8_t nn =
                        static_cast<uint8_t>(out.non_null[n.lhs] & out.non_null[n.rhs]);
                    const uint8_t lf =
                        static_cast<uint8_t>(out.atomic_leaf[n.lhs] & out.atomic_leaf[n.rhs]);
                    const borrow_kind bk = join_borrow(out.bkind[n.lhs], out.bkind[n.rhs]);
                    if (out.non_null[id] != nn || out.atomic_leaf[id] != lf ||
                        out.bkind[id] != bk) {
                        out.non_null[id] = nn;
                        out.atomic_leaf[id] = lf;
                        out.bkind[id] = bk;
                        changed = true;
                    }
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
        case prim_op::safepoint_poll:
            return true;
        case prim_op::call_frame_pure:
            return static_cast<pure_call_eff>(n.subop) == pure_call_eff::frame_effect;
        default:
            return false;
    }
}

[[nodiscard]] bool node_causes_side_effect(const prim_node& n) noexcept {
    const auto op = static_cast<prim_op>(n.op);
    switch (op) {
        case prim_op::store_field:
        case prim_op::store_indexed:
        case prim_op::commit_virt:
        case prim_op::call_direct:
        case prim_op::span_acquire:
        case prim_op::stream_kernel:
            return true;
        case prim_op::call_frame_pure:
            return static_cast<pure_call_eff>(n.subop) == pure_call_eff::frame_effect ||
                   (n.policy & CALL_STEALS_ARG_REFS) != 0u;
        default:
            return false;
    }
}

[[nodiscard]] bool node_has_cutpoint(const prim_node& n, uint16_t& cp_out) noexcept {
    const auto op = static_cast<prim_op>(n.op);
    switch (op) {
        case prim_op::divmod_floor:
        case prim_op::unbox:
        case prim_op::guard_pred:
        case prim_op::guard_epoch:
        case prim_op::safepoint_poll:
        case prim_op::deopt_continue:
        case prim_op::span_acquire:
            cp_out = n.aux_id;
            return true;
        case prim_op::unary:
        case prim_op::binary:
            if (static_cast<ovf_policy>(n.policy) != ovf_policy::wrap) {
                cp_out = n.aux_id;
                return true;
            }
            return false;
        case prim_op::cast:
            if (static_cast<cast_kind>(n.subop) == cast_kind::narrow_checked) {
                cp_out = n.aux_id;
                return true;
            }
            return false;
        case prim_op::call_direct:
            cp_out = n.aux_id;
            return true;
        case prim_op::call_frame_pure:
            if (static_cast<pure_call_eff>(n.subop) != pure_call_eff::pure_total) {
                cp_out = n.aux_id;
                return true;
            }
            return false;
        default:
            return false;
    }
}

} // namespace

namespace {

[[nodiscard]] uint32_t emit_retain_protected(prim_graph& g,
                                             uint32_t bb_id,
                                             uint32_t val_id,
                                             borrow_kind bk,
                                             uint8_t is_leaf) noexcept {
    prim_node rn{};
    rn.op = static_cast<uint8_t>(prim_op::retain_ref);
    rn.rep = val_rep::obj_ref;
    rn.policy = is_leaf != 0u ? MEM_PROVEN_ATOMIC_LEAF : 0u;
    rn.lhs = val_id;
    const prim_loc loc = val_id < g.locs.size() ? g.locs[val_id] : prim_loc{0u, V16_NO_LINE};

    if (bk == borrow_kind::locked_scope && bb_id < g.blocks.size()) {
        auto& insts = g.blocks[bb_id].insts;
        for (uint32_t i = 0; i < insts.size; i += 1u) {
            if (static_cast<prim_op>(g.nodes[insts.data[i]].op) == prim_op::critical_exit) {
                const uint32_t id = g.add_node(rn, loc);
                if (id == UINT32_MAX) return UINT32_MAX;
                if (!insts.push(*g.arena, 0u)) return UINT32_MAX;
                uint32_t k = insts.size - 1u;
                while (k > i) {
                    insts.data[k] = insts.data[k - 1u];
                    k -= 1u;
                }
                insts.data[i] = id;
                return id;
            }
        }
    }
    return g.insert_before_term(bb_id, rn, loc);
}

void replace_val_in_inst(prim_graph& g,
                         prim_node& n,
                         uint32_t target_id,
                         uint32_t new_id) noexcept {
    auto swap_if = [&](uint32_t& slot) noexcept {
        if (slot == target_id) slot = new_id;
    };
    switch (static_cast<prim_op>(n.op)) {
        case prim_op::unary:
        case prim_op::cast:
        case prim_op::unbox:
        case prim_op::box:
        case prim_op::guard_pred:
        case prim_op::guard_epoch:
        case prim_op::retain_ref:
        case prim_op::release_ref:
        case prim_op::critical_exit:
        case prim_op::region_branch:
        case prim_op::span_acquire:
        case prim_op::span_release:
            swap_if(n.lhs);
            break;
        case prim_op::binary:
        case prim_op::divmod_floor:
        case prim_op::compare:
        case prim_op::load_field:
        case prim_op::borrow_pin:
        case prim_op::critical_enter:
            swap_if(n.lhs);
            swap_if(n.rhs);
            break;
        case prim_op::select: {
            uint32_t c = unpack_node_aux_u32(n);
            swap_if(c);
            pack_node_aux_u32(n, c);
            swap_if(n.lhs);
            swap_if(n.rhs);
            break;
        }
        case prim_op::store_field:
        case prim_op::load_indexed:
            swap_if(n.lhs);
            if (n.extra_u16 == 0u) {
                swap_if(n.rhs);
            } else {
                for (uint16_t k = 0; k < n.extra_u16; k += 1u) {
                    swap_if(g.arg_pool[n.rhs + k]);
                }
            }
            break;
        case prim_op::store_indexed:
        case prim_op::commit_virt:
            swap_if(n.lhs);
            for (uint16_t k = 0; k < n.extra_u16; k += 1u) {
                swap_if(g.arg_pool[n.rhs + k]);
            }
            break;
        case prim_op::alloc_virt:
            for (uint16_t k = 0; k < n.extra_u16; k += 1u) {
                swap_if(g.arg_pool[n.lhs + k]);
            }
            break;
        case prim_op::call_direct:
        case prim_op::call_frame_pure:
            for (uint16_t k = 0; k < n.extra_u16; k += 1u) {
                swap_if(g.arg_pool[n.rhs + k]);
            }
            break;
        default:
            break;
    }
}

[[nodiscard]] bool inst_mentions_val(const prim_graph& g,
                                     const prim_node& n,
                                     uint32_t target_id) noexcept {
    switch (static_cast<prim_op>(n.op)) {
        case prim_op::unary:
        case prim_op::cast:
        case prim_op::unbox:
        case prim_op::box:
        case prim_op::guard_pred:
        case prim_op::guard_epoch:
        case prim_op::retain_ref:
        case prim_op::release_ref:
        case prim_op::critical_exit:
        case prim_op::region_branch:
        case prim_op::span_acquire:
        case prim_op::span_release:
            return n.lhs == target_id;
        case prim_op::binary:
        case prim_op::divmod_floor:
        case prim_op::compare:
        case prim_op::load_field:
        case prim_op::borrow_pin:
        case prim_op::critical_enter:
            return n.lhs == target_id || n.rhs == target_id;
        case prim_op::select:
            return unpack_node_aux_u32(n) == target_id ||
                   n.lhs == target_id || n.rhs == target_id;
        case prim_op::store_field:
        case prim_op::load_indexed:
            if (n.lhs == target_id) return true;
            if (n.extra_u16 == 0u) return n.rhs == target_id;
            for (uint32_t a : g.node_args(n.rhs, n.extra_u16)) {
                if (a == target_id) return true;
            }
            return false;
        case prim_op::store_indexed:
        case prim_op::commit_virt:
            if (n.lhs == target_id) return true;
            for (uint32_t a : g.node_args(n.rhs, n.extra_u16)) {
                if (a == target_id) return true;
            }
            return false;
        case prim_op::alloc_virt:
            for (uint32_t a : g.node_args(n.lhs, n.extra_u16)) {
                if (a == target_id) return true;
            }
            return false;
        case prim_op::call_direct:
        case prim_op::call_frame_pure:
            for (uint32_t a : g.node_args(n.rhs, n.extra_u16)) {
                if (a == target_id) return true;
            }
            return false;
        default:
            return false;
    }
}

} // namespace

bool materialize_ownership(prim_graph& opt_g,
                           bool is_free_threaded,
                           compile_metrics* metrics) noexcept {
    (void)is_free_threaded;
    if (opt_g.oom()) return false;
    auto* arena = opt_g.arena;

    obj_facts facts(*arena);
    if (!compute_obj_facts(opt_g, facts)) return false;

    uint32_t rc_survived = 0u;
    uint32_t rc_elided = 0u;

    // Step 1: Protect borrowed mutable-slot loads across aliasing writes or CS exits in-block.
    for (uint32_t b = 0; b < static_cast<uint32_t>(opt_g.blocks.size()); b += 1u) {
        auto& bb = opt_g.blocks[b];
        for (uint32_t i = 0; i < bb.insts.size; i += 1u) {
            const uint32_t id = bb.insts.data[i];
            const auto& n = opt_g.nodes[id];
            const auto op = static_cast<prim_op>(n.op);
            if (n.rep != val_rep::obj_ref) continue;
            if (op != prim_op::load_field && op != prim_op::load_indexed &&
                facts.bkind[id] != borrow_kind::locked_scope) {
                continue;
            }
            if (facts.bkind[id] == borrow_kind::none ||
                facts.bkind[id] == borrow_kind::pinned_const) {
                continue;
            }
            bool clobbered = false;
            bool used_after_clobber = false;
            for (uint32_t j = i + 1u; j < bb.insts.size; j += 1u) {
                const auto& later = opt_g.nodes[bb.insts.data[j]];
                if (clobbered && inst_mentions_val(opt_g, later, id)) {
                    used_after_clobber = true;
                    break;
                }
                if (node_clobbers_slot_or_cs(later)) {
                    clobbered = true;
                }
            }
            if (!used_after_clobber && clobbered) {
                for (uint8_t arm = 0; arm < 2u; arm += 1u) {
                    for (uint32_t a : bb.edge_args[arm].span()) {
                        if (a == id) used_after_clobber = true;
                    }
                }
            }
            if (!used_after_clobber) continue;

            prim_node rn{};
            rn.op = static_cast<uint8_t>(prim_op::retain_ref);
            rn.rep = val_rep::obj_ref;
            rn.policy = facts.atomic_leaf[id] != 0u ? MEM_PROVEN_ATOMIC_LEAF : 0u;
            rn.lhs = id;
            const uint32_t ret_id = opt_g.add_node(rn, opt_g.locs[id]);
            if (ret_id == UINT32_MAX || !bb.insts.push(*arena, 0u)) return false;
            uint32_t k = bb.insts.size - 1u;
            while (k > i + 1u) {
                bb.insts.data[k] = bb.insts.data[k - 1u];
                k -= 1u;
            }
            bb.insts.data[i + 1u] = ret_id;
            for (uint32_t j = i + 2u; j < bb.insts.size; j += 1u) {
                replace_val_in_inst(opt_g, opt_g.nodes[bb.insts.data[j]], id, ret_id);
            }
            for (uint8_t arm = 0; arm < 2u; arm += 1u) {
                for (uint32_t e = 0; e < bb.edge_args[arm].size; e += 1u) {
                    if (bb.edge_args[arm].data[e] == id) {
                        bb.edge_args[arm].data[e] = ret_id;
                    }
                }
            }
            rc_survived += 1u;
            if (!compute_obj_facts(opt_g, facts)) return false;
            i += 1u;
        }
    }

    // Step 2: Satisfy borrow_kind::none join parameters on each incoming edge under protection.
    for (uint32_t b = 1u; b < static_cast<uint32_t>(opt_g.blocks.size()); b += 1u) {
        auto& bb = opt_g.blocks[b];
        for (uint32_t p = 0; p < bb.params.size; p += 1u) {
            const uint32_t pid = bb.params.data[p];
            if (opt_g.nodes[pid].rep != val_rep::obj_ref ||
                facts.bkind[pid] != borrow_kind::none) {
                continue;
            }
            for (uint32_t e = 0; e < bb.in_edges.size; e += 1u) {
                const cfg_edge edge = bb.in_edges.data[e];
                auto& ea = opt_g.blocks[edge.pred_bb].edge_args[edge.branch_arm];
                if (p >= ea.size) continue;
                const uint32_t aid = ea.data[p];
                if (aid < opt_g.nodes.size() && facts.bkind[aid] != borrow_kind::none) {
                    const uint32_t rid = emit_retain_protected(
                        opt_g, edge.pred_bb, aid, facts.bkind[aid], facts.atomic_leaf[aid]);
                    if (rid == UINT32_MAX) return false;
                    ea.data[p] = rid;
                    rc_survived += 1u;
                }
            }
        }
    }

    if (!compute_obj_facts(opt_g, facts)) return false;

    // Step 3: Backward edge-demand liveness with parallel parameter substitution.
    const size_t ncount = opt_g.nodes.size();
    const size_t words = (ncount + 63u) / 64u;
    const size_t bcount = opt_g.blocks.size();
    substrate::arena_vec<uint64_t> live_in(*arena);
    substrate::arena_vec<uint64_t> live_out(*arena);
    if (words > 0u &&
        (!live_in.resize(bcount * words, 0ULL) || !live_out.resize(bcount * words, 0ULL))) {
        return false;
    }
    auto set_bit = [&](uint64_t* row, uint32_t id) noexcept {
        if (id < ncount) row[id >> 6u] |= (1ULL << (id & 63u));
    };
    auto clr_bit = [&](uint64_t* row, uint32_t id) noexcept {
        if (id < ncount) row[id >> 6u] &= ~(1ULL << (id & 63u));
    };
    auto tst_bit = [&](const uint64_t* row, uint32_t id) noexcept -> bool {
        return id < ncount && ((row[id >> 6u] >> (id & 63u)) & 1ULL) != 0ULL;
    };

    bool changed = true;
    while (changed && words > 0u) {
        changed = false;
        size_t bi = bcount;
        while (bi > 0u) {
            bi -= 1u;
            const auto& bb = opt_g.blocks[bi];
            uint64_t* out_row = live_out.data() + bi * words;
            for (size_t w = 0; w < words; w += 1u) out_row[w] = 0ULL;

            if (!bb.insts.empty()) {
                const auto& term = opt_g.nodes[bb.insts.data[bb.insts.size - 1u]];
                const auto top = static_cast<prim_op>(term.op);
                auto accum_edge = [&](uint32_t succ_bb, uint8_t arm) noexcept {
                    if (succ_bb == PRIM_RETURN_BB) {
                        for (uint32_t a : bb.edge_args[0].span()) set_bit(out_row, a);
                        return;
                    }
                    if (succ_bb >= bcount) return;
                    const auto& sbb = opt_g.blocks[succ_bb];
                    const uint64_t* s_in = live_in.data() + succ_bb * words;
                    for (size_t w = 0; w < words; w += 1u) out_row[w] |= s_in[w];
                    for (uint32_t p : sbb.params.span()) clr_bit(out_row, p);
                    for (uint32_t p = 0; p < sbb.params.size; p += 1u) {
                        if (tst_bit(s_in, sbb.params.data[p]) &&
                            p < bb.edge_args[arm].size) {
                            set_bit(out_row, bb.edge_args[arm].data[p]);
                        }
                    }
                };
                if (top == prim_op::region_jump) {
                    accum_edge(term.aux_id, 0u);
                } else if (top == prim_op::region_branch) {
                    accum_edge(term.aux_id, 0u);
                    accum_edge(term.extra_u16, 1u);
                }
            }

            auto tmp_row = arena->alloc_array<uint64_t>(words);
            if (tmp_row.empty()) return false;
            for (size_t w = 0; w < words; w += 1u) tmp_row[w] = out_row[w];

            uint32_t ii = bb.insts.size;
            while (ii > 0u) {
                ii -= 1u;
                const uint32_t id = bb.insts.data[ii];
                clr_bit(tmp_row.data(), id);
                const auto& n = opt_g.nodes[id];
                for (uint32_t u = 0; u < static_cast<uint32_t>(ncount); u += 1u) {
                    if (inst_mentions_val(opt_g, n, u)) set_bit(tmp_row.data(), u);
                }
                uint16_t cp_id = 0u;
                if (node_has_cutpoint(n, cp_id) && cp_id < opt_g.cutpoints.size()) {
                    const auto& cp = opt_g.cutpoints[cp_id];
                    if (cp.slot_count > 0u) {
                        auto sb = arena->alloc_array<slot_binding>(cp.slot_count);
                        if (!sb.empty() &&
                            decode_slot_map(
                                {opt_g.slot_map_bytes.data(), opt_g.slot_map_bytes.size()},
                                cp.slot_map_offset,
                                cp.slot_count,
                                sb)) {
                            for (const auto& item : sb) set_bit(tmp_row.data(), item.ssa_val_id);
                        }
                    }
                }
            }

            uint64_t* in_row = live_in.data() + bi * words;
            for (size_t w = 0; w < words; w += 1u) {
                if (in_row[w] != tmp_row[w]) {
                    in_row[w] = tmp_row[w];
                    changed = true;
                }
            }
        }
    }

    // Step 4: Multi-destination owning transfers (return / S(x, x) / steals) and Edge-Kill release.
    substrate::arena_vec<uint16_t> own_uses(*arena);
    if (!own_uses.resize(opt_g.nodes.size() + 64u, 0u)) return false;

    for (uint32_t b = 0; b < static_cast<uint32_t>(bcount); b += 1u) {
        for (size_t k = 0; k < own_uses.size(); k += 1u) own_uses[k] = 0u;
        auto& bb = opt_g.blocks[b];
        if (bb.insts.empty()) continue;

        for (uint32_t id : bb.insts.span()) {
            const auto& n = opt_g.nodes[id];
            const auto op = static_cast<prim_op>(n.op);
            if ((op == prim_op::call_direct || op == prim_op::call_frame_pure) &&
                (n.policy & CALL_STEALS_ARG_REFS) != 0u) {
                for (uint32_t a : opt_g.node_args(n.rhs, n.extra_u16)) {
                    if (a < opt_g.nodes.size() && opt_g.nodes[a].rep == val_rep::obj_ref) {
                        own_uses[a] = static_cast<uint16_t>(own_uses[a] + 1u);
                    }
                }
            }
        }

        const uint32_t term_id = bb.insts.data[bb.insts.size - 1u];
        const auto& term = opt_g.nodes[term_id];
        const auto top = static_cast<prim_op>(term.op);

        auto count_edge_owners = [&](uint32_t succ_bb, uint8_t arm) noexcept {
            if (succ_bb == PRIM_RETURN_BB) {
                for (uint32_t a : bb.edge_args[0].span()) {
                    if (a < opt_g.nodes.size() && opt_g.nodes[a].rep == val_rep::obj_ref) {
                        own_uses[a] = static_cast<uint16_t>(own_uses[a] + 1u);
                    }
                }
            } else if (succ_bb < bcount) {
                const auto& sbb = opt_g.blocks[succ_bb];
                for (uint32_t p = 0; p < sbb.params.size && p < bb.edge_args[arm].size; p += 1u) {
                    const uint32_t pid = sbb.params.data[p];
                    const uint32_t aid = bb.edge_args[arm].data[p];
                    if (aid < opt_g.nodes.size() &&
                        opt_g.nodes[pid].rep == val_rep::obj_ref &&
                        facts.bkind[pid] == borrow_kind::none) {
                        own_uses[aid] = static_cast<uint16_t>(own_uses[aid] + 1u);
                    }
                }
            }
        };
        if (top == prim_op::region_jump) {
            count_edge_owners(term.aux_id, 0u);
        } else if (top == prim_op::region_branch) {
            count_edge_owners(term.aux_id, 0u);
            count_edge_owners(term.extra_u16, 1u);
        }

        // Satisfy reference-stealing calls first in program order.
        for (uint32_t idx = 0; idx < bb.insts.size; idx += 1u) {
            const uint32_t id = bb.insts.data[idx];
            const auto& n = opt_g.nodes[id];
            const auto op = static_cast<prim_op>(n.op);
            if ((op != prim_op::call_direct && op != prim_op::call_frame_pure) ||
                (n.policy & CALL_STEALS_ARG_REFS) == 0u) {
                continue;
            }
            for (uint16_t k = 0; k < n.extra_u16; k += 1u) {
                const uint32_t aid = opt_g.arg_pool[n.rhs + k];
                if (aid >= facts.bkind.size() ||
                    opt_g.nodes[aid].rep != val_rep::obj_ref ||
                    facts.bkind[aid] == borrow_kind::pinned_const) {
                    continue;
                }
                const bool need_dup = (facts.bkind[aid] != borrow_kind::none) ||
                    (own_uses[aid] > 1u) ||
                    (words > 0u && tst_bit(live_out.data() + b * words, aid));
                if (facts.bkind[aid] == borrow_kind::none && own_uses[aid] > 0u) {
                    own_uses[aid] = static_cast<uint16_t>(own_uses[aid] - 1u);
                }
                if (need_dup) {
                    prim_node rn{};
                    rn.op = static_cast<uint8_t>(prim_op::retain_ref);
                    rn.rep = val_rep::obj_ref;
                    rn.policy = facts.atomic_leaf[aid] != 0u ? MEM_PROVEN_ATOMIC_LEAF : 0u;
                    rn.lhs = aid;
                    const uint32_t rid = opt_g.add_node(rn, opt_g.locs[id]);
                    if (rid == UINT32_MAX || !bb.insts.push(*arena, 0u)) return false;
                    uint32_t m = bb.insts.size - 1u;
                    while (m > idx) {
                        bb.insts.data[m] = bb.insts.data[m - 1u];
                        m -= 1u;
                    }
                    bb.insts.data[idx] = rid;
                    opt_g.arg_pool[n.rhs + k] = rid;
                    rc_survived += 1u;
                    idx += 1u;
                } else {
                    rc_elided += 1u;
                }
            }
        }

        auto satisfy_edge_slot = [&](uint32_t succ_bb, uint8_t arm) noexcept -> bool {
            auto& ea = bb.edge_args[arm];
            for (uint32_t p = 0; p < ea.size; p += 1u) {
                const uint32_t aid = ea.data[p];
                if (aid >= facts.bkind.size() ||
                    opt_g.nodes[aid].rep != val_rep::obj_ref) {
                    continue;
                }
                const bool dest_owns = (succ_bb == PRIM_RETURN_BB) ||
                    (succ_bb < bcount && p < opt_g.blocks[succ_bb].params.size &&
                     facts.bkind[opt_g.blocks[succ_bb].params.data[p]] == borrow_kind::none);
                if (!dest_owns || facts.bkind[aid] == borrow_kind::pinned_const) {
                    rc_elided += 1u;
                    continue;
                }
                if (facts.bkind[aid] != borrow_kind::none) {
                    const uint32_t rid = emit_retain_protected(
                        opt_g, b, aid, facts.bkind[aid], facts.atomic_leaf[aid]);
                    if (rid == UINT32_MAX) return false;
                    ea.data[p] = rid;
                    rc_survived += 1u;
                } else if (own_uses[aid] > 1u) {
                    own_uses[aid] = static_cast<uint16_t>(own_uses[aid] - 1u);
                    const uint32_t rid = emit_retain_protected(
                        opt_g, b, aid, borrow_kind::none, facts.atomic_leaf[aid]);
                    if (rid == UINT32_MAX) return false;
                    ea.data[p] = rid;
                    rc_survived += 1u;
                } else {
                    rc_elided += 1u;
                }
            }
            return true;
        };
        if (top == prim_op::region_jump) {
            if (!satisfy_edge_slot(term.aux_id, 0u)) return false;
        } else if (top == prim_op::region_branch) {
            if (!satisfy_edge_slot(term.aux_id, 0u) ||
                !satisfy_edge_slot(term.extra_u16, 1u)) {
                return false;
            }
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
    if (opt_g.oom() || opt_g.blocks.empty()) {
        return {verify_err::oom_or_corrupt_id, 0u, UINT32_MAX};
    }
    auto* arena = opt_g.arena;
    const size_t ncount = opt_g.nodes.size();
    const size_t bcount = opt_g.blocks.size();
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
        if (last_id >= ncount ||
            !is_terminator_op(static_cast<prim_op>(opt_g.nodes[last_id].op))) {
            return {verify_err::unterminated_block, b, last_id};
        }
        for (uint32_t ii = 0; ii < bb.insts.size; ii += 1u) {
            const uint32_t id = bb.insts.data[ii];
            if (id >= ncount) return {verify_err::oom_or_corrupt_id, b, id};
            const auto& n = opt_g.nodes[id];
            const auto op = static_cast<prim_op>(n.op);
            if (ii + 1u < bb.insts.size && is_terminator_op(op)) {
                return {verify_err::unterminated_block, b, id};
            }
            auto chk_edge = [&](uint32_t succ_bb, uint8_t arm) noexcept -> bool {
                if (succ_bb == PRIM_RETURN_BB) {
                    for (uint32_t a : bb.edge_args[arm].span()) {
                        if (a >= ncount) return false;
                    }
                    return true;
                }
                if (succ_bb >= bcount) return false;
                const auto& sbb = opt_g.blocks[succ_bb];
                if (bb.edge_args[arm].size != sbb.params.size) return false;
                for (uint32_t p = 0; p < sbb.params.size; p += 1u) {
                    const uint32_t aid = bb.edge_args[arm].data[p];
                    const uint32_t pid = sbb.params.data[p];
                    if (aid >= ncount || pid >= ncount ||
                        opt_g.nodes[aid].rep != opt_g.nodes[pid].rep) {
                        return false;
                    }
                }
                return true;
            };
            if (op == prim_op::region_jump && !chk_edge(n.aux_id, 0u)) {
                return {verify_err::edge_arity_or_rep_mismatch, b, id};
            }
            if (op == prim_op::region_branch &&
                (!chk_edge(n.aux_id, 0u) || !chk_edge(n.extra_u16, 1u))) {
                return {verify_err::edge_arity_or_rep_mismatch, b, id};
            }
        }
    }

    obj_facts facts(*arena);
    if (!compute_obj_facts(opt_g, facts)) {
        return {verify_err::oom_or_corrupt_id, 0u, UINT32_MAX};
    }

    substrate::arena_vec<uint8_t>  visited(*arena);
    substrate::arena_vec<uint32_t> in_cs(*arena);
    substrate::arena_vec<uint32_t> in_span(*arena);
    substrate::arena_vec<uint8_t>  in_eff(*arena);
    substrate::arena_vec<uint32_t> in_pc(*arena);
    substrate::arena_vec<uint32_t> in_ev(*arena);
    substrate::arena_vec<uint8_t>  tok_cs_slot(*arena);
    substrate::arena_vec<uint8_t>  tok_span_slot(*arena);
    substrate::arena_vec<uint8_t>  locked_valid(*arena);

    if (!visited.resize(bcount, 0u) ||
        !in_cs.resize(bcount, 0u) ||
        !in_span.resize(bcount, 0u) ||
        !in_eff.resize(bcount, 0u) ||
        !in_pc.resize(bcount, 0u) ||
        !in_ev.resize(bcount, 0u) ||
        !tok_cs_slot.resize(ncount, UINT8_MAX) ||
        !tok_span_slot.resize(ncount, UINT8_MAX) ||
        !locked_valid.resize(ncount, 0u)) {
        return {verify_err::oom_or_corrupt_id, 0u, UINT32_MAX};
    }

    visited[0u] = 1u;
    bool changed = true;
    while (changed) {
        changed = false;
        for (uint32_t b = 0; b < static_cast<uint32_t>(bcount); b += 1u) {
            if (visited[b] == 0u) continue;
            const auto& bb = opt_g.blocks[b];
            if (bb.insts.empty()) continue;

            uint32_t cs_mask = in_cs[b];
            uint32_t span_mask = in_span[b];
            bool has_eff = in_eff[b] != 0u;
            uint32_t min_pc = in_pc[b];
            uint32_t min_ev = in_ev[b];

            for (size_t k = 0; k < ncount; k += 1u) locked_valid[k] = 0u;
            if (cs_mask != 0u) {
                for (uint32_t pid : bb.params.span()) {
                    if (facts.bkind[pid] == borrow_kind::locked_scope) locked_valid[pid] = 1u;
                }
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

                // Check surviving locked_scope borrows on all operands consumed by this node.
                for (uint32_t u = 0; u < static_cast<uint32_t>(ncount); u += 1u) {
                    if (facts.bkind[u] == borrow_kind::locked_scope &&
                        opt_g.nodes[u].rep == val_rep::obj_ref &&
                        inst_mentions_val(opt_g, n, u) &&
                        locked_valid[u] == 0u) {
                        return {verify_err::cs_unbalanced_or_escaped, b, id};
                    }
                }

                // Non-null dominating proof before dereferencing obj_ref bases.
                if (op == prim_op::unbox || op == prim_op::load_field ||
                    op == prim_op::store_field || op == prim_op::load_indexed ||
                    op == prim_op::store_indexed || op == prim_op::span_acquire) {
                    if (n.lhs >= ncount) return {verify_err::oom_or_corrupt_id, b, id};
                    if (opt_g.nodes[n.lhs].rep == val_rep::obj_ref &&
                        facts.non_null[n.lhs] == 0u) {
                        return {verify_err::unproved_null_deref, b, id};
                    }
                }

                // Free-threaded volatile memory accesses require an active critical section token.
                if (is_free_threaded &&
                    (op == prim_op::load_field || op == prim_op::store_field ||
                     op == prim_op::load_indexed || op == prim_op::store_indexed) &&
                    static_cast<mem_order>(n.policy & 0x3u) == mem_order::volatile_locked) {
                    uint32_t tok = UINT32_MAX;
                    if (op == prim_op::load_field) {
                        tok = n.rhs;
                    } else if ((op == prim_op::store_field || op == prim_op::load_indexed) &&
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

                // Theorem 3 & 4: Cutpoint resource masks, exit_ok monotonicity, DEFER_RELEASE.
                uint16_t cp_id = 0u;
                if (node_has_cutpoint(n, cp_id) && cp_id < opt_g.cutpoints.size()) {
                    const auto& cp = opt_g.cutpoints[cp_id];
                    if (cp.active_cs_mask != cs_mask) {
                        return {verify_err::cs_unbalanced_or_escaped, b, id};
                    }
                    if (cp.active_span_mask != span_mask) {
                        return {verify_err::span_mask_inconsistent, b, id};
                    }
                    if (has_eff &&
                        (cp.resume_prim_pc < min_pc ||
                         (cp.resume_prim_pc == min_pc && cp.resume_ev_idx < min_ev))) {
                        return {verify_err::exit_coords_non_monotone, b, id};
                    }
                    if (cp.resume_ev_idx > 0u &&
                        cp.resume_ev_idx <= src_g->local_events.size() &&
                        (src_g->local_events[cp.resume_ev_idx - 1u].flags &
                         LOCAL_EV_DEFER_RELEASE) != 0u) {
                        return {verify_err::exit_coords_non_monotone, b, id};
                    }
                    if (cp.slot_count > 0u) {
                        auto sb = arena->alloc_array<slot_binding>(cp.slot_count);
                        if (sb.empty() ||
                            !decode_slot_map(
                                {opt_g.slot_map_bytes.data(), opt_g.slot_map_bytes.size()},
                                cp.slot_map_offset,
                                cp.slot_count,
                                sb)) {
                            return {verify_err::oom_or_corrupt_id, b, id};
                        }
                    }
                }

                // Theorem 2: Post-effect release_ref / obj_ref slot overwrite must be atomic leaf.
                if (has_eff) {
                    if (op == prim_op::release_ref) {
                        const bool ok_leaf = (n.policy & MEM_PROVEN_ATOMIC_LEAF) != 0u ||
                            (n.lhs < ncount && facts.atomic_leaf[n.lhs] != 0u);
                        if (!ok_leaf) return {verify_err::post_effect_may_run_py, b, id};
                    } else if (op == prim_op::store_field) {
                        const uint32_t vid = (n.extra_u16 == 0u)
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

                // Resource state transitions.
                if (op == prim_op::critical_enter) {
                    if (n.aux_id >= 16u || (cs_mask & (1u << n.aux_id)) != 0u) {
                        return {verify_err::cs_unbalanced_or_escaped, b, id};
                    }
                    for (size_t k = 0; k < ncount; k += 1u) locked_valid[k] = 0u;
                    cs_mask |= (1u << n.aux_id);
                    tok_cs_slot[id] = static_cast<uint8_t>(n.aux_id);
                } else if (op == prim_op::critical_exit) {
                    if (n.lhs >= ncount || tok_cs_slot[n.lhs] >= 16u ||
                        (cs_mask & (1u << tok_cs_slot[n.lhs])) == 0u) {
                        return {verify_err::cs_unbalanced_or_escaped, b, id};
                    }
                    cs_mask &= ~(1u << tok_cs_slot[n.lhs]);
                    for (size_t k = 0; k < ncount; k += 1u) locked_valid[k] = 0u;
                } else if (op == prim_op::call_direct || op == prim_op::safepoint_poll ||
                           (op == prim_op::call_frame_pure &&
                            static_cast<pure_call_eff>(n.subop) == pure_call_eff::frame_effect)) {
                    for (size_t k = 0; k < ncount; k += 1u) locked_valid[k] = 0u;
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

                if (n.rep == val_rep::obj_ref &&
                    facts.bkind[id] == borrow_kind::locked_scope &&
                    cs_mask != 0u) {
                    locked_valid[id] = 1u;
                }

                if (node_causes_side_effect(n)) {
                    has_eff = true;
                    if (resume_g == nullptr && id + 1u > min_pc) min_pc = id + 1u;
                }
            }

            // Terminator ownership and successor mask propagation.
            const uint32_t term_id = bb.insts.data[bb.insts.size - 1u];
            const auto& term = opt_g.nodes[term_id];
            const auto top = static_cast<prim_op>(term.op);

            auto check_and_prop = [&](uint32_t succ_bb, uint8_t arm) noexcept -> verify_err {
                const auto args = bb.edge_args[arm].span();
                if (succ_bb == PRIM_RETURN_BB) {
                    if (cs_mask != 0u) return verify_err::cs_unbalanced_or_escaped;
                    if (span_mask != 0u) return verify_err::span_mask_inconsistent;
                    for (size_t i = 0; i < args.size(); i += 1u) {
                        const uint32_t rv = args[i];
                        if (opt_g.nodes[rv].rep != val_rep::obj_ref) continue;
                        if (facts.bkind[rv] != borrow_kind::none &&
                            facts.bkind[rv] != borrow_kind::pinned_const) {
                            return verify_err::missing_owner_or_anchor;
                        }
                        if (facts.bkind[rv] == borrow_kind::none) {
                            for (size_t j = i + 1u; j < args.size(); j += 1u) {
                                if (args[j] == rv) return verify_err::missing_owner_or_anchor;
                            }
                        }
                    }
                    return verify_err::ok;
                }

                const auto& sbb = opt_g.blocks[succ_bb];
                for (uint32_t p = 0; p < sbb.params.size; p += 1u) {
                    const uint32_t pid = sbb.params.data[p];
                    const uint32_t aid = args[p];
                    if (opt_g.nodes[pid].rep != val_rep::obj_ref) continue;
                    if (facts.bkind[pid] == borrow_kind::locked_scope &&
                        (cs_mask == 0u || locked_valid[aid] == 0u)) {
                        return verify_err::cs_unbalanced_or_escaped;
                    }
                    if (facts.bkind[pid] == borrow_kind::none) {
                        if (facts.bkind[aid] != borrow_kind::none &&
                            facts.bkind[aid] != borrow_kind::pinned_const) {
                            return verify_err::missing_owner_or_anchor;
                        }
                        if (facts.bkind[aid] == borrow_kind::none) {
                            for (uint32_t q = p + 1u; q < sbb.params.size; q += 1u) {
                                if (facts.bkind[sbb.params.data[q]] == borrow_kind::none &&
                                    args[q] == aid) {
                                    return verify_err::missing_owner_or_anchor;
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
                    changed = true;
                } else {
                    if (in_cs[succ_bb] != cs_mask) return verify_err::cs_unbalanced_or_escaped;
                    if (in_span[succ_bb] != span_mask) return verify_err::span_mask_inconsistent;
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
                return verify_err::ok;
            };

            if (top == prim_op::region_jump) {
                const verify_err e = check_and_prop(term.aux_id, 0u);
                if (e != verify_err::ok) return {e, b, term_id};
            } else if (top == prim_op::region_branch) {
                const verify_err e0 = check_and_prop(term.aux_id, 0u);
                if (e0 != verify_err::ok) return {e0, b, term_id};
                const verify_err e1 = check_and_prop(term.extra_u16, 1u);
                if (e1 != verify_err::ok) return {e1, b, term_id};
            }
        }
    }

    return {};
}

} // namespace v16::prim
