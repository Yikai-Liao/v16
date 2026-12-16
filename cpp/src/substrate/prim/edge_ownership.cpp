// SPDX-License-Identifier: MIT
#include "substrate/prim/edge_ownership.hpp"

namespace v16::prim {

bool cfg_dom_tree::dominates(uint32_t a, uint32_t b) const noexcept {
    if (a == b) return a < reachable.size() && reachable[a] != 0u;
    if (a >= reachable.size() || b >= reachable.size() ||
        reachable[a] == 0u || reachable[b] == 0u) {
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
    auto& arena = *g.arena;
    const auto nb = static_cast<uint32_t>(g.blocks.size());
    rpo.clear();
    if (!reachable.resize(nb, 0u) || !rpo_idx.resize(nb, UINT32_MAX) ||
        !idom.resize(nb, UINT32_MAX) || !pred_off.resize(nb + 1u, 0u)) {
        return fail("COMPILE_ARENA_OOM");
    }
    for (uint32_t i = 0; i < nb; ++i) {
        reachable[i] = 0u;
        rpo_idx[i] = UINT32_MAX;
        idom[i] = UINT32_MAX;
        pred_off[i] = 0u;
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
        dfs_frame& top = stk[stk.size() - 1u];
        const auto& bb = g.blocks[top.bb];
        if (bb.insts.empty()) return fail("EMPTY_PRIM_BLOCK");
        const uint32_t tid = bb.insts.data[bb.insts.size - 1u];
        if (tid >= g.nodes.size()) return fail("INVALID_PRIM_GRAPH");
        const auto& term = g.nodes[tid];
        const auto op = static_cast<prim_op>(term.op);
        const uint32_t succs[2] = {term.aux_id, term.extra_u16};
        const uint32_t nsucc = (op == prim_op::region_branch) ? 2u
            : ((op == prim_op::region_jump && term.aux_id != PRIM_RETURN_BB) ? 1u : 0u);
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

    idom[0u] = 0u;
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
            const uint32_t b = rpo[i];
            uint32_t nd = UINT32_MAX;
            for (const cfg_edge& e : preds_of(b)) {
                if (idom[e.pred_bb] != UINT32_MAX)
                    nd = (nd == UINT32_MAX) ? e.pred_bb : meet_dom(e.pred_bb, nd);
            }
            if (nd != UINT32_MAX && idom[b] != nd) idom[b] = nd, changed = true;
        }
    }
    return true;
}

bool accum_demand_out_edges(std::span<const demand_block_desc> blocks,
    std::span<const bitword_view> demand_in, std::span<const demand_edge_desc> out_edges,
    bitword_view dst, bitword_view scratch) noexcept {
    for (const auto& e : out_edges) {
        if (e.target_bb >= blocks.size() ||
            e.actual_args.size() != blocks[e.target_bb].params.size()) return false;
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

bool propagate_edge_demand(std::span<const demand_block_desc> blocks,
    std::span<bitword_view> demand_in, bitword_view scratch_a, bitword_view scratch_b) noexcept {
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

transfer_plan_res plan_edge_transfers(std::span<const edge_src_desc> sources,
    std::span<const edge_dst_desc> dsts, std::span<transfer_action> out_actions) noexcept {
    using enum edge_src_kind;
    using enum edge_dst_kind;
    using enum transfer_op;
    using enum transfer_status;
    auto find_src = [&](uint32_t id) noexcept -> size_t {
        for (size_t i = 0; i < sources.size(); ++i) if (sources[i].val_id == id) return i;
        return sources.size();
    };
    auto own_need = [&](size_t s) noexcept -> uint32_t {
        uint32_t n = (sources[s].dominating_live && sources[s].kind == owned);
        for (const auto& d : dsts) n += (d.src_val_id == sources[s].val_id && d.kind == owning);
        return n;
    };
    transfer_plan_res res{};
    auto push = [&](transfer_action act) noexcept {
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
        if (d.kind == borrowed && k != null_sentinel && k != anchored_borrow &&
            !(k == owned && sources[s].dominating_live)) return {unanchored_borrow_dst};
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

void propagate_virt_origins(const prim_graph& g, const cfg_dom_tree& dom,
                            std::span<uint16_t> virt_of) noexcept {
    const size_t ncount = g.nodes.size();
    for (bool chg = true; chg;) {
        chg = false;
        for (uint32_t b : dom.rpo) {
            const auto& bb    = g.blocks[b];
            const auto  preds = dom.preds_of(b);
            for (uint32_t p = 0; b > 0u && !preds.empty() && p < bb.params.size; ++p) {
                const uint32_t pid = bb.params.data[p];
                if (pid >= ncount) continue;
                uint16_t common = UINT16_MAX;
                bool     first  = true, bad = false;
                for (const cfg_edge& e : preds) {
                    const auto& ea = g.blocks[e.pred_bb].edge_args[e.branch_arm];
                    if (p >= ea.size || ea.data[p] >= ncount) { bad = true; break; }
                    const uint32_t aid = ea.data[p];
                    if (aid == pid) continue;
                    if (virt_of[aid] == UINT16_MAX || (!first && virt_of[aid] != common)) {
                        bad = true;
                        break;
                    }
                    common = virt_of[aid], first = false;
                }
                const uint16_t nv = (!bad && !first) ? common : UINT16_MAX;
                if (virt_of[pid] != nv) virt_of[pid] = nv, chg = true;
            }
            for (uint32_t id : bb.insts.span()) {
                const auto& n  = g.nodes[id];
                const auto  op = static_cast<prim_op>(n.op);
                uint16_t    nv = virt_of[id];
                if (op == prim_op::borrow_pin && n.lhs < ncount && virt_of[n.lhs] != UINT16_MAX &&
                    (n.rhs == UINT32_MAX || (n.rhs < ncount && virt_of[n.rhs] == virt_of[n.lhs])))
                    nv = virt_of[n.lhs];
                else if (op == prim_op::retain_ref && n.lhs < ncount &&
                         virt_of[n.lhs] != UINT16_MAX)
                    nv = virt_of[n.lhs];
                else if (op == prim_op::select && n.lhs < ncount && n.rhs < ncount &&
                         virt_of[n.lhs] != UINT16_MAX && virt_of[n.lhs] == virt_of[n.rhs])
                    nv = virt_of[n.lhs];
                if (virt_of[id] != nv) virt_of[id] = nv, chg = true;
            }
        }
    }
}

} // namespace v16::prim
