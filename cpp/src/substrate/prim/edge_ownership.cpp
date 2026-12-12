// SPDX-License-Identifier: MIT
#include "substrate/prim/edge_ownership.hpp"

namespace v16::prim {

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

} // namespace v16::prim
