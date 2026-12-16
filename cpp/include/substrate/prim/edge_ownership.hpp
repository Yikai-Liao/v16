// SPDX-License-Identifier: MIT
#pragma once

// PR #64 reverse-retirement payload substitution, flat uint64_t bitword demand sets,
// backward edge-parameterized demand propagation, and multiplicity-exact edge transfer planning.

#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include "substrate/prim/ir.hpp"

namespace v16::prim {

struct bitword_view {
    std::span<uint64_t> words{};
    uint32_t            bit_cap = 0;

    constexpr void clear() noexcept { for (uint64_t& w : words) w = 0u; }
    constexpr void set(uint32_t i) noexcept {
        if (i < bit_cap) words[i >> 6] |= 1ULL << (i & 63);
    }
    constexpr void reset(uint32_t i) noexcept {
        if (i < bit_cap) words[i >> 6] &= ~(1ULL << (i & 63));
    }
    [[nodiscard]] constexpr bool test(uint32_t i) const noexcept {
        return i < bit_cap && ((words[i >> 6u] >> (i & 63u)) & 1u) != 0u;
    }
    constexpr bool union_with(bitword_view r) noexcept {
        uint64_t d = 0u;
        for (size_t i = 0; i < words.size() && i < r.words.size(); ++i) {
            const uint64_t old = words[i], nw = old | r.words[i];
            words[i] = nw;
            d |= old ^ nw;
        }
        return d != 0u;
    }
    constexpr void copy_from(bitword_view r) noexcept {
        for (size_t i = 0; i < words.size(); ++i) words[i] = i < r.words.size() ? r.words[i] : 0u;
    }
    constexpr bool and_with(bitword_view r) noexcept {
        uint64_t d = 0u;
        for (size_t i = 0; i < words.size(); ++i) {
            const uint64_t old = words[i], nw = old & (i < r.words.size() ? r.words[i] : 0u);
            words[i] = nw;
            d |= old ^ nw;
        }
        return d != 0u;
    }
    constexpr void and_not(bitword_view m) noexcept {
        for (size_t i = 0; i < words.size() && i < m.words.size(); ++i) words[i] &= ~m.words[i];
    }
    template <typename Fn>
    constexpr void for_each_set_bit(Fn&& fn) const noexcept {
        for (size_t w = 0; w < words.size(); ++w)
            for (uint64_t b = words[w]; b != 0u; b &= (b - 1u))
                if (const auto i = w * 64 + static_cast<size_t>(std::countr_zero(b)); i < bit_cap)
                    fn(static_cast<uint32_t>(i));
    }
};

[[nodiscard]] inline bitword_view alloc_bitwords(substrate::compile_arena& a, uint32_t n) noexcept {
    auto         b = a.alloc_array<uint64_t>((static_cast<size_t>(n) + 63u) >> 6u);
    bitword_view v{b, b.empty() ? 0u : n};
    return v.clear(), v;
}

struct payload_subst_table {
    std::span<uint32_t> next{}, retired{};
    uint32_t            retired_count = 0;
    bool                compressed    = true;

    void init(std::span<uint32_t> nb, std::span<uint32_t> rb) noexcept {
        const auto n = static_cast<uint32_t>(nb.size() < rb.size() ? nb.size() : rb.size());
        *this        = {nb.first(n), rb.first(n), 0u, true};
        for (uint32_t i = 0; i < n; ++i) next[i] = i;
    }
    [[nodiscard]] static payload_subst_table create(substrate::compile_arena& a,
                                                    uint32_t n) noexcept {
        payload_subst_table t{};
        return t.init(a.alloc_array<uint32_t>(n), a.alloc_array<uint32_t>(n)), t;
    }
    [[nodiscard]] uint32_t lookup(uint32_t id) const noexcept {
        if (id >= next.size()) return id;
        for (size_t s = 0; !compressed && s < next.size() && next[id] != id; ++s) id = next[id];
        return next[id];
    }
    [[nodiscard]] bool record_redirect(uint32_t from_id, uint32_t to_id) noexcept {
        const uint32_t rep = lookup(to_id);
        if (from_id >= next.size() || to_id >= next.size() || next[from_id] != from_id ||
            rep == from_id || retired_count >= retired.size()) return false;
        return next[from_id] = rep, retired[retired_count++] = from_id, compressed = false, true;
    }
    void compress() noexcept {
        for (uint32_t i = retired_count; i > 0; --i)
            next[retired[i - 1]] = next[next[retired[i - 1]]];
        compressed = true;
    }
    void resolve_payload_slots(std::span<uint32_t> ids) const noexcept {
        for (uint32_t& id : (retired_count != 0u ? ids : std::span<uint32_t>{})) id = lookup(id);
    }
};

template <typename Fn>
void remap_node_operands(prim_graph& g, prim_node& n, Fn&& fn) noexcept {
    auto visit = [&](uint32_t& s) noexcept { if (s != UINT32_MAX) fn(s); };
    auto pool = [&](uint32_t off, uint16_t cnt) noexcept {
        if (static_cast<size_t>(off) + cnt <= g.arg_pool.size())
            for (uint16_t k = 0; k < cnt; ++k) visit(g.arg_pool[off + k]);
    };
    switch (static_cast<prim_op>(n.op)) {
        case prim_op::constant:
        case prim_op::depend_watch:
        case prim_op::safepoint_poll:
        case prim_op::deopt_continue:
        case prim_op::region_jump: break;
        case prim_op::unary:
        case prim_op::cast:
        case prim_op::unbox:
        case prim_op::box:
        case prim_op::guard_pred:
        case prim_op::retain_ref:
        case prim_op::release_ref:
        case prim_op::critical_exit:
        case prim_op::region_branch:
        case prim_op::span_acquire:
        case prim_op::span_release: visit(n.lhs); break;
        case prim_op::guard_epoch:
            visit(n.lhs);
            if (guard_epoch_has_ssa_rhs(n)) visit(n.rhs);
            break;
        case prim_op::binary:
        case prim_op::divmod_floor:
        case prim_op::compare:
        case prim_op::load_field:
        case prim_op::borrow_pin:
        case prim_op::critical_enter:
            visit(n.lhs);
            visit(n.rhs);
            break;
        case prim_op::select: {
            uint32_t c = unpack_node_aux_u32(n);
            visit(c);
            pack_node_aux_u32(n, c);
            visit(n.lhs);
            visit(n.rhs);
            break;
        }
        case prim_op::store_field:
        case prim_op::load_indexed:
            visit(n.lhs);
            if (n.extra_u16 == 0u) visit(n.rhs);
            else pool(n.rhs, n.extra_u16);
            break;
        case prim_op::store_indexed:
        case prim_op::commit_virt: visit(n.lhs); [[fallthrough]];
        case prim_op::call_direct:
        case prim_op::call_frame_pure: pool(n.rhs, n.extra_u16); break;
        case prim_op::stream_kernel: visit(n.rhs); [[fallthrough]];
        case prim_op::alloc_virt: pool(n.lhs, n.extra_u16); break;
    }
}

template <typename Fn>
void for_each_node_use(const prim_graph& g, const prim_node& n, Fn&& fn) noexcept {
    prim_node copy = n;
    remap_node_operands(
        const_cast<prim_graph&>(g), copy, [&](uint32_t& s) noexcept { fn(uint32_t{s}); });
}

[[nodiscard]] inline bool node_mentions_val(const prim_graph& g, const prim_node& n,
                                            uint32_t target_id) noexcept {
    bool hit = false;
    for_each_node_use(g, n, [&](uint32_t u) noexcept { hit = hit || (u == target_id); });
    return hit;
}

inline constexpr uint32_t K_LATTICE_TOP = UINT32_MAX - 1u;
inline constexpr uint32_t K_LATTICE_BOT = UINT32_MAX;

[[nodiscard]] constexpr uint32_t meet_lattice_val(uint32_t a, uint32_t b) noexcept {
    return (a == K_LATTICE_TOP) ? b : ((b == K_LATTICE_TOP || a == b) ? a : K_LATTICE_BOT);
}

[[nodiscard]] constexpr bool node_has_cutpoint(const prim_node& n, uint16_t& cp_out) noexcept {
    cp_out = n.aux_id;
    switch (static_cast<prim_op>(n.op)) {
        case prim_op::divmod_floor:
        case prim_op::unbox:
        case prim_op::guard_pred:
        case prim_op::guard_epoch:
        case prim_op::safepoint_poll:
        case prim_op::deopt_continue:
        case prim_op::span_acquire:
        case prim_op::call_direct: return true;
        case prim_op::unary:
        case prim_op::binary: return static_cast<ovf_policy>(n.policy) != ovf_policy::wrap;
        case prim_op::cast: return static_cast<cast_kind>(n.subop) == cast_kind::narrow_checked;
        case prim_op::call_frame_pure:
            return static_cast<pure_call_eff>(n.subop) != pure_call_eff::pure_total;
        default: return false;
    }
}

template <typename Fn>
bool for_each_term_edge(const prim_graph& g, uint32_t b, Fn&& fn) noexcept {
    const auto& bb = g.blocks[b];
    if (bb.insts.empty()) return true;
    const auto& term = g.nodes[bb.insts.data[bb.insts.size - 1u]];
    const auto top = static_cast<prim_op>(term.op);
    if (top == prim_op::region_jump) return fn(uint32_t{term.aux_id}, uint8_t{0u});
    if (top == prim_op::region_branch)
        return fn(uint32_t{term.aux_id}, uint8_t{0u}) && fn(uint32_t{term.extra_u16}, uint8_t{1u});
    return true;
}

struct cfg_dom_tree {
    substrate::arena_vec<uint8_t>  reachable;
    substrate::arena_vec<uint32_t> rpo;
    substrate::arena_vec<uint32_t> rpo_idx;
    substrate::arena_vec<uint32_t> idom;
    substrate::arena_vec<uint32_t> pred_off;
    substrate::arena_vec<cfg_edge> pred_list;

    explicit cfg_dom_tree(substrate::compile_arena& a) noexcept
        : reachable(a), rpo(a), rpo_idx(a), idom(a), pred_off(a), pred_list(a) {}

    [[nodiscard]] bool build(const prim_graph& g, const char** out_err = nullptr) noexcept;
    [[nodiscard]] bool dominates(uint32_t a, uint32_t b) const noexcept;
    [[nodiscard]] std::span<const cfg_edge> preds_of(uint32_t b) const noexcept {
        if (b + 1u >= pred_off.size()) return {};
        return {pred_list.data() + pred_off[b], pred_off[b + 1u] - pred_off[b]};
    }
};

template <typename DropFn>
void compact_block_insts(prim_graph& g, prim_block& bb, DropFn&& should_drop) noexcept {
    uint32_t ev_i = bb.ev_begin, pending_ev = bb.ev_begin, w = 0u;
    for (uint32_t r = 0u; r < bb.insts.size; ++r) {
        const uint32_t id = bb.insts.data[r];
        while (ev_i < bb.ev_end && ev_i < g.local_events.size() &&
               g.local_events[ev_i].at_prim_pc == id) {
            ++ev_i;
        }
        if (should_drop(id)) continue;
        while (pending_ev < ev_i) g.local_events[pending_ev++].at_prim_pc = id;
        bb.insts.data[w++] = id;
    }
    bb.insts.size = w;
}

struct demand_edge_desc {
    uint32_t                  target_bb = 0;
    std::span<const uint32_t> actual_args{}, edge_uses{};
};
struct demand_block_desc {
    std::span<const uint32_t>         params{}, inst_defs{}, normal_uses{}, recovery_uses{};
    std::span<const demand_edge_desc> out_edges{};
};

[[nodiscard]] bool accum_demand_out_edges(std::span<const demand_block_desc> blocks,
    std::span<const bitword_view> demand_in, std::span<const demand_edge_desc> out_edges,
    bitword_view dst, bitword_view scratch) noexcept;
[[nodiscard]] bool propagate_edge_demand(std::span<const demand_block_desc> blocks,
    std::span<bitword_view> demand_in, bitword_view scratch_a, bitword_view scratch_b) noexcept;

void propagate_virt_origins(const prim_graph& g, const cfg_dom_tree& dom,
                            std::span<uint16_t> virt_of) noexcept;

enum class edge_src_kind : uint8_t {
    null_sentinel = 0, unanchored_borrow = 1, anchored_borrow = 2, owned = 3,
};
enum class edge_dst_kind : uint8_t { borrowed = 0, owning = 1 };
enum class transfer_op : uint8_t { retain_ref = 0, bind_param = 1, release_ref = 2 };
enum class transfer_status : uint8_t {
    ok = 0, unknown_src = 1, unanchored_borrow_dst = 2, out_of_space = 3,
};

struct edge_src_desc {
    uint32_t      val_id          = UINT32_MAX;
    edge_src_kind kind            = edge_src_kind::null_sentinel;
    bool          dominating_live = false;
};
struct edge_dst_desc {
    uint16_t      param_idx  = 0;
    edge_dst_kind kind       = edge_dst_kind::owning;
    uint32_t      src_val_id = UINT32_MAX;
};
struct transfer_action {
    transfer_op op            = transfer_op::bind_param;
    uint8_t     moved_owned   = 0;
    uint16_t    dst_param_idx = UINT16_MAX;
    uint32_t    src_val_id    = UINT32_MAX;
};
struct transfer_plan_res {
    transfer_status status = transfer_status::ok;
    uint32_t        action_count = 0, retain_count = 0, move_count = 0, release_count = 0;
};

[[nodiscard]] transfer_plan_res plan_edge_transfers(std::span<const edge_src_desc> sources,
    std::span<const edge_dst_desc> dsts, std::span<transfer_action> out_actions) noexcept;

} // namespace v16::prim
