// SPDX-License-Identifier: MIT
#pragma once

// PR #64 reverse-retirement payload substitution, flat uint64_t bitword demand sets,
// backward edge-parameterized demand propagation, and multiplicity-exact edge transfer planning.

#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include "substrate/runtime/arena.hpp"

namespace v16::prim {

struct bitword_view {
    std::span<uint64_t> words{};
    uint32_t            bit_cap = 0;

    constexpr void clear() noexcept { for (uint64_t& w : words) w = 0u; }
    constexpr void set(uint32_t i) noexcept { if (i < bit_cap) words[i >> 6] |= 1ULL << (i & 63); }
    constexpr void reset(uint32_t i) noexcept {
        if (i < bit_cap) words[i >> 6] &= ~(1ULL << (i & 63));
    }
    [[nodiscard]] constexpr bool test(uint32_t i) const noexcept {
        return i < bit_cap && ((words[i >> 6u] >> (i & 63u)) & 1u) != 0u;
    }
    constexpr bool union_with(bitword_view r) noexcept {
        uint64_t d = 0u;
        for (size_t i = 0; i < words.size() && i < r.words.size(); ++i)
            d |= std::exchange(words[i], words[i] | r.words[i]) ^ words[i];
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

struct demand_edge_desc {
    uint32_t                  target_bb = 0;
    std::span<const uint32_t> actual_args{}, edge_uses{};
};
struct demand_block_desc {
    std::span<const uint32_t>         params{}, inst_defs{}, normal_uses{}, recovery_uses{};
    std::span<const demand_edge_desc> out_edges{};
};

[[nodiscard]] bool propagate_edge_demand(std::span<const demand_block_desc> blocks,
    std::span<bitword_view> demand_in, bitword_view scratch_a, bitword_view scratch_b) noexcept;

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
