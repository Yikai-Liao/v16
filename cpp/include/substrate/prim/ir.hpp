// SPDX-License-Identifier: MIT
#pragma once

// v16::prim 32-primitive SSA middle-end representation, typed handles, and arena graph.

#include <array>
#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <type_traits>

#include "substrate/abi.hpp"
#include "substrate/debug.hpp"
#include "substrate/runtime/arena.hpp"

namespace v16::prim {

enum class val_rep : uint8_t {
    void_,
    bool_,
    i8,
    u8,
    i16,
    u16,
    i32,
    u32,
    i64,
    u64,
    f32,
    f64,
    obj_ref,
    exact_acc,
    span_view,
    locked_tok
};

struct any_rep {};
struct obj_ref {
    uint64_t raw = 0;
};
struct exact_acc {};
struct span_view {};
struct locked_tok {};

template<typename T>
concept scalar_val
    = std::same_as<T, bool> || std::same_as<T, int8_t> || std::same_as<T, uint8_t>
      || std::same_as<T, int16_t> || std::same_as<T, uint16_t> || std::same_as<T, int32_t>
      || std::same_as<T, uint32_t> || std::same_as<T, int64_t> || std::same_as<T, uint64_t>
      || std::same_as<T, float> || std::same_as<T, double>;

template<typename T>
concept prim_val = scalar_val<T> || std::same_as<T, obj_ref> || std::same_as<T, exact_acc>
                   || std::same_as<T, span_view> || std::same_as<T, locked_tok>;

template<typename T = any_rep>
struct val {
    uint32_t                     id = UINT32_MAX;
    [[nodiscard]] constexpr bool valid() const noexcept { return id != UINT32_MAX; }
    [[nodiscard]] constexpr      operator val<any_rep>() const noexcept { return {id}; }
};

/// Map C++ scalar or token tag type to val_rep at compile time.
template<typename T>
[[nodiscard]] consteval val_rep rep_of() noexcept {
    if constexpr (std::same_as<T, void>) return val_rep::void_;
    if constexpr (std::same_as<T, bool>) return val_rep::bool_;
    if constexpr (std::same_as<T, int8_t>) return val_rep::i8;
    if constexpr (std::same_as<T, uint8_t>) return val_rep::u8;
    if constexpr (std::same_as<T, int16_t>) return val_rep::i16;
    if constexpr (std::same_as<T, uint16_t>) return val_rep::u16;
    if constexpr (std::same_as<T, int32_t>) return val_rep::i32;
    if constexpr (std::same_as<T, uint32_t>) return val_rep::u32;
    if constexpr (std::same_as<T, int64_t>) return val_rep::i64;
    if constexpr (std::same_as<T, uint64_t>) return val_rep::u64;
    if constexpr (std::same_as<T, float>) return val_rep::f32;
    if constexpr (std::same_as<T, double>) return val_rep::f64;
    if constexpr (std::same_as<T, obj_ref>) return val_rep::obj_ref;
    if constexpr (std::same_as<T, exact_acc>) return val_rep::exact_acc;
    if constexpr (std::same_as<T, span_view>) return val_rep::span_view;
    if constexpr (std::same_as<T, locked_tok>) return val_rep::locked_tok;
}

[[nodiscard]] constexpr bool is_scalar_rep(val_rep r) noexcept {
    return uint8_t(r) >= uint8_t(val_rep::bool_) && uint8_t(r) <= uint8_t(val_rep::f64);
}
[[nodiscard]] constexpr bool is_fp_rep(val_rep r) noexcept {
    return r == val_rep::f32 || r == val_rep::f64;
}
[[nodiscard]] constexpr bool is_signed_int_rep(val_rep r) noexcept {
    return r == val_rep::i8 || r == val_rep::i16 || r == val_rep::i32 || r == val_rep::i64;
}

/// Dispatch fn with std::type_identity<T> matching scalar val_rep.
template<typename Fn>
decltype(auto) visit_scalar_rep(val_rep rep, Fn&& fn) {
    switch (rep) {
    case val_rep::bool_: return fn(std::type_identity<bool>{});
    case val_rep::i8: return fn(std::type_identity<int8_t>{});
    case val_rep::u8: return fn(std::type_identity<uint8_t>{});
    case val_rep::i16: return fn(std::type_identity<int16_t>{});
    case val_rep::u16: return fn(std::type_identity<uint16_t>{});
    case val_rep::i32: return fn(std::type_identity<int32_t>{});
    case val_rep::u32: return fn(std::type_identity<uint32_t>{});
    case val_rep::i64: return fn(std::type_identity<int64_t>{});
    case val_rep::u64: return fn(std::type_identity<uint64_t>{});
    case val_rep::f32: return fn(std::type_identity<float>{});
    case val_rep::f64: return fn(std::type_identity<double>{});
    default: return fn(std::type_identity<int64_t>{});
    }
}

enum class prim_op : uint8_t {
#define V16_PRIM_OP(name, code, cat, is_term, is_eff) name = code,
#include "substrate/prim/ops.def"
};

inline constexpr uint8_t  PRIM_OP_COUNT  = 32u;
inline constexpr uint16_t PRIM_RETURN_BB = UINT16_MAX;

struct prim_op_info {
    const char* name;
    bool        is_term;
    bool        is_eff;
};

inline constexpr auto K_PRIM_OP_INFO = []() constexpr {
    std::array<prim_op_info, PRIM_OP_COUNT> t{};
#define V16_PRIM_OP(name, code, cat, is_term, is_eff) \
    t[code] = {#name, (is_term) != 0, (is_eff) != 0};
#include "substrate/prim/ops.def"
    return t;
}();

[[nodiscard]] constexpr const char* prim_op_name(prim_op op) noexcept {
    const auto i = uint8_t(op);
    return (i < PRIM_OP_COUNT && K_PRIM_OP_INFO[i].name) ? K_PRIM_OP_INFO[i].name :
                                                           "invalid_prim_op";
}
[[nodiscard]] constexpr bool is_terminator_op(prim_op op) noexcept {
    return uint8_t(op) < PRIM_OP_COUNT && K_PRIM_OP_INFO[uint8_t(op)].is_term;
}
[[nodiscard]] constexpr bool op_default_has_effect(prim_op op) noexcept {
    return uint8_t(op) < PRIM_OP_COUNT && K_PRIM_OP_INFO[uint8_t(op)].is_eff;
}

enum class const_kind : uint8_t { literal = 0, block_param = 1, unbound = 2 };
enum class unary_kind : uint8_t { neg = 0, bit_not = 1, abs = 2, sqrt = 3 };
enum class binary_kind : uint8_t { add, sub, mul, div_ieee, bit_and, bit_or, bit_xor, shl, shr };
enum class divmod_kind : uint8_t { floor_div = 0, floor_mod = 1 };
enum class cmp_pred : uint8_t { eq, ne, lt, le, gt, ge, ult, ule, ugt, uge };
enum class cast_kind : uint8_t { widen_exact, int_to_float_ieee, narrow_checked, bitcast };
enum class ovf_policy : uint8_t { wrap = 0, deopt_on_ovf = 1, deopt_on_zero_or_neg = 2 };
enum class borrow_kind : uint8_t { none = 0, call_arg = 1, pinned_const = 2, locked_scope = 3 };
enum class borrow_subop : uint8_t { anchor = 0, checked_local = 1, nullable_local = 2 };
inline constexpr uint8_t BORROW_KIND_MASK = 0x3u;
enum class mem_order : uint8_t { plain = 0, acquire = 1, release = 2, volatile_locked = 3 };
inline constexpr uint8_t MEM_ORDER_MASK = 0x3u;
enum class pure_call_eff : uint8_t { pure_total = 0, pure_may_deopt = 1, frame_effect = 2 };
enum class epoch_rhs_kind : uint8_t { imm_u32 = 0, ssa_u64 = 1 };

struct alignas(16) prim_node {
    uint8_t  op;
    val_rep  rep;
    uint8_t  subop;
    uint8_t  policy;
    uint16_t aux_id;
    uint16_t extra_u16;
    uint32_t lhs;
    uint32_t rhs;
};
static_assert(sizeof(prim_node) == 16);

[[nodiscard]] constexpr uint32_t unpack_node_aux_u32(const prim_node& n) noexcept {
    return uint32_t(n.aux_id) | (uint32_t(n.extra_u16) << 16u);
}
constexpr void pack_node_aux_u32(prim_node& n, uint32_t v) noexcept {
    n.aux_id    = uint16_t(v & 0xFFFFu);
    n.extra_u16 = uint16_t(v >> 16u);
}
[[nodiscard]] constexpr borrow_kind node_borrow_kind(const prim_node& n) noexcept {
    return static_cast<borrow_kind>(n.policy & BORROW_KIND_MASK);
}
[[nodiscard]] constexpr mem_order node_mem_order(const prim_node& n) noexcept {
    return static_cast<mem_order>(n.policy & MEM_ORDER_MASK);
}
[[nodiscard]] constexpr bool is_passthrough_borrow_pin(const prim_node& n) noexcept {
    return prim_op(n.op) == prim_op::borrow_pin && node_borrow_kind(n) == borrow_kind::none;
}
[[nodiscard]] constexpr bool guard_epoch_has_ssa_rhs(const prim_node& n) noexcept {
    return prim_op(n.op) == prim_op::guard_epoch
           && epoch_rhs_kind(n.subop) == epoch_rhs_kind::ssa_u64;
}

struct rep_pair {
    uint32_t boxed_id;
    uint32_t unboxed_id;
};
static_assert(sizeof(rep_pair) == 8);

enum class local_op : uint8_t { load = 0, load_and_clear = 1, store = 2, del = 3 };
inline constexpr uint8_t LOCAL_EV_NONE          = 0u;
inline constexpr uint8_t LOCAL_EV_DEFER_RELEASE = 1u;

struct local_event {
    uint32_t at_prim_pc;
    uint32_t ssa_val_id;
    uint32_t bc_offset;
    int32_t  py_lineno;
    uint16_t slot_idx;
    local_op op;
    uint8_t  flags;
};
static_assert(sizeof(local_event) == 20);

struct cfg_edge {
    uint32_t pred_bb    = 0;
    uint8_t  branch_arm = 0;
    uint8_t  pad[3]{};
};
static_assert(sizeof(cfg_edge) == 8);

template<typename T>
struct pod_list {
    T*       data = nullptr;
    uint32_t size = 0;
    uint32_t cap  = 0;

    [[nodiscard]] constexpr std::span<T>       span() noexcept { return {data, size}; }
    [[nodiscard]] constexpr std::span<const T> span() const noexcept { return {data, size}; }
    [[nodiscard]] constexpr bool               empty() const noexcept { return size == 0; }

    [[nodiscard]] bool push(substrate::compile_arena& arena, const T& v) noexcept {
        if (size == cap) {
            const uint32_t next = cap == 0u ? 4u : cap * 2u;
            if (next <= cap) return arena.mark_oom(), false;
            auto buf = arena.alloc_array<T>(next);
            if (buf.empty()) return false;
            if (size > 0u) std::memcpy(buf.data(), data, size * sizeof(T));
            data = buf.data();
            cap  = next;
        }
        return data[size++] = v, true;
    }

    void erase_at(uint32_t idx) noexcept {
        if (idx >= size) return;
        for (uint32_t i = idx + 1u; i < size; ++i) data[i - 1u] = data[i];
        --size;
    }
};

inline constexpr uint16_t PRIM_BB_SEALED   = 1u << 0;
inline constexpr uint16_t PRIM_BB_LOOP_HDR = 1u << 1;

struct prim_block {
    pod_list<uint32_t> params{};
    pod_list<uint32_t> insts{};
    pod_list<cfg_edge> in_edges{};
    pod_list<uint32_t> edge_args[2]{};
    uint32_t           ev_begin    = 0;
    uint32_t           ev_end      = 0;
    uint16_t           flags       = 0;
    uint16_t           host_act_id = UINT16_MAX;
};
static_assert(std::is_trivially_copyable_v<prim_block>);

struct prim_graph {
    substrate::compile_arena*           arena = nullptr;
    substrate::arena_vec<prim_node>     nodes;
    substrate::arena_vec<prim_loc>      locs;
    substrate::arena_vec<val_slot>      consts;
    substrate::arena_vec<val_rep>       const_reps;
    substrate::arena_vec<prim_block>    blocks;
    substrate::arena_vec<uint32_t>      arg_pool;
    substrate::arena_vec<rep_pair>      rep_pairs;
    substrate::arena_vec<local_event>   local_events;
    substrate::arena_vec<cutpoint_desc> cutpoints;
    substrate::arena_vec<uint8_t>       slot_map_bytes;
    substrate::arena_vec<exc_range>     exc_ranges;
    substrate::arena_vec<uint32_t>      opt_to_resume_pc;
    bool                                is_frozen   = false;
    uint16_t                            local_count = 0;
    uint16_t                            virt_count  = 0;

    prim_graph() noexcept = default;
    explicit prim_graph(substrate::compile_arena& a, uint16_t locals = 0) noexcept :
        arena(&a), nodes(a), locs(a), consts(a), const_reps(a), blocks(a), arg_pool(a),
        rep_pairs(a), local_events(a), cutpoints(a), slot_map_bytes(a), exc_ranges(a),
        opt_to_resume_pc(a), local_count(locals) {}

    [[nodiscard]] bool oom() const noexcept { return !is_frozen && (!arena || arena->oom()); }

    [[nodiscard]] bool ensure_block(uint32_t bb) noexcept {
        if (is_frozen || oom()) return false;
        if (bb < blocks.size()) return true;
        return bb < UINT16_MAX ? blocks.resize(size_t(bb) + 1u, prim_block{}) :
                                 (arena->mark_oom(), false);
    }

    [[nodiscard]] uint32_t add_node(const prim_node& n, prim_loc loc) noexcept {
        if (is_frozen || oom() || nodes.size() >= UINT32_MAX - 1u) {
            if (!is_frozen && arena) arena->mark_oom();
            return UINT32_MAX;
        }
        const auto id = static_cast<uint32_t>(nodes.size());
        if (!nodes.push_back(n) || !locs.push_back(loc)) return UINT32_MAX;
        if (!opt_to_resume_pc.empty() && !opt_to_resume_pc.push_back(UINT32_MAX)) return UINT32_MAX;
        return id;
    }

    [[nodiscard]] uint32_t emit_inst(uint32_t bb_id, const prim_node& n, prim_loc loc) noexcept {
        if (is_frozen || !ensure_block(bb_id)) return UINT32_MAX;
        const uint32_t id = add_node(n, loc);
        if (id == UINT32_MAX || !blocks[bb_id].insts.push(*arena, id)) return UINT32_MAX;
        auto& bb = blocks[bb_id];
        for (uint32_t k = bb.ev_end;
             k > bb.ev_begin && local_events[k - 1u].at_prim_pc == UINT32_MAX;
             --k)
            local_events[k - 1u].at_prim_pc = id;
        return id;
    }

    [[nodiscard]] uint32_t insert_before_term(
        uint32_t bb_id, const prim_node& n, prim_loc loc
    ) noexcept {
        if (is_frozen || !ensure_block(bb_id)) return UINT32_MAX;
        const uint32_t id = add_node(n, loc);
        if (id == UINT32_MAX) return UINT32_MAX;
        auto& is = blocks[bb_id].insts;
        if (is.empty() || !is_terminator_op(prim_op(nodes[is.data[is.size - 1u]].op)))
            return is.push(*arena, id) ? id : UINT32_MAX;
        const uint32_t term   = is.data[is.size - 1u];
        is.data[is.size - 1u] = id;
        return is.push(*arena, term) ? id : UINT32_MAX;
    }

    [[nodiscard]] uint32_t append_args(std::span<const uint32_t> ids) noexcept {
        if (is_frozen || oom()) return 0u;
        const auto start = static_cast<uint32_t>(arg_pool.size());
        return (!ids.empty() && !arg_pool.append(ids.data(), ids.size())) ? 0u : start;
    }

    [[nodiscard]] std::span<const uint32_t> node_args(uint32_t off, uint16_t cnt) const noexcept {
        return size_t(off) + cnt <= arg_pool.size() ?
                   std::span<const uint32_t>{arg_pool.data() + off, cnt} :
                   std::span<const uint32_t>{};
    }

    [[nodiscard]] std::span<const uint32_t> extra_args_of(
        const prim_node& n, bool* ok = nullptr
    ) const noexcept {
        const auto op = prim_op(n.op);
        const bool lp = op == prim_op::alloc_virt || op == prim_op::stream_kernel;
        const bool rp = op == prim_op::store_indexed || op == prim_op::commit_virt
                        || op == prim_op::call_direct || op == prim_op::call_frame_pure
                        || op == prim_op::store_field || op == prim_op::load_indexed;
        if (!lp && !rp) {
            if (ok) *ok = true;
            return {};
        }
        const bool min_ok = op != prim_op::store_indexed || n.extra_u16 >= 2u;
        const auto sp     = n.extra_u16 ? node_args(lp ? n.lhs : n.rhs, n.extra_u16) :
                                          std::span<const uint32_t>{};
        if (ok) *ok = min_ok && sp.size() == n.extra_u16;
        return min_ok ? sp : std::span<const uint32_t>{};
    }

    [[nodiscard]] uint32_t stored_val_id(const prim_node& n) const noexcept {
        const auto op = prim_op(n.op);
        const auto sp = extra_args_of(n);
        if (op == prim_op::store_field)
            return n.extra_u16 == 0u ? n.rhs : (sp.empty() ? UINT32_MAX : sp[0]);
        return (op == prim_op::store_indexed && sp.size() >= 2u) ? sp[1] : UINT32_MAX;
    }

    [[nodiscard]] std::span<const uint32_t> edge_args(uint32_t bb, uint8_t arm = 0) const noexcept {
        return (bb < blocks.size() && arm <= 1u) ? blocks[bb].edge_args[arm].span() :
                                                   std::span<const uint32_t>{};
    }

    [[nodiscard]] uint32_t intern_const(const val_slot& slot, val_rep rep) noexcept {
        if (is_frozen || oom()) return 0u;
        for (size_t i = 0; i < consts.size(); ++i)
            if (const_reps[i] == rep && std::memcmp(&consts[i], &slot, sizeof(slot)) == 0)
                return static_cast<uint32_t>(i);
        const auto idx = static_cast<uint32_t>(consts.size());
        return (consts.push_back(slot) && const_reps.push_back(rep)) ? idx : 0u;
    }

    [[nodiscard]] uint32_t split_branch_edge(uint32_t pred, uint8_t arm, uint32_t succ) noexcept {
        if (is_frozen || oom() || pred >= blocks.size() || arm > 1u || blocks[pred].insts.empty())
            return UINT32_MAX;
        const uint32_t tid = blocks[pred].insts.data[blocks[pred].insts.size - 1u];
        if (prim_op(nodes[tid].op) != prim_op::region_branch) return pred;
        const auto tb = static_cast<uint32_t>(blocks.size());
        if (tb >= PRIM_RETURN_BB || !ensure_block(tb)) {
            if (arena) arena->mark_oom();
            return UINT32_MAX;
        }
        const auto ea       = blocks[pred].edge_args[arm];
        blocks[tb].ev_begin = blocks[tb].ev_end = uint32_t(local_events.size());
        if (!blocks[tb].in_edges.push(*arena, cfg_edge{pred, arm})) return UINT32_MAX;
        const prim_node rj{
            uint8_t(prim_op::region_jump),
            val_rep::void_,
            0,
            0,
            uint16_t(succ),
            uint16_t(ea.size),
            0,
            tb
        };
        if (emit_inst(tb, rj, locs[tid]) == UINT32_MAX) return blocks[tb].in_edges = {}, UINT32_MAX;
        blocks[tb].flags                                       = PRIM_BB_SEALED;
        blocks[tb].edge_args[0]                                = ea;
        blocks[pred].edge_args[arm]                            = {};
        (arm == 0u ? nodes[tid].aux_id : nodes[tid].extra_u16) = uint16_t(tb);
        if (succ != PRIM_RETURN_BB && succ < blocks.size()) {
            for (cfg_edge& ie : blocks[succ].in_edges.span()) {
                if (ie.pred_bb == pred && ie.branch_arm == arm) {
                    ie = cfg_edge{tb, 0u};
                    break;
                }
            }
        }
        return tb;
    }
};

}   // namespace v16::prim
