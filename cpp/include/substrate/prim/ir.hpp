// SPDX-License-Identifier: MIT
#pragma once

// v16::prim 32-primitive SSA middle-end representation, typed handles, and arena graph.
// Leaks zero <Python.h>, zero <hwy/highway.h>, and zero OS headers.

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
    void_      = 0,
    bool_      = 1,
    i8         = 2,
    u8         = 3,
    i16        = 4,
    u16        = 5,
    i32        = 6,
    u32        = 7,
    i64        = 8,
    u64        = 9,
    f32        = 10,
    f64        = 11,
    obj_ref    = 12,
    exact_acc  = 13,
    span_view  = 14,
    locked_tok = 15,
};

struct any_rep {};
struct obj_ref {
    uint64_t raw = 0;
};
struct exact_acc {};
struct span_view {};
struct locked_tok {};

template <typename T>
concept scalar_val =
    std::same_as<T, bool> ||
    std::same_as<T, int8_t> || std::same_as<T, uint8_t> ||
    std::same_as<T, int16_t> || std::same_as<T, uint16_t> ||
    std::same_as<T, int32_t> || std::same_as<T, uint32_t> ||
    std::same_as<T, int64_t> || std::same_as<T, uint64_t> ||
    std::same_as<T, float> || std::same_as<T, double>;

template <typename T>
concept prim_val =
    scalar_val<T> ||
    std::same_as<T, obj_ref> ||
    std::same_as<T, exact_acc> ||
    std::same_as<T, span_view> ||
    std::same_as<T, locked_tok>;

template <typename T = any_rep>
struct val {
    uint32_t id = UINT32_MAX;
    [[nodiscard]] constexpr bool valid() const noexcept { return id != UINT32_MAX; }
    [[nodiscard]] constexpr operator val<any_rep>() const noexcept { return {id}; }
};

template <typename T>
[[nodiscard]] consteval val_rep rep_of() noexcept {
    if constexpr (std::same_as<T, void>) return val_rep::void_;
    else if constexpr (std::same_as<T, bool>) return val_rep::bool_;
    else if constexpr (std::same_as<T, int8_t>) return val_rep::i8;
    else if constexpr (std::same_as<T, uint8_t>) return val_rep::u8;
    else if constexpr (std::same_as<T, int16_t>) return val_rep::i16;
    else if constexpr (std::same_as<T, uint16_t>) return val_rep::u16;
    else if constexpr (std::same_as<T, int32_t>) return val_rep::i32;
    else if constexpr (std::same_as<T, uint32_t>) return val_rep::u32;
    else if constexpr (std::same_as<T, int64_t>) return val_rep::i64;
    else if constexpr (std::same_as<T, uint64_t>) return val_rep::u64;
    else if constexpr (std::same_as<T, float>) return val_rep::f32;
    else if constexpr (std::same_as<T, double>) return val_rep::f64;
    else if constexpr (std::same_as<T, obj_ref>) return val_rep::obj_ref;
    else if constexpr (std::same_as<T, exact_acc>) return val_rep::exact_acc;
    else if constexpr (std::same_as<T, span_view>) return val_rep::span_view;
    else if constexpr (std::same_as<T, locked_tok>) return val_rep::locked_tok;
    else static_assert(!std::same_as<T, T>, "Unsupported v16::prim representation type");
}

[[nodiscard]] constexpr bool is_scalar_rep(val_rep r) noexcept {
    const auto v = static_cast<uint8_t>(r);
    return v >= static_cast<uint8_t>(val_rep::bool_) && v <= static_cast<uint8_t>(val_rep::f64);
}

[[nodiscard]] constexpr bool is_fp_rep(val_rep r) noexcept {
    return r == val_rep::f32 || r == val_rep::f64;
}

[[nodiscard]] constexpr bool is_signed_int_rep(val_rep r) noexcept {
    return r == val_rep::i8 || r == val_rep::i16 || r == val_rep::i32 || r == val_rep::i64;
}

template <typename Fn>
decltype(auto) visit_scalar_rep(val_rep rep, Fn&& fn) {
    switch (rep) {
        case val_rep::bool_: return fn(std::type_identity<bool>{});
        case val_rep::i8:    return fn(std::type_identity<int8_t>{});
        case val_rep::u8:    return fn(std::type_identity<uint8_t>{});
        case val_rep::i16:   return fn(std::type_identity<int16_t>{});
        case val_rep::u16:   return fn(std::type_identity<uint16_t>{});
        case val_rep::i32:   return fn(std::type_identity<int32_t>{});
        case val_rep::u32:   return fn(std::type_identity<uint32_t>{});
        case val_rep::i64:   return fn(std::type_identity<int64_t>{});
        case val_rep::u64:   return fn(std::type_identity<uint64_t>{});
        case val_rep::f32:   return fn(std::type_identity<float>{});
        case val_rep::f64:   return fn(std::type_identity<double>{});
        default:             return fn(std::type_identity<int64_t>{});
    }
}

enum class prim_op : uint8_t {
#define V16_PRIM_OP(name, code, cat, is_term, is_eff) name = code,
#include "substrate/prim/ops.def"
};

inline constexpr uint8_t PRIM_OP_COUNT = 32u;
inline constexpr uint16_t PRIM_RETURN_BB = UINT16_MAX;

[[nodiscard]] constexpr const char* prim_op_name(prim_op op) noexcept {
    switch (op) {
#define V16_PRIM_OP(name, code, cat, is_term, is_eff) \
        case prim_op::name: return #name;
#include "substrate/prim/ops.def"
    }
    return "invalid_prim_op";
}

[[nodiscard]] constexpr bool is_terminator_op(prim_op op) noexcept {
    switch (op) {
#define V16_PRIM_OP(name, code, cat, is_term, is_eff) \
        case prim_op::name: return (is_term) != 0;
#include "substrate/prim/ops.def"
    }
    return false;
}

[[nodiscard]] constexpr bool op_default_has_effect(prim_op op) noexcept {
    switch (op) {
#define V16_PRIM_OP(name, code, cat, is_term, is_eff) \
        case prim_op::name: return (is_eff) != 0;
#include "substrate/prim/ops.def"
    }
    return false;
}

enum class const_kind : uint8_t {
    literal     = 0,
    block_param = 1,
    unbound     = 2,
};

enum class unary_kind : uint8_t {
    neg     = 0,
    bit_not = 1,
    abs     = 2,
    sqrt    = 3,
};

enum class binary_kind : uint8_t {
    add      = 0,
    sub      = 1,
    mul      = 2,
    div_ieee = 3,
    bit_and  = 4,
    bit_or   = 5,
    bit_xor  = 6,
    shl      = 7,
    shr      = 8,
};

enum class divmod_kind : uint8_t {
    floor_div = 0,
    floor_mod = 1,
};

enum class cmp_pred : uint8_t {
    eq  = 0,
    ne  = 1,
    lt  = 2,
    le  = 3,
    gt  = 4,
    ge  = 5,
    ult = 6,
    ule = 7,
    ugt = 8,
    uge = 9,
};

enum class cast_kind : uint8_t {
    widen_exact       = 0,
    int_to_float_ieee = 1,
    narrow_checked    = 2,
    bitcast           = 3,
};

enum class ovf_policy : uint8_t {
    wrap                 = 0,
    deopt_on_ovf         = 1,
    deopt_on_zero_or_neg = 2,
};

enum class borrow_kind : uint8_t {
    none         = 0,
    call_arg     = 1,
    pinned_const = 2,
    locked_scope = 3,
};

enum class borrow_subop : uint8_t {
    anchor         = 0,
    checked_local  = 1,
    nullable_local = 2,
};

inline constexpr uint8_t BORROW_KIND_MASK = 0x3u;

enum class mem_order : uint8_t {
    plain           = 0,
    acquire         = 1,
    release         = 2,
    volatile_locked = 3,
};

inline constexpr uint8_t MEM_ORDER_MASK = 0x3u;

enum class pure_call_eff : uint8_t {
    pure_total     = 0,
    pure_may_deopt = 1,
    frame_effect   = 2,
};

enum class epoch_rhs_kind : uint8_t {
    imm_u32 = 0,
    ssa_u64 = 1,
};

// Fixed 16-byte SSA node: 4 nodes pack into one 64-byte cache line.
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
static_assert(sizeof(prim_node) == 16, "prim_node must remain 16 bytes");

[[nodiscard]] constexpr uint32_t unpack_node_aux_u32(const prim_node& n) noexcept {
    return static_cast<uint32_t>(n.aux_id) | (static_cast<uint32_t>(n.extra_u16) << 16u);
}

constexpr void pack_node_aux_u32(prim_node& n, uint32_t v) noexcept {
    n.aux_id = static_cast<uint16_t>(v & 0xFFFFu);
    n.extra_u16 = static_cast<uint16_t>(v >> 16u);
}

[[nodiscard]] constexpr borrow_kind node_borrow_kind(const prim_node& n) noexcept {
    return static_cast<borrow_kind>(n.policy & BORROW_KIND_MASK);
}

[[nodiscard]] constexpr mem_order node_mem_order(const prim_node& n) noexcept {
    return static_cast<mem_order>(n.policy & MEM_ORDER_MASK);
}

[[nodiscard]] constexpr bool is_passthrough_borrow_pin(const prim_node& n) noexcept {
    return static_cast<prim_op>(n.op) == prim_op::borrow_pin &&
           node_borrow_kind(n) == borrow_kind::none;
}

[[nodiscard]] constexpr bool guard_epoch_has_ssa_rhs(const prim_node& n) noexcept {
    return static_cast<prim_op>(n.op) == prim_op::guard_epoch &&
           static_cast<epoch_rhs_kind>(n.subop) == epoch_rhs_kind::ssa_u64;
}

// 8-byte representation duality projection (Cranelift aegraphs-inspired, zero node bloat).
struct rep_pair {
    uint32_t boxed_id;
    uint32_t unboxed_id;
};
static_assert(sizeof(rep_pair) == 8, "rep_pair must remain 8 bytes");

enum class local_op : uint8_t {
    load           = 0,
    load_and_clear = 1,
    store          = 2,
    del            = 3,
};

inline constexpr uint8_t LOCAL_EV_NONE          = 0u;
inline constexpr uint8_t LOCAL_EV_DEFER_RELEASE = 1u;

// Cold per-block named-local event record for prim::resume_boxed (0 native instructions).
struct local_event {
    uint32_t at_prim_pc;
    uint32_t ssa_val_id;
    uint32_t bc_offset;
    int32_t  py_lineno;
    uint16_t slot_idx;
    local_op op;
    uint8_t  flags;
};
static_assert(sizeof(local_event) == 20, "local_event must remain 20 bytes");

struct cfg_edge {
    uint32_t pred_bb    = 0;
    uint8_t  branch_arm = 0;
    uint8_t  pad[3]     = {0, 0, 0};
};
static_assert(sizeof(cfg_edge) == 8, "cfg_edge must remain 8 bytes");

template <typename T>
struct pod_list {
    T*       data = nullptr;
    uint32_t size = 0;
    uint32_t cap  = 0;

    [[nodiscard]] constexpr std::span<T> span() noexcept { return {data, size}; }
    [[nodiscard]] constexpr std::span<const T> span() const noexcept { return {data, size}; }
    [[nodiscard]] constexpr bool empty() const noexcept { return size == 0; }

    [[nodiscard]] bool push(substrate::compile_arena& arena, const T& v) noexcept {
        if (size == cap) {
            const uint32_t next_cap = (cap == 0u) ? 4u : (cap * 2u);
            if (next_cap <= cap) {
                arena.mark_oom();
                return false;
            }
            auto buf = arena.alloc_array<T>(next_cap);
            if (buf.empty()) return false;
            if (size > 0u) std::memcpy(buf.data(), data, size * sizeof(T));
            data = buf.data();
            cap = next_cap;
        }
        data[size] = v;
        size += 1u;
        return true;
    }

    void erase_at(uint32_t idx) noexcept {
        if (idx >= size) return;
        for (uint32_t i = idx + 1u; i < size; i += 1u) {
            data[i - 1u] = data[i];
        }
        size -= 1u;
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
static_assert(std::is_trivially_copyable_v<prim_block>, "prim_block must stay trivially copyable");

struct prim_graph {
    substrate::compile_arena*             arena = nullptr;
    substrate::arena_vec<prim_node>       nodes;
    substrate::arena_vec<prim_loc>        locs;
    substrate::arena_vec<val_slot>        consts;
    substrate::arena_vec<val_rep>         const_reps;
    substrate::arena_vec<prim_block>      blocks;
    substrate::arena_vec<uint32_t>        arg_pool;
    substrate::arena_vec<rep_pair>        rep_pairs;
    substrate::arena_vec<local_event>     local_events;
    substrate::arena_vec<cutpoint_desc>   cutpoints;
    substrate::arena_vec<uint8_t>         slot_map_bytes;
    substrate::arena_vec<exc_range>       exc_ranges;
    substrate::arena_vec<uint32_t>        opt_to_resume_pc;
    bool                                  is_frozen   = false;
    uint16_t                              local_count = 0;
    uint16_t                              virt_count  = 0;

    prim_graph() noexcept = default;

    explicit prim_graph(substrate::compile_arena& a, uint16_t locals = 0) noexcept
        : arena(&a),
          nodes(a),
          locs(a),
          consts(a),
          const_reps(a),
          blocks(a),
          arg_pool(a),
          rep_pairs(a),
          local_events(a),
          cutpoints(a),
          slot_map_bytes(a),
          exc_ranges(a),
          opt_to_resume_pc(a),
          local_count(locals) {}

    [[nodiscard]] bool oom() const noexcept {
        return !is_frozen && (arena == nullptr || arena->oom());
    }

    [[nodiscard]] bool ensure_block(uint32_t bb_id) noexcept {
        if (is_frozen || oom()) return false;
        if (bb_id < blocks.size()) return true;
        if (bb_id >= UINT16_MAX) {
            arena->mark_oom();
            return false;
        }
        return blocks.resize(static_cast<size_t>(bb_id) + 1u, prim_block{});
    }

    [[nodiscard]] uint32_t add_node(const prim_node& n, prim_loc loc) noexcept {
        if (is_frozen || oom()) return UINT32_MAX;
        if (nodes.size() >= UINT32_MAX - 1u) {
            arena->mark_oom();
            return UINT32_MAX;
        }
        const auto id = static_cast<uint32_t>(nodes.size());
        if (!nodes.push_back(n) || !locs.push_back(loc) ||
            (!opt_to_resume_pc.empty() && !opt_to_resume_pc.push_back(UINT32_MAX))) {
            return UINT32_MAX;
        }
        return id;
    }

    [[nodiscard]] uint32_t emit_inst(uint32_t bb_id, const prim_node& n, prim_loc loc) noexcept {
        if (is_frozen || !ensure_block(bb_id)) return UINT32_MAX;
        const uint32_t id = add_node(n, loc);
        if (id == UINT32_MAX) return UINT32_MAX;
        auto& bb = blocks[bb_id];
        if (!bb.insts.push(*arena, id)) return UINT32_MAX;
        uint32_t k = bb.ev_end;
        while (k > bb.ev_begin && local_events[k - 1u].at_prim_pc == UINT32_MAX) {
            local_events[k - 1u].at_prim_pc = id;
            k -= 1u;
        }
        return id;
    }

    [[nodiscard]] uint32_t insert_before_term(uint32_t bb_id,
                                              const prim_node& n,
                                              prim_loc loc) noexcept {
        if (is_frozen || !ensure_block(bb_id)) return UINT32_MAX;
        const uint32_t id = add_node(n, loc);
        if (id == UINT32_MAX) return UINT32_MAX;
        auto& insts = blocks[bb_id].insts;
        if (insts.empty() ||
            !is_terminator_op(static_cast<prim_op>(nodes[insts.data[insts.size - 1u]].op))) {
            if (!insts.push(*arena, id)) return UINT32_MAX;
            return id;
        }
        const uint32_t term_id = insts.data[insts.size - 1u];
        insts.data[insts.size - 1u] = id;
        if (!insts.push(*arena, term_id)) return UINT32_MAX;
        return id;
    }

    [[nodiscard]] uint32_t append_args(std::span<const uint32_t> ids) noexcept {
        if (is_frozen || oom()) return 0u;
        const auto start = static_cast<uint32_t>(arg_pool.size());
        if (!ids.empty() && !arg_pool.append(ids.data(), ids.size())) return 0u;
        return start;
    }

    [[nodiscard]] std::span<const uint32_t> node_args(uint32_t start,
                                                      uint16_t count) const noexcept {
        if (static_cast<size_t>(start) + count > arg_pool.size()) return {};
        return {arg_pool.data() + start, count};
    }

    [[nodiscard]] std::span<const uint32_t> extra_args_of(
        const prim_node& n, bool* out_valid = nullptr) const noexcept {
        const auto op = static_cast<prim_op>(n.op);
        const bool lhs_p = (op == prim_op::alloc_virt || op == prim_op::stream_kernel);
        const bool rhs_p = (op == prim_op::store_indexed || op == prim_op::commit_virt ||
            op == prim_op::call_direct || op == prim_op::call_frame_pure ||
            op == prim_op::store_field || op == prim_op::load_indexed);
        if (!lhs_p && !rhs_p) {
            if (out_valid != nullptr) *out_valid = true;
            return {};
        }
        const bool min_ok = (op != prim_op::store_indexed || n.extra_u16 >= 2u);
        const auto sp = (n.extra_u16 == 0u) ? std::span<const uint32_t>{}
                                            : node_args(lhs_p ? n.lhs : n.rhs, n.extra_u16);
        if (out_valid != nullptr) *out_valid = min_ok && (sp.size() == n.extra_u16);
        return min_ok ? sp : std::span<const uint32_t>{};
    }

    [[nodiscard]] uint32_t stored_val_id(const prim_node& n) const noexcept {
        const auto op = static_cast<prim_op>(n.op);
        const auto sp = extra_args_of(n);
        if (op == prim_op::store_field)
            return (n.extra_u16 == 0u) ? n.rhs : (!sp.empty() ? sp[0] : UINT32_MAX);
        return (op == prim_op::store_indexed && sp.size() >= 2u) ? sp[1] : UINT32_MAX;
    }

    [[nodiscard]] std::span<const uint32_t> edge_args(uint32_t bb_id,
                                                      uint8_t arm = 0) const noexcept {
        if (bb_id >= blocks.size() || arm > 1u) return {};
        return blocks[bb_id].edge_args[arm].span();
    }

    [[nodiscard]] uint32_t intern_const(const val_slot& slot, val_rep rep) noexcept {
        if (is_frozen || oom()) return 0u;
        for (size_t i = 0; i < consts.size(); i += 1u) {
            if (const_reps[i] == rep &&
                std::memcmp(&consts[i], &slot, sizeof(val_slot)) == 0) {
                return static_cast<uint32_t>(i);
            }
        }
        const auto idx = static_cast<uint32_t>(consts.size());
        if (!consts.push_back(slot) || !const_reps.push_back(rep)) return 0u;
        return idx;
    }

    [[nodiscard]] uint32_t split_branch_edge(uint32_t pred_bb,
                                             uint8_t arm,
                                             uint32_t succ_bb) noexcept {
        if (is_frozen || oom() || pred_bb >= blocks.size() || arm > 1u
            || blocks[pred_bb].insts.empty()) {
            return UINT32_MAX;
        }
        const uint32_t term_id = blocks[pred_bb].insts.data[blocks[pred_bb].insts.size - 1u];
        if (static_cast<prim_op>(nodes[term_id].op) != prim_op::region_branch) return pred_bb;
        const prim_loc term_loc = locs[term_id];
        const auto tramp_bb = static_cast<uint32_t>(blocks.size());
        if (tramp_bb >= PRIM_RETURN_BB || !ensure_block(tramp_bb)) {
            if (arena != nullptr) arena->mark_oom();
            return UINT32_MAX;
        }
        const auto orig_ea = blocks[pred_bb].edge_args[arm];
        blocks[tramp_bb].ev_begin = blocks[tramp_bb].ev_end =
            static_cast<uint32_t>(local_events.size());
        if (!blocks[tramp_bb].in_edges.push(*arena, cfg_edge{pred_bb, arm})) return UINT32_MAX;
        prim_node rj{};
        rj.op = static_cast<uint8_t>(prim_op::region_jump);
        rj.rep = val_rep::void_;
        rj.aux_id = static_cast<uint16_t>(succ_bb);
        rj.extra_u16 = static_cast<uint16_t>(orig_ea.size);
        rj.rhs = tramp_bb;
        if (emit_inst(tramp_bb, rj, term_loc) == UINT32_MAX) {
            blocks[tramp_bb].in_edges = {};
            return UINT32_MAX;
        }
        auto& tramp = blocks[tramp_bb];
        tramp.flags = PRIM_BB_SEALED;
        tramp.edge_args[0] = blocks[pred_bb].edge_args[arm];
        blocks[pred_bb].edge_args[arm] = {};
        if (arm == 0u) nodes[term_id].aux_id = static_cast<uint16_t>(tramp_bb);
        else nodes[term_id].extra_u16 = static_cast<uint16_t>(tramp_bb);
        if (succ_bb != PRIM_RETURN_BB && succ_bb < blocks.size()) {
            for (cfg_edge& ie : blocks[succ_bb].in_edges.span()) {
                if (ie.pred_bb == pred_bb && ie.branch_arm == arm) {
                    ie = cfg_edge{tramp_bb, 0u};
                    break;
                }
            }
        }
        return tramp_bb;
    }
};

} // namespace v16::prim
