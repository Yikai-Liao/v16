// SPDX-License-Identifier: MIT
#pragma once

/**
 * Compact `CompileArena`-allocated Block-Arg CFG SSA IR (`MidSsa`) for V16.
 *
 * Hides:
 *   - Single-source `MidOp` + Julia 8-bit `EffectMask` metadata from `mid_ops.def`;
 *   - 32 B `MidBlock` (block params instead of Phi nodes), 16 B `MidInst` (`INVALID_VAL = 0`,
 *     `uint16_t bc_pc` only), and 8 B `ValMeta` (`RepKind x OwnKind`);
 *   - Arena-backed pools for constants, types, virtual schemas, polymorphic dispatch tables,
 *     vector kernel plans, exception ranges, and SafeJIT cold-exit telemetry;
 *   - Pass entry points for 3-in-1 optimization (`mid_bbv_opt`, `mid_loop_ver`, `mid_sroa_tile`),
 *     late refcount insertion (`mid_refcount`), and Dual-ISA lowering (`mid_lower`).
 *
 * Caller contract:
 *   All IR objects live strictly inside the `v16::substrate::CompileArena` passed to `MidGraph`.
 *   Never hold pointers into `MidGraph` after its enclosing `dct8::lexical_scope` exits.
 *
 * Failure semantics:
 *   All IR mutators are `noexcept`; arena exhaustion latches `arena.oom()` and aborts compilation
 *   cleanly with fallback to stock CPython execution.
 */

#ifndef PY_SSIZE_T_CLEAN
#define PY_SSIZE_T_CLEAN
#endif
#include <Python.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <new>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include "substrate/compile_arena.hpp"
#include "substrate/external_span_view.hpp"
#include "substrate/mach_ir.hpp"
#include "v16/flat_ssa.hpp"

namespace v16 {

namespace mid_eff {
inline constexpr uint8_t EFF_NONE           = 0u;
inline constexpr uint8_t EFF_READ_HEAP      = 1u << 0;
inline constexpr uint8_t EFF_WRITE_HEAP     = 1u << 1;
inline constexpr uint8_t EFF_MUTATES_BUF    = 1u << 2;
inline constexpr uint8_t EFF_MAY_RAISE      = 1u << 3;
inline constexpr uint8_t EFF_MAY_REENTER_PY = 1u << 4;
inline constexpr uint8_t EFF_ALLOC          = 1u << 5;
inline constexpr uint8_t EFF_BARRIER        = 1u << 6;

[[nodiscard]] constexpr bool has_observable_side_effect(uint8_t mask) noexcept {
    return (mask & (EFF_WRITE_HEAP | EFF_MUTATES_BUF | EFF_MAY_REENTER_PY)) != 0u;
}
[[nodiscard]] constexpr bool invalidates_heap_loads(uint8_t mask) noexcept {
    return (mask & (EFF_WRITE_HEAP | EFF_MUTATES_BUF | EFF_MAY_REENTER_PY | EFF_BARRIER)) != 0u;
}
} // namespace mid_eff

namespace mid_flags {
inline constexpr uint16_t MOF_NONE        = 0u;
inline constexpr uint16_t MOF_TERMINATOR  = 1u << 0;
inline constexpr uint16_t MOF_PURE        = 1u << 1;
inline constexpr uint16_t MOF_COMMUTATIVE = 1u << 2;
inline constexpr uint16_t MOF_GUARD       = 1u << 3;
inline constexpr uint16_t MOF_CALL        = 1u << 4;
inline constexpr uint16_t MOF_BRANCH      = 1u << 5;
inline constexpr uint16_t MOF_RC_OP       = 1u << 6;
inline constexpr uint16_t MOF_VEC_OP      = 1u << 7;
inline constexpr uint16_t MOF_ESCAPE_SINK = 1u << 8;
inline constexpr uint16_t MOF_HAS_RESULT  = 1u << 9;
} // namespace mid_flags

enum class MidOp : uint8_t {
#define MID_OP(Name, Eff, Flags) Name,
#include "mid_ops.def"
#undef MID_OP
};

struct MidOpDesc {
    std::string_view name;
    uint8_t effect_mask;
    uint16_t flags;
};

namespace detail {
constexpr auto build_mid_op_table() noexcept {
    using namespace v16::mid_eff;
    using namespace v16::mid_flags;
    return std::to_array<MidOpDesc>({
#define MID_OP(Name, Eff, Flags)                                                     \
    MidOpDesc{#Name, static_cast<uint8_t>(Eff), static_cast<uint16_t>(Flags)},
#include "mid_ops.def"
#undef MID_OP
    });
}
} // namespace detail

inline constexpr auto K_MID_OP_TABLE = detail::build_mid_op_table();
inline constexpr size_t K_MID_OP_COUNT = K_MID_OP_TABLE.size();
static_assert(K_MID_OP_COUNT <= 255u, "MidOp must fit in uint8_t");

[[nodiscard]] constexpr const MidOpDesc& mid_op_desc(MidOp op) noexcept {
    return K_MID_OP_TABLE[static_cast<uint8_t>(op)];
}
[[nodiscard]] constexpr uint8_t mid_op_effects(MidOp op) noexcept {
    return K_MID_OP_TABLE[static_cast<uint8_t>(op)].effect_mask;
}
[[nodiscard]] constexpr uint16_t mid_op_flags(MidOp op) noexcept {
    return K_MID_OP_TABLE[static_cast<uint8_t>(op)].flags;
}
[[nodiscard]] constexpr std::string_view mid_op_name(MidOp op) noexcept {
    const size_t idx = static_cast<size_t>(op);
    return (idx < K_MID_OP_COUNT) ? K_MID_OP_TABLE[idx].name : std::string_view{"<invalid>"};
}
[[nodiscard]] constexpr bool mid_op_is_terminator(MidOp op) noexcept {
    return (mid_op_flags(op) & mid_flags::MOF_TERMINATOR) != 0u;
}
[[nodiscard]] constexpr bool mid_op_is_pure(MidOp op) noexcept {
    return mid_op_effects(op) == mid_eff::EFF_NONE && (mid_op_flags(op) & mid_flags::MOF_PURE) != 0u;
}

using ValId = uint16_t;
using BlockId = uint32_t;
inline constexpr ValId INVALID_VAL = 0u;
inline constexpr BlockId INVALID_BLOCK = 0xFFFFFFFFu;
inline constexpr uint16_t REF_BIAS = 0x8000u;

enum class RepKind : uint8_t {
    Void = 0,
    Int64 = 1,
    Float64 = 2,
    Bool = 3,
    PyObj = 4,
    Ptr = 5,
    Span = 6,
    VirtualObj = 7,
    VirtualTuple = 8,
    LocalDict = 9,
};

enum class OwnKind : uint8_t {
    Unboxed = 0,
    Immortal = 1,
    BorrowedRoot = 2,
    BorrowedHeap = 3,
    Owned = 4,
};

namespace val_flags {
inline constexpr uint8_t VF_NONE              = 0u;
inline constexpr uint8_t VF_NULLABLE          = 1u << 0;
inline constexpr uint8_t VF_NON_NULL          = 1u << 1;
inline constexpr uint8_t VF_NO_REENTER_DEALLOC = 1u << 2;
inline constexpr uint8_t VF_EXACT_TYPE        = 1u << 3;
inline constexpr uint8_t VF_PROVEN_SCHEMA     = 1u << 4;
inline constexpr uint8_t VF_CONST_VAL         = 1u << 5;
inline constexpr uint8_t VF_VIRTUAL_ESCAPED   = 1u << 6;
inline constexpr uint8_t VF_PARAM_ROOT        = 1u << 7;
} // namespace val_flags

namespace block_flags {
inline constexpr uint8_t BF_NONE        = 0u;
inline constexpr uint8_t BF_LOOP_HEADER = 1u << 0;
inline constexpr uint8_t BF_COLD        = 1u << 1;
inline constexpr uint8_t BF_DEAD        = 1u << 3;
inline constexpr uint8_t BF_PEELED      = 1u << 4;
inline constexpr uint8_t BF_VECTORIZED  = 1u << 5;
} // namespace block_flags

struct alignas(8) ValMeta {
    RepKind rep = RepKind::Void;         // +0
    OwnKind own = OwnKind::Unboxed;      // +1
    uint8_t flags = val_flags::VF_NONE;  // +2
    uint8_t aux_tag = 0;                 // +3 (SpanDType / LocalDictKind / tuple arity / I64Bound)
    uint16_t type_id = 0;                // +4 (1-based index into MidGraph::type_table, 0 = unknown)
    uint16_t extra_id = 0;               // +6 (const/schema/tensor/dict table index)
};
static_assert(sizeof(ValMeta) == 8u, "ValMeta must be exactly 8 bytes");
static_assert(std::is_trivially_copyable_v<ValMeta> && std::is_trivially_destructible_v<ValMeta>);

struct alignas(16) MidInst {
    MidOp op = MidOp::ConstNull; // +0
    uint8_t sub_op = 0;          // +1 (CondCode / binop / libm id / subkind)
    uint16_t bc_pc = 0;          // +2 (wordcode PC; line mapped via MidGraph::pc_to_line)
    ValId dst = INVALID_VAL;     // +4
    ValId a = INVALID_VAL;       // +6 (operand 0 or op_args offset)
    ValId b = INVALID_VAL;       // +8 (operand 1 or op_args count)
    ValId c = INVALID_VAL;       // +10 (operand 2 or aux table index)
    int32_t imm = 0;             // +12 (immediate / const pool idx / site idx / byte offset)
};
static_assert(sizeof(MidInst) == 16u, "MidInst must be exactly 16 bytes");
static_assert(std::is_trivially_copyable_v<MidInst> && std::is_trivially_destructible_v<MidInst>);

struct alignas(32) MidBlock {
    uint32_t inst_head = 0;               // +0
    uint32_t inst_count = 0;              // +4
    uint32_t param_off = 0;               // +8
    uint16_t param_count = 0;             // +12
    uint16_t bc_start = 0;                // +14
    BlockId succ0 = INVALID_BLOCK;        // +16 (primary / true / fallthrough)
    BlockId succ1 = INVALID_BLOCK;        // +20 (false / alternate)
    uint32_t edge_arg_off = 0;            // +24 (edge0 args followed immediately by edge1 args)
    uint8_t edge0_argc = 0;               // +28
    uint8_t edge1_argc = 0;               // +29
    uint8_t flags = block_flags::BF_NONE; // +30
    uint8_t loop_depth = 0;               // +31
};
static_assert(sizeof(MidBlock) == 32u, "MidBlock must be exactly 32 bytes");
static_assert(std::is_trivially_copyable_v<MidBlock> && std::is_trivially_destructible_v<MidBlock>);

enum class LibmId : uint8_t {
    None = 0, Sin, Cos, Sqrt, Exp, Log, Fabs, Tan, Floor, Ceil, Pow, Hypot, Atan2
};

enum class LocalDictKind : uint8_t {
    None = 0,
    I64ToI64 = 1,
    PairI64ToI64 = 2,
    PairI64ToObj = 3,
    I64ToObj = 4,
};

enum class EscapeTier : uint8_t {
    NoEscape = 0,
    ColdDeoptEscape = 1,
    ArgOrRetEscape = 2,
    GlobalEscape = 3,
};

struct CompilePolicy {
    bool allow_fma = false;        // Strict IEEE-754 default!
    bool allow_fp_reassoc = false; // Strict IEEE-754 default!
    bool allow_type_hints = true;
    bool inspect_mode = false;
    bool materialize_exec = true;
    bool require_profitable = false;
    bool box_post_se = false;
    bool allow_homog_lists = true;
    bool allow_local_dicts = true;
    uint64_t trusted_hint_mask = ~0ULL;
    uint64_t param_poly_mask = 0ULL;
    uint16_t bail_pcs[32]{};
    uint8_t num_bail_pcs = 0;
    v16::substrate::TargetArch target_arch = v16::substrate::host_arch();

    [[nodiscard]] bool is_bail_pc(uint16_t pc) const noexcept {
        for (uint8_t i = 0; i < num_bail_pcs; ++i) {
            if (bail_pcs[i] == pc) return true;
        }
        return false;
    }
};

inline constexpr uint32_t MAX_SROA_FIELDS = 16u;
inline constexpr uint32_t MAX_BBV_VERSIONS = 4u;
inline constexpr uint32_t MAX_PEEL_INSTS = 48u;
inline constexpr uint32_t MAX_PEEL_BLOCKS = 4u;
inline constexpr uint32_t SOFT_DEOPT_WARMUP = 32u;
inline constexpr uint32_t MAX_LOCAL_SLOTS = 256u;

struct VirtualSchema {
    PyTypeObject* cls = nullptr;
    uint32_t tp_ver = 0;
    uint8_t num_fields = 0;
    uint8_t is_tuple = 0;
    uint8_t is_slotted = 0;
    EscapeTier escape = EscapeTier::NoEscape;
    PyObject* field_names[MAX_SROA_FIELDS]{};
    int32_t field_offs[MAX_SROA_FIELDS]{};
    RepKind field_reps[MAX_SROA_FIELDS]{};
};
static_assert(std::is_trivially_copyable_v<VirtualSchema> && std::is_trivially_destructible_v<VirtualSchema>);

struct AttrSiteMeta {
    PyObject* name = nullptr;
    PyTypeObject* seed_tp = nullptr;
    uint32_t seed_ver = 0;
    int32_t byte_off = 0;
    uint16_t slot_idx = 0;
    uint8_t is_slot = 0;
    uint8_t can_store = 0;
};
static_assert(std::is_trivially_copyable_v<AttrSiteMeta> && std::is_trivially_destructible_v<AttrSiteMeta>);

struct MethSiteMeta {
    PyObject* name = nullptr;
    PyTypeObject* seed_tp = nullptr;
    PyFunctionObject* seed_fn = nullptr;
    uint32_t seed_ver = 0;
    PyObject* kwnames = nullptr;
};
static_assert(std::is_trivially_copyable_v<MethSiteMeta> && std::is_trivially_destructible_v<MethSiteMeta>);

struct PolyTargetTable {
    static constexpr uint32_t MAX_TARGETS = 3u;
    PyObject* meth_name = nullptr;
    uint8_t count = 0;
    PyTypeObject* types[MAX_TARGETS]{};
    uint32_t tp_vers[MAX_TARGETS]{};
    PyFunctionObject* funcs[MAX_TARGETS]{};
    uint16_t meth_site_idx = 0;
};
static_assert(std::is_trivially_copyable_v<PolyTargetTable> && std::is_trivially_destructible_v<PolyTargetTable>);

struct LocalDictMeta {
    ValId dict_val = INVALID_VAL;
    LocalDictKind kind = LocalDictKind::None;
    uint8_t escaped = 0;
    uint16_t local_slot = 0xFFFFu;
};
static_assert(std::is_trivially_copyable_v<LocalDictMeta> && std::is_trivially_destructible_v<LocalDictMeta>);

enum class VecKernelKind : uint8_t {
    None = 0,
    Dot1DF64 = 1,            // s += a[i] * b[i] (ExternalSpan zero-copy / L1-tiled)
    Sum1DF64 = 2,            // s += a[i] (ExternalSpan zero-copy / L1-tiled)
    PianorollFillU8I16 = 3,  // roll_vel[cell] = max(u8, v); roll_acc[cell] = min(sat_add_i16(acc, v), 32000)
    PianorollReduceI16 = 4,  // masked (roll_acc + roll_vel) >> 1; chk += nv * w (native VecWidenSumI64!)
};

struct VecKernelPlan {
    VecKernelKind kind = VecKernelKind::None;
    uint8_t sub_op = 0;      // binop / sb_flags
    uint8_t rank_mode = 0;   // 0=Span, 2=PyList
    ValId ptr_a = INVALID_VAL;
    ValId ptr_b = INVALID_VAL;
    ValId ptr_c = INVALID_VAL;
    ValId start_v = INVALID_VAL;
    ValId end_v = INVALID_VAL;
    ValId scalar_a = INVALID_VAL;
    ValId scalar_b = INVALID_VAL;
    ValId acc_in = INVALID_VAL;
    int64_t const_clamp = 32000;
    uint16_t bc_pc = 0;
};
static_assert(std::is_trivially_copyable_v<VecKernelPlan> && std::is_trivially_destructible_v<VecKernelPlan>);

struct LoopInfo {
    BlockId header = INVALID_BLOCK;
    BlockId preheader = INVALID_BLOCK;
    BlockId latch = INVALID_BLOCK;
    BlockId exit_block = INVALID_BLOCK;
    uint8_t effect_mask = mid_eff::EFF_NONE;
    uint8_t depth = 1;
    uint16_t block_count = 0;
    uint16_t inst_count = 0;
    uint8_t is_innermost = 1;
    uint8_t peeled = 0;
    uint8_t vectorized = 0;
};
static_assert(std::is_trivially_copyable_v<LoopInfo> && std::is_trivially_destructible_v<LoopInfo>);

struct Interval128 {
    __int128 lo = 0;
    __int128 hi = 0;
    bool valid = false;

    static constexpr __int128 I64_MIN_128 = static_cast<__int128>(INT64_MIN);
    static constexpr __int128 I64_MAX_128 = static_cast<__int128>(INT64_MAX);

    [[nodiscard]] bool fits_i64() const noexcept {
        return valid && lo >= I64_MIN_128 && hi <= I64_MAX_128;
    }
    [[nodiscard]] bool is_non_negative() const noexcept { return valid && lo >= 0; }
    [[nodiscard]] bool is_const() const noexcept { return valid && lo == hi; }
};
static_assert(std::is_trivially_copyable_v<Interval128> && std::is_trivially_destructible_v<Interval128>);

struct ObjListSchema {
    PyTypeObject* elem_tp = nullptr;
    uint8_t n_f64 = 0;
    uint8_t n_i64 = 0;
    int32_t f64_offs[16]{};
    int32_t i64_offs[16]{};
};
static_assert(std::is_trivially_copyable_v<ObjListSchema> && std::is_trivially_destructible_v<ObjListSchema>);

struct MidGraph {
    v16::substrate::CompileArena* arena = nullptr;
    PyFunctionObject* root_fn = nullptr;
    PyCodeObject* root_co = nullptr;
    CompiledPyUnit* unit = nullptr;
    CompilePolicy policy{};

    BlockId entry_block = 0;
    uint16_t num_params = 0;
    uint16_t num_locals = 0;
    uint8_t has_loop = 0;
    uint8_t has_self_rec = 0;
    uint8_t uses_span_nursery = 0;
    uint8_t uses_vec_ops = 0;
    uint8_t has_external_call = 0;
    uint8_t any_observable_side_effect = 0;

    ValId self_param_val = INVALID_VAL;
    PyTypeObject* self_exact_tp = nullptr;

    v16::substrate::ArenaVec<MidBlock> blocks;
    v16::substrate::ArenaVec<MidInst> insts;
    v16::substrate::ArenaVec<ValMeta> vals;
    v16::substrate::ArenaVec<ValId> block_params;
    v16::substrate::ArenaVec<ValId> edge_args;
    v16::substrate::ArenaVec<ValId> op_args;

    v16::substrate::ArenaVec<int64_t> const_i64_pool;
    v16::substrate::ArenaVec<double> const_f64_pool;
    v16::substrate::ArenaVec<PyObject*> const_py_pool;
    v16::substrate::ArenaVec<PyTypeObject*> type_table;
    v16::substrate::ArenaVec<PyObject*> name_table;
    v16::substrate::ArenaVec<uint32_t> pc_to_line;

    v16::substrate::ArenaVec<AttrSiteMeta> attr_sites;
    v16::substrate::ArenaVec<MethSiteMeta> meth_sites;
    v16::substrate::ArenaVec<PolyTargetTable> poly_tables;
    v16::substrate::ArenaVec<VirtualSchema> virtual_schemas;
    v16::substrate::ArenaVec<VecKernelPlan> vec_plans;
    v16::substrate::ArenaVec<LocalDictMeta> local_dicts;
    v16::substrate::ArenaVec<ObjListSchema> obj_list_schemas;
    v16::substrate::ArenaVec<ValId> param_vals;
    v16::substrate::ArenaVec<ValId> param_span_vals;
    v16::substrate::ArenaVec<LoopInfo> loops;
    v16::substrate::ArenaVec<Interval128> val_intervals;
    v16::substrate::ArenaVec<uint8_t> block_post_se; // 1 iff observable side effect precedes block

    explicit MidGraph(v16::substrate::CompileArena& a) noexcept
        : arena(&a),
          blocks(a), insts(a), vals(a), block_params(a), edge_args(a), op_args(a),
          const_i64_pool(a), const_f64_pool(a), const_py_pool(a), type_table(a),
          name_table(a), pc_to_line(a), attr_sites(a), meth_sites(a), poly_tables(a),
          virtual_schemas(a), vec_plans(a),
          local_dicts(a), obj_list_schemas(a), param_vals(a), param_span_vals(a),
          loops(a), val_intervals(a), block_post_se(a) {
        (void)vals.push_back(ValMeta{}); // ValId 0 == INVALID_VAL
        (void)type_table.push_back(nullptr); // type_id 0 == unknown
    }

    [[nodiscard]] bool oom() const noexcept { return arena->oom(); }

    [[nodiscard]] ValId new_val(const ValMeta& m) noexcept {
        if (vals.size() >= 0xFFFEu) {
            arena->mark_oom();
            return INVALID_VAL;
        }
        const ValId id = static_cast<ValId>(vals.size());
        if (!vals.push_back(m)) return INVALID_VAL;
        return id;
    }

    [[nodiscard]] uint16_t intern_type(PyTypeObject* tp) noexcept {
        if (!tp) return 0u;
        for (size_t i = 1; i < type_table.size(); ++i) {
            if (type_table[i] == tp) return static_cast<uint16_t>(i);
        }
        if (type_table.size() >= 0xFFFEu) {
            arena->mark_oom();
            return 0u;
        }
        const uint16_t id = static_cast<uint16_t>(type_table.size());
        if (!type_table.push_back(tp)) return 0u;
        return id;
    }

    [[nodiscard]] PyTypeObject* type_of(ValId v) const noexcept {
        if (v == INVALID_VAL || v >= vals.size()) return nullptr;
        const uint16_t tid = vals[v].type_id;
        return (tid < type_table.size()) ? type_table[tid] : nullptr;
    }

    template <typename T>
    [[nodiscard]] int32_t intern_pool(v16::substrate::ArenaVec<T>& pool, T v) noexcept {
        for (size_t i = 0; i < pool.size(); ++i) if (pool[i] == v) return static_cast<int32_t>(i);
        const int32_t idx = static_cast<int32_t>(pool.size());
        return pool.push_back(v) ? idx : 0;
    }
    [[nodiscard]] int32_t add_const_i64(int64_t v) noexcept { return intern_pool(const_i64_pool, v); }
    [[nodiscard]] int32_t add_const_py(PyObject* o) noexcept { return intern_pool(const_py_pool, o); }
    [[nodiscard]] int32_t add_const_f64(double v) noexcept {
        uint64_t vb = 0, cb = 0; std::memcpy(&vb, &v, sizeof(vb));
        for (size_t i = 0; i < const_f64_pool.size(); ++i) {
            std::memcpy(&cb, &const_f64_pool[i], sizeof(cb));
            if (cb == vb) return static_cast<int32_t>(i);
        }
        const int32_t idx = static_cast<int32_t>(const_f64_pool.size());
        return const_f64_pool.push_back(v) ? idx : 0;
    }

    [[nodiscard]] uint16_t push_op_args(std::span<const ValId> args) noexcept {
        if (op_args.size() + args.size() >= 0xFFFEu) {
            arena->mark_oom();
            return 0u;
        }
        const uint16_t off = static_cast<uint16_t>(op_args.size());
        if (!op_args.append(args)) return 0u;
        return off;
    }

    [[nodiscard]] std::span<const ValId> block_param_span(BlockId b) const noexcept {
        if (b >= blocks.size()) return {};
        const auto& blk = blocks[b];
        if (blk.param_count == 0u || blk.param_off + blk.param_count > block_params.size()) return {};
        return {block_params.data() + blk.param_off, blk.param_count};
    }

    [[nodiscard]] std::span<const ValId> edge_arg_span(BlockId b, uint32_t succ_idx) const noexcept {
        if (b >= blocks.size()) return {};
        const auto& blk = blocks[b];
        if (succ_idx == 0u) {
            if (blk.edge0_argc == 0u || blk.edge_arg_off + blk.edge0_argc > edge_args.size()) return {};
            return {edge_args.data() + blk.edge_arg_off, blk.edge0_argc};
        }
        const uint32_t off1 = blk.edge_arg_off + blk.edge0_argc;
        if (blk.edge1_argc == 0u || off1 + blk.edge1_argc > edge_args.size()) return {};
        return {edge_args.data() + off1, blk.edge1_argc};
    }

    [[nodiscard]] std::span<const MidInst> block_insts(BlockId b) const noexcept {
        if (b >= blocks.size()) return {};
        const auto& blk = blocks[b];
        if (blk.inst_count == 0u || blk.inst_head + blk.inst_count > insts.size()) return {};
        return {insts.data() + blk.inst_head, blk.inst_count};
    }

    [[nodiscard]] uint32_t line_for_pc(uint16_t bc_pc) const noexcept {
        if (bc_pc < pc_to_line.size() && pc_to_line[bc_pc] != 0u) return pc_to_line[bc_pc];
        return root_co ? static_cast<uint32_t>(root_co->co_firstlineno) : 1u;
    }

    PyObject* keep_py_ref(PyObject* o) const noexcept {
        if (o && unit) {
            Py_INCREF(o);
            unit->owned_py_refs.push_back(o);
        }
        return o;
    }
};
static_assert(std::is_trivially_destructible_v<MidGraph>,
              "MidGraph must be trivially destructible (100% CompileArena backed)");

// Forward declarations for the 5-stage MidSsa compiler pipeline.
[[nodiscard]] bool build_mid_ssa(
    MidGraph& g, const ParamHints& hints, PyObject* const* sample_args, Py_ssize_t nargs) noexcept;
void run_mid_bbv_opt(MidGraph& g) noexcept;
void run_mid_loop_ver(MidGraph& g) noexcept;
void run_mid_sroa_tile(MidGraph& g) noexcept;
void run_mid_refcount(MidGraph& g) noexcept;
[[nodiscard]] bool lower_mid_to_mach(
    const MidGraph& g, v16::substrate::MachProgram& mp, v16::substrate::MachProgram* inner_mp,
    bool& out_has_inner, uint16_t* out_bail_pcs = nullptr, uint8_t* out_num_bail_pcs = nullptr) noexcept;
void dump_mid_graph(const MidGraph& g, InspectPayload& out);

// Shared utility helpers (defined in `mid_ssa.cpp`).
[[nodiscard]] LibmId identify_libm_func(PyObject* obj, int& out_arity) noexcept;
[[nodiscard]] void* libm_func_ptr(LibmId id) noexcept;
[[nodiscard]] bool is_exact_primitive_no_reenter(PyObject* o) noexcept;
[[nodiscard]] bool is_exact_primitive_type(PyTypeObject* tp) noexcept;
[[nodiscard]] inline ValId chase_val_alias(const v16::substrate::ArenaVec<ValId>& alias, ValId v) noexcept {
    int guard = 0;
    while (v != INVALID_VAL && v < alias.size() && alias[v] != v && alias[v] != INVALID_VAL && guard++ < 32) v = alias[v];
    return v;
}
[[nodiscard]] inline bool is_pure_native_c(const MidGraph& g, const MidInst& inst) noexcept {
    if (inst.op != MidOp::CallNativeC) return false;
    if (inst.sub_op >= 1u && inst.sub_op <= 5u) return true;
    if ((inst.sub_op == 6u || inst.sub_op == 7u) && inst.a < g.op_args.size()) {
        const ValId a0 = g.op_args[inst.a];
        return a0 < g.vals.size() && (g.vals[a0].flags & val_flags::VF_EXACT_TYPE) != 0u && g.type_of(a0) == &PyUnicode_Type;
    }
    return false;
}
void compute_rpo_order(
    const MidGraph& g, v16::substrate::ArenaVec<BlockId>& out_rpo) noexcept;
void compute_block_post_side_effects(MidGraph& g) noexcept;

// Shared CSR predecessor graph + Cooper-Harvey-Kennedy dominators (defined in `mid_loop_ver.cpp`).
struct MidPredGraph {
    v16::substrate::ArenaVec<uint32_t> head;
    v16::substrate::ArenaVec<uint32_t> count;
    v16::substrate::ArenaVec<uint64_t> entries; // (pred_blk << 2) | edge_tag (0=succ0, 1=succ1, 2=exc)
    explicit MidPredGraph(v16::substrate::CompileArena& a) noexcept : head(a), count(a), entries(a) {}
    [[nodiscard]] bool build(const MidGraph& g, const v16::substrate::ArenaVec<BlockId>& rpo,
                             bool include_exc) noexcept;
};
[[nodiscard]] bool mid_dominates(
    const v16::substrate::ArenaVec<BlockId>& idom, BlockId a, BlockId b) noexcept;
void compute_mid_dominators(
    const MidGraph& g, const v16::substrate::ArenaVec<BlockId>& rpo,
    const MidPredGraph& pg, v16::substrate::ArenaVec<BlockId>& idom) noexcept;

template <typename T, typename... Args>
[[nodiscard]] T* arena_new(v16::substrate::CompileArena& arena, Args&&... args) noexcept {
    void* mem = arena.alloc_bytes(sizeof(T), alignof(T));
    if (!mem) return nullptr;
    return ::new (mem) T(std::forward<Args>(args)...);
}

inline void record_intrinsic(
    CompiledPyUnit* unit, uint32_t py_line, const char* kind, const char* kernel_symbol) {
    if (!unit) return;
    unit->intrinsics.push_back(
        v16::substrate::LoweredIntrinsicRecord{py_line, kind ? kind : "", kernel_symbol ? kernel_symbol : ""});
}

// Single-source-of-truth operand visitor for every MidOp (mutable & const).
// Skips immediate indices, op_args metadata counts, and PyUnpackSeq output defs.
template <typename GraphT, typename InstT, typename Fn>
void for_each_inst_use(GraphT& g, InstT& inst, Fn&& cb) noexcept {
    const MidOp op = inst.op;
    auto visit = [&](auto& v) noexcept { if (v != INVALID_VAL && v < g.vals.size()) cb(v); };
    switch (op) {
        case MidOp::Param: case MidOp::ConstI64: case MidOp::ConstF64: case MidOp::ConstBool:
        case MidOp::ConstPyObj: case MidOp::ConstNull: case MidOp::PyLoadGlobal: case MidOp::PyLoadDeref:
        case MidOp::AllocVirtualObj: case MidOp::AllocVirtualTuple: case MidOp::AllocLocalDict:
        case MidOp::EvalFuelCheck: case MidOp::Jump:
            return;
        case MidOp::CommitAlloc:
            if (inst.b == 0u) visit(inst.a);
            else for (uint32_t i = 0; i < inst.b && inst.a + i < g.op_args.size(); ++i) visit(g.op_args[inst.a + i]);
            return;
        case MidOp::PyBuildTuple: case MidOp::PyBuildList: case MidOp::PyBuildSet: case MidOp::PyBuildMap:
        case MidOp::PyStoreSlice: case MidOp::CallNativeC: case MidOp::CallMethodPic:
        case MidOp::CallTablePoly: case MidOp::CallSelfDirect: {
            const uint32_t cnt = (op == MidOp::PyBuildMap) ? static_cast<uint32_t>(inst.b) * 2u : inst.b;
            for (uint32_t i = 0; i < cnt && inst.a + i < g.op_args.size(); ++i) visit(g.op_args[inst.a + i]);
            return;
        }
        case MidOp::PyUnpackSeq: case MidOp::GuardMethodUnshad:
            visit(inst.a);
            return;
        case MidOp::CallVectorcall: case MidOp::LocalDictGet: case MidOp::LocalDictSet:
        case MidOp::LocalDictPop: case MidOp::LocalDictContains: case MidOp::LocalDictDel:
            visit(inst.a);
            for (uint32_t i = 0; i < inst.c && inst.b + i < g.op_args.size(); ++i) visit(g.op_args[inst.b + i]);
            return;
        case MidOp::VecLoopKernel:
            if (inst.imm >= 0 && static_cast<size_t>(inst.imm) < g.vec_plans.size()) {
                auto& vp = g.vec_plans[static_cast<size_t>(inst.imm)];
                visit(vp.ptr_a); visit(vp.ptr_b); visit(vp.ptr_c);
                visit(vp.start_v); visit(vp.end_v); visit(vp.scalar_a); visit(vp.scalar_b); visit(vp.acc_in);
            }
            return;
        default:
            visit(inst.a); visit(inst.b); visit(inst.c);
            return;
    }
}

} // namespace v16
