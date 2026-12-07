// SPDX-License-Identifier: MIT
#define PY_SSIZE_T_CLEAN

#include "mid_ssa.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string_view>

#include "cpython_core_island.hpp"
#include "external_span.hpp"
#include "ic_recipe.hpp"
#include "py_runtime.hpp"
#include "speculative_env.hpp"
#include "swar_object.hpp"
#include "v16/abi_layout.hpp"
#include "v16/watcher_graph.hpp"

namespace v16 {

using namespace v16::substrate;

// ============================================================================
// Shared Public & Pipeline Utilities
// ============================================================================

ParamHints extract_param_hints(PyFunctionObject* fn, PyCodeObject* co, uint64_t trusted_hint_mask) noexcept {
    ParamHints out{};
    if (!fn || !co || trusted_hint_mask == 0ULL) return out;
    const int n = std::min<int>(co->co_argcount, static_cast<int>(ParamHints::kMax));
    out.count = static_cast<size_t>(std::max<int>(n, 0));
    if (n <= 0) return out;

    PyObject* ann = nullptr;
    bool has_ann_fn = false, has_non_exact_ann = false;
    Py_BEGIN_CRITICAL_SECTION(fn);
    has_ann_fn = (fn->func_annotate != nullptr);
    if (fn->func_annotations) {
        if (PyDict_CheckExact(fn->func_annotations)) ann = Py_NewRef(fn->func_annotations);
        else has_non_exact_ann = true;
    }
    Py_END_CRITICAL_SECTION();

    if (!ann || (PyDict_Size(ann) == 0 && has_ann_fn)) {
        Py_XDECREF(ann);
        ann = (has_ann_fn || has_non_exact_ann) ? rt::get_annotations_forwardref(reinterpret_cast<PyObject*>(fn)) : nullptr;
        if (!ann) return out;
    }
    if (PyDict_Size(ann) > 0) {
        for (int i = 0; i < n; ++i) {
            if (i < 64 && ((trusted_hint_mask >> static_cast<unsigned>(i)) & 1ULL) == 0ULL) continue;
            PyObject* h = nullptr;
            const int rc = PyDict_GetItemRef(ann, PyTuple_GET_ITEM(co->co_localsplusnames, i), &h);
            if (rc > 0 && h) { out[static_cast<size_t>(i)] = rt::classify_hint_obj(h); Py_DECREF(h); }
            else if (rc < 0) PyErr_Clear();
        }
    }
    Py_DECREF(ann);
    return out;
}

bool verify_cpython_ic_contract(std::string& out_detail) noexcept { return rt::verify_cpython_ic_contract(out_detail); }

bool is_profitable_native_unit(const CompiledPyUnit& u) noexcept {
    if (!u.vec_kernels.empty() || u.has_inner_exec) return true;
    for (const auto& intr : u.intrinsics) if (intr.kind != "inline_py_func") return true;
    if (u.has_loop) return (u.used_type_hints && u.fast_ops > 0) || (u.fast_ops >= u.generic_fallback_ops && u.fast_ops > 0);
    if (u.generic_fallback_ops == 0) return u.fast_ops > 0;
    return u.fast_ops >= u.generic_fallback_ops * 2u && u.fast_ops >= 3u;
}

namespace {
struct LibmDesc { LibmId id; const char* name; int arity; double (*fn1)(double); double (*fn2)(double, double); };
constexpr LibmDesc K_LIBM_TABLE[] = {
    {LibmId::Sin, "sin", 1, &std::sin, nullptr},       {LibmId::Cos, "cos", 1, &std::cos, nullptr},
    {LibmId::Sqrt, "sqrt", 1, &std::sqrt, nullptr},    {LibmId::Exp, "exp", 1, &std::exp, nullptr},
    {LibmId::Log, "log", 1, &std::log, nullptr},       {LibmId::Tan, "tan", 1, &std::tan, nullptr},
    {LibmId::Fabs, "fabs", 1, &std::fabs, nullptr},    {LibmId::Pow, "pow", 2, nullptr, &std::pow},
    {LibmId::Hypot, "hypot", 2, nullptr, &std::hypot}, {LibmId::Atan2, "atan2", 2, nullptr, &std::atan2},
};
} // namespace

LibmId identify_libm_func(PyObject* obj, int& out_arity) noexcept {
    out_arity = 0;
    if (!obj || !PyCFunction_Check(obj)) return LibmId::None;
    auto* cf = reinterpret_cast<PyCFunctionObject*>(obj);
    PyObject* mod = cf->m_module;
    if (!mod || !PyUnicode_Check(mod) || PyUnicode_CompareWithASCIIString(mod, "math") != 0) {
        if (!cf->m_self || !PyModule_Check(cf->m_self)) return LibmId::None;
        const char* mn = PyModule_GetName(cf->m_self);
        if (!mn || std::strcmp(mn, "math") != 0) { PyErr_Clear(); return LibmId::None; }
    }
    const char* n = cf->m_ml ? cf->m_ml->ml_name : nullptr;
    if (!n) return LibmId::None;
    for (const auto& d : K_LIBM_TABLE) {
        if (std::strcmp(n, d.name) == 0) { out_arity = d.arity; return d.id; }
    }
    return LibmId::None;
}

void* libm_func_ptr(LibmId id) noexcept {
    for (const auto& d : K_LIBM_TABLE) {
        if (d.id == id) return d.fn1 ? reinterpret_cast<void*>(d.fn1) : reinterpret_cast<void*>(d.fn2);
    }
    return nullptr;
}

bool is_exact_primitive_type(PyTypeObject* tp) noexcept {
    return tp == &PyLong_Type || tp == &PyFloat_Type || tp == &PyUnicode_Type ||
           tp == &PyBytes_Type || tp == &PyBool_Type || tp == Py_TYPE(Py_None);
}

bool is_exact_primitive_no_reenter(PyObject* o) noexcept { return o && is_exact_primitive_type(Py_TYPE(o)); }

namespace {

bool code_uses_frame_reflection(PyCodeObject* co) noexcept {
    if (!co || !co->co_names || !PyTuple_Check(co->co_names)) return !co;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(co->co_names); ++i) {
        PyObject* it = PyTuple_GET_ITEM(co->co_names, i);
        if (!it || !PyUnicode_Check(it)) continue;
        const std::string_view sv = rt::py_unicode_sv(it);
        if (sv == "locals" || sv == "vars" || sv == "eval" || sv == "exec" || sv == "dir" ||
            sv == "_getframe" || sv == "currentframe" || sv == "settrace" || sv == "setprofile") return true;
    }
    return false;
}

struct LocalBits {
    uint64_t w[4]{};
    void set(uint32_t i) noexcept { if (i < MAX_LOCAL_SLOTS) w[i >> 6] |= (1ULL << (i & 63u)); }
    [[nodiscard]] bool test(uint32_t i) const noexcept { return i < MAX_LOCAL_SLOTS && ((w[i >> 6] >> (i & 63u)) & 1ULL) != 0ULL; }
    bool or_with(const LocalBits& o) noexcept {
        bool c = false;
        for (int k = 0; k < 4; ++k) { const uint64_t nw = w[k] | o.w[k]; if (nw != w[k]) { w[k] = nw; c = true; } }
        return c;
    }
};

bool validate_pep709_exc_table(PyCodeObject* co, CompileArena& arena, ArenaVec<uint16_t>& out_targets) noexcept {
    if (!co || !co->co_exceptiontable || !PyBytes_Check(co->co_exceptiontable)) return true;
    const auto* data = reinterpret_cast<const uint8_t*>(PyBytes_AS_STRING(co->co_exceptiontable));
    const Py_ssize_t len = PyBytes_GET_SIZE(co->co_exceptiontable);
    Py_ssize_t i = 0;
    auto read_varint = [&]() noexcept -> uint32_t {
        if (i >= len) return 0u;
        uint32_t b = data[i++], val = b & 63u;
        while ((b & 64u) != 0u && i < len) { b = data[i++]; val = (val << 6u) | (b & 63u); }
        return val;
    };
    while (i < len) {
        (void)read_varint(); (void)read_varint();
        const uint32_t target = read_varint();
        (void)read_varint();
        if (!out_targets.push_back(static_cast<uint16_t>(target))) return false;
    }
    return !arena.oom();
}

[[nodiscard]] bool is_jump_or_term_op(uint8_t b) noexcept {
    return b == JUMP_FORWARD || b == JUMP_BACKWARD || b == JUMP_BACKWARD_NO_INTERRUPT ||
           b == POP_JUMP_IF_FALSE || b == POP_JUMP_IF_TRUE || b == POP_JUMP_IF_NONE ||
           b == POP_JUMP_IF_NOT_NONE || b == FOR_ITER || b == RETURN_VALUE || b == RAISE_VARARGS || b == RERAISE;
}

[[nodiscard]] int32_t branch_target_pc(const rt::DecodedBc& ins) noexcept {
    switch (ins.base_op) {
        case JUMP_FORWARD: case POP_JUMP_IF_FALSE: case POP_JUMP_IF_TRUE:
        case POP_JUMP_IF_NONE: case POP_JUMP_IF_NOT_NONE: case FOR_ITER:
            return static_cast<int32_t>(ins.npc + ins.arg);
        case JUMP_BACKWARD: case JUMP_BACKWARD_NO_INTERRUPT:
            return static_cast<int32_t>(ins.npc - ins.arg);
        default: return -1;
    }
}

[[nodiscard]] bool op_falls_through(uint8_t b) noexcept {
    return b != JUMP_FORWARD && b != JUMP_BACKWARD && b != JUMP_BACKWARD_NO_INTERRUPT &&
           b != RETURN_VALUE && b != RAISE_VARARGS && b != RERAISE;
}

[[nodiscard]] bool bc_stores_local(const rt::DecodedBc& ins, int s) noexcept {
    return (ins.base_op == STORE_FAST && ins.arg == s) ||
           (ins.base_op == STORE_FAST_LOAD_FAST && ((ins.arg >> 4) & 0xF) == s) ||
           (ins.base_op == STORE_FAST_STORE_FAST && (((ins.arg >> 4) & 0xF) == s || (ins.arg & 0xF) == s));
}

[[nodiscard]] PyObject* read_sample_attr_field(PyObject* inst, PyTypeObject* tp, const rt::PicAttrLayout& lay) noexcept {
    if (lay.is_slot) return *reinterpret_cast<PyObject* const*>(reinterpret_cast<const char*>(inst) + lay.offset);
#if !defined(Py_GIL_DISABLED)
    const char* sb = reinterpret_cast<const char*>(inst);
    if (*reinterpret_cast<const void* const*>(sb + abi::MANAGED_DICT_OFF) == nullptr &&
        *reinterpret_cast<const uint8_t*>(sb + tp->tp_basicsize + abi::PYDICTV_VALID_OFF) != 0u) {
        return *reinterpret_cast<PyObject* const*>(sb + lay.offset);
    }
#else
    (void)inst; (void)tp;
#endif
    return nullptr;
}

[[nodiscard]] bool classify_small_int_dict(PyObject* d, bool& out_all_small) noexcept {
    out_all_small = true;
    if (!d || !PyDict_CheckExact(d) || PyDict_Size(d) <= 0 || PyDict_Size(d) > 64) return false;
    bool all_i64 = true;
    Py_BEGIN_CRITICAL_SECTION(d);
    Py_ssize_t pos = 0; PyObject *dk = nullptr, *dv = nullptr;
    while (PyDict_Next(d, &pos, &dk, &dv)) {
        if (!PyLong_CheckExact(dv) || PyBool_Check(dv)) { all_i64 = false; break; }
        int ov = 0;
        const long long vv = PyLong_AsLongLongAndOverflow(dv, &ov);
        if (ov != 0 || vv < -(1LL << 20) || vv > (1LL << 20)) { all_i64 = false; break; }
        if (vv < -256 || vv > 256) out_all_small = false;
    }
    Py_END_CRITICAL_SECTION();
    return all_i64;
}

[[nodiscard]] bool is_ldict_i64_val(uint8_t lk) noexcept {
    const auto k = static_cast<LocalDictKind>(lk);
    return k == LocalDictKind::I64ToI64 || k == LocalDictKind::PairI64ToI64;
}

[[nodiscard]] bool is_builtin_cfunc_named(PyObject* o, const char* nm) noexcept {
    if (!o || !PyCFunction_Check(o)) return false;
    auto* c = reinterpret_cast<PyCFunctionObject*>(o);
    return c->m_ml && c->m_ml->ml_name && std::strcmp(c->m_ml->ml_name, nm) == 0 &&
           c->m_module && PyUnicode_Check(c->m_module) && PyUnicode_CompareWithASCIIString(c->m_module, "builtins") == 0;
}

[[nodiscard]] bool lookup_fn_global_or_builtin(PyFunctionObject* f, PyObject* nm, MidGraph& g,
                                               bool record_watch, PyObject*& out_hit) noexcept {
    out_hit = nullptr;
    if (!g.unit) return false;
    if (f->func_globals && PyDict_CheckExact(f->func_globals)) {
        if (!WatcherGraph::instance().watched_dict_lookup(f->func_globals, nm, out_hit)) return false;
        if (out_hit) {
            if (record_watch) g.unit->watched_dict_keys.push_back({f->func_globals, g.keep_py_ref(nm), out_hit});
            return true;
        }
        if (record_watch) g.unit->watched_dict_keys.push_back({f->func_globals, g.keep_py_ref(nm), nullptr});
    }
    if (f->func_builtins && PyDict_CheckExact(f->func_builtins)) {
        PyObject* bh = nullptr;
        if (WatcherGraph::instance().watched_dict_lookup(f->func_builtins, nm, bh) && bh) {
            if (record_watch) g.unit->watched_dict_keys.push_back({f->func_builtins, g.keep_py_ref(nm), bh});
            out_hit = bh;
            return true;
        }
        Py_XDECREF(bh);
    }
    return false;
}

enum class IterTag : uint8_t { None = 0, Range = 1, List = 2, Tuple = 3, LocalDictItems = 4, GenericPy = 5 };

struct StackSlot {
    ValId val = INVALID_VAL;
    bool is_null = false, is_pad = false, is_unbound = false;
    PyObject* known_const = nullptr;
    PyObject* meth_name = nullptr;
    ValId meth_self = INVALID_VAL;
    IterTag iter_tag = IterTag::None;
    ValId iter_aux0 = INVALID_VAL, iter_aux1 = INVALID_VAL;
    int64_t const_step = 1;
    bool has_const_step = false;

    static StackSlot of(ValId v, PyObject* kc = nullptr) noexcept { StackSlot s{}; s.val = v; s.known_const = kc; return s; }
    static StackSlot null_slot() noexcept { StackSlot s{}; s.is_null = true; return s; }
    static StackSlot pad_slot() noexcept { StackSlot s{}; s.is_pad = true; return s; }
    static StackSlot unbound_slot() noexcept { StackSlot s{}; s.is_unbound = true; return s; }
};

struct BlockBuildInfo {
    uint32_t bc_begin = 0, bc_end = 0;
    uint16_t start_pc = 0, pred_count = 0;
    uint32_t succ0_blk = INVALID_BLOCK, succ1_blk = INVALID_BLOCK;
    LocalBits use_b{}, def_b{}, live_in{}, live_out{};
    uint8_t is_loop_hdr = 0, is_join = 0;
};

struct ProvenClsField { RepKind rep = RepKind::PyObj; int32_t offset = 0; uint8_t can_store = 0; };
struct ClsAttrKey {
    PyTypeObject* tp = nullptr;
    std::string_view name{};
    bool operator==(const ClsAttrKey& o) const noexcept { return tp == o.tp && name == o.name; }
};
struct ClsAttrKeyHash {
    size_t operator()(const ClsAttrKey& k) const noexcept {
        size_t h = reinterpret_cast<uintptr_t>(k.tp) * 0x9E3779B97F4A7C15ULL;
        for (char c : k.name) h = (h ^ static_cast<uint8_t>(c)) * 0x100000001B3ULL;
        return h;
    }
};
struct PromotedSelfLocal { int32_t offset = 0; uint16_t local_slot = 0; RepKind rep = RepKind::Int64; ValId init_val = INVALID_VAL; };

struct MidSsaBuilder {
    MidGraph& g;
    CompileArena& arena;
    PyFunctionObject* fn = nullptr;
    PyCodeObject* co = nullptr;
    const ParamHints& hints;
    PyObject* const* sample_args = nullptr;
    Py_ssize_t nargs = 0;

    ArenaVec<rt::DecodedBc> bcs;
    ArenaVec<int32_t> pc_to_bc;
    ArenaVec<uint32_t> pc_to_block;
    ArenaVec<BlockBuildInfo> binfo;
    ArenaVec<ArenaVec<MidInst>*> blk_insts;
    ArenaVec<ArenaVec<ValId>*> blk_params, blk_edge0, blk_edge1;
    ArenaVec<ArenaVec<uint16_t>*> blk_param_locals;
    ArenaVec<PyObject*> val_const_py;
    ArenaVec<int64_t> val_const_i64;
    ArenaVec<uint8_t> val_has_ci64;
    ArenaVec<uint8_t> val_exact_f64_i64;
    ArenaVec<double> val_const_f64;
    ArenaVec<uint8_t> val_has_cf64;
    ArenaVec<uint8_t> local_must_nullable, local_comp_cleared, local_is_ldict, local_join_aux, local_aux_conflict, param_mutated;
    ArenaVec<RepKind> local_join_rep;
    ArenaVec<PyTypeObject*> local_join_tp;
    ArenaVec<ValId> param_span_map, unboxed_to_raw_param;
    ArenaHashSet<PyObject*> mutated_globals;
    ArenaHashMap<std::string_view, StackSlot> hoisted_self_attrs;
    ArenaHashMap<std::string_view, PromotedSelfLocal> promoted_self_locals;
    ArenaVec<PromotedSelfLocal> promoted_self_list;
    ArenaHashMap<ValId, PyTypeObject*> obj_list_elem_tp;
    ArenaHashMap<ClsAttrKey, ProvenClsField, ClsAttrKeyHash> proven_cls_fields;
    struct BlockOutState { bool visited = false; ArenaVec<StackSlot>* locals = nullptr; ArenaVec<StackSlot>* stack = nullptr; };
    ArenaVec<BlockOutState> in_state;
    ArenaVec<StackSlot>* active_locals = nullptr;
    LocalBits any_local_def{};
    LocalBits b1_dom{};
    ArenaVec<StackSlot> b1_dom_slots;
    ArenaVec<PyObject*> local_bound_meth;
    uint16_t cur_pc = 0;
    BlockId cur_blk = 0;
    int inline_depth = 0;
    bool failed = false;
    bool any_homog_f64_list = false;
    bool homog_f64_tainted = false;
    bool ldict_tainted = false;
    bool has_store_deref = false;
    bool emitted_se_yet = false;

    MidSsaBuilder(MidGraph& graph, const ParamHints& h, PyObject* const* sargs, Py_ssize_t na) noexcept
        : g(graph), arena(*graph.arena), fn(graph.root_fn), co(graph.root_co), hints(h), sample_args(sargs), nargs(na),
          bcs(arena), pc_to_bc(arena), pc_to_block(arena), binfo(arena), blk_insts(arena), blk_params(arena),
          blk_edge0(arena), blk_edge1(arena), blk_param_locals(arena), val_const_py(arena), val_const_i64(arena),
          val_has_ci64(arena), val_exact_f64_i64(arena), val_const_f64(arena), val_has_cf64(arena), local_must_nullable(arena),
          local_comp_cleared(arena), local_is_ldict(arena), local_join_aux(arena), local_aux_conflict(arena), param_mutated(arena),
          local_join_rep(arena), local_join_tp(arena), param_span_map(arena), unboxed_to_raw_param(arena),
          mutated_globals(arena), hoisted_self_attrs(arena), promoted_self_locals(arena), promoted_self_list(arena),
          obj_list_elem_tp(arena), proven_cls_fields(arena), in_state(arena),
          b1_dom_slots(arena), local_bound_meth(arena) {
        (void)val_const_py.push_back(nullptr); (void)val_const_i64.push_back(0); (void)val_has_ci64.push_back(0);
        (void)val_exact_f64_i64.push_back(0);
        (void)val_const_f64.push_back(0.0);    (void)val_has_cf64.push_back(0); (void)unboxed_to_raw_param.push_back(INVALID_VAL);
    }

    ValId alloc_val(const ValMeta& m, PyObject* kc = nullptr) noexcept {
        const ValId v = g.new_val(m);
        if (v == INVALID_VAL) { failed = true; return INVALID_VAL; }
        (void)val_const_py.push_back(kc); (void)val_const_i64.push_back(0); (void)val_has_ci64.push_back(0);
        (void)val_exact_f64_i64.push_back(m.rep == RepKind::Bool ? 1u : 0u);
        (void)val_const_f64.push_back(0.0); (void)val_has_cf64.push_back(0); (void)unboxed_to_raw_param.push_back(INVALID_VAL);
        return v;
    }

    ValMeta mk_obj(OwnKind own = OwnKind::Owned, PyTypeObject* exact_tp = nullptr,
                   uint8_t flags = val_flags::VF_NON_NULL, uint8_t aux = 0u) noexcept {
        ValMeta m{RepKind::PyObj, own, flags, aux};
        if (exact_tp) {
            m.type_id = g.intern_type(exact_tp);
            m.flags |= val_flags::VF_EXACT_TYPE;
            if (is_exact_primitive_type(exact_tp)) m.flags |= val_flags::VF_NO_REENTER_DEALLOC;
        }
        return m;
    }

    void emit(BlockId blk, MidInst mi) noexcept {
        if (failed || blk >= blk_insts.size() || !blk_insts[blk]) return;
        if (mi.bc_pc == 0u) mi.bc_pc = cur_pc;
        if (blk != 0u && !is_pure_native_c(g, mi) && mid_eff::has_observable_side_effect(mid_op_effects(mi.op))) emitted_se_yet = true;
        if (!blk_insts[blk]->push_back(mi)) failed = true;
    }

    ValId emit_v(BlockId blk, const ValMeta& m, MidInst mi, PyObject* kc = nullptr) noexcept {
        const ValId d = alloc_val(m, kc);
        mi.dst = d;
        emit(blk, mi);
        return d;
    }

    ArenaVec<StackSlot>* clone_slots(const ArenaVec<StackSlot>& src) noexcept {
        auto* dst = arena_new<ArenaVec<StackSlot>>(arena, arena);
        if (!dst || !dst->resize(src.size())) { failed = true; return nullptr; }
        for (size_t i = 0; i < src.size(); ++i) (*dst)[i] = src[i];
        return dst;
    }

    BlockId alloc_block(uint16_t start_pc, uint32_t bc_b, uint32_t bc_e) noexcept {
        const BlockId id = static_cast<BlockId>(binfo.size());
        BlockBuildInfo bi{.bc_begin = bc_b, .bc_end = bc_e, .start_pc = start_pc};
        auto* iv = arena_new<ArenaVec<MidInst>>(arena, arena);
        auto* pv = arena_new<ArenaVec<ValId>>(arena, arena);
        auto* e0 = arena_new<ArenaVec<ValId>>(arena, arena);
        auto* e1 = arena_new<ArenaVec<ValId>>(arena, arena);
        auto* pl = arena_new<ArenaVec<uint16_t>>(arena, arena);
        if (!iv || !pv || !e0 || !e1 || !pl || !binfo.push_back(bi) || !blk_insts.push_back(iv) ||
            !blk_params.push_back(pv) || !blk_edge0.push_back(e0) || !blk_edge1.push_back(e1) ||
            !blk_param_locals.push_back(pl) || !in_state.push_back(BlockOutState{})) {
            failed = true;
            return INVALID_BLOCK;
        }
        return id;
    }

    ValId emit_const_i64(BlockId blk, int64_t v) noexcept {
        const uint16_t cid = static_cast<uint16_t>(g.add_const_i64(v));
        const ValId id = emit_v(blk, ValMeta{RepKind::Int64, OwnKind::Unboxed, val_flags::VF_CONST_VAL, 0u, 0u, cid},
                                MidInst{.op = MidOp::ConstI64, .imm = static_cast<int32_t>(cid)});
        if (id != INVALID_VAL) {
            val_const_i64[id] = v; val_has_ci64[id] = 1u;
            if (v >= -(1LL << 53) && v <= (1LL << 53)) val_exact_f64_i64[id] = 1u;
        }
        return id;
    }

    ValId emit_const_f64(BlockId blk, double v) noexcept {
        const uint16_t cid = static_cast<uint16_t>(g.add_const_f64(v));
        const ValId id = emit_v(blk, ValMeta{RepKind::Float64, OwnKind::Unboxed, val_flags::VF_CONST_VAL, 0u, 0u, cid},
                                MidInst{.op = MidOp::ConstF64, .imm = static_cast<int32_t>(cid)});
        if (id != INVALID_VAL) { val_const_f64[id] = v; val_has_cf64[id] = 1u; }
        return id;
    }

    ValId emit_const_bool(BlockId blk, bool v) noexcept {
        const ValId id = emit_v(blk, ValMeta{RepKind::Bool, OwnKind::Unboxed, val_flags::VF_CONST_VAL},
                                MidInst{.op = MidOp::ConstBool, .imm = v ? 1 : 0});
        if (id != INVALID_VAL) { val_const_i64[id] = v ? 1 : 0; val_has_ci64[id] = 1u; }
        return id;
    }

    ValId emit_const_py(BlockId blk, PyObject* o) noexcept {
        if (!o) return emit_v(blk, ValMeta{RepKind::PyObj, OwnKind::Immortal, val_flags::VF_NULLABLE}, MidInst{.op = MidOp::ConstNull});
        g.keep_py_ref(o);
        const int32_t cidx = g.add_const_py(o);
        ValMeta m = mk_obj(OwnKind::Immortal, Py_TYPE(o), val_flags::VF_NON_NULL | val_flags::VF_CONST_VAL);
        m.extra_id = static_cast<uint16_t>(cidx);
        return emit_v(blk, m, MidInst{.op = MidOp::ConstPyObj, .imm = cidx}, o);
    }

    ValId emit_const_from_py(BlockId blk, PyObject* o) noexcept {
        if (!o) return emit_const_py(blk, nullptr);
        if (PyBool_Check(o)) return emit_const_bool(blk, o == Py_True);
        if (PyLong_CheckExact(o)) {
            int ovf = 0;
            const long long iv = PyLong_AsLongLongAndOverflow(o, &ovf);
            if (!ovf && !(iv == -1 && PyErr_Occurred())) return emit_const_i64(blk, static_cast<int64_t>(iv));
            PyErr_Clear();
            return emit_const_py(blk, o);
        }
        if (PyFloat_CheckExact(o)) return emit_const_f64(blk, PyFloat_AS_DOUBLE(o));
        return emit_const_py(blk, o);
    }

    ValId ensure_pyobj(BlockId blk, ValId v) noexcept {
        if (v == INVALID_VAL || v >= g.vals.size()) return emit_const_py(blk, Py_None);
        const auto m = g.vals[v];
        if (m.rep == RepKind::PyObj) return v;
        if (m.rep == RepKind::TaggedVal) return emit_v(blk, mk_obj(OwnKind::Owned), MidInst{.op = MidOp::BoxTagged, .a = v});
        if (m.rep == RepKind::Int64) return emit_v(blk, mk_obj(OwnKind::Owned, &PyLong_Type), MidInst{.op = MidOp::BoxI64, .a = v});
        if (m.rep == RepKind::Float64) return emit_v(blk, mk_obj(OwnKind::Owned, &PyFloat_Type), MidInst{.op = MidOp::BoxF64, .a = v});
        if (m.rep == RepKind::Bool) return emit_v(blk, mk_obj(OwnKind::Immortal, &PyBool_Type), MidInst{.op = MidOp::BoxBool, .a = v});
        if (m.rep == RepKind::VirtualObj || m.rep == RepKind::VirtualTuple) {
            ValMeta om{RepKind::PyObj, OwnKind::Owned, val_flags::VF_NON_NULL | val_flags::VF_EXACT_TYPE, 0u, m.type_id, m.extra_id};
            return emit_v(blk, om, MidInst{.op = MidOp::CommitAlloc, .a = v, .imm = static_cast<int32_t>(m.extra_id)});
        }
        if (m.rep == RepKind::LocalDict) {
            for (auto& ld : g.local_dicts) if (ld.dict_val == v) ld.escaped = 1u;
            return emit_v(blk, mk_obj(OwnKind::Owned, &PyDict_Type), MidInst{.op = MidOp::LocalDictMaterialize, .a = v});
        }
        return v;
    }

    ValId ensure_i64(BlockId blk, ValId v) noexcept {
        if (v == INVALID_VAL || v >= g.vals.size()) return emit_const_i64(blk, 0);
        const RepKind r = g.vals[v].rep;
        if (r == RepKind::Int64) return v;
        if (r == RepKind::Bool) return emit_v(blk, ValMeta{RepKind::Int64, OwnKind::Unboxed}, MidInst{.op = MidOp::Copy, .a = v});
        return emit_v(blk, ValMeta{RepKind::Int64, OwnKind::Unboxed}, MidInst{.op = MidOp::UnboxI64, .a = ensure_pyobj(blk, v)});
    }

    ValId ensure_f64(BlockId blk, ValId v, uint8_t total_mode = 0u) noexcept {
        if (v == INVALID_VAL || v >= g.vals.size()) return emit_const_f64(blk, 0.0);
        const RepKind r = g.vals[v].rep;
        if (r == RepKind::Float64) return v;
        if (r == RepKind::Int64 || r == RepKind::Bool) return emit_v(blk, ValMeta{RepKind::Float64, OwnKind::Unboxed}, MidInst{.op = MidOp::CvtI64ToF64, .a = v});
        return emit_v(blk, ValMeta{RepKind::Float64, OwnKind::Unboxed}, MidInst{.op = MidOp::UnboxF64, .sub_op = total_mode, .a = ensure_pyobj(blk, v)});
    }

    ValId ensure_bool(BlockId blk, ValId v) noexcept {
        if (v == INVALID_VAL || v >= g.vals.size()) return emit_const_bool(blk, false);
        const RepKind r = g.vals[v].rep;
        if (r == RepKind::Bool) return v;
        if (r == RepKind::Int64 || r == RepKind::Float64) return emit_v(blk, ValMeta{RepKind::Bool, OwnKind::Unboxed}, MidInst{.op = MidOp::ToBoolPure, .a = v});
        if (r == RepKind::TaggedVal) return emit_v(blk, ValMeta{RepKind::Bool, OwnKind::Unboxed}, MidInst{.op = MidOp::ToBool, .a = v});
        return emit_v(blk, ValMeta{RepKind::Bool, OwnKind::Unboxed}, MidInst{.op = MidOp::ToBool, .a = ensure_pyobj(blk, v)});
    }

    ValId convert_to_rep(BlockId blk, ValId v, RepKind tgt) noexcept {
        if (v == INVALID_VAL) {
            if (tgt == RepKind::Int64) return emit_const_i64(blk, 0);
            if (tgt == RepKind::Float64) return emit_const_f64(blk, 0.0);
            if (tgt == RepKind::Bool) return emit_const_bool(blk, false);
            return emit_const_py(blk, nullptr);
        }
        if (g.vals[v].rep == tgt) return v;
        if (tgt == RepKind::Int64) return ensure_i64(blk, v);
        if (tgt == RepKind::Float64) return ensure_f64(blk, v);
        if (tgt == RepKind::Bool) return ensure_bool(blk, v);
        if (tgt == RepKind::PyObj) return ensure_pyobj(blk, v);
        return v;
    }

    ValId resolve_span_val(ValId v) const noexcept {
        if (v == INVALID_VAL) return INVALID_VAL;
        if (g.vals[v].rep == RepKind::Span) return v;
        for (uint16_t p = 0; p < g.num_params; ++p) {
            if (g.param_vals[p] == v && g.param_span_vals[p] != INVALID_VAL) return g.param_span_vals[p];
        }
        return INVALID_VAL;
    }

    // Extract LocalDict key argument(s) (1 for I64To*, 2 for PairI64To* VirtualTuple); returns 0 if incompatible.
    uint16_t pack_ldict_key(BlockId blk, LocalDictKind ldk, ValId key_v, ValId out[3]) noexcept {
        if ((ldk == LocalDictKind::PairI64ToI64 || ldk == LocalDictKind::PairI64ToObj) &&
            key_v != INVALID_VAL && g.vals[key_v].rep == RepKind::VirtualTuple &&
            g.vals[key_v].extra_id < g.virtual_schemas.size()) {
            const auto& sc = g.virtual_schemas[g.vals[key_v].extra_id];
            if (sc.num_fields == 2u && sc.field_reps[0] == RepKind::Int64 && sc.field_reps[1] == RepKind::Int64) {
                out[0] = emit_v(blk, ValMeta{RepKind::Int64, OwnKind::Unboxed}, MidInst{.op = MidOp::LoadVirtualField, .a = key_v, .imm = 0});
                out[1] = emit_v(blk, ValMeta{RepKind::Int64, OwnKind::Unboxed}, MidInst{.op = MidOp::LoadVirtualField, .a = key_v, .imm = 1});
                return 2u;
            }
        }
        if ((ldk == LocalDictKind::I64ToI64 || ldk == LocalDictKind::I64ToObj) && key_v != INVALID_VAL &&
            (g.vals[key_v].rep == RepKind::Int64 || g.vals[key_v].rep == RepKind::PyObj)) {
            out[0] = ensure_i64(blk, key_v);
            return 1u;
        }
        return 0u;
    }

    ValId emit_virtual_tuple(BlockId blk, std::span<const ValId> vals) noexcept {
        VirtualSchema sc{};
        sc.cls = &PyTuple_Type; sc.num_fields = static_cast<uint8_t>(vals.size()); sc.is_tuple = 1u;
        for (size_t i = 0; i < vals.size(); ++i) sc.field_reps[i] = (vals[i] != INVALID_VAL) ? g.vals[vals[i]].rep : RepKind::PyObj;
        const uint16_t sid = static_cast<uint16_t>(g.virtual_schemas.size());
        if (!g.virtual_schemas.push_back(sc)) { failed = true; return INVALID_VAL; }
        ValMeta vm{RepKind::VirtualTuple, OwnKind::Unboxed, val_flags::VF_NON_NULL | val_flags::VF_EXACT_TYPE,
                   static_cast<uint8_t>(vals.size()), g.intern_type(&PyTuple_Type), sid};
        const ValId vt = emit_v(blk, vm, MidInst{.op = MidOp::AllocVirtualTuple, .imm = static_cast<int32_t>(sid)});
        for (size_t i = 0; i < vals.size(); ++i) emit(blk, MidInst{.op = MidOp::StoreVirtualField, .a = vt, .b = vals[i], .imm = static_cast<int32_t>(i)});
        return vt;
    }

    StackSlot emit_build_seq(BlockId blk, MidOp op, PyTypeObject* tp, std::span<const ValId> vargs, uint16_t count_arg) noexcept {
        const uint16_t off = g.push_op_args(vargs);
        const ValId d = emit_v(blk, mk_obj(OwnKind::Owned, tp), MidInst{.op = op, .a = off, .b = count_arg});
        StackSlot ss = StackSlot::of(d);
        if (op == MidOp::PyBuildList && count_arg == 1 && !vargs.empty()) ss.iter_aux1 = vargs[0];
        return ss;
    }

    StackSlot emit_watched_int_dict_call(BlockId blk, PyObject* d, std::span<const ValId> wargs, uint8_t sub_base, bool all_small) noexcept {
        g.unit->watched_dict_keys.push_back({d, nullptr, nullptr});
        const uint16_t off = g.push_op_args(wargs);
        const int32_t dc = static_cast<int32_t>(g.const_py_pool.size());
        (void)g.const_py_pool.push_back(g.keep_py_ref(d));
        const ValId rv = emit_v(blk, ValMeta{RepKind::Int64, OwnKind::Unboxed},
                                MidInst{.op = MidOp::CallNativeC, .sub_op = static_cast<uint8_t>(sub_base + (all_small ? 1u : 0u)),
                                        .a = off, .b = static_cast<ValId>(wargs.size()), .imm = dc});
        if (g.unit) ++g.unit->fast_ops;
        return StackSlot::of(rv);
    }

    StackSlot emit_contains_op(BlockId blk, const StackSlot& seq, const StackSlot& item, bool invert) noexcept {
        if (seq.val != INVALID_VAL && g.vals[seq.val].rep == RepKind::LocalDict) {
            const auto ldk = static_cast<LocalDictKind>(g.vals[seq.val].aux_tag);
            ValId kargs[3]{};
            if (const uint16_t nk = pack_ldict_key(blk, ldk, item.val, kargs); nk > 0u) {
                const ValId d = emit_v(blk, ValMeta{RepKind::Bool, OwnKind::Unboxed},
                                       MidInst{.op = MidOp::LocalDictContains, .sub_op = static_cast<uint8_t>(ldk),
                                               .a = seq.val, .b = g.push_op_args({kargs, nk}), .c = nk, .imm = invert ? 1 : 0});
                if (g.unit) ++g.unit->fast_ops;
                return StackSlot::of(d);
            }
            ldict_tainted = true;
        }
        if (seq.known_const && PyTuple_CheckExact(seq.known_const) &&
            PyTuple_GET_SIZE(seq.known_const) >= 1 && PyTuple_GET_SIZE(seq.known_const) <= 7) {
            uint64_t packed = static_cast<uint64_t>(PyTuple_GET_SIZE(seq.known_const)) | (invert ? 8ULL : 0ULL);
            bool all_a1 = true;
            for (Py_ssize_t k = 0; k < PyTuple_GET_SIZE(seq.known_const); ++k) {
                PyObject* el = PyTuple_GET_ITEM(seq.known_const, k);
                if (!el || !PyUnicode_CheckExact(el) || PyUnicode_GET_LENGTH(el) != 1 ||
                    PyUnicode_KIND(el) != 1 || PyUnicode_1BYTE_DATA(el)[0] >= 128u) { all_a1 = false; break; }
                packed |= (static_cast<uint64_t>(PyUnicode_1BYTE_DATA(el)[0]) << static_cast<unsigned>(8 + k * 8));
            }
            if (all_a1) {
                ValId sargs[1] = {ensure_pyobj(blk, item.val)};
                const int32_t cidx = static_cast<int32_t>(g.const_i64_pool.size());
                (void)g.const_i64_pool.push_back(static_cast<int64_t>(packed));
                const ValId d = emit_v(blk, ValMeta{RepKind::Bool, OwnKind::Unboxed},
                                       MidInst{.op = MidOp::CallNativeC, .sub_op = 7u, .a = g.push_op_args(sargs), .b = 1u, .imm = cidx});
                if (g.unit) ++g.unit->fast_ops;
                return StackSlot::of(d);
            }
        }
        return StackSlot::of(emit_v(blk, ValMeta{RepKind::Bool, OwnKind::Unboxed},
                                    MidInst{.op = MidOp::PyContainsOp, .sub_op = static_cast<uint8_t>(invert ? 1u : 0u),
                                            .a = ensure_pyobj(blk, seq.val), .b = ensure_pyobj(blk, item.val)}));
    }

    StackSlot emit_unary_neg(BlockId blk, const StackSlot& x) noexcept {
        const RepKind r = (x.val != INVALID_VAL) ? g.vals[x.val].rep : RepKind::PyObj;
        if (r == RepKind::Float64) return StackSlot::of(emit_v(blk, ValMeta{RepKind::Float64, OwnKind::Unboxed}, MidInst{.op = MidOp::NegF64, .a = x.val}));
        if (r == RepKind::Int64 || r == RepKind::Bool) return StackSlot::of(emit_v(blk, ValMeta{RepKind::Int64, OwnKind::Unboxed}, MidInst{.op = MidOp::NegI64Ovf, .a = ensure_i64(blk, x.val)}));
        return StackSlot::of(emit_v(blk, mk_obj(), MidInst{.op = MidOp::PyUnaryNeg, .a = ensure_pyobj(blk, x.val)}));
    }

    StackSlot emit_unary_not(BlockId blk, const StackSlot& x) noexcept {
        return StackSlot::of(emit_v(blk, ValMeta{RepKind::Bool, OwnKind::Unboxed},
                                    MidInst{.op = MidOp::CmpI64, .sub_op = static_cast<uint8_t>(CondCode::Eq),
                                            .a = ensure_bool(blk, x.val), .b = emit_const_i64(blk, 0)}));
    }

    uint16_t intern_name(PyObject* nm) noexcept {
        for (size_t i = 0; i < g.name_table.size(); ++i) if (g.name_table[i] == nm) return static_cast<uint16_t>(i);
        g.keep_py_ref(nm);
        const uint16_t id = static_cast<uint16_t>(g.name_table.size());
        if (!g.name_table.push_back(nm)) failed = true;
        return id;
    }

    uint16_t add_attr_site(PyObject* name, PyTypeObject* seed_tp = nullptr) noexcept {
        AttrSiteMeta am{};
        am.name = g.keep_py_ref(name);
        if (seed_tp && seed_tp->tp_version_tag != 0u) {
            if (const SpecAttrLayout lay = spec_resolve_attr_layout(seed_tp, name, g.unit); lay.found) {
                am.seed_tp = seed_tp; am.seed_ver = seed_tp->tp_version_tag;
                am.byte_off = lay.offset; am.slot_idx = lay.slot_idx;
                am.is_slot = lay.is_slot ? 1u : 0u; am.can_store = lay.can_store ? 1u : 0u;
            }
        }
        const uint16_t id = static_cast<uint16_t>(g.attr_sites.size());
        if (!g.attr_sites.push_back(am)) failed = true;
        return id;
    }

    uint16_t add_meth_site(PyObject* name, PyTypeObject* seed_tp = nullptr, PyFunctionObject* seed_fn = nullptr,
                           uint32_t seed_ver = 0u, PyObject* kwnames = nullptr) noexcept {
        MethSiteMeta mm{g.keep_py_ref(name), seed_tp, seed_fn, seed_ver, kwnames ? g.keep_py_ref(kwnames) : nullptr};
        const uint16_t id = static_cast<uint16_t>(g.meth_sites.size());
        if (!g.meth_sites.push_back(mm)) failed = true;
        return id;
    }

    bool decode_and_discover_cfg() noexcept {
        const Py_ssize_t clen = Py_SIZE(co);
        if (clen <= 0 || clen > 16384 || co->co_nlocalsplus > static_cast<int>(MAX_LOCAL_SLOTS)) return false;
        const uint16_t orig_nlocals = static_cast<uint16_t>(co->co_nlocalsplus);
        g.num_params = static_cast<uint16_t>(nargs);
        g.num_locals = (orig_nlocals + 8u <= MAX_LOCAL_SLOTS) ? static_cast<uint16_t>(orig_nlocals + 8u) : orig_nlocals;
        if (!pc_to_bc.resize(static_cast<size_t>(clen), -1) || !pc_to_block.resize(static_cast<size_t>(clen), INVALID_BLOCK) ||
            !g.pc_to_line.resize_zeroed(static_cast<size_t>(clen)) || !local_must_nullable.resize_zeroed(g.num_locals) ||
            !local_comp_cleared.resize_zeroed(g.num_locals) || !local_is_ldict.resize_zeroed(g.num_locals) ||
            !local_join_rep.resize(g.num_locals, RepKind::Void) || !local_join_tp.resize(g.num_locals, nullptr) ||
            !local_join_aux.resize_zeroed(g.num_locals) || !local_aux_conflict.resize_zeroed(g.num_locals) ||
            !param_span_map.resize(g.num_params, INVALID_VAL) || !param_mutated.resize_zeroed(g.num_params)) return false;

        ArenaVec<uint16_t> exc_targets(arena);
        if (!validate_pep709_exc_table(co, arena, exc_targets)) return false;
        ArenaVec<uint8_t> is_leader(arena);
        if (!is_leader.resize_zeroed(static_cast<size_t>(clen))) return false;
        is_leader[0] = 1u;

        uint8_t prev_b = 0, prev2_b = 0;
        int prev_a = -1, prev2_a = -1;
        LocalBits seen_def_before{}, cleared_by_comp{};
        for (uint16_t p = 0; p < g.num_params; ++p) seen_def_before.set(p);

        const bool ok_dec = rt::for_each_bytecode<true>(co, [&](const rt::DecodedBc& ins) {
            if (ins.pc < 0 || ins.pc >= clen) return false;
            const uint32_t idx = static_cast<uint32_t>(bcs.size());
            if (!bcs.push_back(ins)) return false;
            pc_to_bc[static_cast<size_t>(ins.pc)] = static_cast<int32_t>(idx);
            g.pc_to_line[static_cast<size_t>(ins.pc)] = ins.py_line;

            const uint8_t b = ins.base_op;
            if (b == PUSH_EXC_INFO || b == CHECK_EXC_MATCH || b == POP_EXCEPT) return false;
            if (b == STORE_GLOBAL && ins.arg < PyTuple_GET_SIZE(co->co_names)) (void)mutated_globals.insert(PyTuple_GET_ITEM(co->co_names, ins.arg));
            if ((b == LOAD_FAST_CHECK || b == DELETE_FAST) && ins.arg >= 0 && ins.arg < g.num_locals) local_must_nullable[static_cast<size_t>(ins.arg)] = 1u;
            else if (b == LOAD_FAST_AND_CLEAR && ins.arg >= 0 && ins.arg < g.num_locals) {
                if (seen_def_before.test(static_cast<uint32_t>(ins.arg))) local_must_nullable[static_cast<size_t>(ins.arg)] = 1u;
                else { cleared_by_comp.set(static_cast<uint32_t>(ins.arg)); local_comp_cleared[static_cast<size_t>(ins.arg)] = 1u; }
            }
            auto mark_seen = [&](int s) noexcept {
                if (s >= 0 && s < g.num_locals && !cleared_by_comp.test(static_cast<uint32_t>(s))) seen_def_before.set(static_cast<uint32_t>(s));
            };
            if (b == STORE_FAST) mark_seen(ins.arg);
            else if (b == STORE_FAST_LOAD_FAST) mark_seen((ins.arg >> 4) & 0xF);
            else if (b == STORE_FAST_STORE_FAST) { mark_seen((ins.arg >> 4) & 0xF); mark_seen(ins.arg & 0xF); }
            if (b == STORE_SUBSCR) {
                int cslot = -1;
                if (prev_b == LOAD_FAST_LOAD_FAST || prev_b == LOAD_FAST_BORROW_LOAD_FAST_BORROW) cslot = (prev_a >> 4) & 0xF;
                else if (prev2_b == LOAD_FAST_LOAD_FAST || prev2_b == LOAD_FAST_BORROW_LOAD_FAST_BORROW) cslot = prev2_a & 0xF;
                else if (prev2_b == LOAD_FAST || prev2_b == LOAD_FAST_BORROW) cslot = prev2_a;
                else if (prev_b == LOAD_FAST || prev_b == LOAD_FAST_BORROW) cslot = prev_a;
                if (cslot >= 0 && cslot < g.num_params) param_mutated[static_cast<size_t>(cslot)] = 1u;
            }
            const int32_t tgt = branch_target_pc(ins);
            if (tgt >= 0 && tgt < clen) { is_leader[static_cast<size_t>(tgt)] = 1u; if (tgt <= ins.pc) g.has_loop = 1u; }
            if (is_jump_or_term_op(b) && ins.npc < clen) is_leader[static_cast<size_t>(ins.npc)] = 1u;
            prev2_b = prev_b; prev2_a = prev_a; prev_b = b; prev_a = ins.arg;
            return true;
        });
        if (!ok_dec || bcs.empty() || arena.oom()) return false;

        for (uint16_t tpc : exc_targets) if (tpc < clen) is_leader[tpc] = 1u;
        if (alloc_block(0u, 0u, 0u) != 0u || failed) return false;
        for (uint32_t i = 0; i < bcs.size();) {
            uint32_t j = i + 1u;
            while (j < bcs.size() && is_leader[static_cast<size_t>(bcs[j].pc)] == 0u) ++j;
            const BlockId bid = alloc_block(static_cast<uint16_t>(bcs[i].pc), i, j);
            if (failed) return false;
            for (uint32_t k = i; k < j; ++k) pc_to_block[static_cast<size_t>(bcs[k].pc)] = bid;
            i = j;
        }
        binfo[0].succ0_blk = 1u; binfo[1].pred_count = 1u;

        // Fail closed on any exception handler that is not a pure PEP 709 comprehension local-restore + RERAISE.
        for (uint16_t tpc : exc_targets) {
            if (tpc >= clen || pc_to_block[tpc] == INVALID_BLOCK) return false;
            const auto& hbi = binfo[pc_to_block[tpc]];
            if (hbi.bc_begin >= hbi.bc_end || bcs[hbi.bc_end - 1u].base_op != RERAISE) return false;
            for (uint32_t k = hbi.bc_begin; k + 1u < hbi.bc_end; ++k) {
                const uint8_t hop = bcs[k].base_op;
                if (hop != SWAP && hop != POP_TOP && hop != STORE_FAST && hop != DELETE_FAST) return false;
            }
        }

        for (BlockId bid = 1u; bid < binfo.size(); ++bid) {
            auto& bi = binfo[bid];
            for (uint32_t k = bi.bc_begin; k < bi.bc_end; ++k) {
                const uint8_t b = bcs[k].base_op; const int a = bcs[k].arg;
                auto mark_use = [&](int s) noexcept { if (s >= 0 && s < g.num_locals && !bi.def_b.test(static_cast<uint32_t>(s))) bi.use_b.set(static_cast<uint32_t>(s)); };
                auto mark_def = [&](int s) noexcept { if (s >= 0 && s < g.num_locals) { bi.def_b.set(static_cast<uint32_t>(s)); any_local_def.set(static_cast<uint32_t>(s)); } };
                if (b == LOAD_FAST || b == LOAD_FAST_BORROW || b == LOAD_FAST_CHECK) mark_use(a);
                else if (b == LOAD_FAST_AND_CLEAR) { mark_use(a); mark_def(a); }
                else if (b == LOAD_FAST_LOAD_FAST || b == LOAD_FAST_BORROW_LOAD_FAST_BORROW) { mark_use((a >> 4) & 0xF); mark_use(a & 0xF); }
                else if (b == STORE_FAST || b == DELETE_FAST) mark_def(a);
                else if (b == STORE_FAST_STORE_FAST) { mark_def((a >> 4) & 0xF); mark_def(a & 0xF); }
                else if (b == STORE_FAST_LOAD_FAST) { mark_def((a >> 4) & 0xF); mark_use(a & 0xF); }
            }
            const auto& last = bcs[bi.bc_end - 1u];
            const int32_t tgt = branch_target_pc(last);
            const BlockId fall_blk = (op_falls_through(last.base_op) && last.npc < clen) ? pc_to_block[static_cast<size_t>(last.npc)] : INVALID_BLOCK;
            const BlockId tgt_blk = (tgt >= 0 && tgt < clen) ? pc_to_block[static_cast<size_t>(tgt)] : INVALID_BLOCK;
            auto link = [&](BlockId& slot, BlockId sb) noexcept { slot = sb; if (sb != INVALID_BLOCK) ++binfo[sb].pred_count; };
            if (last.base_op == JUMP_FORWARD || last.base_op == JUMP_BACKWARD || last.base_op == JUMP_BACKWARD_NO_INTERRUPT) {
                link(bi.succ0_blk, tgt_blk);
                if (tgt_blk != INVALID_BLOCK && tgt <= last.pc) binfo[tgt_blk].is_loop_hdr = 1u;
            } else if (last.base_op == FOR_ITER) {
                link(bi.succ0_blk, fall_blk); link(bi.succ1_blk, tgt_blk);
            } else if (tgt_blk != INVALID_BLOCK) {
                link(bi.succ0_blk, tgt_blk); link(bi.succ1_blk, fall_blk);
            } else {
                link(bi.succ0_blk, fall_blk);
            }
        }
        for (BlockId bid = 1u; bid < binfo.size(); ++bid) {
            if (binfo[bid].pred_count > 1u || binfo[bid].is_loop_hdr) binfo[bid].is_join = 1u;
        }
        bool changed = true;
        for (int iter = 0; changed && iter < 64; ++iter) {
            changed = false;
            for (BlockId bid = static_cast<BlockId>(binfo.size()); bid-- > 1u;) {
                auto& bi = binfo[bid];
                LocalBits out{};
                if (bi.succ0_blk != INVALID_BLOCK) (void)out.or_with(binfo[bi.succ0_blk].live_in);
                if (bi.succ1_blk != INVALID_BLOCK) (void)out.or_with(binfo[bi.succ1_blk].live_in);
                bi.live_out = out;
                LocalBits in = bi.use_b;
                for (int k = 0; k < 4; ++k) in.w[k] |= (out.w[k] & ~bi.def_b.w[k]);
                if (bi.live_in.or_with(in)) changed = true;
            }
        }
        return !arena.oom();
    }

    void detect_local_dicts() noexcept {
        if (!g.policy.allow_local_dicts) return;
        ArenaVec<uint8_t> cand(arena);
        if (!cand.resize_zeroed(g.num_locals)) return;
        bool has_any_pair = false;
        for (size_t i = 0; i < bcs.size(); ++i) {
            if (bcs[i].base_op == BUILD_TUPLE && bcs[i].arg == 2) has_any_pair = true;
            if (i + 1 < bcs.size() && bcs[i].base_op == BUILD_MAP && bcs[i].arg == 0 &&
                bcs[i + 1].base_op == STORE_FAST && bcs[i + 1].arg < g.num_locals) {
                cand[static_cast<size_t>(bcs[i + 1].arg)] = 1u;
            }
        }
        auto is_simple_key_push = [](uint8_t op) noexcept { return op == LOAD_FAST || op == LOAD_FAST_BORROW || op == LOAD_FAST_CHECK || op == LOAD_CONST || op == LOAD_SMALL_INT; };
        auto is_subscr_op = [](const rt::DecodedBc& bc) noexcept { return (bc.base_op == BINARY_OP && bc.arg == 26) || bc.base_op == STORE_SUBSCR || bc.base_op == DELETE_SUBSCR; };
        auto is_non_int_val_bc = [&](const rt::DecodedBc& bc) noexcept {
            const uint8_t op = bc.base_op;
            if (op == BUILD_LIST || op == BUILD_TUPLE || op == BUILD_MAP || op == BUILD_SET || op == COMPARE_OP || op == CONTAINS_OP || op == IS_OP || op == UNARY_NOT || op == TO_BOOL) return true;
            if (op == LOAD_CONST && bc.arg >= 0 && bc.arg < PyTuple_GET_SIZE(co->co_consts)) { PyObject* c = PyTuple_GET_ITEM(co->co_consts, bc.arg); return !PyLong_CheckExact(c) || PyBool_Check(c); }
            return false;
        };
        for (uint16_t s = 0; s < g.num_locals; ++s) {
            if (!cand[s]) continue;
            bool saw_pair = false, saw_obj_v = false, saw_op = false, disq = false;
            int defs = 0;
            for (size_t i = 0; i < bcs.size(); ++i) {
                const auto& ins = bcs[i]; const uint8_t b = ins.base_op;
                if (bc_stores_local(ins, s)) {
                    if (++defs > 1 || i == 0 || bcs[i - 1].base_op != BUILD_MAP || bcs[i - 1].arg != 0) { disq = true; break; }
                }
                const bool is_single = (b == LOAD_FAST || b == LOAD_FAST_BORROW || b == LOAD_FAST_CHECK) && ins.arg == s;
                const bool is_pair_ld = (b == LOAD_FAST_LOAD_FAST || b == LOAD_FAST_BORROW_LOAD_FAST_BORROW) &&
                                        (((ins.arg >> 4) & 0xF) == s || (ins.arg & 0xF) == s);
                if (!is_single && !is_pair_ld) continue;
                bool safe = false;
                if (i + 1 < bcs.size()) {
                    const auto& n1 = bcs[i + 1];
                    auto check_dict_use = [&]() noexcept {
                        if (n1.base_op == CONTAINS_OP) { safe = saw_op = true; }
                        else if (n1.base_op == LOAD_ATTR && (n1.arg & 1) != 0) {
                            const std::string_view sv = rt::py_unicode_sv(PyTuple_GET_ITEM(co->co_names, n1.arg >> 1));
                            if (sv == "get" || sv == "pop") {
                                safe = saw_op = true;
                                if (sv == "get" && i + 3 < bcs.size() && bcs[i + 3].base_op == CALL && bcs[i + 3].arg == 1) saw_obj_v = true;
                                if (i + 4 < bcs.size() && bcs[i + 4].base_op == CALL && bcs[i + 4].arg == 2 && is_non_int_val_bc(bcs[i + 3])) saw_obj_v = true;
                            } else if (sv == "items" && i + 3 < bcs.size() && bcs[i + 2].base_op == CALL && bcs[i + 2].arg == 0 &&
                                       bcs[i + 3].base_op == GET_ITER) {
                                safe = saw_op = true;
                            }
                        } else if (is_simple_key_push(n1.base_op) && i + 2 < bcs.size() && is_subscr_op(bcs[i + 2])) {
                            safe = saw_op = true;
                        }
                    };
                    if (is_pair_ld) {
                        const int s0 = (ins.arg >> 4) & 0xF, s1 = ins.arg & 0xF;
                        if (s0 == s && s1 == s) { disq = true; break; }
                        if (s0 == s) { if (is_subscr_op(n1)) safe = saw_op = true; }
                        else check_dict_use();
                    } else {
                        check_dict_use();
                        if (!safe && (n1.base_op == LOAD_FAST_LOAD_FAST || n1.base_op == LOAD_FAST_BORROW_LOAD_FAST_BORROW) &&
                            i + 3 < bcs.size() && bcs[i + 2].base_op == BUILD_TUPLE && bcs[i + 2].arg == 2 && is_subscr_op(bcs[i + 3])) {
                            safe = saw_op = true; saw_pair = true;
                        } else if (!safe && n1.base_op == CALL && n1.arg == 1 && i >= 1 && bcs[i - 1].base_op == LOAD_GLOBAL &&
                                   (bcs[i - 1].arg >> 1) < PyTuple_GET_SIZE(co->co_names)) {
                            PyObject* gno = PyTuple_GET_ITEM(co->co_names, bcs[i - 1].arg >> 1);
                            PyObject* hit = nullptr;
                            if (rt::py_unicode_sv(gno) == "len" && !mutated_globals.contains(gno) &&
                                lookup_fn_global_or_builtin(fn, gno, g, false, hit) && is_builtin_cfunc_named(hit, "len")) safe = saw_op = true;
                            Py_XDECREF(hit);
                        }
                    }
                    if (i >= 1 && is_non_int_val_bc(bcs[i - 1])) saw_obj_v = true;
                    if ((i + 2 < bcs.size() && bcs[i + 2].base_op == BUILD_TUPLE && bcs[i + 2].arg == 2) ||
                        (i + 1 < bcs.size() && bcs[i + 1].base_op == BUILD_TUPLE && bcs[i + 1].arg == 2) ||
                        (i >= 2 && bcs[i - 2].base_op == BUILD_TUPLE && bcs[i - 2].arg == 2)) saw_pair = true;
                }
                if (!safe) { disq = true; break; }
            }
            if (!disq && saw_op) {
                saw_pair |= has_any_pair;
                const LocalDictKind kind = saw_pair ? (saw_obj_v ? LocalDictKind::PairI64ToObj : LocalDictKind::PairI64ToI64)
                                                    : (saw_obj_v ? LocalDictKind::I64ToObj : LocalDictKind::I64ToI64);
                local_is_ldict[s] = static_cast<uint8_t>(kind);
            }
        }
    }

    bool emit_entry_prologue(ArenaVec<StackSlot>& entry_locals) noexcept {
        if (!entry_locals.resize(g.num_locals) || !g.param_vals.resize(g.num_params, INVALID_VAL) ||
            !g.param_span_vals.resize(g.num_params, INVALID_VAL)) return false;
        cur_pc = 0u; cur_blk = 0u;
        PyTypeObject* sample_self_tp = (nargs > 0 && sample_args && sample_args[0] && (Py_TYPE(sample_args[0])->tp_flags & Py_TPFLAGS_HEAPTYPE))
                                           ? Py_TYPE(sample_args[0]) : nullptr;
        if (g.unit) g.unit->compiled_param_hints = hints;

        // Lightweight global-call, prim-dict, & self-attr classifier (`call_kind`: 1=pure_global; `stk_t`: 1=pure_fn, 2=slot0_self).
        ArenaVec<uint8_t> call_kind(arena);
        ArenaVec<PyObject*> used_wdicts(arena);
        bool has_non_self_attr = false;
        if (!call_kind.resize_zeroed(bcs.size())) return false;
        {
            uint8_t stk_t[64]{};
            int sp = 0;
            auto push_t = [&](uint8_t t) noexcept { if (sp < 64) stk_t[sp++] = t; else sp = 0; };
            auto pop_n = [&](int n) noexcept { sp = (sp >= n) ? (sp - n) : 0; };
            for (size_t bi_i = 0; bi_i < bcs.size(); ++bi_i) {
                const auto& ins = bcs[bi_i];
                if (const BlockId bh = (ins.pc < static_cast<int>(pc_to_block.size())) ? pc_to_block[static_cast<size_t>(ins.pc)] : INVALID_BLOCK;
                    bh != INVALID_BLOCK && binfo[bh].bc_begin == static_cast<uint32_t>(bi_i)) sp = 0;
                const uint8_t op = ins.base_op;
                if (op == LOAD_GLOBAL && (ins.arg >> 1) < PyTuple_GET_SIZE(co->co_names)) {
                    PyObject* gn_o = PyTuple_GET_ITEM(co->co_names, ins.arg >> 1);
                    uint8_t tag = 0u; PyObject* hit = nullptr;
                    if (!mutated_globals.contains(gn_o) && lookup_fn_global_or_builtin(fn, gn_o, g, false, hit) && hit) {
                        int ma = 0;
                        if (hit == reinterpret_cast<PyObject*>(&PyRange_Type) || hit == reinterpret_cast<PyObject*>(&PyFloat_Type) ||
                            hit == reinterpret_cast<PyObject*>(&PyLong_Type) || identify_libm_func(hit, ma) != LibmId::None ||
                            is_builtin_cfunc_named(hit, "len") || is_builtin_cfunc_named(hit, "abs") ||
                            is_builtin_cfunc_named(hit, "min") || is_builtin_cfunc_named(hit, "max")) tag = 1u;
                        else if ((ins.arg & 1) == 0 && PyDict_CheckExact(hit) && v16_rt_dict_all_exact_prim(hit) == 1) {
                            bool seen = false;
                            for (PyObject* e : used_wdicts) if (e == hit) { seen = true; break; }
                            if (!seen) (void)used_wdicts.push_back(hit);
                        }
                    }
                    Py_XDECREF(hit); push_t(tag); if (ins.arg & 1) push_t(0u);
                } else if (op == CALL) {
                    if (const int idx = sp - ins.arg - 2; idx >= 0 && stk_t[idx] == 1u) call_kind[bi_i] = 1u;
                    pop_n(ins.arg + 2); push_t(0u);
                } else if (op == LOAD_FAST || op == LOAD_FAST_BORROW || op == LOAD_FAST_CHECK) push_t(ins.arg == 0 ? 2u : 0u);
                else if (op == LOAD_CONST || op == LOAD_SMALL_INT || op == LOAD_COMMON_CONSTANT || op == LOAD_DEREF) push_t(0u);
                else if (op == LOAD_FAST_LOAD_FAST || op == LOAD_FAST_BORROW_LOAD_FAST_BORROW) {
                    push_t(((ins.arg >> 4) & 0xF) == 0 ? 2u : 0u); push_t((ins.arg & 0xF) == 0 ? 2u : 0u);
                } else if (op == COPY) push_t((ins.arg > 0 && ins.arg <= sp) ? stk_t[sp - ins.arg] : 0u);
                else if (op == SWAP) { if (ins.arg >= 2 && ins.arg <= sp) std::swap(stk_t[sp - 1], stk_t[sp - ins.arg]); else sp = 0; }
                else if (op == LOAD_ATTR) { if (sp < 1 || stk_t[sp - 1] != 2u) has_non_self_attr = true; pop_n(1); push_t(0u); if (ins.arg & 1) push_t(0u); }
                else if (op == STORE_ATTR) { if (sp < 1 || stk_t[sp - 1] != 2u) has_non_self_attr = true; pop_n(2); }
                else if (op == BINARY_OP || op == COMPARE_OP || op == CONTAINS_OP || op == IS_OP) { pop_n(2); push_t(0u); }
                else if (op == UNARY_NEGATIVE || op == UNARY_INVERT || op == UNARY_NOT || op == TO_BOOL || op == GET_ITER) { if (sp > 0) stk_t[sp - 1] = 0u; }
                else if (op == BUILD_TUPLE || op == BUILD_LIST || op == BUILD_SET || op == BUILD_MAP) { pop_n(op == BUILD_MAP ? ins.arg * 2 : ins.arg); push_t(0u); }
                else if (op == STORE_SUBSCR) pop_n(3);
                else if (op == DELETE_SUBSCR || op == STORE_FAST_STORE_FAST) pop_n(2);
                else if (op == POP_TOP || op == STORE_FAST || op == STORE_GLOBAL || op == DELETE_ATTR) pop_n(1);
                else if (op == STORE_FAST_LOAD_FAST) { pop_n(1); push_t((ins.arg & 0xF) == 0 ? 2u : 0u); }
                else sp = 0;
            }
        }

        for (Py_ssize_t i = 0; i < nargs; ++i) {
            const ParamHint ph = (i < static_cast<Py_ssize_t>(hints.size())) ? hints[static_cast<size_t>(i)] : ParamHint{};
            if (ph.kind != HintKind::None && g.unit) {
                g.unit->used_type_hints = true;
                if (i < 64) g.unit->hinted_param_mask |= (1ULL << static_cast<unsigned>(i));
            }
            const bool poly = (i < 64) && (((g.policy.param_poly_mask >> static_cast<unsigned>(i)) & 1ULL) != 0ULL) && ph.kind == HintKind::None;
            PyObject* sa = sample_args ? sample_args[i] : nullptr;
            const ValId raw_p = emit_v(0u, ValMeta{RepKind::PyObj, OwnKind::BorrowedRoot, val_flags::VF_NON_NULL | val_flags::VF_PARAM_ROOT},
                                       MidInst{.op = MidOp::Param, .imm = static_cast<int32_t>(i)});
            g.param_vals[static_cast<size_t>(i)] = raw_p;

            auto bind_unboxed = [&](ValId uv, ValType vt, RepKind rk) noexcept {
                unboxed_to_raw_param[uv] = raw_p;
                entry_locals[static_cast<size_t>(i)] = StackSlot::of(uv);
                if (g.unit && i < 16) g.unit->param_types[static_cast<size_t>(i)] = vt;
                local_join_rep[static_cast<size_t>(i)] = rk;
            };
            if (!poly && ((ph.kind == HintKind::Int64 && (!sa || (PyLong_CheckExact(sa) && !PyBool_Check(sa)))) ||
                          (ph.kind == HintKind::None && sa && PyLong_CheckExact(sa) && !PyBool_Check(sa)))) {
                const ValId iv = ensure_i64(0u, raw_p);
                if (sa && PyLong_CheckExact(sa)) {
                    int ovf = 0;
                    const long long sv = PyLong_AsLongLongAndOverflow(sa, &ovf);
                    const int32_t lim = (ovf == 0 && sv >= -(1LL << 20) && sv <= (1LL << 20)) ? (1 << 20)
                                      : (ovf == 0 && sv >= -(1LL << 28) && sv <= (1LL << 28)) ? (1 << 28) : 0;
                    if (lim != 0) { emit(0u, MidInst{.op = MidOp::GuardI64Range, .a = iv, .imm = lim}); val_exact_f64_i64[iv] = 1u; }
                }
                bind_unboxed(iv, ValType::Int64, RepKind::Int64);
                continue;
            }
            if (!poly && ((ph.kind == HintKind::Float64 && (!sa || PyFloat_CheckExact(sa))) ||
                          (ph.kind == HintKind::None && sa && PyFloat_CheckExact(sa)))) {
                bind_unboxed(ensure_f64(0u, raw_p), ValType::Float64, RepKind::Float64);
                continue;
            }
            if (!poly && ((ph.kind == HintKind::Bool && (!sa || PyBool_Check(sa))) ||
                          (ph.kind == HintKind::None && sa && PyBool_Check(sa)))) {
                bind_unboxed(emit_v(0u, ValMeta{RepKind::Bool, OwnKind::Unboxed}, MidInst{.op = MidOp::UnboxBool, .a = raw_p}), ValType::Bool, RepKind::Bool);
                continue;
            }

            PyTypeObject* exact_tp = nullptr;
            if ((ph.kind == HintKind::ExactClass || ph.kind == HintKind::BytesBuf) && ph.cls && (!sa || Py_TYPE(sa) == ph.cls)) exact_tp = ph.cls;
            else if ((ph.kind == HintKind::ListF64 || ph.kind == HintKind::ListI64) && (!sa || PyList_CheckExact(sa))) {
                exact_tp = &PyList_Type;
                if (ph.kind == HintKind::ListF64) g.vals[raw_p].aux_tag = 1u;
            } else if (!poly && sa) {
                PyTypeObject* stp = Py_TYPE(sa);
                if (stp == &PyList_Type || stp == &PyTuple_Type || stp == &PyBytes_Type || stp == &PyByteArray_Type ||
                    stp == &PyMemoryView_Type || stp == rt::get_array_type() || (stp->tp_flags & Py_TPFLAGS_HEAPTYPE)) exact_tp = stp;
            }

            if (exact_tp) {
                guard_exact_type(0u, raw_p, exact_tp);
                local_join_tp[static_cast<size_t>(i)] = exact_tp;
                if (g.policy.allow_homog_lists && exact_tp == &PyList_Type &&
                    sa && PyList_CheckExact(sa) && PyList_GET_SIZE(sa) > 0) {
                    // Authoritative post-lowering IR verifier in `finalize_graph()` enforces non-mutation/non-reentry!
                    if (ph.kind == HintKind::ListF64 || (PyList_GET_SIZE(sa) <= 4096 && v16_rt_list_all_exact_f64(sa) == 1)) {
                        emit(0u, MidInst{.op = MidOp::GuardTypeVer, .sub_op = 1u, .a = raw_p});
                        g.vals[raw_p].aux_tag = 3u; local_join_aux[static_cast<size_t>(i)] = 3u;
                        any_homog_f64_list = true;
                    } else if (PyList_GET_SIZE(sa) <= 512 && PyList_CheckExact(PyList_GET_ITEM(sa, 0)) && v16_rt_list2d_all_exact_f64(sa) == 1) {
                        emit(0u, MidInst{.op = MidOp::GuardTypeVer, .sub_op = 2u, .a = raw_p});
                        g.vals[raw_p].aux_tag = 4u; local_join_aux[static_cast<size_t>(i)] = 4u;
                        any_homog_f64_list = true;
                    } else if (!param_mutated[static_cast<size_t>(i)] && PyList_GET_SIZE(sa) <= 16384 && PyTuple_CheckExact(PyList_GET_ITEM(sa, 0))) {
                        const Py_ssize_t ar = PyTuple_GET_SIZE(PyList_GET_ITEM(sa, 0));
                        if (ar >= 2 && ar <= 8 && v16_rt_list_all_exact_tuple_i64(sa, ar) == 1) {
                            emit(0u, MidInst{.op = MidOp::GuardTypeVer, .sub_op = 5u, .a = raw_p, .imm = static_cast<int32_t>(ar)});
                            for (PyObject* wd : used_wdicts) {
                                const ValId wdv = emit_const_py(0u, g.keep_py_ref(wd));
                                emit(0u, MidInst{.op = MidOp::GuardTypeVer, .sub_op = 6u, .a = wdv});
                            }
                            g.vals[raw_p].aux_tag = 7u; g.vals[raw_p].extra_id = static_cast<uint16_t>(ar);
                            local_join_aux[static_cast<size_t>(i)] = 7u;
                            any_homog_f64_list = true;
                        }
                    }
                }
                if (i == 0 && exact_tp == sample_self_tp) { g.self_param_val = raw_p; g.self_exact_tp = exact_tp; }
            }

            if (sa && (PyMemoryView_Check(sa) || Py_TYPE(sa) == rt::get_array_type() ||
                       (PyObject_CheckBuffer(sa) && !PyBytes_CheckExact(sa) && !PyByteArray_CheckExact(sa)) ||
                       PyObject_HasAttrString(sa, "__arrow_c_array__") || PyObject_HasAttrString(sa, "__v16_span_protocol__"))) {
                SpanScopeGuard sg;
                const uint32_t req = param_mutated[static_cast<size_t>(i)] ? SPAN_REQ_WRITABLE : 0u;
                const ExternalSpanView* sv = acquire_external_span(sa, req);
                if (!sv && req != 0u) sv = acquire_external_span(sa, 0u);
                if (sv && sv->ok() && !sv->has_nulls() && sv->byte_stride == span_dtype_elem_bytes(sv->dtype) &&
                    (sv->dtype == SpanDType::U8 || sv->dtype == SpanDType::I16 || sv->dtype == SpanDType::I32 ||
                     sv->dtype == SpanDType::I64 || sv->dtype == SpanDType::F64)) {
                    const uint16_t wr = (sv->flags & SPAN_FLAG_WRITABLE) ? 1u : 0u;
                    const ValId spv = emit_v(0u, ValMeta{RepKind::Span, OwnKind::Unboxed, 0u, static_cast<uint8_t>(sv->dtype), 0u, wr},
                                             MidInst{.op = MidOp::AcquireSpan, .sub_op = static_cast<uint8_t>(sv->dtype),
                                                     .a = raw_p, .imm = static_cast<int32_t>(wr ? SPAN_REQ_WRITABLE : 0u)});
                    g.param_span_vals[static_cast<size_t>(i)] = spv; param_span_map[static_cast<size_t>(i)] = spv;
                    g.uses_span_nursery = 1u;
                }
            }
            entry_locals[static_cast<size_t>(i)] = StackSlot::of(raw_p);
            local_join_rep[static_cast<size_t>(i)] = RepKind::PyObj;
        }

        // Entry `self` invariant attribute hoisting + mutable scalar promotion + `ObjListSchema` validation!
        if (g.policy.allow_homog_lists && g.self_param_val != INVALID_VAL && g.self_exact_tp != nullptr &&
            nargs > 0 && sample_args && sample_args[0] && Py_TYPE(sample_args[0]) == g.self_exact_tp &&
            g.self_exact_tp->tp_getattro == PyObject_GenericGetAttr &&
            PyUnstable_Type_AssignVersionTag(g.self_exact_tp) != 0 && g.self_exact_tp->tp_version_tag != 0u) {
            PyTypeObject* stp = g.self_exact_tp;
            PyObject* sinst = sample_args[0];
            bool self_reassigned = false, has_impure_call = false, has_may_raise = false, has_subscr_store = false;
            bool other_param_may_alias_self = false;
            for (Py_ssize_t pi = 1; pi < nargs; ++pi) {
                const ValId pv = (static_cast<size_t>(pi) < entry_locals.size()) ? entry_locals[static_cast<size_t>(pi)].val : INVALID_VAL;
                const RepKind pr = (pv != INVALID_VAL) ? g.vals[pv].rep : RepKind::PyObj;
                const bool disjoint_prim = (pr == RepKind::Int64 || pr == RepKind::Float64 || pr == RepKind::Bool) ||
                    (pv != INVALID_VAL && (g.vals[pv].flags & val_flags::VF_EXACT_TYPE) != 0u &&
                     (g.type_of(pv) == &PyUnicode_Type || g.type_of(pv) == &PyBytes_Type));
                if (!disjoint_prim) { other_param_may_alias_self = true; break; }
            }
            ArenaHashSet<std::string_view> mut_attrs(arena);
            for (size_t bi_i = 0; bi_i < bcs.size(); ++bi_i) {
                const auto& ins = bcs[bi_i]; const uint8_t opc = ins.base_op;
                if (bc_stores_local(ins, 0)) self_reassigned = true;
                else if (opc == STORE_ATTR && ins.arg < PyTuple_GET_SIZE(co->co_names)) (void)mut_attrs.insert(rt::py_unicode_sv(PyTuple_GET_ITEM(co->co_names, ins.arg)));
                if (opc == CALL_KW || opc == CALL_FUNCTION_EX || opc == STORE_GLOBAL || opc == DELETE_ATTR ||
                    (opc == LOAD_ATTR && (ins.arg & 1) != 0)) has_impure_call = true;
                else if (opc == CALL) {
                    const bool pure = (call_kind[bi_i] == 1u) || (bi_i + 1u < bcs.size() && bcs[bi_i + 1u].base_op == RAISE_VARARGS);
                    if (!pure) has_impure_call = true;
                }
                if (opc == STORE_SUBSCR || opc == STORE_SLICE || opc == DELETE_SUBSCR) has_subscr_store = true;
                constexpr uint32_t K_MAY_RAISE_BINOP_MASK = (1u << 2) | (1u << 3) | (1u << 6) | (1u << 8) | (1u << 9) |
                    (1u << 11) | (1u << 15) | (1u << 16) | (1u << 19) | (1u << 21) | (1u << 22) | (1u << 24) | (1u << 26);
                if (opc == STORE_SUBSCR || opc == DELETE_SUBSCR || opc == STORE_SLICE || opc == BINARY_SLICE ||
                    opc == RAISE_VARARGS || opc == UNPACK_SEQUENCE || opc == LOAD_DEREF || opc == TO_BOOL ||
                    (opc == BINARY_OP && ins.arg >= 0 && ins.arg < 32 && ((K_MAY_RAISE_BINOP_MASK >> ins.arg) & 1u) != 0u)) has_may_raise = true;
            }
            const bool is_self = co->co_localsplusnames && PyTuple_GET_SIZE(co->co_localsplusnames) > 0 &&
                                 rt::py_unicode_sv(PyTuple_GET_ITEM(co->co_localsplusnames, 0)) == "self";
#if defined(Py_GIL_DISABLED)
            const bool abi_ok = !(stp->tp_flags & Py_TPFLAGS_INLINE_VALUES);
#else
            const bool abi_ok = true;
#endif
            if (!self_reassigned && !has_impure_call && is_self && abi_ok) {
                (void)WatcherGraph::instance().watch_before_read_type(stp);
                emit(0u, MidInst{.op = MidOp::GuardTypeVer, .sub_op = 4u, .a = g.self_param_val, .imm = static_cast<int32_t>(stp->tp_version_tag)});
                uint16_t next_pslot = static_cast<uint16_t>(co->co_nlocalsplus);
                if (!has_may_raise && !other_param_may_alias_self && !has_non_self_attr && next_pslot < g.num_locals) {
                    ArenaHashSet<std::string_view> seen_mut(arena);
                    for (const auto& ins : bcs) {
                        if (ins.base_op != STORE_ATTR || ins.arg >= PyTuple_GET_SIZE(co->co_names) || next_pslot >= g.num_locals) continue;
                        PyObject* nm_o = PyTuple_GET_ITEM(co->co_names, ins.arg);
                        const std::string_view nm_sv = rt::py_unicode_sv(nm_o);
                        if (nm_sv.empty() || seen_mut.contains(nm_sv)) continue;
                        (void)seen_mut.insert(nm_sv);
                        const rt::PicAttrLayout lay = rt::resolve_pic_attr_layout(stp, nm_o);
                        PyObject* fv = (lay.found && lay.can_store) ? read_sample_attr_field(sinst, stp, lay) : nullptr;
                        if (!fv) continue;
                        const RepKind prep = PyFloat_CheckExact(fv) ? RepKind::Float64 : (PyLong_CheckExact(fv) && !PyBool_Check(fv) ? RepKind::Int64 : RepKind::PyObj);
                        if (prep == RepKind::PyObj) continue;
                        const ValId sv = emit_v(0u, ValMeta{RepKind::PyObj, OwnKind::BorrowedHeap, val_flags::VF_NON_NULL},
                                                MidInst{.op = MidOp::LoadSlot, .sub_op = 1u, .a = g.self_param_val, .imm = lay.offset});
                        const ValId uv = (prep == RepKind::Float64) ? ensure_f64(0u, sv) : ensure_i64(0u, sv);
                        if (prep == RepKind::Int64) {
                            int ovf = 0;
                            const long long iv0 = PyLong_AsLongLongAndOverflow(fv, &ovf);
                            if (ovf == 0 && iv0 >= -(1LL << 20) && iv0 <= (1LL << 20)) {
                                emit(0u, MidInst{.op = MidOp::GuardI64Range, .a = uv, .imm = (1 << 20)});
                                val_exact_f64_i64[uv] = 1u;
                            }
                        }
                        const uint16_t pslot = next_pslot++;
                        PromotedSelfLocal pl{lay.offset, pslot, prep, uv};
                        if (promoted_self_locals.insert(nm_sv, pl) && promoted_self_list.push_back(pl)) {
                            entry_locals[pslot] = StackSlot::of(uv); local_join_rep[pslot] = prep; any_local_def.set(pslot);
                            for (auto& bi_r : binfo) { bi_r.live_in.set(pslot); bi_r.live_out.set(pslot); }
                        }
                    }
                }
                ArenaHashSet<std::string_view> seen_nm(arena);
                for (const auto& ins : bcs) {
                    if (ins.base_op != LOAD_ATTR || (ins.arg & 1) != 0) continue;
                    const int nidx = ins.arg >> 1;
                    if (nidx < 0 || nidx >= PyTuple_GET_SIZE(co->co_names)) continue;
                    PyObject* nm_o = PyTuple_GET_ITEM(co->co_names, nidx);
                    const std::string_view nm_sv = rt::py_unicode_sv(nm_o);
                    if (nm_sv.empty() || seen_nm.contains(nm_sv) || mut_attrs.contains(nm_sv)) continue;
                    (void)seen_nm.insert(nm_sv);
                    const rt::PicAttrLayout lay = rt::resolve_pic_attr_layout(stp, nm_o);
                    PyObject* fv = lay.found ? read_sample_attr_field(sinst, stp, lay) : nullptr;
                    if (!fv) continue;
                    const ValId sv = emit_v(0u, ValMeta{RepKind::PyObj, OwnKind::BorrowedHeap, val_flags::VF_NON_NULL},
                                            MidInst{.op = MidOp::LoadSlot, .sub_op = 1u, .a = g.self_param_val, .imm = lay.offset});
                    if (PyBool_Check(fv)) (void)hoisted_self_attrs.insert(nm_sv, StackSlot::of(emit_v(0u, ValMeta{RepKind::Bool, OwnKind::Unboxed}, MidInst{.op = MidOp::UnboxBool, .a = sv})));
                    else if (PyFloat_CheckExact(fv)) (void)hoisted_self_attrs.insert(nm_sv, StackSlot::of(ensure_f64(0u, sv)));
                    else if (PyLong_CheckExact(fv)) (void)hoisted_self_attrs.insert(nm_sv, StackSlot::of(ensure_i64(0u, sv)));
                    else if (PyUnicode_CheckExact(fv)) { guard_exact_type(0u, sv, &PyUnicode_Type); (void)hoisted_self_attrs.insert(nm_sv, StackSlot::of(sv)); }
                    else if (PyList_CheckExact(fv)) {
                        guard_exact_type(0u, sv, &PyList_Type);
                        const Py_ssize_t ln = PyList_GET_SIZE(fv);
                        if (g.has_loop && !has_subscr_store && ln > 0 && ln <= 4096) {
                            PyObject* el0 = PyList_GET_ITEM(fv, 0);
                            PyTypeObject* etp = el0 ? Py_TYPE(el0) : nullptr;
                            bool all_same = etp && (etp->tp_flags & Py_TPFLAGS_HEAPTYPE) && etp->tp_getattro == PyObject_GenericGetAttr &&
                                            PyUnstable_Type_AssignVersionTag(etp) != 0 && etp->tp_version_tag != 0u;
#if defined(Py_GIL_DISABLED)
                            if (all_same && (etp->tp_flags & Py_TPFLAGS_INLINE_VALUES)) all_same = false;
#endif
                            for (Py_ssize_t q = 1; all_same && q < ln; ++q) if (Py_TYPE(PyList_GET_ITEM(fv, q)) != etp) all_same = false;
                            if (all_same) {
                                ObjListSchema sch{.elem_tp = etp};
                                ArenaHashSet<std::string_view> seen_ef(arena);
                                for (const auto& i2 : bcs) {
                                    if (!((i2.base_op == LOAD_ATTR && !(i2.arg & 1)) || i2.base_op == STORE_ATTR)) continue;
                                    const int fi = (i2.base_op == LOAD_ATTR) ? (i2.arg >> 1) : i2.arg;
                                    if (fi < 0 || fi >= PyTuple_GET_SIZE(co->co_names)) continue;
                                    PyObject* fnm = PyTuple_GET_ITEM(co->co_names, fi);
                                    const std::string_view fnm_sv = rt::py_unicode_sv(fnm);
                                    if (fnm_sv.empty() || seen_ef.contains(fnm_sv)) continue;
                                    (void)seen_ef.insert(fnm_sv);
                                    const rt::PicAttrLayout elay = rt::resolve_pic_attr_layout(etp, fnm);
                                    PyObject* efv = elay.found ? read_sample_attr_field(el0, etp, elay) : nullptr;
                                    if (!efv) continue;
                                    if (PyFloat_CheckExact(efv) && sch.n_f64 < 16u) {
                                        sch.f64_offs[sch.n_f64++] = elay.offset;
                                        (void)proven_cls_fields.insert(ClsAttrKey{etp, fnm_sv}, ProvenClsField{RepKind::Float64, elay.offset, static_cast<uint8_t>(elay.can_store ? 1u : 0u)});
                                    } else if (PyLong_CheckExact(efv) && !PyBool_Check(efv) && sch.n_i64 < 16u) {
                                        sch.i64_offs[sch.n_i64++] = elay.offset;
                                        (void)proven_cls_fields.insert(ClsAttrKey{etp, fnm_sv}, ProvenClsField{RepKind::Int64, elay.offset, static_cast<uint8_t>(elay.can_store ? 1u : 0u)});
                                    }
                                }
                                if (sch.n_f64 > 0u || sch.n_i64 > 0u) {
                                    g.keep_py_ref(reinterpret_cast<PyObject*>(etp));
                                    (void)WatcherGraph::instance().watch_before_read_type(etp);
                                    const uint32_t sid = static_cast<uint32_t>(g.obj_list_schemas.size());
                                    if (g.obj_list_schemas.push_back(sch)) {
                                        emit(0u, MidInst{.op = MidOp::GuardTypeVer, .sub_op = 3u, .a = sv, .imm = static_cast<int32_t>(sid)});
                                        (void)obj_list_elem_tp.insert(sv, etp);
                                        g.vals[sv].aux_tag = 6u;
                                        any_homog_f64_list = true;
                                    }
                                }
                            }
                        }
                        (void)hoisted_self_attrs.insert(nm_sv, StackSlot::of(sv));
                    }
                }
            }
        }
        for (uint16_t s = g.num_params; s < g.num_locals; ++s) {
            if (s < static_cast<uint16_t>(co->co_nlocalsplus) || entry_locals[s].val == INVALID_VAL) entry_locals[s] = StackSlot::unbound_slot();
        }
        return !failed && !arena.oom();
    }

    bool pre_analyze_block_joins(const ArenaVec<StackSlot>& entry_locals) noexcept {
        ArenaVec<RepKind> cur_rep(arena);
        if (!cur_rep.resize(g.num_locals, RepKind::Void)) return false;
        for (uint16_t s = 0; s < g.num_params; ++s) cur_rep[s] = (entry_locals[s].val != INVALID_VAL) ? g.vals[entry_locals[s].val].rep : RepKind::PyObj;
        for (uint16_t s = 0; s < g.num_locals; ++s) {
            if (local_must_nullable[s]) cur_rep[s] = RepKind::PyObj;
            else if (local_is_ldict[s] != 0u) cur_rep[s] = RepKind::LocalDict;
        }
        auto join_r = [](RepKind a, RepKind b) noexcept { return (a == RepKind::Void) ? b : (b == RepKind::Void || a == b) ? a : RepKind::PyObj; };
        auto check_global_int_dict = [&](PyObject* gn) noexcept -> bool {
            if (mutated_globals.contains(gn) || !fn->func_globals || !PyDict_CheckExact(fn->func_globals)) return false;
            PyObject* gv = nullptr;
            if (PyDict_GetItemRef(fn->func_globals, gn, &gv) <= 0 || !gv) { PyErr_Clear(); return false; }
            bool dummy = false;
            const bool ok = classify_small_int_dict(gv, dummy);
            Py_DECREF(gv);
            return ok;
        };

        for (int pass = 0; pass < 3; ++pass) {
            for (size_t i = 0; i < bcs.size(); ++i) {
                const auto& ins = bcs[i]; const uint8_t b = ins.base_op;
                if (b == STORE_FAST_STORE_FAST && pass == 2) {
                    const int s0 = (ins.arg >> 4) & 0xF, s1 = ins.arg & 0xF;
                    if (s0 < g.num_locals) cur_rep[static_cast<size_t>(s0)] = RepKind::PyObj;
                    if (s1 < g.num_locals) cur_rep[static_cast<size_t>(s1)] = RepKind::PyObj;
                    continue;
                }
                const int st_slot = (b == STORE_FAST) ? ins.arg : (b == STORE_FAST_LOAD_FAST ? ((ins.arg >> 4) & 0xF) : -1);
                if (st_slot < 0 || st_slot >= g.num_locals || local_must_nullable[static_cast<size_t>(st_slot)] ||
                    local_is_ldict[static_cast<size_t>(st_slot)] != 0u || i == 0) continue;
                const auto& prev = bcs[i - 1];
                if (b == STORE_FAST && local_comp_cleared[static_cast<size_t>(st_slot)] != 0u &&
                    (prev.base_op == STORE_FAST || prev.base_op == POP_ITER || prev.base_op == SWAP || prev.base_op == LIST_APPEND)) continue;

                auto fast_ld_slot = [&](const rt::DecodedBc& bc) noexcept -> int {
                    return ((bc.base_op == LOAD_FAST || bc.base_op == LOAD_FAST_BORROW) && bc.arg < g.num_locals) ? bc.arg : -1;
                };
                auto const_py_rep = [](PyObject* c) noexcept -> RepKind {
                    if (PyBool_Check(c)) return RepKind::Bool;
                    if (PyFloat_CheckExact(c)) return RepKind::Float64;
                    if (PyLong_CheckExact(c)) { int ov = 0; (void)PyLong_AsLongLongAndOverflow(c, &ov); return ov ? RepKind::PyObj : RepKind::Int64; }
                    return RepKind::PyObj;
                };
                RepKind r = RepKind::PyObj;
                if (prev.base_op == LOAD_SMALL_INT) r = RepKind::Int64;
                else if (prev.base_op == LOAD_CONST && prev.arg < PyTuple_GET_SIZE(co->co_consts)) {
                    r = const_py_rep(PyTuple_GET_ITEM(co->co_consts, prev.arg));
                } else if (prev.base_op == FOR_ITER) {
                    bool is_rng = false;
                    if (i >= 3 && (bcs[i - 2].base_op == GET_ITER || bcs[i - 2].base_op == SWAP)) {
                        for (size_t bk = (i >= 14 ? i - 14 : 0); bk < i - 2; ++bk) {
                            if (bcs[bk].base_op == LOAD_GLOBAL && rt::py_unicode_sv(PyTuple_GET_ITEM(co->co_names, bcs[bk].arg >> 1)) == "range") is_rng = true;
                        }
                    }
                    r = is_rng ? RepKind::Int64 : RepKind::PyObj;
                } else if (prev.base_op == BINARY_OP) {
                    const uint8_t rop = prev.raw_op; const int ba = prev.arg;
                    if (ba == 26 && i >= 2) {
                        const auto& p2 = bcs[i - 2];
                        int cslot = (p2.base_op == LOAD_FAST_LOAD_FAST || p2.base_op == LOAD_FAST_BORROW_LOAD_FAST_BORROW) ? ((p2.arg >> 4) & 0xF)
                                  : (i >= 3 && (bcs[i - 3].base_op == LOAD_FAST || bcs[i - 3].base_op == LOAD_FAST_BORROW)) ? bcs[i - 3].arg : -1;
                        if (cslot >= 0 && cslot < g.num_params) {
                            const ValId spv = g.param_span_vals[static_cast<size_t>(cslot)];
                            if (spv != INVALID_VAL) r = (static_cast<SpanDType>(g.vals[spv].aux_tag) == SpanDType::F64) ? RepKind::Float64 : RepKind::Int64;
                            else {
                                PyTypeObject* ctp = local_join_tp[static_cast<size_t>(cslot)];
                                if (ctp == &PyBytes_Type || ctp == &PyByteArray_Type) r = RepKind::Int64;
                                else if (ctp == &PyList_Type && g.param_vals[static_cast<size_t>(cslot)] != INVALID_VAL) {
                                    const uint8_t at = g.vals[g.param_vals[static_cast<size_t>(cslot)]].aux_tag;
                                    if (at == 3u) r = RepKind::Float64;
                                    else if (at == 4u) { local_join_tp[static_cast<size_t>(st_slot)] = &PyList_Type; local_join_aux[static_cast<size_t>(st_slot)] = 3u; }
                                }
                            }
                        } else if (cslot >= 0 && cslot < g.num_locals && is_ldict_i64_val(local_is_ldict[static_cast<size_t>(cslot)])) {
                            r = RepKind::Int64;
                        } else {
                            for (size_t bk = i - 1; bk-- > (i >= 6 ? i - 6 : 0);) {
                                if (bcs[bk].base_op == LOAD_GLOBAL && (bcs[bk].arg >> 1) < PyTuple_GET_SIZE(co->co_names)) {
                                    if (check_global_int_dict(PyTuple_GET_ITEM(co->co_names, bcs[bk].arg >> 1))) r = RepKind::Int64;
                                    break;
                                }
                            }
                        }
                        if (i >= 3 && bcs[i - 3].base_op == LOAD_ATTR && !(bcs[i - 3].arg & 1) && (bcs[i - 3].arg >> 1) < PyTuple_GET_SIZE(co->co_names)) {
                            if (const auto* hs = hoisted_self_attrs.find(rt::py_unicode_sv(PyTuple_GET_ITEM(co->co_names, bcs[i - 3].arg >> 1)));
                                hs && hs->val != INVALID_VAL && g.vals[hs->val].aux_tag == 6u) {
                                if (auto* etp = obj_list_elem_tp.find(hs->val); etp && *etp) {
                                    local_join_tp[static_cast<size_t>(st_slot)] = *etp; local_join_aux[static_cast<size_t>(st_slot)] = 5u;
                                }
                            }
                        }
                    } else if (rop == BINARY_OP_ADD_FLOAT || rop == BINARY_OP_SUBTRACT_FLOAT || rop == BINARY_OP_MULTIPLY_FLOAT || ba == 11 || ba == 24) {
                        r = RepKind::Float64;
                    } else {
                        bool rhs_obj_ldict = false;
                        if (i >= 4 && bcs[i - 2].base_op == BINARY_OP && bcs[i - 2].arg == 26) {
                            const auto& p3 = bcs[i - 3];
                            int cslot = (p3.base_op == LOAD_FAST_LOAD_FAST || p3.base_op == LOAD_FAST_BORROW_LOAD_FAST_BORROW)
                                      ? ((p3.arg >> 4) & 0xF)
                                      : ((bcs[i - 4].base_op == LOAD_FAST || bcs[i - 4].base_op == LOAD_FAST_BORROW) ? bcs[i - 4].arg : -1);
                            if (cslot >= 0 && cslot < g.num_locals) {
                                const auto lk = static_cast<LocalDictKind>(local_is_ldict[static_cast<size_t>(cslot)]);
                                rhs_obj_ldict = (lk == LocalDictKind::PairI64ToObj || lk == LocalDictKind::I64ToObj);
                            }
                        }
                        constexpr uint32_t K_INT_BINOP_MASK = (1u << 1) | (1u << 2) | (1u << 3) | (1u << 6) | (1u << 7) | (1u << 9) | (1u << 12);
                        constexpr uint32_t K_ARITH_BINOP_MASK = (1u << 0) | (1u << 5) | (1u << 10) | (1u << 13) | (1u << 18) | (1u << 23);
                        const int ba_base = (ba >= 13 && ba <= 25) ? (ba - 13) : ba;
                        if (rhs_obj_ldict) r = RepKind::PyObj;
                        else if (rop == BINARY_OP_ADD_INT || rop == BINARY_OP_SUBTRACT_INT || rop == BINARY_OP_MULTIPLY_INT ||
                                 (ba_base >= 0 && ba_base < 13 && ((K_INT_BINOP_MASK >> ba_base) & 1u) != 0u)) {
                            bool rhs_big = false;
                            if (i >= 2 && bcs[i - 2].base_op == LOAD_CONST && bcs[i - 2].arg < PyTuple_GET_SIZE(co->co_consts)) {
                                PyObject* kc = PyTuple_GET_ITEM(co->co_consts, bcs[i - 2].arg);
                                int ov = 0;
                                if (PyLong_CheckExact(kc)) { (void)PyLong_AsLongLongAndOverflow(kc, &ov); rhs_big = (ov != 0); }
                            }
                            r = rhs_big ? RepKind::PyObj : RepKind::Int64;
                        } else if (ba >= 0 && ba < 26 && ((K_ARITH_BINOP_MASK >> ba) & 1u) != 0u) {
                            RepKind cr = cur_rep[static_cast<size_t>(st_slot)];
                            if (i >= 3 && bcs[i - 3].base_op == BUILD_LIST && ba == 5) { local_join_tp[static_cast<size_t>(st_slot)] = &PyList_Type; cr = RepKind::PyObj; }
                            else if (cr == RepKind::Void && i >= 2) {
                                const auto& p2 = bcs[i - 2];
                                if (p2.base_op == LOAD_SMALL_INT) cr = RepKind::Int64;
                                else if (const int fs = fast_ld_slot(p2); fs >= 0) cr = cur_rep[static_cast<size_t>(fs)];
                                else if (p2.base_op == LOAD_FAST_LOAD_FAST || p2.base_op == LOAD_FAST_BORROW_LOAD_FAST_BORROW) {
                                    const int s0 = (p2.arg >> 4) & 0xF, s1 = p2.arg & 0xF;
                                    const RepKind r0 = (s0 < g.num_locals) ? cur_rep[static_cast<size_t>(s0)] : RepKind::Void;
                                    const RepKind r1 = (s1 < g.num_locals) ? cur_rep[static_cast<size_t>(s1)] : RepKind::Void;
                                    if ((r0 == RepKind::Float64 || r1 == RepKind::Float64) && r0 != RepKind::PyObj && r1 != RepKind::PyObj) cr = RepKind::Float64;
                                    else if ((r0 == RepKind::Int64 || r0 == RepKind::Bool) && (r1 == RepKind::Int64 || r1 == RepKind::Bool)) cr = RepKind::Int64;
                                } else if (p2.base_op == LOAD_CONST && p2.arg < PyTuple_GET_SIZE(co->co_consts)) {
                                    const RepKind c2r = const_py_rep(PyTuple_GET_ITEM(co->co_consts, p2.arg));
                                    if (c2r == RepKind::Float64 || c2r == RepKind::Int64) cr = c2r;
                                } else if (p2.base_op == LOAD_ATTR && !(p2.arg & 1) && (p2.arg >> 1) < PyTuple_GET_SIZE(co->co_names)) {
                                    const std::string_view fnm_sv = rt::py_unicode_sv(PyTuple_GET_ITEM(co->co_names, p2.arg >> 1));
                                    for (const auto& sc : g.obj_list_schemas) {
                                        if (const auto* pf = proven_cls_fields.find(ClsAttrKey{sc.elem_tp, fnm_sv})) { cr = pf->rep; break; }
                                    }
                                } else if (p2.base_op == BINARY_OP && p2.arg >= 0 && p2.arg < 13 && ((K_INT_BINOP_MASK >> p2.arg) & 1u) != 0u) cr = RepKind::Int64;
                            }
                            r = (cr == RepKind::Float64 || cr == RepKind::Int64) ? cr : RepKind::PyObj;
                        }
                    }
                } else if ((prev.base_op == UNARY_NEGATIVE || prev.base_op == UNARY_INVERT) && i >= 2) {
                    if (const int fs = fast_ld_slot(bcs[i - 2]); fs >= 0) {
                        const RepKind sr = cur_rep[static_cast<size_t>(fs)];
                        if (sr == RepKind::Int64 || (prev.base_op == UNARY_NEGATIVE && sr == RepKind::Float64)) r = sr;
                    }
                } else if (prev.base_op == COMPARE_OP || prev.base_op == IS_OP || prev.base_op == CONTAINS_OP ||
                           prev.base_op == UNARY_NOT || prev.base_op == TO_BOOL) {
                    r = RepKind::Bool;
                } else if (const int fs = fast_ld_slot(prev); fs >= 0) {
                    r = cur_rep[static_cast<size_t>(fs)];
                } else if (prev.base_op == CALL && i >= 3) {
                    for (size_t bk = i - 2; bk >= (i >= 8 ? i - 8 : 0); --bk) {
                        if (bcs[bk].base_op == LOAD_ATTR && (bcs[bk].arg & 1) != 0 && (bcs[bk].arg >> 1) < PyTuple_GET_SIZE(co->co_names)) {
                            const std::string_view mn = rt::py_unicode_sv(PyTuple_GET_ITEM(co->co_names, bcs[bk].arg >> 1));
                            if ((mn == "get" || mn == "pop") && bk > 0) {
                                if (const int rs = fast_ld_slot(bcs[bk - 1]); rs >= 0 && is_ldict_i64_val(local_is_ldict[static_cast<size_t>(rs)])) r = RepKind::Int64;
                                else if (bcs[bk - 1].base_op == LOAD_GLOBAL && (bcs[bk - 1].arg >> 1) < PyTuple_GET_SIZE(co->co_names) &&
                                         check_global_int_dict(PyTuple_GET_ITEM(co->co_names, bcs[bk - 1].arg >> 1))) r = RepKind::Int64;
                            }
                            break;
                        }
                        if (bcs[bk].base_op == LOAD_GLOBAL) {
                            const std::string_view sv = rt::py_unicode_sv(PyTuple_GET_ITEM(co->co_names, bcs[bk].arg >> 1));
                            if (sv == "len") r = RepKind::Int64; else if (sv == "float") r = RepKind::Float64;
                            break;
                        }
                        if (bk == 0) break;
                    }
                }
                if (pass == 2 || r != RepKind::PyObj) cur_rep[static_cast<size_t>(st_slot)] = join_r(cur_rep[static_cast<size_t>(st_slot)], r);
            }
        }
        for (const auto& pl : promoted_self_list) cur_rep[pl.local_slot] = pl.rep;
        for (uint16_t s = 0; s < g.num_locals; ++s) {
            local_join_rep[s] = local_is_ldict[s] ? RepKind::LocalDict : (cur_rep[s] == RepKind::Void ? RepKind::PyObj : cur_rep[s]);
        }

        // Infer invariant container types (`[]` -> list, `bytearray()` -> bytearray) and non-escaping bound methods!
        if (!b1_dom_slots.resize(g.num_locals) || !local_bound_meth.resize(g.num_locals, nullptr)) return false;
        bool has_call_ex = false;
        for (const auto& ins : bcs) {
            if (ins.base_op == CALL_FUNCTION_EX) has_call_ex = true;
            if (ins.base_op == STORE_DEREF) has_store_deref = true;
        }
        for (uint16_t s = g.num_params; s < g.num_locals; ++s) {
            if (local_join_rep[s] != RepKind::PyObj || local_must_nullable[s] || local_join_tp[s] != nullptr) continue;
            PyTypeObject* inferred = nullptr;
            bool ok_tp = true;
            int nst = 0;
            for (size_t i = 0; i < bcs.size(); ++i) {
                if (!bc_stores_local(bcs[i], s)) continue;
                ++nst;
                PyTypeObject* stp = nullptr;
                if (bcs[i].base_op == STORE_FAST && i > 0) {
                    if (bcs[i - 1].base_op == BUILD_LIST) stp = &PyList_Type;
                    else if (bcs[i - 1].base_op == CALL && bcs[i - 1].arg == 0 && i >= 2 &&
                             bcs[i - 2].base_op == LOAD_GLOBAL && (bcs[i - 2].arg >> 1) < PyTuple_GET_SIZE(co->co_names)) {
                        const std::string_view gsv = rt::py_unicode_sv(PyTuple_GET_ITEM(co->co_names, bcs[i - 2].arg >> 1));
                        if (gsv == "bytearray") stp = &PyByteArray_Type;
                        else if (gsv == "list") stp = &PyList_Type;
                    }
                }
                if (!stp || (inferred && inferred != stp)) { ok_tp = false; break; }
                inferred = stp;
            }
            if (ok_tp && nst > 0 && inferred) local_join_tp[s] = inferred;
        }
        if (!has_call_ex) {
            for (uint16_t s = g.num_params; s < g.num_locals; ++s) {
                if (local_join_rep[s] != RepKind::PyObj || local_must_nullable[s]) continue;
                PyObject* bmeth = nullptr;
                PyTypeObject* btp = nullptr;
                bool ok_bm = true;
                int nst = 0, nld = 0;
                for (size_t i = 0; i < bcs.size(); ++i) {
                    const auto& ins = bcs[i];
                    if (bc_stores_local(ins, s)) {
                        ++nst;
                        if (ins.base_op != STORE_FAST || i < 2 ||
                            (bcs[i - 2].base_op != LOAD_FAST && bcs[i - 2].base_op != LOAD_FAST_BORROW) ||
                            bcs[i - 1].base_op != LOAD_ATTR || (bcs[i - 1].arg & 1) != 0) { ok_bm = false; break; }
                        const int rs = bcs[i - 2].arg;
                        PyTypeObject* rtp = (rs >= 0 && rs < g.num_locals) ? local_join_tp[static_cast<size_t>(rs)] : nullptr;
                        if (rtp != &PyList_Type && rtp != &PyByteArray_Type) { ok_bm = false; break; }
                        PyObject* anm = PyTuple_GET_ITEM(co->co_names, bcs[i - 1].arg >> 1);
                        const std::string_view msv = rt::py_unicode_sv(anm);
                        if (msv != "append" && !(rtp == &PyList_Type && msv == "pop")) { ok_bm = false; break; }
                        if ((bmeth && bmeth != anm) || (btp && btp != rtp)) { ok_bm = false; break; }
                        bmeth = anm; btp = rtp;
                    } else if (((ins.base_op == LOAD_FAST || ins.base_op == LOAD_FAST_BORROW || ins.base_op == LOAD_FAST_CHECK) && ins.arg == s) ||
                               ((ins.base_op == LOAD_FAST_LOAD_FAST || ins.base_op == LOAD_FAST_BORROW_LOAD_FAST_BORROW) &&
                                ((((ins.arg >> 4) & 0xF) == s) || ((ins.arg & 0xF) == s))) ||
                               (ins.base_op == STORE_FAST_LOAD_FAST && (ins.arg & 0xF) == s) ||
                               (ins.base_op == LOAD_FAST_AND_CLEAR && ins.arg == s)) {
                        ++nld;
                        if ((ins.base_op != LOAD_FAST && ins.base_op != LOAD_FAST_BORROW) ||
                            i + 1 >= bcs.size() || bcs[i + 1].base_op != PUSH_NULL) { ok_bm = false; break; }
                    }
                }
                if (ok_bm && nst > 0 && nld > 0 && bmeth && btp) {
                    local_bound_meth[s] = g.keep_py_ref(bmeth);
                    local_join_tp[s] = btp;
                }
            }
        }
        if (binfo.size() >= 2u && !binfo[1].is_join) {
            LocalBits defs_after_b1{};
            for (BlockId bid = 2u; bid < binfo.size(); ++bid) (void)defs_after_b1.or_with(binfo[bid].def_b);
            for (uint32_t k = binfo[1].bc_begin; k < binfo[1].bc_end; ++k) {
                const auto& ins = bcs[k];
                if (ins.base_op == CALL || ins.base_op == CALL_KW || ins.base_op == CALL_FUNCTION_EX) break;
                if (ins.base_op == STORE_FAST && ins.arg >= g.num_params && ins.arg < g.num_locals &&
                    !defs_after_b1.test(static_cast<uint16_t>(ins.arg)) && !local_must_nullable[static_cast<size_t>(ins.arg)]) {
                    b1_dom.set(static_cast<uint16_t>(ins.arg));
                }
            }
        }
        return true;
    }

    StackSlot emit_binary_op(BlockId blk, int oparg, uint8_t raw_op, const StackSlot& lhs, const StackSlot& rhs) noexcept {
        if (oparg == 26) return emit_subscript_load(blk, lhs, rhs);
        const ValId lv = lhs.val, rv = rhs.val;
        const RepKind lr = (lv != INVALID_VAL) ? g.vals[lv].rep : RepKind::PyObj;
        const RepKind rr = (rv != INVALID_VAL) ? g.vals[rv].rep : RepKind::PyObj;
        const bool l_int = (lr == RepKind::Int64 || lr == RepKind::Bool), r_int = (rr == RepKind::Int64 || rr == RepKind::Bool);
        const bool l_flt = (lr == RepKind::Float64), r_flt = (rr == RepKind::Float64);
        auto generic_op = [&]() noexcept {
            if (g.unit) ++g.unit->generic_fallback_ops;
            return StackSlot::of(emit_v(blk, mk_obj(), MidInst{.op = MidOp::PyBinOp, .sub_op = static_cast<uint8_t>(oparg),
                                                               .a = ensure_pyobj(blk, lv), .b = ensure_pyobj(blk, rv)}));
        };
        const int base = (oparg >= 13 && oparg <= 25) ? (oparg - 13) : oparg;
        const bool l_lf64 = (lv != INVALID_VAL && lr == RepKind::PyObj && (g.vals[lv].aux_tag == 2u || ((g.vals[lv].flags & val_flags::VF_EXACT_TYPE) != 0u && g.type_of(lv) == &PyFloat_Type)));
        const bool r_lf64 = (rv != INVALID_VAL && rr == RepKind::PyObj && (g.vals[rv].aux_tag == 2u || ((g.vals[rv].flags & val_flags::VF_EXACT_TYPE) != 0u && g.type_of(rv) == &PyFloat_Type)));

        const bool exact_i64_div = (base == 11 && l_int && r_int &&
            lv != INVALID_VAL && rv != INVALID_VAL &&
            lv < val_exact_f64_i64.size() && rv < val_exact_f64_i64.size() &&
            val_exact_f64_i64[lv] != 0u && val_exact_f64_i64[rv] != 0u);
        if ((l_flt && (r_flt || r_int)) || (r_flt && l_int) || exact_i64_div ||
            (((l_flt && r_lf64) || (r_flt && l_lf64)) && (base == 0 || base == 5 || base == 10)) ||
            ((raw_op == BINARY_OP_ADD_FLOAT || raw_op == BINARY_OP_SUBTRACT_FLOAT || raw_op == BINARY_OP_MULTIPLY_FLOAT) && (l_flt || r_flt))) {
            static constexpr MidOp K_FMOP[13] = {
                MidOp::AddF64, MidOp::PyBinOp, MidOp::FloorDivF64, MidOp::PyBinOp, MidOp::PyBinOp,
                MidOp::MulF64, MidOp::PyBinOp, MidOp::PyBinOp, MidOp::PowF64, MidOp::PyBinOp,
                MidOp::SubF64, MidOp::DivF64, MidOp::PyBinOp,
            };
            MidOp mop = (base >= 0 && base < 13) ? K_FMOP[base] : MidOp::PyBinOp;
            if (mop == MidOp::PowF64) {
                const bool int_exp = (rv != INVALID_VAL && rv < val_has_cf64.size() && val_has_cf64[rv] != 0u &&
                                      std::isfinite(val_const_f64[rv]) && val_const_f64[rv] == std::floor(val_const_f64[rv])) || r_int;
                if (!int_exp) mop = MidOp::PyBinOp;
            }
            if (mop != MidOp::PyBinOp) {
                if (g.unit) ++g.unit->fast_ops;
                return StackSlot::of(emit_v(blk, ValMeta{RepKind::Float64, OwnKind::Unboxed},
                                            MidInst{.op = mop, .a = ensure_f64(blk, lv, 1u), .b = ensure_f64(blk, rv, 1u)}));
            }
        }
        if (l_int && r_int && base != 4 && base != 8 && base != 11) {
            static constexpr MidOp K_IMOP[13] = {
                MidOp::AddI64Ovf, MidOp::BitAndI64, MidOp::FloorDivI64, MidOp::ShlI64, MidOp::PyBinOp,
                MidOp::MulI64Ovf, MidOp::ModI64, MidOp::BitOrI64, MidOp::PyBinOp, MidOp::SarI64,
                MidOp::SubI64Ovf, MidOp::PyBinOp, MidOp::BitXorI64,
            };
            const MidOp mop = (base >= 0 && base < 13) ? K_IMOP[base] : MidOp::PyBinOp;
            if (mop != MidOp::PyBinOp) {
                const RepKind rrep = (lr == RepKind::Bool && rr == RepKind::Bool && (base == 1 || base == 7 || base == 12)) ? RepKind::Bool : RepKind::Int64;
                if (g.unit) ++g.unit->fast_ops;
                return StackSlot::of(emit_v(blk, ValMeta{rrep, OwnKind::Unboxed},
                                            MidInst{.op = mop, .a = ensure_i64(blk, lv), .b = ensure_i64(blk, rv)}));
            }
        }
        if (oparg == 5 && !l_int && lv != INVALID_VAL && g.type_of(lv) == &PyList_Type &&
            lhs.iter_tag == IterTag::None && lhs.iter_aux1 != INVALID_VAL) {
            if (blk < blk_insts.size() && blk_insts[blk]) {
                auto& bv = *blk_insts[blk];
                for (size_t k = bv.size(); k-- > 0;) {
                    if (bv[k].op == MidOp::PyBuildList && bv[k].dst == lv) { bv[k].op = MidOp::Copy; bv[k].dst = bv[k].a = INVALID_VAL; break; }
                }
            }
            ValId rargs[2] = {lhs.iter_aux1, r_int ? ensure_i64(blk, rv) : ensure_pyobj(blk, rv)};
            const uint8_t aux = (g.type_of(lhs.iter_aux1) == &PyFloat_Type) ? 3u : 0u;
            if (g.unit) ++g.unit->fast_ops;
            return StackSlot::of(emit_v(blk, mk_obj(OwnKind::Owned, &PyList_Type, val_flags::VF_NON_NULL, aux),
                                        MidInst{.op = MidOp::CallNativeC, .sub_op = static_cast<uint8_t>(r_int ? 5u : 8u),
                                                .a = g.push_op_args(rargs), .b = 2u}));
        }
        return generic_op();
    }

    StackSlot emit_subscript_load(BlockId blk, const StackSlot& cont, const StackSlot& key) noexcept {
        if (cont.known_const && key.val != INVALID_VAL && g.unit) {
            PyObject* tmp_int = nullptr;
            PyObject* kobj = val_const_py[key.val];
            if (!kobj && val_has_ci64[key.val]) kobj = tmp_int = PyLong_FromLongLong(val_const_i64[key.val]);
            if (kobj) {
                QuasiConstResult qr = spec_resolve_quasiconst_subscr(cont.known_const, kobj, *g.unit);
                Py_XDECREF(tmp_int);
                if (qr.ok && qr.value) {
                    const ValId cv = emit_const_from_py(blk, qr.value);
                    PyObject* keep = g.keep_py_ref(qr.value);
                    Py_DECREF(qr.value);
                    if (g.unit) ++g.unit->fast_ops;
                    return StackSlot::of(cv, keep);
                }
            } else Py_XDECREF(tmp_int);
        }
        if (cont.val != INVALID_VAL && g.vals[cont.val].rep == RepKind::LocalDict) {
            const auto ldk = static_cast<LocalDictKind>(g.vals[cont.val].aux_tag);
            ValId kargs[3]{};
            if (const uint16_t nk = pack_ldict_key(blk, ldk, key.val, kargs); nk > 0u) {
                const bool int_res = (ldk == LocalDictKind::PairI64ToI64 || ldk == LocalDictKind::I64ToI64);
                const ValId d = emit_v(blk, int_res ? ValMeta{RepKind::Int64, OwnKind::Unboxed} : mk_obj(),
                                       MidInst{.op = MidOp::LocalDictGet, .sub_op = static_cast<uint8_t>(ldk),
                                               .a = cont.val, .b = g.push_op_args({kargs, nk}), .c = nk, .imm = 1});
                if (g.unit) ++g.unit->fast_ops;
                return StackSlot::of(d);
            }
            ldict_tainted = true;
        }
        if (cont.known_const && key.val != INVALID_VAL &&
            (g.vals[key.val].rep == RepKind::Int64 || g.vals[key.val].rep == RepKind::Bool)) {
            bool all_small = false;
            if (classify_small_int_dict(cont.known_const, all_small) && g.unit &&
                WatcherGraph::instance().watch_before_read_dict(cont.known_const)) {
                ValId wargs[1] = {ensure_i64(blk, key.val)};
                return emit_watched_int_dict_call(blk, cont.known_const, wargs, 3u, all_small);
            }
        }
        const bool key_int = (key.val != INVALID_VAL && (g.vals[key.val].rep == RepKind::Int64 || g.vals[key.val].rep == RepKind::Bool));
        if (const ValId span_v = resolve_span_val(cont.val); span_v != INVALID_VAL && key_int) {
            const auto dt = static_cast<SpanDType>(g.vals[span_v].aux_tag);
            if (g.unit) ++g.unit->fast_ops;
            return StackSlot::of(emit_v(blk, ValMeta{(dt == SpanDType::F64) ? RepKind::Float64 : RepKind::Int64, OwnKind::Unboxed},
                                        MidInst{.op = MidOp::LoadSpanElem, .sub_op = static_cast<uint8_t>(dt), .a = span_v, .b = ensure_i64(blk, key.val)}));
        }
        if (cont.val != INVALID_VAL && (g.type_of(cont.val) == &PyBytes_Type || g.type_of(cont.val) == &PyByteArray_Type) && key_int) {
            if (g.unit) ++g.unit->fast_ops;
            return StackSlot::of(emit_v(blk, ValMeta{RepKind::Int64, OwnKind::Unboxed},
                                        MidInst{.op = MidOp::LoadBytesElem, .sub_op = static_cast<uint8_t>(g.type_of(cont.val) == &PyByteArray_Type ? 1u : 0u),
                                                .a = cont.val, .b = ensure_i64(blk, key.val)}));
        }
        if (cont.val != INVALID_VAL && g.vals[cont.val].rep == RepKind::VirtualTuple && key.val != INVALID_VAL && val_has_ci64[key.val]) {
            const int64_t idx = val_const_i64[key.val];
            const uint16_t sid = g.vals[cont.val].extra_id;
            if (sid < g.virtual_schemas.size() && idx >= 0 && idx < g.virtual_schemas[sid].num_fields) {
                const RepKind frep = g.virtual_schemas[sid].field_reps[idx];
                if (g.unit) ++g.unit->fast_ops;
                return StackSlot::of(emit_v(blk, ValMeta{frep, (frep == RepKind::PyObj) ? OwnKind::BorrowedHeap : OwnKind::Unboxed},
                                            MidInst{.op = MidOp::LoadVirtualField, .a = cont.val, .imm = static_cast<int32_t>(idx)}));
            }
        }
        if (cont.val != INVALID_VAL && (g.type_of(cont.val) == &PyList_Type || g.type_of(cont.val) == &PyTuple_Type) && key_int) {
            const ValId c_obj = ensure_pyobj(blk, cont.val);
            if (g.type_of(cont.val) == &PyList_Type && g.vals[cont.val].aux_tag == 3u) {
                if (g.unit) ++g.unit->fast_ops;
                return StackSlot::of(emit_v(blk, ValMeta{RepKind::Float64, OwnKind::Unboxed},
                                            MidInst{.op = MidOp::LoadListElem, .sub_op = 2u, .a = c_obj, .b = ensure_i64(blk, key.val)}));
            }
            ValMeta om{RepKind::PyObj, OwnKind::BorrowedHeap, val_flags::VF_NON_NULL};
            if (g.type_of(cont.val) == &PyList_Type && g.vals[cont.val].aux_tag == 4u) om = mk_obj(OwnKind::BorrowedHeap, &PyList_Type, val_flags::VF_NON_NULL, 3u);
            else if (g.type_of(cont.val) == &PyList_Type && g.vals[cont.val].aux_tag == 6u) {
                if (auto* etp = obj_list_elem_tp.find(cont.val); etp && *etp) om = mk_obj(OwnKind::BorrowedHeap, *etp, val_flags::VF_NON_NULL, 5u);
            } else if (g.vals[cont.val].aux_tag == 1u) om.aux_tag = 2u;
            if (g.unit) ++g.unit->fast_ops;
            return StackSlot::of(emit_v(blk, om, MidInst{.op = MidOp::LoadListElem, .sub_op = static_cast<uint8_t>(g.type_of(cont.val) == &PyTuple_Type ? 1u : 0u),
                                                         .a = c_obj, .b = ensure_i64(blk, key.val)}));
        }
        ValMeta om = mk_obj();
        if (cont.val != INVALID_VAL && (g.vals[cont.val].flags & val_flags::VF_EXACT_TYPE) != 0u && key.known_const && PySlice_Check(key.known_const) &&
            (g.type_of(cont.val) == &PyList_Type || g.type_of(cont.val) == &PyTuple_Type ||
             g.type_of(cont.val) == &PyBytes_Type || g.type_of(cont.val) == &PyUnicode_Type)) {
            om.type_id = g.vals[cont.val].type_id; om.flags |= val_flags::VF_EXACT_TYPE;
        }
        if (g.unit) ++g.unit->generic_fallback_ops;
        return StackSlot::of(emit_v(blk, om, MidInst{.op = MidOp::LoadSubscr, .a = ensure_pyobj(blk, cont.val), .b = ensure_pyobj(blk, key.val)}));
    }

    void emit_subscript_store(BlockId blk, const StackSlot& cont, const StackSlot& key, const StackSlot& val) noexcept {
        const bool key_int = (key.val != INVALID_VAL && (g.vals[key.val].rep == RepKind::Int64 || g.vals[key.val].rep == RepKind::Bool));
        if (const ValId span_v = resolve_span_val(cont.val);
            span_v != INVALID_VAL && g.vals[span_v].extra_id != 0u && key_int &&
            val.val != INVALID_VAL && (g.vals[val.val].rep == RepKind::Int64 || g.vals[val.val].rep == RepKind::Bool || g.vals[val.val].rep == RepKind::Float64)) {
            const auto dt = static_cast<SpanDType>(g.vals[span_v].aux_tag);
            emit(blk, MidInst{.op = MidOp::StoreSpanElem, .sub_op = static_cast<uint8_t>(dt), .a = span_v,
                              .b = ensure_i64(blk, key.val), .c = (dt == SpanDType::F64) ? ensure_f64(blk, val.val) : ensure_i64(blk, val.val)});
            if (g.unit) ++g.unit->fast_ops;
            return;
        }
        if (cont.val != INVALID_VAL && g.type_of(cont.val) == &PyList_Type && key_int) {
            const uint8_t caux = g.vals[cont.val].aux_tag;
            const bool val_is_f64 = (val.val != INVALID_VAL && g.vals[val.val].rep == RepKind::Float64);
            if (any_homog_f64_list && (!val_is_f64 || caux == 4u || caux == 6u || caux == 7u)) {
                homog_f64_tainted = true;
            }
            const bool f64_fast = (caux == 3u && val_is_f64);
            emit(blk, MidInst{.op = MidOp::StoreListElem, .sub_op = static_cast<uint8_t>(f64_fast ? 2u : 0u),
                              .a = cont.val, .b = ensure_i64(blk, key.val), .c = f64_fast ? val.val : ensure_pyobj(blk, val.val)});
            if (g.unit) ++g.unit->fast_ops;
            return;
        }
        emit(blk, MidInst{.op = MidOp::StoreSubscr, .a = ensure_pyobj(blk, cont.val), .b = ensure_pyobj(blk, key.val), .c = ensure_pyobj(blk, val.val)});
        if (g.unit) ++g.unit->generic_fallback_ops;
    }

    StackSlot emit_compare_op(BlockId blk, int oparg, const StackSlot& lhs, const StackSlot& rhs) noexcept {
        static constexpr CondCode K_CC[6] = {CondCode::Lt, CondCode::Le, CondCode::Eq, CondCode::Ne, CondCode::Gt, CondCode::Ge};
        const int idx = (oparg >> 5) & 7;
        const ValId lv = lhs.val, rv = rhs.val;
        const RepKind lr = (lv != INVALID_VAL) ? g.vals[lv].rep : RepKind::PyObj;
        const RepKind rr = (rv != INVALID_VAL) ? g.vals[rv].rep : RepKind::PyObj;
        const bool l_int = (lr == RepKind::Int64 || lr == RepKind::Bool), r_int = (rr == RepKind::Int64 || rr == RepKind::Bool);
        const bool l_flt = (lr == RepKind::Float64), r_flt = (rr == RepKind::Float64);
        if (idx <= 5 && ((l_flt && (r_flt || r_int)) || (r_flt && l_int))) {
            if (g.unit) ++g.unit->fast_ops;
            return StackSlot::of(emit_v(blk, ValMeta{RepKind::Bool, OwnKind::Unboxed},
                                        MidInst{.op = MidOp::CmpF64, .sub_op = static_cast<uint8_t>(K_CC[idx]), .a = ensure_f64(blk, lv), .b = ensure_f64(blk, rv)}));
        }
        if (idx <= 5 && l_int && r_int) {
            if (g.unit) ++g.unit->fast_ops;
            return StackSlot::of(emit_v(blk, ValMeta{RepKind::Bool, OwnKind::Unboxed},
                                        MidInst{.op = MidOp::CmpI64, .sub_op = static_cast<uint8_t>(K_CC[idx]), .a = ensure_i64(blk, lv), .b = ensure_i64(blk, rv)}));
        }
        const bool force_bool = (oparg & 16) != 0;
        if (idx == 2 || idx == 3) {
            auto ascii1 = [](PyObject* o, uint8_t& c) noexcept {
                if (!o || !PyUnicode_CheckExact(o) || PyUnicode_GET_LENGTH(o) != 1 || PyUnicode_KIND(o) != 1 || PyUnicode_1BYTE_DATA(o)[0] >= 128u) return false;
                c = PyUnicode_1BYTE_DATA(o)[0]; return true;
            };
            uint8_t ch = 0;
            const bool rhs_a1 = ascii1(rhs.known_const, ch);
            const bool lhs_a1 = !rhs_a1 && ascii1(lhs.known_const, ch);
            const ValId other = rhs_a1 ? lv : (lhs_a1 ? rv : INVALID_VAL);
            const bool other_str = (other != INVALID_VAL && (g.vals[other].flags & val_flags::VF_EXACT_TYPE) != 0u && g.type_of(other) == &PyUnicode_Type);
            if (other != INVALID_VAL && (force_bool || other_str)) {
                ValId sargs[1] = {ensure_pyobj(blk, other)};
                if (g.unit) ++g.unit->fast_ops;
                return StackSlot::of(emit_v(blk, ValMeta{RepKind::Bool, OwnKind::Unboxed},
                                            MidInst{.op = MidOp::CallNativeC, .sub_op = 6u, .a = g.push_op_args(sargs), .b = 1u,
                                                    .imm = static_cast<int32_t>(ch) | (idx == 3 ? 256 : 0) | (lhs_a1 ? 512 : 0)}));
            }
        }
        if (g.unit) ++g.unit->generic_fallback_ops;
        return StackSlot::of(emit_v(blk, force_bool ? ValMeta{RepKind::Bool, OwnKind::Unboxed} : mk_obj(),
                                    MidInst{.op = MidOp::PyRichCmp, .sub_op = static_cast<uint8_t>((idx & 7) | (force_bool ? 16 : 0)),
                                            .a = ensure_pyobj(blk, lv), .b = ensure_pyobj(blk, rv)}));
    }

    void guard_exact_type(BlockId blk, ValId v, PyTypeObject* tp) noexcept {
        const uint16_t tid = g.intern_type(tp);
        g.keep_py_ref(reinterpret_cast<PyObject*>(tp));
        g.vals[v].type_id = tid;
        g.vals[v].flags |= val_flags::VF_EXACT_TYPE | (is_exact_primitive_type(tp) ? val_flags::VF_NO_REENTER_DEALLOC : 0u);
        emit(blk, MidInst{.op = MidOp::GuardType, .a = v, .imm = static_cast<int32_t>(tid)});
    }

    bool pack_pyobj_args(BlockId blk, std::span<const StackSlot> args, ArenaVec<ValId>& out, ValId prefix = INVALID_VAL) noexcept {
        if (!out.reserve(args.size() + (prefix != INVALID_VAL ? 1u : 0u))) return false;
        if (prefix != INVALID_VAL && !out.push_back(ensure_pyobj(blk, prefix))) return false;
        for (const auto& a_s : args) if (!out.push_back(ensure_pyobj(blk, a_s.val))) return false;
        return true;
    }

    ValId emit_jump_cond(BlockId b, uint8_t op, ValId raw_c) noexcept {
        if (op == POP_JUMP_IF_TRUE || op == POP_JUMP_IF_FALSE) return ensure_bool(b, raw_c);
        return emit_v(b, ValMeta{RepKind::Bool, OwnKind::Unboxed},
                      MidInst{.op = MidOp::PyIsOp, .sub_op = static_cast<uint8_t>(op == POP_JUMP_IF_NOT_NONE ? 1u : 0u),
                              .a = ensure_pyobj(b, raw_c), .b = emit_const_py(b, Py_None)});
    }

    void emit_raise_op(BlockId b, int a, ArenaVec<StackSlot>& stk) noexcept {
        ValId ev = INVALID_VAL;
        if (a == 1 && !stk.empty()) { ev = ensure_pyobj(b, stk.back().val); stk.pop_back(); }
        else if (a == 2 && stk.size() >= 2) { stk.pop_back(); ev = ensure_pyobj(b, stk.back().val); stk.pop_back(); }
        emit(b, MidInst{.op = MidOp::Raise, .a = ev, .imm = a});
    }

    int find_virtual_field(const VirtualSchema& sc, PyObject* anm) const noexcept {
        for (int k = 0; k < sc.num_fields; ++k) {
            if (sc.field_names[k] == anm || (sc.field_names[k] && PyUnicode_Compare(sc.field_names[k], anm) == 0)) return k;
        }
        return -1;
    }

    // Shared bytecode lowering for the 28 opcodes common to `lower_all_blocks` and `try_inline_py_func`!
    bool lower_shared_op(BlockId& cur_b, const rt::DecodedBc& ins, PyCodeObject* cur_co,
                         ArenaVec<StackSlot>& locs, ArenaVec<StackSlot>& stk, bool& ok) noexcept {
        const uint8_t b = ins.base_op; const int a = ins.arg;
        auto pop_s = [&]() noexcept -> StackSlot { if (stk.empty()) { ok = false; return {}; } auto s = stk.back(); stk.pop_back(); return s; };
        auto push_s = [&](const StackSlot& s) noexcept { if (!stk.push_back(s)) ok = false; };
        switch (b) {
            case RESUME: case NOP: case NOT_TAKEN: case COPY_FREE_VARS: return true;
            case POP_TOP: (void)pop_s(); return true;
            case PUSH_NULL: push_s(StackSlot::null_slot()); return true;
            case COPY:
                if (a <= 0 || static_cast<size_t>(a) > stk.size()) { ok = false; return true; }
                { StackSlot dup = stk[stk.size() - static_cast<size_t>(a)]; if (dup.iter_tag == IterTag::None) dup.iter_aux1 = INVALID_VAL; push_s(dup); }
                return true;
            case SWAP:
                if (a < 2 || static_cast<size_t>(a) > stk.size()) { ok = false; return true; }
                std::swap(stk.back(), stk[stk.size() - static_cast<size_t>(a)]); return true;
            case LOAD_SMALL_INT: push_s(StackSlot::of(emit_const_i64(cur_b, a))); return true;
            case LOAD_CONST: { PyObject* c = PyTuple_GET_ITEM(cur_co->co_consts, a); push_s(StackSlot::of(emit_const_from_py(cur_b, c), c)); return true; }
            case LOAD_COMMON_CONSTANT: { PyObject* c = rt::get_common_const(a); if (!c) ok = false; else push_s(StackSlot::of(emit_const_from_py(cur_b, c), c)); return true; }
            case LOAD_FAST: case LOAD_FAST_BORROW:
                if (a < 0 || static_cast<size_t>(a) >= locs.size()) ok = false; else push_s(locs[static_cast<size_t>(a)]);
                return true;
            case LOAD_FAST_CHECK:
                if (a < 0 || static_cast<size_t>(a) >= locs.size()) { ok = false; return true; }
                {
                    const StackSlot ls = locs[static_cast<size_t>(a)];
                    if (ls.val != INVALID_VAL && (g.vals[ls.val].flags & val_flags::VF_NULLABLE) != 0u) {
                        emit(cur_b, MidInst{.op = MidOp::GuardNotNull, .a = ls.val, .imm = intern_name(PyTuple_GET_ITEM(cur_co->co_localsplusnames, a))});
                    }
                    push_s(ls);
                }
                return true;
            case LOAD_FAST_LOAD_FAST: case LOAD_FAST_BORROW_LOAD_FAST_BORROW: {
                const size_t s0 = static_cast<size_t>((a >> 4) & 0xF), s1 = static_cast<size_t>(a & 0xF);
                if (s0 >= locs.size() || s1 >= locs.size()) ok = false; else { push_s(locs[s0]); push_s(locs[s1]); }
                return true;
            }
            case STORE_FAST_STORE_FAST: {
                const size_t s0 = static_cast<size_t>((a >> 4) & 0xF), s1 = static_cast<size_t>(a & 0xF);
                if (stk.size() < 2 || s0 >= locs.size() || s1 >= locs.size()) ok = false;
                else {
                    const StackSlot v0 = pop_s(), v1 = pop_s();
                    if (&locs == active_locals) { store_root_local(locs, static_cast<int>(s0), v0); store_root_local(locs, static_cast<int>(s1), v1); }
                    else { locs[s0] = v0; locs[s1] = v1; }
                }
                return true;
            }
            case STORE_FAST_LOAD_FAST: {
                const size_t s0 = static_cast<size_t>((a >> 4) & 0xF), s1 = static_cast<size_t>(a & 0xF);
                if (s0 >= locs.size() || s1 >= locs.size()) ok = false;
                else {
                    const StackSlot v0 = pop_s();
                    if (ok) {
                        if (&locs == active_locals) store_root_local(locs, static_cast<int>(s0), v0); else locs[s0] = v0;
                        push_s(locs[s1]);
                    }
                }
                return true;
            }
            case LOAD_ATTR: {
                const StackSlot obj = pop_s(); if (!ok) return true;
                const StackSlot res = emit_load_attr(cur_b, obj, PyTuple_GET_ITEM(cur_co->co_names, a >> 1), (a & 1) != 0);
                push_s(res);
                if (a & 1) push_s(res.meth_name ? StackSlot::of(res.meth_self) : StackSlot::null_slot());
                return true;
            }
            case STORE_ATTR: { const StackSlot obj = pop_s(), val = pop_s(); if (ok) emit_store_attr(cur_b, obj, PyTuple_GET_ITEM(cur_co->co_names, a), val); return true; }
            case BINARY_OP: { const StackSlot r = pop_s(), l = pop_s(); if (ok) push_s(emit_binary_op(cur_b, a, ins.raw_op, l, r)); return true; }
            case COMPARE_OP: { const StackSlot r = pop_s(), l = pop_s(); if (ok) push_s(emit_compare_op(cur_b, a, l, r)); return true; }
            case CONTAINS_OP: { const StackSlot sq = pop_s(), it = pop_s(); if (ok) push_s(emit_contains_op(cur_b, sq, it, a != 0)); return true; }
            case TO_BOOL: { const StackSlot v = pop_s(); if (ok) push_s(StackSlot::of(ensure_bool(cur_b, v.val))); return true; }
            case UNARY_NOT: { const StackSlot v = pop_s(); if (ok) push_s(emit_unary_not(cur_b, v)); return true; }
            case UNARY_NEGATIVE: { const StackSlot v = pop_s(); if (ok) push_s(emit_unary_neg(cur_b, v)); return true; }
            case BUILD_LIST: case BUILD_SET: {
                if (static_cast<int>(stk.size()) < a) { ok = false; return true; }
                ArenaVec<ValId> vargs(arena);
                if (!vargs.resize(static_cast<size_t>(a))) { ok = false; return true; }
                for (int idx = a - 1; idx >= 0; --idx) vargs[static_cast<size_t>(idx)] = ensure_pyobj(cur_b, pop_s().val);
                push_s(emit_build_seq(cur_b, b == BUILD_LIST ? MidOp::PyBuildList : MidOp::PyBuildSet,
                                      b == BUILD_LIST ? &PyList_Type : &PySet_Type, vargs.span(), static_cast<uint16_t>(a)));
                return true;
            }
            default: return false;
        }
    }

    // Inline a straight-line or loop-free small multi-block Python function/method/setter at depth <= 2!
    bool try_inline_py_func(BlockId& blk, PyFunctionObject* callee_fn, std::span<const StackSlot> args,
                            StackSlot& out_res, bool allow_cfg = true) noexcept {
        if (!callee_fn || !callee_fn->func_code || !PyCode_Check(callee_fn->func_code)) return false;
        auto* cco = reinterpret_cast<PyCodeObject*>(callee_fn->func_code);
        if (!spec_can_inline_callee(callee_fn, cco, inline_depth + 1) || cco->co_nlocalsplus > 32 ||
            static_cast<int>(args.size()) > cco->co_argcount) return false;
        const int missing = cco->co_argcount - static_cast<int>(args.size());
        PyObject* defs = callee_fn->func_defaults;
        if (missing > 0) {
            if (!defs || !PyTuple_Check(defs) || PyTuple_GET_SIZE(defs) < missing) return false;
            const Py_ssize_t off = PyTuple_GET_SIZE(defs) - missing;
            for (int mi = 0; mi < missing; ++mi) if (!spec_is_foldable_leaf(PyTuple_GET_ITEM(defs, off + mi))) return false;
        }

        ArenaVec<rt::DecodedBc> cbcs(arena);
        bool straight = true;
        bool multi_ok = (allow_cfg && inline_depth < 2 && cco->co_exceptiontable && PyBytes_GET_SIZE(cco->co_exceptiontable) == 0);
        const bool ok_d = rt::for_each_bytecode<false>(cco, [&](const rt::DecodedBc& ins) {
            const uint8_t b = ins.base_op;
            if (b == JUMP_BACKWARD || b == JUMP_BACKWARD_NO_INTERRUPT || b == FOR_ITER || b == RERAISE) { straight = multi_ok = false; return false; }
            if (b == JUMP_FORWARD || b == POP_JUMP_IF_FALSE || b == POP_JUMP_IF_TRUE ||
                b == POP_JUMP_IF_NONE || b == POP_JUMP_IF_NOT_NONE || b == RAISE_VARARGS) straight = false;
            switch (b) {
                case RESUME: case NOP: case NOT_TAKEN: case COPY_FREE_VARS: case POP_TOP: case PUSH_NULL: case COPY: case SWAP:
                case LOAD_SMALL_INT: case LOAD_CONST: case LOAD_COMMON_CONSTANT: case LOAD_FAST: case LOAD_FAST_BORROW:
                case LOAD_FAST_CHECK: case LOAD_FAST_LOAD_FAST: case LOAD_FAST_BORROW_LOAD_FAST_BORROW: case STORE_FAST:
                case STORE_FAST_STORE_FAST: case STORE_FAST_LOAD_FAST: case LOAD_GLOBAL: case LOAD_ATTR: case STORE_ATTR:
                case BINARY_OP: case COMPARE_OP: case CONTAINS_OP: case CALL: case RETURN_VALUE: case IS_OP: case TO_BOOL:
                case UNARY_NOT: case UNARY_NEGATIVE: case STORE_SUBSCR: case BUILD_TUPLE: case BUILD_LIST:
                case JUMP_FORWARD: case POP_JUMP_IF_FALSE: case POP_JUMP_IF_TRUE: case POP_JUMP_IF_NONE:
                case POP_JUMP_IF_NOT_NONE: case RAISE_VARARGS: break;
                default: straight = multi_ok = false; return false;
            }
            return cbcs.push_back(ins);
        });
        if (!ok_d || cbcs.empty() || (!straight && (!multi_ok || cbcs.size() > 56u))) return false;

        // Pre-validate all globals exist BEFORE mutating caller blocks!
        for (const auto& ins : cbcs) {
            if (ins.base_op == LOAD_GLOBAL) {
                PyObject* hit = nullptr;
                if (!lookup_fn_global_or_builtin(callee_fn, PyTuple_GET_ITEM(cco->co_names, ins.arg >> 1), g, false, hit)) return false;
                Py_DECREF(hit);
            }
        }

        auto watch_callee = [&]() noexcept {
            (void)WatcherGraph::instance().watch_before_read_func(callee_fn);
            if (g.unit) {
                g.keep_py_ref(reinterpret_cast<PyObject*>(callee_fn));
                g.unit->watched_funcs.push_back(callee_fn);
                if (callee_fn->func_globals && PyDict_CheckExact(callee_fn->func_globals) && callee_fn->func_globals != fn->func_globals) {
                    g.unit->watched_dicts.push_back(callee_fn->func_globals);
                }
            }
        };
        auto init_callee_locals = [&](BlockId target_b, ArenaVec<StackSlot>& cloc) noexcept -> bool {
            if (!cloc.resize(static_cast<size_t>(cco->co_nlocalsplus))) return false;
            for (size_t i = 0; i < args.size(); ++i) cloc[i] = args[i];
            if (missing > 0 && defs) {
                const Py_ssize_t off = PyTuple_GET_SIZE(defs) - missing;
                for (int mi = 0; mi < missing; ++mi) {
                    PyObject* dv = PyTuple_GET_ITEM(defs, off + mi);
                    cloc[args.size() + static_cast<size_t>(mi)] = StackSlot::of(emit_const_from_py(target_b, dv), g.keep_py_ref(dv));
                }
            }
            return true;
        };

        auto exec_one_op = [&](BlockId& cur_cb, const rt::DecodedBc& ins, ArenaVec<StackSlot>& cloc,
                               ArenaVec<StackSlot>& cstk, bool& ok, bool& returned, StackSlot& ret_slot) noexcept -> bool {
            if (lower_shared_op(cur_cb, ins, cco, cloc, cstk, ok)) return true;
            const uint8_t b = ins.base_op; const int a = ins.arg;
            auto pop_c = [&]() noexcept -> StackSlot { if (cstk.empty()) { ok = false; return {}; } auto s = cstk.back(); cstk.pop_back(); return s; };
            switch (b) {
                case STORE_FAST:
                    if (a < 0 || a >= cco->co_nlocalsplus) { ok = false; return true; }
                    cloc[static_cast<size_t>(a)] = pop_c(); return true;
                case LOAD_GLOBAL: {
                    PyObject* hit = nullptr;
                    if (!lookup_fn_global_or_builtin(callee_fn, PyTuple_GET_ITEM(cco->co_names, a >> 1), g, true, hit)) { ok = false; return true; }
                    const ValId cv = emit_const_from_py(cur_cb, hit);
                    PyObject* keep = g.keep_py_ref(hit); Py_DECREF(hit);
                    ok = cstk.push_back(StackSlot::of(cv, keep)) && (!(a & 1) || cstk.push_back(StackSlot::null_slot()));
                    return true;
                }
                case IS_OP: {
                    const StackSlot r = pop_c(), l = pop_c();
                    if (!ok) return true;
                    if (l.val == INVALID_VAL || r.val == INVALID_VAL || g.vals[l.val].rep != RepKind::PyObj || g.vals[r.val].rep != RepKind::PyObj) { ok = false; return true; }
                    ok = cstk.push_back(StackSlot::of(emit_v(cur_cb, ValMeta{RepKind::Bool, OwnKind::Unboxed},
                                                             MidInst{.op = MidOp::PyIsOp, .sub_op = static_cast<uint8_t>(a & 1), .a = l.val, .b = r.val})));
                    return true;
                }
                case STORE_SUBSCR: { const StackSlot ky = pop_c(), ct = pop_c(), vl = pop_c(); if (ok) emit_subscript_store(cur_cb, ct, ky, vl); return true; }
                case BUILD_TUPLE: {
                    if (static_cast<int>(cstk.size()) < a) { ok = false; return true; }
                    ArenaVec<ValId> vargs(arena);
                    if (!vargs.resize(static_cast<size_t>(a))) { ok = false; return true; }
                    for (int idx = a - 1; idx >= 0; --idx) vargs[static_cast<size_t>(idx)] = ensure_pyobj(cur_cb, pop_c().val);
                    ok = cstk.push_back(emit_build_seq(cur_cb, MidOp::PyBuildTuple, &PyTuple_Type, vargs.span(), static_cast<uint16_t>(a)));
                    return true;
                }
                case CALL: {
                    if (static_cast<int>(cstk.size()) < a + 2) { ok = false; return true; }
                    ArenaVec<StackSlot> sub_args(arena);
                    if (!sub_args.resize(static_cast<size_t>(a))) { ok = false; return true; }
                    for (int k = a - 1; k >= 0; --k) sub_args[static_cast<size_t>(k)] = pop_c();
                    const StackSlot sv = pop_c(), fv = pop_c();
                    if (a == 3 && sv.is_null && fv.known_const && spec_is_object_setattr(fv.known_const) &&
                        sub_args[1].known_const && PyUnicode_CheckExact(sub_args[1].known_const) && sub_args[0].val != INVALID_VAL &&
                        (g.vals[sub_args[0].val].rep == RepKind::VirtualObj ||
                         ((g.vals[sub_args[0].val].flags & val_flags::VF_EXACT_TYPE) != 0u &&
                          g.type_of(sub_args[0].val) != nullptr && spec_resolve_attr_layout(g.type_of(sub_args[0].val), sub_args[1].known_const, g.unit).is_slot))) {
                        emit_direct_slot_store(cur_cb, sub_args[0], sub_args[1].known_const, sub_args[2]);
                        ok = cstk.push_back(StackSlot::of(emit_const_py(cur_cb, Py_None), Py_None));
                        return true;
                    }
                    StackSlot cres{};
                    ok = emit_call(cur_cb, fv, sv, sub_args.span(), nullptr, cres) && cstk.push_back(cres);
                    return true;
                }
                case RETURN_VALUE: ret_slot = pop_c(); returned = ok; return true;
                default: return false;
            }
        };

        if (straight) {
            const BlockId orig_blk = blk;
            const size_t saved_insts = blk_insts[orig_blk]->size();
            ++inline_depth;
            ArenaVec<StackSlot> cloc(arena), cstk(arena);
            bool ok = init_callee_locals(blk, cloc) && cstk.reserve(16u), returned = false;
            for (size_t i = 0; i < cbcs.size() && ok && !returned; ++i) if (!exec_one_op(blk, cbcs[i], cloc, cstk, ok, returned, out_res)) ok = false;
            --inline_depth;
            if (ok && returned) {
                watch_callee();
                if (g.unit) { record_intrinsic(g.unit, g.line_for_pc(cur_pc), "inline_py_func", "mid_inline"); ++g.unit->fast_ops; }
                return true;
            }
            if (blk == orig_blk) {
                while (blk_insts[orig_blk]->size() > saved_insts) blk_insts[orig_blk]->pop_back();
            } else {
                failed = true;
            }
            return false;
        }

        // Multi-block loop-free callee inlining (depth <= 2, <= 12 blocks, <= 56 bytecodes)!
        ArenaVec<int32_t> cpc_to_i(arena), ci_to_blk(arena);
        ArenaVec<uint8_t> is_ldr(arena);
        if (!cpc_to_i.resize(cbcs.back().npc + 2u, -1) || !is_ldr.resize_zeroed(cbcs.size()) || !ci_to_blk.resize(cbcs.size(), -1)) return false;
        for (size_t i = 0; i < cbcs.size(); ++i) cpc_to_i[cbcs[i].pc] = static_cast<int32_t>(i);
        is_ldr[0] = 1u;
        for (size_t i = 0; i < cbcs.size(); ++i) {
            const int32_t tpc = branch_target_pc(cbcs[i]);
            if (tpc >= 0) {
                if (static_cast<uint32_t>(tpc) >= cpc_to_i.size() || cpc_to_i[static_cast<size_t>(tpc)] <= static_cast<int32_t>(i)) return false;
                is_ldr[static_cast<size_t>(cpc_to_i[static_cast<size_t>(tpc)])] = 1u;
            }
            if (is_jump_or_term_op(cbcs[i].base_op) && i + 1u < cbcs.size()) is_ldr[i + 1u] = 1u;
        }
        struct CBlk {
            uint32_t b0 = 0, b1 = 0; int32_t s0 = -1, s1 = -1; uint16_t indeg = 0; BlockId mid_id = INVALID_BLOCK; bool visited = false;
            ArenaVec<StackSlot> *loc = nullptr, *stk = nullptr; ArenaVec<ValId>* join_p = nullptr; ArenaVec<uint16_t>* join_tags = nullptr;
        };
        ArenaVec<CBlk> cblks(arena);
        for (size_t i = 0; i < cbcs.size(); ++i) {
            if (!is_ldr[i]) continue;
            size_t j = i + 1u;
            while (j < cbcs.size() && !is_ldr[j]) ++j;
            const int32_t cid = static_cast<int32_t>(cblks.size());
            if (!cblks.push_back(CBlk{static_cast<uint32_t>(i), static_cast<uint32_t>(j)})) return false;
            for (size_t k = i; k < j; ++k) ci_to_blk[k] = cid;
        }
        if (cblks.size() > 12u) return false;

        uint32_t mod_mask = 0u;
        for (const auto& ins : cbcs) {
            if (ins.base_op == STORE_FAST && ins.arg < 32) mod_mask |= (1u << ins.arg);
            else if (ins.base_op == STORE_FAST_LOAD_FAST) mod_mask |= (1u << ((ins.arg >> 4) & 0xF));
            else if (ins.base_op == STORE_FAST_STORE_FAST) mod_mask |= (1u << ((ins.arg >> 4) & 0xF)) | (1u << (ins.arg & 0xF));
        }
        for (auto& cb : cblks) {
            const auto& last = cbcs[cb.b1 - 1u];
            const int32_t tpc = branch_target_pc(last);
            const int32_t tblk = (tpc >= 0) ? ci_to_blk[static_cast<size_t>(cpc_to_i[static_cast<size_t>(tpc)])] : -1;
            const int32_t fblk = (op_falls_through(last.base_op) && cb.b1 < cbcs.size()) ? ci_to_blk[cb.b1] : -1;
            if (last.base_op == JUMP_FORWARD) cb.s0 = tblk;
            else if (last.base_op == POP_JUMP_IF_FALSE) { cb.s0 = fblk; cb.s1 = tblk; }
            else if (last.base_op == POP_JUMP_IF_TRUE || last.base_op == POP_JUMP_IF_NONE || last.base_op == POP_JUMP_IF_NOT_NONE) { cb.s0 = tblk; cb.s1 = fblk; }
            else if (op_falls_through(last.base_op)) cb.s0 = fblk;
            if (cb.s0 >= 0) ++cblks[static_cast<size_t>(cb.s0)].indeg;
            if (cb.s1 >= 0) ++cblks[static_cast<size_t>(cb.s1)].indeg;
        }

        watch_callee();
        const BlockId saved_s0 = binfo[blk].succ0_blk, saved_s1 = binfo[blk].succ1_blk;
        for (auto& cb : cblks) {
            cb.mid_id = alloc_block(cur_pc, 0u, 0u);
            cb.join_p = arena_new<ArenaVec<ValId>>(arena, arena);
            cb.join_tags = arena_new<ArenaVec<uint16_t>>(arena, arena);
            if (cb.mid_id == INVALID_BLOCK || !cb.join_p || !cb.join_tags) return false;
        }
        const BlockId cont_blk = alloc_block(cur_pc, 0u, 0u);
        if (cont_blk == INVALID_BLOCK) return false;
        binfo[cont_blk].succ0_blk = saved_s0; binfo[cont_blk].succ1_blk = saved_s1; binfo[cont_blk].is_join = 1u;
        const ValId ret_pv = alloc_val(mk_obj());
        if (!blk_params[cont_blk]->push_back(ret_pv) || !blk_param_locals[cont_blk]->push_back(0x8000u)) return false;

        binfo[blk].succ0_blk = cblks[0].mid_id; binfo[blk].succ1_blk = INVALID_BLOCK;
        emit(blk, MidInst{.op = MidOp::Jump, .imm = static_cast<int32_t>(cblks[0].mid_id)});
        auto* eloc = arena_new<ArenaVec<StackSlot>>(arena, arena);
        auto* estk = arena_new<ArenaVec<StackSlot>>(arena, arena);
        if (!eloc || !estk || !init_callee_locals(cblks[0].mid_id, *eloc)) return false;
        cblks[0].visited = true; cblks[0].loc = eloc; cblks[0].stk = estk;

        auto wire_c_edge = [&](BlockId src_mid, int32_t dst_ci, uint32_t sidx, const ArenaVec<StackSlot>& cloc, const ArenaVec<StackSlot>& cstk) noexcept -> bool {
            if (dst_ci < 0) return true;
            auto& db = cblks[static_cast<size_t>(dst_ci)];
            auto* evec = (sidx == 0u) ? blk_edge0[src_mid] : blk_edge1[src_mid];
            evec->clear();
            if (db.indeg <= 1u) {
                if (!db.visited) { db.loc = clone_slots(cloc); db.stk = clone_slots(cstk); db.visited = true; }
                return !failed;
            }
            if (!db.visited) {
                binfo[db.mid_id].is_join = 1u;
                db.loc = clone_slots(cloc); db.stk = clone_slots(cstk);
                if (!db.loc || !db.stk) return false;
                for (size_t i = 0; i < cloc.size(); ++i) {
                    if ((mod_mask & (1u << i)) != 0u) {
                        const ValId pv = alloc_val(mk_obj(OwnKind::Owned, nullptr, val_flags::VF_NULLABLE));
                        if (!blk_params[db.mid_id]->push_back(pv) || !blk_param_locals[db.mid_id]->push_back(static_cast<uint16_t>(i)) ||
                            !db.join_p->push_back(pv) || !db.join_tags->push_back(static_cast<uint16_t>(i))) return false;
                        (*db.loc)[i] = StackSlot::of(pv);
                    }
                }
                for (size_t si = 0; si < cstk.size(); ++si) {
                    if (!cstk[si].is_null && !cstk[si].is_pad && cstk[si].val != INVALID_VAL) {
                        const ValId pv = alloc_val(mk_obj());
                        const uint16_t tg = static_cast<uint16_t>(0x8000u | si);
                        if (!blk_params[db.mid_id]->push_back(pv) || !blk_param_locals[db.mid_id]->push_back(tg) ||
                            !db.join_p->push_back(pv) || !db.join_tags->push_back(tg)) return false;
                        (*db.stk)[si] = StackSlot::of(pv);
                    }
                }
                db.visited = true;
            }
            for (size_t pi = 0; pi < db.join_p->size(); ++pi) {
                const uint16_t tg = (*db.join_tags)[pi];
                const StackSlot& src = ((tg & 0x8000u) == 0u) ? cloc[tg] : cstk[tg & 0x7FFFu];
                if (!evec->push_back(src.val != INVALID_VAL ? ensure_pyobj(src_mid, src.val) : emit_const_py(src_mid, nullptr))) return false;
            }
            return true;
        };

        ++inline_depth;
        bool ok = true, any_ret = false;
        for (size_t ci = 0; ci < cblks.size() && ok; ++ci) {
            if (!cblks[ci].visited) continue;
            BlockId cur_cb = cblks[ci].mid_id;
            ArenaVec<StackSlot> cloc(arena), cstk(arena);
            if (!cloc.resize(cblks[ci].loc->size()) || !cstk.resize(cblks[ci].stk->size())) { ok = false; break; }
            for (size_t i = 0; i < cloc.size(); ++i) cloc[i] = (*cblks[ci].loc)[i];
            for (size_t i = 0; i < cstk.size(); ++i) cstk[i] = (*cblks[ci].stk)[i];
            auto emit_c_jump = [&](int32_t s0) noexcept {
                if (s0 < 0 || !wire_c_edge(cur_cb, s0, 0u, cloc, cstk)) { ok = false; return; }
                binfo[cur_cb].succ0_blk = cblks[static_cast<size_t>(s0)].mid_id;
                emit(cur_cb, MidInst{.op = MidOp::Jump, .imm = static_cast<int32_t>(binfo[cur_cb].succ0_blk)});
            };
            bool term = false;
            for (uint32_t k = cblks[ci].b0; k < cblks[ci].b1 && ok && !term; ++k) {
                const auto& ins = cbcs[k]; const uint8_t b = ins.base_op;
                if (b == RETURN_VALUE) {
                    if (cstk.empty() || !blk_edge0[cur_cb]->push_back(ensure_pyobj(cur_cb, cstk.back().val))) { ok = false; break; }
                    cstk.pop_back(); binfo[cur_cb].succ0_blk = cont_blk; binfo[cur_cb].succ1_blk = INVALID_BLOCK;
                    emit(cur_cb, MidInst{.op = MidOp::Jump, .imm = static_cast<int32_t>(cont_blk)});
                    term = any_ret = true;
                } else if (b == RAISE_VARARGS) {
                    binfo[cur_cb].succ0_blk = binfo[cur_cb].succ1_blk = INVALID_BLOCK;
                    emit_raise_op(cur_cb, ins.arg, cstk);
                    term = true;
                } else if (b == JUMP_FORWARD) {
                    emit_c_jump(cblks[ci].s0); term = true;
                } else if (b == POP_JUMP_IF_TRUE || b == POP_JUMP_IF_FALSE || b == POP_JUMP_IF_NONE || b == POP_JUMP_IF_NOT_NONE) {
                    if (cstk.empty()) { ok = false; break; }
                    const ValId raw_c = cstk.back().val; cstk.pop_back();
                    const ValId cond = emit_jump_cond(cur_cb, b, raw_c);
                    const int32_t s0 = cblks[ci].s0, s1 = cblks[ci].s1;
                    if (s0 < 0 || s1 < 0 || !wire_c_edge(cur_cb, s0, 0u, cloc, cstk) || !wire_c_edge(cur_cb, s1, 1u, cloc, cstk)) { ok = false; break; }
                    binfo[cur_cb].succ0_blk = cblks[static_cast<size_t>(s0)].mid_id;
                    binfo[cur_cb].succ1_blk = cblks[static_cast<size_t>(s1)].mid_id;
                    emit(cur_cb, MidInst{.op = MidOp::BranchIf, .a = cond, .imm = static_cast<int32_t>(binfo[cur_cb].succ0_blk)});
                    term = true;
                } else {
                    StackSlot dummy{}; bool rflag = false;
                    if (!exec_one_op(cur_cb, ins, cloc, cstk, ok, rflag, dummy)) ok = false;
                }
            }
            if (ok && !term && cblks[ci].s0 >= 0) emit_c_jump(cblks[ci].s0);
        }
        --inline_depth;
        if (!ok || !any_ret) { failed = true; return false; }
        blk = cur_blk = cont_blk;
        out_res = StackSlot::of(ret_pv);
        if (g.unit) { record_intrinsic(g.unit, g.line_for_pc(cur_pc), "inline_py_func", "mid_inline_cfg"); ++g.unit->fast_ops; }
        return true;
    }

    void store_root_local(ArenaVec<StackSlot>& locals, int a, const StackSlot& sv) noexcept {
        if (sv.is_null && sv.is_unbound && !local_must_nullable[static_cast<size_t>(a)]) { locals[static_cast<size_t>(a)] = StackSlot::unbound_slot(); return; }
        locals[static_cast<size_t>(a)] = sv;
        if (cur_blk == 1u && a >= 0 && a < g.num_locals && b1_dom.test(static_cast<uint16_t>(a))) b1_dom_slots[static_cast<size_t>(a)] = sv;
        auto tag_list_params = [&](uint8_t aux) noexcept {
            const uint16_t ltid = g.intern_type(&PyList_Type);
            for (BlockId ob = 0u; ob < binfo.size(); ++ob) {
                for (size_t pi = 0; blk_params[ob] && pi < blk_params[ob]->size(); ++pi) {
                    if ((*blk_param_locals[ob])[pi] == static_cast<uint16_t>(a)) {
                        const ValId pv = (*blk_params[ob])[pi];
                        if (g.vals[pv].rep == RepKind::PyObj) {
                            g.vals[pv].type_id = ltid; g.vals[pv].flags |= val_flags::VF_EXACT_TYPE;
                            if (aux != 0u) g.vals[pv].aux_tag = aux;
                        }
                    }
                }
            }
        };
        const bool is_exact_list = (sv.val != INVALID_VAL && g.vals[sv.val].rep == RepKind::PyObj &&
                                    g.type_of(sv.val) == &PyList_Type && (g.vals[sv.val].flags & val_flags::VF_EXACT_TYPE) != 0u);
        const uint8_t sv_at = (is_exact_list && (g.vals[sv.val].aux_tag == 3u || g.vals[sv.val].aux_tag == 4u || g.vals[sv.val].aux_tag == 7u)) ? g.vals[sv.val].aux_tag : 0u;
        if (sv_at != 0u && !local_aux_conflict[static_cast<size_t>(a)]) {
            if (local_join_aux[static_cast<size_t>(a)] == 0u) {
                local_join_tp[static_cast<size_t>(a)] = &PyList_Type; local_join_aux[static_cast<size_t>(a)] = sv_at;
                tag_list_params(sv_at);
            } else if (local_join_aux[static_cast<size_t>(a)] != sv_at) {
                local_aux_conflict[static_cast<size_t>(a)] = 1u; local_join_aux[static_cast<size_t>(a)] = 0u; homog_f64_tainted = true;
            }
        } else if (local_join_aux[static_cast<size_t>(a)] == 3u || local_join_aux[static_cast<size_t>(a)] == 4u || local_join_aux[static_cast<size_t>(a)] == 7u) {
            local_aux_conflict[static_cast<size_t>(a)] = 1u; local_join_aux[static_cast<size_t>(a)] = 0u; homog_f64_tainted = true;
        } else if (is_exact_list) {
            local_join_tp[static_cast<size_t>(a)] = &PyList_Type;
            int a_defs = 0;
            for (const auto& di : bcs) if (bc_stores_local(di, a)) ++a_defs;
            if (a_defs == 1) tag_list_params(0u);
        }
    }

    void emit_direct_slot_store(BlockId blk, const StackSlot& obj, PyObject* anm, const StackSlot& val) noexcept {
        if (obj.val != INVALID_VAL && g.vals[obj.val].rep == RepKind::VirtualObj) {
            if (const uint16_t sid = g.vals[obj.val].extra_id; sid < g.virtual_schemas.size()) {
                auto& sc = g.virtual_schemas[sid];
                PyObject* descr = sc.cls ? _PyType_Lookup(sc.cls, anm) : nullptr;
                const bool custom_data_descr = (descr && Py_TYPE(descr)->tp_descr_set != nullptr && Py_TYPE(descr) != &PyMemberDescr_Type);
                int fidx = custom_data_descr ? -1 : find_virtual_field(sc, anm);
                if (!custom_data_descr && fidx < 0 && !sc.is_slotted && sc.num_fields < MAX_SROA_FIELDS) {
                    fidx = sc.num_fields++;
                    sc.field_names[fidx] = g.keep_py_ref(anm);
                    sc.field_reps[fidx] = (val.val != INVALID_VAL) ? g.vals[val.val].rep : RepKind::PyObj;
                }
                if (fidx >= 0) {
                    if (const RepKind vr = (val.val != INVALID_VAL) ? g.vals[val.val].rep : RepKind::PyObj; sc.field_reps[fidx] != vr) sc.field_reps[fidx] = RepKind::PyObj;
                    emit(blk, MidInst{.op = MidOp::StoreVirtualField, .a = obj.val, .b = convert_to_rep(blk, val.val, sc.field_reps[fidx]), .imm = fidx});
                    if (g.unit) ++g.unit->fast_ops;
                    return;
                }
            }
        }
        PyTypeObject* tp = (obj.val != INVALID_VAL) ? g.type_of(obj.val) : nullptr;
        if (tp && tp->tp_version_tag != 0u && (g.vals[obj.val].flags & val_flags::VF_EXACT_TYPE) != 0u) {
            if (const SpecAttrLayout lay = spec_resolve_attr_layout(tp, anm, g.unit); lay.found && lay.is_slot) {
                emit(blk, MidInst{.op = MidOp::StoreSlot, .sub_op = 1u, .a = ensure_pyobj(blk, obj.val), .b = ensure_pyobj(blk, val.val), .imm = lay.offset});
                if (g.unit) ++g.unit->fast_ops;
                return;
            }
        }
        emit(blk, MidInst{.op = MidOp::StoreAttrPic, .a = ensure_pyobj(blk, obj.val), .b = ensure_pyobj(blk, val.val), .imm = static_cast<int32_t>(add_attr_site(anm, tp))});
        if (g.unit) ++g.unit->fast_ops;
    }

    StackSlot emit_load_attr(BlockId blk, const StackSlot& obj, PyObject* anm, bool is_method) noexcept {
        if (obj.known_const) {
            if (PyModule_CheckExact(obj.known_const) && g.unit) {
                if (PyObject* md = PyModule_GetDict(obj.known_const); md && PyDict_CheckExact(md)) {
                    PyObject* attr = nullptr;
                    if (WatcherGraph::instance().watched_dict_lookup(md, anm, attr) && attr) {
                        g.unit->watched_dict_keys.push_back({md, g.keep_py_ref(anm), attr});
                        const ValId cv = emit_const_from_py(blk, attr);
                        PyObject* keep = g.keep_py_ref(attr); Py_DECREF(attr);
                        if (g.unit) ++g.unit->fast_ops;
                        return StackSlot::of(cv, keep);
                    }
                    Py_XDECREF(attr);
                }
            } else if (PyType_Check(obj.known_const) && Py_TYPE(obj.known_const) == &PyType_Type) {
                auto* ctp = reinterpret_cast<PyTypeObject*>(obj.known_const);
                if (WatcherGraph::instance().watch_before_read_type(ctp)) {
                    if (PyObject* attr = _PyType_Lookup(ctp, anm); attr && Py_TYPE(attr)->tp_descr_get == nullptr) {
                        const ValId cv = emit_const_from_py(blk, attr);
                        PyObject* keep = g.keep_py_ref(attr);
                        if (g.unit) ++g.unit->fast_ops;
                        return StackSlot::of(cv, keep);
                    }
                }
            }
        }
        if (!is_method && obj.val != INVALID_VAL && g.vals[obj.val].rep == RepKind::VirtualObj) {
            if (const uint16_t sid = g.vals[obj.val].extra_id; sid < g.virtual_schemas.size()) {
                const auto& sc = g.virtual_schemas[sid];
                if (const int k = find_virtual_field(sc, anm); k >= 0) {
                    const RepKind fr = sc.field_reps[k];
                    if (g.unit) ++g.unit->fast_ops;
                    return StackSlot::of(emit_v(blk, ValMeta{fr, (fr == RepKind::PyObj) ? OwnKind::BorrowedHeap : OwnKind::Unboxed},
                                                MidInst{.op = MidOp::LoadVirtualField, .a = obj.val, .imm = k}));
                }
            }
        }
        if (!is_method && obj.val != INVALID_VAL && obj.val == g.self_param_val) {
            const std::string_view anm_sv = rt::py_unicode_sv(anm);
            if (const auto* hs = hoisted_self_attrs.find(anm_sv)) { if (g.unit) ++g.unit->fast_ops; return *hs; }
            if (active_locals) { if (const auto* pl = promoted_self_locals.find(anm_sv)) { if (g.unit) ++g.unit->fast_ops; return (*active_locals)[pl->local_slot]; } }
        }
        PyTypeObject* tp = (obj.val != INVALID_VAL) ? g.type_of(obj.val) : nullptr;
        if (!is_method && obj.val != INVALID_VAL && tp && g.vals[obj.val].aux_tag == 5u &&
            (g.vals[obj.val].flags & val_flags::VF_EXACT_TYPE) != 0u) {
            if (const auto* pf = proven_cls_fields.find(ClsAttrKey{tp, rt::py_unicode_sv(anm)})) {
                if (g.unit) ++g.unit->fast_ops;
                return StackSlot::of(emit_v(blk, ValMeta{pf->rep, OwnKind::Unboxed},
                                            MidInst{.op = MidOp::LoadSlot, .sub_op = static_cast<uint8_t>(pf->rep == RepKind::Float64 ? 2u : 3u),
                                                    .a = obj.val, .imm = pf->offset}));
            }
        }
        if (is_method) { StackSlot ms{}; ms.val = ms.meth_self = obj.val; ms.meth_name = g.keep_py_ref(anm); return ms; }
        if (tp && tp->tp_version_tag != 0u && (g.vals[obj.val].flags & val_flags::VF_EXACT_TYPE) != 0u) {
            if (const ic::IcRecipe r = ic::build_getattr_recipe(tp, anm); r.valid()) {
                if (r.storage == ic::IcAttrStorage::FixedSlot) {
                    for (const ic::IcInst& ins : r.ic_recipe_ops()) {
                        if (ins.op == ic::IcOp::LoadFixedSlot) {
                            (void)WatcherGraph::instance().watch_before_read_type(tp);
                            if (g.unit) ++g.unit->fast_ops;
                            const ValId pv = ensure_pyobj(blk, obj.val);
                            const ValId raw_s = emit_v(blk, ValMeta{RepKind::PyObj, OwnKind::BorrowedHeap, val_flags::VF_NON_NULL},
                                                       MidInst{.op = MidOp::LoadSlot, .sub_op = 1u, .a = pv,
                                                               .b = static_cast<ValId>(intern_name(anm) + 1u), .imm = ins.offset});
                            if (!emitted_se_yet && inline_depth == 0 && sample_args) {
                                for (uint16_t pi = 0; pi < g.num_params && pi < static_cast<uint16_t>(nargs); ++pi) {
                                    if (pi < g.param_vals.size() && g.param_vals[pi] == pv && sample_args[pi] && Py_TYPE(sample_args[pi]) == tp) {
                                        PyObject* sv = *reinterpret_cast<PyObject* const*>(reinterpret_cast<const char*>(sample_args[pi]) + ins.offset);
                                        if (sv && PyFloat_CheckExact(sv))
                                            return StackSlot::of(emit_v(blk, ValMeta{RepKind::Float64, OwnKind::Unboxed}, MidInst{.op = MidOp::UnboxF64, .a = raw_s}));
                                        if (sv && PyLong_CheckExact(sv) && !PyBool_Check(sv))
                                            return StackSlot::of(emit_v(blk, ValMeta{RepKind::Int64, OwnKind::Unboxed}, MidInst{.op = MidOp::UnboxI64, .a = raw_s}));
                                    }
                                }
                            }
                            return StackSlot::of(raw_s);
                        }
                    }
                }
            }
        }
        if (g.unit) ++g.unit->fast_ops;
        return StackSlot::of(emit_v(blk, mk_obj(), MidInst{.op = MidOp::LoadAttrPic, .a = ensure_pyobj(blk, obj.val), .imm = static_cast<int32_t>(add_attr_site(anm, tp))}));
    }

    void emit_store_attr(BlockId& blk, const StackSlot& obj, PyObject* anm, const StackSlot& val) noexcept {
        PyTypeObject* tp = (obj.val != INVALID_VAL) ? g.type_of(obj.val) : nullptr;
        if (tp && g.unit && (g.vals[obj.val].flags & val_flags::VF_EXACT_TYPE) != 0u) {
            if (const SetterDesugarInfo sdi = spec_detect_setter_desugar(tp, anm, inline_depth, *g.unit); sdi.ok && sdi.setter_fn) {
                StackSlot ignored{};
                if (sdi.is_property_fset) { StackSlot sa[2] = {obj, val}; if (try_inline_py_func(blk, sdi.setter_fn, sa, ignored)) return; }
                else { StackSlot sa[3] = {obj, StackSlot::of(emit_const_py(blk, anm), anm), val}; if (try_inline_py_func(blk, sdi.setter_fn, sa, ignored)) return; }
            }
        }
        if (active_locals && obj.val != INVALID_VAL && obj.val == g.self_param_val) {
            if (const auto* pl = promoted_self_locals.find(rt::py_unicode_sv(anm))) {
                if (val.val == INVALID_VAL || g.vals[val.val].rep != pl->rep) { homog_f64_tainted = true; return; }
                const ValId sv = val.val;
                (*active_locals)[pl->local_slot] = StackSlot::of(sv);
                if (!g.has_loop) emit(blk, MidInst{.op = MidOp::StoreSlot, .sub_op = static_cast<uint8_t>(pl->rep == RepKind::Float64 ? 2u : 3u), .a = g.self_param_val, .b = sv, .imm = pl->offset});
                if (g.unit) ++g.unit->fast_ops;
                return;
            }
        }
        if (obj.val != INVALID_VAL && g.vals[obj.val].rep == RepKind::VirtualObj && tp && tp->tp_setattro == PyObject_GenericSetAttr) { emit_direct_slot_store(blk, obj, anm, val); return; }
        if (obj.val != INVALID_VAL && tp && g.vals[obj.val].aux_tag == 5u &&
            (g.vals[obj.val].flags & val_flags::VF_EXACT_TYPE) != 0u) {
            if (const auto* pf = proven_cls_fields.find(ClsAttrKey{tp, rt::py_unicode_sv(anm)}); pf && pf->can_store) {
                if (val.val == INVALID_VAL || g.vals[val.val].rep != pf->rep) { homog_f64_tainted = true; return; }
                emit(blk, MidInst{.op = MidOp::StoreSlot, .sub_op = static_cast<uint8_t>(pf->rep == RepKind::Float64 ? 2u : 3u),
                                  .a = obj.val, .b = val.val, .imm = pf->offset});
                if (g.unit) ++g.unit->fast_ops;
                return;
            }
        }
        if (tp && tp->tp_version_tag != 0u && (g.vals[obj.val].flags & val_flags::VF_EXACT_TYPE) != 0u) {
            if (const ic::IcRecipe r = ic::build_setattr_recipe(tp, anm); r.valid() && r.can_store && r.storage == ic::IcAttrStorage::FixedSlot) {
                for (const ic::IcInst& ins : r.ic_recipe_ops()) {
                    if (ins.op == ic::IcOp::StoreFixedSlot) {
                        (void)WatcherGraph::instance().watch_before_read_type(tp);
                        emit(blk, MidInst{.op = MidOp::StoreSlot, .sub_op = 1u, .a = ensure_pyobj(blk, obj.val), .b = ensure_pyobj(blk, val.val), .imm = ins.offset});
                        if (g.unit) ++g.unit->fast_ops;
                        return;
                    }
                }
            }
        }
        const uint8_t sub = (val.val != INVALID_VAL && g.vals[val.val].rep == RepKind::Int64) ? 1u
                          : (val.val != INVALID_VAL && g.vals[val.val].rep == RepKind::Float64) ? 2u : 0u;
        emit(blk, MidInst{.op = MidOp::StoreAttrPic, .sub_op = sub, .a = ensure_pyobj(blk, obj.val),
                          .b = (sub != 0u) ? val.val : ensure_pyobj(blk, val.val), .imm = static_cast<int32_t>(add_attr_site(anm, tp))});
        if (g.unit) ++g.unit->fast_ops;
    }

    bool emit_call(BlockId& blk, const StackSlot& fn_v, const StackSlot& self_v,
                   std::span<const StackSlot> args, PyObject* kwnames, StackSlot& out_res) noexcept {
        if (fn_v.meth_name != nullptr) {
            const ValId recv = fn_v.meth_self;
            const std::string_view msv = rt::py_unicode_sv(fn_v.meth_name);
            if (!kwnames && msv == "get" && args.size() == 2 &&
                recv != INVALID_VAL && recv < val_const_py.size() && val_const_py[recv] &&
                args[0].val != INVALID_VAL && args[1].val != INVALID_VAL &&
                (g.vals[args[0].val].rep == RepKind::Int64 || g.vals[args[0].val].rep == RepKind::Bool) &&
                g.vals[args[1].val].rep == RepKind::Int64) {
                bool all_small = false;
                if (classify_small_int_dict(val_const_py[recv], all_small) && g.unit &&
                    WatcherGraph::instance().watch_before_read_dict(val_const_py[recv])) {
                    ValId wargs[2] = {ensure_i64(blk, args[0].val), ensure_i64(blk, args[1].val)};
                    out_res = emit_watched_int_dict_call(blk, val_const_py[recv], wargs, 1u, all_small);
                    return true;
                }
            }
            if (!kwnames && recv != INVALID_VAL && g.vals[recv].rep == RepKind::LocalDict) {
                const auto ldk = static_cast<LocalDictKind>(g.vals[recv].aux_tag);
                if (msv == "items" && args.empty()) {
                    StackSlot it{}; it.iter_tag = IterTag::LocalDictItems; it.iter_aux0 = recv; out_res = it; return true;
                }
                if ((msv == "get" || (msv == "pop" && (ldk == LocalDictKind::PairI64ToI64 || ldk == LocalDictKind::I64ToI64))) &&
                    (args.size() == 1 || args.size() == 2)) {
                    const bool int_res = (ldk == LocalDictKind::PairI64ToI64 || ldk == LocalDictKind::I64ToI64);
                    const bool def_ok = !int_res || args.size() != 2 ||
                                        (args[1].val != INVALID_VAL && (g.vals[args[1].val].rep == RepKind::Int64 || g.vals[args[1].val].rep == RepKind::PyObj));
                    ValId kargs[3]{};
                    if (def_ok && !(int_res && msv == "get" && args.size() == 1)) {
                        if (const uint16_t nk = pack_ldict_key(blk, ldk, args[0].val, kargs); nk > 0u) {
                            const ValId def_raw = (args.size() == 2) ? args[1].val : (msv == "pop" ? emit_const_i64(blk, 0) : emit_const_py(blk, Py_None));
                            kargs[nk] = int_res ? ensure_i64(blk, def_raw) : ensure_pyobj(blk, def_raw);
                            const ValId d = emit_v(blk, int_res ? ValMeta{RepKind::Int64, OwnKind::Unboxed} : mk_obj(),
                                                   MidInst{.op = (msv == "get") ? MidOp::LocalDictGet : MidOp::LocalDictPop,
                                                           .sub_op = static_cast<uint8_t>(ldk), .a = recv,
                                                           .b = g.push_op_args({kargs, static_cast<size_t>(nk + 1u)}),
                                                           .c = static_cast<ValId>(nk + 1u), .imm = (msv == "pop" && args.size() == 2) ? 1 : 0});
                            if (g.unit) ++g.unit->fast_ops;
                            out_res = StackSlot::of(d);
                            return true;
                        }
                    }
                }
                ldict_tainted = true;
            }
            if (recv != INVALID_VAL && g.type_of(recv) == &PyList_Type &&
                (g.vals[recv].flags & val_flags::VF_EXACT_TYPE) != 0u && msv == "sort") {
                const Py_ssize_t nkw = (kwnames && PyTuple_Check(kwnames)) ? PyTuple_GET_SIZE(kwnames) : 0;
                if (args.size() == static_cast<size_t>(nkw) && nkw <= 2) {
                    ValId key_v = INVALID_VAL, rev_v = INVALID_VAL;
                    bool kw_ok = (!kwnames || PyTuple_Check(kwnames));
                    for (Py_ssize_t ki = 0; ki < nkw && kw_ok; ++ki) {
                        const std::string_view ksv = rt::py_unicode_sv(PyTuple_GET_ITEM(kwnames, ki));
                        if (ksv == "key" && key_v == INVALID_VAL) key_v = ensure_pyobj(blk, args[static_cast<size_t>(ki)].val);
                        else if (ksv == "reverse" && rev_v == INVALID_VAL) rev_v = ensure_pyobj(blk, args[static_cast<size_t>(ki)].val);
                        else kw_ok = false;
                    }
                    if (kw_ok) {
                        if (key_v == INVALID_VAL) key_v = emit_const_py(blk, Py_None);
                        if (rev_v == INVALID_VAL) rev_v = emit_const_py(blk, Py_False);
                        emit(blk, MidInst{.op = MidOp::PyListSort, .a = ensure_pyobj(blk, recv), .b = key_v, .c = rev_v});
                        if (g.unit) {
                            ++g.unit->fast_ops;
                            record_intrinsic(g.unit, g.line_for_pc(cur_pc), "list_sort", "v16_rt_list_sort");
                        }
                        out_res = StackSlot::of(emit_const_py(blk, Py_None), Py_None);
                        return true;
                    }
                }
            }
            if (!kwnames && recv != INVALID_VAL) {
                PyTypeObject* rtp = g.type_of(recv);
                if ((rtp == &PyList_Type || rtp == &PyByteArray_Type) && msv == "append" && args.size() == 1) {
                    const bool is_ba = (rtp == &PyByteArray_Type);
                    const ValId av = args[0].val;
                    const bool arg_i64 = (av != INVALID_VAL && (g.vals[av].rep == RepKind::Int64 || g.vals[av].rep == RepKind::Bool));
                    emit(blk, MidInst{.op = is_ba ? MidOp::PyBytearrayAppend : MidOp::PyListAppend,
                                      .sub_op = static_cast<uint8_t>((is_ba && !arg_i64) ? 1u : 0u),
                                      .a = ensure_pyobj(blk, recv),
                                      .b = is_ba ? (arg_i64 ? ensure_i64(blk, av) : (av != INVALID_VAL && g.vals[av].rep == RepKind::TaggedVal ? av : ensure_pyobj(blk, av)))
                                                 : ensure_pyobj(blk, av)});
                    if (g.unit) ++g.unit->fast_ops;
                    out_res = StackSlot::of(emit_const_py(blk, Py_None), Py_None); return true;
                }
                if (rtp == &PyList_Type && msv == "pop" && args.size() <= 1) {
                    const ValId d = emit_v(blk, mk_obj(), MidInst{.op = MidOp::PyListPop, .a = ensure_pyobj(blk, recv),
                                                                  .b = args.empty() ? INVALID_VAL : ensure_i64(blk, args[0].val), .imm = args.empty() ? 0 : 1});
                    if (g.unit) ++g.unit->fast_ops;
                    out_res = StackSlot::of(d); return true;
                }
                if (rtp && (rtp->tp_flags & Py_TPFLAGS_HEAPTYPE) &&
                    (g.vals[recv].flags & val_flags::VF_EXACT_TYPE) != 0u &&
                    (rtp->tp_getattro == PyObject_GenericGetAttr || swar::has_swar_getattro(rtp)) &&
                    WatcherGraph::instance().watch_before_read_type(rtp)) {
                    if (PyObject* descr = _PyType_Lookup(rtp, fn_v.meth_name); descr && PyFunction_Check(descr)) {
                        auto* mfn = reinterpret_cast<PyFunctionObject*>(descr);
                        auto* mco = reinterpret_cast<PyCodeObject*>(mfn->func_code);
                        if (mfn != fn && mco && PyCode_Check(mco) && spec_can_inline_callee(mfn, mco, inline_depth + 1) &&
                            mco->co_nlocalsplus <= 32 && static_cast<int>(args.size() + 1u) <= mco->co_argcount) {
                            const bool is_virt_recv = (g.vals[recv].rep == RepKind::VirtualObj);
                            const bool has_dict = !is_virt_recv && ((rtp->tp_flags & Py_TPFLAGS_MANAGED_DICT) != 0u || rtp->tp_dictoffset != 0);
                            if (is_virt_recv || !has_dict) {
                                ArenaVec<StackSlot> margs(arena);
                                if (margs.reserve(args.size() + 1u) && margs.push_back(StackSlot::of(recv))) {
                                    for (const auto& a_s : args) (void)margs.push_back(a_s);
                                    if (try_inline_py_func(blk, mfn, margs.span(), out_res)) return true;
                                }
                            }
                        }
                    }
                }
            }
            ArenaVec<ValId> vargs(arena);
            if (!pack_pyobj_args(blk, args, vargs, recv)) return false;
            PyTypeObject* seed_tp = (recv != INVALID_VAL) ? g.type_of(recv) : nullptr;
            PyFunctionObject* seed_fn = nullptr; uint32_t seed_ver = 0u;
            if (seed_tp && seed_tp->tp_version_tag != 0u &&
                (seed_tp->tp_getattro == PyObject_GenericGetAttr || swar::has_swar_getattro(seed_tp))) {
                if (PyObject* dsc = _PyType_Lookup(seed_tp, fn_v.meth_name); dsc && PyFunction_Check(dsc)) {
                    seed_fn = reinterpret_cast<PyFunctionObject*>(dsc); seed_ver = seed_tp->tp_version_tag;
                }
            }
            const ValId d = emit_v(blk, mk_obj(), MidInst{.op = MidOp::CallMethodPic, .a = g.push_op_args(vargs.span()),
                                                          .b = static_cast<ValId>(vargs.size()),
                                                          .imm = static_cast<int32_t>(add_meth_site(fn_v.meth_name, seed_tp, seed_fn, seed_ver, kwnames))});
            if (seed_fn == fn) g.has_self_rec = 1u;
            g.has_external_call = 1u;
            if (g.unit) { if (!kwnames) ++g.unit->fast_ops; else ++g.unit->generic_fallback_ops; }
            out_res = StackSlot::of(d);
            return true;
        }

        PyObject* cfn = self_v.is_null ? fn_v.known_const : nullptr;
        if (!kwnames && cfn) {
            if (cfn == reinterpret_cast<PyObject*>(fn) && static_cast<Py_ssize_t>(args.size()) == nargs) {
                g.has_self_rec = 1u;
                ArenaVec<ValId> vargs(arena);
                if (!pack_pyobj_args(blk, args, vargs)) return false;
                const ValId d = emit_v(blk, mk_obj(), MidInst{.op = MidOp::CallSelfDirect, .a = g.push_op_args(vargs.span()), .b = static_cast<ValId>(vargs.size())});
                bool all_i64 = (nargs > 0 && nargs <= 4 && g.unit != nullptr), all_f64 = all_i64, ret_agg = false;
                for (Py_ssize_t pi = 0; g.unit && pi < nargs; ++pi) {
                    if (g.unit->param_types[static_cast<size_t>(pi)] != ValType::Int64) all_i64 = false;
                    if (g.unit->param_types[static_cast<size_t>(pi)] != ValType::Float64) all_f64 = false;
                }
                for (const auto& ri : bcs) if (ri.base_op == BUILD_TUPLE || ri.base_op == BUILD_LIST || ri.base_op == BUILD_MAP) { ret_agg = true; break; }
                if (g.unit) { if (all_i64 || all_f64) ++g.unit->fast_ops; else ++g.unit->generic_fallback_ops; }
                if (!ret_agg && all_i64 && !g.has_external_call && co->co_nfreevars == 0)
                    out_res = StackSlot::of(emit_v(blk, ValMeta{RepKind::Int64, OwnKind::Unboxed}, MidInst{.op = MidOp::UnboxI64, .a = d}));
                else if (all_f64 && !g.has_external_call && co->co_nfreevars == 0)
                    out_res = StackSlot::of(emit_v(blk, ValMeta{RepKind::Float64, OwnKind::Unboxed}, MidInst{.op = MidOp::UnboxF64, .a = d}));
                else out_res = StackSlot::of(d);
                return true;
            }
            if (PyCFunction_Check(cfn)) {
                auto* cfo = reinterpret_cast<PyCFunctionObject*>(cfn);
                const char* cname = (cfo->m_ml && cfo->m_ml->ml_name) ? cfo->m_ml->ml_name : nullptr;
                const bool is_bi = cfo->m_module && PyUnicode_Check(cfo->m_module) &&
                                   PyUnicode_CompareWithASCIIString(cfo->m_module, "builtins") == 0;
                if (is_bi && cname) {
                    if (args.size() == 1 && std::strcmp(cname, "len") == 0) {
                        const ValId xv = args[0].val;
                        if (xv != INVALID_VAL && g.vals[xv].rep == RepKind::VirtualTuple) {
                            if (g.unit) ++g.unit->fast_ops;
                            out_res = StackSlot::of(emit_const_i64(blk, static_cast<int64_t>(g.vals[xv].aux_tag))); return true;
                        }
                        const ValId spv = resolve_span_val(xv);
                        MidInst mi{.op = MidOp::PyLen, .a = ensure_pyobj(blk, xv)};
                        if (xv != INVALID_VAL && g.vals[xv].rep == RepKind::LocalDict) mi = MidInst{.op = MidOp::LocalDictLen, .a = xv};
                        else if (spv != INVALID_VAL) mi = MidInst{.op = MidOp::SeqLenFast, .a = spv};
                        else if (xv != INVALID_VAL && g.vals[xv].rep == RepKind::PyObj &&
                                 (g.type_of(xv) == &PyList_Type || g.type_of(xv) == &PyTuple_Type ||
                                  g.type_of(xv) == &PyBytes_Type || g.type_of(xv) == &PyByteArray_Type)) mi = MidInst{.op = MidOp::SeqLenFast, .a = xv};
                        if (g.unit) ++g.unit->fast_ops;
                        out_res = StackSlot::of(emit_v(blk, ValMeta{RepKind::Int64, OwnKind::Unboxed}, mi)); return true;
                    }
                    if (args.size() == 2 && std::strcmp(cname, "isinstance") == 0) {
                        if (g.unit) ++g.unit->fast_ops;
                        out_res = StackSlot::of(emit_v(blk, ValMeta{RepKind::Bool, OwnKind::Unboxed},
                                                       MidInst{.op = MidOp::PyIsInstance, .a = ensure_pyobj(blk, args[0].val), .b = ensure_pyobj(blk, args[1].val)}));
                        return true;
                    }
                    if (args.size() == 1 && std::strcmp(cname, "abs") == 0 && args[0].val != INVALID_VAL) {
                        const RepKind r = g.vals[args[0].val].rep;
                        if (r == RepKind::Float64) { if (g.unit) ++g.unit->fast_ops; out_res = StackSlot::of(emit_v(blk, ValMeta{RepKind::Float64, OwnKind::Unboxed}, MidInst{.op = MidOp::AbsF64, .a = args[0].val})); return true; }
                        if (r == RepKind::Int64 || r == RepKind::Bool) { if (g.unit) ++g.unit->fast_ops; out_res = StackSlot::of(emit_v(blk, ValMeta{RepKind::Int64, OwnKind::Unboxed}, MidInst{.op = MidOp::AbsI64Ovf, .a = ensure_i64(blk, args[0].val)})); return true; }
                    }
                    if (args.size() == 2 && (std::strcmp(cname, "min") == 0 || std::strcmp(cname, "max") == 0) && args[0].val != INVALID_VAL && args[1].val != INVALID_VAL) {
                        const bool is_min = (cname[1] == 'i');
                        const RepKind r0 = g.vals[args[0].val].rep;
                        if (r0 == g.vals[args[1].val].rep && (r0 == RepKind::Bool || r0 == RepKind::Int64 || r0 == RepKind::Float64)) {
                            if (g.unit) ++g.unit->fast_ops;
                            const MidOp mop = (r0 == RepKind::Float64) ? (is_min ? MidOp::MinF64 : MidOp::MaxF64) : (is_min ? MidOp::MinI64 : MidOp::MaxI64);
                            out_res = StackSlot::of(emit_v(blk, ValMeta{r0, OwnKind::Unboxed}, MidInst{.op = mop, .a = args[0].val, .b = args[1].val}));
                            return true;
                        }
                    }
                }
                int marity = 0;
                const LibmId lid = identify_libm_func(cfn, marity);
                if (lid != LibmId::None && static_cast<int>(args.size()) == marity) {
                    if (g.unit) ++g.unit->fast_ops;
                    out_res = StackSlot::of(emit_v(blk, ValMeta{RepKind::Float64, OwnKind::Unboxed},
                                                   MidInst{.op = (marity == 1) ? (lid == LibmId::Sqrt ? MidOp::SqrtF64 : MidOp::CallLibm1) : MidOp::CallLibm2,
                                                           .sub_op = static_cast<uint8_t>(lid), .a = ensure_f64(blk, args[0].val, 1u),
                                                           .b = (marity == 2) ? ensure_f64(blk, args[1].val, 1u) : INVALID_VAL}));
                    return true;
                }
                ArenaVec<ValId> vargs(arena);
                if (!pack_pyobj_args(blk, args, vargs)) return false;
                const ValId d = emit_v(blk, mk_obj(), MidInst{.op = MidOp::CallNativeC, .a = g.push_op_args(vargs.span()),
                                                              .b = static_cast<ValId>(vargs.size()), .imm = g.add_const_py(g.keep_py_ref(cfn))});
                g.has_external_call = 1u;
                if (g.unit) {
                    if (is_bi) ++g.unit->generic_fallback_ops;
                    else { ++g.unit->fast_ops; record_intrinsic(g.unit, g.line_for_pc(cur_pc), "c_extension_direct", cname ? cname : "cfunc"); }
                }
                out_res = StackSlot::of(d); return true;
            }
            if (args.size() == 1 && args[0].val != INVALID_VAL) {
                const RepKind r = g.vals[args[0].val].rep;
                if (cfn == reinterpret_cast<PyObject*>(&PyFloat_Type) && (r == RepKind::Float64 || r == RepKind::Int64 || r == RepKind::Bool)) {
                    if (g.unit) ++g.unit->fast_ops; out_res = StackSlot::of(ensure_f64(blk, args[0].val)); return true;
                }
                if (cfn == reinterpret_cast<PyObject*>(&PyLong_Type)) {
                    if (r == RepKind::Int64 || r == RepKind::Bool) { if (g.unit) ++g.unit->fast_ops; out_res = StackSlot::of(ensure_i64(blk, args[0].val)); return true; }
                    if (r == RepKind::Float64) { if (g.unit) ++g.unit->fast_ops; out_res = StackSlot::of(emit_v(blk, mk_obj(OwnKind::Owned, &PyLong_Type), MidInst{.op = MidOp::CvtF64ToPyInt, .a = args[0].val})); return true; }
                }
                if (cfn == reinterpret_cast<PyObject*>(&PyBool_Type)) { if (g.unit) ++g.unit->fast_ops; out_res = StackSlot::of(ensure_bool(blk, args[0].val)); return true; }
            }
            if (PyType_Check(cfn)) {
                auto* ctp = reinterpret_cast<PyTypeObject*>(cfn);
                VirtualSchema sc{};
                if (spec_inspect_virtual_schema(ctp, sc, g.unit)) {
                    static std::atomic<PyObject*> s_init{nullptr};
                    PyObject* ik = s_init.load(std::memory_order_acquire);
                    if (!ik) ik = rt::publish_py_once(s_init, PyUnicode_InternFromString("__init__"));
                    if (PyObject* io = ik ? _PyType_Lookup(ctp, ik) : nullptr; io && PyFunction_Check(io)) {
                        auto* ifn = reinterpret_cast<PyFunctionObject*>(io);
                        auto* ico = reinterpret_cast<PyCodeObject*>(ifn->func_code);
                        if (spec_can_inline_callee(ifn, ico, inline_depth + 1) && static_cast<int>(args.size()) + 1 == ico->co_argcount) {
                            const size_t saved_init_insts = blk_insts[blk]->size();
                            const uint16_t sid = static_cast<uint16_t>(g.virtual_schemas.size());
                            if (g.virtual_schemas.push_back(sc)) {
                                g.keep_py_ref(cfn);
                                const ValId vobj = emit_v(blk, ValMeta{RepKind::VirtualObj, OwnKind::Unboxed, val_flags::VF_NON_NULL | val_flags::VF_EXACT_TYPE, 0u, g.intern_type(ctp), sid},
                                                          MidInst{.op = MidOp::AllocVirtualObj, .imm = static_cast<int32_t>(sid)});
                                ArenaVec<StackSlot> iargs(arena);
                                if (iargs.reserve(args.size() + 1u) && iargs.push_back(StackSlot::of(vobj))) {
                                    for (const auto& a_s : args) (void)iargs.push_back(a_s);
                                    StackSlot ignored{};
                                    if (try_inline_py_func(blk, ifn, iargs.span(), ignored, false) && ignored.known_const == Py_None) {
                                        if (g.unit) ++g.unit->fast_ops;
                                        out_res = StackSlot::of(vobj); return true;
                                    }
                                }
                                while (blk_insts[blk]->size() > saved_init_insts) blk_insts[blk]->pop_back();
                            }
                        }
                    }
                }
            }
            if (PyFunction_Check(cfn) && try_inline_py_func(blk, reinterpret_cast<PyFunctionObject*>(cfn), args, out_res)) return true;
        }

        ArenaVec<ValId> vargs(arena);
        if (!pack_pyobj_args(blk, args, vargs, (!self_v.is_null && self_v.val != INVALID_VAL) ? self_v.val : INVALID_VAL)) return false;
        PyTypeObject* ret_tp = (cfn == reinterpret_cast<PyObject*>(&PyByteArray_Type)) ? &PyByteArray_Type
                             : (cfn == reinterpret_cast<PyObject*>(&PyList_Type)) ? &PyList_Type : nullptr;
        const ValId d = emit_v(blk, mk_obj(OwnKind::Owned, ret_tp),
                               MidInst{.op = MidOp::CallVectorcall, .a = ensure_pyobj(blk, fn_v.val), .b = g.push_op_args(vargs.span()),
                                       .c = static_cast<ValId>(vargs.size()), .imm = kwnames ? g.add_const_py(g.keep_py_ref(kwnames)) : -1});
        g.has_external_call = 1u;
        if (any_homog_f64_list) homog_f64_tainted = true;
        if (g.unit && !(cfn && PyExceptionClass_Check(cfn))) ++g.unit->generic_fallback_ops;
        out_res = StackSlot::of(d);
        return true;
    }

    bool lower_all_blocks(const ArenaVec<StackSlot>& entry_locals) noexcept {
        for (BlockId bid = 1u; bid < binfo.size(); ++bid) {
            auto& bi = binfo[bid];
            if (!bi.is_join) continue;
            for (uint16_t s = 0; s < g.num_locals; ++s) {
                if (!bi.live_in.test(s) || (s < g.num_params && !any_local_def.test(s)) || (bid >= 2u && b1_dom.test(s))) continue;
                ValMeta pm{};
                pm.rep = local_join_rep[s];
                if (pm.rep == RepKind::PyObj) {
                    pm = mk_obj(OwnKind::Owned, local_join_tp[s], local_must_nullable[s] ? val_flags::VF_NULLABLE : val_flags::VF_NON_NULL, local_join_aux[s]);
                } else {
                    pm.own = OwnKind::Unboxed;
                    if (pm.rep == RepKind::LocalDict) pm.aux_tag = local_is_ldict[s];
                }
                const ValId pv = alloc_val(pm);
                if (!blk_params[bid]->push_back(pv) || !blk_param_locals[bid]->push_back(s)) return false;
            }
        }

        auto wire_edge = [&](BlockId src_blk, BlockId dst_blk, uint32_t succ_idx,
                             const ArenaVec<StackSlot>& locals, const ArenaVec<StackSlot>& stk) noexcept -> bool {
            if (dst_blk == INVALID_BLOCK || dst_blk >= binfo.size()) return true;
            auto* evec = (succ_idx == 0u) ? blk_edge0[src_blk] : blk_edge1[src_blk];
            evec->clear();
            if (!binfo[dst_blk].is_join) {
                if (!in_state[dst_blk].visited) { in_state[dst_blk] = {true, clone_slots(locals), clone_slots(stk)}; }
                return !failed;
            }
            if (!in_state[dst_blk].visited) {
                auto* jl = arena_new<ArenaVec<StackSlot>>(arena, arena);
                auto* js = arena_new<ArenaVec<StackSlot>>(arena, arena);
                if (!jl || !js || !jl->resize(g.num_locals) || !js->resize(stk.size())) return false;
                for (uint16_t s = 0; s < g.num_locals; ++s) {
                    (*jl)[s] = (s < g.num_params && !any_local_def.test(s)) ? entry_locals[s]
                             : (dst_blk >= 2u && b1_dom.test(s)) ? b1_dom_slots[s] : StackSlot::unbound_slot();
                }
                for (size_t pi = 0; pi < blk_params[dst_blk]->size(); ++pi) {
                    const uint16_t slot = (*blk_param_locals[dst_blk])[pi]; const ValId pv = (*blk_params[dst_blk])[pi];
                    (*jl)[slot] = StackSlot::of(pv);
                    if (slot < local_bound_meth.size() && local_bound_meth[slot] != nullptr) {
                        (*jl)[slot].meth_self = pv;
                        (*jl)[slot].meth_name = local_bound_meth[slot];
                    }
                    if (slot < locals.size() && locals[slot].val != INVALID_VAL && g.vals[locals[slot].val].rep == RepKind::LocalDict) {
                        g.vals[pv].rep = RepKind::LocalDict; g.vals[pv].aux_tag = g.vals[locals[slot].val].aux_tag;
                    }
                }
                for (size_t si = 0; si < stk.size(); ++si) {
                    StackSlot ss = stk[si];
                    if ((!ss.is_null && !ss.is_pad && ss.iter_tag == IterTag::None && ss.val != INVALID_VAL) ||
                        ss.iter_tag == IterTag::Range || ss.iter_tag == IterTag::List || ss.iter_tag == IterTag::Tuple) {
                        ValMeta sm = (ss.iter_tag == IterTag::None) ? g.vals[ss.val] : ValMeta{RepKind::Int64, OwnKind::Unboxed};
                        if (sm.rep == RepKind::PyObj) sm.own = OwnKind::Owned;
                        const ValId spv = alloc_val(sm);
                        if (!blk_params[dst_blk]->push_back(spv) || !blk_param_locals[dst_blk]->push_back(static_cast<uint16_t>(0x8000u | si))) return false;
                        ss.val = spv;
                    }
                    (*js)[si] = ss;
                }
                in_state[dst_blk] = {true, jl, js};
            }
            for (size_t pi = 0; pi < blk_params[dst_blk]->size(); ++pi) {
                const uint16_t tag = (*blk_param_locals[dst_blk])[pi];
                const RepKind want = g.vals[(*blk_params[dst_blk])[pi]].rep;
                ValId src_v = INVALID_VAL;
                if ((tag & 0x8000u) == 0u) { if (tag < locals.size() && !locals[tag].is_unbound) src_v = locals[tag].val; }
                else if (const size_t si = tag & 0x7FFFu; si < stk.size()) src_v = stk[si].val;
                if (!evec->push_back(convert_to_rep(src_blk, src_v, want))) return false;
            }
            return !failed;
        };

        ArenaVec<StackSlot> empty_stk(arena);
        if (!wire_edge(0u, 1u, 0u, entry_locals, empty_stk)) return false;
        emit(0u, MidInst{.op = MidOp::Jump, .imm = 1});

        const size_t orig_bcount = binfo.size();
        for (BlockId start_bid = 1u; start_bid < orig_bcount; ++start_bid) {
            if (failed) return false;
            BlockId bid = start_bid; cur_blk = bid;
            const BlockBuildInfo bi = binfo[bid];
            if (!in_state[bid].visited) continue;

            ArenaVec<StackSlot> locals(arena), stk(arena);
            if (!locals.resize(in_state[bid].locals->size()) || !stk.resize(in_state[bid].stack->size())) return false;
            for (size_t i = 0; i < locals.size(); ++i) locals[i] = (*in_state[bid].locals)[i];
            for (size_t i = 0; i < stk.size(); ++i) stk[i] = (*in_state[bid].stack)[i];
            active_locals = &locals;

            auto emit_blk_jump = [&](BlockId jt) noexcept {
                if (!wire_edge(bid, jt, 0u, locals, stk)) { failed = true; return; }
                emit(bid, MidInst{.op = MidOp::Jump, .imm = static_cast<int32_t>(jt)});
            };
            bool terminated = false;
            for (uint32_t k = bi.bc_begin; k < bi.bc_end && !terminated && !failed; ++k) {
                const auto& ins = bcs[k]; cur_pc = static_cast<uint16_t>(ins.pc);
                const uint8_t b = ins.base_op; const int a = ins.arg;
                auto pop1 = [&]() noexcept -> StackSlot { if (stk.empty()) { failed = true; return {}; } auto s = stk.back(); stk.pop_back(); return s; };
                auto push1 = [&](const StackSlot& s) noexcept { if (!stk.push_back(s)) failed = true; };

                if (b == LOAD_ATTR && !(a & 1) && k + 1u < bi.bc_end && bcs[k + 1u].base_op == STORE_FAST &&
                    bcs[k + 1u].arg >= 0 && bcs[k + 1u].arg < static_cast<int>(local_bound_meth.size()) &&
                    local_bound_meth[static_cast<size_t>(bcs[k + 1u].arg)] != nullptr) {
                    const StackSlot obj = pop1();
                    StackSlot ms{}; ms.val = ms.meth_self = obj.val;
                    ms.meth_name = local_bound_meth[static_cast<size_t>(bcs[k + 1u].arg)];
                    push1(ms);
                    continue;
                }
                bool sh_ok = true;
                if (lower_shared_op(bid, ins, co, locals, stk, sh_ok)) { if (!sh_ok) failed = true; continue; }
                switch (b) {
                    case END_FOR: (void)pop1(); break;
                    case POP_ITER: (void)pop1(); (void)pop1(); break;
                    case LOAD_FAST_AND_CLEAR:
                        if (a < 0 || a >= g.num_locals) { failed = true; break; }
                        {
                            StackSlot prev = locals[static_cast<size_t>(a)];
                            const bool nl = (local_must_nullable[static_cast<size_t>(a)] != 0u);
                            if (prev.is_unbound || prev.val == INVALID_VAL) {
                                prev = nl ? StackSlot::of(emit_const_py(bid, nullptr)) : StackSlot::null_slot();
                                if (!nl) prev.is_unbound = true;
                            }
                            push1(prev);
                            locals[static_cast<size_t>(a)] = nl ? StackSlot::of(emit_const_py(bid, nullptr)) : StackSlot{};
                            locals[static_cast<size_t>(a)].is_unbound = true;
                        }
                        break;
                    case STORE_FAST: {
                        if (a < 0 || a >= g.num_locals) { failed = true; break; }
                        store_root_local(locals, a, pop1());
                        break;
                    }
                    case DELETE_FAST:
                        if (a < 0 || a >= g.num_locals) failed = true;
                        else { locals[static_cast<size_t>(a)] = StackSlot::of(emit_const_py(bid, nullptr)); locals[static_cast<size_t>(a)].is_unbound = true; }
                        break;
                    case LOAD_GLOBAL: {
                        PyObject* nm = PyTuple_GET_ITEM(co->co_names, a >> 1);
                        PyObject* hit = nullptr;
                        if (!mutated_globals.contains(nm) && lookup_fn_global_or_builtin(fn, nm, g, true, hit) && hit) {
                            const ValId cv = emit_const_from_py(bid, hit); PyObject* keep = g.keep_py_ref(hit); Py_DECREF(hit);
                            push1(StackSlot::of(cv, keep));
                        } else {
                            Py_XDECREF(hit);
                            push1(StackSlot::of(emit_v(bid, mk_obj(), MidInst{.op = MidOp::PyLoadGlobal, .imm = intern_name(nm)})));
                        }
                        if (a & 1) push1(StackSlot::null_slot());
                        break;
                    }
                    case STORE_GLOBAL: { const StackSlot v = pop1(); emit(bid, MidInst{.op = MidOp::PyStoreGlobal, .a = ensure_pyobj(bid, v.val), .imm = intern_name(PyTuple_GET_ITEM(co->co_names, a))}); break; }
                    case LOAD_DEREF: {
                        const int fidx = a - co->co_nlocals;
                        if (!has_store_deref && !emitted_se_yet && fn && fn->func_closure && PyTuple_Check(fn->func_closure) && fidx >= 0 && fidx < PyTuple_GET_SIZE(fn->func_closure)) {
                            PyObject* cell = PyTuple_GET_ITEM(fn->func_closure, fidx);
                            PyObject* cv = (cell && PyCell_Check(cell) && !PyBool_Check(PyCell_GET(cell) ? PyCell_GET(cell) : Py_None)) ? PyCell_GET(cell) : nullptr;
                            if (cv && (PyLong_CheckExact(cv) || PyFloat_CheckExact(cv))) {
                                int ovf = 0;
                                if (PyLong_CheckExact(cv)) (void)PyLong_AsLongLongAndOverflow(cv, &ovf);
                                if (ovf == 0) {
                                    const ValId raw_d = emit_v(bid, mk_obj(), MidInst{.op = MidOp::PyLoadDeref, .imm = fidx});
                                    const ValId uv = PyFloat_CheckExact(cv)
                                        ? emit_v(bid, ValMeta{RepKind::Float64, OwnKind::Unboxed}, MidInst{.op = MidOp::UnboxF64, .a = raw_d})
                                        : emit_v(bid, ValMeta{RepKind::Int64, OwnKind::Unboxed}, MidInst{.op = MidOp::UnboxI64, .a = raw_d});
                                    if (g.unit) ++g.unit->fast_ops;
                                    push1(StackSlot::of(uv)); break;
                                }
                            }
                        }
                        ValId rv = emit_v(bid, mk_obj(), MidInst{.op = MidOp::PyLoadDeref, .imm = fidx});
                        if (g.unit) ++g.unit->fast_ops;
                        push1(StackSlot::of(rv)); break;
                    }
                    case DELETE_ATTR: { const StackSlot obj = pop1(); emit(bid, MidInst{.op = MidOp::PyDelAttr, .a = ensure_pyobj(bid, obj.val), .imm = intern_name(PyTuple_GET_ITEM(co->co_names, a))}); break; }
                    case LOAD_SUPER_ATTR: {
                        const StackSlot ss = pop1(), cs = pop1(), su = pop1();
                        push1(StackSlot::of(emit_v(bid, mk_obj(), MidInst{.op = MidOp::LoadSuperAttr, .a = ensure_pyobj(bid, su.val),
                                                                          .b = ensure_pyobj(bid, cs.val), .c = ensure_pyobj(bid, ss.val),
                                                                          .imm = intern_name(PyTuple_GET_ITEM(co->co_names, a >> 2))})));
                        if (a & 1) push1(StackSlot::null_slot());
                        break;
                    }
                    case UNARY_INVERT: {
                        const StackSlot x = pop1();
                        const RepKind r = (x.val != INVALID_VAL) ? g.vals[x.val].rep : RepKind::PyObj;
                        push1(StackSlot::of((r == RepKind::Int64 || r == RepKind::Bool)
                            ? emit_v(bid, ValMeta{RepKind::Int64, OwnKind::Unboxed}, MidInst{.op = MidOp::InvertI64, .a = ensure_i64(bid, x.val)})
                            : emit_v(bid, mk_obj(), MidInst{.op = MidOp::PyUnaryInv, .a = ensure_pyobj(bid, x.val)})));
                        break;
                    }
                    case IS_OP: {
                        const StackSlot r = pop1(), l = pop1();
                        const RepKind lr = (l.val != INVALID_VAL) ? g.vals[l.val].rep : RepKind::PyObj;
                        const RepKind rr = (r.val != INVALID_VAL) ? g.vals[r.val].rep : RepKind::PyObj;
                        const bool l_nb = (l.known_const == Py_None || lr == RepKind::Bool || l.known_const == Py_True || l.known_const == Py_False);
                        const bool r_nb = (r.known_const == Py_None || rr == RepKind::Bool || r.known_const == Py_True || r.known_const == Py_False);
                        const bool lu = (lr == RepKind::Int64 || lr == RepKind::Float64 || lr == RepKind::VirtualTuple || lr == RepKind::VirtualObj);
                        const bool ru = (rr == RepKind::Int64 || rr == RepKind::Float64 || rr == RepKind::VirtualTuple || rr == RepKind::VirtualObj);
                        if (lu || ru) {
                            if ((lu && r_nb) || (ru && l_nb)) push1(StackSlot::of(emit_const_bool(bid, a != 0)));
                            else failed = true;
                            break;
                        }
                        if (l.val != INVALID_VAL && l.val == r.val) { push1(StackSlot::of(emit_const_bool(bid, a == 0))); break; }
                        push1(StackSlot::of(emit_v(bid, ValMeta{RepKind::Bool, OwnKind::Unboxed},
                                                   MidInst{.op = MidOp::PyIsOp, .sub_op = static_cast<uint8_t>(a ? 1u : 0u),
                                                           .a = ensure_pyobj(bid, l.val), .b = ensure_pyobj(bid, r.val)})));
                        break;
                    }
                    case STORE_SUBSCR: {
                        const StackSlot ky = pop1(), ct = pop1(), vl = pop1();
                        if (ct.val != INVALID_VAL && g.vals[ct.val].rep == RepKind::LocalDict) {
                            const auto ldk = static_cast<LocalDictKind>(g.vals[ct.val].aux_tag);
                            const bool int_v = is_ldict_i64_val(static_cast<uint8_t>(ldk));
                            ValId sargs[3]{};
                            if (const uint16_t nk = (!int_v || (vl.val != INVALID_VAL && (g.vals[vl.val].rep == RepKind::Int64 || g.vals[vl.val].rep == RepKind::PyObj)))
                                                    ? pack_ldict_key(bid, ldk, ky.val, sargs) : 0u; nk > 0u) {
                                sargs[nk] = int_v ? ensure_i64(bid, vl.val) : ensure_pyobj(bid, vl.val);
                                emit(bid, MidInst{.op = MidOp::LocalDictSet, .sub_op = static_cast<uint8_t>(ldk),
                                                  .a = ct.val, .b = g.push_op_args({sargs, static_cast<size_t>(nk + 1u)}), .c = static_cast<ValId>(nk + 1u)});
                                if (g.unit) ++g.unit->fast_ops;
                                break;
                            }
                            ldict_tainted = true;
                        }
                        emit_subscript_store(bid, ct, ky, vl);
                        break;
                    }
                    case DELETE_SUBSCR: {
                        const StackSlot ky = pop1(), ct = pop1();
                        if (ct.val != INVALID_VAL && g.vals[ct.val].rep == RepKind::LocalDict) {
                            const auto ldk = static_cast<LocalDictKind>(g.vals[ct.val].aux_tag);
                            ValId kargs[3]{};
                            if (const uint16_t nk = pack_ldict_key(bid, ldk, ky.val, kargs); nk > 0u) {
                                emit(bid, MidInst{.op = MidOp::LocalDictDel, .sub_op = static_cast<uint8_t>(ldk),
                                                  .a = ct.val, .b = g.push_op_args({kargs, nk}), .c = nk});
                                if (g.unit) ++g.unit->fast_ops;
                                break;
                            }
                            ldict_tainted = true;
                        }
                        emit(bid, MidInst{.op = MidOp::PyDelSubscr, .a = ensure_pyobj(bid, ct.val), .b = ensure_pyobj(bid, ky.val)});
                        break;
                    }
                    case BUILD_TUPLE: {
                        ArenaVec<ValId> ev(arena);
                        if (!ev.resize(static_cast<size_t>(a))) { failed = true; break; }
                        for (int idx = a - 1; idx >= 0; --idx) ev[static_cast<size_t>(idx)] = pop1().val;
                        if (a >= 1 && a <= 4) { push1(StackSlot::of(emit_virtual_tuple(bid, ev.span()))); break; }
                        for (int idx = 0; idx < a; ++idx) ev[static_cast<size_t>(idx)] = ensure_pyobj(bid, ev[static_cast<size_t>(idx)]);
                        push1(emit_build_seq(bid, MidOp::PyBuildTuple, &PyTuple_Type, ev.span(), static_cast<uint16_t>(a)));
                        break;
                    }
                    case BUILD_MAP: {
                        if (a == 0 && k + 1 < bi.bc_end && bcs[k + 1].base_op == STORE_FAST &&
                            bcs[k + 1].arg < g.num_locals && local_is_ldict[static_cast<size_t>(bcs[k + 1].arg)] != 0u) {
                            const uint16_t slot = static_cast<uint16_t>(bcs[k + 1].arg);
                            const auto ldk = static_cast<LocalDictKind>(local_is_ldict[slot]);
                            const ValId d = emit_v(bid, ValMeta{RepKind::LocalDict, OwnKind::Unboxed, 0u, static_cast<uint8_t>(ldk), 0u, static_cast<uint16_t>(g.local_dicts.size())},
                                                   MidInst{.op = MidOp::AllocLocalDict, .sub_op = static_cast<uint8_t>(ldk)});
                            (void)g.local_dicts.push_back(LocalDictMeta{d, ldk, 0u, slot});
                            push1(StackSlot::of(d));
                            if (g.unit) ++g.unit->fast_ops;
                            break;
                        }
                        ArenaVec<ValId> kv(arena);
                        if (!kv.resize(static_cast<size_t>(a) * 2u)) { failed = true; break; }
                        for (int idx = a - 1; idx >= 0; --idx) { kv[static_cast<size_t>(idx) * 2u + 1u] = ensure_pyobj(bid, pop1().val); kv[static_cast<size_t>(idx) * 2u] = ensure_pyobj(bid, pop1().val); }
                        push1(emit_build_seq(bid, MidOp::PyBuildMap, &PyDict_Type, kv.span(), static_cast<uint16_t>(a)));
                        break;
                    }
#ifdef BUILD_CONST_KEY_MAP
                    case BUILD_CONST_KEY_MAP: {
                        const StackSlot ks = pop1();
                        if (!ks.known_const || !PyTuple_Check(ks.known_const) || PyTuple_GET_SIZE(ks.known_const) != a) { failed = true; break; }
                        ArenaVec<ValId> kv(arena);
                        if (!kv.resize(static_cast<size_t>(a) * 2u)) { failed = true; break; }
                        for (int idx = a - 1; idx >= 0; --idx) {
                            kv[static_cast<size_t>(idx) * 2u + 1u] = ensure_pyobj(bid, pop1().val);
                            kv[static_cast<size_t>(idx) * 2u] = emit_const_py(bid, PyTuple_GET_ITEM(ks.known_const, idx));
                        }
                        push1(emit_build_seq(bid, MidOp::PyBuildMap, &PyDict_Type, kv.span(), static_cast<uint16_t>(a)));
                        break;
                    }
#endif
                    case BUILD_SLICE: {
                        const StackSlot stp = (a == 3) ? pop1() : StackSlot::of(emit_const_py(bid, Py_None), Py_None), en = pop1(), st = pop1();
                        push1(StackSlot::of(emit_v(bid, mk_obj(OwnKind::Owned, &PySlice_Type), MidInst{.op = MidOp::PyBuildSlice, .a = ensure_pyobj(bid, st.val),
                                                                          .b = ensure_pyobj(bid, en.val), .c = ensure_pyobj(bid, stp.val)})));
                        break;
                    }
                    case BINARY_SLICE: {
                        const StackSlot en = pop1(), st = pop1(), ct = pop1();
                        ValMeta om = mk_obj();
                        if (ct.val != INVALID_VAL && (g.vals[ct.val].flags & val_flags::VF_EXACT_TYPE) != 0u &&
                            (g.type_of(ct.val) == &PyList_Type || g.type_of(ct.val) == &PyTuple_Type ||
                             g.type_of(ct.val) == &PyBytes_Type || g.type_of(ct.val) == &PyUnicode_Type)) {
                            om.type_id = g.vals[ct.val].type_id; om.flags |= val_flags::VF_EXACT_TYPE;
                        }
                        push1(StackSlot::of(emit_v(bid, om, MidInst{.op = MidOp::PyBinarySlice, .a = ensure_pyobj(bid, ct.val),
                                                                    .b = ensure_pyobj(bid, st.val), .c = ensure_pyobj(bid, en.val)})));
                        break;
                    }
                    case STORE_SLICE: {
                        const StackSlot en = pop1(), st = pop1(), ct = pop1(), vl = pop1();
                        ValId sa[4] = {ensure_pyobj(bid, ct.val), ensure_pyobj(bid, st.val), ensure_pyobj(bid, en.val), ensure_pyobj(bid, vl.val)};
                        emit(bid, MidInst{.op = MidOp::PyStoreSlice, .a = g.push_op_args(sa), .b = 4});
                        break;
                    }
                    case LIST_APPEND: {
                        const StackSlot val = pop1();
                        if (a <= 0 || static_cast<size_t>(a) > stk.size()) { failed = true; break; }
                        const StackSlot lst = stk[stk.size() - static_cast<size_t>(a)];
                        if (lst.val != INVALID_VAL && g.policy.allow_homog_lists && val.val != INVALID_VAL) {
                            const uint8_t et = (g.vals[val.val].rep == RepKind::Float64) ? 3u
                                             : (g.vals[val.val].rep == RepKind::PyObj && g.type_of(val.val) == &PyList_Type && g.vals[val.val].aux_tag == 3u) ? 4u : 0xFEu;
                            const uint8_t cur_at = g.vals[lst.val].aux_tag;
                            const uint8_t nxt_at = (cur_at == 0u) ? et : (cur_at == et ? cur_at : 0xFEu);
                            if (nxt_at == 3u || nxt_at == 4u) any_homog_f64_list = true;
                            if (nxt_at != cur_at) {
                                g.vals[lst.val].aux_tag = nxt_at;
                                ValId wq[32]{lst.val}; size_t wn = 1u;
                                auto push_q = [&](ValId v) noexcept {
                                    if (v != INVALID_VAL && g.vals[v].aux_tag != nxt_at && g.vals[v].rep == RepKind::PyObj && g.type_of(v) == &PyList_Type) {
                                        g.vals[v].aux_tag = nxt_at; if (wn < 32u) wq[wn++] = v;
                                    }
                                };
                                for (size_t wi = 0; wi < wn; ++wi) {
                                    for (BlockId ob = 0u; ob < binfo.size(); ++ob) {
                                        auto prop = [&](BlockId sc, const ArenaVec<ValId>* ea) noexcept {
                                            if (sc == INVALID_BLOCK || sc >= binfo.size() || !ea || !blk_params[sc]) return;
                                            for (size_t ei = 0; ei < ea->size() && ei < blk_params[sc]->size(); ++ei) {
                                                if ((*ea)[ei] == wq[wi]) push_q((*blk_params[sc])[ei]);
                                                if ((*blk_params[sc])[ei] == wq[wi]) push_q((*ea)[ei]);
                                            }
                                        };
                                        prop(binfo[ob].succ0_blk, blk_edge0[ob]); prop(binfo[ob].succ1_blk, blk_edge1[ob]);
                                    }
                                }
                            }
                        }
                        emit(bid, MidInst{.op = MidOp::PyListAppend, .a = ensure_pyobj(bid, lst.val), .b = ensure_pyobj(bid, val.val)});
                        break;
                    }
                    case SET_ADD: {
                        const StackSlot val = pop1();
                        if (a <= 0 || static_cast<size_t>(a) > stk.size()) { failed = true; break; }
                        emit(bid, MidInst{.op = MidOp::PySetAdd, .a = ensure_pyobj(bid, stk[stk.size() - static_cast<size_t>(a)].val), .b = ensure_pyobj(bid, val.val)});
                        break;
                    }
                    case MAP_ADD: {
                        const StackSlot val = pop1(), key = pop1();
                        if (a <= 0 || static_cast<size_t>(a) > stk.size()) { failed = true; break; }
                        emit(bid, MidInst{.op = MidOp::PyMapAdd, .a = ensure_pyobj(bid, stk[stk.size() - static_cast<size_t>(a)].val),
                                          .b = ensure_pyobj(bid, key.val), .c = ensure_pyobj(bid, val.val)});
                        break;
                    }
                    case UNPACK_SEQUENCE: {
                        const StackSlot seq = pop1();
                        if (seq.val != INVALID_VAL && g.vals[seq.val].aux_tag == 8u && g.vals[seq.val].extra_id == static_cast<uint16_t>(a)) {
                            for (int idx = a - 1; idx >= 0; --idx) {
                                push1(StackSlot::of(emit_v(bid, ValMeta{RepKind::Int64, OwnKind::Unboxed},
                                                           MidInst{.op = MidOp::LoadListElem, .sub_op = 3u, .a = seq.val, .b = emit_const_i64(bid, idx), .imm = 1})));
                            }
                            if (g.unit) ++g.unit->fast_ops;
                            break;
                        }
                        if (seq.val != INVALID_VAL && g.vals[seq.val].rep == RepKind::VirtualTuple) {
                            const uint16_t sid = g.vals[seq.val].extra_id;
                            if (sid < g.virtual_schemas.size() && g.virtual_schemas[sid].num_fields == a) {
                                const auto& sc = g.virtual_schemas[sid];
                                for (int idx = a - 1; idx >= 0; --idx) {
                                    const RepKind fr = sc.field_reps[idx];
                                    push1(StackSlot::of(emit_v(bid, ValMeta{fr, (fr == RepKind::PyObj) ? OwnKind::BorrowedHeap : OwnKind::Unboxed},
                                                               MidInst{.op = MidOp::LoadVirtualField, .a = seq.val, .imm = idx})));
                                }
                                if (g.unit) ++g.unit->fast_ops;
                                break;
                            }
                        }
                        ArenaVec<ValId> outs(arena);
                        if (!outs.resize(static_cast<size_t>(a))) { failed = true; break; }
                        for (int idx = 0; idx < a; ++idx) outs[static_cast<size_t>(idx)] = alloc_val(mk_obj());
                        emit(bid, MidInst{.op = MidOp::PyUnpackSeq, .a = ensure_pyobj(bid, seq.val), .b = g.push_op_args(outs.span()), .c = static_cast<ValId>(a)});
                        for (int idx = a - 1; idx >= 0; --idx) push1(StackSlot::of(outs[static_cast<size_t>(idx)]));
                        break;
                    }
                    case MAKE_FUNCTION: push1(StackSlot::of(emit_v(bid, mk_obj(), MidInst{.op = MidOp::PyMakeFunction, .a = ensure_pyobj(bid, pop1().val)}))); break;
                    case CALL: case CALL_KW: {
                        PyObject* kwn = nullptr;
                        if (b == CALL_KW) {
                            const StackSlot kw = pop1();
                            if (!kw.known_const || !PyTuple_Check(kw.known_const)) { failed = true; break; }
                            kwn = kw.known_const;
                        }
                        ArenaVec<StackSlot> cargs(arena);
                        if (!cargs.resize(static_cast<size_t>(a))) { failed = true; break; }
                        for (int idx = a - 1; idx >= 0; --idx) cargs[static_cast<size_t>(idx)] = pop1();
                        const StackSlot sv = pop1(), fv = pop1();
                        bool next_is_iter = false;
                        for (uint32_t la = k + 1u; la < bcs.size() && la <= k + 8u; ++la) {
                            const uint8_t lop = bcs[la].base_op;
                            if (lop == GET_ITER) { next_is_iter = true; break; }
                            if (lop != LOAD_FAST_AND_CLEAR && lop != SWAP && !(lop == BUILD_LIST && bcs[la].arg == 0)) break;
                        }
                        bool range_ok = (!kwn && sv.is_null && fv.known_const == reinterpret_cast<PyObject*>(&PyRange_Type) && next_is_iter && a >= 1 && a <= 3);
                        if (range_ok && emitted_se_yet) {
                            for (int ri = 0; ri < a; ++ri) {
                                if (cargs[static_cast<size_t>(ri)].val == INVALID_VAL ||
                                    (g.vals[cargs[static_cast<size_t>(ri)].val].rep != RepKind::Int64 && g.vals[cargs[static_cast<size_t>(ri)].val].rep != RepKind::Bool)) range_ok = false;
                            }
                        }
                        if (range_ok) {
                            const ValId st_v = (a == 1) ? emit_const_i64(bid, 0) : ensure_i64(bid, cargs[0].val);
                            const ValId en_v = (a == 1) ? ensure_i64(bid, cargs[0].val) : ensure_i64(bid, cargs[1].val);
                            const ValId step_v = (a == 3) ? ensure_i64(bid, cargs[2].val) : emit_const_i64(bid, 1);
                            const bool has_cs = (a < 3) || (cargs[2].val != INVALID_VAL && val_has_ci64[cargs[2].val] != 0u);
                            const int64_t cs = (a == 3 && has_cs) ? val_const_i64[cargs[2].val] : 1;
                            if (has_cs && cs != 0) {
                                StackSlot ri{}; ri.iter_tag = IterTag::Range; ri.val = st_v; ri.iter_aux0 = en_v;
                                ri.iter_aux1 = step_v; ri.has_const_step = true; ri.const_step = cs;
                                push1(ri); if (g.unit) ++g.unit->fast_ops; break;
                            }
                        }
                        StackSlot cres{};
                        if (!emit_call(bid, fv, sv, cargs.span(), kwn, cres)) failed = true;
                        else push1(cres);
                        break;
                    }
                    case GET_ITER: {
                        const StackSlot seq = pop1();
                        if (seq.iter_tag == IterTag::Range) { push1(seq); push1(StackSlot::pad_slot()); break; }
                        if (seq.iter_tag == IterTag::LocalDictItems) {
                            StackSlot dit{}; dit.iter_tag = IterTag::LocalDictItems; dit.iter_aux0 = seq.iter_aux0;
                            dit.val = emit_v(bid, ValMeta{RepKind::Ptr, OwnKind::Unboxed}, MidInst{.op = MidOp::LocalDictIterInit, .a = seq.iter_aux0});
                            push1(dit); push1(StackSlot::pad_slot()); break;
                        }
                        if (seq.val != INVALID_VAL && (g.type_of(seq.val) == &PyList_Type || g.type_of(seq.val) == &PyTuple_Type)) {
                            StackSlot lit{}; lit.iter_tag = (g.type_of(seq.val) == &PyTuple_Type) ? IterTag::Tuple : IterTag::List;
                            lit.val = emit_const_i64(bid, 0); lit.iter_aux0 = ensure_pyobj(bid, seq.val);
                            push1(lit); push1(StackSlot::pad_slot()); break;
                        }
                        StackSlot git{}; git.iter_tag = IterTag::GenericPy;
                        git.val = emit_v(bid, mk_obj(), MidInst{.op = MidOp::PyGetIter, .a = ensure_pyobj(bid, seq.val)});
                        push1(git); push1(StackSlot::pad_slot()); break;
                    }
                    case FOR_ITER: {
                        if (stk.size() < 2) { failed = true; break; }
                        StackSlot& it = stk[stk.size() - 2];
                        const BlockId body_blk = binfo[bid].succ0_blk, exit_blk = binfo[bid].succ1_blk;
                        terminated = true;
                        push1(StackSlot::pad_slot());
                        if (!wire_edge(bid, exit_blk, 1u, locals, stk)) { failed = true; break; }
                        stk.pop_back();

                        if (it.iter_tag == IterTag::Range) {
                            const ValId cur_i = it.val;
                            it.val = emit_v(bid, ValMeta{RepKind::Int64, OwnKind::Unboxed},
                                            MidInst{.op = (it.const_step == 1 || it.const_step == -1) ? MidOp::AddI64 : MidOp::AddI64Ovf, .a = cur_i, .b = it.iter_aux1});
                            push1(StackSlot::of(cur_i));
                            if (!wire_edge(bid, body_blk, 0u, locals, stk)) { failed = true; break; }
                            emit(bid, MidInst{.op = MidOp::BranchCmpI64, .sub_op = static_cast<uint8_t>(it.const_step > 0 ? CondCode::Lt : CondCode::Gt),
                                              .a = cur_i, .b = it.iter_aux0, .imm = static_cast<int32_t>(body_blk)});
                            if (g.unit) ++g.unit->fast_ops;
                            break;
                        }
                        auto spawn_ld_blk = [&]() noexcept -> BlockId {
                            const BlockId lb = alloc_block(cur_pc, 0u, 0u);
                            if (lb == INVALID_BLOCK) { failed = true; return INVALID_BLOCK; }
                            binfo[lb].succ0_blk = body_blk; binfo[bid].succ0_blk = lb;
                            in_state[lb] = {true, clone_slots(locals), clone_slots(stk)};
                            return lb;
                        };
                        if (it.iter_tag == IterTag::List || it.iter_tag == IterTag::Tuple) {
                            const ValId cur_idx = it.val;
                            const ValId slen = emit_v(bid, ValMeta{RepKind::Int64, OwnKind::Unboxed}, MidInst{.op = MidOp::SeqLenFast, .a = it.iter_aux0});
                            const BlockId ld_blk = spawn_ld_blk();
                            if (ld_blk == INVALID_BLOCK) break;
                            ValMeta em{RepKind::PyObj, OwnKind::BorrowedHeap, val_flags::VF_NON_NULL};
                            if (it.iter_aux0 != INVALID_VAL) {
                                const uint8_t at = g.vals[it.iter_aux0].aux_tag;
                                if (at == 1u || at == 3u) em.aux_tag = 2u;
                                else if (at == 7u) { em = mk_obj(OwnKind::BorrowedHeap, &PyTuple_Type, val_flags::VF_NON_NULL, 8u); em.extra_id = g.vals[it.iter_aux0].extra_id; }
                                else if (at == 6u) { if (auto* etp = obj_list_elem_tp.find(it.iter_aux0); etp && *etp) em = mk_obj(OwnKind::BorrowedHeap, *etp, val_flags::VF_NON_NULL, 5u); }
                            }
                            const ValId elem = emit_v(ld_blk, em, MidInst{.op = MidOp::LoadListElem, .sub_op = static_cast<uint8_t>(it.iter_tag == IterTag::Tuple ? 1u : 0u),
                                                                          .a = it.iter_aux0, .b = cur_idx, .imm = 1});
                            it.val = emit_v(ld_blk, ValMeta{RepKind::Int64, OwnKind::Unboxed}, MidInst{.op = MidOp::AddI64, .a = cur_idx, .b = emit_const_i64(ld_blk, 1)});
                            push1(StackSlot::of(elem));
                            if (!wire_edge(ld_blk, body_blk, 0u, locals, stk)) { failed = true; break; }
                            emit(ld_blk, MidInst{.op = MidOp::Jump, .imm = static_cast<int32_t>(body_blk)});
                            emit(bid, MidInst{.op = MidOp::BranchCmpI64, .sub_op = static_cast<uint8_t>(CondCode::Lt), .a = cur_idx, .b = slen, .imm = static_cast<int32_t>(ld_blk)});
                            if (g.unit) ++g.unit->fast_ops;
                            break;
                        }
                        if (it.iter_tag == IterTag::LocalDictItems) {
                            const auto ldk = static_cast<LocalDictKind>(g.vals[it.iter_aux0].aux_tag);
                            const ValId has_n = emit_v(bid, ValMeta{RepKind::Bool, OwnKind::Unboxed},
                                                       MidInst{.op = MidOp::LocalDictIterNext, .sub_op = static_cast<uint8_t>(ldk), .a = it.iter_aux0, .b = it.val});
                            const BlockId ld_blk = spawn_ld_blk();
                            if (ld_blk == INVALID_BLOCK) break;
                            const bool is_obj_v = (ldk == LocalDictKind::PairI64ToObj || ldk == LocalDictKind::I64ToObj);
                            const ValMeta im{RepKind::Int64, OwnKind::Unboxed};
                            const ValId k0 = emit_v(ld_blk, im, MidInst{.op = MidOp::LocalDictIterField, .a = it.val, .imm = 0});
                            const ValId k1 = emit_v(ld_blk, im, MidInst{.op = MidOp::LocalDictIterField, .a = it.val, .imm = 1});
                            const ValId vr = emit_v(ld_blk, is_obj_v ? ValMeta{RepKind::PyObj, OwnKind::BorrowedHeap, val_flags::VF_NON_NULL} : im,
                                                    MidInst{.op = MidOp::LocalDictIterField, .a = it.val, .imm = 2});
                            ValId key_v = k0;
                            if (ldk == LocalDictKind::PairI64ToI64 || ldk == LocalDictKind::PairI64ToObj) { ValId kv[2] = {k0, k1}; key_v = emit_virtual_tuple(ld_blk, kv); }
                            ValId pv[2] = {key_v, vr};
                            push1(StackSlot::of(emit_virtual_tuple(ld_blk, pv)));
                            if (!wire_edge(ld_blk, body_blk, 0u, locals, stk)) { failed = true; break; }
                            emit(ld_blk, MidInst{.op = MidOp::Jump, .imm = static_cast<int32_t>(body_blk)});
                            emit(bid, MidInst{.op = MidOp::BranchIf, .a = has_n, .imm = static_cast<int32_t>(ld_blk)});
                            if (g.unit) ++g.unit->fast_ops;
                            break;
                        }
                        const ValId nx = emit_v(bid, mk_obj(OwnKind::Owned, nullptr, val_flags::VF_NULLABLE), MidInst{.op = MidOp::PyIterNext, .a = it.val});
                        const ValId not_done = emit_v(bid, ValMeta{RepKind::Bool, OwnKind::Unboxed},
                                                      MidInst{.op = MidOp::CmpI64, .sub_op = static_cast<uint8_t>(CondCode::Ne), .a = nx, .b = emit_const_i64(bid, 1)});
                        push1(StackSlot::of(nx));
                        if (!wire_edge(bid, body_blk, 0u, locals, stk)) { failed = true; break; }
                        emit(bid, MidInst{.op = MidOp::BranchIf, .a = not_done, .imm = static_cast<int32_t>(body_blk)});
                        break;
                    }
                    case JUMP_FORWARD: case JUMP_BACKWARD: case JUMP_BACKWARD_NO_INTERRUPT:
                        if (b == JUMP_BACKWARD) emit(bid, MidInst{.op = MidOp::EvalFuelCheck});
                        terminated = true; emit_blk_jump(binfo[bid].succ0_blk); break;
                    case POP_JUMP_IF_FALSE: case POP_JUMP_IF_TRUE: case POP_JUMP_IF_NONE: case POP_JUMP_IF_NOT_NONE: {
                        const ValId cond = emit_jump_cond(bid, b, pop1().val);
                        terminated = true;
                        if (b == POP_JUMP_IF_FALSE) std::swap(binfo[bid].succ0_blk, binfo[bid].succ1_blk);
                        const BlockId s0 = binfo[bid].succ0_blk, s1 = binfo[bid].succ1_blk;
                        if (!wire_edge(bid, s0, 0u, locals, stk) || !wire_edge(bid, s1, 1u, locals, stk)) { failed = true; break; }
                        emit(bid, MidInst{.op = MidOp::BranchIf, .a = cond, .imm = static_cast<int32_t>(s0)});
                        break;
                    }
                    case RETURN_VALUE: {
                        const StackSlot rv = pop1();
                        if (g.has_loop) {
                            for (const auto& pl : promoted_self_list) {
                                if (const StackSlot cv = locals[pl.local_slot]; cv.val != INVALID_VAL && cv.val != pl.init_val) {
                                    emit(bid, MidInst{.op = MidOp::StoreSlot, .sub_op = static_cast<uint8_t>(pl.rep == RepKind::Float64 ? 2u : 3u),
                                                      .a = g.self_param_val, .b = cv.val, .imm = pl.offset});
                                }
                            }
                        }
                        terminated = true;
                        emit(bid, MidInst{.op = MidOp::Return, .a = ensure_pyobj(bid, rv.val)});
                        break;
                    }
                    case RAISE_VARARGS: terminated = true; emit_raise_op(bid, a, stk); break;
                    default: failed = true; break;
                }
            }
            if (!failed && !terminated && binfo[bid].succ0_blk != INVALID_BLOCK) emit_blk_jump(binfo[bid].succ0_blk);
        }
        return !failed && !arena.oom();
    }

    bool finalize_graph() noexcept {
        if ((any_homog_f64_list || !promoted_self_list.empty() || !hoisted_self_attrs.empty()) && !homog_f64_tainted) {
            const size_t nv = g.vals.size();
            ArenaVec<uint8_t> is_prim(arena), is_loc_list(arena), ldict_prim(arena), d_iter(arena), vfield_prim(arena);
            ArenaVec<ValId> iter_ldict(arena);
            ArenaHashSet<PyObject*> guarded_dicts(arena);
            if (!is_prim.resize_zeroed(nv) || !is_loc_list.resize_zeroed(nv) || !ldict_prim.resize(nv, 1u) ||
                !d_iter.resize_zeroed(nv) || !vfield_prim.resize_zeroed(nv) || !iter_ldict.resize(nv, INVALID_VAL)) return false;
            for (size_t v = 1u; v < nv; ++v) {
                if (g.vals[v].rep != RepKind::PyObj || (g.vals[v].flags & val_flags::VF_NO_REENTER_DEALLOC) != 0u ||
                    (v < val_const_py.size() && val_const_py[v] && is_exact_primitive_no_reenter(val_const_py[v]))) is_prim[v] = 1u;
            }
            for (BlockId bid = 0u; bid < binfo.size(); ++bid) {
                for (ValId pv : blk_params[bid]->span()) if (pv < nv && g.vals[pv].rep == RepKind::PyObj) { is_prim[pv] = is_loc_list[pv] = 1u; d_iter[pv] = 0xFFu; }
                for (const auto& inst : blk_insts[bid]->span()) {
                    if (inst.op == MidOp::GuardTypeVer && inst.sub_op == 6u && inst.a < val_const_py.size() && val_const_py[inst.a])
                        (void)guarded_dicts.insert(val_const_py[inst.a]);
                    else if (inst.op == MidOp::LocalDictIterInit && inst.dst < nv && inst.a < nv) iter_ldict[inst.dst] = inst.a;
                    else if (inst.op == MidOp::StoreVirtualField && inst.a < nv && inst.imm >= 0 && inst.imm < 8)
                        vfield_prim[inst.a] |= static_cast<uint8_t>(1u << static_cast<unsigned>(inst.imm));
                }
            }
            auto is_guarded_dict_meth = [&](const MidInst& inst, bool items_only) noexcept {
                if (inst.op != MidOp::CallMethodPic || inst.b != 1u || inst.a >= g.op_args.size() ||
                    inst.imm < 0 || static_cast<size_t>(inst.imm) >= g.meth_sites.size()) return false;
                const ValId rv = g.op_args[inst.a];
                const std::string_view mnm = rt::py_unicode_sv(g.meth_sites[static_cast<size_t>(inst.imm)].name);
                return rv < val_const_py.size() && val_const_py[rv] && guarded_dicts.contains(val_const_py[rv]) &&
                       (mnm == "items" || (!items_only && mnm == "clear"));
            };
            bool gfp_ch = true;
            for (int pass = 0; gfp_ch && pass < 12; ++pass) {
                gfp_ch = false;
                for (BlockId bid = 0u; bid < binfo.size(); ++bid) {
                    for (const auto& inst : blk_insts[bid]->span()) {
                        if (inst.op == MidOp::StoreVirtualField && inst.a < nv && inst.imm >= 0 && inst.imm < 8) {
                            const uint8_t bit = static_cast<uint8_t>(1u << static_cast<unsigned>(inst.imm));
                            if ((inst.b >= nv || !is_prim[inst.b]) && (vfield_prim[inst.a] & bit) != 0u) {
                                vfield_prim[inst.a] &= static_cast<uint8_t>(~bit); gfp_ch = true;
                            }
                            continue;
                        }
                        if (inst.op == MidOp::LocalDictSet && inst.a < nv && inst.c > 0u &&
                            static_cast<size_t>(inst.b) + inst.c - 1u < g.op_args.size()) {
                            const ValId vv = g.op_args[static_cast<size_t>(inst.b) + inst.c - 1u];
                            if (!is_ldict_i64_val(inst.sub_op) && (vv >= nv || !is_prim[vv]) && ldict_prim[inst.a]) { ldict_prim[inst.a] = 0u; gfp_ch = true; }
                            continue;
                        }
                        if (inst.op == MidOp::PyUnpackSeq && inst.c == 2u && inst.a < nv && d_iter[inst.a] == 3u) {
                            for (uint32_t k = 0; k < 2u && inst.b + k < g.op_args.size(); ++k)
                                if (const ValId ov = g.op_args[inst.b + k]; ov < nv && !is_prim[ov]) { is_prim[ov] = 1u; gfp_ch = true; }
                            continue;
                        }
                        if (inst.dst == INVALID_VAL || inst.dst >= nv) continue;
                        uint8_t np = is_prim[inst.dst], nl = is_loc_list[inst.dst], nd = d_iter[inst.dst];
                        if (is_guarded_dict_meth(inst, true)) nd = 1u;
                        else if (inst.op == MidOp::PyGetIter && inst.a < nv && d_iter[inst.a] == 1u) nd = 2u;
                        else if (inst.op == MidOp::PyIterNext && inst.a < nv && d_iter[inst.a] == 2u) nd = 3u;
                        else if (inst.op == MidOp::Copy && inst.a < nv) { np = is_prim[inst.a]; nl = is_loc_list[inst.a]; }
                        else if (inst.op == MidOp::LoadVirtualField && inst.a < nv && inst.imm >= 0 && inst.imm < 8) {
                            np = static_cast<uint8_t>((vfield_prim[inst.a] >> static_cast<unsigned>(inst.imm)) & 1u);
                        } else if (inst.op == MidOp::PyBuildList) {
                            nl = 1u;
                            for (uint32_t k = 0; k < inst.b && inst.a + k < g.op_args.size(); ++k)
                                if (const ValId ev = g.op_args[inst.a + k]; ev >= nv || (!is_prim[ev] && !is_loc_list[ev])) { nl = 0u; break; }
                        } else if (inst.op == MidOp::CallNativeC && inst.sub_op == 5u) {
                            nl = (inst.a < g.op_args.size() && g.op_args[inst.a] < nv && is_prim[g.op_args[inst.a]]) ? 1u : 0u;
                        } else if (inst.op == MidOp::LoadListElem) {
                            np = (inst.sub_op == 2u || inst.sub_op == 3u || (inst.a < nv && (is_loc_list[inst.a] || g.vals[inst.a].aux_tag == 3u))) ? 1u : 0u;
                        } else if (inst.op == MidOp::LocalDictGet || inst.op == MidOp::LocalDictPop) {
                            np = (is_ldict_i64_val(inst.sub_op) || (inst.a < nv && ldict_prim[inst.a])) ? 1u : 0u;
                        } else if (inst.op == MidOp::LocalDictIterField) {
                            np = (inst.imm < 2 || (inst.a < nv && iter_ldict[inst.a] < nv && ldict_prim[iter_ldict[inst.a]])) ? 1u : 0u;
                        } else if (inst.op == MidOp::PyBinOp || inst.op == MidOp::PyRichCmp) {
                            np = (inst.a < nv && is_prim[inst.a] && inst.b < nv && is_prim[inst.b]) ? 1u : 0u;
                        } else if (inst.op == MidOp::PyUnaryNeg || inst.op == MidOp::PyUnaryInv || inst.op == MidOp::ToBool) {
                            np = (inst.a < nv && is_prim[inst.a]) ? 1u : 0u;
                        } else if (is_pure_native_c(g, inst)) { np = 1u; }
                        if (is_prim[inst.dst] != np) { is_prim[inst.dst] = np; gfp_ch = true; }
                        if (is_loc_list[inst.dst] != nl) { is_loc_list[inst.dst] = nl; gfp_ch = true; }
                        if (d_iter[inst.dst] != nd) { d_iter[inst.dst] = nd; gfp_ch = true; }
                    }
                }
                for (BlockId bid = 0u; bid < binfo.size(); ++bid) {
                    const BlockId succs[2] = {binfo[bid].succ0_blk, binfo[bid].succ1_blk};
                    for (uint32_t si = 0; si < 2u; ++si) {
                        const BlockId s = succs[si];
                        if (s == INVALID_BLOCK || s >= binfo.size()) continue;
                        const auto ps = blk_params[s]->span(), ea = (si == 0u ? blk_edge0[bid] : blk_edge1[bid])->span();
                        for (size_t k = 0; k < ps.size() && k < ea.size(); ++k) {
                            if (ps[k] < nv && ea[k] < nv) {
                                if (is_prim[ps[k]] && !is_prim[ea[k]]) { is_prim[ps[k]] = 0u; gfp_ch = true; }
                                if (is_loc_list[ps[k]] && !is_loc_list[ea[k]]) { is_loc_list[ps[k]] = 0u; gfp_ch = true; }
                                if (ldict_prim[ps[k]] && !ldict_prim[ea[k]]) { ldict_prim[ps[k]] = 0u; gfp_ch = true; }
                                if (ldict_prim[ea[k]] && !ldict_prim[ps[k]]) { ldict_prim[ea[k]] = 0u; gfp_ch = true; }
                                if (const uint8_t nvfp = static_cast<uint8_t>(vfield_prim[ps[k]] & vfield_prim[ea[k]]);
                                    vfield_prim[ps[k]] != nvfp) { vfield_prim[ps[k]] = nvfp; gfp_ch = true; }
                                if (const uint8_t nd = (d_iter[ps[k]] == 0xFFu) ? d_iter[ea[k]] : (d_iter[ps[k]] == d_iter[ea[k]] ? d_iter[ps[k]] : 0u);
                                    d_iter[ps[k]] != nd) { d_iter[ps[k]] = nd; gfp_ch = true; }
                            }
                        }
                    }
                }
            }
            if (gfp_ch) homog_f64_tainted = true;
            for (BlockId bid = 0u; bid < binfo.size() && !homog_f64_tainted; ++bid) {
                for (const auto& inst : blk_insts[bid]->span()) {
                    if (is_pure_native_c(g, inst) || inst.op == MidOp::LocalDictIterNext || is_guarded_dict_meth(inst, false) ||
                        (inst.op == MidOp::PyGetIter && inst.a < nv && d_iter[inst.a] == 1u) ||
                        (inst.op == MidOp::PyIterNext && inst.a < nv && d_iter[inst.a] == 2u) ||
                        (inst.op == MidOp::PyUnpackSeq && inst.c == 2u && inst.a < nv && d_iter[inst.a] == 3u)) continue;
                    const bool ok_mut =
                        (inst.op == MidOp::StoreListElem && (inst.sub_op == 2u || (inst.a < nv && is_loc_list[inst.a] && inst.c < nv && is_prim[inst.c]))) ||
                        (inst.op == MidOp::PyListAppend && inst.a < nv && is_loc_list[inst.a] && inst.b < nv && (is_prim[inst.b] || is_loc_list[inst.b])) ||
                        (inst.op == MidOp::StoreSubscr && inst.a < val_const_py.size() && val_const_py[inst.a] && guarded_dicts.contains(val_const_py[inst.a]) &&
                         inst.b < nv && is_prim[inst.b] && inst.c < nv && is_prim[inst.c]) ||
                        (inst.op == MidOp::StoreSlot && (inst.sub_op == 2u || inst.sub_op == 3u)) ||
                        ((inst.op == MidOp::LocalDictSet || inst.op == MidOp::LocalDictPop || inst.op == MidOp::LocalDictDel) &&
                         (is_ldict_i64_val(inst.sub_op) || (inst.a < nv && ldict_prim[inst.a]))) ||
                        ((inst.op == MidOp::PyBinOp || inst.op == MidOp::PyRichCmp) && inst.a < nv && is_prim[inst.a] && inst.b < nv && is_prim[inst.b]) ||
                        ((inst.op == MidOp::PyUnaryNeg || inst.op == MidOp::PyUnaryInv || inst.op == MidOp::ToBool) && inst.a < nv && is_prim[inst.a]);
                    if (ok_mut) continue;
                    if ((mid_op_effects(inst.op) & (mid_eff::EFF_MAY_REENTER_PY | mid_eff::EFF_BARRIER)) != 0u ||
                        inst.op == MidOp::StoreListElem || inst.op == MidOp::PyListAppend || inst.op == MidOp::PyListPop ||
                        inst.op == MidOp::PyBytearrayAppend || inst.op == MidOp::PyDelSubscr || inst.op == MidOp::PyStoreSlice) homog_f64_tainted = true;
                }
            }
        }
        if (ldict_tainted) g.policy.allow_local_dicts = false;
        if (homog_f64_tainted) g.policy.allow_homog_lists = false;
        if (homog_f64_tainted || ldict_tainted) return false;
        const size_t nb = binfo.size();
        if (!g.blocks.resize(nb)) return false;
        for (BlockId bid = 0u; bid < nb; ++bid) {
            if (blk_edge0[bid]->size() > 255u || blk_edge1[bid]->size() > 255u) return false;
            MidBlock mb{};
            mb.inst_head = static_cast<uint32_t>(g.insts.size());
            mb.inst_count = static_cast<uint32_t>(blk_insts[bid]->size());
            mb.param_off = static_cast<uint32_t>(g.block_params.size());
            mb.param_count = static_cast<uint16_t>(blk_params[bid]->size());
            mb.edge_arg_off = static_cast<uint32_t>(g.edge_args.size());
            mb.edge0_argc = static_cast<uint8_t>(blk_edge0[bid]->size());
            mb.edge1_argc = static_cast<uint8_t>(blk_edge1[bid]->size());
            mb.succ0 = binfo[bid].succ0_blk;
            mb.succ1 = binfo[bid].succ1_blk;
            mb.bc_start = binfo[bid].start_pc;
            if (binfo[bid].is_loop_hdr) mb.flags |= block_flags::BF_LOOP_HEADER;
            if (blk_insts[bid]->empty() && bid > 0u) mb.flags |= block_flags::BF_DEAD;
            if (!g.block_params.append(blk_params[bid]->span()) || !g.edge_args.append(blk_edge0[bid]->span()) ||
                !g.edge_args.append(blk_edge1[bid]->span()) || !g.insts.append(blk_insts[bid]->span())) return false;
            g.blocks[bid] = mb;
        }
        return !arena.oom();
    }
};

} // namespace

bool can_jit_bytecode(PyCodeObject* co, bool& out_has_loop, bool explicit_jit) noexcept {
    (void)explicit_jit;
    out_has_loop = false;
    if (!co || code_uses_frame_reflection(co) || co->co_nlocalsplus > static_cast<int>(MAX_LOCAL_SLOTS) ||
        (co->co_flags & (CO_GENERATOR | CO_COROUTINE | CO_ASYNC_GENERATOR | CO_ITERABLE_COROUTINE))) return false;
    bool work = false;
    const bool ok = rt::for_each_bytecode<false>(co, [&](const rt::DecodedBc& ins) {
        const uint8_t b = ins.base_op;
        if (b == FOR_ITER || b == JUMP_BACKWARD || b == JUMP_BACKWARD_NO_INTERRUPT) { out_has_loop = work = true; }
        else if (b == BINARY_OP || b == BINARY_SLICE || b == STORE_SLICE || b == COMPARE_OP || b == CONTAINS_OP ||
                 b == UNARY_NEGATIVE || b == UNARY_NOT || b == UNARY_INVERT || b == CALL || b == CALL_KW ||
                 b == LOAD_ATTR || b == STORE_ATTR || b == LOAD_SUPER_ATTR || b == STORE_SUBSCR || b == DELETE_SUBSCR) work = true;
        else if (b == WITH_EXCEPT_START || b == PUSH_EXC_INFO || b == CHECK_EXC_MATCH || b == POP_EXCEPT ||
                 b == YIELD_VALUE || b == SEND || b == IMPORT_NAME ||
                 b == STORE_DEREF || b == DELETE_DEREF || b == CALL_FUNCTION_EX || b == SET_FUNCTION_ATTRIBUTE) return false;
        return true;
    });
    return ok && work;
}

bool build_mid_ssa(MidGraph& g, const ParamHints& hints, PyObject* const* sample_args, Py_ssize_t nargs) noexcept {
    if (!g.root_fn || !g.root_co || !g.arena) return false;
    MidSsaBuilder b(g, hints, sample_args, nargs);
    ArenaVec<StackSlot> entry_locals(*g.arena);
    if (!b.decode_and_discover_cfg()) return false;
    b.detect_local_dicts();
    if (!b.emit_entry_prologue(entry_locals) || !b.pre_analyze_block_joins(entry_locals) ||
        !b.lower_all_blocks(entry_locals) || !b.finalize_graph()) return false;
    if (g.unit) g.unit->has_loop = (g.has_loop != 0u || g.has_self_rec != 0u);
    return !g.oom();
}

void compute_rpo_order(const MidGraph& g, ArenaVec<BlockId>& out_rpo) noexcept {
    out_rpo.clear();
    const size_t nb = g.blocks.size();
    if (nb == 0u || !g.arena) return;
    ArenaVec<uint8_t> state(*g.arena);
    ArenaVec<BlockId> stk(*g.arena), post(*g.arena);
    if (!state.resize_zeroed(nb) || !stk.reserve(nb) || !post.reserve(nb) || !stk.push_back(g.entry_block)) return;
    while (!stk.empty()) {
        const BlockId b = stk.back();
        if (b >= nb) { stk.pop_back(); continue; }
        if (state[b] == 0u) {
            state[b] = 1u;
            const auto& blk = g.blocks[b];
            if (blk.succ1 != INVALID_BLOCK && blk.succ1 < nb && state[blk.succ1] == 0u) (void)stk.push_back(blk.succ1);
            if (blk.succ0 != INVALID_BLOCK && blk.succ0 < nb && state[blk.succ0] == 0u) (void)stk.push_back(blk.succ0);
        } else {
            stk.pop_back();
            if (state[b] == 1u) { state[b] = 2u; (void)post.push_back(b); }
        }
    }
    if (!out_rpo.reserve(post.size())) return;
    for (size_t i = post.size(); i-- > 0;) (void)out_rpo.push_back(post[i]);
}

bool make_post_entry_total(MidGraph& g) noexcept {
    const size_t nb = g.blocks.size();
    const size_t nv_orig = g.vals.size();
    if (nb == 0u || !g.arena) return false;
    CompileArena& arena = *g.arena;

    // 1. Ring-homomorphism bitmask non-overflow peephole:
    //    In Z -> Z/2^64Z, {+, -, *, unary -, &, |, ^, ~, << const[0..63]} commute with mod 2^64,
    //    so any expression feeding solely `& C` (0 <= C <= INT64_MAX) is bit-exact with wrapping 64-bit ALU!
    {
        ArenaVec<uint16_t> ucnt(arena);
        ArenaVec<uint16_t> msafe_cnt(arena);
        ArenaVec<uint8_t> msafe(arena);
        if (!ucnt.resize_zeroed(nv_orig) || !msafe_cnt.resize_zeroed(nv_orig) || !msafe.resize_zeroed(nv_orig)) return false;
        auto is_nonneg_ci64 = [&](ValId v, int64_t max_v) noexcept -> bool {
            if (v == INVALID_VAL || v >= nv_orig || (g.vals[v].flags & val_flags::VF_CONST_VAL) == 0u ||
                g.vals[v].rep != RepKind::Int64 || g.vals[v].extra_id >= g.const_i64_pool.size()) return false;
            const int64_t cv = g.const_i64_pool[g.vals[v].extra_id];
            return cv >= 0 && cv <= max_v;
        };
        for (BlockId b = 0u; b < nb; ++b) {
            const auto& blk = g.blocks[b];
            if ((blk.flags & block_flags::BF_DEAD) != 0u) continue;
            for (const auto& inst : g.block_insts(b)) {
                for_each_inst_use(g, inst, [&](ValId v) noexcept {
                    if (v < nv_orig && ucnt[v] < 0xFFFEu) ++ucnt[v];
                });
            }
            const uint32_t nea = static_cast<uint32_t>(blk.edge0_argc) + blk.edge1_argc;
            for (uint32_t k = 0; k < nea && blk.edge_arg_off + k < g.edge_args.size(); ++k) {
                const ValId ev = g.edge_args[blk.edge_arg_off + k];
                if (ev < nv_orig) ucnt[ev] = 0xFFFFu;
            }
        }
        bool mch = true;
        for (int pass = 0; mch && pass < 8; ++pass) {
            mch = false;
            std::fill(msafe_cnt.begin(), msafe_cnt.end(), uint16_t{0});
            for (BlockId b = 0u; b < nb; ++b) {
                if ((g.blocks[b].flags & block_flags::BF_DEAD) != 0u) continue;
                for (const auto& inst : g.block_insts(b)) {
                    if (inst.op == MidOp::BitAndI64) {
                        if (is_nonneg_ci64(inst.b, INT64_MAX) && inst.a < nv_orig) ++msafe_cnt[inst.a];
                        if (is_nonneg_ci64(inst.a, INT64_MAX) && inst.b < nv_orig) ++msafe_cnt[inst.b];
                        if (inst.dst < nv_orig && msafe[inst.dst]) {
                            if (inst.a < nv_orig && !is_nonneg_ci64(inst.b, INT64_MAX)) ++msafe_cnt[inst.a];
                            if (inst.b < nv_orig && !is_nonneg_ci64(inst.a, INT64_MAX)) ++msafe_cnt[inst.b];
                        }
                    } else if (inst.dst < nv_orig && msafe[inst.dst]) {
                        switch (inst.op) {
                            case MidOp::Copy: case MidOp::NegI64: case MidOp::NegI64Ovf: case MidOp::InvertI64:
                                if (inst.a < nv_orig) ++msafe_cnt[inst.a];
                                break;
                            case MidOp::AddI64: case MidOp::AddI64Ovf: case MidOp::SubI64: case MidOp::SubI64Ovf:
                            case MidOp::MulI64: case MidOp::MulI64Ovf: case MidOp::BitOrI64: case MidOp::BitXorI64:
                                if (inst.a < nv_orig) ++msafe_cnt[inst.a];
                                if (inst.b < nv_orig) ++msafe_cnt[inst.b];
                                break;
                            case MidOp::ShlI64: case MidOp::ShlI64Unchecked:
                                if (inst.a < nv_orig && is_nonneg_ci64(inst.b, 63)) ++msafe_cnt[inst.a];
                                break;
                            default: break;
                        }
                    }
                }
            }
            for (size_t v = 1u; v < nv_orig; ++v) {
                if (!msafe[v] && ucnt[v] > 0u && ucnt[v] < 0xFFFFu && msafe_cnt[v] == ucnt[v]) {
                    msafe[v] = 1u;
                    mch = true;
                }
            }
        }
        for (BlockId b = 0u; b < nb; ++b) {
            auto& blk = g.blocks[b];
            if ((blk.flags & block_flags::BF_DEAD) != 0u) continue;
            for (uint32_t k = 0; k < blk.inst_count; ++k) {
                MidInst& inst = g.insts[blk.inst_head + k];
                if (inst.dst >= nv_orig || !msafe[inst.dst]) continue;
                if (inst.op == MidOp::AddI64Ovf) inst.op = MidOp::AddI64;
                else if (inst.op == MidOp::SubI64Ovf) inst.op = MidOp::SubI64;
                else if (inst.op == MidOp::MulI64Ovf) inst.op = MidOp::MulI64;
                else if (inst.op == MidOp::NegI64Ovf) inst.op = MidOp::NegI64;
                else if (inst.op == MidOp::ShlI64 && is_nonneg_ci64(inst.b, 63)) inst.op = MidOp::ShlI64Unchecked;
            }
        }
    }

    // 2. Compute observable external side-effect reachability across CFG blocks.
    g.block_post_se.clear();
    ArenaVec<uint8_t> blk_gen(arena);
    if (!g.block_post_se.resize_zeroed(nb) || !blk_gen.resize_zeroed(nb)) return false;
    g.any_observable_side_effect = 0u;

    ArenaVec<uint8_t> loc_lst(arena), is_slice_v(arena);
    if (!loc_lst.resize_zeroed(nv_orig) || !is_slice_v.resize_zeroed(nv_orig)) return false;
    for (BlockId b = 0u; b < nb; ++b) {
        if ((g.blocks[b].flags & block_flags::BF_DEAD) != 0u) continue;
        for (const auto& inst : g.block_insts(b))
            if (inst.dst < nv_orig && (inst.op == MidOp::PyBuildSlice || g.type_of(inst.dst) == &PySlice_Type)) is_slice_v[inst.dst] = 1u;
    }
    for (int lp = 0; lp < 8; ++lp) {
        bool lch = false;
        for (BlockId b = 0u; b < nb; ++b) {
            if ((g.blocks[b].flags & block_flags::BF_DEAD) != 0u) continue;
            for (const auto& inst : g.block_insts(b)) {
                if (inst.dst == INVALID_VAL || inst.dst >= nv_orig) continue;
                uint8_t nl = loc_lst[inst.dst];
                if (inst.op == MidOp::PyBuildList || (inst.op == MidOp::CallNativeC && inst.sub_op == 5u) ||
                    (inst.op == MidOp::PyBinarySlice && inst.a < nv_orig && g.type_of(inst.a) == &PyList_Type) ||
                    (inst.op == MidOp::LoadSubscr && inst.a < nv_orig && loc_lst[inst.a] && inst.b < nv_orig && is_slice_v[inst.b])) nl = 1u;
                else if (inst.op == MidOp::Copy && inst.a < nv_orig) nl = loc_lst[inst.a];
                if (nl != loc_lst[inst.dst]) { loc_lst[inst.dst] = nl; lch = true; }
            }
        }
        for (BlockId b = 0u; b < nb; ++b) {
            const auto& blk = g.blocks[b];
            if ((blk.flags & block_flags::BF_DEAD) != 0u) continue;
            for (uint32_t si = 0; si < 2u; ++si) {
                const BlockId sc = (si == 0u) ? blk.succ0 : blk.succ1;
                if (sc == INVALID_BLOCK || sc >= nb) continue;
                const auto ps = g.block_param_span(sc), ea = g.edge_arg_span(b, si);
                for (size_t i = 0; i < ps.size() && i < ea.size(); ++i) {
                    if (ps[i] < nv_orig && ea[i] < nv_orig && loc_lst[ea[i]] && !loc_lst[ps[i]]) {
                        bool all_ok = true;
                        for (BlockId pb = 0u; pb < nb && all_ok; ++pb) {
                            if ((g.blocks[pb].flags & block_flags::BF_DEAD) != 0u) continue;
                            for (uint32_t psi = 0; psi < 2u; ++psi) {
                                if (((psi == 0u) ? g.blocks[pb].succ0 : g.blocks[pb].succ1) != sc) continue;
                                const auto pea = g.edge_arg_span(pb, psi);
                                if (i < pea.size() && (pea[i] >= nv_orig || !loc_lst[pea[i]])) all_ok = false;
                            }
                        }
                        if (all_ok) { loc_lst[ps[i]] = 1u; lch = true; }
                    }
                }
            }
        }
        if (!lch) break;
    }
    for (int ep = 0; ep < 4; ++ep) {
        for (BlockId b = 0u; b < nb; ++b) {
            if ((g.blocks[b].flags & block_flags::BF_DEAD) != 0u) continue;
            for (const auto& inst : g.block_insts(b)) {
                auto esc = [&](ValId v) noexcept { if (v < nv_orig) loc_lst[v] = 0u; };
                if (inst.op == MidOp::StoreAttrPic || inst.op == MidOp::StoreSlot) esc(inst.b);
                else if (inst.op == MidOp::StoreSubscr) esc(inst.c);
                else if (inst.op == MidOp::StoreListElem && (inst.a >= nv_orig || !loc_lst[inst.a])) esc(inst.c);
                else if (inst.op == MidOp::PyListAppend && (inst.a >= nv_orig || !loc_lst[inst.a])) esc(inst.b);
                else if (inst.op == MidOp::CallVectorcall || inst.op == MidOp::CallMethodPic || inst.op == MidOp::CallTablePoly) {
                    for_each_inst_use(g, inst, [&](ValId u) noexcept { esc(u); });
                }
            }
        }
    }
    auto is_loc_list_op = [&](const MidInst& inst) noexcept -> bool {
        if ((inst.op == MidOp::PyListAppend || inst.op == MidOp::StoreListElem) && inst.a < nv_orig && loc_lst[inst.a]) return true;
        if (inst.op == MidOp::LoadSubscr && inst.a < nv_orig && loc_lst[inst.a] && inst.b < nv_orig && is_slice_v[inst.b]) return true;
        if (inst.op == MidOp::PyStoreSlice && inst.b == 4u && inst.a + 3u < g.op_args.size()) {
            const ValId tgt = g.op_args[inst.a], src = g.op_args[inst.a + 3u];
            if (tgt < nv_orig && loc_lst[tgt] && src < nv_orig && (loc_lst[src] || g.type_of(src) == &PyList_Type)) return true;
        }
        return false;
    };
    bool has_non_self_se = false;
    for (BlockId b = 0u; b < nb && !has_non_self_se; ++b) {
        if ((g.blocks[b].flags & block_flags::BF_DEAD) != 0u) continue;
        for (const auto& inst : g.block_insts(b)) {
            if (inst.op != MidOp::CallSelfDirect && !is_pure_native_c(g, inst) && inst.op != MidOp::LocalDictIterNext &&
                !is_loc_list_op(inst) && mid_eff::has_observable_side_effect(mid_op_effects(inst.op))) { has_non_self_se = true; break; }
        }
    }
    auto is_local_only_se = [&](const MidInst& inst) noexcept -> bool {
        if ((inst.op == MidOp::CallSelfDirect && !has_non_self_se) || is_pure_native_c(g, inst) ||
            inst.op == MidOp::LocalDictIterNext || is_loc_list_op(inst)) return true;
        if ((inst.op == MidOp::LocalDictSet || inst.op == MidOp::LocalDictPop || inst.op == MidOp::LocalDictDel) &&
            (inst.sub_op == static_cast<uint8_t>(LocalDictKind::I64ToI64) ||
             inst.sub_op == static_cast<uint8_t>(LocalDictKind::PairI64ToI64))) {
            bool any_esc = false;
            for (const auto& ld : g.local_dicts) if (ld.escaped != 0u) any_esc = true;
            if (!any_esc) return true;
        }
        return false;
    };

    for (BlockId b = 0u; b < nb; ++b) {
        if ((g.blocks[b].flags & block_flags::BF_DEAD) != 0u) continue;
        for (const auto& inst : g.block_insts(b)) {
            if (!is_local_only_se(inst) && mid_eff::has_observable_side_effect(mid_op_effects(inst.op))) {
                blk_gen[b] = g.any_observable_side_effect = 1u;
                break;
            }
        }
    }
    if (g.any_observable_side_effect != 0u) {
        bool ch = true;
        for (int it = 0; ch && it < 64; ++it) {
            ch = false;
            for (BlockId b = 0u; b < nb; ++b) {
                if (!(g.block_post_se[b] | blk_gen[b])) continue;
                const auto& blk = g.blocks[b];
                auto prop = [&](BlockId s) noexcept {
                    if (s != INVALID_BLOCK && s < nb && g.block_post_se[s] == 0u) { g.block_post_se[s] = 1u; ch = true; }
                };
                prop(blk.succ0); prop(blk.succ1);
            }
        }
    } else {
        return true;
    }

    // 3. Make every post-side-effect operation total (zero post-SE bailouts!):
    //    - UnboxF64 -> sub_op = 1 (total PyFloat_AsDouble);
    //    - Unproven post-SE Int64 *Ovf / FloorDivI64 / ShlI64 / UnboxI64 / LoadSlot(sub_op=3)
    //      seed a `RepKind::TaggedVal` (`Smi63 | PyObject*`) SSA web!
    ArenaVec<uint8_t> tainted(arena);
    if (!tainted.resize_zeroed(nv_orig)) return false;
    bool any_tainted = false;

    for (BlockId b = 0u; b < nb; ++b) {
        auto& blk = g.blocks[b];
        if ((blk.flags & block_flags::BF_DEAD) != 0u) continue;
        bool cur_se = (g.block_post_se[b] != 0u);
        for (uint32_t k = 0; k < blk.inst_count; ++k) {
            MidInst& inst = g.insts[blk.inst_head + k];
            if (cur_se) {
                if (inst.op == MidOp::UnboxF64) {
                    inst.sub_op = 1u;
                } else if (inst.dst != INVALID_VAL && inst.dst < nv_orig && g.vals[inst.dst].rep == RepKind::Int64) {
                    switch (inst.op) {
                        case MidOp::AddI64Ovf: case MidOp::SubI64Ovf: case MidOp::MulI64Ovf:
                        case MidOp::NegI64Ovf: case MidOp::AbsI64Ovf: case MidOp::FloorDivI64:
                        case MidOp::ShlI64: case MidOp::UnboxI64:
                            tainted[inst.dst] = 1u; any_tainted = true;
                            break;
                        case MidOp::LoadSlot:
                            if (inst.sub_op == 3u) { tainted[inst.dst] = 1u; any_tainted = true; }
                            break;
                        default: break;
                    }
                }
            }
            if (!is_local_only_se(inst) && mid_eff::has_observable_side_effect(mid_op_effects(inst.op))) cur_se = true;
        }
    }
    if (!any_tainted) return true;

    // Forward-close the `TaggedVal` SSA web across Int64 ALU ops and Int64 block-arg joins.
    bool tch = true;
    while (tch) {
        tch = false;
        for (BlockId b = 0u; b < nb; ++b) {
            const auto& blk = g.blocks[b];
            if ((blk.flags & block_flags::BF_DEAD) != 0u) continue;
            for (const auto& inst : g.block_insts(b)) {
                if (inst.dst == INVALID_VAL || inst.dst >= nv_orig || tainted[inst.dst] ||
                    g.vals[inst.dst].rep != RepKind::Int64) continue;
                switch (inst.op) {
                    case MidOp::Copy:
                    case MidOp::AddI64: case MidOp::AddI64Ovf: case MidOp::SubI64: case MidOp::SubI64Ovf:
                    case MidOp::MulI64: case MidOp::MulI64Ovf: case MidOp::FloorDivI64: case MidOp::ModI64:
                    case MidOp::BitAndI64: case MidOp::BitOrI64: case MidOp::BitXorI64:
                    case MidOp::ShlI64: case MidOp::ShlI64Unchecked: case MidOp::SarI64: case MidOp::SarI64Unchecked:
                    case MidOp::NegI64: case MidOp::NegI64Ovf: case MidOp::AbsI64: case MidOp::AbsI64Ovf:
                    case MidOp::InvertI64: case MidOp::MinI64: case MidOp::MaxI64: {
                        const bool ta = (inst.a != INVALID_VAL && inst.a < nv_orig && tainted[inst.a]);
                        const bool tb = (inst.b != INVALID_VAL && inst.b < nv_orig && tainted[inst.b]);
                        if (ta || tb) { tainted[inst.dst] = 1u; tch = true; }
                        break;
                    }
                    default: break;
                }
            }
            for (uint32_t si = 0; si < 2u; ++si) {
                const BlockId succ = (si == 0u) ? blk.succ0 : blk.succ1;
                if (succ == INVALID_BLOCK || succ >= nb) continue;
                const auto ps = g.block_param_span(succ), ea = g.edge_arg_span(b, si);
                for (size_t i = 0; i < ps.size() && i < ea.size(); ++i) {
                    if (ps[i] < nv_orig && ea[i] < nv_orig && !tainted[ps[i]] && tainted[ea[i]] &&
                        g.vals[ps[i]].rep == RepKind::Int64) {
                        tainted[ps[i]] = 1u; tch = true;
                    }
                }
            }
        }
    }

    // If an unproven/arbitrary-precision `TaggedVal` flows into a fixed-width I64 LocalDict, rebuild once with PyDict.
    for (BlockId b = 0u; b < nb; ++b) {
        if ((g.blocks[b].flags & block_flags::BF_DEAD) != 0u) continue;
        for (const auto& inst : g.block_insts(b)) {
            if (inst.op == MidOp::LocalDictGet || inst.op == MidOp::LocalDictSet || inst.op == MidOp::LocalDictPop ||
                inst.op == MidOp::LocalDictContains || inst.op == MidOp::LocalDictDel) {
                const bool obj_val = (inst.sub_op == static_cast<uint8_t>(LocalDictKind::PairI64ToObj) ||
                                      inst.sub_op == static_cast<uint8_t>(LocalDictKind::I64ToObj));
                const uint32_t i64_argc = (inst.op == MidOp::LocalDictSet || inst.op == MidOp::LocalDictGet || inst.op == MidOp::LocalDictPop)
                    ? (obj_val ? (inst.c - 1u) : inst.c) : inst.c;
                for (uint32_t k = 0; k < i64_argc && inst.b + k < g.op_args.size(); ++k) {
                    const ValId av = g.op_args[inst.b + k];
                    if (av < nv_orig && tainted[av] && g.policy.allow_local_dicts) {
                        g.policy.allow_local_dicts = false;
                        return false;
                    }
                }
            }
        }
    }

    auto is_tainted = [&](ValId v) noexcept -> bool { return v != INVALID_VAL && v < nv_orig && tainted[v] != 0u; };
    for (size_t v = 1u; v < nv_orig; ++v) {
        if (tainted[v]) {
            g.vals[v].rep = RepKind::TaggedVal;
            g.vals[v].own = OwnKind::Owned;
            g.vals[v].flags = val_flags::VF_NON_NULL;
            g.vals[v].type_id = 0u;
        }
    }

    ArenaVec<MidInst> new_insts(arena);
    if (!new_insts.reserve(g.insts.size() + 32u)) return false;

    auto new_tv = [&]() noexcept -> ValId { return g.new_val(ValMeta{RepKind::TaggedVal, OwnKind::Owned, val_flags::VF_NON_NULL}); };
    auto new_obj = [&]() noexcept -> ValId { return g.new_val(ValMeta{RepKind::PyObj, OwnKind::Owned, val_flags::VF_NON_NULL}); };
    auto new_i64 = [&]() noexcept -> ValId { return g.new_val(ValMeta{RepKind::Int64, OwnKind::Unboxed}); };

    auto emit_to_tagged = [&](ValId v, uint16_t pc) noexcept -> ValId {
        if (v == INVALID_VAL) return INVALID_VAL;
        if (g.vals[v].rep == RepKind::TaggedVal) return v;
        if ((g.vals[v].flags & val_flags::VF_CONST_VAL) != 0u) {
            if (g.vals[v].rep == RepKind::Int64 && g.vals[v].extra_id < g.const_i64_pool.size()) {
                const int64_t cv = g.const_i64_pool[g.vals[v].extra_id];
                if (cv >= -(int64_t{1} << 62) && cv < (int64_t{1} << 62)) {
                    const int64_t smi = static_cast<int64_t>((static_cast<uint64_t>(cv) << 1) | 1ULL);
                    const uint16_t cid = static_cast<uint16_t>(g.add_const_i64(smi));
                    const ValId d = g.new_val(ValMeta{RepKind::TaggedVal, OwnKind::Immortal, val_flags::VF_NON_NULL});
                    (void)new_insts.push_back(MidInst{.op = MidOp::ConstI64, .bc_pc = pc, .dst = d, .imm = static_cast<int32_t>(cid)});
                    return d;
                }
            } else if (g.vals[v].rep == RepKind::PyObj && g.vals[v].extra_id < g.const_py_pool.size()) {
                PyObject* po = g.const_py_pool[g.vals[v].extra_id];
                if (po && PyLong_CheckExact(po)) {
                    int ovf = 0;
                    const long long cv = PyLong_AsLongLongAndOverflow(po, &ovf);
                    if (!ovf && cv >= -(1LL << 62) && cv < (1LL << 62)) {
                        const int64_t smi = static_cast<int64_t>((static_cast<uint64_t>(cv) << 1) | 1ULL);
                        const uint16_t cid = static_cast<uint16_t>(g.add_const_i64(smi));
                        const ValId d = g.new_val(ValMeta{RepKind::TaggedVal, OwnKind::Immortal, val_flags::VF_NON_NULL});
                        (void)new_insts.push_back(MidInst{.op = MidOp::ConstI64, .bc_pc = pc, .dst = d, .imm = static_cast<int32_t>(cid)});
                        return d;
                    }
                }
                if (po) {
                    const ValId d = g.new_val(ValMeta{RepKind::TaggedVal, OwnKind::Immortal, val_flags::VF_NON_NULL});
                    (void)new_insts.push_back(MidInst{.op = MidOp::ConstPyObj, .bc_pc = pc, .dst = d, .imm = static_cast<int32_t>(g.vals[v].extra_id)});
                    return d;
                }
            }
        }
        if (g.vals[v].rep == RepKind::Int64) {
            const ValId d = new_tv();
            (void)new_insts.push_back(MidInst{.op = MidOp::TagI64, .bc_pc = pc, .dst = d, .a = v});
            return d;
        }
        if (g.vals[v].rep == RepKind::Bool) {
            const ValId d = g.new_val(ValMeta{RepKind::TaggedVal, OwnKind::Immortal, val_flags::VF_NON_NULL});
            (void)new_insts.push_back(MidInst{.op = MidOp::BoxBool, .bc_pc = pc, .dst = d, .a = v});
            return d;
        }
        const ValId d = new_tv();
        (void)new_insts.push_back(MidInst{.op = MidOp::TagPyObj, .bc_pc = pc, .dst = d, .a = v});
        return d;
    };
    auto emit_box_tagged = [&](ValId v, uint16_t pc) noexcept -> ValId {
        const ValId d = new_obj();
        (void)new_insts.push_back(MidInst{.op = MidOp::BoxTagged, .bc_pc = pc, .dst = d, .a = v});
        return d;
    };
    auto emit_unbox_idx = [&](ValId v, uint16_t pc) noexcept -> ValId {
        const ValId d = new_i64();
        (void)new_insts.push_back(MidInst{.op = MidOp::UnboxIndexTotal, .bc_pc = pc, .dst = d, .a = v});
        return d;
    };

    for (BlockId b = 0u; b < nb; ++b) {
        auto& blk = g.blocks[b];
        if ((blk.flags & block_flags::BF_DEAD) != 0u) continue;
        const uint32_t nhead = static_cast<uint32_t>(new_insts.size());
        const auto ispan = g.block_insts(b);

        for (uint32_t ii = 0; ii < ispan.size(); ++ii) {
            MidInst inst = ispan[ii];
            const bool is_term = mid_op_is_terminator(inst.op);

            // Convert edge args before block terminator if representation crosses TaggedVal boundary!
            if (is_term) {
                for (uint32_t si = 0; si < 2u; ++si) {
                    const BlockId succ = (si == 0u) ? blk.succ0 : blk.succ1;
                    if (succ == INVALID_BLOCK || succ >= nb) continue;
                    const auto ps = g.block_param_span(succ);
                    const uint32_t eoff = blk.edge_arg_off + (si == 0u ? 0u : blk.edge0_argc);
                    const uint32_t eargc = (si == 0u) ? blk.edge0_argc : blk.edge1_argc;
                    for (uint32_t k = 0; k < eargc && k < ps.size() && eoff + k < g.edge_args.size(); ++k) {
                        const ValId pv = ps[k], av = g.edge_args[eoff + k];
                        if (pv == INVALID_VAL || av == INVALID_VAL) continue;
                        const RepKind prep = g.vals[pv].rep, arep = g.vals[av].rep;
                        if (prep == arep) continue;
                        if (prep == RepKind::TaggedVal) {
                            g.edge_args[eoff + k] = emit_to_tagged(av, inst.bc_pc);
                        } else if (arep == RepKind::TaggedVal) {
                            if (prep == RepKind::PyObj) g.edge_args[eoff + k] = emit_box_tagged(av, inst.bc_pc);
                            else if (prep == RepKind::Bool) {
                                const ValId bv = g.new_val(ValMeta{RepKind::Bool, OwnKind::Unboxed});
                                (void)new_insts.push_back(MidInst{.op = MidOp::ToBool, .bc_pc = inst.bc_pc, .dst = bv, .a = av});
                                g.edge_args[eoff + k] = bv;
                            } else if (prep == RepKind::Float64) {
                                const ValId bo = emit_box_tagged(av, inst.bc_pc);
                                const ValId fv = g.new_val(ValMeta{RepKind::Float64, OwnKind::Unboxed});
                                (void)new_insts.push_back(MidInst{.op = MidOp::UnboxF64, .sub_op = 1u, .bc_pc = inst.bc_pc, .dst = fv, .a = bo});
                                g.edge_args[eoff + k] = fv;
                            } else {
                                g.edge_args[eoff + k] = emit_unbox_idx(av, inst.bc_pc);
                            }
                        }
                    }
                }
            }

            if (is_tainted(inst.dst)) {
                if (inst.op == MidOp::UnboxI64) {
                    if (inst.a != INVALID_VAL && g.vals[inst.a].rep == RepKind::TaggedVal) {
                        inst.op = MidOp::Copy;
                    } else {
                        inst.op = MidOp::TagPyObj;
                    }
                } else if (inst.op == MidOp::LoadSlot && inst.sub_op == 3u) {
                    const ValId po = g.new_val(ValMeta{RepKind::PyObj, OwnKind::BorrowedHeap, val_flags::VF_NON_NULL});
                    (void)new_insts.push_back(MidInst{.op = MidOp::LoadSlot, .sub_op = 1u, .bc_pc = inst.bc_pc, .dst = po, .a = inst.a, .b = inst.b, .imm = inst.imm});
                    inst = MidInst{.op = MidOp::TagPyObj, .bc_pc = inst.bc_pc, .dst = inst.dst, .a = po};
                } else if (inst.op == MidOp::Copy) {
                    inst.a = emit_to_tagged(inst.a, inst.bc_pc);
                } else if (inst.op == MidOp::NegI64 || inst.op == MidOp::NegI64Ovf ||
                           inst.op == MidOp::InvertI64 || inst.op == MidOp::AbsI64 || inst.op == MidOp::AbsI64Ovf) {
                    const uint8_t ukind = (inst.op == MidOp::InvertI64) ? 1u : ((inst.op == MidOp::AbsI64 || inst.op == MidOp::AbsI64Ovf) ? 2u : 0u);
                    inst = MidInst{.op = MidOp::TaggedUnaryOp, .sub_op = ukind, .bc_pc = inst.bc_pc, .dst = inst.dst, .a = emit_to_tagged(inst.a, inst.bc_pc)};
                } else {
                    uint8_t bop = 0u;
                    switch (inst.op) {
                        case MidOp::AddI64: case MidOp::AddI64Ovf: bop = 0u; break;
                        case MidOp::BitAndI64: bop = 1u; break;
                        case MidOp::FloorDivI64: bop = 2u; break;
                        case MidOp::ShlI64: case MidOp::ShlI64Unchecked: bop = 3u; break;
                        case MidOp::MulI64: case MidOp::MulI64Ovf: bop = 5u; break;
                        case MidOp::ModI64: bop = 6u; break;
                        case MidOp::BitOrI64: bop = 7u; break;
                        case MidOp::SarI64: case MidOp::SarI64Unchecked: bop = 9u; break;
                        case MidOp::SubI64: case MidOp::SubI64Ovf: bop = 10u; break;
                        case MidOp::BitXorI64: bop = 12u; break;
                        case MidOp::MinI64: bop = 27u; break;
                        case MidOp::MaxI64: bop = 28u; break;
                        default: return false;
                    }
                    inst = MidInst{.op = MidOp::TaggedBinOp, .sub_op = bop, .bc_pc = inst.bc_pc, .dst = inst.dst,
                                   .a = emit_to_tagged(inst.a, inst.bc_pc), .b = emit_to_tagged(inst.b, inst.bc_pc)};
                }
                if (!new_insts.push_back(inst)) return false;
                continue;
            }

            // Non-tainted instruction consuming one or more tainted (`TaggedVal`) inputs:
            bool any_use_tainted = false;
            for_each_inst_use(g, inst, [&](ValId& u) noexcept { if (is_tainted(u)) any_use_tainted = true; });
            if (any_use_tainted) {
                if (inst.op == MidOp::BoxI64) {
                    inst.op = MidOp::BoxTagged;
                } else if (inst.op == MidOp::ToBoolPure) {
                    inst.op = MidOp::ToBool;
                } else if (inst.op == MidOp::CvtI64ToF64) {
                    inst.op = MidOp::UnboxF64; inst.sub_op = 1u; inst.a = emit_box_tagged(inst.a, inst.bc_pc);
                } else if (inst.op == MidOp::CmpI64) {
                    inst.op = MidOp::TaggedCmp;
                    inst.a = emit_to_tagged(inst.a, inst.bc_pc);
                    inst.b = emit_to_tagged(inst.b, inst.bc_pc);
                } else if (inst.op == MidOp::BranchCmpI64) {
                    const ValId cv = g.new_val(ValMeta{RepKind::Bool, OwnKind::Unboxed});
                    (void)new_insts.push_back(MidInst{.op = MidOp::TaggedCmp, .sub_op = inst.sub_op, .bc_pc = inst.bc_pc,
                                                      .dst = cv, .a = emit_to_tagged(inst.a, inst.bc_pc), .b = emit_to_tagged(inst.b, inst.bc_pc)});
                    inst = MidInst{.op = MidOp::BranchIf, .bc_pc = inst.bc_pc, .a = cv};
                } else if (inst.op == MidOp::PyBytearrayAppend && is_tainted(inst.b)) {
                    inst.sub_op = 1u;
                } else if (inst.op == MidOp::StoreAttrPic && inst.sub_op == 1u && is_tainted(inst.b)) {
                    inst.sub_op = 0u; inst.b = emit_box_tagged(inst.b, inst.bc_pc);
                } else if (inst.op == MidOp::StoreSlot && inst.sub_op == 3u && is_tainted(inst.b)) {
                    inst.sub_op = 1u; inst.b = emit_box_tagged(inst.b, inst.bc_pc);
                } else if (inst.op == MidOp::CallNativeC) {
                    for (uint32_t k = 0; k < inst.b && inst.a + k < g.op_args.size(); ++k) {
                        if (is_tainted(g.op_args[inst.a + k])) {
                            if (inst.sub_op == 8u && k == 0u) g.op_args[inst.a + k] = emit_box_tagged(g.op_args[inst.a + k], inst.bc_pc);
                            else g.op_args[inst.a + k] = emit_unbox_idx(g.op_args[inst.a + k], inst.bc_pc);
                        }
                    }
                } else {
                    for_each_inst_use(g, inst, [&](ValId& u) noexcept {
                        if (is_tainted(u)) u = emit_unbox_idx(u, inst.bc_pc);
                    });
                }
            }

            if (!new_insts.push_back(inst)) return false;
        }
        blk.inst_head = nhead;
        blk.inst_count = static_cast<uint32_t>(new_insts.size()) - nhead;
    }

    g.insts.clear();
    (void)g.insts.append(new_insts.span());
    return !g.oom();
}

void dump_mid_graph(const MidGraph& g, InspectPayload& out) {
    out.ssa_dump.clear(); out.ssa_insts.clear();
    char buf[160];
    for (BlockId b = 0u; b < g.blocks.size() && out.ssa_dump.size() < 256u; ++b) {
        const auto& blk = g.blocks[b];
        if ((blk.flags & block_flags::BF_DEAD) != 0u) continue;
        std::snprintf(buf, sizeof(buf), "B%u(params=%u, succ=%d,%d):", b, blk.param_count,
                      blk.succ0 == INVALID_BLOCK ? -1 : static_cast<int>(blk.succ0),
                      blk.succ1 == INVALID_BLOCK ? -1 : static_cast<int>(blk.succ1));
        out.ssa_dump.emplace_back(buf);
        for (const auto& inst : g.block_insts(b)) {
            if (out.ssa_dump.size() >= 256u) break;
            const std::string_view nm = mid_op_name(inst.op);
            std::snprintf(buf, sizeof(buf), "  v%u = %.*s(a=v%u, b=v%u, imm=%d)",
                          inst.dst, static_cast<int>(nm.size()), nm.data(), inst.a, inst.b, inst.imm);
            out.ssa_dump.emplace_back(buf);
            out.ssa_insts.push_back(FlatSsaInst{.dst = inst.dst, .lhs = inst.a, .rhs = inst.b, .py_line = g.line_for_pc(inst.bc_pc)});
        }
    }
}

} // namespace v16
