// SPDX-License-Identifier: MIT
#include "lift/py315.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <functional>
#include <new>
#include <opcode.h>
#include <structmember.h>
#include <vector>

#include "runtime/deopt_bridge.hpp"
#include "runtime/dispatch.hpp"
#include "runtime/island.hpp"
#include "runtime/manifest.hpp"
#include "stria/flat_map.hpp"
#include "substrate/prim/lower.hpp"
#include "substrate/prim/scalar_eval.hpp"
#include "substrate/prim/ssa_builder.hpp"
#include "substrate/prim/stepper.hpp"

namespace v16::py {
namespace {

struct BcInst {
    uint32_t        byte_off    = 0;
    uint32_t        next_off    = 0;
    uint32_t        arg         = 0;
    int32_t         lineno      = 1;
    uint8_t         raw_op      = 0;
    uint8_t         base_op     = 0;
    const uint16_t* cache_units = nullptr;
};

struct BcBlock {
    uint32_t              start_bc       = 0;
    uint32_t              end_bc         = 0;
    uint32_t              first_inst     = 0;
    uint32_t              end_inst       = 0;
    int32_t               entry_depth    = -1;
    int32_t               exc_keep_depth = 0;
    bool                  is_exc         = false;
    bool                  exc_push_lasti = false;
    bool                  in_exc_subcfg  = false;
    bool                  is_loop_hdr    = false;
    bool                  defer_seal     = false;
    std::vector<uint32_t> succs;
};

struct StreamBufBind {
    uint16_t      local_slot = UINT16_MAX;
    prim::val_rep elem_rep   = prim::val_rep::void_;
    bool          is_write   = false;
};

struct RangeLoopPlan {
    bool                       active        = false;
    uint32_t                   pre_bb        = UINT32_MAX;
    uint32_t                   hdr_bb        = UINT32_MAX;
    uint32_t                   body_bb       = UINT32_MAX;
    uint32_t                   exit_bb       = UINT32_MAX;
    uint32_t                   call_inst     = UINT32_MAX;
    uint32_t                   iter_inst     = UINT32_MAX;
    uint8_t                    range_argc    = 0;
    bool                       unit_pos_step = false;
    uint16_t                   cur_slot      = 0;
    uint16_t                   stop_slot     = 0;
    uint16_t                   step_slot     = 0;
    uint16_t                   idx_local     = UINT16_MAX;
    std::vector<StreamBufBind> streams;
};

struct CtorShapeInfo {
    PyTypeObject*              tp      = nullptr;
    PyFunctionObject*          init_fn = nullptr;
    std::vector<PyObject*>     field_names;
    std::vector<prim::val_rep> field_reps;
    PyObject*                  opt_def = nullptr;
};

/// Format a prim::val_rep enum value as its canonical IR identifier.
const char* val_rep_label(prim::val_rep r) noexcept {
    static constexpr const char* NAMES[16] = {
        "void_", "bool_", "i8", "u8", "i16", "u16", "i32", "u32",
        "i64", "u64", "f32", "f64", "obj_ref", "exact_acc", "span_view", "locked_tok",
    };
    const auto idx = static_cast<uint8_t>(r);
    return idx < 16u ? NAMES[idx] : "void_";
}

/// Return cached CPython 3.15 PyLong layout probe descriptor.
const prim::int_layout_desc& cached_int_layout() noexcept {
    static const prim::int_layout_desc d = probe_int_layout_desc();
    return d;
}

/// Return true when obj is an atomic, container-free built-in leaf.
bool is_atomic_const_obj(PyObject* obj) noexcept {
    return obj == Py_None || PyBool_Check(obj) || PyLong_CheckExact(obj) ||
           PyFloat_CheckExact(obj) || PyUnicode_CheckExact(obj) || PyBytes_CheckExact(obj);
}

/// Extract a signed 64-bit integer from an exact PyLongObject (excluding bool).
bool try_extract_exact_i64(PyObject* obj, int64_t& out_v) noexcept {
    if (obj == nullptr || !PyLong_CheckExact(obj) || PyBool_Check(obj)) return false;
    int ovf = 0;
    const long long v = PyLong_AsLongLongAndOverflow(obj, &ovf);
    if (ovf != 0 || (v == -1 && PyErr_Occurred())) return PyErr_Clear(), false;
    return out_v = static_cast<int64_t>(v), true;
}

int64_t trunc_f64_to_i64_leaf(double d) noexcept {
    if (!std::isfinite(d) || d <= -9223372036854775808.0 || d >= 9223372036854775808.0)
        return INT64_MIN;
    return static_cast<int64_t>(std::trunc(d));
}
double math_sin_leaf(double x) noexcept { return std::sin(x); }
double math_cos_leaf(double x) noexcept { return std::cos(x); }
double math_tan_leaf(double x) noexcept { return std::tan(x); }
double math_exp_leaf(double x) noexcept { return std::exp(x); }
double math_log_leaf(double x) noexcept { return std::log(x); }
double math_hypot_leaf(double x, double y) noexcept {
    return prim::eval_f64_libm(prim::scalar_op::f64_hypot, x, y).val.f64;
}
double math_atan2_leaf(double x, double y) noexcept { return std::atan2(x, y); }
double math_copysign_leaf(double x, double y) noexcept { return std::copysign(x, y); }

/// Register a watched dictionary binding dependency on ud and return its watch token.
uint32_t add_dict_dep(UnitRuntimeData& ud, PyObject* dict, PyObject* key, PyObject* exp) {
    for (size_t i = 0; i < ud.dict_deps.size(); ++i)
        if (ud.dict_deps[i].dict == dict && ud.dict_deps[i].key == key)
            return static_cast<uint32_t>(i);
    ud.pin_object(dict);
    ud.pin_object(key);
    if (exp != nullptr) ud.pin_object(exp);
    ud.dict_deps.push_back({dict, key, exp});
    return static_cast<uint32_t>(ud.dict_deps.size() - 1u);
}

/// Resolve a global or builtin binding and record dict watcher dependencies when ud != nullptr.
PyObject* resolve_watched_global(PyFunctionObject* fn, PyObject* name,
                                 UnitRuntimeData* ud, uint32_t* out_tok = nullptr) noexcept {
    if (fn == nullptr || name == nullptr || !PyUnicode_CheckExact(name)) return nullptr;
    PyObject* gdict = fn->func_globals;
    if (gdict == nullptr || !PyDict_CheckExact(gdict)) return nullptr;
    PyObject* gval = nullptr;
    if (dict_get_item_ref(gdict, name, &gval) < 0) return PyErr_Clear(), nullptr;
    if (gval != nullptr) {
        if (ud != nullptr) {
            const uint32_t tok = add_dict_dep(*ud, gdict, name, gval);
            if (out_tok != nullptr) *out_tok = tok;
        }
        return gval;
    }
    PyObject* bdict = fn->func_builtins;
    if (bdict == nullptr || !PyDict_CheckExact(bdict)) return nullptr;
    PyObject* bval = nullptr;
    if (dict_get_item_ref(bdict, name, &bval) < 0 || bval == nullptr) return PyErr_Clear(), nullptr;
    if (ud != nullptr) {
        (void)add_dict_dep(*ud, gdict, name, nullptr);
        const uint32_t tok = add_dict_dep(*ud, bdict, name, bval);
        if (out_tok != nullptr) *out_tok = tok;
    }
    return bval;
}

/// Ensure tp carries a non-zero version tag and register a watched type dependency on ud.
uint32_t add_type_dep(UnitRuntimeData& ud, PyTypeObject* tp, uint32_t& out_ver) {
    if (tp->tp_version_tag == 0u) (void)PyUnstable_Type_AssignVersionTag(tp);
    out_ver = tp->tp_version_tag;
    for (size_t i = 0; i < ud.type_deps.size(); ++i)
        if (ud.type_deps[i].tp == tp) return static_cast<uint32_t>(0x8000u | i);
    ud.pin_object(reinterpret_cast<PyObject*>(tp));
    ud.type_deps.push_back({tp, out_ver});
    return static_cast<uint32_t>(0x8000u | (ud.type_deps.size() - 1u));
}

bool opcode_jump_target(const BcInst& ins, uint32_t& out_target, bool& out_uncond) noexcept {
    out_uncond = false;
    switch (ins.base_op) {
        case JUMP_FORWARD:
            return out_uncond = true, out_target = ins.next_off + ins.arg * 2u, true;
        case JUMP_BACKWARD:
        case JUMP_BACKWARD_NO_INTERRUPT:
            if (ins.arg * 2u > ins.next_off) return false;
            return out_uncond = true, out_target = ins.next_off - ins.arg * 2u, true;
        case POP_JUMP_IF_FALSE:
        case POP_JUMP_IF_TRUE:
        case POP_JUMP_IF_NONE:
        case POP_JUMP_IF_NOT_NONE:
        case FOR_ITER:
            return out_target = ins.next_off + ins.arg * 2u, true;
        default:
            return false;
    }
}

bool opcode_stops_fallthrough(uint8_t base_op) noexcept {
    return base_op == RETURN_VALUE || base_op == RAISE_VARARGS || base_op == RERAISE ||
           base_op == JUMP_FORWARD || base_op == JUMP_BACKWARD ||
           base_op == JUMP_BACKWARD_NO_INTERRUPT;
}

bool is_supported_base_opcode(uint8_t op, uint32_t arg) noexcept {
    switch (op) {
        case RESUME: case NOP: case NOT_TAKEN: case POP_TOP: case END_FOR: case POP_ITER:
        case COPY: case SWAP: case PUSH_NULL:
        case LOAD_CONST: case LOAD_SMALL_INT: case LOAD_COMMON_CONSTANT:
        case LOAD_FAST: case LOAD_FAST_BORROW: case LOAD_FAST_CHECK: case LOAD_FAST_AND_CLEAR:
        case LOAD_FAST_LOAD_FAST: case LOAD_FAST_BORROW_LOAD_FAST_BORROW:
        case STORE_FAST: case STORE_FAST_LOAD_FAST: case STORE_FAST_STORE_FAST: case DELETE_FAST:
        case LOAD_GLOBAL: case STORE_GLOBAL: case DELETE_GLOBAL:
        case MAKE_CELL: case COPY_FREE_VARS:
        case LOAD_DEREF: case STORE_DEREF: case DELETE_DEREF:
        case LOAD_ATTR: case LOAD_SUPER_ATTR: case STORE_ATTR: case DELETE_ATTR:
        case BINARY_OP: case UNARY_NEGATIVE: case UNARY_INVERT: case UNARY_NOT: case TO_BOOL:
        case COMPARE_OP: case CONTAINS_OP: case IS_OP:
        case STORE_SUBSCR: case DELETE_SUBSCR: case BINARY_SLICE: case STORE_SLICE:
        case CALL: case CALL_KW: case CALL_FUNCTION_EX:
        case BUILD_TUPLE: case BUILD_LIST: case BUILD_SET: case BUILD_MAP:
        case BUILD_SLICE: case BUILD_STRING:
        case LIST_APPEND: case LIST_EXTEND: case SET_ADD: case SET_UPDATE:
        case MAP_ADD: case DICT_UPDATE: case DICT_MERGE:
        case UNPACK_SEQUENCE: case GET_ITER: case FOR_ITER:
        case JUMP_FORWARD: case JUMP_BACKWARD: case JUMP_BACKWARD_NO_INTERRUPT:
        case POP_JUMP_IF_FALSE: case POP_JUMP_IF_TRUE:
        case POP_JUMP_IF_NONE: case POP_JUMP_IF_NOT_NONE:
        case PUSH_EXC_INFO: case POP_EXCEPT: case CHECK_EXC_MATCH:
        case RAISE_VARARGS: case RERAISE: case WITH_EXCEPT_START:
        case FORMAT_SIMPLE: case FORMAT_WITH_SPEC: case CONVERT_VALUE:
        case MAKE_FUNCTION: case SET_FUNCTION_ATTRIBUTE:
        case IMPORT_NAME: case IMPORT_FROM:
        case RETURN_VALUE:
            return true;
        case LOAD_SPECIAL:      return arg <= 1u;
        case CALL_INTRINSIC_1:  return arg == 3u || arg == 5u || arg == 6u;
        default:                return false;
    }
}

bool decode_py315_bytecode(PyCodeObject* co, std::vector<BcInst>& out_insts,
                           PyObject*& out_bc_owner, prim::reject_reason& out_reject) {
    out_insts.clear();
    out_bc_owner = nullptr;
    out_reject = V16_REJECT_NONE;
    Py_ssize_t len = 0;
    const uint16_t* units = island::direct_code_units(co, len);
    if (units == nullptr) {
        out_bc_owner = PyCode_GetCode(co);
        if (out_bc_owner == nullptr || !PyBytes_Check(out_bc_owner)) {
            PyErr_Clear();
            return out_reject = V16_REJECT_UNSUPPORTED_OPCODE, false;
        }
        len   = PyBytes_GET_SIZE(out_bc_owner) / 2;
        units = reinterpret_cast<const uint16_t*>(PyBytes_AS_STRING(out_bc_owner));
    }
    if (len <= 0) return out_reject = V16_REJECT_UNSUPPORTED_OPCODE, false;

    island::line_cursor lcur{};
    island::init_line_cursor(co, lcur);
    int32_t cur_line = co->co_firstlineno > 0 ? co->co_firstlineno : 1;
    uint32_t ext_arg = 0u, ext_start = UINT32_MAX;
    for (Py_ssize_t i = 0; i < len;) {
        const auto byte_off = static_cast<uint32_t>(i * 2);
        const uint16_t word = units[i];
        const uint8_t raw_op = island::deinstrument_opcode(static_cast<uint8_t>(word & 0xFFu));
        const uint8_t base_op = island::base_opcode(raw_op);
        const uint32_t oparg = (base_op >= HAVE_ARGUMENT)
            ? ((ext_arg << 8u) | static_cast<uint32_t>((word >> 8u) & 0xFFu)) : 0u;
        if (base_op == EXTENDED_ARG) {
            if (ext_start == UINT32_MAX) ext_start = byte_off;
            ext_arg = oparg;
            ++i;
            continue;
        }
        const uint32_t start_off = (ext_start != UINT32_MAX) ? ext_start : byte_off;
        ext_arg = 0u;
        ext_start = UINT32_MAX;
        const uint8_t caches = (out_bc_owner == nullptr) ? island::inline_cache_units(raw_op) : 0u;
        if (i + 1 + caches > len || !is_supported_base_opcode(base_op, oparg))
            return out_reject = V16_REJECT_UNSUPPORTED_OPCODE, false;
        cur_line = island::advance_line_cursor(lcur, co, static_cast<int32_t>(byte_off), cur_line);
        const auto next_i = i + 1 + caches;
        out_insts.push_back(BcInst{
            start_off, static_cast<uint32_t>(next_i * 2), oparg, cur_line,
            raw_op, base_op, (caches > 0u) ? (units + i + 1) : nullptr});
        i = next_i;
    }
    return !out_insts.empty();
}

int32_t inst_stack_effect(const BcInst& ins, bool jump) noexcept {
    if (ins.base_op == COPY_FREE_VARS || ins.base_op == MAKE_CELL ||
        ins.base_op == RESUME || ins.base_op == NOP || ins.base_op == NOT_TAKEN) {
        return 0;
    }
    const int eff = PyCompile_OpcodeStackEffectWithJump(
        static_cast<int>(ins.base_op), static_cast<int>(ins.arg), jump ? 1 : 0);
    return (eff == PY_INVALID_STACK_EFFECT) ? INT32_MIN : static_cast<int32_t>(eff);
}

bool build_bc_cfg(PyCodeObject* co, const std::vector<BcInst>& insts,
                  std::vector<BcBlock>& out_blocks, std::vector<prim::exc_range>& out_exc) {
    out_blocks.clear();
    out_exc.clear();
    const auto n = static_cast<uint32_t>(insts.size());
    stria::flat_map<uint32_t, uint32_t> off_to_idx;
    for (uint32_t i = 0; i < n; ++i) off_to_idx[insts[i].byte_off] = i;

    std::vector<uint8_t> is_leader(n, 0u), is_hdr(n, 0u);
    is_leader[0] = 1u;
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t tgt_off = 0u;
        bool uncond = false;
        if (opcode_jump_target(insts[i], tgt_off, uncond)) {
            auto it = off_to_idx.find(tgt_off);
            if (it == off_to_idx.end()) return false;
            is_leader[it->second] = 1u;
            if (tgt_off <= insts[i].byte_off) is_hdr[it->second] = 1u;
            if (i + 1u < n) is_leader[i + 1u] = 1u;
        } else if (opcode_stops_fallthrough(insts[i].base_op) && i + 1u < n) {
            is_leader[i + 1u] = 1u;
        }
    }

    std::vector<prim::exc_range> raw_exc;
    if (co->co_exceptiontable != nullptr && PyBytes_Check(co->co_exceptiontable) &&
        decode_exception_table(co, raw_exc)) {
        for (const auto& er : raw_exc) {
            auto it = off_to_idx.find(er.handler_bb_id);
            if (it == off_to_idx.end()) return false;
            is_leader[it->second] = 1u;
            out_exc.push_back(er);
        }
    }

    std::vector<uint32_t> inst_to_bb(n, 0u);
    for (uint32_t i = 0; i < n; ++i) {
        if (is_leader[i]) {
            if (!out_blocks.empty()) {
                out_blocks.back().end_inst = i;
                out_blocks.back().end_bc   = insts[i].byte_off;
            }
            BcBlock blk{};
            blk.start_bc    = insts[i].byte_off;
            blk.first_inst  = i;
            blk.is_loop_hdr = (is_hdr[i] != 0u);
            blk.defer_seal  = blk.is_loop_hdr;
            out_blocks.push_back(std::move(blk));
        }
        inst_to_bb[i] = static_cast<uint32_t>(out_blocks.size() - 1u);
    }
    out_blocks.back().end_inst = n;
    out_blocks.back().end_bc   = insts.back().next_off;

    for (uint32_t b = 0; b < out_blocks.size(); ++b) {
        const BcInst& last = insts[out_blocks[b].end_inst - 1u];
        uint32_t tgt_off = 0u;
        bool uncond = false;
        auto add_succ = [&](uint32_t sb) {
            auto& sc = out_blocks[b].succs;
            if (std::find(sc.begin(), sc.end(), sb) == sc.end()) sc.push_back(sb);
        };
        if (opcode_jump_target(last, tgt_off, uncond)) {
            add_succ(inst_to_bb[off_to_idx[tgt_off]]);
            if (!uncond && b + 1u < out_blocks.size()) add_succ(b + 1u);
        } else if (!opcode_stops_fallthrough(last.base_op) && b + 1u < out_blocks.size()) {
            add_succ(b + 1u);
        }
    }

    for (auto& er : out_exc) {
        const uint32_t hb = inst_to_bb[off_to_idx[er.handler_bb_id]];
        er.handler_bb_id = hb;
        out_blocks[hb].is_exc = true;
        out_blocks[hb].exc_push_lasti = (er.push_lasti != 0u);
        out_blocks[hb].exc_keep_depth = static_cast<int32_t>(er.stack_depth);
        if (er.end_bc_offset > out_blocks[hb].start_bc) out_blocks[hb].defer_seal = true;
        const int32_t hd = static_cast<int32_t>(er.stack_depth) + (er.push_lasti ? 2 : 1);
        if (out_blocks[hb].entry_depth >= 0 && out_blocks[hb].entry_depth != hd) return false;
        out_blocks[hb].entry_depth = hd;
    }

    out_blocks[0].entry_depth = 0;
    std::vector<uint32_t> work = {0u};
    for (const auto& er : out_exc) work.push_back(er.handler_bb_id);
    while (!work.empty()) {
        const uint32_t b = work.back();
        work.pop_back();
        int32_t d = out_blocks[b].entry_depth;
        if (d < 0) continue;
        for (uint32_t i = out_blocks[b].first_inst; i + 1u < out_blocks[b].end_inst; ++i) {
            const int32_t delta = inst_stack_effect(insts[i], false);
            if (delta == INT32_MIN || (d += delta) < 0 || d > 60) return false;
        }
        const BcInst& last = insts[out_blocks[b].end_inst - 1u];
        uint32_t tgt_off = 0u;
        bool uncond = false;
        auto prop = [&](uint32_t sb, int32_t nd) -> bool {
            if (nd < 0 || nd > 60 || sb >= out_blocks.size()) return false;
            if (out_blocks[sb].entry_depth < 0)
                return out_blocks[sb].entry_depth = nd, work.push_back(sb), true;
            return out_blocks[sb].entry_depth == nd;
        };
        if (opcode_jump_target(last, tgt_off, uncond)) {
            const int32_t jd = inst_stack_effect(last, true);
            if (jd == INT32_MIN || !prop(inst_to_bb[off_to_idx[tgt_off]], d + jd)) return false;
            if (!uncond && b + 1u < out_blocks.size()) {
                const int32_t fd = inst_stack_effect(last, false);
                if (fd == INT32_MIN || !prop(b + 1u, d + fd)) return false;
            }
        } else {
            const int32_t fd = inst_stack_effect(last, false);
            if (fd == INT32_MIN || d + fd < 0) return false;
            if (!opcode_stops_fallthrough(last.base_op) && b + 1u < out_blocks.size() &&
                !prop(b + 1u, d + fd)) {
                return false;
            }
        }
    }

    std::vector<uint8_t> norm_reach(out_blocks.size(), 0u);
    norm_reach[0] = 1u;
    std::vector<uint32_t> rq = {0u};
    while (!rq.empty()) {
        const uint32_t cb = rq.back();
        rq.pop_back();
        for (uint32_t s : out_blocks[cb].succs) {
            if (s < out_blocks.size() && !out_blocks[s].is_exc && norm_reach[s] == 0u)
                norm_reach[s] = 1u, rq.push_back(s);
        }
    }
    for (uint32_t b = 0; b < out_blocks.size(); ++b) {
        if (out_blocks[b].entry_depth < 0) out_blocks[b].entry_depth = 0;
        out_blocks[b].in_exc_subcfg = (norm_reach[b] == 0u);
    }
    return true;
}

bool analyze_simple_ctor(PyTypeObject* tp, CtorShapeInfo& out) noexcept {
    if (tp == nullptr || !PyType_Check(reinterpret_cast<PyObject*>(tp)) ||
        !(tp->tp_flags & Py_TPFLAGS_HEAPTYPE) ||
        tp->tp_alloc != PyType_GenericAlloc || tp->tp_new != PyBaseObject_Type.tp_new ||
        Py_TYPE(tp)->tp_call != PyType_Type.tp_call ||
        tp->tp_setattro != PyObject_GenericSetAttr ||
        tp->tp_getattro != PyObject_GenericGetAttr || tp->tp_dictoffset < 0) {
        return false;
    }
    if (tp->tp_dict != nullptr && PyDict_Check(tp->tp_dict)) {
        Py_ssize_t pos = 0;
        PyObject *k = nullptr, *v = nullptr;
        while (PyDict_Next(tp->tp_dict, &pos, &k, &v)) {
            if (!PyUnicode_Check(k)) continue;
            const char* knm = PyUnicode_AsUTF8(k);
            if (!knm || (knm[0] == '_' && knm[1] == '_')) continue;
            if (Py_TYPE(v)->tp_descr_set != nullptr && Py_TYPE(v) != &PyMemberDescr_Type)
                return false;
        }
    }
    PyObject* init_o = PyObject_GetAttrString(reinterpret_cast<PyObject*>(tp), "__init__");
    if (init_o == nullptr) return PyErr_Clear(), false;
    if (tp->tp_version_tag == 0u && !PyUnstable_Type_AssignVersionTag(tp))
        return Py_DECREF(init_o), false;
    if (!PyFunction_Check(init_o)) return Py_DECREF(init_o), false;
    auto* init_fn = reinterpret_cast<PyFunctionObject*>(init_o);
    auto* co = reinterpret_cast<PyCodeObject*>(init_fn->func_code);
    if (co == nullptr || co->co_argcount < 2 || co->co_argcount > 8 ||
        co->co_kwonlyargcount != 0 ||
        (co->co_flags & (CO_VARARGS | CO_VARKEYWORDS | CO_GENERATOR | CO_COROUTINE)) != 0 ||
        co->co_nfreevars != 0 || co->co_ncellvars != 0) {
        return Py_DECREF(init_o), false;
    }
    std::vector<BcInst> insts;
    PyObject* bc_owner = nullptr;
    prim::reject_reason rj = V16_REJECT_NONE;
    const bool ok_bc = decode_py315_bytecode(co, insts, bc_owner, rj);
    Py_XDECREF(bc_owner);
    if (!ok_bc) return Py_DECREF(init_o), false;

    std::vector<int> stk;
    std::vector<PyObject*> assigned(static_cast<size_t>(co->co_argcount - 1), nullptr);
    for (const auto& ins : insts) {
        const uint8_t op = ins.base_op;
        if (op == RESUME || op == NOP || op == NOT_TAKEN) continue;
        if (op == LOAD_FAST || op == LOAD_FAST_BORROW) stk.push_back(static_cast<int>(ins.arg));
        else if (op == LOAD_FAST_LOAD_FAST || op == LOAD_FAST_BORROW_LOAD_FAST_BORROW) {
            stk.push_back(static_cast<int>(ins.arg >> 4u));
            stk.push_back(static_cast<int>(ins.arg & 15u));
        } else if (op == SWAP) {
            if (stk.size() < ins.arg || ins.arg < 2u) return Py_DECREF(init_o), false;
            std::swap(stk.back(), stk[stk.size() - ins.arg]);
        } else if (op == STORE_ATTR) {
            if (stk.size() < 2u) return Py_DECREF(init_o), false;
            const int obj_i = stk.back(); stk.pop_back();
            const int val_i = stk.back(); stk.pop_back();
            if (obj_i != 0 || val_i < 1 || val_i >= co->co_argcount ||
                assigned[static_cast<size_t>(val_i - 1)] != nullptr ||
                static_cast<Py_ssize_t>(ins.arg) >= PyTuple_GET_SIZE(co->co_names)) {
                return Py_DECREF(init_o), false;
            }
            assigned[static_cast<size_t>(val_i - 1)] = PyTuple_GET_ITEM(co->co_names, ins.arg);
        } else if ((op == LOAD_CONST &&
                    static_cast<Py_ssize_t>(ins.arg) < PyTuple_GET_SIZE(co->co_consts) &&
                    PyTuple_GET_ITEM(co->co_consts, ins.arg) == Py_None) ||
                   (op == LOAD_COMMON_CONSTANT && ins.arg == 7u)) {
            stk.push_back(-1);
        } else if (op == RETURN_VALUE) {
            if (stk.size() != 1u || stk.back() != -1) return Py_DECREF(init_o), false;
        } else {
            return Py_DECREF(init_o), false;
        }
    }
    for (PyObject* nm : assigned) if (nm == nullptr) return Py_DECREF(init_o), false;
    PyObject* defs = init_fn->func_defaults;
    PyObject* def0 = nullptr;
    if (defs != nullptr) {
        if (!PyTuple_Check(defs) || PyTuple_GET_SIZE(defs) > 1) return Py_DECREF(init_o), false;
        if (PyTuple_GET_SIZE(defs) == 1) {
            def0 = PyTuple_GET_ITEM(defs, 0);
            if (!is_atomic_const_obj(def0)) return Py_DECREF(init_o), false;
        }
    }
    out.tp          = tp;
    out.init_fn     = init_fn;
    out.field_names = std::move(assigned);
    out.opt_def     = def0;
    return true;
}

uint32_t add_host_op(UnitRuntimeData& ud, HostOpKind kind, prim::val_rep out_rep,
                     int32_t imm0 = 0, int32_t imm1 = 0,
                     PyObject* obj0 = nullptr, PyObject* obj1 = nullptr,
                     bool steals_refs = false, uint32_t obj_mask = 0xFFFFFFFFu,
                     uint8_t catch_mode = 0u, uint32_t bc_off = 0u) {
    if (obj0 != nullptr) ud.pin_object(obj0);
    if (obj1 != nullptr) ud.pin_object(obj1);
    ud.host_ops.push_back(HostOpDesc{
        kind, out_rep, steals_refs, catch_mode, bc_off, obj_mask, imm0, imm1, obj0, obj1});
    return K_HOST_OP_BASE + static_cast<uint32_t>(ud.host_ops.size() - 1u);
}

prim::val<prim::obj_ref> emit_py_const(prim::graph_builder& gb, UnitRuntimeData& ud,
                                       PyObject* obj) {
    ud.pin_object(obj);
    const auto bk = (obj == nullptr || _Py_IsImmortal(obj))
        ? prim::borrow_kind::pinned_const : prim::borrow_kind::call_arg;
    const auto v = gb.constant<prim::obj_ref>(
        prim::obj_ref{reinterpret_cast<uint64_t>(obj)}, bk);
    if (v.id < gb.graph().nodes.size() && is_atomic_const_obj(obj))
        gb.graph().nodes[v.id].policy |= prim::MEM_PROVEN_ATOMIC_LEAF;
    return v;
}

/// Inspect call operands to decide whether CALL_STEALS_ARG_REFS is needed and build StealGuard mask.
void compute_steal_plan(const prim::prim_graph& g, bool want_steal, HostOpKind kind,
                        std::span<const prim::val<prim::any_rep>> args,
                        bool& out_steal, uint32_t& out_mask) noexcept {
    out_steal = false;
    out_mask = 0u;
    if (!want_steal) return;
    bool any_owned = (kind == HostOpKind::DropRef);
    for (size_t i = 0; i < args.size() && i < 32u; ++i) {
        uint32_t id = args[i].id;
        while (id < g.nodes.size() &&
               static_cast<prim::prim_op>(g.nodes[id].op) == prim::prim_op::borrow_pin &&
               g.nodes[id].lhs < g.nodes.size()) {
            id = g.nodes[id].lhs;
        }
        if (id >= g.nodes.size() || g.nodes[id].rep != prim::val_rep::obj_ref) continue;
        const auto& n = g.nodes[id];
        const bool is_c = static_cast<prim::prim_op>(n.op) == prim::prim_op::constant;
        const bool is_borrowed = is_c && prim::node_borrow_kind(n) != prim::borrow_kind::none;
        if (!is_borrowed) {
            out_mask |= (1u << i);
            any_owned = true;
        }
    }
    out_steal = any_owned;
}

uint16_t ensure_field_desc(UnitRuntimeData& ud, int32_t byte_offset, uint8_t byte_width,
                           uint8_t alias_domain = 0u) {
    for (size_t i = 0; i < ud.fields.size(); ++i) {
        const auto& f = ud.fields[i];
        if (f.byte_offset == byte_offset && f.byte_width == byte_width &&
            f.alias_domain == alias_domain) {
            return static_cast<uint16_t>(i);
        }
    }
    ud.fields.push_back(prim::field_desc{byte_offset, byte_width, alias_domain, 0u, 0u});
    return static_cast<uint16_t>(ud.fields.size() - 1u);
}

template <typename Fn>
auto dispatch_pep3118_rep(prim::val_rep r, Fn&& fn) {
    switch (r) {
        case prim::val_rep::i8:  return fn.template operator()<int8_t>();
        case prim::val_rep::u8:  return fn.template operator()<uint8_t>();
        case prim::val_rep::i16: return fn.template operator()<int16_t>();
        case prim::val_rep::u16: return fn.template operator()<uint16_t>();
        case prim::val_rep::i32: return fn.template operator()<int32_t>();
        case prim::val_rep::u32: return fn.template operator()<uint32_t>();
        case prim::val_rep::i64: return fn.template operator()<int64_t>();
        case prim::val_rep::u64: return fn.template operator()<uint64_t>();
        case prim::val_rep::f32: return fn.template operator()<float>();
        default:                 return fn.template operator()<double>();
    }
}

/// Encode argument representations and specialization salt into a 4-slot sig_key.
prim::sig_key make_unit_sig_key(const prim::val_rep* reps, uint8_t arity,
                                bool specialized, uint16_t extra_h = 0u) noexcept {
    prim::sig_key k{};
    k.arity = arity;
    k.call_flags = specialized ? 1u : 0u;
    for (uint8_t i = 0; i < std::min<uint8_t>(arity, 8u); ++i)
        k.first8_reps |= (static_cast<uint32_t>(reps[i]) & 0xFu) << (i * 4u);
    uint16_t h = extra_h;
    for (uint8_t i = 8u; i < arity; ++i)
        h = static_cast<uint16_t>(((h ? h : 0x811Cu) ^ static_cast<uint8_t>(reps[i])) * 0x0101u);
    k.overflow_hash = h;
    return k;
}

/// Emit any non-terminator CPython 3.15 opcode in boxed C-API form (shared by hot and cold paths).
template <typename Hooks>
bool emit_boxed_nonterm_inst(const BcInst& ins, Hooks& h) {
    using namespace host_sub;
    auto& gb = *h.gb;
    auto& ud = *h.ud;
    PyCodeObject* co = h.co;
    const uint8_t op = ins.base_op;
    const uint32_t arg = ins.arg;
    auto mark_steal = [&](uint32_t nid, bool st) {
        if (st && nid < gb.graph().nodes.size())
            gb.graph().nodes[nid].policy |= prim::CALL_STEALS_ARG_REFS;
    };
    auto null_c = [&]() {
        return gb.template constant<prim::obj_ref>(prim::obj_ref{0ULL}, prim::borrow_kind::pinned_const);
    };
    auto call_obj_sp = [&](HostOpKind k, int32_t i0, int32_t i1, PyObject* o0, PyObject* o1,
                           std::span<const prim::val<prim::any_rep>> sp,
                           bool can_catch = true, bool allow_steal = true) {
        bool st = false; uint32_t msk = 0u;
        compute_steal_plan(gb.graph(), allow_steal && h.steals_refs, k, sp, st, msk);
        const bool ct = can_catch && h.has_exc_handler();
        const uint16_t cp = h.next_cp();
        const uint32_t hid = add_host_op(
            ud, k, prim::val_rep::obj_ref, i0, i1, o0, o1, st, msk, ct ? 1u : 0u, ins.byte_off);
        const auto r = gb.template call_direct<prim::obj_ref>(hid, sp, cp);
        mark_steal(r.id, st);
        if (ct) h.branch_on_exc(gb.compare(prim::cmp_pred::ne, r, null_c()), r.id);
        return r;
    };
    auto call_obj = [&](HostOpKind k, int32_t i0, int32_t i1, PyObject* o0, PyObject* o1,
                        std::initializer_list<prim::val<prim::any_rep>> as,
                        bool can_catch = true, bool allow_steal = true) {
        return call_obj_sp(k, i0, i1, o0, o1, {as.begin(), as.size()}, can_catch, allow_steal);
    };
    auto call_void = [&](HostOpKind k, int32_t i0, int32_t i1, PyObject* o0, PyObject* o1,
                         std::initializer_list<prim::val<prim::any_rep>> as,
                         bool can_catch = true) {
        std::span<const prim::val<prim::any_rep>> sp{as.begin(), as.size()};
        bool st = false; uint32_t msk = 0u;
        compute_steal_plan(gb.graph(), h.steals_refs, k, sp, st, msk);
        const bool ct = can_catch && h.has_exc_handler();
        const uint16_t cp = h.next_cp();
        if (ct) {
            const uint32_t hid = add_host_op(
                ud, k, prim::val_rep::bool_, i0, i1, o0, o1, st, msk, 2u, ins.byte_off);
            const auto r = gb.template call_direct<bool>(hid, sp, cp);
            mark_steal(r.id, st);
            h.branch_on_exc(r);
        } else {
            const uint32_t hid = add_host_op(ud, k, prim::val_rep::void_, i0, i1, o0, o1, st, msk);
            const auto r = gb.template call_direct<void>(hid, sp, cp);
            mark_steal(r.id, st);
        }
    };
    auto call_bool = [&](HostOpKind k, int32_t i0, int32_t i1, PyObject* o0, PyObject* o1,
                         std::initializer_list<prim::val<prim::any_rep>> as) {
        std::span<const prim::val<prim::any_rep>> sp{as.begin(), as.size()};
        bool st = false; uint32_t msk = 0u;
        compute_steal_plan(gb.graph(), h.steals_refs, k, sp, st, msk);
        const uint16_t cp = h.next_cp();
        if (h.has_exc_handler()) {
            const uint32_t hid = add_host_op(
                ud, k, prim::val_rep::i64, i0, i1, o0, o1, st, msk, 3u, ins.byte_off);
            const auto r = gb.template call_direct<int64_t>(hid, sp, cp);
            mark_steal(r.id, st);
            h.branch_on_exc(gb.compare(prim::cmp_pred::ge, r, gb.template constant<int64_t>(0)));
            return gb.compare(prim::cmp_pred::ne, r, gb.template constant<int64_t>(0));
        }
        const uint32_t hid = add_host_op(ud, k, prim::val_rep::bool_, i0, i1, o0, o1, st, msk);
        const auto r = gb.template call_direct<bool>(hid, sp, cp);
        mark_steal(r.id, st);
        return r;
    };

    switch (op) {
        case RESUME: case NOP: case NOT_TAKEN: return true;
        case POP_TOP: case END_FOR: h.discard_top(); return true;
        case POP_ITER: h.discard_top(); h.discard_top(); return true;
        case PUSH_NULL: h.push_obj(null_c()); return true;
        case COPY:
            if (arg == 0u) return false;
            h.push_obj(h.peek_obj(arg - 1u));
            return true;
        case SWAP:
            if (arg < 2u) return false;
            h.swap_top(arg);
            return true;
        case LOAD_CONST:
            if (static_cast<Py_ssize_t>(arg) >= PyTuple_GET_SIZE(co->co_consts)) return false;
            h.push_obj(emit_py_const(gb, ud, PyTuple_GET_ITEM(co->co_consts, arg)));
            return true;
        case LOAD_SMALL_INT: {
            PyObject* o = PyLong_FromUnsignedLong(arg);
            if (!o) return false;
            h.push_obj(emit_py_const(gb, ud, o));
            Py_DECREF(o);
            return true;
        }
        case LOAD_COMMON_CONSTANT: {
            PyObject* o = island::load_common_constant(arg);
            if (!o) return false;
            h.push_obj(emit_py_const(gb, ud, o));
            Py_DECREF(o);
            return true;
        }
        case LOAD_FAST: case LOAD_FAST_BORROW:
            h.push_obj(h.load_local(static_cast<uint16_t>(arg), false, false));
            return true;
        case LOAD_FAST_CHECK:
            h.push_obj(h.load_local(static_cast<uint16_t>(arg), true, false));
            return true;
        case LOAD_FAST_AND_CLEAR:
            h.push_obj(h.load_local(static_cast<uint16_t>(arg), false, true));
            return true;
        case LOAD_FAST_LOAD_FAST: case LOAD_FAST_BORROW_LOAD_FAST_BORROW:
            h.push_obj(h.load_local(static_cast<uint16_t>(arg >> 4u), false, false));
            h.push_obj(h.load_local(static_cast<uint16_t>(arg & 15u), false, false));
            return true;
        case STORE_FAST:
            h.store_local(static_cast<uint16_t>(arg), h.pop_obj());
            return true;
        case STORE_FAST_LOAD_FAST:
            h.store_local(static_cast<uint16_t>(arg >> 4u), h.pop_obj());
            h.push_obj(h.load_local(static_cast<uint16_t>(arg & 15u), false, false));
            return true;
        case STORE_FAST_STORE_FAST: {
            const auto v0 = h.pop_obj();
            const auto v1 = h.pop_obj();
            h.store_local(static_cast<uint16_t>(arg >> 4u), v0);
            h.store_local(static_cast<uint16_t>(arg & 15u), v1);
            return true;
        }
        case DELETE_FAST:
            h.del_local(static_cast<uint16_t>(arg));
            return true;
        case LOAD_GLOBAL: {
            const auto ni = static_cast<Py_ssize_t>(arg >> 1u);
            if (ni >= PyTuple_GET_SIZE(co->co_names)) return false;
            PyObject* nm = PyTuple_GET_ITEM(co->co_names, ni);
            h.push_obj(call_obj(HostOpKind::Global, GLOBAL_LOAD, 0, nm, nullptr, {}));
            if ((arg & 1u) != 0u) h.push_obj(null_c());
            return true;
        }
        case STORE_GLOBAL: {
            if (static_cast<Py_ssize_t>(arg) >= PyTuple_GET_SIZE(co->co_names)) return false;
            const auto v = h.pop_obj();
            call_void(HostOpKind::Global, GLOBAL_STORE, 0, PyTuple_GET_ITEM(co->co_names, arg), nullptr, {{v.id}});
            return true;
        }
        case DELETE_GLOBAL:
            if (static_cast<Py_ssize_t>(arg) >= PyTuple_GET_SIZE(co->co_names)) return false;
            call_void(HostOpKind::Global, GLOBAL_DEL, 0, PyTuple_GET_ITEM(co->co_names, arg), nullptr, {});
            return true;
        case MAKE_CELL: {
            const auto sl = static_cast<uint16_t>(arg);
            if (sl < static_cast<uint16_t>(co->co_argcount)) {
                const auto cur = h.load_local(sl, false, false);
                h.store_local(sl, call_obj(HostOpKind::Cell, CELL_NEW, 0, nullptr, nullptr, {{cur.id}}));
            } else {
                const auto z = null_c();
                h.store_local(sl, call_obj(HostOpKind::Cell, CELL_NEW, 0, nullptr, nullptr, {{z.id}}));
            }
            return true;
        }
        case COPY_FREE_VARS: {
            const int base = co->co_nlocalsplus - co->co_nfreevars;
            for (uint32_t k = 0; k < arg; ++k) {
                h.store_local(static_cast<uint16_t>(base + static_cast<int>(k)),
                              call_obj(HostOpKind::Cell, CELL_REF, static_cast<int32_t>(k), nullptr, nullptr, {}));
            }
            return true;
        }
        case LOAD_DEREF: {
            const auto sl = static_cast<uint16_t>(arg);
            const int free_idx = static_cast<int>(arg) - (co->co_nlocalsplus - co->co_nfreevars);
            PyObject* fnm = (free_idx >= 0 && co->co_localsplusnames &&
                             static_cast<Py_ssize_t>(arg) < PyTuple_GET_SIZE(co->co_localsplusnames))
                ? PyTuple_GET_ITEM(co->co_localsplusnames, arg) : nullptr;
            const auto c = h.load_local(sl, false, false);
            h.push_obj(call_obj(HostOpKind::Cell, CELL_LOAD, free_idx, fnm, nullptr, {{c.id}}));
            return true;
        }
        case STORE_DEREF: {
            const auto v = h.pop_obj();
            const auto sl = static_cast<uint16_t>(arg);
            const int free_idx = static_cast<int>(arg) - (co->co_nlocalsplus - co->co_nfreevars);
            const auto c = h.load_local(sl, false, false);
            call_void(HostOpKind::Cell, CELL_STORE, free_idx, nullptr, nullptr, {{c.id}, {v.id}});
            return true;
        }
        case DELETE_DEREF: {
            const auto sl = static_cast<uint16_t>(arg);
            const int free_idx = static_cast<int>(arg) - (co->co_nlocalsplus - co->co_nfreevars);
            const auto c = h.load_local(sl, false, false);
            call_void(HostOpKind::Cell, CELL_DEL, free_idx, nullptr, nullptr, {{c.id}});
            return true;
        }
        case LOAD_ATTR: {
            const auto ni = static_cast<Py_ssize_t>(arg >> 1u);
            if (ni >= PyTuple_GET_SIZE(co->co_names)) return false;
            const auto o = h.pop_obj();
            h.push_obj(call_obj(HostOpKind::Attr, ATTR_GET, 0, PyTuple_GET_ITEM(co->co_names, ni), nullptr, {{o.id}}));
            if ((arg & 1u) != 0u) h.push_obj(null_c());
            return true;
        }
        case LOAD_SUPER_ATTR: {
            const auto ni = static_cast<Py_ssize_t>(arg >> 2u);
            if (ni >= PyTuple_GET_SIZE(co->co_names)) return false;
            const auto self_v = h.pop_obj();
            const auto cls_v  = h.pop_obj();
            const auto sup_v  = h.pop_obj();
            h.push_obj(call_obj(HostOpKind::Attr, ATTR_SUPER, 0, PyTuple_GET_ITEM(co->co_names, ni), nullptr,
                                {{sup_v.id}, {cls_v.id}, {self_v.id}}));
            if ((arg & 1u) != 0u) h.push_obj(null_c());
            return true;
        }
        case STORE_ATTR: {
            if (static_cast<Py_ssize_t>(arg) >= PyTuple_GET_SIZE(co->co_names)) return false;
            const auto o = h.pop_obj();
            const auto v = h.pop_obj();
            call_void(HostOpKind::Attr, ATTR_SET, 0, PyTuple_GET_ITEM(co->co_names, arg), nullptr, {{o.id}, {v.id}});
            return true;
        }
        case DELETE_ATTR: {
            if (static_cast<Py_ssize_t>(arg) >= PyTuple_GET_SIZE(co->co_names)) return false;
            const auto o = h.pop_obj();
            call_void(HostOpKind::Attr, ATTR_DEL, 0, PyTuple_GET_ITEM(co->co_names, arg), nullptr, {{o.id}});
            return true;
        }
        case BINARY_OP: {
            const auto rv = h.pop_obj();
            const auto lv = h.pop_obj();
            if (arg == 26u) h.push_obj(call_obj(HostOpKind::Subscr, SUBSCR_GET, 0, nullptr, nullptr, {{lv.id}, {rv.id}}));
            else            h.push_obj(call_obj(HostOpKind::Number, static_cast<int32_t>(arg), 0, nullptr, nullptr, {{lv.id}, {rv.id}}));
            return true;
        }
        case UNARY_NEGATIVE: case UNARY_INVERT: {
            const auto v = h.pop_obj();
            h.push_obj(call_obj(HostOpKind::Number, op == UNARY_NEGATIVE ? NUM_NEG : NUM_INV, 0, nullptr, nullptr, {{v.id}}));
            return true;
        }
        case UNARY_NOT: case TO_BOOL: {
            const auto v = h.pop_obj();
            h.push_bool(call_bool(HostOpKind::Number, op == UNARY_NOT ? NUM_NOT : NUM_BOOL, 0, nullptr, nullptr, {{v.id}}));
            return true;
        }
        case COMPARE_OP: {
            const auto rv = h.pop_obj();
            const auto lv = h.pop_obj();
            const int32_t cmp_op = static_cast<int32_t>(arg >> 5u);
            if ((arg & 16u) != 0u) h.push_bool(call_bool(HostOpKind::Compare, cmp_op, 1, nullptr, nullptr, {{lv.id}, {rv.id}}));
            else                   h.push_obj(call_obj(HostOpKind::Compare, cmp_op, 0, nullptr, nullptr, {{lv.id}, {rv.id}}));
            return true;
        }
        case CONTAINS_OP: case IS_OP: {
            const auto rv = h.pop_obj();
            const auto lv = h.pop_obj();
            const int32_t sub = (op == IS_OP) ? (arg ? CMP_IS_NOT : CMP_IS) : (arg ? CMP_NOT_IN : CMP_IN);
            h.push_bool(call_bool(HostOpKind::Compare, sub, 1, nullptr, nullptr, {{lv.id}, {rv.id}}));
            return true;
        }
        case STORE_SUBSCR: {
            const auto k = h.pop_obj();
            const auto c = h.pop_obj();
            const auto v = h.pop_obj();
            call_void(HostOpKind::Subscr, SUBSCR_SET, 0, nullptr, nullptr, {{c.id}, {k.id}, {v.id}});
            return true;
        }
        case DELETE_SUBSCR: {
            const auto k = h.pop_obj();
            const auto c = h.pop_obj();
            call_void(HostOpKind::Subscr, SUBSCR_DEL, 0, nullptr, nullptr, {{c.id}, {k.id}});
            return true;
        }
        case BINARY_SLICE: {
            const auto hi = h.pop_obj();
            const auto lo = h.pop_obj();
            const auto c  = h.pop_obj();
            h.push_obj(call_obj(HostOpKind::Subscr, SUBSCR_SLICE_GET, 0, nullptr, nullptr, {{c.id}, {lo.id}, {hi.id}}));
            return true;
        }
        case STORE_SLICE: {
            const auto hi = h.pop_obj();
            const auto lo = h.pop_obj();
            const auto c  = h.pop_obj();
            const auto v  = h.pop_obj();
            call_void(HostOpKind::Subscr, SUBSCR_SLICE_SET, 0, nullptr, nullptr, {{c.id}, {lo.id}, {hi.id}, {v.id}});
            return true;
        }
        case CALL: case CALL_KW: {
            const auto kw_v = (op == CALL_KW) ? h.pop_obj() : prim::val<prim::obj_ref>{};
            std::vector<prim::val<prim::any_rep>> cargs(arg + (op == CALL_KW ? 3u : 2u));
            for (uint32_t k = 0; k < arg; ++k) cargs[2u + arg - 1u - k] = {h.pop_obj().id};
            const auto s_v = h.pop_obj();
            const auto f_v = h.pop_obj();
            cargs[0] = {f_v.id};
            cargs[1] = {s_v.id};
            if (op == CALL_KW) cargs.back() = {kw_v.id};
            h.push_obj(call_obj_sp(HostOpKind::Call, op == CALL_KW ? CL_KW : CL_POS, 0,
                                   nullptr, nullptr, cargs));
            return true;
        }
        case CALL_FUNCTION_EX: {
            const auto real_kw = h.pop_obj();
            const auto tup_v   = h.pop_obj();
            const auto s_v     = h.pop_obj();
            const auto f_v     = h.pop_obj();
            h.push_obj(call_obj(HostOpKind::Call, CL_EX, 0, nullptr, nullptr,
                                {{f_v.id}, {s_v.id}, {tup_v.id}, {real_kw.id}}));
            return true;
        }
        case BUILD_TUPLE: case BUILD_LIST: case BUILD_SET: case BUILD_STRING:
        case BUILD_SLICE: case BUILD_MAP: {
            const uint32_t cnt = (op == BUILD_MAP) ? (arg * 2u) : (op == BUILD_SLICE ? (arg == 3u ? 3u : 2u) : arg);
            std::vector<prim::val<prim::any_rep>> items(cnt);
            for (uint32_t k = 0; k < cnt; ++k) items[cnt - 1u - k] = {h.pop_obj().id};
            const int32_t sub = (op == BUILD_TUPLE) ? BLD_TUPLE : (op == BUILD_LIST ? BLD_LIST :
                                (op == BUILD_SET ? BLD_SET : (op == BUILD_MAP ? BLD_MAP :
                                (op == BUILD_SLICE ? BLD_SLICE : BLD_STR))));
            h.push_obj(call_obj_sp(HostOpKind::Build, sub, 0, nullptr, nullptr, items));
            return true;
        }
        case FORMAT_SIMPLE: {
            const auto v = h.pop_obj();
            h.push_obj(call_obj(HostOpKind::Build, FMT_VAL, 0, nullptr, nullptr, {{v.id}}));
            return true;
        }
        case FORMAT_WITH_SPEC: {
            const auto sp = h.pop_obj();
            const auto v  = h.pop_obj();
            h.push_obj(call_obj(HostOpKind::Build, FMT_VAL, 0, nullptr, nullptr, {{v.id}, {sp.id}}));
            return true;
        }
        case CONVERT_VALUE: {
            const auto v = h.pop_obj();
            const int32_t sub = (arg == 1u) ? CONV_STR : (arg == 2u ? CONV_REPR : CONV_ASCII);
            h.push_obj(call_obj(HostOpKind::Build, sub, 0, nullptr, nullptr, {{v.id}}));
            return true;
        }
        case LIST_APPEND: case LIST_EXTEND: case SET_ADD: case SET_UPDATE:
        case DICT_UPDATE: case DICT_MERGE: {
            if (arg == 0u) return false;
            const auto v = h.pop_obj();
            const auto c = h.peek_obj(arg - 1u);
            const int32_t sub = (op == LIST_APPEND) ? MUT_LIST_APPEND : (op == LIST_EXTEND ? MUT_LIST_EXTEND :
                                (op == SET_ADD ? MUT_SET_ADD : (op == SET_UPDATE ? MUT_SET_UPDATE :
                                (op == DICT_UPDATE ? MUT_DICT_UPDATE : MUT_DICT_MERGE))));
            call_void(HostOpKind::Mutate, sub, 0, nullptr, nullptr, {{c.id}, {v.id}});
            return true;
        }
        case MAP_ADD: {
            if (arg == 0u) return false;
            const auto v = h.pop_obj();
            const auto k = h.pop_obj();
            const auto c = h.peek_obj(arg - 1u);
            call_void(HostOpKind::Mutate, MUT_MAP_ADD, 0, nullptr, nullptr, {{c.id}, {k.id}, {v.id}});
            return true;
        }
        case UNPACK_SEQUENCE: {
            const auto seq = h.pop_obj();
            call_void(HostOpKind::Unpack, UNPACK_INIT, static_cast<int32_t>(arg), nullptr, nullptr, {{seq.id}});
            for (int32_t k = static_cast<int32_t>(arg) - 1; k >= 0; --k)
                h.push_obj(call_obj(HostOpKind::Unpack, UNPACK_TAKE, k, nullptr, nullptr, {}, false));
            return true;
        }
        case GET_ITER: {
            const auto src = h.pop_obj();
            const auto it = call_obj(HostOpKind::Iter, ITER_GET, 0, nullptr, nullptr, {{src.id}});
            h.push_obj(it);
            if (inst_stack_effect(ins, false) == 1) h.push_obj(null_c());
            return true;
        }
        case PUSH_EXC_INFO: {
            const auto top = h.pop_obj();
            const auto prev = call_obj(HostOpKind::Exc, EXC_PUSH, 0, nullptr, nullptr, {{top.id}}, false, false);
            h.push_obj(prev);
            h.push_obj(top);
            return true;
        }
        case POP_EXCEPT: {
            const auto p = h.pop_obj();
            call_void(HostOpKind::Exc, EXC_POP, 0, nullptr, nullptr, {{p.id}}, false);
            return true;
        }
        case CHECK_EXC_MATCH: {
            const auto mt = h.pop_obj();
            const auto ex = h.peek_obj(0u);
            h.push_bool(call_bool(HostOpKind::Exc, EXC_MATCH, 0, nullptr, nullptr, {{ex.id}, {mt.id}}));
            return true;
        }
        case WITH_EXCEPT_START: {
            const auto ex  = h.peek_obj(0u);
            const auto fnv = h.peek_obj(4u);
            h.push_obj(call_obj(HostOpKind::Exc, EXC_WITH_START, 0, nullptr, nullptr, {{fnv.id}, {ex.id}}));
            return true;
        }
        case LOAD_SPECIAL: {
            const auto o = h.pop_obj();
            h.push_obj(call_obj(HostOpKind::Exc, EXC_SPECIAL_BASE + static_cast<int32_t>(arg), 0, nullptr, nullptr, {{o.id}}));
            h.push_obj(null_c());
            return true;
        }
        case MAKE_FUNCTION: {
            const auto co_v = h.pop_obj();
            h.push_obj(call_obj(HostOpKind::Meta, META_MAKE_FN, 0, nullptr, nullptr, {{co_v.id}}));
            return true;
        }
        case SET_FUNCTION_ATTRIBUTE: {
            const auto fn_v  = h.pop_obj();
            const auto att_v = h.pop_obj();
            h.push_obj(call_obj(HostOpKind::Meta, META_SET_FN_BASE + static_cast<int32_t>(arg), 0, nullptr, nullptr, {{fn_v.id}, {att_v.id}}));
            return true;
        }
        case IMPORT_NAME: {
            const auto ni = static_cast<Py_ssize_t>(arg >> 2u);
            if (ni >= PyTuple_GET_SIZE(co->co_names)) return false;
            const auto fl = h.pop_obj();
            const auto lv = h.pop_obj();
            h.push_obj(call_obj(HostOpKind::Meta, META_IMPORT_NAME, 0, PyTuple_GET_ITEM(co->co_names, ni), nullptr, {{lv.id}, {fl.id}}));
            return true;
        }
        case IMPORT_FROM: {
            if (static_cast<Py_ssize_t>(arg) >= PyTuple_GET_SIZE(co->co_names)) return false;
            const auto m = h.peek_obj(0u);
            h.push_obj(call_obj(HostOpKind::Meta, META_IMPORT_FROM, 0, PyTuple_GET_ITEM(co->co_names, arg), nullptr, {{m.id}}));
            return true;
        }
        case CALL_INTRINSIC_1: {
            const auto v = h.pop_obj();
            h.push_obj(call_obj(HostOpKind::Meta, META_INTRINSIC_1, static_cast<int32_t>(arg), nullptr, nullptr, {{v.id}}));
            return true;
        }
        default:
            return false;
    }
}


/// Infer local scalar representations and return arity over reachable bytecode blocks.
void infer_local_reps(PyFunctionObject* fn, PyCodeObject* co, const std::vector<BcInst>& insts,
                      const std::vector<BcBlock>& blocks, const std::vector<uint8_t>& reach,
                      uint64_t widened_mask, std::vector<prim::val_rep>& local_reps,
                      std::vector<prim::val_rep>& ret_reps, bool& returns_none) {
    const auto nloc = static_cast<size_t>(co->co_nlocalsplus);
    std::vector<uint8_t> seen(nloc, 0u);
    for (int i = 0; i < co->co_argcount; ++i)
        seen[static_cast<size_t>(i)] = 1u;
    auto merge_local = [&](uint16_t sl, prim::val_rep r) {
        if (sl >= nloc || ((widened_mask >> sl) & 1ULL) != 0ULL) {
            if (sl < nloc) local_reps[sl] = prim::val_rep::obj_ref;
            return;
        }
        if (!seen[sl]) {
            local_reps[sl] = r;
            seen[sl] = 1u;
        } else if (local_reps[sl] != r) {
            if ((local_reps[sl] == prim::val_rep::i64 && r == prim::val_rep::f64) ||
                (local_reps[sl] == prim::val_rep::f64 && r == prim::val_rep::i64)) {
                local_reps[sl] = prim::val_rep::f64;
            } else {
                local_reps[sl] = prim::val_rep::obj_ref;
            }
        }
    };

    returns_none = true;
    bool saw_ret = false;
    auto join_rep = [](prim::val_rep a, prim::val_rep b_r) noexcept -> prim::val_rep {
        if (a == prim::val_rep::void_) return b_r;
        if (b_r == prim::val_rep::void_ || a == b_r) return a;
        if ((a == prim::val_rep::i64 && b_r == prim::val_rep::f64) ||
            (a == prim::val_rep::f64 && b_r == prim::val_rep::i64))
            return prim::val_rep::f64;
        return prim::val_rep::obj_ref;
    };
    for (size_t pass = 0; pass < 3u; ++pass) {
        std::vector<std::vector<prim::val_rep>> in_stk(blocks.size());
        for (size_t b = 0; b < blocks.size(); ++b)
            in_stk[b].assign(static_cast<size_t>(std::max(0, blocks[b].entry_depth)),
                             prim::val_rep::void_);
        for (size_t b = 0; b < blocks.size(); ++b) {
            if (b >= reach.size() || reach[b] == 0u || blocks[b].in_exc_subcfg) continue;
            std::vector<prim::val_rep> stk = in_stk[b];
            for (auto& r : stk) if (r == prim::val_rep::void_) r = prim::val_rep::obj_ref;
            std::vector<uint8_t> stk_none(stk.size(), 0u);
            auto pop_r = [&]() {
                if (stk.empty()) return prim::val_rep::obj_ref;
                const auto r = stk.back();
                stk.pop_back();
                stk_none.pop_back();
                return r;
            };
            auto push_r = [&](prim::val_rep r, uint8_t is_n = 0u) {
                stk.push_back(r);
                stk_none.push_back(is_n);
            };
            for (uint32_t i = blocks[b].first_inst; i < blocks[b].end_inst; ++i) {
                const auto& ins = insts[i];
                const uint8_t op = ins.base_op;
                if (op == LOAD_SMALL_INT) push_r(prim::val_rep::i64);
                else if (op == LOAD_CONST &&
                         static_cast<Py_ssize_t>(ins.arg) < PyTuple_GET_SIZE(co->co_consts)) {
                    PyObject* c = PyTuple_GET_ITEM(co->co_consts, ins.arg);
                    int64_t iv = 0;
                    if (c == Py_None) push_r(prim::val_rep::obj_ref, 1u);
                    else if (PyBool_Check(c)) push_r(prim::val_rep::bool_);
                    else if (PyFloat_CheckExact(c)) push_r(prim::val_rep::f64);
                    else if (try_extract_exact_i64(c, iv) ||
                             (PyLong_CheckExact(c) && !PyBool_Check(c) && b > 0u))
                        push_r(prim::val_rep::i64);
                    else push_r(prim::val_rep::obj_ref);
                } else if (op == LOAD_COMMON_CONSTANT) {
                    const auto cr = (ins.arg == 9u || ins.arg == 10u) ? prim::val_rep::bool_
                        : (ins.arg == 11u ? prim::val_rep::i64 : prim::val_rep::obj_ref);
                    push_r(cr, ins.arg == 7u ? 1u : 0u);
                } else if (op == LOAD_FAST || op == LOAD_FAST_BORROW || op == LOAD_FAST_CHECK) {
                    push_r(ins.arg < nloc && seen[ins.arg] ? local_reps[ins.arg]
                                                           : prim::val_rep::obj_ref);
                } else if (op == LOAD_FAST_LOAD_FAST || op == LOAD_FAST_BORROW_LOAD_FAST_BORROW) {
                    const uint32_t a0 = ins.arg >> 4u, a1 = ins.arg & 15u;
                    push_r(a0 < nloc && seen[a0] ? local_reps[a0] : prim::val_rep::obj_ref);
                    push_r(a1 < nloc && seen[a1] ? local_reps[a1] : prim::val_rep::obj_ref);
                } else if (op == STORE_FAST) {
                    merge_local(static_cast<uint16_t>(ins.arg), pop_r());
                } else if (op == STORE_FAST_LOAD_FAST) {
                    merge_local(static_cast<uint16_t>(ins.arg >> 4u), pop_r());
                    const uint32_t a1 = ins.arg & 15u;
                    push_r(a1 < nloc && seen[a1] ? local_reps[a1] : prim::val_rep::obj_ref);
                } else if (op == STORE_FAST_STORE_FAST) {
                    const auto r0 = pop_r(), r1 = pop_r();
                    merge_local(static_cast<uint16_t>(ins.arg >> 4u), r0);
                    merge_local(static_cast<uint16_t>(ins.arg & 15u), r1);
                } else if (op == BINARY_OP && ins.arg != 26u) {
                    const auto rr = pop_r(), lr = pop_r();
                    const uint32_t bop = ins.arg >= 13u ? (ins.arg - 13u) : ins.arg;
                    if (bop == 11u && (lr == prim::val_rep::i64 || lr == prim::val_rep::f64) &&
                        (rr == prim::val_rep::i64 || rr == prim::val_rep::f64))
                        push_r(prim::val_rep::f64);
                    else if ((lr == prim::val_rep::f64 || rr == prim::val_rep::f64) &&
                             (lr == prim::val_rep::i64 || lr == prim::val_rep::f64) &&
                             (rr == prim::val_rep::i64 || rr == prim::val_rep::f64) &&
                             (bop == 0u || bop == 5u || bop == 10u || bop == 2u || bop == 6u))
                        push_r(prim::val_rep::f64);
                    else if (lr == prim::val_rep::i64 && rr == prim::val_rep::i64 && bop != 8u &&
                             bop != 4u)
                        push_r(prim::val_rep::i64);
                    else
                        push_r(prim::val_rep::obj_ref);
                } else if (op == UNARY_NEGATIVE && !stk.empty() &&
                           (stk.back() == prim::val_rep::i64 ||
                            stk.back() == prim::val_rep::f64)) {
                    const auto vr = pop_r();
                    push_r(vr);
                } else if (op == UNARY_NOT || op == TO_BOOL) {
                    (void)pop_r();
                    push_r(prim::val_rep::bool_);
                } else if (op == COMPARE_OP || op == CONTAINS_OP || op == IS_OP) {
                    (void)pop_r();
                    (void)pop_r();
                    push_r((op != COMPARE_OP || (ins.arg & 16u) != 0u) ? prim::val_rep::bool_
                                                                       : prim::val_rep::obj_ref);
                } else if (op == COPY && ins.arg >= 1u && stk.size() >= ins.arg) {
                    const size_t idx = stk.size() - ins.arg;
                    push_r(stk[idx], stk_none[idx]);
                } else if (op == SWAP && ins.arg >= 2u && stk.size() >= ins.arg) {
                    const size_t idx = stk.size() - ins.arg;
                    std::swap(stk.back(), stk[idx]);
                    std::swap(stk_none.back(), stk_none[idx]);
                } else if (op == LOAD_GLOBAL &&
                           static_cast<Py_ssize_t>(ins.arg >> 1u) < PyTuple_GET_SIZE(co->co_names)) {
                    PyObject* gv = resolve_watched_global(
                        fn, PyTuple_GET_ITEM(co->co_names, ins.arg >> 1u), nullptr);
                    int64_t iv = 0;
                    prim::val_rep gr = prim::val_rep::obj_ref;
                    if (gv != nullptr) {
                        if (PyBool_Check(gv)) gr = prim::val_rep::bool_;
                        else if (PyFloat_CheckExact(gv)) gr = prim::val_rep::f64;
                        else if (try_extract_exact_i64(gv, iv)) gr = prim::val_rep::i64;
                        Py_DECREF(gv);
                    }
                    push_r(gr);
                    if ((ins.arg & 1u) != 0u) push_r(prim::val_rep::obj_ref);
                } else if (op == RETURN_VALUE && pass == 2u) {
                    const uint8_t is_n = stk_none.empty() ? 0u : stk_none.back();
                    const auto rr = pop_r();
                    if (!is_n) returns_none = false;
                    if (!saw_ret) {
                        ret_reps = {rr};
                        saw_ret = true;
                    } else if (ret_reps.size() == 1u && ret_reps[0] != rr) {
                        ret_reps[0] = prim::val_rep::obj_ref;
                    }
                } else {
                    const int32_t d = inst_stack_effect(ins, false);
                    int32_t pushes = 1;
                    switch (op) {
                        case RESUME: case NOP: case NOT_TAKEN: case MAKE_CELL: case COPY_FREE_VARS:
                        case POP_TOP: case END_FOR: case POP_ITER: case DELETE_FAST:
                        case STORE_GLOBAL: case DELETE_GLOBAL: case STORE_DEREF: case DELETE_DEREF:
                        case STORE_ATTR: case DELETE_ATTR: case STORE_SUBSCR: case DELETE_SUBSCR:
                        case STORE_SLICE: case LIST_APPEND: case LIST_EXTEND: case SET_ADD:
                        case SET_UPDATE: case MAP_ADD: case DICT_UPDATE: case DICT_MERGE:
                        case POP_EXCEPT: case RAISE_VARARGS: case RERAISE: case RETURN_VALUE:
                        case JUMP_FORWARD: case JUMP_BACKWARD: case JUMP_BACKWARD_NO_INTERRUPT:
                        case POP_JUMP_IF_FALSE: case POP_JUMP_IF_TRUE:
                        case POP_JUMP_IF_NONE: case POP_JUMP_IF_NOT_NONE:
                            pushes = 0;
                            break;
                        case GET_ITER:
                            pushes = (d == 1) ? 2 : 1;
                            break;
                        case LOAD_ATTR: case LOAD_SUPER_ATTR:
                            pushes = ((ins.arg & 1u) != 0u) ? 2 : 1;
                            break;
                        case LOAD_SPECIAL: case PUSH_EXC_INFO:
                            pushes = 2;
                            break;
                        case UNPACK_SEQUENCE:
                            pushes = static_cast<int32_t>(ins.arg);
                            break;
                        default:
                            pushes = 1;
                            break;
                    }
                    const int32_t pops = pushes - d;
                    for (int32_t k = 0; k < pops; ++k) (void)pop_r();
                    for (int32_t k = 0; k < pushes; ++k) push_r(prim::val_rep::obj_ref);
                }
            }
            for (uint32_t sb_id : blocks[b].succs) {
                if (sb_id >= blocks.size() || blocks[sb_id].is_exc) continue;
                const size_t n_m = std::min(in_stk[sb_id].size(), stk.size());
                for (size_t k = 0; k < n_m; ++k)
                    in_stk[sb_id][k] = join_rep(in_stk[sb_id][k], stk[k]);
            }
        }
    }
    if (ret_reps.empty()) ret_reps = {prim::val_rep::obj_ref};
    (void)fn;
}

/// Clone resume_g metadata and nodes into ud.frozen_arena so cold deopt outlives compilation.
bool freeze_resume_graph(UnitRuntimeData& ud, const prim::prim_graph& src) noexcept {
    const size_t cap = std::max<size_t>(
        65536u, src.nodes.size() * 96u + src.blocks.size() * 256u +
                    src.slot_map_bytes.size() * 2u + 32768u);
    ud.frozen_buf = static_cast<std::byte*>(::operator new(cap, std::align_val_t{64}, std::nothrow));
    if (ud.frozen_buf == nullptr) return false;
    ud.frozen_cap = cap;
    ud.frozen_used = 0u;
    auto bump_fn = +[](void* ctx, size_t bytes, size_t align) noexcept -> void* {
        auto* u = static_cast<UnitRuntimeData*>(ctx);
        const size_t aligned = (u->frozen_used + align - 1u) & ~(align - 1u);
        if (bytes > u->frozen_cap || aligned > u->frozen_cap - bytes) return nullptr;
        void* p = u->frozen_buf + aligned;
        u->frozen_used = aligned + bytes;
        return p;
    };
    ud.frozen_arena = std::make_unique<substrate::compile_arena>(bump_fn, &ud, cap);
    auto* a = ud.frozen_arena.get();
    void* gmem = a->alloc_bytes(sizeof(prim::prim_graph), alignof(prim::prim_graph));
    if (gmem == nullptr) return false;
    auto* dst = ::new (gmem) prim::prim_graph(*a);
    dst->local_count = src.local_count;
    dst->virt_count = src.virt_count;
    if (!dst->nodes.append(src.nodes.data(), src.nodes.size()) ||
        !dst->locs.append(src.locs.data(), src.locs.size()) ||
        !dst->consts.append(src.consts.data(), src.consts.size()) ||
        !dst->const_reps.append(src.const_reps.data(), src.const_reps.size()) ||
        !dst->arg_pool.append(src.arg_pool.data(), src.arg_pool.size()) ||
        !dst->local_events.append(src.local_events.data(), src.local_events.size()) ||
        !dst->exc_ranges.append(src.exc_ranges.data(), src.exc_ranges.size()) ||
        !dst->slot_map_bytes.append(src.slot_map_bytes.data(), src.slot_map_bytes.size()) ||
        !dst->cutpoints.append(src.cutpoints.data(), src.cutpoints.size())) {
        return false;
    }
    for (size_t ci = 0; ci < dst->cutpoints.size(); ++ci) {
        auto& cp = dst->cutpoints[ci];
        if (cp.virt_obj_count > 0u && src.cutpoints[ci].virt_plans != nullptr) {
            auto vp = a->alloc_array<prim::virt_obj_plan>(cp.virt_obj_count);
            if (vp.empty()) return false;
            std::memcpy(vp.data(), src.cutpoints[ci].virt_plans,
                        cp.virt_obj_count * sizeof(prim::virt_obj_plan));
            cp.virt_plans = vp.data();
        } else {
            cp.virt_plans = nullptr;
            cp.virt_obj_count = 0u;
        }
    }
    if (!dst->ensure_block(static_cast<uint32_t>(src.blocks.size() - 1u))) return false;
    for (size_t b = 0; b < src.blocks.size(); ++b) {
        const auto& sb = src.blocks[b];
        auto& db = dst->blocks[b];
        db.ev_begin = sb.ev_begin;
        db.ev_end = sb.ev_end;
        db.flags = sb.flags;
        db.host_act_id = sb.host_act_id;
        for (uint32_t v : sb.params.span()) (void)db.params.push(*a, v);
        for (uint32_t v : sb.insts.span()) (void)db.insts.push(*a, v);
        for (const auto& e : sb.in_edges.span()) (void)db.in_edges.push(*a, e);
        for (int arm = 0; arm < 2; ++arm)
            for (uint32_t v : sb.edge_args[arm].span()) (void)db.edge_args[arm].push(*a, v);
    }
    if (a->oom()) return false;
    ud.resume_g = dst;
    return true;
}

/// Record IR snapshot rows and populate cp_owned_slots from substrate ownership authority.
void finalize_unit_inspection(UnitRuntimeData& ud, const prim::prim_graph& ir_g) {
    ud.ir_rows.clear();
    for (uint32_t b = 0; b < static_cast<uint32_t>(ir_g.blocks.size()); ++b) {
        for (uint32_t id : ir_g.blocks[b].params.span()) {
            ud.ir_rows.push_back(IrSnapshotRow{
                id, b, prim::prim_op_name(static_cast<prim::prim_op>(ir_g.nodes[id].op)),
                val_rep_label(ir_g.nodes[id].rep), ir_g.locs[id].py_lineno});
        }
        for (uint32_t id : ir_g.blocks[b].insts.span()) {
            ud.ir_rows.push_back(IrSnapshotRow{
                id, b, prim::prim_op_name(static_cast<prim::prim_op>(ir_g.nodes[id].op)),
                val_rep_label(ir_g.nodes[id].rep), ir_g.locs[id].py_lineno});
        }
    }
    ud.cp_owned_slots.assign(ir_g.cutpoints.size(), {});
    ud.cp_slot_reps.assign(ir_g.cutpoints.size(), {});
    for (size_t ci = 0; ci < ir_g.cutpoints.size(); ++ci) {
        const auto& cp = ir_g.cutpoints[ci];
        if (cp.slot_count == 0u) continue;
        std::vector<prim::slot_binding> binds(cp.slot_count);
        if (!prim::decode_slot_map(
                {ir_g.slot_map_bytes.data(), ir_g.slot_map_bytes.size()},
                cp.slot_map_offset, cp.slot_count, binds)) {
            continue;
        }
        uint16_t max_sl = 0u;
        for (const auto& sb : binds) max_sl = std::max<uint16_t>(max_sl, sb.slot_idx + 1u);
        ud.cp_slot_reps[ci].assign(max_sl, prim::val_rep::void_);
        std::vector<uint32_t> seen_roots;
        for (const auto& sb : binds) {
            ud.cp_slot_reps[ci][sb.slot_idx] = sb.rep;
            if (sb.rep != prim::val_rep::obj_ref) continue;
            bool is_owned = false;
            const uint32_t rt = prim::resolve_owned_root(ir_g, sb.ssa_val_id, is_owned);
            if (rt != UINT32_MAX && is_owned &&
                std::find(seen_roots.begin(), seen_roots.end(), rt) == seen_roots.end()) {
                seen_roots.push_back(rt);
                ud.cp_owned_slots[ci].push_back(sb.slot_idx);
            }
        }
    }
    for (const auto& blk : ir_g.blocks) {
        for (uint32_t id : blk.insts.span()) {
            const auto& n = ir_g.nodes[id];
            if (static_cast<prim::prim_op>(n.op) != prim::prim_op::call_direct ||
                (n.policy & prim::CALL_STEALS_ARG_REFS) == 0u || n.lhs < K_HOST_OP_BASE) {
                continue;
            }
            const uint32_t hid = n.lhs - K_HOST_OP_BASE;
            if (hid >= ud.host_ops.size()) continue;
            uint32_t exact_mask = 0u;
            for (uint16_t k = 0; k < n.extra_u16 && k < 32u; ++k) {
                const uint32_t aid = ir_g.arg_pool[n.rhs + k];
                bool is_owned = false;
                if (aid < ir_g.nodes.size() && ir_g.nodes[aid].rep == prim::val_rep::obj_ref &&
                    prim::resolve_owned_root(ir_g, aid, is_owned) != UINT32_MAX && is_owned) {
                    exact_mask |= (1u << k);
                }
            }
            ud.host_ops[hid].obj_mask = exact_mask;
        }
    }
}

} // namespace

bool scan_py315_eligibility(PyCodeObject* co, bool allow_short_leaf,
                            prim::reject_reason& out_reason) noexcept {
    if (!allow_short_leaf && co->co_name != nullptr && PyUnicode_Check(co->co_name) &&
        PyUnicode_CompareWithASCIIString(co->co_name, "__annotate__") == 0) {
        return out_reason = V16_REJECT_WARMUP_PENDING, false;
    }
    std::vector<BcInst> insts;
    PyObject* bc_owner = nullptr;
    const bool ok = decode_py315_bytecode(co, insts, bc_owner, out_reason);
    Py_XDECREF(bc_owner);
    if (!ok) return false;
    if (!allow_short_leaf) {
        bool has_loop = false, has_make_fn = false;
        for (const auto& ins : insts) {
            if (ins.base_op == MAKE_FUNCTION) has_make_fn = true;
            uint32_t toff = 0u; bool unc = false;
            if (opcode_jump_target(ins, toff, unc) && toff <= ins.byte_off) has_loop = true;
        }
        if (has_make_fn && !has_loop) return out_reason = V16_REJECT_WARMUP_PENDING, false;
    }
    out_reason = V16_REJECT_NONE;
    return true;
}

CompileOutcome compile_py315_function(const CompileRequest& req) noexcept {
    CompileOutcome out{};
    if (req.fn == nullptr || !PyFunction_Check(reinterpret_cast<PyObject*>(req.fn))) return out;
    auto* co = reinterpret_cast<PyCodeObject*>(req.fn->func_code);
    if (req.fn->func_globals == nullptr || !PyDict_CheckExact(req.fn->func_globals) ||
        (req.fn->func_builtins != nullptr && !PyDict_CheckExact(req.fn->func_builtins))) {
        out.reject = V16_REJECT_FRAME_INTROSPECTION;
        out.error = "UNWATCHABLE_GLOBALS_DICT";
        return out;
    }
    if (!check_code_eligible(co, true, out.reject)) {
        out.error = "UNSUPPORTED_CODE_OBJECT";
        return out;
    }
    std::vector<BcInst> insts;
    PyObject* bc_owner = nullptr;
    if (!decode_py315_bytecode(co, insts, bc_owner, out.reject)) {
        Py_XDECREF(bc_owner);
        out.error = "UNSUPPORTED_OPCODE";
        return out;
    }
    std::vector<BcBlock> blocks;
    std::vector<prim::exc_range> exc_ranges;
    const bool cfg_ok = build_bc_cfg(co, insts, blocks, exc_ranges);
    Py_XDECREF(bc_owner);
    if (!cfg_ok || blocks.empty()) {
        out.reject = V16_REJECT_UNSUPPORTED_OPCODE;
        out.error = "CFG_DECODE_FAILED";
        return out;
    }

    auto ud = std::make_unique<UnitRuntimeData>();
    ud->owner_fn = req.fn;
    ud->target_arch = req.target_arch;
    ud->arg_count = static_cast<uint8_t>(std::clamp<int>(co->co_argcount, 0, 15));
    ud->firstlineno = co->co_firstlineno > 0 ? co->co_firstlineno : 1;
    if (req.fn->func_qualname && PyUnicode_Check(req.fn->func_qualname))
        if (const char* q = PyUnicode_AsUTF8(req.fn->func_qualname)) ud->qualname = q;
    if (co->co_filename && PyUnicode_Check(co->co_filename))
        if (const char* f = PyUnicode_AsUTF8(co->co_filename)) ud->filename = f;
    PyErr_Clear();

    prim::val_rep hint_reps[16]{};
    bool has_hint[16]{};
    if (req.use_type_hints && !req.force_generic && req.explicit_reps == nullptr &&
        (req.fn->func_annotations != nullptr || req.fn->func_annotate != nullptr)) {
        enter_runtime_disabled();
        PyObject* ann = PyObject_GetAttrString(reinterpret_cast<PyObject*>(req.fn),
                                               "__annotations__");
        exit_runtime_disabled();
        if (ann != nullptr && PyDict_Check(ann) && co->co_localsplusnames != nullptr) {
            for (uint8_t i = 0; i < ud->arg_count; ++i) {
                PyObject* nm = PyTuple_GET_ITEM(co->co_localsplusnames, i);
                PyObject* hv = PyDict_GetItemWithError(ann, nm);
                if (hv == reinterpret_cast<PyObject*>(&PyLong_Type))
                    hint_reps[i] = prim::val_rep::i64, has_hint[i] = true;
                else if (hv == reinterpret_cast<PyObject*>(&PyFloat_Type))
                    hint_reps[i] = prim::val_rep::f64, has_hint[i] = true;
                else if (hv == reinterpret_cast<PyObject*>(&PyBool_Type))
                    hint_reps[i] = prim::val_rep::bool_, has_hint[i] = true;
            }
        }
        Py_XDECREF(ann);
        PyErr_Clear();
    }
    out.dep_epoch = req.meta ? req.meta->dep_epoch.load(std::memory_order_acquire) : 0u;

    uint64_t cell_local_mask = 0ULL;
    for (const auto& ins : insts)
        if (ins.base_op == MAKE_CELL && ins.arg < 64u) cell_local_mask |= (1ULL << ins.arg);
    const uint64_t eff_widened = req.widened_mask | cell_local_mask;

    const bool spec = !req.force_generic && ud->arg_count <= 5u;
    out.is_generic = !spec;
    for (uint8_t i = 0; i < ud->arg_count; ++i) {
        ud->arg_reps[i] = prim::val_rep::obj_ref;
        if (!spec || ((eff_widened >> i) & 1ULL) != 0ULL) continue;
        if (req.explicit_reps != nullptr) {
            ud->arg_reps[i] = req.explicit_reps[i];
        } else if (has_hint[i]) {
            ud->arg_reps[i] = hint_reps[i];
            ud->used_type_hints = true;
        } else if (req.sample_args != nullptr && i < req.nargs && req.sample_args[i] != nullptr) {
            PyObject* a = req.sample_args[i];
            prim::val_slot dmy{};
            if (PyBool_Check(a)) {
                ud->arg_reps[i] = prim::val_rep::bool_;
                ud->bool_const_mask |= static_cast<uint8_t>(1u << i);
                if (a == Py_True) ud->bool_const_vals |= static_cast<uint8_t>(1u << i);
            } else if (PyFloat_CheckExact(a)) {
                ud->arg_reps[i] = prim::val_rep::f64;
            } else if (PyLong_CheckExact(a) && try_unbox_to_slot(a, prim::val_rep::i64, dmy)) {
                ud->arg_reps[i] = prim::val_rep::i64;
            }
        }
    }
    if (spec && req.sample_args != nullptr && !ud->used_type_hints) {
        const prim::sig_key sample_k = compute_call_sig_key(req.sample_args, req.nargs, true);
        bool matches_sample = true;
        for (uint8_t i = 0; i < ud->arg_count; ++i) {
            const auto sr = static_cast<prim::val_rep>((sample_k.first8_reps >> (i * 4u)) & 0xFu);
            if (sr != ud->arg_reps[i]) matches_sample = false;
        }
        out.key = matches_sample ? sample_k
                                 : make_unit_sig_key(ud->arg_reps, ud->arg_count, false);
        if (!matches_sample) out.is_generic = true;
    } else {
        out.key = make_unit_sig_key(ud->arg_reps, ud->arg_count, !out.is_generic);
    }

    stria::flat_map<uint32_t, uint32_t> off_to_bb;
    for (uint32_t b = 0; b < blocks.size(); ++b) off_to_bb[blocks[b].start_bc] = b;

    std::vector<uint8_t> hot_reach(blocks.size(), 0u);
    hot_reach[0] = 1u;
    std::vector<uint32_t> rq = {0u};
    while (!rq.empty()) {
        const uint32_t b = rq.back();
        rq.pop_back();
        const BcInst& last = insts[blocks[b].end_inst - 1u];
        if ((last.base_op == POP_JUMP_IF_FALSE || last.base_op == POP_JUMP_IF_TRUE) &&
            blocks[b].end_inst >= blocks[b].first_inst + 2u) {
            const BcInst& prev = insts[blocks[b].end_inst - 2u];
            if ((prev.base_op == LOAD_FAST || prev.base_op == LOAD_FAST_BORROW) &&
                prev.arg < 8u && ((ud->bool_const_mask >> prev.arg) & 1u) != 0u) {
                const bool bv = ((ud->bool_const_vals >> prev.arg) & 1u) != 0u;
                const bool take = (last.base_op == POP_JUMP_IF_TRUE) ? bv : !bv;
                uint32_t toff = 0u;
                bool unc = false;
                if (opcode_jump_target(last, toff, unc)) {
                    const uint32_t sb = take ? off_to_bb[toff] : (b + 1u);
                    if (sb < blocks.size() && !hot_reach[sb]) {
                        hot_reach[sb] = 1u;
                        rq.push_back(sb);
                    }
                    continue;
                }
            }
        }
        for (uint32_t sb : blocks[b].succs) {
            if (sb < blocks.size() && !blocks[sb].is_exc && !hot_reach[sb]) {
                hot_reach[sb] = 1u;
                rq.push_back(sb);
            }
        }
        for (uint32_t ii = blocks[b].first_inst; ii < blocks[b].end_inst; ++ii) {
            const uint32_t bo = insts[ii].byte_off;
            for (const auto& er : exc_ranges) {
                if (er.start_bc_offset <= bo && bo < er.end_bc_offset &&
                    er.handler_bb_id < blocks.size() && !hot_reach[er.handler_bb_id]) {
                    hot_reach[er.handler_bb_id] = 1u;
                    rq.push_back(er.handler_bb_id);
                }
            }
        }
    }

    const auto nloc = static_cast<uint16_t>(co->co_nlocalsplus);
    std::vector<prim::val_rep> local_reps(nloc, prim::val_rep::obj_ref);
    for (uint8_t i = 0; i < ud->arg_count; ++i) local_reps[i] = ud->arg_reps[i];
    std::vector<prim::val_rep> ret_reps;
    infer_local_reps(req.fn, co, insts, blocks, hot_reach, eff_widened,
                     local_reps, ret_reps, ud->returns_none);
    ud->ret_count = 1u;
    ud->ret_reps[0] = ud->returns_none ? prim::val_rep::i64 : ret_reps[0];

    dct8::lexical_scope comp_scope;
    substrate::compile_arena arena(comp_scope);
    prim::prim_graph g(arena);
    prim::slot_ssa_builder sb(g, nloc, 64u);
    auto& gb = sb.emit();
    for (const auto& er : exc_ranges) (void)g.exc_ranges.push_back(er);

    for (uint32_t b = 0; b < blocks.size(); ++b)
        sb.set_entry_eval_depth(b, static_cast<uint16_t>(std::max(0, blocks[b].entry_depth)));

    for (uint8_t i = 0; i < ud->arg_count; ++i) {
        const auto bk = (ud->arg_reps[i] == prim::val_rep::obj_ref)
            ? prim::borrow_kind::call_arg : prim::borrow_kind::none;
        (void)sb.bind_entry_param(i, ud->arg_reps[i], bk);
    }

    auto box_bool_immortal = [&](prim::val<bool> bv) -> prim::val<prim::obj_ref> {
        const auto t_c = gb.constant<prim::obj_ref>(
            prim::obj_ref{reinterpret_cast<uint64_t>(Py_True)}, prim::borrow_kind::pinned_const);
        const auto f_c = gb.constant<prim::obj_ref>(
            prim::obj_ref{reinterpret_cast<uint64_t>(Py_False)}, prim::borrow_kind::pinned_const);
        return gb.select(bv, t_c, f_c);
    };
    auto box_any = [&](prim::val<prim::any_rep> v, prim::val_rep r) -> prim::val<prim::obj_ref> {
        if (r == prim::val_rep::obj_ref) return {v.id};
        if (r == prim::val_rep::bool_) return box_bool_immortal(prim::val<bool>{v.id});
        if (r == prim::val_rep::f64) return gb.box<double>(prim::val<double>{v.id});
        return gb.box<int64_t>(prim::val<int64_t>{v.id});
    };
    auto unbox_to = [&](prim::val<prim::obj_ref> o, prim::val_rep r, uint16_t cp) -> uint32_t {
        if (r == prim::val_rep::obj_ref) return o.id;
        if (r == prim::val_rep::bool_) {
            const auto t_c = gb.constant<prim::obj_ref>(
                prim::obj_ref{reinterpret_cast<uint64_t>(Py_True)}, prim::borrow_kind::pinned_const);
            const auto f_c = gb.constant<prim::obj_ref>(
                prim::obj_ref{reinterpret_cast<uint64_t>(Py_False)}, prim::borrow_kind::pinned_const);
            const auto is_t = gb.compare(prim::cmp_pred::eq, o, t_c);
            const auto is_f = gb.compare(prim::cmp_pred::eq, o, f_c);
            gb.guard_pred(gb.select(is_t, gb.constant<bool>(true), is_f), cp);
            return is_t.id;
        }
        if (r == prim::val_rep::f64) return gb.unbox<double>(o, cp).id;
        return gb.unbox<int64_t>(o, cp).id;
    };

    struct PendingCp {
        uint32_t inst_idx = 0;
        uint32_t cold_bb_fallback = 0;
    };
    std::vector<PendingCp> pending_cps;

    auto find_exc_range = [&](uint32_t bc_off) -> const prim::exc_range* {
        for (const auto& er : exc_ranges)
            if (er.start_bc_offset <= bc_off && bc_off < er.end_bc_offset) return &er;
        return nullptr;
    };

    auto make_cp = [&](uint32_t cur_b, uint32_t src_b, uint32_t inst_idx, uint32_t bc_off,
                       uint16_t widen_sl = UINT16_MAX) -> uint16_t {
        std::vector<prim::slot_binding> binds;
        for (uint16_t s = 0; s < nloc; ++s) {
            const uint32_t vid = sb.lookup_slot(cur_b, s, local_reps[s]);
            if (vid == UINT32_MAX || vid >= g.nodes.size()) continue;
            const auto& n = g.nodes[vid];
            if (static_cast<prim::prim_op>(n.op) == prim::prim_op::constant &&
                static_cast<prim::const_kind>(n.subop) == prim::const_kind::unbound)
                continue;
            binds.push_back(prim::slot_binding{vid, s, n.rep});
        }
        const uint16_t d = sb.eval_depth(cur_b);
        std::vector<prim::val<prim::any_rep>> saved(d);
        for (uint16_t k = d; k-- > 0u;) saved[k] = sb.pop_eval(cur_b);
        for (uint16_t k = 0; k < d; ++k) {
            sb.push_eval(cur_b, saved[k]);
            if (saved[k].id < g.nodes.size()) {
                const auto r = g.nodes[saved[k].id].rep;
                binds.push_back(
                    prim::slot_binding{saved[k].id, static_cast<uint16_t>(nloc + k), r});
            }
        }
        prim::cutpoint_desc cp{};
        cp.bc_offset = bc_off;
        cp.slot_map_offset = prim::encode_slot_map(g, binds);
        cp.slot_count = static_cast<uint16_t>(binds.size());
        const auto id = static_cast<uint16_t>(g.cutpoints.size());
        (void)g.cutpoints.push_back(cp);
        pending_cps.push_back(PendingCp{inst_idx, src_b});
        ud->cp_widen_local.push_back(widen_sl);
        ud->cp_range_info.push_back({});
        ud->cp_virt_locals.emplace_back();
        return id;
    };

    auto root_of = [&](uint32_t id) -> uint32_t {
        while (id < g.nodes.size() &&
               static_cast<prim::prim_op>(g.nodes[id].op) == prim::prim_op::borrow_pin &&
               g.nodes[id].lhs < g.nodes.size()) {
            id = g.nodes[id].lhs;
        }
        return id;
    };
    auto drop_if_owned_obj = [&](uint32_t emit_b, uint32_t src_b, uint32_t val_id,
                                 uint32_t inst_idx, uint32_t bc_off) {
        const uint32_t rt = root_of(val_id);
        if (rt >= g.nodes.size() || g.nodes[rt].rep != prim::val_rep::obj_ref) return;
        const auto& dn = g.nodes[rt];
        const auto dop = static_cast<prim::prim_op>(dn.op);
        if (dop == prim::prim_op::constant) {
            const auto ck = static_cast<prim::const_kind>(dn.subop);
            if (ck != prim::const_kind::block_param ||
                prim::node_borrow_kind(dn) != prim::borrow_kind::none)
                return;
        }
        if ((dn.policy & prim::MEM_PROVEN_ATOMIC_LEAF) != 0u || dop == prim::prim_op::box)
            return;
        const uint16_t cp = make_cp(emit_b, src_b, inst_idx, bc_off);
        const uint32_t hid = add_host_op(*ud, HostOpKind::DropRef, prim::val_rep::void_,
                                         0, 0, nullptr, nullptr, true);
        prim::val<prim::any_rep> da[1] = {{val_id}};
        const auto dr = gb.call_direct<void>(hid, da, cp);
        if (dr.id < g.nodes.size()) g.nodes[dr.id].policy |= prim::CALL_STEALS_ARG_REFS;
    };
    auto emit_hot_unwind = [&](uint32_t unw_bb, uint32_t src_b, uint32_t inst_idx,
                               uint32_t bc_off, const prim::exc_range& er) {
        while (sb.eval_depth(unw_bb) > er.stack_depth) {
            const auto sv = sb.pop_eval(unw_bb);
            drop_if_owned_obj(unw_bb, src_b, sv.id, inst_idx, bc_off);
        }
        while (sb.eval_depth(unw_bb) < er.stack_depth)
            sb.push_eval(unw_bb, {emit_py_const(gb, *ud, Py_None).id});
        if (er.push_lasti != 0u) {
            PyObject* lo = PyLong_FromUnsignedLong(bc_off / 2u);
            sb.push_eval(unw_bb, {emit_py_const(gb, *ud, lo).id});
            Py_DECREF(lo);
        }
        const uint16_t cp = make_cp(unw_bb, src_b, inst_idx, bc_off);
        const uint32_t fid = add_host_op(
            *ud, HostOpKind::Exc, prim::val_rep::obj_ref, host_sub::EXC_FETCH, 0);
        sb.push_eval(unw_bb, {gb.call_direct<prim::obj_ref>(fid, {}, cp).id});
        sb.emit_jump(er.handler_bb_id);
    };

    PyThreadState* ts = PyThreadState_GetUnchecked();
    uintptr_t clean_eb = 0;
    const uintptr_t* eb_addr = island::eval_breaker_address(ts, clean_eb);
    uint32_t next_synth_bb = static_cast<uint32_t>(blocks.size());

    for (uint32_t b = 0; b < blocks.size(); ++b) {
        if (!hot_reach[b]) continue;
        sb.begin_block(b);
        if (!blocks[b].defer_seal) sb.seal_block(b);
        uint32_t cur_bb = b;
        const uint32_t fi = blocks[b].first_inst;
        if (b == 0u && ud->bool_const_mask != 0u) {
            const uint16_t cp0 = make_cp(0u, 0u, fi, blocks[0].start_bc);
            for (uint8_t i = 0; i < ud->arg_count; ++i) {
                if (((ud->bool_const_mask >> i) & 1u) == 0u) continue;
                const auto pv = prim::val<bool>{sb.lookup_slot(0u, i, prim::val_rep::bool_)};
                const bool want = ((ud->bool_const_vals >> i) & 1u) != 0u;
                gb.guard_pred(
                    want ? pv : gb.compare(prim::cmp_pred::eq, pv, gb.constant<bool>(false)), cp0);
            }
        }
        if (blocks[b].is_loop_hdr) {
            gb.set_loc(blocks[b].start_bc, insts[fi].lineno);
            gb.safepoint_poll(make_cp(cur_bb, b, fi, blocks[b].start_bc));
        }

        struct HotHooks {
            prim::graph_builder* gb;
            UnitRuntimeData* ud;
            PyCodeObject* co;
            prim::slot_ssa_builder* hsb;
            std::vector<prim::val_rep>* lreps;
            decltype(box_any)* box_fn;
            decltype(unbox_to)* unbox_fn;
            decltype(make_cp)* mk_cp;
            decltype(drop_if_owned_obj)* drop_fn;
            decltype(emit_hot_unwind)* unw_fn;
            uint32_t* bb_ptr;
            uint32_t* synth_ptr;
            uint32_t src_b;
            uint32_t inst_idx;
            uint32_t bc_off;
            const prim::exc_range* er;
            bool steals_refs = true;
            bool has_exc_handler() const noexcept { return er != nullptr; }
            void branch_on_exc(prim::val<bool> is_ok, uint32_t failed_obj_id = UINT32_MAX) {
                if (er == nullptr) return;
                const uint32_t ok_bb = (*synth_ptr)++;
                const uint32_t unw_bb = (*synth_ptr)++;
                hsb->emit_branch(is_ok, ok_bb, unw_bb);
                hsb->begin_block(unw_bb);
                hsb->seal_block(unw_bb);
                if (failed_obj_id != UINT32_MAX)
                    (*drop_fn)(unw_bb, src_b, failed_obj_id, inst_idx, bc_off);
                (*unw_fn)(unw_bb, src_b, inst_idx, bc_off, *er);
                hsb->begin_block(ok_bb);
                hsb->seal_block(ok_bb);
                *bb_ptr = ok_bb;
            }
            uint16_t next_cp(uint16_t widen = UINT16_MAX) {
                return (*mk_cp)(*bb_ptr, src_b, inst_idx, bc_off, widen);
            }
            prim::val<prim::obj_ref> pop_obj() {
                const auto v = hsb->pop_eval(*bb_ptr);
                const auto r = v.id < gb->graph().nodes.size()
                    ? gb->graph().nodes[v.id].rep : prim::val_rep::obj_ref;
                return (*box_fn)(v, r);
            }
            prim::val<prim::obj_ref> peek_obj(size_t d) {
                std::vector<prim::val<prim::any_rep>> tmp(d + 1u);
                for (size_t i = 0; i <= d; ++i) tmp[i] = hsb->pop_eval(*bb_ptr);
                const auto r = tmp[d].id < gb->graph().nodes.size()
                    ? gb->graph().nodes[tmp[d].id].rep : prim::val_rep::obj_ref;
                const auto res = (*box_fn)(tmp[d], r);
                tmp[d] = {res.id};
                for (size_t i = d + 1u; i-- > 0u;) hsb->push_eval(*bb_ptr, tmp[i]);
                return res;
            }
            void discard_top() {
                const auto v = hsb->pop_eval(*bb_ptr);
                (*drop_fn)(*bb_ptr, src_b, v.id, inst_idx, bc_off);
            }
            void swap_top(size_t n) {
                std::vector<prim::val<prim::any_rep>> tmp(n);
                for (size_t i = 0; i < n; ++i) tmp[i] = hsb->pop_eval(*bb_ptr);
                std::swap(tmp[0], tmp[n - 1u]);
                for (size_t i = n; i-- > 0u;) hsb->push_eval(*bb_ptr, tmp[i]);
            }
            void push_obj(prim::val<prim::obj_ref> v) { hsb->push_eval(*bb_ptr, {v.id}); }
            void push_bool(prim::val<bool> v) { hsb->push_eval(*bb_ptr, {v.id}); }
            prim::val<prim::obj_ref> load_local(uint16_t sl, bool chk, bool clr) {
                if (clr) return hsb->load_and_clear_local(*bb_ptr, sl);
                const auto lr = (*lreps)[sl];
                const auto v = hsb->read_local(*bb_ptr, sl, lr);
                if (chk && lr == prim::val_rep::obj_ref) {
                    const auto z = gb->constant<prim::obj_ref>(
                        prim::obj_ref{0ULL}, prim::borrow_kind::pinned_const);
                    gb->guard_pred(gb->compare(prim::cmp_pred::ne, prim::val<prim::obj_ref>{v.id}, z),
                                   next_cp());
                }
                return (*box_fn)(v, lr);
            }
            void store_local(uint16_t sl, prim::val<prim::obj_ref> v) {
                const auto lr = (*lreps)[sl];
                const uint32_t old_id = (lr == prim::val_rep::obj_ref)
                    ? hsb->lookup_slot(*bb_ptr, sl, lr) : UINT32_MAX;
                const uint32_t uv = (*unbox_fn)(v, lr, lr == prim::val_rep::obj_ref ? 0u : next_cp(sl));
                hsb->write_local(*bb_ptr, sl, {uv});
                if (lr != prim::val_rep::obj_ref) (*drop_fn)(*bb_ptr, src_b, v.id, inst_idx, bc_off);
                else if (old_id != uv) (*drop_fn)(*bb_ptr, src_b, old_id, inst_idx, bc_off);
            }
            void del_local(uint16_t sl) {
                const uint32_t old_id = ((*lreps)[sl] == prim::val_rep::obj_ref)
                    ? hsb->lookup_slot(*bb_ptr, sl, prim::val_rep::obj_ref) : UINT32_MAX;
                hsb->delete_local(*bb_ptr, sl);
                (*drop_fn)(*bb_ptr, src_b, old_id, inst_idx, bc_off);
            }
        };

        auto emit_hot_inst = [&](uint32_t i) -> bool {
            const BcInst& ins = insts[i];
            gb.set_loc(ins.byte_off, ins.lineno);
            const prim::exc_range* er = find_exc_range(ins.byte_off);
            const uint8_t op = ins.base_op;
            if (op == LOAD_SMALL_INT) {
                sb.push_eval(cur_bb, {gb.constant<int64_t>(static_cast<int64_t>(ins.arg)).id});
                return true;
            }
            if (op == LOAD_COMMON_CONSTANT && ins.arg >= 9u && ins.arg <= 11u) {
                if (ins.arg == 11u) sb.push_eval(cur_bb, {gb.constant<int64_t>(-1).id});
                else sb.push_eval(cur_bb, {gb.constant<bool>(ins.arg == 9u).id});
                return true;
            }
            if (op == LOAD_CONST &&
                static_cast<Py_ssize_t>(ins.arg) < PyTuple_GET_SIZE(co->co_consts)) {
                PyObject* c = PyTuple_GET_ITEM(co->co_consts, ins.arg);
                int64_t iv = 0;
                if (PyBool_Check(c))
                    sb.push_eval(cur_bb, {gb.constant<bool>(c == Py_True).id});
                else if (PyFloat_CheckExact(c))
                    sb.push_eval(cur_bb, {gb.constant<double>(PyFloat_AS_DOUBLE(c)).id});
                else if (try_extract_exact_i64(c, iv))
                    sb.push_eval(cur_bb, {gb.constant<int64_t>(iv).id});
                else
                    sb.push_eval(cur_bb, {emit_py_const(gb, *ud, c).id});
                return true;
            }
            if (op == LOAD_GLOBAL) {
                const auto ni = static_cast<Py_ssize_t>(ins.arg >> 1u);
                if (ni < PyTuple_GET_SIZE(co->co_names)) {
                    PyObject* nm = PyTuple_GET_ITEM(co->co_names, ni);
                    uint32_t tok = 0u;
                    if (PyObject* gv = resolve_watched_global(req.fn, nm, ud.get(), &tok)) {
                        gb.depend_watch(tok);
                        int64_t iv = 0;
                        if (PyBool_Check(gv))
                            sb.push_eval(cur_bb, {gb.constant<bool>(gv == Py_True).id});
                        else if (PyFloat_CheckExact(gv))
                            sb.push_eval(cur_bb, {gb.constant<double>(PyFloat_AS_DOUBLE(gv)).id});
                        else if (try_extract_exact_i64(gv, iv))
                            sb.push_eval(cur_bb, {gb.constant<int64_t>(iv).id});
                        else {
                            if (PyFunction_Check(gv))
                                ud->extra_fn_deps.push_back(reinterpret_cast<PyFunctionObject*>(gv));
                            sb.push_eval(cur_bb, {emit_py_const(gb, *ud, gv).id});
                        }
                        if ((ins.arg & 1u) != 0u)
                            sb.push_eval(cur_bb, {gb.constant<prim::obj_ref>(
                                prim::obj_ref{0ULL}, prim::borrow_kind::pinned_const).id});
                        Py_DECREF(gv);
                        return true;
                    }
                }
            }
            if (op == LOAD_FAST || op == LOAD_FAST_BORROW) {
                const auto sl = static_cast<uint16_t>(ins.arg);
                sb.push_eval(cur_bb, sb.read_local(cur_bb, sl, local_reps[sl]));
                return true;
            }
            if (op == LOAD_FAST_LOAD_FAST || op == LOAD_FAST_BORROW_LOAD_FAST_BORROW) {
                const auto s0 = static_cast<uint16_t>(ins.arg >> 4u);
                const auto s1 = static_cast<uint16_t>(ins.arg & 15u);
                sb.push_eval(cur_bb, sb.read_local(cur_bb, s0, local_reps[s0]));
                sb.push_eval(cur_bb, sb.read_local(cur_bb, s1, local_reps[s1]));
                return true;
            }
            if (op == STORE_FAST) {
                const auto sl = static_cast<uint16_t>(ins.arg);
                const auto lr = local_reps[sl];
                const uint32_t old_id = (lr == prim::val_rep::obj_ref)
                    ? sb.lookup_slot(cur_bb, sl, lr) : UINT32_MAX;
                const auto v = sb.pop_eval(cur_bb);
                const auto vr = v.id < g.nodes.size() ? g.nodes[v.id].rep : prim::val_rep::obj_ref;
                if (vr == lr) {
                    sb.write_local(cur_bb, sl, v);
                    if (lr == prim::val_rep::obj_ref && old_id != v.id)
                        drop_if_owned_obj(cur_bb, b, old_id, i, ins.byte_off);
                } else if (lr == prim::val_rep::f64 && vr == prim::val_rep::i64) {
                    sb.write_local(cur_bb, sl, {gb.cast<double, int64_t>(
                        prim::cast_kind::int_to_float_ieee, {v.id}).id});
                } else if (lr == prim::val_rep::obj_ref) {
                    sb.write_local(cur_bb, sl, {box_any(v, vr).id});
                    drop_if_owned_obj(cur_bb, b, old_id, i, ins.byte_off);
                } else {
                    const auto bv = box_any(v, vr);
                    const uint32_t uv = unbox_to(bv, lr, make_cp(cur_bb, b, i, ins.byte_off, sl));
                    sb.write_local(cur_bb, sl, {uv});
                    drop_if_owned_obj(cur_bb, b, bv.id, i, ins.byte_off);
                }
                return true;
            }
            if (op == BINARY_OP && ins.arg != 26u && sb.eval_depth(cur_bb) >= 2u) {
                const auto rv = sb.pop_eval(cur_bb);
                const auto lv = sb.pop_eval(cur_bb);
                const auto rr = rv.id < g.nodes.size() ? g.nodes[rv.id].rep : prim::val_rep::obj_ref;
                const auto lr = lv.id < g.nodes.size() ? g.nodes[lv.id].rep : prim::val_rep::obj_ref;
                const uint32_t bop = ins.arg >= 13u ? (ins.arg - 13u) : ins.arg;
                if (lr == prim::val_rep::i64 && rr == prim::val_rep::i64 &&
                    (bop == 0u || bop == 5u || bop == 10u || bop == 1u || bop == 7u ||
                     bop == 12u || bop == 2u || bop == 6u)) {
                    uint16_t wsl = UINT16_MAX;
                    if ((bop == 0u || bop == 5u || bop == 10u) &&
                        i + 1u < blocks[b].end_inst && insts[i + 1u].base_op == STORE_FAST &&
                        insts[i + 1u].arg < 64u) {
                        wsl = static_cast<uint16_t>(insts[i + 1u].arg);
                    }
                    sb.push_eval(cur_bb, lv);
                    sb.push_eval(cur_bb, rv);
                    const uint16_t cp = make_cp(cur_bb, b, i, ins.byte_off, wsl);
                    (void)sb.pop_eval(cur_bb);
                    (void)sb.pop_eval(cur_bb);
                    prim::val<int64_t> a{lv.id}, c{rv.id}, res{};
                    if ((bop == 2u || bop == 6u) && er != nullptr) {
                        const auto nz = gb.compare(prim::cmp_pred::ne, c, gb.constant<int64_t>(0));
                        const uint32_t ok_bb = next_synth_bb++;
                        const uint32_t zd_bb = next_synth_bb++;
                        sb.emit_branch(nz, ok_bb, zd_bb);
                        sb.begin_block(zd_bb);
                        sb.seal_block(zd_bb);
                        const uint32_t zhid = add_host_op(
                            *ud, HostOpKind::Exc, prim::val_rep::bool_, host_sub::EXC_ZERO_DIV, 0,
                            nullptr, nullptr, false, 0u, 2u, ins.byte_off);
                        (void)gb.call_direct<bool>(zhid, {}, make_cp(zd_bb, b, i, ins.byte_off));
                        emit_hot_unwind(zd_bb, b, i, ins.byte_off, *er);
                        sb.begin_block(ok_bb);
                        sb.seal_block(ok_bb);
                        cur_bb = ok_bb;
                    }
                    const uint16_t op_cp = (cur_bb == b) ? cp : make_cp(cur_bb, b, i, ins.byte_off, wsl);
                    if (bop == 0u)
                        res = gb.binary(prim::binary_kind::add, a, c, prim::ovf_policy::deopt_on_ovf, op_cp);
                    else if (bop == 10u)
                        res = gb.binary(prim::binary_kind::sub, a, c, prim::ovf_policy::deopt_on_ovf, op_cp);
                    else if (bop == 5u)
                        res = gb.binary(prim::binary_kind::mul, a, c, prim::ovf_policy::deopt_on_ovf, op_cp);
                    else if (bop == 2u)
                        res = gb.divmod_floor(prim::divmod_kind::floor_div, a, c, op_cp);
                    else if (bop == 6u)
                        res = gb.divmod_floor(prim::divmod_kind::floor_mod, a, c, op_cp);
                    else if (bop == 1u) res = gb.binary(prim::binary_kind::bit_and, a, c);
                    else if (bop == 7u) res = gb.binary(prim::binary_kind::bit_or, a, c);
                    else res = gb.binary(prim::binary_kind::bit_xor, a, c);
                    sb.push_eval(cur_bb, {res.id});
                    return true;
                }
                if ((lr == prim::val_rep::f64 || rr == prim::val_rep::f64 || bop == 11u) &&
                    (lr == prim::val_rep::i64 || lr == prim::val_rep::f64) &&
                    (rr == prim::val_rep::i64 || rr == prim::val_rep::f64) &&
                    (bop == 0u || bop == 5u || bop == 10u || bop == 11u)) {
                    sb.push_eval(cur_bb, lv);
                    sb.push_eval(cur_bb, rv);
                    const uint16_t cp = (bop == 11u) ? make_cp(cur_bb, b, i, ins.byte_off) : 0u;
                    (void)sb.pop_eval(cur_bb);
                    (void)sb.pop_eval(cur_bb);
                    const auto fa = lr == prim::val_rep::f64
                        ? prim::val<double>{lv.id}
                        : gb.cast<double, int64_t>(prim::cast_kind::int_to_float_ieee, {lv.id});
                    const auto fb = rr == prim::val_rep::f64
                        ? prim::val<double>{rv.id}
                        : gb.cast<double, int64_t>(prim::cast_kind::int_to_float_ieee, {rv.id});
                    if (bop == 11u) {
                        if (er != nullptr) {
                            const auto nz = gb.compare(prim::cmp_pred::ne, fb, gb.constant<double>(0.0));
                            const uint32_t ok_bb = next_synth_bb++;
                            const uint32_t zd_bb = next_synth_bb++;
                            sb.emit_branch(nz, ok_bb, zd_bb);
                            sb.begin_block(zd_bb);
                            sb.seal_block(zd_bb);
                            const uint32_t zhid = add_host_op(
                                *ud, HostOpKind::Exc, prim::val_rep::bool_, host_sub::EXC_ZERO_DIV, 0,
                                nullptr, nullptr, false, 0u, 2u, ins.byte_off);
                            (void)gb.call_direct<bool>(zhid, {}, make_cp(zd_bb, b, i, ins.byte_off));
                            emit_hot_unwind(zd_bb, b, i, ins.byte_off, *er);
                            sb.begin_block(ok_bb);
                            sb.seal_block(ok_bb);
                            cur_bb = ok_bb;
                        } else {
                            gb.guard_pred(
                                gb.compare(prim::cmp_pred::ne, fb, gb.constant<double>(0.0)), cp);
                        }
                        sb.push_eval(cur_bb, {gb.binary(prim::binary_kind::div_ieee, fa, fb).id});
                    } else if (bop == 0u) {
                        sb.push_eval(cur_bb, {gb.binary(prim::binary_kind::add, fa, fb).id});
                    } else if (bop == 10u) {
                        sb.push_eval(cur_bb, {gb.binary(prim::binary_kind::sub, fa, fb).id});
                    } else {
                        sb.push_eval(cur_bb, {gb.binary(prim::binary_kind::mul, fa, fb).id});
                    }
                    return true;
                }
                sb.push_eval(cur_bb, lv);
                sb.push_eval(cur_bb, rv);
            }
            if (op == COMPARE_OP && sb.eval_depth(cur_bb) >= 2u) {
                const auto rv = sb.pop_eval(cur_bb);
                const auto lv = sb.pop_eval(cur_bb);
                const auto rr = rv.id < g.nodes.size() ? g.nodes[rv.id].rep : prim::val_rep::obj_ref;
                const auto lr = lv.id < g.nodes.size() ? g.nodes[lv.id].rep : prim::val_rep::obj_ref;
                const uint32_t cop = ins.arg >> 5u;
                static constexpr prim::cmp_pred PREDS[6] = {
                    prim::cmp_pred::lt, prim::cmp_pred::le, prim::cmp_pred::eq,
                    prim::cmp_pred::ne, prim::cmp_pred::gt, prim::cmp_pred::ge};
                if (lr == prim::val_rep::i64 && rr == prim::val_rep::i64 && cop <= 5u) {
                    const auto cv = gb.compare(PREDS[cop], prim::val<int64_t>{lv.id},
                                               prim::val<int64_t>{rv.id});
                    sb.push_eval(cur_bb, {(ins.arg & 16u) != 0u ? cv.id : box_bool_immortal(cv).id});
                    return true;
                }
                if ((lr == prim::val_rep::f64 || rr == prim::val_rep::f64) &&
                    (lr == prim::val_rep::i64 || lr == prim::val_rep::f64) &&
                    (rr == prim::val_rep::i64 || rr == prim::val_rep::f64) && cop <= 5u) {
                    const auto fa = lr == prim::val_rep::f64
                        ? prim::val<double>{lv.id}
                        : gb.cast<double, int64_t>(prim::cast_kind::int_to_float_ieee, {lv.id});
                    const auto fb = rr == prim::val_rep::f64
                        ? prim::val<double>{rv.id}
                        : gb.cast<double, int64_t>(prim::cast_kind::int_to_float_ieee, {rv.id});
                    const auto cv = gb.compare(PREDS[cop], fa, fb);
                    sb.push_eval(cur_bb, {(ins.arg & 16u) != 0u ? cv.id : box_bool_immortal(cv).id});
                    return true;
                }
                sb.push_eval(cur_bb, lv);
                sb.push_eval(cur_bb, rv);
            }
            HotHooks hh{&gb, ud.get(), co, &sb, &local_reps, &box_any, &unbox_to,
                        &make_cp, &drop_if_owned_obj, &emit_hot_unwind, &cur_bb, &next_synth_bb,
                        b, i, ins.byte_off, er, true};
            return emit_boxed_nonterm_inst(ins, hh);
        };

        for (uint32_t i = fi; i + 1u < blocks[b].end_inst; ++i) {
            if (!emit_hot_inst(i) || g.oom()) {
                out.error = g.oom() ? "COMPILE_ARENA_OOM" : "HOT_EMIT_FAILED";
                return out;
            }
        }
        const uint32_t li = blocks[b].end_inst - 1u;
        const BcInst& last = insts[li];
        const prim::exc_range* last_er = find_exc_range(last.byte_off);
        gb.set_loc(last.byte_off, last.lineno);
        uint32_t toff = 0u;
        bool unc = false;
        if (last.base_op == RETURN_VALUE) {
            const uint16_t rcp = make_cp(cur_bb, b, li, last.byte_off);
            const auto rv = sb.pop_eval(cur_bb);
            const auto rr = rv.id < g.nodes.size() ? g.nodes[rv.id].rep : prim::val_rep::obj_ref;
            uint32_t out_id = rv.id;
            if (ud->returns_none) {
                drop_if_owned_obj(cur_bb, b, rv.id, li, last.byte_off);
                out_id = gb.constant<int64_t>(0).id;
            } else if (rr != ud->ret_reps[0]) {
                if (ud->ret_reps[0] == prim::val_rep::obj_ref) out_id = box_any(rv, rr).id;
                else if (ud->ret_reps[0] == prim::val_rep::f64 && rr == prim::val_rep::i64)
                    out_id = gb.cast<double, int64_t>(
                        prim::cast_kind::int_to_float_ieee, {rv.id}).id;
                else {
                    const auto bv = box_any(rv, rr);
                    out_id = unbox_to(bv, ud->ret_reps[0], rcp);
                    drop_if_owned_obj(cur_bb, b, bv.id, li, last.byte_off);
                }
            }
            const uint32_t ret_rt = (ud->ret_reps[0] == prim::val_rep::obj_ref && !ud->returns_none)
                ? root_of(out_id) : UINT32_MAX;
            while (sb.eval_depth(cur_bb) > 0u) {
                const auto sv = sb.pop_eval(cur_bb);
                if (root_of(sv.id) != ret_rt) drop_if_owned_obj(cur_bb, b, sv.id, li, last.byte_off);
            }
            sb.push_eval(cur_bb, {out_id});
            for (uint16_t s = 0; s < nloc; ++s) {
                if (local_reps[s] != prim::val_rep::obj_ref) continue;
                const uint32_t lid = sb.lookup_slot(cur_bb, s, prim::val_rep::obj_ref);
                sb.delete_local(cur_bb, s);
                if (root_of(lid) != ret_rt) drop_if_owned_obj(cur_bb, b, lid, li, last.byte_off);
            }
            const auto final_out = sb.pop_eval(cur_bb);
            prim::val<prim::any_rep> rets[1] = {final_out};
            sb.emit_return(rets);
        } else if (last.base_op == RAISE_VARARGS || last.base_op == RERAISE) {
            if (last_er != nullptr) {
                HotHooks hh{&gb, ud.get(), co, &sb, &local_reps, &box_any, &unbox_to,
                            &make_cp, &drop_if_owned_obj, &emit_hot_unwind, &cur_bb, &next_synth_bb,
                            b, li, last.byte_off, last_er, true};
                std::vector<prim::val<prim::any_rep>> rargs;
                const uint32_t cnt = (last.base_op == RERAISE) ? 1u : last.arg;
                for (uint32_t k = 0; k < cnt; ++k) rargs.push_back({hh.pop_obj().id});
                if (cnt == 2u) std::swap(rargs[0], rargs[1]);
                bool st = false; uint32_t msk = 0u;
                compute_steal_plan(g, true, HostOpKind::Exc, rargs, st, msk);
                const uint32_t hid = add_host_op(
                    *ud, HostOpKind::Exc, prim::val_rep::bool_,
                    last.base_op == RERAISE ? host_sub::EXC_RERAISE : host_sub::EXC_RAISE, 0,
                    nullptr, nullptr, st, msk, 2u, last.byte_off);
                const auto rc = gb.call_direct<bool>(hid, rargs, make_cp(cur_bb, b, li, last.byte_off));
                if (st && rc.id < g.nodes.size()) g.nodes[rc.id].policy |= prim::CALL_STEALS_ARG_REFS;
                emit_hot_unwind(cur_bb, b, li, last.byte_off, *last_er);
            } else {
                gb.deopt_continue(make_cp(cur_bb, b, li, last.byte_off));
            }
        } else if (last.base_op == FOR_ITER && opcode_jump_target(last, toff, unc)) {
            HotHooks hh{&gb, ud.get(), co, &sb, &local_reps, &box_any, &unbox_to,
                        &make_cp, &drop_if_owned_obj, &emit_hot_unwind, &cur_bb, &next_synth_bb,
                        b, li, last.byte_off, last_er, true};
            const auto it_v = hh.peek_obj(1u);
            prim::val<prim::any_rep> ia[1] = {{it_v.id}};
            prim::val<bool> has_n{};
            if (last_er != nullptr) {
                const uint16_t cp = make_cp(cur_bb, b, li, last.byte_off);
                const uint32_t nid = add_host_op(
                    *ud, HostOpKind::Iter, prim::val_rep::i64, host_sub::ITER_NEXT, 0,
                    nullptr, nullptr, false, 0u, 3u, last.byte_off);
                const auto tri = gb.call_direct<int64_t>(nid, ia, cp);
                hh.branch_on_exc(gb.compare(prim::cmp_pred::ge, tri, gb.constant<int64_t>(0)));
                has_n = gb.compare(prim::cmp_pred::ne, tri, gb.constant<int64_t>(0));
            } else {
                const uint16_t cp = make_cp(cur_bb, b, li, last.byte_off);
                const uint32_t nid = add_host_op(
                    *ud, HostOpKind::Iter, prim::val_rep::bool_, host_sub::ITER_NEXT, 0);
                has_n = gb.call_direct<bool>(nid, ia, cp);
            }
            const uint16_t tcp = make_cp(cur_bb, b, li, last.byte_off);
            const uint32_t nxt_bb = next_synth_bb++;
            const uint32_t exh_bb = next_synth_bb++;
            sb.emit_branch(has_n, nxt_bb, exh_bb);
            sb.begin_block(nxt_bb);
            sb.seal_block(nxt_bb);
            const uint32_t tid = add_host_op(
                *ud, HostOpKind::Iter, prim::val_rep::obj_ref, host_sub::ITER_TAKE, 0);
            sb.push_eval(nxt_bb, {gb.call_direct<prim::obj_ref>(tid, {}, tcp).id});
            sb.emit_jump(b + 1u);
            sb.begin_block(exh_bb);
            sb.seal_block(exh_bb);
            if (inst_stack_effect(last, true) > 0)
                sb.push_eval(exh_bb, {emit_py_const(gb, *ud, Py_None).id});
            sb.emit_jump(off_to_bb[toff]);
        } else if (opcode_jump_target(last, toff, unc)) {
            const uint32_t tbb = off_to_bb[toff];
            if (unc) {
                sb.emit_jump(tbb);
            } else if (!hot_reach[tbb] || !hot_reach[b + 1u]) {
                (void)sb.pop_eval(cur_bb);
                sb.emit_jump(hot_reach[tbb] ? tbb : (b + 1u));
            } else {
                const uint16_t cp = make_cp(cur_bb, b, li, last.byte_off);
                const auto raw_v = sb.pop_eval(cur_bb);
                const auto rr = raw_v.id < g.nodes.size()
                    ? g.nodes[raw_v.id].rep : prim::val_rep::obj_ref;
                prim::val<bool> cond{};
                if (last.base_op == POP_JUMP_IF_NONE || last.base_op == POP_JUMP_IF_NOT_NONE) {
                    const auto bv = box_any(raw_v, rr);
                    const auto nn = emit_py_const(gb, *ud, Py_None);
                    const uint32_t hid = add_host_op(
                        *ud, HostOpKind::Compare, prim::val_rep::bool_,
                        last.base_op == POP_JUMP_IF_NONE ? host_sub::CMP_IS : host_sub::CMP_IS_NOT,
                        1);
                    prim::val<prim::any_rep> ca[2] = {{bv.id}, {nn.id}};
                    cond = gb.call_direct<bool>(hid, ca, cp);
                } else if (rr == prim::val_rep::bool_) {
                    cond = {raw_v.id};
                } else if (rr == prim::val_rep::i64) {
                    cond = gb.compare(prim::cmp_pred::ne, prim::val<int64_t>{raw_v.id},
                                      gb.constant<int64_t>(0));
                } else if (rr == prim::val_rep::f64) {
                    cond = gb.compare(prim::cmp_pred::ne, prim::val<double>{raw_v.id},
                                      gb.constant<double>(0.0));
                } else if (last_er != nullptr) {
                    HotHooks hh{&gb, ud.get(), co, &sb, &local_reps, &box_any, &unbox_to,
                                &make_cp, &drop_if_owned_obj, &emit_hot_unwind, &cur_bb,
                                &next_synth_bb, b, li, last.byte_off, last_er, true};
                    prim::val<prim::any_rep> ca[1] = {{raw_v.id}};
                    bool st = false; uint32_t msk = 0u;
                    compute_steal_plan(g, true, HostOpKind::Number, ca, st, msk);
                    const uint32_t hid = add_host_op(
                        *ud, HostOpKind::Number, prim::val_rep::i64, host_sub::NUM_BOOL, 0,
                        nullptr, nullptr, st, msk, 3u, last.byte_off);
                    const auto tri = gb.call_direct<int64_t>(hid, ca, cp);
                    if (st && tri.id < g.nodes.size()) g.nodes[tri.id].policy |= prim::CALL_STEALS_ARG_REFS;
                    hh.branch_on_exc(gb.compare(prim::cmp_pred::ge, tri, gb.constant<int64_t>(0)));
                    cond = gb.compare(prim::cmp_pred::ne, tri, gb.constant<int64_t>(0));
                } else {
                    prim::val<prim::any_rep> ca[1] = {{raw_v.id}};
                    bool st = false; uint32_t msk = 0u;
                    compute_steal_plan(g, true, HostOpKind::Number, ca, st, msk);
                    const uint32_t hid = add_host_op(
                        *ud, HostOpKind::Number, prim::val_rep::bool_, host_sub::NUM_BOOL, 0,
                        nullptr, nullptr, st, msk);
                    cond = gb.call_direct<bool>(hid, ca, cp);
                    if (st && cond.id < g.nodes.size()) g.nodes[cond.id].policy |= prim::CALL_STEALS_ARG_REFS;
                }
                if (last.base_op == POP_JUMP_IF_FALSE) sb.emit_branch(cond, b + 1u, tbb);
                else sb.emit_branch(cond, tbb, b + 1u);
            }
        } else {
            if (!emit_hot_inst(li)) {
                out.error = "HOT_TERM_EMIT_FAILED";
                return out;
            }
            if (b + 1u < blocks.size() && hot_reach[b + 1u]) sb.emit_jump(b + 1u);
        }
    }

    const auto pre_seal_hot = static_cast<uint32_t>(g.blocks.size());
    for (uint32_t hb = 0; hb < pre_seal_hot; ++hb) {
        if (hb >= blocks.size() || hot_reach[hb]) sb.seal_block(hb);
    }
    const auto hot_block_limit = static_cast<uint32_t>(g.blocks.size());
    const auto cold_base = hot_block_limit;
    for (uint32_t b = 0; b < blocks.size(); ++b) {
        sb.set_entry_eval_depth(
            cold_base + b,
            blocks[b].is_exc ? 0u : static_cast<uint16_t>(std::max(0, blocks[b].entry_depth)));
    }
    std::vector<uint32_t> cold_inst_pc(insts.size(), UINT32_MAX);
    std::vector<uint32_t> cold_inst_ev(insts.size(), 0u);
    std::vector<std::vector<uint32_t>> cold_inst_stk(insts.size());

    auto snap_cold_inst = [&](uint32_t cb, uint32_t inst_idx) {
        cold_inst_ev[inst_idx] = static_cast<uint32_t>(g.local_events.size());
        const uint16_t d = sb.eval_depth(cb);
        std::vector<prim::val<prim::any_rep>> tmp(d);
        for (uint16_t k = d; k-- > 0u;) tmp[k] = sb.pop_eval(cb);
        cold_inst_stk[inst_idx].resize(d);
        for (uint16_t k = 0; k < d; ++k) {
            sb.push_eval(cb, tmp[k]);
            cold_inst_stk[inst_idx][k] = tmp[k].id;
        }
        cold_inst_pc[inst_idx] = static_cast<uint32_t>(g.nodes.size());
    };

    for (uint32_t b = 0; b < blocks.size(); ++b) {
        const uint32_t cb = cold_base + b;
        sb.begin_block(cb);
        if (!blocks[b].defer_seal) sb.seal_block(cb);
        if (blocks[b].is_exc) {
            gb.set_loc(blocks[b].start_bc, insts[blocks[b].first_inst].lineno);
            for (int32_t k = 0; k < blocks[b].exc_keep_depth; ++k) {
                const uint32_t hid = add_host_op(
                    *ud, HostOpKind::Exc, prim::val_rep::obj_ref, host_sub::EXC_UNWIND_SLOT, k);
                sb.push_eval(cb, {gb.call_direct<prim::obj_ref>(hid, {}, 0u).id});
            }
            if (blocks[b].exc_push_lasti) {
                PyObject* z = PyLong_FromLong(0);
                sb.push_eval(cb, {emit_py_const(gb, *ud, z).id});
                Py_DECREF(z);
            }
            const uint32_t hid = add_host_op(
                *ud, HostOpKind::Exc, prim::val_rep::obj_ref, host_sub::EXC_FETCH, 0);
            sb.push_eval(cb, {gb.call_direct<prim::obj_ref>(hid, {}, 0u).id});
        }
        const bool in_exc_cov = !exc_ranges.empty();
        struct ColdHooks {
            prim::graph_builder* gb;
            UnitRuntimeData* ud;
            PyCodeObject* co;
            prim::slot_ssa_builder* csb;
            uint32_t bb;
            bool save_exc_stk = false;
            bool steals_refs = false;
            bool has_exc_handler() const noexcept { return false; }
            void branch_on_exc(prim::val<bool>, uint32_t = UINT32_MAX) noexcept {}
            uint16_t next_cp(uint16_t = UINT16_MAX) { return 0u; }
            prim::val<prim::obj_ref> pop_obj() {
                const auto v = csb->pop_eval(bb);
                if (v.id < gb->graph().nodes.size() &&
                    gb->graph().nodes[v.id].rep == prim::val_rep::bool_)
                    return gb->box<bool>(prim::val<bool>{v.id});
                return {v.id};
            }
            prim::val<prim::obj_ref> peek_obj(size_t d) {
                std::vector<prim::val<prim::obj_ref>> tmp(d + 1u);
                for (size_t i = 0; i <= d; ++i) tmp[i] = pop_obj();
                const auto res = tmp[d];
                for (size_t i = d + 1u; i-- > 0u;) csb->push_eval(bb, {tmp[i].id});
                return res;
            }
            void discard_top() { (void)csb->pop_eval(bb); }
            void swap_top(size_t n) {
                std::vector<prim::val<prim::obj_ref>> tmp(n);
                for (size_t i = 0; i < n; ++i) tmp[i] = pop_obj();
                std::swap(tmp[0], tmp[n - 1u]);
                for (size_t i = n; i-- > 0u;) csb->push_eval(bb, {tmp[i].id});
            }
            void push_obj(prim::val<prim::obj_ref> v) {
                const uint16_t d = csb->eval_depth(bb);
                if (save_exc_stk && d < 32u) {
                    const uint32_t hid = add_host_op(
                        *ud, HostOpKind::Exc, prim::val_rep::void_, host_sub::EXC_SAVE_SLOT, d);
                    prim::val<prim::any_rep> sa[1] = {{v.id}};
                    (void)gb->call_direct<void>(hid, sa, 0u);
                }
                csb->push_eval(bb, {v.id});
            }
            void push_bool(prim::val<bool> v) { csb->push_eval(bb, {v.id}); }
            prim::val<prim::obj_ref> load_local(uint16_t sl, bool, bool clr) {
                return clr ? csb->load_and_clear_local(bb, sl)
                           : prim::val<prim::obj_ref>{
                                 csb->read_local(bb, sl, prim::val_rep::obj_ref).id};
            }
            void store_local(uint16_t sl, prim::val<prim::obj_ref> v) {
                csb->write_local(bb, sl, {v.id});
            }
            void del_local(uint16_t sl) { csb->delete_local(bb, sl); }
        } ch{&gb, ud.get(), co, &sb, cb, in_exc_cov, false};

        for (uint32_t i = blocks[b].first_inst; i + 1u < blocks[b].end_inst; ++i) {
            gb.set_loc(insts[i].byte_off, insts[i].lineno);
            snap_cold_inst(cb, i);
            const size_t before_n = g.nodes.size();
            if (!emit_boxed_nonterm_inst(insts[i], ch)) {
                out.error = "COLD_EMIT_FAILED";
                return out;
            }
            if (g.nodes.size() == before_n) (void)gb.depend_watch(0u);
        }
        const uint32_t li = blocks[b].end_inst - 1u;
        const BcInst& last = insts[li];
        gb.set_loc(last.byte_off, last.lineno);
        snap_cold_inst(cb, li);
        uint32_t toff = 0u;
        bool unc = false;
        if (last.base_op == RETURN_VALUE) {
            const auto rv = ch.pop_obj();
            prim::val<prim::any_rep> rets[1] = {{rv.id}};
            sb.emit_return(rets);
        } else if (last.base_op == RAISE_VARARGS || last.base_op == RERAISE) {
            std::vector<prim::val<prim::any_rep>> rargs;
            const uint32_t cnt = (last.base_op == RERAISE) ? 1u : last.arg;
            for (uint32_t k = 0; k < cnt; ++k) rargs.push_back({ch.pop_obj().id});
            if (cnt == 2u) std::swap(rargs[0], rargs[1]);
            const uint32_t hid = add_host_op(
                *ud, HostOpKind::Exc, prim::val_rep::void_,
                last.base_op == RERAISE ? host_sub::EXC_RERAISE : host_sub::EXC_RAISE, 0);
            (void)gb.call_direct<void>(hid, rargs, 0u);
            prim::val<prim::any_rep> z[1] = {{emit_py_const(gb, *ud, Py_None).id}};
            sb.emit_return(z);
        } else if (last.base_op == FOR_ITER && opcode_jump_target(last, toff, unc)) {
            const auto it_v = ch.peek_obj(1u);
            const uint32_t nid = add_host_op(
                *ud, HostOpKind::Iter, prim::val_rep::bool_, host_sub::ITER_NEXT, 0);
            prim::val<prim::any_rep> ia[1] = {{it_v.id}};
            const auto has_n = gb.call_direct<bool>(nid, ia, 0u);
            const auto nxt_bb = static_cast<uint32_t>(g.blocks.size());
            const auto exh_bb = nxt_bb + 1u;
            sb.emit_branch(has_n, nxt_bb, exh_bb);
            sb.begin_block(nxt_bb);
            const uint32_t tid = add_host_op(
                *ud, HostOpKind::Iter, prim::val_rep::obj_ref, host_sub::ITER_TAKE, 0);
            sb.push_eval(nxt_bb, {gb.call_direct<prim::obj_ref>(tid, {}, 0u).id});
            sb.emit_jump(cold_base + b + 1u);
            sb.begin_block(exh_bb);
            if (inst_stack_effect(last, true) > 0)
                sb.push_eval(exh_bb, {emit_py_const(gb, *ud, Py_None).id});
            sb.emit_jump(cold_base + off_to_bb[toff]);
        } else if (opcode_jump_target(last, toff, unc)) {
            const uint32_t tbb = cold_base + off_to_bb[toff];
            if (unc) {
                sb.emit_jump(tbb);
            } else {
                const auto raw_v = sb.pop_eval(cb);
                prim::val<bool> cond{};
                if (last.base_op == POP_JUMP_IF_NONE || last.base_op == POP_JUMP_IF_NOT_NONE) {
                    const auto nn = emit_py_const(gb, *ud, Py_None);
                    const uint32_t hid = add_host_op(
                        *ud, HostOpKind::Compare, prim::val_rep::bool_,
                        last.base_op == POP_JUMP_IF_NONE ? host_sub::CMP_IS : host_sub::CMP_IS_NOT,
                        1);
                    prim::val<prim::any_rep> ca[2] = {{raw_v.id}, {nn.id}};
                    cond = gb.call_direct<bool>(hid, ca, 0u);
                } else if (raw_v.id < g.nodes.size() &&
                           g.nodes[raw_v.id].rep == prim::val_rep::bool_) {
                    cond = {raw_v.id};
                } else {
                    const uint32_t hid = add_host_op(
                        *ud, HostOpKind::Number, prim::val_rep::bool_, host_sub::NUM_BOOL, 0);
                    prim::val<prim::any_rep> ca[1] = {{raw_v.id}};
                    cond = gb.call_direct<bool>(hid, ca, 0u);
                }
                if (last.base_op == POP_JUMP_IF_FALSE) sb.emit_branch(cond, cold_base + b + 1u, tbb);
                else sb.emit_branch(cond, tbb, cold_base + b + 1u);
            }
        } else {
            if (!emit_boxed_nonterm_inst(last, ch)) {
                out.error = "COLD_TERM_FAILED";
                return out;
            }
            if (b + 1u < blocks.size()) sb.emit_jump(cold_base + b + 1u);
        }
        if (cold_inst_pc[li] >= g.nodes.size() && !g.blocks[cb].insts.empty())
            cold_inst_pc[li] = g.blocks[cb].insts.data[g.blocks[cb].insts.size - 1u];
    }
    for (auto& er : g.exc_ranges) er.handler_bb_id += cold_base;

    if (!sb.finalize()) {
        out.error = "SSA_FINALIZE_FAILED";
        return out;
    }

    for (size_t ci = 0; ci < pending_cps.size(); ++ci) {
        const uint32_t ii = pending_cps[ci].inst_idx;
        const uint32_t cb = cold_base + pending_cps[ci].cold_bb_fallback;
        uint32_t rpc = (ii < cold_inst_pc.size()) ? cold_inst_pc[ii] : UINT32_MAX;
        bool in_cold = false;
        for (size_t b = cold_base; b < g.blocks.size() && !in_cold; ++b) {
            for (uint32_t id : g.blocks[b].insts.span())
                if (id == rpc) { in_cold = true; break; }
        }
        if (!in_cold && cb < g.blocks.size() && !g.blocks[cb].insts.empty())
            rpc = g.blocks[cb].insts.data[0];
        g.cutpoints[ci].resume_prim_pc = rpc;
        g.cutpoints[ci].resume_ev_idx = (ii < cold_inst_ev.size())
            ? cold_inst_ev[ii] : g.blocks[cb].ev_begin;
    }

    std::vector<uint8_t> sel_hot(g.blocks.size(), 0u);
    for (uint32_t b = 0; b < blocks.size(); ++b) sel_hot[b] = hot_reach[b];
    for (uint32_t b = static_cast<uint32_t>(blocks.size()); b < hot_block_limit; ++b)
        sel_hot[b] = 1u;

    prim::prim_graph* proj = prim::project_opt_graph(g, sel_hot);
    if (proj == nullptr) {
        out.error = "PROJECT_OPT_FAILED";
        return out;
    }
    for (size_t ci = 0; ci < pending_cps.size(); ++ci) {
        const uint32_t ii = pending_cps[ci].inst_idx;
        if (ii >= cold_inst_stk.size()) continue;
        std::vector<prim::slot_binding> cbinds;
        for (size_t k = 0; k < cold_inst_stk[ii].size(); ++k) {
            const uint32_t cid = sb.resolve_alias(cold_inst_stk[ii][k]);
            if (cid < g.nodes.size())
                cbinds.push_back(prim::slot_binding{
                    cid, static_cast<uint16_t>(nloc + k), g.nodes[cid].rep});
        }
        g.cutpoints[ci].slot_map_offset = cbinds.empty() ? 0u : prim::encode_slot_map(g, cbinds);
        g.cutpoints[ci].slot_count = static_cast<uint16_t>(cbinds.size());
    }
    if (!freeze_resume_graph(*ud, g) ||
        !prim::simplify_graph(*proj, &ud->metrics) ||
        !prim::sroa_containers(*proj, &ud->metrics) ||
        !prim::materialize_ownership(
            *proj, host_rc_contract().is_free_threaded != 0u, &ud->metrics)) {
        out.error = "PRIM_PIPELINE_FAILED";
        return out;
    }

    finalize_unit_inspection(*ud, *proj);

    prim::lower_env lenv{};
    lenv.rc = host_rc_contract();
    lenv.int_layout = cached_int_layout();
    lenv.fields = ud->fields;
    lenv.direct_callees = ud->callee_descs;
    lenv.detached_flag_addr = &ud->detached_byte;
    (void)eb_addr;
    lenv.eval_breaker_addr = &ud->safepoint_trip;
    lenv.clean_eval_breaker = 0u;
    lenv.box_int_fn = &box_i64_helper;
    lenv.box_f64_fn = &box_f64_helper;
    lenv.unbox_int_fn = &unbox_i64_helper;
    lenv.unbox_f64_fn = &unbox_f64_helper;
    lenv.direct_call_fn = &direct_call_helper;
    lenv.direct_call_i64_fn = &commit_virt_helper;
    lenv.span_acquire_fn = &span_acquire_helper;
    lenv.span_release_fn = &span_release_helper;
    lenv.cs_enter_fn = &cs_enter_helper;
    lenv.cs_exit_fn = &cs_exit_helper;
    lenv.on_deopt_spill = &on_deopt_spill_helper;
    lenv.deopt_ctx = ud.get();

    prim::lower_config lcfg{};
    lcfg.abi = prim::entry_abi::prim_status_out;
    lcfg.allow_pmost_abi = false;
    lcfg.run_verifier = true;
    lcfg.install_exec = req.install_exec;
    lcfg.resume_g = ud->resume_g;
    lcfg.qualname = ud->qualname;
    lcfg.filename = ud->filename;

    prim::lower_result lres{};
    substrate::compiled_unit* cu = prim::compile_prim_unit(
        *proj, lenv, lcfg, req.target_arch, &lres, &ud->metrics, &ud->inspect_art);
    if ((req.install_exec && cu == nullptr) || !lres.ok()) {
        if (cu != nullptr) substrate::release_unit_pin(cu);
        out.error = lres.error ? lres.error : "COMPILE_UNIT_FAILED";
        return out;
    }
    out.reject = V16_REJECT_NONE;
    out.unit = cu;
    out.ud = std::move(ud);
    return out;
}

} // namespace v16::py





