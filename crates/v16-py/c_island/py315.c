// SPDX-License-Identifier: MIT
// Sole Py_BUILD_CORE translation unit for CPython 3.15 / 3.15t (defined via build.rs).
#define PY_SSIZE_T_CLEAN

#include "v16_py_island.h"
#include "hot_cache.h"

#include <opcode.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#pragma GCC diagnostic push
// CPython internal pycore_*.h inline helpers carry unused parameters under -Wall -Wextra -Werror.
#pragma GCC diagnostic ignored "-Wunused-parameter"
#include <internal/pycore_ceval.h>
#include <internal/pycore_code.h>
#include <internal/pycore_dict.h>
#include <internal/pycore_interp_structs.h>
#include <internal/pycore_interpframe.h>
#include <internal/pycore_stackref.h>
#include <internal/pycore_long.h>
#include <internal/pycore_opcode_metadata.h>
#include <internal/pycore_opcode_utils.h>
#include <internal/pycore_runtime_structs.h>
#pragma GCC diagnostic pop

_Static_assert(sizeof(void *) == 8, "V16 requires 64-bit pointers");
_Static_assert(sizeof(_Atomic(uintptr_t)) == sizeof(uintptr_t), "atomic uintptr_t size mismatch");
_Static_assert(sizeof(_Atomic(uint64_t)) == sizeof(uint64_t), "atomic uint64_t size mismatch");
_Static_assert(ATOMIC_POINTER_LOCK_FREE == 2, "atomic pointer must be lock-free");
_Static_assert(sizeof(_Py_CODEUNIT) == 2, "CPython 3.15 _Py_CODEUNIT must be 2 bytes");
_Static_assert(sizeof(V16DeoptSlot) == 32, "V16DeoptSlot ABI size mismatch");
_Static_assert(offsetof(V16DeoptSlot, a) == 8, "V16DeoptSlot.a ABI offset mismatch");
_Static_assert(offsetof(_PyInterpreterFrame, instr_ptr) > 0, "_PyInterpreterFrame.instr_ptr drift");
_Static_assert(offsetof(PyCodeObject, co_code_adaptive) > 0, "PyCodeObject.co_code_adaptive drift");

static PyThreadState *current_tstate(void) {
    return PyThreadState_GetUnchecked();
}

int v16_is_main_interpreter(void) {
    PyThreadState *ts = current_tstate();
    return (ts != NULL && ts->interp != NULL && ts->interp == PyInterpreterState_Main()) ? 1 : 0;
}

static uint8_t deinst(uint8_t op) {
    const uint8_t u = _PyCode_Deinstrument(op);
    return u != 0u ? u : op;
}

static uint8_t base_opcode(uint8_t op) {
    const uint8_t raw = deinst(op);
    const uint8_t d = _PyOpcode_Deopt[raw];
    return d != 0u ? d : raw;
}

static uint8_t inline_cache_units(uint8_t op) {
    const uint8_t raw = deinst(op);
    const uint8_t c_raw = _PyOpcode_Caches[raw];
    const uint8_t c_base = _PyOpcode_Caches[base_opcode(raw)];
    return c_raw > c_base ? c_raw : c_base;
}

static int map_binop(uint32_t arg) {
    static const int8_t kMap[26] = {
        [NB_ADD] = V16_BIN_ADD + 1,               [NB_INPLACE_ADD] = V16_BIN_ADD + 1,
        [NB_SUBTRACT] = V16_BIN_SUB + 1,          [NB_INPLACE_SUBTRACT] = V16_BIN_SUB + 1,
        [NB_MULTIPLY] = V16_BIN_MUL + 1,          [NB_INPLACE_MULTIPLY] = V16_BIN_MUL + 1,
        [NB_TRUE_DIVIDE] = V16_BIN_TRUE_DIV + 1,  [NB_INPLACE_TRUE_DIVIDE] = V16_BIN_TRUE_DIV + 1,
        [NB_FLOOR_DIVIDE] = V16_BIN_FLOOR_DIV + 1,[NB_INPLACE_FLOOR_DIVIDE] = V16_BIN_FLOOR_DIV + 1,
        [NB_REMAINDER] = V16_BIN_MOD + 1,         [NB_INPLACE_REMAINDER] = V16_BIN_MOD + 1,
        [NB_AND] = V16_BIN_BIT_AND + 1,           [NB_INPLACE_AND] = V16_BIN_BIT_AND + 1,
        [NB_OR] = V16_BIN_BIT_OR + 1,             [NB_INPLACE_OR] = V16_BIN_BIT_OR + 1,
        [NB_XOR] = V16_BIN_BIT_XOR + 1,           [NB_INPLACE_XOR] = V16_BIN_BIT_XOR + 1,
        [NB_LSHIFT] = V16_BIN_LSHIFT + 1,         [NB_INPLACE_LSHIFT] = V16_BIN_LSHIFT + 1,
        [NB_RSHIFT] = V16_BIN_RSHIFT + 1,         [NB_INPLACE_RSHIFT] = V16_BIN_RSHIFT + 1,
    };
    return (arg < 26u && kMap[arg] != 0) ? (int)(kMap[arg] - 1) : -1;
}

static int has_active_or_registered_monitoring(PyThreadState *ts) {
    if (ts == NULL || ts->interp == NULL) return 0;
    PyInterpreterState *interp = ts->interp;
#ifdef Py_GIL_DISABLED
    if (_Py_atomic_load_ptr_acquire((const void *)&ts->c_tracefunc) != NULL ||
        _Py_atomic_load_ptr_acquire((const void *)&ts->c_profilefunc) != NULL ||
        _Py_atomic_load_ssize_acquire(&interp->sys_tracing_threads) != 0 ||
        _Py_atomic_load_ssize_acquire(&interp->sys_profiling_threads) != 0)
        return 1;
    for (size_t i = 0; i < _PY_MONITORING_UNGROUPED_EVENTS; ++i)
        if (_Py_atomic_load_uint8(&interp->monitors.tools[i]) != 0u) return 1;
    for (int tid = 0; tid < PY_MONITORING_TOOL_IDS; ++tid)
        if (_Py_atomic_load_ptr_acquire((const void *)&interp->monitoring_tool_names[tid]) != NULL)
            return 1;
    return 0;
#else
    _Static_assert(sizeof(interp->monitors.tools) == 16, "monitors.tools size mismatch");
    uint64_t m0 = 0u, m1 = 0u;
    memcpy(&m0, interp->monitors.tools, 8);
    memcpy(&m1, interp->monitors.tools + 8, 8);
    uintptr_t acc = (uintptr_t)ts->c_tracefunc | (uintptr_t)ts->c_profilefunc |
                    (uintptr_t)interp->sys_tracing_threads |
                    (uintptr_t)interp->sys_profiling_threads | (uintptr_t)(m0 | m1);
    for (int tid = 0; tid < PY_MONITORING_TOOL_IDS; ++tid)
        acc |= (uintptr_t)interp->monitoring_tool_names[tid];
    return acc != 0u;
#endif
}

#define ABI_S(S)    0u, sizeof(S)
#define ABI_F(S, F) offsetof(S, F), sizeof(((S *)0)->F)

uint64_t v16_abi_layout_hash(void) {
    static const size_t kPairs[] = {
        ABI_S(V16AbiLayout),
        ABI_F(V16AbiLayout, py_major), ABI_F(V16AbiLayout, py_minor), ABI_F(V16AbiLayout, struct_size),
        ABI_F(V16AbiLayout, caps), ABI_F(V16AbiLayout, iter_stack_slots), ABI_F(V16AbiLayout, is_free_threaded),
        ABI_F(V16AbiLayout, pyobject_size), ABI_F(V16AbiLayout, ob_type_off), ABI_F(V16AbiLayout, ob_tid_off),
        ABI_F(V16AbiLayout, ob_ref_local_off), ABI_F(V16AbiLayout, ob_ref_shared_off), ABI_F(V16AbiLayout, pyfloat_fval_off),
        ABI_F(V16AbiLayout, codeunit_size), ABI_F(V16AbiLayout, pycode_size), ABI_F(V16AbiLayout, pydictv_valid_off),
        ABI_F(V16AbiLayout, pydictv_values_off), ABI_F(V16AbiLayout, eval_breaker_off),
        ABI_S(V16CodeMeta),
        ABI_F(V16CodeMeta, argcount), ABI_F(V16CodeMeta, kwonlyargcount), ABI_F(V16CodeMeta, nlocals),
        ABI_F(V16CodeMeta, flags), ABI_F(V16CodeMeta, code_len), ABI_F(V16CodeMeta, units),
        ABI_F(V16CodeMeta, consts), ABI_F(V16CodeMeta, names),
        ABI_S(V16DecodedInstr),
        ABI_F(V16DecodedInstr, op), ABI_F(V16DecodedInstr, offset),
        ABI_F(V16DecodedInstr, arg), ABI_F(V16DecodedInstr, aux), ABI_F(V16DecodedInstr, target),
        ABI_F(V16DecodedInstr, obj_const),
        ABI_S(V16FnInfo),
        ABI_F(V16FnInfo, code), ABI_F(V16FnInfo, globals), ABI_F(V16FnInfo, builtins),
        ABI_F(V16FnInfo, is_plain), ABI_F(V16FnInfo, has_exception_table),
        ABI_S(V16JitRuntime),
        ABI_F(V16JitRuntime, eval_breaker_ptr), ABI_F(V16JitRuntime, clean_eval_breaker),
        ABI_F(V16JitRuntime, libm_table),
        ABI_S(V16DeoptSlot),
        ABI_F(V16DeoptSlot, tag), ABI_F(V16DeoptSlot, a),
        ABI_F(V16DeoptSlot, b), ABI_F(V16DeoptSlot, c),
    };
    uint64_t h = UINT64_C(0xcbf29ce484222325);
    for (size_t i = 0; i < sizeof(kPairs) / sizeof(kPairs[0]); ++i)
        h = (h ^ (uint64_t)kPairs[i]) * UINT64_C(0x100000001b3);
    return h;
}

#undef ABI_F
#undef ABI_S

void v16_get_abi_layout(V16AbiLayout *out) {
    if (out == NULL) return;
    *out = (V16AbiLayout){
        .py_major = (uint32_t)PY_MAJOR_VERSION, .py_minor = (uint32_t)PY_MINOR_VERSION,
        .struct_size = sizeof(V16AbiLayout),
        .caps = V16_CAP_PEP669_MONITORING | V16_CAP_TYPE_WATCHER | V16_CAP_EVAL_BREAKER_POLL,
        .iter_stack_slots = 2u, .pyobject_size = sizeof(PyObject),
        .ob_type_off = offsetof(PyObject, ob_type),
        .pyfloat_fval_off = offsetof(PyFloatObject, ob_fval),
        .codeunit_size = sizeof(_Py_CODEUNIT), .pycode_size = sizeof(PyCodeObject),
        .pydictv_valid_off = offsetof(PyDictValues, valid),
        .pydictv_values_off = offsetof(PyDictValues, values),
        .eval_breaker_off = offsetof(PyThreadState, eval_breaker),
#ifdef Py_GIL_DISABLED
        .is_free_threaded = 1u, .ob_tid_off = offsetof(PyObject, ob_tid),
        .ob_ref_local_off = offsetof(PyObject, ob_ref_local),
        .ob_ref_shared_off = offsetof(PyObject, ob_ref_shared),
#endif
    };
#ifdef Py_GIL_DISABLED
    out->caps |= V16_CAP_FREE_THREADED;
#endif
}

int v16_code_meta(PyObject *code, V16CodeMeta *out) {
    if (code == NULL || out == NULL || !PyCode_Check(code)) return 0;
    const PyCodeObject *co = (const PyCodeObject *)code;
    *out = (V16CodeMeta){
        co->co_argcount, co->co_kwonlyargcount, co->co_nlocals, co->co_flags,
        (size_t)Py_SIZE(co), (const uint16_t *)_PyCode_CODE(co), co->co_consts, co->co_names,
    };
    return out->units != NULL && co->co_argcount >= 0 && co->co_kwonlyargcount >= 0 &&
           co->co_nlocals >= 0;
}

static void set_op(V16DecodedInstr *out, uint32_t op, uint32_t arg, uint32_t aux) {
    out->op = op;
    out->arg = arg;
    out->aux = aux;
}

typedef struct {
    uint32_t start;
    uint32_t next;
    uint32_t arg;
    uint8_t op;
} V16PhysInstr;

static int read_phys_instr(
    const PyCodeObject *code_opt, const uint16_t *units, size_t len, size_t *ip, V16PhysInstr *out
) {
    const size_t start = *ip;
    uint32_t ext = 0u;
    uint32_t ext_n = 0u;
    uint32_t arg = 0u;
    uint8_t op = 0u;
    size_t cur = start;
    for (;;) {
        if (cur >= len) return 0;
        const uint16_t w = _Py_atomic_load_uint16_relaxed(&units[cur]);
        uint8_t raw = (uint8_t)(w & 0xFFu);
        uint32_t byte_arg = (uint32_t)(w >> 8);
        if (code_opt != NULL &&
            (raw == INSTRUMENTED_LINE || raw == INSTRUMENTED_INSTRUCTION)) {
            if (cur > (size_t)INT_MAX) return 0;
            const _Py_CODEUNIT bcu = _Py_GetBaseCodeUnit((PyCodeObject *)code_opt, (int)cur);
            raw = bcu.op.code;
            byte_arg = (uint32_t)bcu.op.arg;
        }
        op = base_opcode(raw);
        arg = (ext << 8) | byte_arg;
        const size_t step = 1u + (size_t)inline_cache_units(raw);
        if (step > len - cur) return 0;
        cur += step;
        if (op != EXTENDED_ARG) break;
        ext = arg;
        if (++ext_n > 4u) return 0;
    }
    *ip = cur;
    *out = (V16PhysInstr){(uint32_t)start, (uint32_t)cur, arg, op};
    return 1;
}

int v16_decode_instr(const uint16_t *units, size_t len, size_t *ip, V16DecodedInstr *out) {
    if (units == NULL || ip == NULL || out == NULL) return -1;
    if (*ip >= len) return 0;
    memset(out, 0, sizeof(*out));
    V16PhysInstr phys;
    if (!read_phys_instr(NULL, units, len, ip, &phys)) return -1;
    const uint8_t op = phys.op;
    const uint32_t arg = phys.arg;
    const size_t cur = (size_t)phys.next;
    out->offset = phys.start;
    out->arg = arg;

    switch (op) {
        case NOP: case RESUME: case NOT_TAKEN:
            set_op(out, V16_OP_NOP, 0u, 0u);
            break;
        case LOAD_FAST: case LOAD_FAST_BORROW: case LOAD_FAST_CHECK:
            out->op = V16_OP_LOAD_FAST;
            break;
        case LOAD_FAST_LOAD_FAST: case LOAD_FAST_BORROW_LOAD_FAST_BORROW:
            set_op(out, V16_OP_LOAD_FAST_PAIR, arg >> 4, arg & 0xFu);
            break;
        case STORE_FAST:
            out->op = V16_OP_STORE_FAST;
            break;
        case STORE_FAST_STORE_FAST:
            set_op(out, V16_OP_STORE_FAST_PAIR, arg >> 4, arg & 0xFu);
            break;
        case STORE_FAST_LOAD_FAST:
            set_op(out, V16_OP_STORE_LOAD_FAST, arg >> 4, arg & 0xFu);
            break;
        case LOAD_CONST:
            out->op = V16_OP_LOAD_CONST;
            break;
        case LOAD_SMALL_INT:
            out->op = V16_OP_LOAD_SMALL_INT;
            break;
        case LOAD_COMMON_CONSTANT: {
            PyThreadState *ts = current_tstate();
            if (ts == NULL || ts->interp == NULL || arg >= NUM_COMMON_CONSTANTS) return -1;
            set_op(out, V16_OP_LOAD_OBJECT, 0u, 0u);
            out->obj_const = ts->interp->common_consts[arg];
            break;
        }
        case LOAD_GLOBAL:
            set_op(out, V16_OP_LOAD_GLOBAL, arg >> 1, arg & 1u);
            break;
        case LOAD_ATTR:
            set_op(out, V16_OP_LOAD_ATTR, arg >> 1, arg & 1u);
            break;
        case BINARY_OP: {
            const int bop = map_binop(arg);
            if (bop >= 0) set_op(out, V16_OP_BINARY_OP, (uint32_t)bop, 0u);
            else set_op(out, V16_OP_UNSUPPORTED, (uint32_t)op, 0u);
            break;
        }
        case UNARY_NEGATIVE:
            out->op = V16_OP_UNARY_NEG;
            break;
        case UNARY_INVERT:
            out->op = V16_OP_UNARY_INVERT;
            break;
        case UNARY_NOT:
            out->op = V16_OP_UNARY_NOT;
            break;
        case COMPARE_OP:
            if ((arg >> 5) > V16_CMP_GE) return -1;
            set_op(out, V16_OP_COMPARE_OP, arg >> 5, 0u);
            break;
        case TO_BOOL:
            out->op = V16_OP_TO_BOOL;
            break;
        case POP_JUMP_IF_FALSE: case POP_JUMP_IF_TRUE: case POP_JUMP_IF_NONE:
        case POP_JUMP_IF_NOT_NONE: case JUMP_FORWARD: case FOR_ITER:
            if ((size_t)arg > len - cur) return -1;
            out->target = (uint32_t)(cur + (size_t)arg);
            if (op == JUMP_FORWARD) out->op = V16_OP_JUMP;
            else if (op == FOR_ITER) out->op = V16_OP_FOR_ITER;
            else if (op == POP_JUMP_IF_FALSE || op == POP_JUMP_IF_TRUE)
                set_op(out, V16_OP_POP_JUMP_IF, arg, op == POP_JUMP_IF_TRUE);
            else
                set_op(out, V16_OP_POP_JUMP_NONE, arg, op == POP_JUMP_IF_NONE);
            break;
        case JUMP_BACKWARD: case JUMP_BACKWARD_NO_INTERRUPT:
            if ((size_t)arg > cur) return -1;
            set_op(out, V16_OP_JUMP, arg, 1u);
            out->target = (uint32_t)(cur - (size_t)arg);
            break;
        case GET_ITER:
            out->op = V16_OP_GET_ITER;
            break;
        case POP_ITER:
            out->op = V16_OP_POP_ITER;
            break;
        case END_FOR: case POP_TOP:
            out->op = V16_OP_POP_TOP;
            break;
        case PUSH_NULL:
            out->op = V16_OP_PUSH_NULL;
            break;
        case COPY:
            out->op = V16_OP_COPY;
            break;
        case SWAP:
            out->op = V16_OP_SWAP;
            break;
        case CALL:
            out->op = V16_OP_CALL;
            break;
        case BUILD_TUPLE:
            out->op = V16_OP_BUILD_TUPLE;
            break;
        case RETURN_VALUE:
            out->op = V16_OP_RETURN_VALUE;
            break;
        default:
            set_op(out, V16_OP_UNSUPPORTED, (uint32_t)op, 0u);
            break;
    }
    return 1;
}

#if defined(__GNUC__) || defined(__clang__)
#define V16_COLD_NOINLINE __attribute__((noinline, cold))
#define V16_ALWAYS_INLINE static inline __attribute__((always_inline))
#else
#define V16_COLD_NOINLINE
#define V16_ALWAYS_INLINE static inline
#endif

static V16_COLD_NOINLINE uint32_t unbox_bigint_slow(PyObject *obj, uint64_t *bits) {
    int ovf = 0;
    long long val = PyLong_AsLongLongAndOverflow(obj, &ovf);
    if (ovf == 0 && !(val == -1 && PyErr_Occurred())) {
        *bits = (uint64_t)(int64_t)val;
        return V16_SCALAR_I64;
    }
    if (PyErr_Occurred()) PyErr_Clear();
    return V16_SCALAR_OTHER;
}

V16_ALWAYS_INLINE uint32_t unbox_num_fast(PyObject *obj, uint64_t *bits) {
    if (obj == NULL) return V16_SCALAR_OTHER;
    if (_PyLong_CheckExactAndCompact(obj)) {
        *bits = (uint64_t)(int64_t)_PyLong_CompactValue((const PyLongObject *)obj);
        return V16_SCALAR_I64;
    }
    if (PyFloat_CheckExact(obj)) {
        double d = PyFloat_AS_DOUBLE(obj);
        memcpy(bits, &d, sizeof(d));
        return V16_SCALAR_F64;
    }
    if (PyLong_CheckExact(obj)) return unbox_bigint_slow(obj, bits);
    return V16_SCALAR_OTHER;
}

V16_ALWAYS_INLINE uint32_t unbox_arg_scalar(PyObject *arg, uint64_t *bits) {
    const uint32_t tag = unbox_num_fast(arg, bits);
    if (tag != V16_SCALAR_OTHER) return tag;
    if (arg == Py_True || arg == Py_False) {
        *bits = (uint64_t)(arg == Py_True);
        return V16_SCALAR_BOOL;
    }
    return V16_SCALAR_OTHER;
}

uint32_t v16_unbox_scalar(PyObject *obj, uint64_t *bits) {
    uint64_t tmp = 0u;
    uint32_t tag = unbox_arg_scalar(obj, &tmp);
    if (tag == V16_SCALAR_OTHER && obj == Py_None) {
        tag = V16_SCALAR_NONE;
    }
    if (bits != NULL) *bits = tmp;
    return tag;
}

static _Atomic(V16SlowVc) g_slow_vc = NULL;

#if defined(__GNUC__) || defined(__clang__)
#define V16_NOINLINE __attribute__((noinline))
#else
#define V16_NOINLINE
#endif

#ifndef Py_GIL_DISABLED
_Alignas(64) static V16HotSlot g_hot_slots[V16_HOT_SLOTS];
static uint64_t            g_hot_epoch   = 1u;
static const void*         g_libm_table  = NULL;
static PyInterpreterState *g_main_interp = NULL;
static PyLongObject*       g_small_ints  = NULL;

V16_ALWAYS_INLINE int has_interp_monitoring(PyInterpreterState *interp) {
    if (interp == NULL) return 1;
    uint64_t m0 = 0u, m1 = 0u;
    memcpy(&m0, interp->monitors.tools, 8);
    memcpy(&m1, interp->monitors.tools + 8, 8);
    uintptr_t acc = (uintptr_t)interp->sys_tracing_threads |
                    (uintptr_t)interp->sys_profiling_threads | (uintptr_t)(m0 | m1);
    for (int tid = 0; tid < PY_MONITORING_TOOL_IDS; ++tid)
        acc |= (uintptr_t)interp->monitoring_tool_names[tid];
    return acc != 0u;
}

V16_ALWAYS_INLINE int enter_unbox(
    PyObject* func, PyObject* const* args, size_t nargs, uint64_t* raw, uint64_t* sig_out
) {
    const PyFunctionObject* fo = (const PyFunctionObject*)func;
    if (((uintptr_t)fo->func_defaults | (uintptr_t)fo->func_kwdefaults | (uintptr_t)fo->func_closure
        )
        != 0u)
        return 0;
    uint64_t sig = 0u;
    for (size_t i = 0; i < nargs; ++i) {
        const uint32_t tag = unbox_arg_scalar(args[i], &raw[i]);
        if (tag == V16_SCALAR_OTHER) return 0;
        sig |= (uint64_t)tag << (2u * i);
    }
    *sig_out = sig;
    return 1;
}

V16_ALWAYS_INLINE PyObject *box_hot_scalar(uint64_t bits, uint8_t tag) {
    if (tag == V16_SCALAR_I64) {
        int64_t iv = (int64_t)bits;
        return (g_small_ints != NULL && _PY_IS_SMALL_INT(iv))
            ? (PyObject *)&g_small_ints[iv]
            : PyLong_FromLongLong((long long)iv);
    }
    if (tag == V16_SCALAR_F64) {
        double dv;
        memcpy(&dv, &bits, sizeof(dv));
        return PyFloat_FromDouble(dv);
    }
    return PyBool_FromLong(bits != 0u);
}

static V16_NOINLINE PyObject *box_hot_tuple(
    const uint64_t *out_bits, uint16_t ret_tags, uint8_t ret_arity
) {
    PyObject *tup = PyTuple_New((Py_ssize_t)ret_arity);
    if (tup == NULL) return NULL;
    for (uint8_t k = 0; k < ret_arity; ++k) {
        PyObject *item = box_hot_scalar(out_bits[k], (uint8_t)((ret_tags >> (2u * k)) & 3u));
        if (item == NULL) {
            Py_DECREF(tup);
            return NULL;
        }
        PyTuple_SET_ITEM(tup, k, item);
    }
    return tup;
}

V16_ALWAYS_INLINE const V16HotSlot *hot_match(
    PyObject*         func,
    PyObject* const*  args,
    size_t            nargs,
    uint64_t*         raw,
    const uintptr_t** eb_ptr,
    uint64_t*         clean_val
) {
    uint64_t sig = 0u;
    if (!enter_unbox(func, args, nargs, raw, &sig)) return NULL;
    const V16HotSlot* slot
        = v16_hot_cache_lookup(g_hot_slots, g_hot_epoch, (uintptr_t)func, sig, (uint8_t)nargs);
    if (slot == NULL) return NULL;
    if (slot->has_safepoint && !v16_eval_breaker_snapshot(eb_ptr, clean_val)) return NULL;
    return slot;
}

V16_ALWAYS_INLINE PyObject *hot_exec(
    const V16HotSlot* slot,
    PyObject*         func,
    PyObject* const*  args,
    size_t            nargsf,
    const uint64_t*   raw,
    const uintptr_t*  eb_ptr,
    uint64_t          clean_val
) {
    uint64_t            out_bits[8];
    const V16JitRuntime rt = {eb_ptr, (uintptr_t)clean_val, g_libm_table};
    const int32_t       st = slot->entry(raw, &rt, out_bits);
    if (st != 0)
        return atomic_load_explicit(&g_slow_vc, memory_order_acquire)(func, args, nargsf, NULL, st);
    /* GIL-serialized single writer (#ifndef Py_GIL_DISABLED): relaxed atomic R/W
     * avoids C11/Rust data-race UB with AtomicU64 readers without hot LOCK XADD. */
    atomic_store_explicit(
        &slot->counters[0],
        atomic_load_explicit(&slot->counters[0], memory_order_relaxed) + 1u,
        memory_order_relaxed
    );
    if (slot->ret_arity == 1u) return box_hot_scalar(out_bits[0], (uint8_t)(slot->ret_tags & 3u));
    return box_hot_tuple(out_bits, slot->ret_tags, slot->ret_arity);
}

static V16_NOINLINE PyObject *trampoline_wide(
    PyObject *func, PyObject *const *args, size_t nargsf, size_t nargs
) {
    uint64_t          raw[32];
    const uintptr_t*  eb_ptr    = NULL;
    uint64_t          clean_val = 0u;
    const V16HotSlot* slot      = hot_match(func, args, nargs, raw, &eb_ptr, &clean_val);
    if (slot != NULL) return hot_exec(slot, func, args, nargsf, raw, eb_ptr, clean_val);
    return atomic_load_explicit(&g_slow_vc, memory_order_acquire)(func, args, nargsf, NULL, 0);
}
#endif

static PyObject *vectorcall_trampoline(
    PyObject *func, PyObject *const *args, size_t nargsf, PyObject *kwnames
) {
#ifndef Py_GIL_DISABLED
    const size_t nargs = PyVectorcall_NARGS(nargsf);
    if (kwnames == NULL && nargs <= 8u && !has_interp_monitoring(g_main_interp)) {
        uint64_t          raw[8];
        const uintptr_t*  eb_ptr    = NULL;
        uint64_t          clean_val = 0u;
        const V16HotSlot* slot      = hot_match(func, args, nargs, raw, &eb_ptr, &clean_val);
        if (slot != NULL) return hot_exec(slot, func, args, nargsf, raw, eb_ptr, clean_val);
    }
    if (kwnames == NULL && nargs > 8u && nargs <= 32u && !has_interp_monitoring(g_main_interp))
        return trampoline_wide(func, args, nargsf, nargs);
#endif
    return atomic_load_explicit(&g_slow_vc, memory_order_acquire)(func, args, nargsf, kwnames, 0);
}

vectorcallfunc v16_hot_init(V16SlowVc slow_vc, const void *libm_table) {
    atomic_store_explicit(&g_slow_vc, slow_vc, memory_order_release);
#ifndef Py_GIL_DISABLED
    g_libm_table = libm_table;
    g_main_interp = PyInterpreterState_Main();
    g_small_ints = g_main_interp == NULL
        ? NULL
        : &g_main_interp->runtime->static_objects.singletons.small_ints[_PY_NSMALLNEGINTS];
#else
    (void)libm_table;
#endif
    return vectorcall_trampoline;
}

void v16_hot_bump(void) {
#ifndef Py_GIL_DISABLED
    v16_hot_cache_bump(g_hot_slots, &g_hot_epoch);
#endif
}

void v16_hot_evict(uintptr_t key) {
#ifndef Py_GIL_DISABLED
    v16_hot_cache_evict(g_hot_slots, g_hot_epoch, key);
#else
    (void)key;
#endif
}

uint32_t v16_hot_count(uintptr_t key) {
#ifndef Py_GIL_DISABLED
    return v16_hot_cache_count(g_hot_slots, g_hot_epoch, key);
#else
    (void)key;
    return 0u;
#endif
}

void v16_hot_put(
    uintptr_t key, uint64_t sig, uint8_t arity, V16JitEntry entry, void *counters,
    uint16_t ret_tags, uint8_t ret_arity, uint8_t has_safepoint
) {
#ifndef Py_GIL_DISABLED
    v16_hot_cache_put(
        g_hot_slots,
        g_hot_epoch,
        (V16HotSlot){
            .func_key      = key,
            .entry         = entry,
            .counters      = (_Atomic(uint64_t)*)counters,
            .sig_bits      = sig,
            .ret_tags      = ret_tags,
            .arity         = arity,
            .ret_arity     = ret_arity,
            .has_safepoint = has_safepoint,
        }
    );
#else
    (void)(key + sig + arity + ret_tags + ret_arity + has_safepoint + (uintptr_t)entry + (uintptr_t)counters);
#endif
}

V16_ALWAYS_INLINE uint32_t enter_check_fn(
    PyThreadState *ts, PyObject *func, size_t nargs, size_t max_nargs
) {
    if (has_active_or_registered_monitoring(ts)) return V16_ENTER_OBSERVED;
    const PyFunctionObject *fo = (const PyFunctionObject *)func;
#ifdef Py_GIL_DISABLED
    int plain = 0;
    int arity_ok = 0;
    Py_BEGIN_CRITICAL_SECTION(func);
    plain = (fo->func_defaults == NULL && fo->func_kwdefaults == NULL && fo->func_closure == NULL);
    if (plain && nargs <= max_nargs && fo->func_code != NULL) {
        arity_ok = (((const PyCodeObject *)fo->func_code)->co_argcount == (int)nargs);
    }
    Py_END_CRITICAL_SECTION();
    if (!plain) return V16_ENTER_NOT_PLAIN;
    if (nargs > max_nargs || !arity_ok) return V16_ENTER_BAD_ARGS;
#else
    if (((uintptr_t)fo->func_defaults | (uintptr_t)fo->func_kwdefaults |
         (uintptr_t)fo->func_closure) != 0u)
        return V16_ENTER_NOT_PLAIN;
    if (nargs > max_nargs || fo->func_code == NULL ||
        ((const PyCodeObject *)fo->func_code)->co_argcount != (int)nargs)
        return V16_ENTER_BAD_ARGS;
#endif
    return V16_ENTER_OK;
}

uint32_t v16_enter_fast(
    PyObject *func, PyObject *const *args, size_t nargs, uint64_t raw[8], uint16_t *sig_bits
) {
    const uint32_t st = enter_check_fn(current_tstate(), func, nargs, 8u);
    if (st != V16_ENTER_OK) {
        *sig_bits = 0u;
        return st;
    }
    uint16_t sig = 0u;
    for (size_t i = 0; i < nargs; ++i) {
        const uint32_t tag = unbox_arg_scalar(args[i], &raw[i]);
        if (tag == V16_SCALAR_OTHER) {
            *sig_bits = 0u;
            return V16_ENTER_BAD_ARGS;
        }
        sig |= (uint16_t)(tag << (2u * i));
    }
    *sig_bits = sig;
    return V16_ENTER_OK;
}

uint32_t v16_enter_wide(
    PyObject *func, PyObject *const *args, size_t nargs, uint64_t *raw_out, uint8_t *tags_out
) {
    const uint32_t st = enter_check_fn(current_tstate(), func, nargs, (size_t)UINT16_MAX);
    if (st != V16_ENTER_OK) return st;
    for (size_t i = 0; i < nargs; ++i) {
        const uint32_t tag = unbox_arg_scalar(args[i], &raw_out[i]);
        if (tag == V16_SCALAR_OTHER) return V16_ENTER_BAD_ARGS;
        tags_out[i] = (uint8_t)tag;
    }
    return V16_ENTER_OK;
}

int v16_eval_breaker_snapshot(const uintptr_t **eb_ptr, uint64_t *clean_val) {
    PyThreadState *ts = current_tstate();
    if (ts == NULL || ts->interp == NULL) return 0;
#ifdef Py_GIL_DISABLED
    atomic_thread_fence(memory_order_seq_cst);
#endif
    if (has_active_or_registered_monitoring(ts)) return 0;
    const uintptr_t mask = (uintptr_t)_PY_EVAL_EVENTS_MASK;
    const uintptr_t instr_ver =
        _Py_atomic_load_uintptr_acquire(&ts->interp->ceval.instrumentation_version);
    const uintptr_t cur = _Py_atomic_load_uintptr_acquire(&ts->eval_breaker);
    if ((instr_ver & mask) != 0u || (cur & ~mask) != instr_ver) return 0;
    *eb_ptr = (const uintptr_t *)&ts->eval_breaker;
    *clean_val = (uint64_t)instr_ver;
    return 1;
}

int v16_handle_pending_eval(void) {
    PyThreadState *ts = current_tstate();
    if (ts == NULL) return PyErr_CheckSignals();
    if ((_Py_atomic_load_uintptr_acquire(&ts->eval_breaker) & _PY_EVAL_EVENTS_MASK) == 0u)
        return 0;
    return _Py_HandlePending(ts);
}

uint32_t v16_classify_builtin(PyObject *obj) {
    if (obj == (PyObject *)&PyRange_Type) return V16_BUILTIN_RANGE;
    if (obj == (PyObject *)&PyLong_Type) return V16_BUILTIN_INT;
    if (obj == (PyObject *)&PyFloat_Type) return V16_BUILTIN_FLOAT;
    return V16_BUILTIN_NONE;
}

vectorcallfunc v16_fn_get_vectorcall(PyObject *fn) {
    if (fn == NULL || !PyFunction_Check(fn)) return NULL;
    const PyFunctionObject *fo = (const PyFunctionObject *)fn;
#ifdef Py_GIL_DISABLED
    return (vectorcallfunc)_Py_atomic_load_ptr_acquire((const void *)&fo->vectorcall);
#else
    return fo->vectorcall;
#endif
}

vectorcallfunc v16_fn_stock_vectorcall(void) {
    return PyFunction_Type.tp_vectorcall;
}

void v16_fn_set_vectorcall(PyObject *fn, vectorcallfunc vc) {
    if (fn == NULL || !PyFunction_Check(fn)) return;
    PyFunctionObject *fo = (PyFunctionObject *)fn;
#ifdef Py_GIL_DISABLED
    _Py_atomic_store_ptr_release((void *)&fo->vectorcall, (void *)vc);
#else
    PyFunction_SetVectorcall(fo, vc);
#endif
}

int v16_fn_snapshot(PyObject *fn, V16FnInfo *out) {
    if (out == NULL) return 0;
    *out = (V16FnInfo){0};
    if (fn == NULL || !PyFunction_Check(fn)) return 0;
    PyFunctionObject *fo = (PyFunctionObject *)fn;
#ifdef Py_GIL_DISABLED
    Py_BEGIN_CRITICAL_SECTION(fn);
#endif
    uint8_t has_exc = 0u;
    if (fo->func_code != NULL && PyCode_Check(fo->func_code)) {
        const PyCodeObject *co = (const PyCodeObject *)fo->func_code;
        has_exc = (co->co_exceptiontable != NULL && PyBytes_Check(co->co_exceptiontable) &&
                   PyBytes_GET_SIZE(co->co_exceptiontable) > 0)
                      ? 1u
                      : 0u;
    }
    *out = (V16FnInfo){
        Py_XNewRef(fo->func_code), Py_XNewRef(fo->func_globals), Py_XNewRef(fo->func_builtins),
        (fo->func_defaults == NULL && fo->func_kwdefaults == NULL && fo->func_closure == NULL),
        has_exc,
    };
#ifdef Py_GIL_DISABLED
    Py_END_CRITICAL_SECTION();
#endif
    return 1;
}

static _Atomic(V16FuncEventCb) g_func_cb = NULL;
static _Atomic(V16DictEventCb) g_dict_cb = NULL;

static int func_watcher_trampoline(PyFunction_WatchEvent ev, PyFunctionObject *fn, PyObject *nv) {
    (void)nv;
    V16FuncEventCb cb = atomic_load_explicit(&g_func_cb, memory_order_acquire);
    if (cb == NULL || fn == NULL) return 0;
    uint32_t norm = V16_FUNC_EV_OTHER;
    if (ev == PyFunction_EVENT_CREATE) norm = V16_FUNC_EV_CREATE;
    else if (ev == PyFunction_EVENT_DESTROY) norm = V16_FUNC_EV_DESTROY;
    else if (ev == PyFunction_EVENT_MODIFY_CODE || ev == PyFunction_EVENT_MODIFY_DEFAULTS ||
             ev == PyFunction_EVENT_MODIFY_KWDEFAULTS)
        norm = V16_FUNC_EV_INVALIDATE;
    cb(norm, (PyObject *)fn);
    return 0;
}

static int dict_watcher_trampoline(PyDict_WatchEvent ev, PyObject *d, PyObject *k, PyObject *nv) {
    (void)nv;
    V16DictEventCb cb = atomic_load_explicit(&g_dict_cb, memory_order_acquire);
    if (cb != NULL && d != NULL)
        cb(ev == PyDict_EVENT_DEALLOCATED ? V16_DICT_EV_DEALLOCATED : V16_DICT_EV_MUTATED, d, k);
    return 0;
}

int v16_register_watchers(V16FuncEventCb fcb, V16DictEventCb dcb, int *func_id, int *dict_id) {
    if (func_id == NULL || dict_id == NULL) return -1;
    *func_id = *dict_id = -1;
    atomic_store_explicit(&g_dict_cb, dcb, memory_order_release);
    atomic_store_explicit(&g_func_cb, fcb, memory_order_release);
    int did = PyDict_AddWatcher(dict_watcher_trampoline);
    int fid = did >= 0 ? PyFunction_AddWatcher(func_watcher_trampoline) : -1;
    if (did < 0 || fid < 0) {
        PyErr_Clear();
        if (did >= 0) PyDict_ClearWatcher(did);
        return -1;
    }
    *dict_id = did;
    *func_id = fid;
    return 0;
}

uint32_t v16_dict_key_ascii(PyObject *key, const uint8_t **ptr, size_t *len) {
    if (key == NULL || !PyUnicode_CheckExact(key)) return V16_KEY_WILDCARD;
    if (!PyUnicode_IS_ASCII(key)) return V16_KEY_NON_ASCII_EXACT;
    if (ptr != NULL) *ptr = (const uint8_t *)PyUnicode_1BYTE_DATA(key);
    if (len != NULL) *len = (size_t)PyUnicode_GET_LENGTH(key);
    return V16_KEY_ASCII;
}

int v16_watch_dict(int watcher_id, PyObject *dict) {
    if (watcher_id < 0 || dict == NULL || !PyDict_Check(dict)) return -1;
    if (PyDict_Watch(watcher_id, dict) == 0) return 0;
    PyErr_Clear();
    return -1;
}

PyObject *v16_dict_get_item_ref(PyObject *dict, PyObject *key) {
    if (dict == NULL || key == NULL || !PyDict_Check(dict) || !PyUnicode_CheckExact(key))
        return NULL;
    PyObject *val = NULL;
    const int rc = PyDict_GetItemRef(dict, key, &val);
    if (rc < 0) PyErr_Clear();
    return rc > 0 ? val : NULL;
}

static int append_dict_values(PyObject *dict, PyObject *dst, int want_modules) {
    if (dict == NULL || !PyDict_Check(dict)) return 1;
    Py_ssize_t pos = 0;
    PyObject *k = NULL, *v = NULL;
    int ok = 1;
    Py_BEGIN_CRITICAL_SECTION(dict);
    while (PyDict_Next(dict, &pos, &k, &v)) {
        if ((want_modules ? PyModule_Check(v) : PyFunction_Check(v)) &&
            PyList_Append(dst, v) < 0) {
            PyErr_Clear();
            ok = 0;
            break;
        }
    }
    Py_END_CRITICAL_SECTION();
    return ok;
}

PyObject *v16_collect_live_functions(PyObject *caller_globals) {
    PyObject *out = PyList_New(0);
    if (out == NULL) {
        PyErr_Clear();
        return NULL;
    }
    if (!append_dict_values(caller_globals, out, 0)) {
        Py_DECREF(out);
        return NULL;
    }
    PyObject *mods = PyList_New(0);
    if (mods != NULL && append_dict_values(PyImport_GetModuleDict(), mods, 1)) {
        for (Py_ssize_t i = 0; i < PyList_GET_SIZE(mods); ++i) {
            PyObject *md = PyModule_GetDict(PyList_GET_ITEM(mods, i));
            if (md != NULL && !append_dict_values(md, out, 0)) break;
            if (PyErr_Occurred()) PyErr_Clear();
        }
    } else if (PyErr_Occurred()) {
        PyErr_Clear();
    }
    Py_XDECREF(mods);
    return out;
}

static PyObject *box_deopt_slot(const V16DeoptSlot *s) {
    switch (s->tag) {
        case V16_DEOPT_NULL:
            return NULL;
        case V16_DEOPT_I64:
            return PyLong_FromLongLong((long long)s->a);
        case V16_DEOPT_F64: {
            double d;
            memcpy(&d, &s->a, sizeof(d));
            return PyFloat_FromDouble(d);
        }
        case V16_DEOPT_BOOL:
            return Py_NewRef(s->a ? Py_True : Py_False);
        case V16_DEOPT_BORROWED_OBJ:
            if (s->a == 0u) {
                PyErr_SetString(PyExc_ValueError, "null borrowed deopt object");
                return NULL;
            }
            return Py_NewRef((PyObject *)(uintptr_t)s->a);
        case V16_DEOPT_RANGE_ITER: {
            PyObject *r = PyObject_CallFunction(
                (PyObject *)&PyRange_Type, "LLL", (long long)s->a, (long long)s->b,
                (long long)s->c
            );
            if (r == NULL) return NULL;
            PyObject *it = PyObject_GetIter(r);
            Py_DECREF(r);
            return it;
        }
        default:
            PyErr_SetString(PyExc_ValueError, "invalid deopt slot tag");
            return NULL;
    }
}

static int fill_deopt_slots(
    const V16DeoptSlot* src, uint32_t n, PyObject** dst, int borrowed_only
) {
    for (uint32_t i = 0u; i < n; ++i) {
        if ((src[i].tag == V16_DEOPT_BORROWED_OBJ) != borrowed_only) continue;
        dst[i] = box_deopt_slot(&src[i]);
        if (dst[i] == NULL && src[i].tag != V16_DEOPT_NULL) return 0;
    }
    return 1;
}

static int is_push1_resume_op(uint8_t op) {
    switch (op) {
        case LOAD_FAST: case LOAD_FAST_BORROW: case LOAD_FAST_CHECK:
        case LOAD_CONST: case LOAD_SMALL_INT: case LOAD_COMMON_CONSTANT: case LOAD_DEREF:
        case STORE_FAST_LOAD_FAST: case UNARY_NEGATIVE: case UNARY_INVERT: case UNARY_NOT:
        case TO_BOOL: case CONVERT_VALUE: case FORMAT_SIMPLE: case BINARY_OP: case COMPARE_OP:
        case CONTAINS_OP: case IS_OP: case IMPORT_NAME: case BINARY_SLICE: case BUILD_TUPLE:
        case BUILD_LIST: case BUILD_SET: case BUILD_STRING: case BUILD_MAP:
        case CALL_INTRINSIC_1: case CALL_INTRINSIC_2:
            return 1;
        default:
            return 0;
    }
}

static int is_push0_resume_op(uint8_t op) {
    switch (op) {
        case RESUME: case COPY_FREE_VARS: case NOP: case NOT_TAKEN: case DELETE_FAST:
        case JUMP_FORWARD: case JUMP_BACKWARD: case JUMP_BACKWARD_NO_INTERRUPT:
        case STORE_FAST: case STORE_DEREF: case POP_TOP: case END_FOR:
        case POP_JUMP_IF_FALSE: case POP_JUMP_IF_TRUE: case POP_JUMP_IF_NONE: case POP_JUMP_IF_NOT_NONE:
        case STORE_FAST_STORE_FAST: case STORE_ATTR: case DELETE_SUBSCR: case STORE_SUBSCR:
        case RAISE_VARARGS:
            return 1;
        default:
            return 0;
    }
}

static _Atomic(uint32_t) g_verifier_oom_nth = 0u;
static _Atomic(size_t) g_last_verifier_bytes = 0u;

void v16_test_set_verifier_oom_nth(uint32_t nth) {
    atomic_store_explicit(&g_verifier_oom_nth, nth, memory_order_relaxed);
}

size_t v16_test_last_verifier_bytes(void) {
    return atomic_load_explicit(&g_last_verifier_bytes, memory_order_relaxed);
}

static void *verifier_alloc(size_t count, size_t elem_size, int zero, size_t *bytes_acc) {
    const size_t n = count > 0u ? count : 1u;
    if (n > SIZE_MAX / elem_size) return NULL;
    const size_t total = n * elem_size;
    uint32_t cur = atomic_load_explicit(&g_verifier_oom_nth, memory_order_relaxed);
    while (cur > 0u) {
        if (atomic_compare_exchange_weak_explicit(
                &g_verifier_oom_nth, &cur, cur - 1u,
                memory_order_relaxed, memory_order_relaxed)) {
            if (cur == 1u) return NULL;
            break;
        }
    }
    void *ptr = zero ? calloc(n, elem_size) : malloc(total);
    if (ptr != NULL && bytes_acc != NULL) {
        *bytes_acc += total;
    }
    return ptr;
}

static int has_loc_bit(const uint64_t *loc, uint32_t n_code_locals, uint32_t i) {
    return i < n_code_locals && (loc[i >> 6] & (UINT64_C(1) << (i & 63u))) != 0u;
}

static int set_loc_bit(uint64_t *loc, uint32_t n_code_locals, uint32_t i, int val) {
    if (i >= n_code_locals) return 0;
    if (val) {
        loc[i >> 6] |= (UINT64_C(1) << (i & 63u));
    } else {
        loc[i >> 6] &= ~(UINT64_C(1) << (i & 63u));
    }
    return 1;
}

static int32_t valid_kw_tuple_len(PyObject *kw, uint32_t max_kw_arg) {
    if (max_kw_arg == 0u || kw == NULL || !PyTuple_CheckExact(kw)) return 0;
    const Py_ssize_t nkw = PyTuple_GET_SIZE(kw);
    if (nkw <= 0 || (size_t)nkw > (size_t)max_kw_arg || (size_t)nkw > (size_t)INT32_MAX)
        return 0;
    for (Py_ssize_t i = 0; i < nkw; ++i) {
        PyObject *ki = PyTuple_GET_ITEM(kw, i);
        if (!PyUnicode_CheckExact(ki)) return 0;
        for (Py_ssize_t j = 0; j < i; ++j) {
            const int cmp = PyUnicode_Compare(ki, PyTuple_GET_ITEM(kw, j));
            if (cmp == 0 || (cmp < 0 && PyErr_Occurred())) {
                PyErr_Clear();
                return 0;
            }
        }
    }
    return (int32_t)nkw;
}

static int32_t const_kw_tuple_len(PyObject *co_consts, uint32_t arg, uint32_t max_kw_arg) {
    if (max_kw_arg == 0u || co_consts == NULL || !PyTuple_CheckExact(co_consts)) return 0;
    const Py_ssize_t n_consts = PyTuple_GET_SIZE(co_consts);
    if (n_consts <= 0 || (size_t)arg >= (size_t)n_consts) return 0;
    return valid_kw_tuple_len(PyTuple_GET_ITEM(co_consts, (Py_ssize_t)arg), max_kw_arg);
}

static int step_resume_op(
    uint8_t op, uint32_t arg, uint8_t *stk, int32_t *kwlen, int *sp_io, int max_stk,
    uint64_t *loc, uint32_t n_code_locals, int chk_loc, PyObject *co_consts, uint32_t max_kw_arg
) {
    if (chk_loc) {
        if ((op == LOAD_FAST || op == LOAD_FAST_BORROW) &&
            !has_loc_bit(loc, n_code_locals, arg))
            return 0;
        if (op == LOAD_FAST_CHECK && !set_loc_bit(loc, n_code_locals, arg, 1))
            return 0;
        if ((op == LOAD_FAST_LOAD_FAST || op == LOAD_FAST_BORROW_LOAD_FAST_BORROW) &&
            (!has_loc_bit(loc, n_code_locals, arg >> 4) ||
             !has_loc_bit(loc, n_code_locals, arg & 15u)))
            return 0;
        if (op == STORE_FAST) {
            if (!set_loc_bit(loc, n_code_locals, arg, 1)) return 0;
        } else if (op == STORE_FAST_STORE_FAST) {
            if (!set_loc_bit(loc, n_code_locals, arg >> 4, 1)) return 0;
            if (!set_loc_bit(loc, n_code_locals, arg & 15u, 1)) return 0;
        } else if (op == STORE_FAST_LOAD_FAST) {
            if (!set_loc_bit(loc, n_code_locals, arg >> 4, 1)) return 0;
            if (!has_loc_bit(loc, n_code_locals, arg & 15u)) return 0;
        } else if (op == DELETE_FAST) {
            if (!set_loc_bit(loc, n_code_locals, arg, 0)) return 0;
        }
    }
    int sp = *sp_io;
    int pop = 0;
    int push = 0;
    uint8_t ptags[2] = {1u, 1u};
    if (op == PUSH_NULL) {
        push = 1;
        ptags[0] = 2u;
    } else if (op == LOAD_GLOBAL || op == LOAD_ATTR) {
        pop = (op == LOAD_ATTR);
        push = 1 + (int)(arg & 1u);
        ptags[1] = (op == LOAD_ATTR) ? 5u : 2u;
    } else if (op == GET_ITER) {
        pop = 1;
        push = 2;
        ptags[0] = 3u;
        ptags[1] = 4u;
    } else if (op == FOR_ITER || op == POP_ITER) {
        if (sp < 2 || stk[sp - 2] != 3u || stk[sp - 1] != 4u) return 0;
        sp -= (op == POP_ITER) ? 2 : 0;
        push = (op == FOR_ITER);
    } else if (op == CALL || op == CALL_KW) {
        const uint32_t n_val_pops = arg + (op == CALL_KW ? 1u : 0u);
        if (arg > (uint32_t)max_stk || (uint32_t)sp < n_val_pops + 2u) return 0;
        if (op == CALL_KW) {
            if (kwlen == NULL || kwlen[sp - 1] <= 0 || (uint32_t)kwlen[sp - 1] > arg) return 0;
        }
        for (uint32_t i = 0u; i < n_val_pops; ++i) {
            if (stk[--sp] != 1u) return 0;
        }
        const uint8_t self_tag = stk[sp - 1];
        if ((self_tag != 1u && self_tag != 2u && self_tag != 5u) || stk[sp - 2] != 1u) return 0;
        sp -= 2;
        push = 1;
    } else if (op == COPY) {
        if (arg < 1u || (uint32_t)sp < arg || stk[sp - (int)arg] != 1u || sp + 1 > max_stk)
            return 0;
        stk[sp] = 1u;
        if (kwlen != NULL) {
            kwlen[sp] = kwlen[sp - (int)arg];
        }
        ++sp;
        *sp_io = sp;
        return 1;
    } else if (op == SWAP) {
        if (arg < 2u || (uint32_t)sp < arg || stk[sp - 1] != 1u || stk[sp - (int)arg] != 1u)
            return 0;
        if (kwlen != NULL) {
            const int32_t tmp_kw = kwlen[sp - 1];
            kwlen[sp - 1] = kwlen[sp - (int)arg];
            kwlen[sp - (int)arg] = tmp_kw;
        }
    } else if (op == LOAD_FAST_LOAD_FAST || op == LOAD_FAST_BORROW_LOAD_FAST_BORROW) {
        push = 2;
    } else if (op == UNPACK_SEQUENCE || op == UNPACK_EX) {
        const uint64_t n_unpack = (op == UNPACK_SEQUENCE)
            ? (uint64_t)arg
            : ((uint64_t)(arg & 0xFFu) + 1u + (uint64_t)(arg >> 8));
        if (sp < 1 || stk[--sp] != 1u || n_unpack > (uint64_t)(max_stk - sp)) return 0;
        for (uint32_t i = 0u; i < (uint32_t)n_unpack; ++i) {
            if (kwlen != NULL) {
                kwlen[sp] = 0;
            }
            stk[sp++] = 1u;
        }
    } else if (op == RETURN_VALUE) {
        if (sp != 1 || stk[0] != 1u) return 0;
        sp = 0;
    } else if (is_push1_resume_op(op) || is_push0_resume_op(op)) {
        if (op == RAISE_VARARGS && arg > 2u) return 0;
        const int se = PyCompile_OpcodeStackEffectWithJump(
            (int)op, op >= HAVE_ARGUMENT ? (int)arg : 0, 0
        );
        if (se == PY_INVALID_STACK_EFFECT) return 0;
        push = is_push1_resume_op(op);
        pop = push - se;
    } else {
        return 0;
    }
    if (pop < 0 || sp < pop) return 0;
    while (pop-- > 0) {
        if (stk[--sp] != 1u) return 0;
    }
    if (sp + push > max_stk) return 0;
    const int32_t pushed_kw =
        (op == LOAD_CONST && kwlen != NULL) ? const_kw_tuple_len(co_consts, arg, max_kw_arg) : 0;
    for (int i = 0; i < push; ++i) {
        if (kwlen != NULL) {
            kwlen[sp] = pushed_kw;
        }
        stk[sp++] = ptags[i];
    }
    *sp_io = sp;
    return 1;
}

typedef struct {
    uint32_t start;
    uint32_t next;
    uint32_t arg;
    int32_t depth;
    int32_t snap;
    uint8_t op;
    uint8_t seen;
    uint8_t in_queue;
} V16ResumeNode;

static int resume_succs(
    V16ResumeNode in, size_t len, const int32_t *pc_map, uint32_t out[2], uint32_t *n_out
) {
    *n_out = 0u;
    if (in.op == RETURN_VALUE || in.op == RAISE_VARARGS) return 1;
    if (in.op == JUMP_BACKWARD || in.op == JUMP_BACKWARD_NO_INTERRUPT) {
        if (in.arg > in.next || pc_map[in.next - in.arg] < 0) return 0;
        out[(*n_out)++] = (uint32_t)pc_map[in.next - in.arg];
        return 1;
    }
    if (in.op == JUMP_FORWARD) {
        if (in.arg >= len - in.next || pc_map[in.next + in.arg] < 0) return 0;
        out[(*n_out)++] = (uint32_t)pc_map[in.next + in.arg];
        return 1;
    }
    if (in.next >= len || pc_map[in.next] < 0) return 0;
    out[(*n_out)++] = (uint32_t)pc_map[in.next];
    if (in.op == FOR_ITER) {
        if (in.arg + 1u >= len - in.next || pc_map[in.next + in.arg] < 0 ||
            pc_map[in.next + in.arg + 1u] < 0)
            return 0;
        out[(*n_out)++] = (uint32_t)pc_map[in.next + in.arg + 1u];
    } else if (in.op == POP_JUMP_IF_FALSE || in.op == POP_JUMP_IF_TRUE ||
               in.op == POP_JUMP_IF_NONE || in.op == POP_JUMP_IF_NOT_NONE) {
        if (in.arg >= len - in.next || pc_map[in.next + in.arg] < 0) return 0;
        out[(*n_out)++] = (uint32_t)pc_map[in.next + in.arg];
    }
    return 1;
}

static int verify_resume_state(
    const PyCodeObject *code, uint32_t pc_target, const V16DeoptSlot *locals, uint32_t n_locals,
    const V16DeoptSlot *stack, uint32_t n_stack, uint32_t total_stack_slots
) {
    if (Py_SIZE(code) <= 0 || (size_t)Py_SIZE(code) > (size_t)INT32_MAX) return 0;
    const size_t len = (size_t)Py_SIZE(code);
    const int max_stk = code->co_stacksize;
    if (code->co_nlocals < 0 || max_stk < 0 ||
        (code->co_exceptiontable != NULL && PyBytes_Check(code->co_exceptiontable) &&
         PyBytes_GET_SIZE(code->co_exceptiontable) > 0))
        return 0;
    for (uint32_t k = 0u; k < n_stack; ++k) {
        if (stack[k].tag > V16_DEOPT_RANGE_ITER) return 0;
    }
    for (uint32_t i = 0u; i < n_locals; ++i) {
        if (locals[i].tag > V16_DEOPT_RANGE_ITER) return 0;
    }
    const uint32_t n_code_locals = (uint32_t)code->co_nlocals;
    const size_t stride = (size_t)max_stk > 0u ? (size_t)max_stk : 1u;
    const size_t loc_words = ((size_t)n_code_locals + 63u) / 64u;
    const size_t loc_stride = loc_words > 0u ? loc_words : 1u;
    size_t alloc_bytes = 0u;

    uint8_t *want_stk = verifier_alloc((size_t)total_stack_slots, sizeof(uint8_t), 0, &alloc_bytes);
    uint8_t *cur_stk = verifier_alloc(stride, sizeof(uint8_t), 0, &alloc_bytes);
    uint64_t *cur_loc = verifier_alloc(loc_stride, sizeof(uint64_t), 1, &alloc_bytes);
    V16ResumeNode *nodes = verifier_alloc(len, sizeof(V16ResumeNode), 1, &alloc_bytes);
    int32_t *pc_map = verifier_alloc(len, sizeof(int32_t), 0, &alloc_bytes);
    uint32_t *queue = NULL;
    uint8_t *stks = NULL;
    uint64_t *locs = NULL;
    int32_t *srcs = NULL;
    int rc = 0;
    if (!want_stk || !cur_stk || !cur_loc || !nodes || !pc_map) {
        rc = -1;
        goto done;
    }
    uint32_t wsp = 0u;
    for (uint32_t k = 0u; k < n_stack; ++k) {
        if (stack[k].tag == V16_DEOPT_NULL) {
            want_stk[wsp++] = 2u;
        } else if (stack[k].tag == V16_DEOPT_RANGE_ITER) {
            want_stk[wsp++] = 3u;
            want_stk[wsp++] = 4u;
        } else {
            want_stk[wsp++] = 1u;
        }
    }
    if (wsp != total_stack_slots) goto done;
    for (size_t i = 0u; i < len; ++i) {
        pc_map[i] = -1;
    }
    const uint16_t *units = (const uint16_t *)_PyCode_CODE(code);
    uint32_t n_insns = 0u;
    uint32_t resume_seen = 0u;
    int has_call_kw = 0;
    uint32_t max_kw_arg = 0u;
    int32_t target_idx = -1;
    for (size_t cur = 0u; cur < len;) {
        V16PhysInstr phys;
        if (!read_phys_instr(code, units, len, &cur, &phys)) goto done;
        pc_map[phys.start] = (int32_t)n_insns;
        nodes[n_insns] =
            (V16ResumeNode){phys.start, phys.next, phys.arg, -1, -1, phys.op, 0u, 0u};
        if (phys.op == RESUME) {
            resume_seen = 1u;
        }
        if (phys.op == CALL_KW) {
            has_call_kw = 1;
            if (phys.arg > max_kw_arg) {
                max_kw_arg = phys.arg;
            }
        }
        if (phys.start == pc_target && resume_seen) {
            target_idx = (int32_t)n_insns;
        }
        ++n_insns;
    }
    if (target_idx < 0) goto done;
    uint32_t succ[2];
    uint32_t n_succ = 0u;
    nodes[0].snap = 0;
    nodes[target_idx].snap = 0;
    for (uint32_t u = 0u; u < n_insns; ++u) {
        if (!resume_succs(nodes[u], len, pc_map, succ, &n_succ)) {
            if (u + 1u < n_insns) {
                nodes[u + 1u].snap = 0;
            }
            continue;
        }
        if (n_succ != 1u || succ[0] != u + 1u) {
            for (uint32_t s = 0u; s < n_succ; ++s) {
                nodes[succ[s]].snap = 0;
            }
            if (u + 1u < n_insns) {
                nodes[u + 1u].snap = 0;
            }
        }
    }
    uint32_t n_snaps = 0u;
    for (uint32_t u = 0u; u < n_insns; ++u) {
        if (nodes[u].snap == 0) {
            nodes[u].snap = (int32_t)n_snaps++;
        }
    }
    const size_t ns = (size_t)n_snaps;
    if (ns > SIZE_MAX / stride || ns > SIZE_MAX / loc_stride) {
        rc = -1;
        goto done;
    }
    const size_t qcap = ns + 1u;
    if (has_call_kw && (ns + 1u) > SIZE_MAX / stride) {
        rc = -1;
        goto done;
    }
    queue = verifier_alloc(qcap, sizeof(uint32_t), 0, &alloc_bytes);
    stks = verifier_alloc(ns * stride, sizeof(uint8_t), 1, &alloc_bytes);
    locs = verifier_alloc(ns * loc_stride, sizeof(uint64_t), 1, &alloc_bytes);
    if (!queue || !stks || !locs) {
        rc = -1;
        goto done;
    }
    if (has_call_kw) {
        srcs = verifier_alloc((ns + 1u) * stride, sizeof(int32_t), 1, &alloc_bytes);
        if (!srcs) {
            rc = -1;
            goto done;
        }
    }
    int32_t *cur_src = has_call_kw ? (srcs + ns * stride) : NULL;
    nodes[0].depth = 0;
    nodes[0].in_queue = 1u;
    size_t qh = 0u;
    size_t qt = 0u;
    queue[qt] = 0u;
    qt = (qt + 1u) % qcap;
    while (qh != qt) {
        uint32_t idx = queue[qh];
        qh = (qh + 1u) % qcap;
        nodes[idx].in_queue = 0u;
        const int32_t lsnap = nodes[idx].snap;
        if (lsnap < 0) goto done;
        int sp = (int)nodes[idx].depth;
        if (sp > 0) {
            memcpy(cur_stk, stks + (size_t)lsnap * stride, (size_t)sp);
            if (has_call_kw) {
                memcpy(cur_src, srcs + (size_t)lsnap * stride, (size_t)sp * sizeof(int32_t));
            }
        }
        for (;;) {
            if (!step_resume_op(
                    nodes[idx].op, nodes[idx].arg, cur_stk, cur_src, &sp, max_stk,
                    cur_loc, n_code_locals, 0, code->co_consts, max_kw_arg) ||
                !resume_succs(nodes[idx], len, pc_map, succ, &n_succ))
                goto done;
            if (nodes[idx].op == FOR_ITER &&
                nodes[pc_map[nodes[idx].next + nodes[idx].arg]].op != END_FOR)
                goto done;
            if (n_succ == 1u && nodes[succ[0]].snap < 0) {
                const uint32_t next_i = succ[0];
                if (nodes[next_i].depth >= 0 && nodes[next_i].depth != (int32_t)sp) goto done;
                nodes[next_i].depth = (int32_t)sp;
                idx = next_i;
                continue;
            }
            for (uint32_t s = 0u; s < n_succ; ++s) {
                const uint32_t si = succ[s];
                const int32_t dsnap = nodes[si].snap;
                if (dsnap < 0) goto done;
                const int bsp = (nodes[idx].op == FOR_ITER && s == 1u) ? (sp - 1) : sp;
                uint8_t *dst_stk = stks + (size_t)dsnap * stride;
                int32_t *dst_src = has_call_kw ? (srcs + (size_t)dsnap * stride) : NULL;
                if (nodes[si].depth < 0) {
                    nodes[si].depth = (int32_t)bsp;
                    if (bsp > 0) {
                        memcpy(dst_stk, cur_stk, (size_t)bsp);
                        if (has_call_kw) {
                            memcpy(dst_src, cur_src, (size_t)bsp * sizeof(int32_t));
                        }
                    }
                    nodes[si].in_queue = 1u;
                    queue[qt] = si;
                    qt = (qt + 1u) % qcap;
                } else {
                    if (nodes[si].depth != (int32_t)bsp) goto done;
                    int widened = 0;
                    for (int k = 0; k < bsp; ++k) {
                        const uint8_t a = dst_stk[k];
                        const uint8_t b = cur_stk[k];
                        if (a != b) {
                            if ((a == 1u || a == 2u || a == 5u) &&
                                (b == 1u || b == 2u || b == 5u)) {
                                if (a != 5u) {
                                    dst_stk[k] = 5u;
                                    widened = 1;
                                }
                            } else {
                                goto done;
                            }
                        }
                        if (has_call_kw) {
                            const int32_t merged_src = dst_src[k] == cur_src[k] ? dst_src[k] : 0;
                            if (merged_src != dst_src[k]) {
                                dst_src[k] = merged_src;
                                widened = 1;
                            }
                        }
                    }
                    if (widened && !nodes[si].in_queue) {
                        nodes[si].in_queue = 1u;
                        queue[qt] = si;
                        qt = (qt + 1u) % qcap;
                    }
                }
            }
            break;
        }
    }
    const int32_t tsnap = nodes[target_idx].snap;
    if (tsnap < 0 || nodes[target_idx].depth != (int32_t)wsp) goto done;
    const uint8_t *target_stk = stks + (size_t)tsnap * stride;
    for (uint32_t k = 0u; k < wsp; ++k) {
        const uint8_t sim = target_stk[k];
        const uint8_t want = want_stk[k];
        if (sim != want && !(sim == 5u && (want == 1u || want == 2u))) goto done;
    }
    if (has_call_kw) {
        memset(srcs, 0, (ns + 1u) * stride * sizeof(int32_t));
        int32_t *target_src = srcs + (size_t)tsnap * stride;
        uint32_t ssp = 0u;
        for (uint32_t k = 0u; k < n_stack; ++k) {
            if (stack[k].tag == V16_DEOPT_RANGE_ITER) {
                target_src[ssp++] = 0;
                target_src[ssp++] = 0;
            } else if (stack[k].tag == V16_DEOPT_BORROWED_OBJ && stack[k].a != 0u) {
                target_src[ssp++] =
                    valid_kw_tuple_len((PyObject *)(uintptr_t)stack[k].a, max_kw_arg);
            } else {
                target_src[ssp++] = 0;
            }
        }
    }
    uint64_t *target_loc = locs + (size_t)tsnap * loc_stride;
    for (uint32_t i = 0u; i < n_locals; ++i) {
        if (locals[i].tag != V16_DEOPT_NULL) {
            if (!set_loc_bit(target_loc, n_code_locals, i, 1)) goto done;
        }
    }
    nodes[target_idx].seen = 1u;
    nodes[target_idx].in_queue = 1u;
    qh = 0u;
    qt = 0u;
    queue[qt] = (uint32_t)target_idx;
    qt = (qt + 1u) % qcap;
    while (qh != qt) {
        uint32_t idx = queue[qh];
        qh = (qh + 1u) % qcap;
        nodes[idx].in_queue = 0u;
        const int32_t lsnap = nodes[idx].snap;
        if (lsnap < 0) goto done;
        int sp = (int)nodes[idx].depth;
        if (sp > 0) {
            memcpy(cur_stk, stks + (size_t)lsnap * stride, (size_t)sp);
            if (has_call_kw) {
                memcpy(cur_src, srcs + (size_t)lsnap * stride, (size_t)sp * sizeof(int32_t));
            }
        }
        memcpy(cur_loc, locs + (size_t)lsnap * loc_stride, loc_stride * sizeof(uint64_t));
        for (;;) {
            if (!step_resume_op(
                    nodes[idx].op, nodes[idx].arg, cur_stk, cur_src, &sp, max_stk,
                    cur_loc, n_code_locals, 1, code->co_consts, max_kw_arg) ||
                !resume_succs(nodes[idx], len, pc_map, succ, &n_succ))
                goto done;
            if (n_succ == 1u && nodes[succ[0]].snap < 0) {
                idx = succ[0];
                continue;
            }
            for (uint32_t s = 0u; s < n_succ; ++s) {
                const uint32_t si = succ[s];
                const int32_t dsnap = nodes[si].snap;
                if (dsnap < 0) goto done;
                const int bsp = (nodes[idx].op == FOR_ITER && s == 1u) ? (sp - 1) : sp;
                uint64_t *dst_loc = locs + (size_t)dsnap * loc_stride;
                int changed = !nodes[si].seen;
                if (has_call_kw) {
                    int32_t *dst_src = srcs + (size_t)dsnap * stride;
                    for (int k = 0; k < bsp; ++k) {
                        const int32_t ns_k = !nodes[si].seen
                            ? cur_src[k]
                            : (dst_src[k] == cur_src[k] ? dst_src[k] : 0);
                        if (ns_k != dst_src[k]) {
                            dst_src[k] = ns_k;
                            changed = 1;
                        }
                    }
                }
                for (size_t w = 0u; w < loc_stride; ++w) {
                    const uint64_t nl = nodes[si].seen ? (dst_loc[w] & cur_loc[w]) : cur_loc[w];
                    if (nl != dst_loc[w]) {
                        dst_loc[w] = nl;
                        changed = 1;
                    }
                }
                nodes[si].seen = 1u;
                if (changed && !nodes[si].in_queue) {
                    nodes[si].in_queue = 1u;
                    queue[qt] = si;
                    qt = (qt + 1u) % qcap;
                }
            }
            break;
        }
    }
    rc = 1;
done:
    atomic_store_explicit(&g_last_verifier_bytes, alloc_bytes, memory_order_relaxed);
    free(want_stk);
    free(cur_stk);
    free(cur_loc);
    free(nodes);
    free(pc_map);
    free(queue);
    free(stks);
    free(locs);
    free(srcs);
    if (rc < 0) {
        PyErr_NoMemory();
    }
    return rc;
}

PyObject *v16_resume_frame(
    PyObject *func, PyObject *code_obj, uint32_t pc_codeunits, const V16DeoptSlot *locals,
    uint32_t n_locals, const V16DeoptSlot *stack, uint32_t n_stack
) {
    PyThreadState *ts = current_tstate();
    if (ts == NULL || ts->interp == NULL || ts->interp->eval_frame != NULL ||
        !PyFunction_Check(func) || !PyCode_Check(code_obj)) {
        PyErr_SetString(PyExc_ValueError, "invalid deopt frame context");
        return NULL;
    }
    int same_code = 0;
#ifdef Py_GIL_DISABLED
    Py_BEGIN_CRITICAL_SECTION(func);
    same_code = (((PyFunctionObject *)func)->func_code == code_obj);
    Py_END_CRITICAL_SECTION();
#else
    same_code = (((PyFunctionObject *)func)->func_code == code_obj);
#endif
    if (!same_code) {
        PyErr_SetString(PyExc_ValueError, "deopt code object does not match function");
        return NULL;
    }
    PyCodeObject *code = (PyCodeObject *)code_obj;
    if (code->co_ncellvars != 0 || code->co_nfreevars < 0 || Py_SIZE(code) <= 0
        || code->_co_firsttraceable < 0 || pc_codeunits < (uint32_t)code->_co_firsttraceable
        || pc_codeunits >= (uint32_t)Py_SIZE(code) || n_locals > (uint32_t)code->co_nlocals
        || (code->co_flags
            & (CO_GENERATOR | CO_COROUTINE | CO_ITERABLE_COROUTINE | CO_ASYNC_GENERATOR))
               != 0
        || (code->co_flags & CO_OPTIMIZED) == 0 || (n_locals > 0u && locals == NULL)
        || (n_stack > 0u && stack == NULL)) {
        PyErr_SetString(PyExc_ValueError, "invalid deopt frame dimensions");
        return NULL;
    }
    uint32_t total_stack_slots = 0u;
    for (uint32_t k = 0u; k < n_stack; ++k) {
        const uint32_t add = stack[k].tag == V16_DEOPT_RANGE_ITER ? 2u : 1u;
        if (total_stack_slots > UINT32_MAX - add) {
            PyErr_SetString(PyExc_ValueError, "deopt stack size overflow");
            return NULL;
        }
        total_stack_slots += add;
    }
    if (total_stack_slots > (uint32_t)code->co_stacksize) {
        PyErr_SetString(PyExc_ValueError, "invalid deopt resume bytecode state");
        return NULL;
    }
    const int vrc = verify_resume_state(
        code, pc_codeunits, locals, n_locals, stack, n_stack, total_stack_slots
    );
    if (vrc < 0) return NULL;
    if (vrc == 0) {
        PyErr_SetString(PyExc_ValueError, "invalid deopt resume bytecode state");
        return NULL;
    }
    if (ts->py_recursion_remaining <= 0) {
        PyErr_SetString(
            PyExc_RecursionError, "maximum recursion depth exceeded while resuming JIT frame"
        );
        return NULL;
    }
    if (_Py_EnterRecursiveCallTstate(ts, " while resuming JIT frame")) return NULL;

    const size_t total_slots    = (size_t)n_locals + (size_t)n_stack + (size_t)code->co_nfreevars;
    PyObject*    slab_stack[32] = {0};
    PyObject**   slab = total_slots > 32u ? calloc(total_slots, sizeof(PyObject*)) : slab_stack;
    if (total_slots > 0u && slab == NULL) {
        _Py_LeaveRecursiveCallTstate(ts);
        PyErr_NoMemory();
        return NULL;
    }
    PyObject** bl       = slab;
    PyObject** bs       = slab + n_locals;
    PyObject** bc_cells = bs + n_stack;
    if (!fill_deopt_slots(locals, n_locals, bl, 1) || !fill_deopt_slots(stack, n_stack, bs, 1)
        || !fill_deopt_slots(locals, n_locals, bl, 0) || !fill_deopt_slots(stack, n_stack, bs, 0))
        goto fail;
    if (code->co_nfreevars > 0) {
        PyObject *closure;
#ifdef Py_GIL_DISABLED
        Py_BEGIN_CRITICAL_SECTION(func);
#endif
        closure = Py_XNewRef(((PyFunctionObject *)func)->func_closure);
#ifdef Py_GIL_DISABLED
        Py_END_CRITICAL_SECTION();
#endif
        if (closure == NULL || !PyTuple_CheckExact(closure) ||
            PyTuple_GET_SIZE(closure) != code->co_nfreevars) {
            Py_XDECREF(closure);
            PyErr_SetString(PyExc_ValueError, "invalid function closure for deopt frame");
            goto fail;
        }
        for (Py_ssize_t j = 0; j < code->co_nfreevars; ++j) {
            PyObject *cell = PyTuple_GET_ITEM(closure, j);
            if (!PyCell_Check(cell)) {
                Py_DECREF(closure);
                PyErr_SetString(PyExc_ValueError, "invalid closure cell for deopt frame");
                goto fail;
            }
            bc_cells[j] = Py_NewRef(cell);
        }
        Py_DECREF(closure);
    }
    if (_Py_Instrument(code, ts->interp) < 0) goto fail;
#ifdef Py_GIL_DISABLED
    if (_PyEval_GetExecutableCode(ts, code) == NULL) goto fail;
#endif
    _PyInterpreterFrame *frame = _PyThreadState_PushFrame(ts, (size_t)code->co_framesize);
    if (frame == NULL) goto fail;
    _PyFrame_Initialize(
        ts, frame, PyStackRef_FromPyObjectNew(func), NULL, code, 0, ts->current_frame
    );
    for (uint32_t i = 0u; i < n_locals; ++i)
        frame->localsplus[i] = bl[i] ? PyStackRef_FromPyObjectSteal(bl[i]) : PyStackRef_NULL;
    for (Py_ssize_t j = 0; j < code->co_nfreevars; ++j)
        frame->localsplus[code->co_nlocals + j] = PyStackRef_FromPyObjectSteal(bc_cells[j]);
    _PyStackRef *sp = frame->localsplus + code->co_nlocalsplus;
    for (uint32_t k = 0u; k < n_stack; ++k) {
        *sp++ = bs[k] ? PyStackRef_FromPyObjectSteal(bs[k]) : PyStackRef_NULL;
        if (stack[k].tag == V16_DEOPT_RANGE_ITER) *sp++ = PyStackRef_NULL;
    }
    frame->stackpointer = sp;
    frame->instr_ptr += pc_codeunits;
    if (slab != slab_stack) free(slab);
    _Py_LeaveRecursiveCallTstate(ts);
    return _PyEval_EvalFrameDefault(ts, frame, 0);

fail:
    for (size_t i = 0u; i < total_slots; ++i) Py_XDECREF(slab[i]);
    if (slab != slab_stack) free(slab);
    _Py_LeaveRecursiveCallTstate(ts);
    return NULL;
}
