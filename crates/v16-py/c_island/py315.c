// SPDX-License-Identifier: MIT
// Sole Py_BUILD_CORE translation unit for CPython 3.15 / 3.15t (defined via build.rs).
#define PY_SSIZE_T_CLEAN

#include "v16_py_island.h"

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
#ifdef Py_GIL_DISABLED
#include <internal/pycore_pystate.h>
#endif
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

static PyThreadState *current_tstate(void) { return PyThreadState_GetUnchecked(); }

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

static PyInterpreterState *g_main_interp = NULL;
#ifdef Py_GIL_DISABLED
// Per-thread cache keyed on interp->ceval.instrumentation_version (no split-word atomic race).
_Thread_local static uintptr_t t_mon_ver = UINTPTR_MAX;
_Thread_local static int t_mon_nonzero = 1;
#endif

static inline int monitors_tools_nonzero(PyInterpreterState *interp) {
#ifdef Py_GIL_DISABLED
    if (interp == g_main_interp) {
        const uintptr_t ver = _Py_atomic_load_uintptr_acquire(&interp->ceval.instrumentation_version);
        if (ver == t_mon_ver) return t_mon_nonzero;
        int nz = 0;
        for (size_t i = 0; i < _PY_MONITORING_UNGROUPED_EVENTS; ++i)
            nz |= (_Py_atomic_load_uint8(&interp->monitors.tools[i]) != 0u);
        // Only cache if instrumentation_version stayed stable across the scan.
        if (_Py_atomic_load_uintptr_acquire(&interp->ceval.instrumentation_version) == ver) {
            t_mon_nonzero = nz;
            t_mon_ver = ver;
        }
        return nz;
    }
    for (size_t i = 0; i < _PY_MONITORING_UNGROUPED_EVENTS; ++i)
        if (_Py_atomic_load_uint8(&interp->monitors.tools[i]) != 0u) return 1;
    return 0;
#else
    _Static_assert(sizeof(interp->monitors.tools) == 16, "monitors.tools size mismatch");
    uint64_t m0 = 0u, m1 = 0u;
    memcpy(&m0, interp->monitors.tools, 8);
    memcpy(&m1, interp->monitors.tools + 8, 8);
    return (m0 | m1) != 0u;
#endif
}

// Ref: CPython 3.15 Include/internal/pycore_ceval.h, _PyEval_EvalFrame.
// PEP 523 needs a real frame even with no PEP 669 events enabled. The setter
// normalizes the default to NULL and stops the world on 3.15t.
static inline int has_interp_observer(PyInterpreterState *interp) {
    if (interp == NULL || interp->eval_frame != NULL) return 1;
#ifdef Py_GIL_DISABLED
    if (_Py_atomic_load_ssize_acquire(&interp->sys_tracing_threads) != 0 ||
        _Py_atomic_load_ssize_acquire(&interp->sys_profiling_threads) != 0 ||
        monitors_tools_nonzero(interp))
        return 1;
    for (int tid = 0; tid < PY_MONITORING_TOOL_IDS; ++tid)
        if (_Py_atomic_load_ptr_acquire((const void *)&interp->monitoring_tool_names[tid]) != NULL)
            return 1;
    return 0;
#else
    uintptr_t acc = (uintptr_t)interp->sys_tracing_threads |
                    (uintptr_t)interp->sys_profiling_threads |
                    (uintptr_t)monitors_tools_nonzero(interp);
    for (int tid = 0; tid < PY_MONITORING_TOOL_IDS; ++tid)
        acc |= (uintptr_t)interp->monitoring_tool_names[tid];
    return acc != 0u;
#endif
}

static inline int has_thread_observer(PyThreadState *ts) {
    if (ts == NULL || has_interp_observer(ts->interp)) return 1;
#ifdef Py_GIL_DISABLED
    return _Py_atomic_load_ptr_acquire((const void *)&ts->c_tracefunc) != NULL ||
           _Py_atomic_load_ptr_acquire((const void *)&ts->c_profilefunc) != NULL;
#else
    return ts->c_tracefunc != NULL || ts->c_profilefunc != NULL;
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

int v16_decode_instr(const uint16_t *units, size_t len, size_t *ip, V16DecodedInstr *out) {
    if (units == NULL || ip == NULL || out == NULL) return -1;
    if (*ip >= len) return 0;
    memset(out, 0, sizeof(*out));
    const size_t start = *ip;
    uint32_t ext = 0u, ext_count = 0u, arg = 0u;
    uint8_t op = 0u;
    size_t cur = start;
    for (;;) {
        if (cur >= len) return -1;
        const uint16_t w = units[cur];
        const uint8_t raw_op = (uint8_t)(w & 0xFFu);
        op = base_opcode(raw_op);
        arg = (ext << 8) | (uint32_t)(w >> 8);
        const size_t step = 1u + (size_t)inline_cache_units(raw_op);
        if (step > len - cur) return -1;
        cur += step;
        if (op != EXTENDED_ARG) break;
        ext = arg;
        if (++ext_count > 4u) return -1;
    }
    *ip = cur;
    out->offset = (uint32_t)start;
    out->arg = arg;

    switch (op) {
        case NOP: case RESUME: case NOT_TAKEN: set_op(out, V16_OP_NOP, 0u, 0u); break;
        case LOAD_FAST: case LOAD_FAST_BORROW: case LOAD_FAST_CHECK:
            out->op = V16_OP_LOAD_FAST; break;
        case LOAD_FAST_LOAD_FAST: case LOAD_FAST_BORROW_LOAD_FAST_BORROW:
            set_op(out, V16_OP_LOAD_FAST_PAIR, arg >> 4, arg & 0xFu); break;
        case STORE_FAST:            out->op = V16_OP_STORE_FAST; break;
        case STORE_FAST_STORE_FAST: set_op(out, V16_OP_STORE_FAST_PAIR, arg >> 4, arg & 0xFu); break;
        case STORE_FAST_LOAD_FAST:  set_op(out, V16_OP_STORE_LOAD_FAST, arg >> 4, arg & 0xFu); break;
        case LOAD_CONST:            out->op = V16_OP_LOAD_CONST; break;
        case LOAD_SMALL_INT:        out->op = V16_OP_LOAD_SMALL_INT; break;
        case LOAD_COMMON_CONSTANT: {
            PyThreadState *ts = current_tstate();
            if (ts == NULL || ts->interp == NULL || arg >= NUM_COMMON_CONSTANTS) return -1;
            set_op(out, V16_OP_LOAD_OBJECT, 0u, 0u);
            out->obj_const = ts->interp->common_consts[arg];
            break;
        }
        case LOAD_GLOBAL: set_op(out, V16_OP_LOAD_GLOBAL, arg >> 1, arg & 1u); break;
        case LOAD_ATTR:   set_op(out, V16_OP_LOAD_ATTR, arg >> 1, arg & 1u); break;
        case BINARY_OP: {
            const int bop = map_binop(arg);
            if (bop >= 0) set_op(out, V16_OP_BINARY_OP, (uint32_t)bop, 0u);
            else set_op(out, V16_OP_UNSUPPORTED, (uint32_t)op, 0u);
            break;
        }
        case UNARY_NEGATIVE: out->op = V16_OP_UNARY_NEG; break;
        case UNARY_INVERT:   out->op = V16_OP_UNARY_INVERT; break;
        case UNARY_NOT:      out->op = V16_OP_UNARY_NOT; break;
        case COMPARE_OP:
            if ((arg >> 5) > V16_CMP_GE) return -1;
            set_op(out, V16_OP_COMPARE_OP, arg >> 5, 0u);
            break;
        case TO_BOOL: out->op = V16_OP_TO_BOOL; break;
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
        case GET_ITER:              out->op = V16_OP_GET_ITER; break;
        case POP_ITER:              out->op = V16_OP_POP_ITER; break;
        case END_FOR: case POP_TOP: out->op = V16_OP_POP_TOP; break;
        case PUSH_NULL:    out->op = V16_OP_PUSH_NULL; break;
        case COPY:         out->op = V16_OP_COPY; break;
        case SWAP:         out->op = V16_OP_SWAP; break;
        case CALL:         out->op = V16_OP_CALL; break;
        case BUILD_TUPLE:  out->op = V16_OP_BUILD_TUPLE; break;
        case RETURN_VALUE: out->op = V16_OP_RETURN_VALUE; break;
        default:           set_op(out, V16_OP_UNSUPPORTED, (uint32_t)op, 0u); break;
    }
    return 1;
}

#if defined(__GNUC__) || defined(__clang__)
#define V16_COLD_NOINLINE __attribute__((noinline, cold))
#else
#define V16_COLD_NOINLINE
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

static inline uint32_t unbox_num_fast(PyObject *obj, uint64_t *bits) {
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

uint32_t v16_unbox_scalar(PyObject *obj, uint64_t *bits) {
    uint64_t tmp = 0u;
    uint32_t tag = unbox_num_fast(obj, &tmp);
    if (tag == V16_SCALAR_OTHER && (obj == Py_True || obj == Py_False)) {
        tmp = (obj == Py_True);
        tag = V16_SCALAR_BOOL;
    } else if (tag == V16_SCALAR_OTHER && obj == Py_None) {
        tag = V16_SCALAR_NONE;
    }
    if (bits != NULL) *bits = tmp;
    return tag;
}

static _Atomic(V16SlowVc) g_slow_vc = NULL;

static inline uint32_t enter_unbox(
    PyObject *func, PyObject *const *args, size_t nargs, uint64_t *raw,
    uint64_t *sig_out, size_t max_nargs, int check_arity
) {
    const PyFunctionObject *fo = (const PyFunctionObject *)func;
#ifdef Py_GIL_DISABLED
    int plain = 0, arity_ok = !check_arity;
    Py_BEGIN_CRITICAL_SECTION(func);
    plain = (fo->func_defaults == NULL && fo->func_kwdefaults == NULL && fo->func_closure == NULL);
    if (plain && check_arity && nargs <= max_nargs && fo->func_code != NULL)
        arity_ok = (((const PyCodeObject *)fo->func_code)->co_argcount == (int)nargs);
    Py_END_CRITICAL_SECTION();
    if (!plain) return V16_ENTER_NOT_PLAIN;
    if (nargs > max_nargs || !arity_ok) return V16_ENTER_BAD_ARGS;
#else
    if (((uintptr_t)fo->func_defaults | (uintptr_t)fo->func_kwdefaults |
         (uintptr_t)fo->func_closure) != 0u)
        return V16_ENTER_NOT_PLAIN;
    if (nargs > max_nargs) return V16_ENTER_BAD_ARGS;
    if (check_arity && (fo->func_code == NULL ||
                        ((const PyCodeObject *)fo->func_code)->co_argcount != (int)nargs))
        return V16_ENTER_BAD_ARGS;
#endif
    uint64_t sig = 0u;
    for (size_t i = 0; i < nargs; ++i) {
        PyObject *arg = args[i];
        uint32_t tag = unbox_num_fast(arg, &raw[i]);
        if (tag == V16_SCALAR_OTHER) {
            if (arg == Py_True || arg == Py_False) {
                raw[i] = (uint64_t)(arg == Py_True);
                tag = V16_SCALAR_BOOL;
            } else {
                return V16_ENTER_BAD_ARGS;
            }
        }
        sig |= (uint64_t)tag << (2u * i);
    }
    *sig_out = sig;
    return V16_ENTER_OK;
}

#if defined(__GNUC__) || defined(__clang__)
#define V16_NOINLINE __attribute__((noinline))
#else
#define V16_NOINLINE
#endif

typedef struct V16HotSlot {
    _Atomic(uint64_t)        global_epoch;
    uint64_t                 expected_epoch;
    const _Atomic(uint64_t) *fn_epoch;
    uintptr_t                func_key;
    V16JitEntry              entry;
    _Atomic(uint64_t)       *counters;
    uint64_t                 sig_bits;
    uint16_t                 ret_tags;
    uint8_t                  arity;
    uint8_t                  ret_arity;
    uint8_t                  has_safepoint;
    uint8_t                  _padding[3];
} V16HotSlot;

_Static_assert(sizeof(V16HotSlot) == 64, "V16HotSlot must fit in one 64-byte cache line");
_Static_assert(offsetof(V16HotSlot, global_epoch) == 0, "V16HotSlot.global_epoch offset");
_Static_assert(offsetof(V16HotSlot, expected_epoch) == 8, "V16HotSlot.expected_epoch offset");
_Static_assert(offsetof(V16HotSlot, fn_epoch) == 16, "V16HotSlot.fn_epoch offset");
_Static_assert(offsetof(V16HotSlot, func_key) == 24, "V16HotSlot.func_key offset");
_Static_assert(offsetof(V16HotSlot, entry) == 32, "V16HotSlot.entry offset");
_Static_assert(offsetof(V16HotSlot, counters) == 40, "V16HotSlot.counters offset");
_Static_assert(offsetof(V16HotSlot, sig_bits) == 48, "V16HotSlot.sig_bits offset");
_Static_assert(offsetof(V16HotSlot, ret_tags) == 56, "V16HotSlot.ret_tags offset");
_Static_assert(offsetof(V16HotSlot, arity) == 58, "V16HotSlot.arity offset");
_Static_assert(offsetof(V16HotSlot, ret_arity) == 59, "V16HotSlot.ret_arity offset");
_Static_assert(offsetof(V16HotSlot, has_safepoint) == 60, "V16HotSlot.has_safepoint offset");
_Static_assert(
    sizeof(_Atomic(uint64_t)) == sizeof(uint64_t) &&
        _Alignof(_Atomic(uint64_t)) == _Alignof(uint64_t),
    "atomic u64 ABI mismatch"
);

#ifdef Py_GIL_DISABLED
// Per-thread DirectHot256: zero false sharing or cross-thread slot writes on 3.15t.
_Thread_local _Alignas(64) static V16HotSlot g_hot_cache[256];
static _Atomic(V16HotExecFn) g_hot_exec = NULL;
#else
_Alignas(64) static V16HotSlot g_hot_cache[256];
#endif
static _Atomic(uint64_t) g_hot_epoch = 1u;
static const void *g_libm_table = NULL;
static PyLongObject *g_small_ints = NULL;

static inline size_t hot_slot_idx(uintptr_t key, uint64_t sig, uint8_t arity) {
    uint64_t h = sig ^ (sig >> 32);
    return ((key >> 6) ^ (key >> 14) ^ (size_t)h ^ (size_t)(h >> 16) ^
            ((size_t)arity << 3)) & 255u;
}
static inline PyObject *box_hot_scalar(uint64_t bits, uint8_t tag) {
    if (tag == V16_SCALAR_I64) {
        int64_t iv = (int64_t)bits;
        if (g_small_ints != NULL && _PY_IS_SMALL_INT(iv)) {
            PyObject *obj = (PyObject *)&g_small_ints[iv];
#ifdef Py_REF_DEBUG
            return Py_NewRef(obj);
#else
            return obj;
#endif
        }
        return PyLong_FromLongLong((long long)iv);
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

static inline PyObject *run_hot_slot(
    PyObject *func, PyObject *const *args, size_t nargsf, PyObject *kwnames,
    const uint64_t *raw, size_t nargs, uint64_t sig
) {
    const uintptr_t key = (uintptr_t)func;
    const V16HotSlot *slot = &g_hot_cache[hot_slot_idx(key, sig, (uint8_t)nargs)];
#ifdef Py_GIL_DISABLED
    const uint64_t ge = atomic_load_explicit(&g_hot_epoch, memory_order_acquire);
    const uint64_t se = atomic_load_explicit(&slot->global_epoch, memory_order_acquire);
    if (se == ge && slot->func_key == key && slot->arity == (uint8_t)nargs &&
        slot->sig_bits == sig) {
        const uintptr_t *eb_ptr = NULL;
        uint64_t clean_val = 0u;
        if (!slot->has_safepoint || v16_eval_breaker_snapshot(&eb_ptr, &clean_val)) {
            uint64_t out_bits[8];
            uint16_t ret_tags = 0u;
            uint8_t ret_arity = 0u;
            const V16JitRuntime rt = {eb_ptr, (uintptr_t)clean_val, g_libm_table};
            V16HotExecFn exec_fn = atomic_load_explicit(&g_hot_exec, memory_order_acquire);
            if (exec_fn != NULL) {
                const int32_t st = exec_fn(slot, raw, &rt, out_bits, &ret_tags, &ret_arity);
                if (st == V16_HOT_MISS)
                    return atomic_load_explicit(&g_slow_vc, memory_order_acquire)(
                        func, args, nargsf, kwnames, 0
                    );
                if (st != 0)
                    return atomic_load_explicit(&g_slow_vc, memory_order_acquire)(
                        func, args, nargsf, kwnames, st
                    );
                return ret_arity == 1u
                    ? box_hot_scalar(out_bits[0], (uint8_t)(ret_tags & 3u))
                    : box_hot_tuple(out_bits, ret_tags, ret_arity);
            }
        }
    }
#else
    // GIL-serialized fast path (#ifndef Py_GIL_DISABLED): main-interpreter GIL excludes all
    // V16 mutators, and every fn_epoch bump/retire/dict-event already calls hot_bump(), so
    // relaxed epoch loads suffice without ARM64 LDAR or a cold fn_epoch pointer chase.
    const uint64_t ge = atomic_load_explicit(&g_hot_epoch, memory_order_relaxed);
    const uint64_t se = atomic_load_explicit(&slot->global_epoch, memory_order_relaxed);
    if (se == ge && slot->func_key == key && slot->arity == (uint8_t)nargs &&
        slot->sig_bits == sig) {
        const uintptr_t *eb_ptr = NULL;
        uint64_t clean_val = 0u;
        if (!slot->has_safepoint || v16_eval_breaker_snapshot(&eb_ptr, &clean_val)) {
            uint64_t out_bits[8];
            const V16JitRuntime rt = {eb_ptr, (uintptr_t)clean_val, g_libm_table};
            const int32_t st = slot->entry(raw, &rt, out_bits);
            if (st != 0)
                return atomic_load_explicit(&g_slow_vc, memory_order_acquire)(
                    func, args, nargsf, kwnames, st
                );
            /* GIL-serialized single writer (#ifndef Py_GIL_DISABLED): relaxed atomic R/W
             * avoids C11/Rust data-race UB with AtomicU64 readers without hot LOCK XADD. */
            atomic_store_explicit(
                &slot->counters[0],
                atomic_load_explicit(&slot->counters[0], memory_order_relaxed) + 1u,
                memory_order_relaxed
            );
            // Copy metadata before boxing so slot is never read after any Python allocation/GC.
            const uint8_t ret_arity = slot->ret_arity;
            const uint16_t ret_tags = slot->ret_tags;
            return ret_arity == 1u
                ? box_hot_scalar(out_bits[0], (uint8_t)(ret_tags & 3u))
                : box_hot_tuple(out_bits, ret_tags, ret_arity);
        }
    }
#endif
    return atomic_load_explicit(&g_slow_vc, memory_order_acquire)(func, args, nargsf, kwnames, 0);
}

static V16_NOINLINE PyObject *trampoline_wide(
    PyObject *func, PyObject *const *args, size_t nargsf, size_t nargs
) {
    uint64_t raw[32];
    uint64_t sig = 0u;
    if (enter_unbox(func, args, nargs, raw, &sig, 32u, 0) == V16_ENTER_OK)
        return run_hot_slot(func, args, nargsf, NULL, raw, nargs, sig);
    return atomic_load_explicit(&g_slow_vc, memory_order_acquire)(func, args, nargsf, NULL, 0);
}
static inline int fast_is_main_unobserved(void) {
    if (g_main_interp == NULL || has_interp_observer(g_main_interp)) return 0;
    // Fast path: when g_main_interp is the sole interpreter, has_interp_observer already
    // covers sys_profiling_threads/sys_tracing_threads with zero PyThreadState_GetUnchecked PLT.
    const PyInterpreterState *head = (const PyInterpreterState *)_Py_atomic_load_ptr_acquire(
        (const void *)&g_main_interp->runtime->interpreters.head
    );
    const PyInterpreterState *next =
        (const PyInterpreterState *)_Py_atomic_load_ptr_acquire((const void *)&g_main_interp->next);
    if (head == g_main_interp && next == NULL) return 1;
    PyThreadState *ts = current_tstate();
    return ts != NULL && ts->interp == g_main_interp && !has_thread_observer(ts);
}

static PyObject *vectorcall_trampoline(
    PyObject *func, PyObject *const *args, size_t nargsf, PyObject *kwnames
) {
    const size_t nargs = PyVectorcall_NARGS(nargsf);
    if (kwnames == NULL && fast_is_main_unobserved()) {
        if (nargs <= 8u) {
            uint64_t raw[8];
            uint64_t sig = 0u;
            if (enter_unbox(func, args, nargs, raw, &sig, 8u, 0) == V16_ENTER_OK)
                return run_hot_slot(func, args, nargsf, kwnames, raw, nargs, sig);
        } else if (nargs <= 32u) {
            return trampoline_wide(func, args, nargsf, nargs);
        }
    }
    return atomic_load_explicit(&g_slow_vc, memory_order_acquire)(func, args, nargsf, kwnames, 0);
}

vectorcallfunc v16_hot_init(V16SlowVc slow_vc, const void *libm_table, V16HotExecFn hot_exec) {
    atomic_store_explicit(&g_slow_vc, slow_vc, memory_order_release);
#ifdef Py_GIL_DISABLED
    atomic_store_explicit(&g_hot_exec, hot_exec, memory_order_release);
#else
    (void)hot_exec;
#endif
    g_libm_table = libm_table;
    g_main_interp = PyInterpreterState_Main();
    g_small_ints = g_main_interp == NULL
        ? NULL
        : &g_main_interp->runtime->static_objects.singletons.small_ints[_PY_NSMALLNEGINTS];
    return vectorcall_trampoline;
}

void v16_hot_bump(void) {
    // CPython 3.15t fires PyDict_EVENT_{ADDED,MODIFIED} inside the dict critical section before
    // committing the entry, so AcqRel here strictly precedes any visible dict update.
    atomic_fetch_add_explicit(&g_hot_epoch, 1u, memory_order_acq_rel);
}

uint64_t v16_hot_epoch(void) {
    return atomic_load_explicit(&g_hot_epoch, memory_order_acquire);
}

void v16_hot_put(
    uintptr_t key, uint64_t sig, uint8_t arity, V16JitEntry entry, void *counters,
    uint16_t ret_tags, uint8_t ret_arity, uint8_t has_safepoint,
    const uint64_t *fn_epoch, uint64_t expected_epoch, uint64_t expected_global_epoch
) {
    V16HotSlot *slot = &g_hot_cache[hot_slot_idx(key, sig, arity)];
    // Publish payload strictly before expected_global_epoch (captured before enabled/pause/deopt
    // checks so a concurrent disable() bump invalidates this slot cleanly).
#ifdef Py_GIL_DISABLED
    atomic_store_explicit(&slot->global_epoch, 0u, memory_order_release);
#endif
    slot->expected_epoch = expected_epoch;
    slot->fn_epoch = (const _Atomic(uint64_t) *)fn_epoch;
    slot->func_key = key;
    slot->entry = entry;
    slot->counters = (_Atomic(uint64_t) *)counters;
    slot->sig_bits = sig;
    slot->ret_tags = ret_tags;
    slot->arity = arity;
    slot->ret_arity = ret_arity;
    slot->has_safepoint = has_safepoint;
    atomic_store_explicit(&slot->global_epoch, expected_global_epoch, memory_order_release);
}

uint32_t v16_enter_wide(
    PyObject *func, PyObject *const *args, size_t nargs, uint64_t *raw_out, uint8_t *tags_out
) {
    if (nargs > (size_t)UINT16_MAX) return V16_ENTER_BAD_ARGS;
    if (has_thread_observer(current_tstate())) return V16_ENTER_OBSERVED;
    const PyFunctionObject *fo = (const PyFunctionObject *)func;
#ifdef Py_GIL_DISABLED
    int plain = 0, arity_ok = 0;
    Py_BEGIN_CRITICAL_SECTION(func);
    plain = (fo->func_defaults == NULL && fo->func_kwdefaults == NULL && fo->func_closure == NULL);
    arity_ok = (fo->func_code != NULL &&
                ((const PyCodeObject *)fo->func_code)->co_argcount == (int)nargs);
    Py_END_CRITICAL_SECTION();
    if (!plain) return V16_ENTER_NOT_PLAIN;
    if (!arity_ok) return V16_ENTER_BAD_ARGS;
#else
    if (((uintptr_t)fo->func_defaults | (uintptr_t)fo->func_kwdefaults |
         (uintptr_t)fo->func_closure) != 0u)
        return V16_ENTER_NOT_PLAIN;
    if (fo->func_code == NULL || ((const PyCodeObject *)fo->func_code)->co_argcount != (int)nargs)
        return V16_ENTER_BAD_ARGS;
#endif
    for (size_t i = 0; i < nargs; ++i) {
        uint32_t tag = v16_unbox_scalar(args[i], &raw_out[i]);
        if (tag != V16_SCALAR_I64 && tag != V16_SCALAR_F64 && tag != V16_SCALAR_BOOL)
            return V16_ENTER_BAD_ARGS;
        tags_out[i] = (uint8_t)tag;
    }
    return V16_ENTER_OK;
}

uint32_t v16_enter_fast(
    PyObject *func, PyObject *const *args, size_t nargs, uint64_t raw[8], uint16_t *sig_bits
) {
    uint64_t sig = 0u;
    if (has_thread_observer(current_tstate())) return V16_ENTER_OBSERVED;
    uint32_t status = enter_unbox(func, args, nargs, raw, &sig, 8u, 1);
    *sig_bits = (uint16_t)sig;
    return status;
}

int v16_eval_breaker_snapshot(const uintptr_t **eb_ptr, uint64_t *clean_val) {
    PyThreadState *ts = current_tstate();
    if (ts == NULL || ts->interp == NULL) return 0;
#ifdef Py_GIL_DISABLED
    atomic_thread_fence(memory_order_seq_cst);
#endif
    if (has_thread_observer(ts)) return 0;
    const uintptr_t mask = (uintptr_t)_PY_EVAL_EVENTS_MASK;
    const uintptr_t instr_ver =
        _Py_atomic_load_uintptr_acquire(&ts->interp->ceval.instrumentation_version);
    const uintptr_t cur = _Py_atomic_load_uintptr_acquire(&ts->eval_breaker);
    if ((instr_ver & mask) != 0u || (cur & ~mask) != instr_ver) return 0;
    *eb_ptr = (const uintptr_t *)&ts->eval_breaker;
    *clean_val = (uint64_t)instr_ver;
    return 1;
}

// A module attribute can be replaced before the first JIT call. Identify the
// implementation by its entry in the owning extension's method table instead.
const char *v16_module_method(PyObject *obj, PyObject *owner, const char *module) {
    if (!PyCFunction_CheckExact(obj)) return NULL;
    PyObject *self = PyCFunction_GET_SELF(obj);
    if (self == NULL || (owner != NULL && self != owner) || !PyModule_CheckExact(self)) return NULL;
    PyModuleDef *def = PyModule_GetDef(self);
    if (def == NULL || def->m_methods == NULL || strcmp(def->m_name, module) != 0) return NULL;
    for (PyMethodDef *m = def->m_methods; m->ml_name != NULL; ++m) {
        if (m == ((PyCFunctionObject *)obj)->m_ml) return m->ml_name;
    }
    return NULL;
}

uint32_t v16_classify_builtin(PyObject *obj) {
    if (obj == (PyObject *)&PyRange_Type) return V16_BUILTIN_RANGE;
    if (obj == (PyObject *)&PyLong_Type) return V16_BUILTIN_INT;
    if (obj == (PyObject *)&PyFloat_Type) return V16_BUILTIN_FLOAT;
    const char *name = v16_module_method(obj, NULL, "builtins");
    if (name != NULL && strcmp(name, "abs") == 0) return V16_BUILTIN_ABS;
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

vectorcallfunc v16_fn_stock_vectorcall(void) { return PyFunction_Type.tp_vectorcall; }

void v16_fn_set_vectorcall(PyObject *fn, vectorcallfunc vc) {
    if (fn == NULL || !PyFunction_Check(fn)) return;
    PyFunction_SetVectorcall((PyFunctionObject *)fn, vc);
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
    if (watcher_id < 0 || dict == NULL || !PyDict_CheckExact(dict)) return -1;
    if (PyDict_Watch(watcher_id, dict) == 0) return 0;
    PyErr_Clear();
    return -1;
}

// Returns 1 with a new reference in *out, 0 for an exact-dict miss, or -1 when the
// mapping, key, or table kind could invoke Python code or cannot be watched safely.
int v16_dict_lookup(PyObject *dict, PyObject *key, PyObject **out) {
    if (out == NULL) return -1;
    *out = NULL;
    if (dict == NULL || key == NULL || !PyDict_CheckExact(dict) || !PyUnicode_CheckExact(key))
        return -1;
    const Py_hash_t hash = PyObject_Hash(key);
    if (hash == -1) {
        PyErr_Clear();
        return -1;
    }
    PyDictObject *mp = (PyDictObject *)dict;
    PyObject *val = NULL;
    int rc = -1;
    Py_BEGIN_CRITICAL_SECTION(dict);
    if (mp->ma_keys != NULL && DK_IS_UNICODE(mp->ma_keys))
        rc = _PyDict_GetItemRef_KnownHash_LockHeld(mp, key, hash, &val);
    Py_END_CRITICAL_SECTION();
    if (rc < 0) {
        PyErr_Clear();
        return -1;
    }
    if (rc == 0) return 0;
    *out = val;
    return 1;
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

typedef struct PtrSet {
    uintptr_t *keys;
    size_t cap;
    size_t len;
} PtrSet;

static int ptr_set_insert(PtrSet *s, uintptr_t k) {
    if (k == 0u) return 0;
    if (s->len * 10u >= s->cap * 7u) {
        size_t ncap = s->cap == 0u ? 64u : s->cap * 2u;
        uintptr_t *nkeys = calloc(ncap, sizeof(*nkeys));
        if (nkeys == NULL) return -1;
        for (size_t i = 0; i < s->cap; ++i) {
            if (s->keys[i] == 0u) continue;
            size_t slot = ((s->keys[i] >> 4) * 11400714819323198485ull) & (ncap - 1u);
            while (nkeys[slot] != 0u) slot = (slot + 1u) & (ncap - 1u);
            nkeys[slot] = s->keys[i];
        }
        free(s->keys);
        s->keys = nkeys;
        s->cap = ncap;
    }
    size_t slot = ((k >> 4) * 11400714819323198485ull) & (s->cap - 1u);
    while (s->keys[slot] != 0u) {
        if (s->keys[slot] == k) return 0;
        slot = (slot + 1u) & (s->cap - 1u);
    }
    s->keys[slot] = k;
    s->len += 1u;
    return 1;
}

#ifdef Py_GIL_DISABLED
static Py_ssize_t member_func_offset(const PyTypeObject *tp) {
    for (const PyMemberDef *m = tp->tp_members; m != NULL && m->name != NULL; ++m) {
        if (strcmp(m->name, "__func__") == 0 &&
            (m->type == _Py_T_OBJECT || m->type == Py_T_OBJECT_EX) &&
            m->offset >= (Py_ssize_t)sizeof(PyObject)) {
            return m->offset;
        }
    }
    return -1;
}
#endif

static int append_dict_entries(
    PyObject *dict,
    PyObject *fns,
    PyObject *wrappers,
    PyObject *types,
    int is_type_dict,
    int *seen_oom
) {
    if (dict == NULL || !PyDict_Check(dict)) return 1;
    Py_ssize_t pos = 0;
    PyObject *k = NULL, *v = NULL;
    int ok = 1;
    Py_BEGIN_CRITICAL_SECTION(dict);
    while (PyDict_Next(dict, &pos, &k, &v)) {
        // Class tp_dict only enrolls staticmethod/classmethod wrappers so instance
        // methods taking non-scalar `self` incur zero vectorcall hook tax.
        if (!is_type_dict && PyFunction_Check(v)) {
            if (PyList_Append(fns, v) < 0) {
                PyErr_Clear();
                ok = 0;
                break;
            }
        } else if (!*seen_oom &&
                   (Py_IS_TYPE(v, &PyStaticMethod_Type) || Py_IS_TYPE(v, &PyClassMethod_Type))) {
            // Optional wrapper/type bookkeeping OOM stops class expansion, not plain-fn scanning.
            if (PyList_Append(wrappers, v) < 0) {
                PyErr_Clear();
                *seen_oom = 1;
            }
        } else if (!*seen_oom && PyType_Check(v)) {
            const unsigned long req = Py_TPFLAGS_HEAPTYPE | Py_TPFLAGS_READY;
            if ((PyType_GetFlags((PyTypeObject *)v) & req) == req && PyList_Append(types, v) < 0) {
                PyErr_Clear();
                *seen_oom = 1;
            }
        }
    }
    Py_END_CRITICAL_SECTION();
    return ok;
}

PyObject *v16_collect_live_functions(PyObject *caller_globals) {
    PyObject *out = PyList_New(0);
    PyObject *work = PyList_New(0);
    PyObject *type_work = PyList_New(0);
    PyObject *mods = PyList_New(0);
    PyObject *wrappers = PyList_New(0);
    PyObject *types = PyList_New(0);
#ifndef Py_GIL_DISABLED
    PyObject *func_key = PyUnicode_InternFromString("__func__");
#endif
    PtrSet seen = {NULL, 0u, 0u};
    if (out == NULL) {
        PyErr_Clear();
        goto done;
    }
    int seen_oom = (work == NULL || type_work == NULL || mods == NULL || wrappers == NULL ||
                    types == NULL
#ifndef Py_GIL_DISABLED
                    || func_key == NULL
#endif
    );
    if (seen_oom && PyErr_Occurred()) PyErr_Clear();
    int scanned_caller = 0;
    if (caller_globals != NULL && PyDict_Check(caller_globals)) {
        if (work == NULL || PyList_Append(work, caller_globals) < 0) {
            if (PyErr_Occurred()) PyErr_Clear();
            seen_oom = 1;
            if (!append_dict_entries(caller_globals, out, wrappers, types, 0, &seen_oom)) {
                goto done;
            }
            scanned_caller = 1;
        }
    }
    if (mods != NULL) {
        if (!append_dict_values(PyImport_GetModuleDict(), mods, 1)) seen_oom = 1;
        for (Py_ssize_t i = 0; i < PyList_GET_SIZE(mods); ++i) {
            PyObject *md = PyModule_GetDict(PyList_GET_ITEM(mods, i));
            if (md == NULL || !PyDict_Check(md) || (scanned_caller && md == caller_globals)) {
                continue;
            }
            if (work != NULL && PyList_Append(work, md) == 0) continue;
            if (PyErr_Occurred()) PyErr_Clear();
            seen_oom = 1;
            if (!append_dict_entries(md, out, wrappers, types, 0, &seen_oom)) goto done;
        }
    }
    // Iterative worklist walk over module dicts and ready heap-type MRO/tp_dict namespaces;
    // never invokes metaclasses, descriptors, or subclassed staticmethod/classmethod hooks.
    Py_ssize_t wi = 0, twi = 0, ti = 0;
    while ((work != NULL && wi < PyList_GET_SIZE(work)) ||
           (!seen_oom && type_work != NULL && twi < PyList_GET_SIZE(type_work))) {
        const int is_type_dict = (work == NULL || wi >= PyList_GET_SIZE(work));
        PyObject *d = Py_NewRef(
            is_type_dict ? PyList_GET_ITEM(type_work, twi++) : PyList_GET_ITEM(work, wi++)
        );
        if (!seen_oom) {
            const int ins = ptr_set_insert(&seen, (uintptr_t)d);
            if (ins == 0) {
                Py_DECREF(d);
                continue;
            }
            if (ins < 0) {
                // On visited-set OOM, stop expanding type dicts so termination stays guaranteed,
                // while still finishing the bounded module-dict scan for plain functions.
                seen_oom = 1;
                if (is_type_dict) {
                    Py_DECREF(d);
                    continue;
                }
            }
        } else if (is_type_dict) {
            Py_DECREF(d);
            continue;
        }
        int ok = append_dict_entries(d, out, wrappers, types, is_type_dict, &seen_oom);
        Py_DECREF(d);
        if (!ok) break;
        while (!seen_oom && ti < PyList_GET_SIZE(types)) {
            PyObject *t = Py_NewRef(PyList_GET_ITEM(types, ti++));
            PyObject *mro = NULL;
            Py_BEGIN_CRITICAL_SECTION(t);
            mro = Py_XNewRef(((PyTypeObject *)t)->tp_mro);
            Py_END_CRITICAL_SECTION();
            if (mro != NULL && PyTuple_Check(mro)) {
                const unsigned long req = Py_TPFLAGS_HEAPTYPE | Py_TPFLAGS_READY;
                for (Py_ssize_t mi = 0; mi < PyTuple_GET_SIZE(mro); ++mi) {
                    PyObject *b = PyTuple_GET_ITEM(mro, mi);
                    if (!PyType_Check(b) || (PyType_GetFlags((PyTypeObject *)b) & req) != req)
                        continue;
                    PyObject *td = PyType_GetDict((PyTypeObject *)b);
                    if (td == NULL) {
                        if (PyErr_Occurred()) PyErr_Clear();
                        continue;
                    }
                    if (PyDict_Check(td) && PyList_Append(type_work, td) < 0) {
                        PyErr_Clear();
                        seen_oom = 1;
                    }
                    Py_DECREF(td);
                    if (seen_oom) break;
                }
            }
            Py_XDECREF(mro);
            Py_DECREF(t);
        }
    }
#ifdef Py_GIL_DISABLED
    // On 3.15t, staticmethod/classmethod __init__ mutates sm_callable/cm_callable without
    // locking the wrapper; snapshot the raw slots once under stop-the-world (zero allocations,
    // zero locks, zero Python calls while paused) to avoid racing with concurrent reinit.
    const Py_ssize_t n_w = (wrappers != NULL) ? PyList_GET_SIZE(wrappers) : 0;
    if (n_w > 0) {
        const Py_ssize_t sm_off = member_func_offset(&PyStaticMethod_Type);
        const Py_ssize_t cm_off = member_func_offset(&PyClassMethod_Type);
        PyObject **snap = calloc((size_t)n_w, sizeof(*snap));
        PyThreadState *ts = current_tstate();
        Py_ssize_t n_snap = 0;
        if (snap != NULL && ts != NULL && ts->interp != NULL) {
            _PyEval_StopTheWorld(ts->interp);
            for (Py_ssize_t i = 0; i < n_w; ++i) {
                PyObject *w = PyList_GET_ITEM(wrappers, i);
                const Py_ssize_t off = Py_IS_TYPE(w, &PyStaticMethod_Type) ? sm_off : cm_off;
                if (off < (Py_ssize_t)sizeof(PyObject)) continue;
                PyObject *fn = *(PyObject *const *)((const char *)w + off);
                if (fn != NULL && PyFunction_Check(fn)) snap[n_snap++] = Py_NewRef(fn);
            }
            _PyEval_StartTheWorld(ts->interp);
            for (Py_ssize_t i = 0; i < n_snap; ++i) {
                if (PyList_Append(out, snap[i]) < 0) PyErr_Clear();
                Py_DECREF(snap[i]);
            }
        }
        free(snap);
    }
#else
    if (wrappers != NULL && func_key != NULL) {
        for (Py_ssize_t wri = 0; wri < PyList_GET_SIZE(wrappers); ++wri) {
            PyObject *w = Py_NewRef(PyList_GET_ITEM(wrappers, wri));
            PyObject *fn = PyObject_GetAttr(w, func_key);
            Py_DECREF(w);
            if (fn == NULL) {
                if (PyErr_Occurred()) PyErr_Clear();
                continue;
            }
            if (PyFunction_Check(fn) && PyList_Append(out, fn) < 0) PyErr_Clear();
            Py_DECREF(fn);
        }
    }
#endif
done:
    if (PyErr_Occurred()) PyErr_Clear();
    free(seen.keys);
#ifndef Py_GIL_DISABLED
    Py_XDECREF(func_key);
#endif
    Py_XDECREF(types);
    Py_XDECREF(wrappers);
    Py_XDECREF(mods);
    Py_XDECREF(type_work);
    Py_XDECREF(work);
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
    PyCodeObject *code = (PyCodeObject *)code_obj;
    if (code->co_ncellvars != 0 || Py_SIZE(code) <= 0 || code->_co_firsttraceable < 0 ||
        pc_codeunits < (uint32_t)code->_co_firsttraceable ||
        pc_codeunits >= (uint32_t)Py_SIZE(code) || n_locals > (uint32_t)code->co_nlocals ||
        (code->co_flags & (CO_GENERATOR | CO_COROUTINE | CO_ITERABLE_COROUTINE |
                           CO_ASYNC_GENERATOR)) != 0 ||
        (code->co_flags & CO_OPTIMIZED) == 0 ||
        (n_locals > 0u && locals == NULL) || (n_stack > 0u && stack == NULL)) {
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
        PyErr_SetString(PyExc_ValueError, "deopt stack exceeds code capacity");
        return NULL;
    }
    size_t total_slots = (size_t)n_locals + (size_t)n_stack + (size_t)code->co_nfreevars;
    PyObject *bl_stack[32] = {0};
    PyObject *bs_stack[32] = {0};
    PyObject *bc_cells_stack[32] = {0};
    PyObject **bl = bl_stack;
    PyObject **bs = bs_stack;
    PyObject **bc_cells = bc_cells_stack;
    int heap_bl = 0;
    int heap_bs = 0;
    int heap_bc_cells = 0;
    if (total_slots > 32u) {
        bl = n_locals ? calloc(n_locals, sizeof(PyObject *)) : NULL;
        bs = n_stack ? calloc(n_stack, sizeof(PyObject *)) : NULL;
        bc_cells = code->co_nfreevars
            ? calloc((size_t)code->co_nfreevars, sizeof(PyObject *))
            : NULL;
        heap_bl = n_locals != 0;
        heap_bs = n_stack != 0;
        heap_bc_cells = code->co_nfreevars != 0;
    }
    if ((n_locals && bl == NULL) || (n_stack && bs == NULL) ||
        (code->co_nfreevars && bc_cells == NULL)) {
        PyErr_NoMemory();
        goto fail;
    }
    for (uint32_t i = 0u; i < n_locals; ++i) {
        if (locals[i].tag == V16_DEOPT_BORROWED_OBJ) {
            if (locals[i].a == 0u) {
                PyErr_SetString(PyExc_ValueError, "null borrowed deopt object");
                goto fail;
            }
            bl[i] = Py_NewRef((PyObject *)(uintptr_t)locals[i].a);
        }
    }
    for (uint32_t k = 0u; k < n_stack; ++k) {
        if (stack[k].tag == V16_DEOPT_BORROWED_OBJ) {
            if (stack[k].a == 0u) {
                PyErr_SetString(PyExc_ValueError, "null borrowed deopt object");
                goto fail;
            }
            bs[k] = Py_NewRef((PyObject *)(uintptr_t)stack[k].a);
        }
    }
    for (uint32_t i = 0u; i < n_locals; ++i) {
        if (locals[i].tag == V16_DEOPT_BORROWED_OBJ) continue;
        bl[i] = box_deopt_slot(&locals[i]);
        if (bl[i] == NULL && locals[i].tag != V16_DEOPT_NULL) goto fail;
    }
    for (uint32_t k = 0u; k < n_stack; ++k) {
        if (stack[k].tag == V16_DEOPT_BORROWED_OBJ) continue;
        bs[k] = box_deopt_slot(&stack[k]);
        if (bs[k] == NULL && stack[k].tag != V16_DEOPT_NULL) goto fail;
    }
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
    _Py_CODEUNIT *tlbc = _PyEval_GetExecutableCode(ts, code);
    if (tlbc == NULL) goto fail;
#endif
    _PyInterpreterFrame *frame = _PyThreadState_PushFrame(ts, (size_t)code->co_framesize);
    if (frame == NULL) goto fail;
    _PyFrame_Initialize(
        ts, frame, PyStackRef_FromPyObjectNew(func), NULL, code, 0, ts->current_frame);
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
#ifdef Py_GIL_DISABLED
    frame->instr_ptr = tlbc + pc_codeunits;
    frame->tlbc_index = ((_PyThreadStateImpl *)ts)->tlbc_index;
#else
    frame->instr_ptr += pc_codeunits;
#endif
    if (heap_bl) free(bl);
    if (heap_bs) free(bs);
    if (heap_bc_cells) free(bc_cells);
    PyObject *result = _PyEval_EvalFrameDefault(ts, frame, 0);
    return result;

fail:
    if (bl != NULL)
        for (uint32_t i = 0u; i < n_locals; ++i) Py_XDECREF(bl[i]);
    if (bs != NULL)
        for (uint32_t k = 0u; k < n_stack; ++k) Py_XDECREF(bs[k]);
    if (bc_cells != NULL)
        for (Py_ssize_t j = 0; j < code->co_nfreevars; ++j) Py_XDECREF(bc_cells[j]);
    if (heap_bl) free(bl);
    if (heap_bs) free(bs);
    if (heap_bc_cells) free(bc_cells);
    return NULL;
}
