// SPDX-License-Identifier: MIT
// Sole Py_BUILD_CORE translation unit for CPython 3.15 / 3.15t (defined via build.rs).
#define PY_SSIZE_T_CLEAN

#include "v16_py_island.h"

#include <opcode.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

// CPython 3.15 internal inline headers contain unused parameters under -Wextra.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#include <internal/pycore_ceval.h>
#include <internal/pycore_code.h>
#include <internal/pycore_dict.h>
#include <internal/pycore_instruments.h>
#include <internal/pycore_interp_structs.h>
#include <internal/pycore_long.h>
#include <internal/pycore_opcode_metadata.h>
#include <internal/pycore_opcode_utils.h>
#pragma GCC diagnostic pop

_Static_assert(sizeof(void *) == 8, "V16 requires 64-bit pointers");
_Static_assert(sizeof(_Atomic(uintptr_t)) == sizeof(uintptr_t), "atomic uintptr_t size mismatch");
_Static_assert(ATOMIC_POINTER_LOCK_FREE == 2, "atomic pointer must be lock-free");

// Use PyThreadState_GetUnchecked() because Py_BUILD_CORE=1 without Py_BUILD_CORE_MODULE
// references the unexported _Py_tss_tstate via _PyThreadState_GET().
static PyThreadState *current_tstate(void) {
    return PyThreadState_GetUnchecked();
}

static uint8_t base_opcode(uint8_t op) {
    const uint8_t u = _PyCode_Deinstrument(op);
    const uint8_t raw = u != 0u ? u : op;
    const uint8_t d = _PyOpcode_Deopt[raw];
    return d != 0u ? d : raw;
}

static uint8_t inline_cache_units(uint8_t op) {
    const uint8_t u = _PyCode_Deinstrument(op);
    const uint8_t raw = u != 0u ? u : op;
    const uint8_t c_raw = _PyOpcode_Caches[raw];
    const uint8_t c_base = _PyOpcode_Caches[base_opcode(raw)];
    return c_raw > c_base ? c_raw : c_base;
}

static uint32_t map_binop(uint32_t arg, uint32_t *is_inplace) {
    *is_inplace = (arg >= 13u && arg <= 25u) ? 1u : 0u;
    switch (arg) {
        case NB_ADD: case NB_INPLACE_ADD: return V16_BIN_ADD;
        case NB_SUBTRACT: case NB_INPLACE_SUBTRACT: return V16_BIN_SUB;
        case NB_MULTIPLY: case NB_INPLACE_MULTIPLY: return V16_BIN_MUL;
        case NB_TRUE_DIVIDE: case NB_INPLACE_TRUE_DIVIDE: return V16_BIN_TRUE_DIV;
        case NB_FLOOR_DIVIDE: case NB_INPLACE_FLOOR_DIVIDE: return V16_BIN_FLOOR_DIV;
        case NB_REMAINDER: case NB_INPLACE_REMAINDER: return V16_BIN_MOD;
        case NB_AND: case NB_INPLACE_AND: return V16_BIN_BIT_AND;
        case NB_OR: case NB_INPLACE_OR: return V16_BIN_BIT_OR;
        case NB_XOR: case NB_INPLACE_XOR: return V16_BIN_BIT_XOR;
        case NB_LSHIFT: case NB_INPLACE_LSHIFT: return V16_BIN_LSHIFT;
        case NB_RSHIFT: case NB_INPLACE_RSHIFT: return V16_BIN_RSHIFT;
        default: return V16_BIN_UNSUPPORTED;
    }
}

static int has_active_or_registered_monitoring(PyThreadState *ts) {
    if (ts == NULL) return 0;
    if (_Py_atomic_load_ptr_acquire((const void *)&ts->c_tracefunc) != NULL ||
        _Py_atomic_load_ptr_acquire((const void *)&ts->c_profilefunc) != NULL) {
        return 1;
    }
    PyInterpreterState *interp = ts->interp;
    if (interp == NULL) return 0;
    if (_Py_atomic_load_ssize_acquire(&interp->sys_tracing_threads) != 0 ||
        _Py_atomic_load_ssize_acquire(&interp->sys_profiling_threads) != 0) {
        return 1;
    }
    for (size_t i = 0; i < _PY_MONITORING_UNGROUPED_EVENTS; ++i) {
        if (_Py_atomic_load_uint8(&interp->monitors.tools[i]) != 0u) return 1;
    }
    for (int tid = 0; tid < PY_MONITORING_TOOL_IDS; ++tid) {
        if (_Py_atomic_load_ptr_acquire((const void *)&interp->monitoring_tool_names[tid]) != NULL) {
            return 1;
        }
    }
    return 0;
}

int v16_init_island_state(void) {
    return 0;
}

#define PUSH_STRUCT(S) { 0u, sizeof(S) }
#define PUSH_FIELD(S, F) { offsetof(S, F), sizeof(((S *)0)->F) }

size_t v16_abi_field_layouts(V16FieldLayout *out, size_t cap) {
    static const V16FieldLayout kLayouts[] = {
        PUSH_STRUCT(V16AbiLayout),
        PUSH_FIELD(V16AbiLayout, py_major),
        PUSH_FIELD(V16AbiLayout, py_minor),
        PUSH_FIELD(V16AbiLayout, struct_size),
        PUSH_FIELD(V16AbiLayout, caps),
        PUSH_FIELD(V16AbiLayout, iter_stack_slots),
        PUSH_FIELD(V16AbiLayout, is_free_threaded),
        PUSH_FIELD(V16AbiLayout, pyobject_size),
        PUSH_FIELD(V16AbiLayout, ob_type_off),
        PUSH_FIELD(V16AbiLayout, ob_tid_off),
        PUSH_FIELD(V16AbiLayout, ob_ref_local_off),
        PUSH_FIELD(V16AbiLayout, ob_ref_shared_off),
        PUSH_FIELD(V16AbiLayout, pyfloat_fval_off),
        PUSH_FIELD(V16AbiLayout, codeunit_size),
        PUSH_FIELD(V16AbiLayout, pycode_size),
        PUSH_FIELD(V16AbiLayout, pydictv_valid_off),
        PUSH_FIELD(V16AbiLayout, pydictv_values_off),
        PUSH_FIELD(V16AbiLayout, eval_breaker_off),
        PUSH_STRUCT(V16CodeMeta),
        PUSH_FIELD(V16CodeMeta, argcount),
        PUSH_FIELD(V16CodeMeta, kwonlyargcount),
        PUSH_FIELD(V16CodeMeta, nlocals),
        PUSH_FIELD(V16CodeMeta, flags),
        PUSH_FIELD(V16CodeMeta, code_len),
        PUSH_FIELD(V16CodeMeta, units),
        PUSH_FIELD(V16CodeMeta, consts),
        PUSH_FIELD(V16CodeMeta, names),
        PUSH_STRUCT(V16DecodedInstr),
        PUSH_FIELD(V16DecodedInstr, op),
        PUSH_FIELD(V16DecodedInstr, offset),
        PUSH_FIELD(V16DecodedInstr, next_ip),
        PUSH_FIELD(V16DecodedInstr, arg),
        PUSH_FIELD(V16DecodedInstr, aux),
        PUSH_FIELD(V16DecodedInstr, target),
        PUSH_FIELD(V16DecodedInstr, obj_const),
        PUSH_STRUCT(V16FnInfo),
        PUSH_FIELD(V16FnInfo, code),
        PUSH_FIELD(V16FnInfo, globals),
        PUSH_FIELD(V16FnInfo, builtins),
        PUSH_FIELD(V16FnInfo, is_plain),
    };
    const size_t n = sizeof(kLayouts) / sizeof(kLayouts[0]);
    if (out != NULL && cap >= n) {
        memcpy(out, kLayouts, sizeof(kLayouts));
    }
    return n;
}

#undef PUSH_FIELD
#undef PUSH_STRUCT

int v16_code_meta(PyObject *code, V16CodeMeta *out) {
    if (code == NULL || out == NULL || !PyCode_Check(code)) return 0;
    const PyCodeObject *co = (const PyCodeObject *)code;
    out->argcount = co->co_argcount;
    out->kwonlyargcount = co->co_kwonlyargcount;
    out->nlocals = co->co_nlocals;
    out->flags = co->co_flags;
    out->code_len = (size_t)Py_SIZE(co);
    out->units = (const uint16_t *)_PyCode_CODE(co);
    out->consts = co->co_consts;
    out->names = co->co_names;
    return out->units != NULL ? 1 : 0;
}

int v16_decode_instr(const uint16_t *units, size_t len, size_t *ip, V16DecodedInstr *out) {
    if (units == NULL || ip == NULL || out == NULL) return -1;
    if (*ip >= len) return 0;
    memset(out, 0, sizeof(*out));
    const size_t start = *ip;
    uint32_t ext = 0u;
    uint32_t ext_count = 0u;
    uint8_t op = 0u;
    uint32_t arg = 0u;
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
    out->next_ip = (uint32_t)cur;
    out->arg = arg;

    switch (op) {
        case NOP:
        case RESUME:
        case NOT_TAKEN:
            out->op = V16_OP_NOP;
            out->arg = 0u;
            break;
        case LOAD_FAST:
        case LOAD_FAST_BORROW:
        case LOAD_FAST_CHECK:
            out->op = V16_OP_LOAD_FAST;
            break;
        case LOAD_FAST_LOAD_FAST:
        case LOAD_FAST_BORROW_LOAD_FAST_BORROW:
            out->op = V16_OP_LOAD_FAST_PAIR;
            out->arg = arg >> 4;
            out->aux = arg & 0xFu;
            break;
        case STORE_FAST:
            out->op = V16_OP_STORE_FAST;
            break;
        case STORE_FAST_STORE_FAST:
            out->op = V16_OP_STORE_FAST_PAIR;
            out->arg = arg >> 4;
            out->aux = arg & 0xFu;
            break;
        case STORE_FAST_LOAD_FAST:
            out->op = V16_OP_STORE_LOAD_FAST;
            out->arg = arg >> 4;
            out->aux = arg & 0xFu;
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
            out->op = V16_OP_LOAD_OBJECT;
            out->obj_const = ts->interp->common_consts[arg];
            out->arg = 0u;
            break;
        }
        case LOAD_GLOBAL:
            out->op = V16_OP_LOAD_GLOBAL;
            out->arg = arg >> 1;
            out->aux = arg & 1u;
            break;
        case LOAD_ATTR:
            out->op = V16_OP_LOAD_ATTR;
            out->arg = arg >> 1;
            out->aux = arg & 1u;
            break;
        case BINARY_OP: {
            uint32_t inplace = 0u;
            out->op = V16_OP_BINARY_OP;
            out->arg = map_binop(arg, &inplace);
            out->aux = inplace;
            break;
        }
        case UNARY_NEGATIVE: out->op = V16_OP_UNARY_NEG; break;
        case UNARY_INVERT: out->op = V16_OP_UNARY_INVERT; break;
        case UNARY_NOT: out->op = V16_OP_UNARY_NOT; break;
        case COMPARE_OP: {
            const uint32_t pred = arg >> 5;
            if (pred > V16_CMP_GE) return -1;
            out->op = V16_OP_COMPARE_OP;
            out->arg = pred;
            out->aux = (arg & 16u) != 0u ? 1u : 0u;
            break;
        }
        case TO_BOOL: out->op = V16_OP_TO_BOOL; break;
        case POP_JUMP_IF_FALSE:
        case POP_JUMP_IF_TRUE:
        case POP_JUMP_IF_NONE:
        case POP_JUMP_IF_NOT_NONE:
        case JUMP_FORWARD:
        case FOR_ITER: {
            if ((size_t)arg > len - cur) return -1;
            out->target = (uint32_t)(cur + (size_t)arg);
            if (op == POP_JUMP_IF_FALSE) out->op = V16_OP_POP_JUMP_IF_FALSE;
            else if (op == POP_JUMP_IF_TRUE) out->op = V16_OP_POP_JUMP_IF_TRUE;
            else if (op == POP_JUMP_IF_NONE) out->op = V16_OP_POP_JUMP_IF_NONE;
            else if (op == POP_JUMP_IF_NOT_NONE) out->op = V16_OP_POP_JUMP_IF_NOT_NONE;
            else if (op == JUMP_FORWARD) out->op = V16_OP_JUMP;
            else out->op = V16_OP_FOR_ITER;
            out->aux = 0u;
            break;
        }
        case JUMP_BACKWARD:
        case JUMP_BACKWARD_NO_INTERRUPT:
            if ((size_t)arg > cur) return -1;
            out->op = V16_OP_JUMP;
            out->target = (uint32_t)(cur - (size_t)arg);
            out->aux = 1u;
            break;
        case GET_ITER: out->op = V16_OP_GET_ITER; break;
        case END_FOR: out->op = V16_OP_END_FOR; break;
        case POP_ITER: out->op = V16_OP_POP_ITER; break;
        case POP_TOP: out->op = V16_OP_POP_TOP; break;
        case PUSH_NULL: out->op = V16_OP_PUSH_NULL; break;
        case COPY: out->op = V16_OP_COPY; break;
        case SWAP: out->op = V16_OP_SWAP; break;
        case CALL: out->op = V16_OP_CALL; break;
        case BUILD_TUPLE: out->op = V16_OP_BUILD_TUPLE; break;
        case RETURN_VALUE: out->op = V16_OP_RETURN_VALUE; break;
        default:
            out->op = V16_OP_UNSUPPORTED;
            out->arg = (uint32_t)op;
            break;
    }
    return 1;
}

const uintptr_t *v16_current_eval_breaker_addr(void) {
    PyThreadState *ts = current_tstate();
    return ts != NULL ? (const uintptr_t *)&ts->eval_breaker : NULL;
}

const uintptr_t *v16_clean_eval_breaker_addr(void) {
    PyThreadState *ts = current_tstate();
    if (ts == NULL || ts->interp == NULL) return NULL;
    atomic_thread_fence(memory_order_seq_cst);
    if (has_active_or_registered_monitoring(ts)) return NULL;
    const uintptr_t mask = (uintptr_t)_PY_EVAL_EVENTS_MASK;
    const uintptr_t instr_ver = _Py_atomic_load_uintptr_acquire(&ts->interp->ceval.instrumentation_version);
    const uintptr_t cur = _Py_atomic_load_uintptr_acquire(&ts->eval_breaker);
    if ((instr_ver & mask) != 0u) return NULL;
    if ((cur & ~mask) != instr_ver) return NULL;
    return (const uintptr_t *)&ts->interp->ceval.instrumentation_version;
}

uint64_t v16_read_atomic_uintptr(const uintptr_t *ptr) {
    if (ptr == NULL) return 0u;
    return (uint64_t)_Py_atomic_load_uintptr_acquire(ptr);
}

int v16_handle_pending_eval(void) {
    PyThreadState *ts = current_tstate();
    if (ts == NULL) return PyErr_CheckSignals();
    if ((_Py_atomic_load_uintptr_acquire(&ts->eval_breaker) & _PY_EVAL_EVENTS_MASK) == 0u) {
        return 0;
    }
    return _Py_HandlePending(ts);
}

int v16_has_active_observation(void) {
    return has_active_or_registered_monitoring(current_tstate());
}

void v16_get_abi_layout(V16AbiLayout *out) {
    if (out == NULL) return;
    memset(out, 0, sizeof(*out));
    out->py_major = (uint32_t)PY_MAJOR_VERSION;
    out->py_minor = (uint32_t)PY_MINOR_VERSION;
    out->struct_size = sizeof(V16AbiLayout);
    out->caps = V16_CAP_PEP669_MONITORING | V16_CAP_TYPE_WATCHER | V16_CAP_EVAL_BREAKER_POLL;
    out->iter_stack_slots = 2u;
    out->pyobject_size = sizeof(PyObject);
    out->ob_type_off = offsetof(PyObject, ob_type);
#ifdef Py_GIL_DISABLED
    out->caps |= V16_CAP_FREE_THREADED;
    out->ob_tid_off = offsetof(PyObject, ob_tid);
    out->ob_ref_local_off = offsetof(PyObject, ob_ref_local);
    out->ob_ref_shared_off = offsetof(PyObject, ob_ref_shared);
    out->is_free_threaded = 1u;
#endif
    out->pyfloat_fval_off = offsetof(PyFloatObject, ob_fval);
    out->codeunit_size = sizeof(_Py_CODEUNIT);
    out->pycode_size = sizeof(PyCodeObject);
    out->pydictv_valid_off = offsetof(PyDictValues, valid);
    out->pydictv_values_off = offsetof(PyDictValues, values);
    out->eval_breaker_off = offsetof(PyThreadState, eval_breaker);
}

int v16_unbox_i64_exact(PyObject *obj, int64_t *out) {
    if (obj == NULL || out == NULL || !_PyLong_CheckExactAndCompact(obj)) return 0;
    *out = (int64_t)_PyLong_CompactValue((const PyLongObject *)obj);
    return 1;
}

int v16_unbox_f64_exact(PyObject *obj, double *out) {
    if (obj == NULL || out == NULL || !PyFloat_CheckExact(obj)) return 0;
    *out = PyFloat_AS_DOUBLE(obj);
    return 1;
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
    memset(out, 0, sizeof(*out));
    if (fn == NULL || !PyFunction_Check(fn)) return 0;
    PyFunctionObject *fo = (PyFunctionObject *)fn;
#ifdef Py_GIL_DISABLED
    Py_BEGIN_CRITICAL_SECTION(fn);
#endif
    out->code = Py_XNewRef(fo->func_code);
    out->globals = Py_XNewRef(fo->func_globals);
    out->builtins = Py_XNewRef(fo->func_builtins);
    out->is_plain = (fo->func_defaults == NULL && fo->func_kwdefaults == NULL && fo->func_closure == NULL) ? 1 : 0;
#ifdef Py_GIL_DISABLED
    Py_END_CRITICAL_SECTION();
#endif
    return 1;
}

int v16_fn_is_plain(PyObject *fn) {
    if (fn == NULL || !PyFunction_Check(fn)) return 0;
    const PyFunctionObject *fo = (const PyFunctionObject *)fn;
    int plain = 0;
#ifdef Py_GIL_DISABLED
    Py_BEGIN_CRITICAL_SECTION(fn);
#endif
    plain = (fo->func_defaults == NULL && fo->func_kwdefaults == NULL && fo->func_closure == NULL) ? 1 : 0;
#ifdef Py_GIL_DISABLED
    Py_END_CRITICAL_SECTION();
#endif
    return plain;
}

static _Atomic(V16FuncEventCb) g_func_cb = NULL;
static _Atomic(V16DictEventCb) g_dict_cb = NULL;

static int func_watcher_trampoline(PyFunction_WatchEvent ev, PyFunctionObject *fn, PyObject *new_val) {
    (void)new_val;
    V16FuncEventCb cb = atomic_load_explicit(&g_func_cb, memory_order_acquire);
    if (cb == NULL || fn == NULL) return 0;
    uint32_t norm = V16_FUNC_EV_OTHER;
    switch (ev) {
        case PyFunction_EVENT_CREATE: norm = V16_FUNC_EV_CREATE; break;
        case PyFunction_EVENT_DESTROY: norm = V16_FUNC_EV_DESTROY; break;
        case PyFunction_EVENT_MODIFY_CODE:
        case PyFunction_EVENT_MODIFY_DEFAULTS:
        case PyFunction_EVENT_MODIFY_KWDEFAULTS:
            norm = V16_FUNC_EV_INVALIDATE;
            break;
        default: break;
    }
    cb(norm, (PyObject *)fn);
    return 0;
}

static int dict_watcher_trampoline(PyDict_WatchEvent ev, PyObject *dict, PyObject *key, PyObject *new_val) {
    (void)new_val;
    V16DictEventCb cb = atomic_load_explicit(&g_dict_cb, memory_order_acquire);
    if (cb == NULL || dict == NULL) return 0;
    const uint32_t norm = (ev == PyDict_EVENT_DEALLOCATED) ? V16_DICT_EV_DEALLOCATED : V16_DICT_EV_MUTATED;
    cb(norm, dict, key);
    return 0;
}

int v16_register_watchers(V16FuncEventCb fcb, V16DictEventCb dcb, int *func_id, int *dict_id) {
    if (func_id == NULL || dict_id == NULL) return -1;
    *func_id = -1;
    *dict_id = -1;
    atomic_store_explicit(&g_dict_cb, dcb, memory_order_release);
    atomic_store_explicit(&g_func_cb, fcb, memory_order_release);
    int did = PyDict_AddWatcher(dict_watcher_trampoline);
    if (did < 0) {
        PyErr_Clear();
        return -1;
    }
    int fid = PyFunction_AddWatcher(func_watcher_trampoline);
    if (fid < 0) {
        PyErr_Clear();
        PyDict_ClearWatcher(did);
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
    if (PyDict_Watch(watcher_id, dict) != 0) {
        PyErr_Clear();
        return -1;
    }
    return 0;
}

int v16_is_builtin_range(PyObject *obj) {
    return obj == (PyObject *)&PyRange_Type;
}

int v16_is_builtin_int(PyObject *obj) {
    return obj == (PyObject *)&PyLong_Type;
}

int v16_is_builtin_float(PyObject *obj) {
    return obj == (PyObject *)&PyFloat_Type;
}

PyObject *v16_dict_get_item_ref(PyObject *dict, PyObject *key) {
    if (dict == NULL || key == NULL || !PyDict_Check(dict) || !PyUnicode_CheckExact(key)) {
        return NULL;
    }
    PyObject *val = NULL;
    const int rc = PyDict_GetItemRef(dict, key, &val);
    if (rc > 0) {
        return val;
    }
    if (rc < 0) {
        PyErr_Clear();
    }
    return NULL;
}

PyObject *v16_dict_snapshot_values(PyObject *dict, uint32_t filter_kind) {
    if (dict == NULL || !PyDict_Check(dict)) {
        return NULL;
    }
    PyObject *list = PyList_New(0);
    if (list == NULL) {
        PyErr_Clear();
        return NULL;
    }
    Py_ssize_t pos = 0;
    PyObject *k = NULL;
    PyObject *v = NULL;
    int ok = 1;
    Py_BEGIN_CRITICAL_SECTION(dict);
    while (PyDict_Next(dict, &pos, &k, &v)) {
        const int match = (filter_kind == V16_SNAP_FUNCTIONS)
            ? PyFunction_Check(v)
            : (filter_kind == V16_SNAP_MODULES ? PyModule_Check(v) : 0);
        if (match && PyList_Append(list, v) < 0) {
            PyErr_Clear();
            ok = 0;
            break;
        }
    }
    Py_END_CRITICAL_SECTION();
    if (!ok) {
        Py_DECREF(list);
        return NULL;
    }
    return list;
}
