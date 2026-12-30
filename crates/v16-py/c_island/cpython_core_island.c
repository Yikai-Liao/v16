// SPDX-License-Identifier: MIT
// Sole Py_BUILD_CORE translation unit (defined via build flags, never here).
#define PY_SSIZE_T_CLEAN

#include "v16_py_island.h"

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
#pragma GCC diagnostic pop

_Static_assert(sizeof(_Atomic(uintptr_t)) == sizeof(uintptr_t), "atomic uintptr_t size mismatch");
_Static_assert(ATOMIC_POINTER_LOCK_FREE == 2, "atomic pointer must be lock-free");

// Stores CPython's immortal _PyInstrumentation_DISABLE singleton without any lock or leaked ref.
static _Atomic(PyObject *) g_monitoring_disable = NULL;

// Use PyThreadState_GetUnchecked() instead of _PyThreadState_GET() because under Py_BUILD_CORE=1
// without Py_BUILD_CORE_MODULE, _PyThreadState_GET() references the unexported _Py_tss_tstate.
static PyThreadState *current_tstate(void) {
    return PyThreadState_GetUnchecked();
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

static PyObject *monitoring_disable_sentinel(void) {
    PyObject *sentinel = atomic_load_explicit(&g_monitoring_disable, memory_order_acquire);
    return sentinel != NULL ? sentinel : &_PyInstrumentation_DISABLE;
}

int v16_init_island_state(void) {
    PyObject *expected = NULL;
    PyObject *sentinel = &_PyInstrumentation_DISABLE;
    (void)atomic_compare_exchange_strong_explicit(
        &g_monitoring_disable, &expected, sentinel,
        memory_order_release, memory_order_relaxed
    );
    return 0;
}

uint8_t v16_base_opcode(uint8_t op) {
    const uint8_t u = _PyCode_Deinstrument(op);
    const uint8_t raw = u != 0u ? u : op;
    const uint8_t d = _PyOpcode_Deopt[raw];
    return d != 0u ? d : raw;
}

uint8_t v16_inline_cache_units(uint8_t op) {
    const uint8_t u = _PyCode_Deinstrument(op);
    const uint8_t raw = u != 0u ? u : op;
    const uint8_t c_raw = _PyOpcode_Caches[raw];
    const uint8_t c_base = _PyOpcode_Caches[v16_base_opcode(raw)];
    return c_raw > c_base ? c_raw : c_base;
}

const uint16_t *v16_code_units(PyObject *code, size_t *out_len) {
    if (code == NULL || !PyCode_Check(code)) {
        if (out_len != NULL) *out_len = 0u;
        return NULL;
    }
    const PyCodeObject *co = (const PyCodeObject *)code;
    if (out_len != NULL) *out_len = (size_t)Py_SIZE(co);
    return (const uint16_t *)_PyCode_CODE(co);
}

const uintptr_t *v16_current_eval_breaker_addr(void) {
    PyThreadState *ts = current_tstate();
    return ts != NULL ? (const uintptr_t *)&ts->eval_breaker : NULL;
}

void v16_sync_clean_eval_breaker(void) {
    PyThreadState *ts = current_tstate();
    if (ts == NULL || ts->interp == NULL) return;
    atomic_thread_fence(memory_order_seq_cst);
    (void)has_active_or_registered_monitoring(ts);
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
    // Per-interpreter lifetime; only used as clean baseline for comparison against &ts->eval_breaker.
    return (const uintptr_t *)&ts->interp->ceval.instrumentation_version;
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

int v16_fire_line_event(PyObject *code, int32_t offset, int32_t lineno) {
    (void)offset;
    PyThreadState *ts = current_tstate();
    if (ts == NULL || ts->interp == NULL || code == NULL || !PyCode_Check(code)) return 1;
    const PyCodeObject *co = (const PyCodeObject *)code;
    uint8_t tools = _Py_atomic_load_uint8(&ts->interp->monitors.tools[PY_MONITORING_EVENT_LINE]);
    const _PyCoMonitoringData *co_mon =
        (const _PyCoMonitoringData *)_Py_atomic_load_ptr_acquire((const void *)&co->_co_monitoring);
    if (co_mon != NULL) {
        tools |= _Py_atomic_load_uint8(&co_mon->active_monitors.tools[PY_MONITORING_EVENT_LINE]);
    }
    if (tools == 0u) return 1;
#ifdef Py_GIL_DISABLED
    // Free-threaded 3.15t: monitoring_callables has no exported lock against concurrent
    // register_callback updates. Defer active observation safely to the stock interpreter.
    (void)lineno;
    return 2;
#else
    PyObject *disable_obj = monitoring_disable_sentinel();
    int any_active = 0;
    int all_disabled = 1;
    for (int tid = 0; tid < PY_MONITORING_TOOL_IDS; ++tid) {
        if ((tools & (1u << tid)) == 0u) continue;
        PyObject *cb = (PyObject *)_Py_atomic_load_ptr_acquire(
            (const void *)&ts->interp->monitoring_callables[tid][PY_MONITORING_EVENT_LINE]
        );
        if (cb == NULL || cb == Py_None) continue;
        any_active = 1;
        Py_INCREF(cb);
        PyObject *line_obj = PyLong_FromLong(lineno);
        if (line_obj == NULL) {
            Py_DECREF(cb);
            return -1;
        }
        PyObject *res = PyObject_CallFunctionObjArgs(cb, code, line_obj, NULL);
        Py_DECREF(line_obj);
        Py_DECREF(cb);
        if (res == NULL) return -1;
        if (res != disable_obj) all_disabled = 0;
        Py_DECREF(res);
    }
    return (!any_active || all_disabled) ? 1 : 0;
#endif
}

void v16_get_abi_layout(V16AbiLayout *out) {
    if (out == NULL) return;
    memset(out, 0, sizeof(*out));
    out->pyobject_size = sizeof(PyObject);
    out->ob_type_off = offsetof(PyObject, ob_type);
#ifdef Py_GIL_DISABLED
    out->ob_tid_off = offsetof(PyObject, ob_tid);
    out->ob_ref_local_off = offsetof(PyObject, ob_ref_local);
    out->ob_ref_shared_off = offsetof(PyObject, ob_ref_shared);
    out->is_free_threaded = 1u;
#else
    out->ob_tid_off = 0u;
    out->ob_ref_local_off = 0u;
    out->ob_ref_shared_off = 0u;
    out->is_free_threaded = 0u;
#endif
    out->pyfloat_fval_off = offsetof(PyFloatObject, ob_fval);
    out->codeunit_size = sizeof(_Py_CODEUNIT);
    out->pycode_size = sizeof(PyCodeObject);
    out->pydictv_valid_off = offsetof(PyDictValues, valid);
    out->pydictv_values_off = offsetof(PyDictValues, values);
    out->eval_breaker_off = offsetof(PyThreadState, eval_breaker);
}

int v16_is_gil_enabled(void) {
#ifdef Py_GIL_DISABLED
    PyThreadState *ts = current_tstate();
    if (ts == NULL || ts->interp == NULL || ts->interp->ceval.gil == NULL) return 0;
    return _PyEval_IsGILEnabled(ts) ? 1 : 0;
#else
    return 1;
#endif
}

int v16_module_set_nogil(PyObject *mod) {
    if (mod == NULL) return -1;
#ifdef Py_GIL_DISABLED
    return PyUnstable_Module_SetGIL(mod, Py_MOD_GIL_NOT_USED);
#else
    (void)mod;
    return 0;
#endif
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
