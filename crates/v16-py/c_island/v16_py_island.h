// SPDX-License-Identifier: MIT
#ifndef V16_PY_ISLAND_H
#define V16_PY_ISLAND_H

// Pure C11 boundary over CPython 3.15 / 3.15t internal headers.
// Only cpython_core_island.c is compiled with -DPy_BUILD_CORE=1.

// Python.h must precede standard C headers so pyconfig.h feature macros apply first.
#include <Python.h>

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct V16AbiLayout {
    size_t   pyobject_size;
    size_t   ob_type_off;
    size_t   ob_tid_off;        // 0 on GIL builds; Py_GIL_DISABLED Biased RC offset otherwise.
    size_t   ob_ref_local_off;  // 0 on GIL builds; Py_GIL_DISABLED Biased RC offset otherwise.
    size_t   ob_ref_shared_off; // 0 on GIL builds; Py_GIL_DISABLED Biased RC offset otherwise.
    size_t   pyfloat_fval_off;
    size_t   codeunit_size;
    size_t   pycode_size;
    size_t   pydictv_valid_off;
    size_t   pydictv_values_off;
    size_t   eval_breaker_off;
    uint32_t is_free_threaded;
} V16AbiLayout;

// One-time lock-free initializer called at module init (outside any lock).
// Returns 0 on success.
int v16_init_island_state(void);

// Strip PEP 669 instrumentation and adaptive specialization back to base opcode.
uint8_t v16_base_opcode(uint8_t op);

// Return inline cache size in 2-byte code units for a raw/specialized/instrumented opcode.
uint8_t v16_inline_cache_units(uint8_t op);

// Return pointer to 2-byte wordcode stream inside PyCodeObject and set *out_len if non-null.
const uint16_t *v16_code_units(PyObject *code, size_t *out_len);

// Return the executing thread's &PyThreadState->eval_breaker, valid for the active vectorcall.
// Never caches a cross-thread pointer (prevents worker-exit UAF and missed async/STW bits).
const uintptr_t *v16_current_eval_breaker_addr(void);

// Return the current interpreter's clean instrumentation_version baseline address for equality
// checks against *v16_current_eval_breaker_addr(), or NULL when observation/events are active.
// Never poll this address alone as a safepoint.
const uintptr_t *v16_clean_eval_breaker_addr(void);

// Issue a per-interpreter visibility barrier when observation is inactive.
void v16_sync_clean_eval_breaker(void);

// Dispatch pending signals, GC, GIL drop, and async exceptions on the current thread.
int v16_handle_pending_eval(void);

// Return 1 if tracing, profiling, or sys.monitoring events are active on the current interpreter.
int v16_has_active_observation(void);

// Fire sys.monitoring LINE callbacks for code at lineno (offset reserved; PEP 669 takes line).
// Returns -1 on Python exception, 0 to continue firing, 1 if disabled or no active tool,
// or 2 on free-threaded 3.15t when active observation must defer to the stock interpreter.
int v16_fire_line_event(PyObject *code, int32_t offset, int32_t lineno);

// Populate real sizeof/offsetof layout metrics from CPython 3.15 / 3.15t internal headers.
void v16_get_abi_layout(V16AbiLayout *out);

// Return 1 if the GIL is enabled at runtime on the current interpreter, 0 if free-threaded.
int v16_is_gil_enabled(void);

// Declare Py_MOD_GIL_NOT_USED on mod when built with Py_GIL_DISABLED; no-op returning 0 otherwise.
int v16_module_set_nogil(PyObject *mod);

// Exact non-bool compact-int unbox into *out; returns 1 on hit, 0 on miss.
int v16_unbox_i64_exact(PyObject *obj, int64_t *out);

// Exact float unbox into *out; returns 1 on hit, 0 on miss.
int v16_unbox_f64_exact(PyObject *obj, double *out);

#ifdef __cplusplus
}
#endif

#endif // V16_PY_ISLAND_H
