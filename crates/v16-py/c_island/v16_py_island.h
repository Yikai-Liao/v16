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
    size_t   pyfloat_fval_off;
    size_t   codeunit_size;
    size_t   pycode_size;
    size_t   pydictv_valid_off;
    size_t   pydictv_values_off;
    size_t   eval_breaker_off;
    uint32_t is_free_threaded;
} V16AbiLayout;

// Strip PEP 669 instrumentation and adaptive specialization back to base opcode.
uint8_t v16_base_opcode(uint8_t op);

// Return inline cache size in 2-byte code units for a raw/specialized/instrumented opcode.
uint8_t v16_inline_cache_units(uint8_t op);

// Return pointer to 2-byte wordcode stream inside PyCodeObject and set *out_len if non-null.
const uint16_t *v16_code_units(PyObject *code, size_t *out_len);

// Anchor the interpreter's main-thread eval_breaker pointer so worker compiles never dangle.
void v16_init_eval_breaker_anchor(void);

// Return a lifetime-safe eval_breaker address (falls back to instrumentation_version).
const uintptr_t *v16_eval_breaker_addr(void);

// Sync and return the shared clean eval_breaker baseline address, or NULL when monitoring is active.
const uintptr_t *v16_clean_eval_breaker_addr(void);

// Advance the shared clean eval_breaker baseline after monitoring completely detaches.
void v16_sync_clean_eval_breaker(void);

// Dispatch pending signals, GC, GIL drop, and async exceptions on the current thread.
int v16_handle_pending_eval(void);

// Return 1 if tracing, profiling, or sys.monitoring events are active globally; 0 otherwise.
int v16_has_active_observation(void);

// Fire sys.monitoring LINE callbacks for code at lineno (offset reserved).
// Returns -1 on Python exception, 0 to continue firing, 1 if disabled or no active tool.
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
