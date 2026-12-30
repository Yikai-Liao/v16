// SPDX-License-Identifier: MIT
#ifndef V16_PY_ISLAND_H
#define V16_PY_ISLAND_H

// Pure C11 cross-version boundary: CPython 3.15 / 3.15t implemented; 3.12-3.14 extension contract.
// Exactly one minor-version file (e.g. py315.c) is compiled with -DPy_BUILD_CORE=1.

// Python.h must precede standard C headers so pyconfig.h feature macros apply first.
#include <Python.h>

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Capability bitmask reported in V16AbiLayout.caps.
#define V16_CAP_FREE_THREADED     (UINT64_C(1) << 0)
#define V16_CAP_PEP669_MONITORING (UINT64_C(1) << 1)
#define V16_CAP_TYPE_WATCHER      (UINT64_C(1) << 2)
#define V16_CAP_EVAL_BREAKER_POLL (UINT64_C(1) << 3)

typedef struct V16AbiLayout {
    uint32_t py_major;
    uint32_t py_minor;
    size_t   struct_size;
    uint64_t caps;
    uint32_t iter_stack_slots;
    uint32_t is_free_threaded;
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
} V16AbiLayout;

typedef struct V16FieldLayout {
    size_t offset;
    size_t size;
} V16FieldLayout;

typedef enum V16BinOp {
    V16_BIN_ADD = 0,
    V16_BIN_SUB,
    V16_BIN_MUL,
    V16_BIN_TRUE_DIV,
    V16_BIN_FLOOR_DIV,
    V16_BIN_MOD,
    V16_BIN_BIT_AND,
    V16_BIN_BIT_OR,
    V16_BIN_BIT_XOR,
    V16_BIN_LSHIFT,
    V16_BIN_RSHIFT,
    V16_BIN_UNSUPPORTED,
} V16BinOp;

typedef enum V16CmpOp {
    V16_CMP_LT = 0,
    V16_CMP_LE,
    V16_CMP_EQ,
    V16_CMP_NE,
    V16_CMP_GT,
    V16_CMP_GE,
} V16CmpOp;

typedef enum V16CanonicalOp {
    V16_OP_NOP = 0,
    V16_OP_LOAD_FAST,
    V16_OP_LOAD_FAST_PAIR,       // arg = first, aux = second (pushes first then second)
    V16_OP_STORE_FAST,
    V16_OP_STORE_FAST_PAIR,      // arg = first popped, aux = second popped
    V16_OP_STORE_LOAD_FAST,      // arg = store idx, aux = load idx
    V16_OP_LOAD_CONST,           // arg = co_consts index
    V16_OP_LOAD_SMALL_INT,       // arg = non-negative small int literal
    V16_OP_LOAD_OBJECT,          // obj_const = borrowed immortal/interp constant
    V16_OP_LOAD_GLOBAL,          // arg = co_names index, aux = push_null (0/1)
    V16_OP_LOAD_ATTR,            // arg = co_names index, aux = load_method (0/1)
    V16_OP_BINARY_OP,            // arg = V16BinOp, aux = is_inplace (0/1)
    V16_OP_UNARY_NEG,
    V16_OP_UNARY_INVERT,
    V16_OP_UNARY_NOT,
    V16_OP_COMPARE_OP,           // arg = V16CmpOp, aux = to_bool (0/1)
    V16_OP_TO_BOOL,
    V16_OP_POP_JUMP_IF_FALSE,    // target = absolute code-unit index
    V16_OP_POP_JUMP_IF_TRUE,     // target = absolute code-unit index
    V16_OP_POP_JUMP_IF_NONE,     // target = absolute code-unit index
    V16_OP_POP_JUMP_IF_NOT_NONE, // target = absolute code-unit index
    V16_OP_JUMP,                 // target = absolute code-unit index, aux = is_backward (0/1)
    V16_OP_GET_ITER,
    V16_OP_FOR_ITER,             // target = absolute code-unit index of exhaustion block
    V16_OP_END_FOR,
    V16_OP_POP_ITER,
    V16_OP_POP_TOP,
    V16_OP_PUSH_NULL,
    V16_OP_COPY,                 // arg = 1-based depth from TOS
    V16_OP_SWAP,                 // arg = 1-based depth from TOS
    V16_OP_CALL,                 // arg = positional arg count
    V16_OP_BUILD_TUPLE,          // arg = item count
    V16_OP_RETURN_VALUE,
    V16_OP_UNSUPPORTED,          // arg = deopted base opcode
} V16CanonicalOp;

typedef struct V16DecodedInstr {
    uint32_t  op;        // V16CanonicalOp
    uint32_t  offset;    // start code-unit index (including EXTENDED_ARG prefix)
    uint32_t  next_ip;   // code-unit index immediately after this instruction + caches
    uint32_t  arg;
    uint32_t  aux;
    uint32_t  target;    // absolute unit offset for jumps / FOR_ITER
    PyObject *obj_const; // borrowed object for V16_OP_LOAD_OBJECT, else NULL
} V16DecodedInstr;

typedef struct V16CodeMeta {
    int32_t         argcount;
    int32_t         kwonlyargcount;
    int32_t         nlocals;
    int32_t         flags;
    size_t          code_len;
    const uint16_t *units;
    PyObject       *consts; // borrowed tuple
    PyObject       *names;  // borrowed tuple
} V16CodeMeta;

typedef struct V16FnInfo {
    PyObject *code;     // owned strong ref (Py_XNewRef), or NULL
    PyObject *globals;  // owned strong ref (Py_XNewRef), or NULL
    PyObject *builtins; // owned strong ref (Py_XNewRef), or NULL
    int32_t   is_plain;
} V16FnInfo;

// One-time lock-free initializer called at module init (outside any lock).
int v16_init_island_state(void);

// Export {offsetof, sizeof} for V16AbiLayout, V16CodeMeta, V16DecodedInstr, and V16FnInfo.
size_t v16_abi_field_layouts(V16FieldLayout *out, size_t cap);

// Fill metadata and raw code-unit stream pointer for a PyCodeObject. Returns 1 on hit, 0 on miss.
int v16_code_meta(PyObject *code, V16CodeMeta *out);

// Decode next canonical instruction from [units, units+len), merging EXTENDED_ARG and skipping caches.
// Returns 1 when an instruction was decoded, 0 at end of stream, -1 on malformed stream.
int v16_decode_instr(const uint16_t *units, size_t len, size_t *ip, V16DecodedInstr *out);

// Return the executing thread's &PyThreadState->eval_breaker, valid for the active vectorcall.
const uintptr_t *v16_current_eval_breaker_addr(void);

// Return interpreter clean instrumentation_version baseline address, or NULL when observed/dirty.
const uintptr_t *v16_clean_eval_breaker_addr(void);

// Atomic acquire read of an eval_breaker / instrumentation_version word (0 if ptr is NULL).
uint64_t v16_read_atomic_uintptr(const uintptr_t *ptr);

// Dispatch pending signals, GC, GIL drop, and async exceptions on the current thread.
int v16_handle_pending_eval(void);

// Return 1 if tracing, profiling, or sys.monitoring events are active on the current interpreter.
int v16_has_active_observation(void);

// Populate real sizeof/offsetof layout metrics and capability flags from CPython internals.
void v16_get_abi_layout(V16AbiLayout *out);

// Exact non-bool compact-int unbox into *out; returns 1 on hit, 0 on miss.
int v16_unbox_i64_exact(PyObject *obj, int64_t *out);

// Exact float unbox into *out; returns 1 on hit, 0 on miss.
int v16_unbox_f64_exact(PyObject *obj, double *out);

// Function object accessors isolating struct layout and 3.15t atomic vectorcall stores.
vectorcallfunc v16_fn_get_vectorcall(PyObject *fn);
vectorcallfunc v16_fn_stock_vectorcall(void);
void v16_fn_set_vectorcall(PyObject *fn, vectorcallfunc vc);
int v16_fn_snapshot(PyObject *fn, V16FnInfo *out);
int v16_fn_is_plain(PyObject *fn);

// Normalized watcher events isolating enum discriminants from Rust.
#define V16_FUNC_EV_CREATE       0u
#define V16_FUNC_EV_DESTROY      1u
#define V16_FUNC_EV_INVALIDATE   2u
#define V16_FUNC_EV_OTHER        3u
#define V16_DICT_EV_MUTATED      0u
#define V16_DICT_EV_DEALLOCATED  1u

#define V16_KEY_WILDCARD        0u
#define V16_KEY_ASCII           1u
#define V16_KEY_NON_ASCII_EXACT 2u

typedef void (*V16FuncEventCb)(uint32_t event, PyObject *func);
typedef void (*V16DictEventCb)(uint32_t event, PyObject *dict, PyObject *key);

// Atomically register process-wide dict and function watchers (cleans up on partial failure).
int v16_register_watchers(V16FuncEventCb fcb, V16DictEventCb dcb, int *func_id, int *dict_id);
int v16_watch_dict(int watcher_id, PyObject *dict);
uint32_t v16_dict_key_ascii(PyObject *key, const uint8_t **ptr, size_t *len);

// Exact builtin type identity checks without string matching.
int v16_is_builtin_range(PyObject *obj);
int v16_is_builtin_int(PyObject *obj);
int v16_is_builtin_float(PyObject *obj);

// Owned strong-ref lookup via PyDict_GetItemRef (returns new ref or NULL; never leaves PyErr set).
PyObject *v16_dict_get_item_ref(PyObject *dict, PyObject *key);

// Snapshot dict values under Py_BEGIN_CRITICAL_SECTION(dict) into a new owned PyList.
#define V16_SNAP_FUNCTIONS 0u
#define V16_SNAP_MODULES   1u
PyObject *v16_dict_snapshot_values(PyObject *dict, uint32_t filter_kind);

#ifdef __cplusplus
}
#endif

#endif // V16_PY_ISLAND_H
