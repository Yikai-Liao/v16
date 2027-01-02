// SPDX-License-Identifier: MIT
#ifndef V16_PY_ISLAND_H
#define V16_PY_ISLAND_H

// Pure C11 cross-version boundary: CPython 3.15 / 3.15t implemented; 3.12-3.14 extension contract.
// Exactly one minor-version file (e.g. py315.c) is compiled with -DPy_BUILD_CORE=1.

#include <Python.h>

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define V16_CAP_FREE_THREADED     (UINT64_C(1) << 0)
#define V16_CAP_PEP669_MONITORING (UINT64_C(1) << 1)
#define V16_CAP_TYPE_WATCHER      (UINT64_C(1) << 2)
#define V16_CAP_EVAL_BREAKER_POLL (UINT64_C(1) << 3)

typedef struct V16AbiLayout {
    uint32_t py_major, py_minor;
    size_t   struct_size;
    uint64_t caps;
    uint32_t iter_stack_slots, is_free_threaded;
    size_t   pyobject_size, ob_type_off, ob_tid_off, ob_ref_local_off, ob_ref_shared_off;
    size_t   pyfloat_fval_off, codeunit_size, pycode_size;
    size_t   pydictv_valid_off, pydictv_values_off, eval_breaker_off;
} V16AbiLayout;

typedef enum V16BinOp {
    V16_BIN_ADD = 0, V16_BIN_SUB, V16_BIN_MUL, V16_BIN_TRUE_DIV, V16_BIN_FLOOR_DIV,
    V16_BIN_MOD, V16_BIN_BIT_AND, V16_BIN_BIT_OR, V16_BIN_BIT_XOR, V16_BIN_LSHIFT, V16_BIN_RSHIFT,
} V16BinOp;

typedef enum V16CmpOp {
    V16_CMP_LT = 0, V16_CMP_LE, V16_CMP_EQ, V16_CMP_NE, V16_CMP_GT, V16_CMP_GE,
} V16CmpOp;

typedef enum V16CanonicalOp {
    V16_OP_NOP = 0, V16_OP_LOAD_FAST, V16_OP_LOAD_FAST_PAIR, V16_OP_STORE_FAST,
    V16_OP_STORE_FAST_PAIR, V16_OP_STORE_LOAD_FAST, V16_OP_LOAD_CONST, V16_OP_LOAD_SMALL_INT,
    V16_OP_LOAD_OBJECT, V16_OP_LOAD_GLOBAL, V16_OP_LOAD_ATTR, V16_OP_STORE_ATTR, V16_OP_BINARY_OP,
    V16_OP_UNARY_NEG, V16_OP_UNARY_INVERT, V16_OP_UNARY_NOT, V16_OP_COMPARE_OP, V16_OP_TO_BOOL,
    V16_OP_POP_JUMP_IF, V16_OP_POP_JUMP_NONE, V16_OP_JUMP, V16_OP_GET_ITER, V16_OP_FOR_ITER,
    V16_OP_POP_ITER, V16_OP_POP_TOP, V16_OP_PUSH_NULL, V16_OP_COPY, V16_OP_SWAP, V16_OP_CALL,
    V16_OP_BUILD_TUPLE, V16_OP_RETURN_VALUE, V16_OP_UNSUPPORTED,
} V16CanonicalOp;

typedef struct V16DecodedInstr {
    uint32_t  op, offset, arg, aux, target;
    PyObject *obj_const;
} V16DecodedInstr;

typedef struct V16CodeMeta {
    int32_t         argcount, kwonlyargcount, nlocals, flags;
    size_t          code_len;
    const uint16_t *units;
    PyObject       *consts, *names;
} V16CodeMeta;

typedef enum V16DeoptTag {
    V16_DEOPT_NULL = 0u,
    V16_DEOPT_I64 = 1u,
    V16_DEOPT_F64 = 2u,
    V16_DEOPT_BOOL = 3u,
    V16_DEOPT_BORROWED_OBJ = 4u,
    V16_DEOPT_RANGE_ITER = 5u
} V16DeoptTag;
typedef struct V16DeoptSlot {
    uint8_t tag;
    uint64_t a, b, c;
} V16DeoptSlot;
PyObject *v16_resume_frame(
    PyObject *func, PyObject *code_obj, uint32_t pc_codeunits,
    const V16DeoptSlot *locals, uint32_t n_locals,
    const V16DeoptSlot *stack, uint32_t n_stack
);

typedef struct V16FnInfo {
    PyObject *code, *globals, *builtins;
    int32_t   is_plain;
    uint8_t   has_exception_table;
} V16FnInfo;


typedef struct V16JitRuntime {
    const uintptr_t *eval_breaker_ptr;
    uintptr_t        clean_eval_breaker;
    const void      *libm_table;
} V16JitRuntime;

#define V16_SCALAR_OTHER 0u
#define V16_SCALAR_I64   1u
#define V16_SCALAR_F64   2u
#define V16_SCALAR_BOOL  3u
#define V16_SCALAR_NONE  4u

#define V16_BUILTIN_NONE  0u
#define V16_BUILTIN_RANGE 1u
#define V16_BUILTIN_INT   2u
#define V16_BUILTIN_FLOAT 3u
#define V16_BUILTIN_ABS   4u

#define V16_ENTER_OK        0u
#define V16_ENTER_OBSERVED  1u
#define V16_ENTER_BAD_ARGS  2u
#define V16_ENTER_NOT_PLAIN 3u

#define V16_FUNC_EV_CREATE      0u
#define V16_FUNC_EV_DESTROY     1u
#define V16_FUNC_EV_INVALIDATE  2u
#define V16_FUNC_EV_OTHER       3u
#define V16_DICT_EV_MUTATED     0u
#define V16_DICT_EV_DEALLOCATED 1u
#define V16_KEY_WILDCARD        0u
#define V16_KEY_ASCII           1u
#define V16_KEY_NON_ASCII_EXACT 2u

#define V16_SLOT_KIND_INVALID     0u
#define V16_SLOT_KIND_OBJECT_EX   1u
#define V16_SLOT_KIND_OBJECT      2u
#define V16_SLOT_KIND_INLINE_DICT 3u
#define V16_SLOT_KIND_METHOD      4u
#define V16_SLOT_KIND_PROPERTY    5u

#define V16_SLOT_FLAG_READONLY    1u

typedef struct V16SlotDescrInfo {
    uint32_t kind;
    uint32_t tp_version;
    size_t   offset;
    uint32_t flags;
} V16SlotDescrInfo;

typedef void (*V16FuncEventCb)(uint32_t event, PyObject *func);
typedef void (*V16DictEventCb)(uint32_t event, PyObject *dict, PyObject *key);
typedef void (*V16TypeEventCb)(PyObject *type);
typedef int32_t (*V16JitEntry)(const uint64_t *args, const void *rt, uint64_t *out);
typedef PyObject *(*V16SlowVc)(
    PyObject *func, PyObject *const *args, size_t nargsf, PyObject *kwnames, int32_t hot_status
);

uint64_t v16_abi_layout_hash(void);
void v16_get_abi_layout(V16AbiLayout *out);
int v16_is_main_interpreter(void);
int v16_code_meta(PyObject *code, V16CodeMeta *out);
int v16_decode_instr(const uint16_t *units, size_t len, size_t *ip, V16DecodedInstr *out);
vectorcallfunc v16_hot_init(V16SlowVc slow_vc, const void *libm_table);
void v16_hot_bump(void);
void v16_hot_put(
    uintptr_t key, uint64_t sig, uint8_t arity, V16JitEntry entry, void *counters,
    uint16_t ret_tags, uint8_t ret_arity, uint8_t has_safepoint
);
uint32_t v16_enter_fast(
    PyObject *func, PyObject *const *args, size_t nargs, uint64_t raw[8], uint16_t *sig_bits
);
uint32_t v16_enter_wide(
    PyObject *func, PyObject *const *args, size_t nargs, uint64_t *raw_out, uint8_t *tags_out
);
int v16_eval_breaker_snapshot(const uintptr_t **eb_ptr, uint64_t *clean_val);
uint32_t v16_unbox_scalar(PyObject *obj, uint64_t *bits);
const char *v16_module_method(PyObject *obj, PyObject *owner, const char *module);
uint32_t v16_classify_builtin(PyObject *obj);
vectorcallfunc v16_fn_get_vectorcall(PyObject *fn);
vectorcallfunc v16_fn_stock_vectorcall(void);
void v16_fn_set_vectorcall(PyObject *fn, vectorcallfunc vc);
int v16_fn_snapshot(PyObject *fn, V16FnInfo *out);
int v16_register_watchers(
    V16FuncEventCb fcb, V16DictEventCb dcb, V16TypeEventCb tcb,
    int *func_id, int *dict_id, int *type_id
);
int v16_watch_dict(int watcher_id, PyObject *dict);
int v16_watch_type(int watcher_id, PyObject *type);
int v16_slotted_type_check(PyObject *tp_obj, uint32_t *tp_version_out, PyObject **init_out);
int v16_slot_descr_info(
    PyObject *tp_obj, PyObject *name, int is_store, V16SlotDescrInfo *out, PyObject **fn_out
);
uint32_t v16_dict_key_ascii(PyObject *key, const uint8_t **ptr, size_t *len);
int v16_dict_lookup(PyObject *dict, PyObject *key, PyObject **out);
PyObject *v16_collect_live_functions(PyObject *caller_globals);

#ifdef __cplusplus
}
#endif

#endif // V16_PY_ISLAND_H
