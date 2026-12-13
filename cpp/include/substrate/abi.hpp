// SPDX-License-Identifier: MIT
#ifndef V16_SUBSTRATE_ABI_H
#define V16_SUBSTRATE_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#  define V16_ALIGNAS(N)          alignas(N)
#  define V16_ALIGNOF(T)          alignof(T)
#  define V16_STATIC_ASSERT(C, M) static_assert(C, M)
extern "C" {
#else
#  define V16_ALIGNAS(N)          _Alignas(N)
#  define V16_ALIGNOF(T)          _Alignof(T)
#  define V16_STATIC_ASSERT(C, M) _Static_assert(C, M)
#endif

#if defined(__clang__) && (defined(__aarch64__) || defined(__x86_64__))
#  define V16_PRESERVE_MOST __attribute__((preserve_most))
#else
#  define V16_PRESERVE_MOST
#endif

#define V16_ABI_VERSION UINT32_C(1902)
#define V16_REP_COUNT   16U
#define V16_MAX_STREAMS 4U
#define V16_HOT_SLOTS   16U
#define V16_MAX_LOCALS  1024U

enum {
    V16_STATUS_OK        = 0u,
    V16_STATUS_EXC       = 1u,
    V16_STATUS_DETACHED  = 2u,
    V16_STATUS_SUSPENDED = 3u,
    V16_STATUS_BOXED     = 4u
};

enum {
    V16_EXIT_NONE      = 0u,
    V16_EXIT_DEOPT     = 1u,
    V16_EXIT_SAFEPOINT = 2u,
    V16_EXIT_SUSPENDED = 3u
};

enum {
    V16_FAULT_NONE       = 0u,
    V16_FAULT_CALLEE_EXC = 1u
};

enum {
    V16_CURSOR_THROW_PENDING = 1u << 0
};

enum {
    V16_SYNC_NONE        = 0u,
    V16_SYNC_FULL_CURSOR = 1u
};

typedef union v16_val_slot {
    int64_t  i64;
    uint64_t u64;
    double   f64;
    uint64_t obj_ref;
    uint64_t exact_limbs[8];
} v16_val_slot;
V16_STATIC_ASSERT(sizeof(v16_val_slot) == 64, "v16_val_slot must be 64 bytes");

enum {
    V16_STREAM_CONTIGUOUS             = 1u << 0,
    V16_STREAM_READONLY               = 1u << 1,
    V16_STREAM_EXACT_INPLACE_ALIAS    = 1u << 2,
    V16_STREAM_STRIDED_GATHER_SAFE    = 1u << 3,
    V16_STREAM_SHIFTED_HAZARD_OVERLAP = 1u << 4
};

typedef struct v16_stream_view {
    const uint8_t *ro_base;
    uint8_t       *rw_base;
    ptrdiff_t      stride;
    size_t         elem_count;
    uint8_t        elem_kind;
    uint8_t        elem_size;
    uint8_t        stream_flags;
    uint8_t        reserved_u8;
    uint32_t       reserved_u32;
} v16_stream_view;
V16_STATIC_ASSERT(sizeof(v16_stream_view) == 40, "v16_stream_view must remain 40 bytes");

typedef struct v16_step_cursor {
    V16_ALIGNAS(64) uint32_t prim_pc;
    uint16_t         exit_kind;
    uint16_t         fault_kind;
    size_t           committed_idx;
    size_t           total_count;
    size_t           strip_quantum;
    uint64_t         wide_slot_mask;
    uint32_t         assigned_mask_lo;
    uint32_t         ext_locals_count;
    uint8_t          cursor_flags;
    uint8_t          stream_count;
    uint16_t         active_cutpoint_id;
    uint16_t         active_cs_mask;
    uint16_t         active_span_mask;
    double           fault_f64;
    v16_val_slot    *ext_locals;
    uint8_t         *ext_assigned;
    v16_stream_view  streams[V16_MAX_STREAMS];
    v16_val_slot     slots[V16_HOT_SLOTS];
    void            *host_res_base;
    uint64_t         virt_materialized_mask;
} v16_step_cursor;
V16_STATIC_ASSERT(V16_ALIGNOF(v16_step_cursor) == 64, "v16_step_cursor must have 64B alignment");
V16_STATIC_ASSERT(offsetof(v16_step_cursor, ext_locals) == 64,
                  "ext_locals must stay at offset 64");
V16_STATIC_ASSERT(offsetof(v16_step_cursor, slots) == 240, "slots must stay at offset 240");
V16_STATIC_ASSERT(sizeof(v16_step_cursor) == 1280,
                  "v16_step_cursor must have deterministic 1280B size");

typedef struct v16_virt_obj_plan {
    uint16_t virt_obj_id;
    uint16_t ctor_desc_id;
    uint16_t field_start;
    uint16_t field_count;
} v16_virt_obj_plan;
V16_STATIC_ASSERT(sizeof(v16_virt_obj_plan) == 8, "v16_virt_obj_plan must remain 8 bytes");

typedef struct v16_cutpoint_desc {
    uint32_t cutpoint_id;
    uint32_t resume_prim_pc;
    uint32_t resume_ev_idx;
    uint32_t bc_offset;
    uint32_t active_cs_mask;
    uint32_t active_span_mask;
    uint32_t slot_map_offset;
    uint16_t virt_obj_count;
    uint16_t slot_count;
    const v16_virt_obj_plan *virt_plans;
} v16_cutpoint_desc;
V16_STATIC_ASSERT(sizeof(v16_cutpoint_desc) == 40, "v16_cutpoint_desc must remain 40 bytes");

typedef struct v16_exc_range {
    uint32_t start_bc_offset;
    uint32_t end_bc_offset;
    uint32_t handler_bb_id;
    uint16_t stack_depth;
    uint8_t  push_lasti;
    uint8_t  reserved;
} v16_exc_range;
V16_STATIC_ASSERT(sizeof(v16_exc_range) == 16, "v16_exc_range must remain 16 bytes");

typedef struct v16_sig_key {
    uint8_t  arity;
    uint8_t  call_flags;
    uint16_t overflow_hash;
    uint32_t first8_reps;
} v16_sig_key;
V16_STATIC_ASSERT(sizeof(v16_sig_key) == 8, "v16_sig_key must remain 8 bytes");

typedef enum v16_binding_kind {
    V16_BIND_DISABLED      = 0,
    V16_BIND_INLINE_OFFSET = 1,
    V16_BIND_HELPER_FN     = 2
} v16_binding_kind;

typedef struct v16_field_desc {
    int32_t  byte_offset;
    uint8_t  byte_width;
    uint8_t  alias_domain;
    uint8_t  mutability;
    uint8_t  mem_order;
} v16_field_desc;
V16_STATIC_ASSERT(sizeof(v16_field_desc) == 8, "v16_field_desc must remain 8 bytes");

typedef struct v16_int_layout_desc {
    int16_t  lv_tag_offset;
    int16_t  ob_digit0_offset;
    uint8_t  non_size_bits;
    uint8_t  sign_mask;
    uint8_t  digit_shift;
    uint8_t  enabled;
} v16_int_layout_desc;
V16_STATIC_ASSERT(sizeof(v16_int_layout_desc) == 8, "v16_int_layout_desc must remain 8 bytes");

typedef void     (*v16_pmost_unary_fn)(uint64_t obj_ref) V16_PRESERVE_MOST;
typedef uint32_t (*v16_pmost_decref_fn)(uint64_t obj_ref) V16_PRESERVE_MOST;
typedef void     (*v16_cabi_unary_fn)(uint64_t obj_ref);

typedef struct v16_rc_contract {
    uint8_t             is_free_threaded;
    uint8_t             inline_binding;
    int16_t             refcnt_offset;
    uint8_t             refcnt_width;
    uint8_t             pad_u8[3];
    uint32_t            immortal_bit_check;
    v16_pmost_unary_fn  incref_pmost;
    v16_pmost_decref_fn decref_pmost;
    v16_cabi_unary_fn   incref_cabi;
    v16_cabi_unary_fn   decref_cabi;
} v16_rc_contract;

#ifdef __cplusplus
} // extern "C"

namespace v16::prim {
using val_slot        = ::v16_val_slot;
using stream_view     = ::v16_stream_view;
using step_cursor     = ::v16_step_cursor;
using virt_obj_plan   = ::v16_virt_obj_plan;
using cutpoint_desc   = ::v16_cutpoint_desc;
using exc_range       = ::v16_exc_range;
using sig_key         = ::v16_sig_key;
using binding_kind    = ::v16_binding_kind;
using field_desc      = ::v16_field_desc;
using int_layout_desc = ::v16_int_layout_desc;
using pmost_unary_fn  = ::v16_pmost_unary_fn;
using pmost_decref_fn = ::v16_pmost_decref_fn;
using cabi_unary_fn   = ::v16_cabi_unary_fn;
using rc_contract     = ::v16_rc_contract;
} // namespace v16::prim
#endif
#endif // V16_SUBSTRATE_ABI_H
