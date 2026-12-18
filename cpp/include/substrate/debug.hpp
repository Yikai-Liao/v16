// SPDX-License-Identifier: MIT
#ifndef V16_SUBSTRATE_DEBUG_H
#define V16_SUBSTRATE_DEBUG_H

#include <stddef.h>
#include <stdint.h>
#include "substrate/abi.hpp"

#ifdef __cplusplus
extern "C" {
#endif

#define V16_NO_LINE (-1)

typedef struct v16_prim_loc {
    uint32_t bc_offset;
    int32_t  py_lineno;
} v16_prim_loc;
V16_STATIC_ASSERT(sizeof(v16_prim_loc) == 8, "v16_prim_loc must remain 8 bytes");

typedef struct v16_pc_loc {
    uint32_t code_offset, prim_idx;
} v16_pc_loc;
V16_STATIC_ASSERT(sizeof(v16_pc_loc) == 8, "v16_pc_loc must remain 8 bytes");

typedef struct v16_sym_record {
    uint64_t            start_pc, end_pc, load_mono_ns, unload_mono_ns;
    const char *        qualname, *filename;
    const v16_pc_loc*   pc_locs;
    const v16_prim_loc* prim_locs;
    uint32_t            pc_loc_count, prim_loc_count, epilogue_offset;
    uint16_t            prologue_bytes, epilogue_bytes;
} v16_sym_record;

typedef enum v16_reject_reason {
    V16_REJECT_NONE                  = 0,
    V16_REJECT_WARMUP_PENDING        = 1,
    V16_REJECT_GENERATOR_OR_CORO     = 2,
    V16_REJECT_VARARGS_OR_KW         = 3,
    V16_REJECT_FRAME_INTROSPECTION   = 4,
    V16_REJECT_NON_INDEXABLE_ITER    = 5,
    V16_REJECT_UNINLINED_LOOP_CALL   = 6,
    V16_REJECT_STREAM_LIMIT_EXCEEDED = 7,
    V16_REJECT_LOCALS_OR_BC_TOO_BIG  = 8,
    V16_REJECT_UNSUPPORTED_OPCODE    = 9,
    V16_REJECT_EPOCH_THRASH_DEMOTED  = 10
} v16_reject_reason;

typedef enum v16_strip_mode {
    V16_STRIP_MODE_NONE           = 0,
    V16_STRIP_MODE_FULL_SIMD      = 1,
    V16_STRIP_MODE_INPLACE_SIMD   = 2,
    V16_STRIP_MODE_HAZARD_SCALAR  = 3,
    V16_STRIP_MODE_STRIDED_GATHER = 4
} v16_strip_mode;

typedef struct v16_compile_metrics {
    uint32_t compile_ns, frame_bytes;
    uint16_t prim_nodes_initial, prim_nodes_final, rc_ops_elided, rc_ops_survived;
    uint16_t virt_allocs_elided, virt_commits_emitted, guards_hoisted_licm, guards_in_loop;
    uint16_t hot_code_bytes, cold_code_bytes, pc_loc_count, spilled_vregs, cutpoint_count;
    uint8_t  strip_mode, recompile_epoch;
} v16_compile_metrics;
V16_STATIC_ASSERT(offsetof(v16_compile_metrics, frame_bytes) == 4, "frame_bytes at byte 4");
V16_STATIC_ASSERT(offsetof(v16_compile_metrics, spilled_vregs) == 30, "spilled_vregs at byte 30");
V16_STATIC_ASSERT(offsetof(v16_compile_metrics, cutpoint_count) == 32, "cutpoint_count at byte 32");
V16_STATIC_ASSERT(sizeof(v16_compile_metrics) == 36, "v16_compile_metrics must be 36 bytes");

typedef enum v16_step_verdict { V16_STEP_CONTINUE = 0, V16_STEP_ABORT = 1 } v16_step_verdict;
typedef enum v16_step_granularity {
    V16_STEP_LINE_CHANGE = 0,
    V16_STEP_EVERY_PRIM  = 1
} v16_step_granularity;

typedef struct v16_step_observer {
    void*   ctx;
    uint8_t granularity, pad_u8[7];
    v16_step_verdict (*on_step)(void*, uint32_t, uint8_t, v16_prim_loc, const v16_step_cursor*);
} v16_step_observer;

size_t v16_copy_sym_records(v16_sym_record* out_buf, size_t max_count);

#ifdef __cplusplus
}   // extern "C"

namespace v16::prim {
using prim_loc         = ::v16_prim_loc;
using pc_loc           = ::v16_pc_loc;
using reject_reason    = ::v16_reject_reason;
using strip_mode       = ::v16_strip_mode;
using compile_metrics  = ::v16_compile_metrics;
using step_verdict     = ::v16_step_verdict;
using step_granularity = ::v16_step_granularity;
using step_observer    = ::v16_step_observer;
}   // namespace v16::prim

namespace v16::substrate {
using sym_record = ::v16_sym_record;
inline size_t copy_sym_records(sym_record* out_buf, size_t max_count) noexcept {
    return ::v16_copy_sym_records(out_buf, max_count);
}
}   // namespace v16::substrate
#endif
#endif   // V16_SUBSTRATE_DEBUG_H
