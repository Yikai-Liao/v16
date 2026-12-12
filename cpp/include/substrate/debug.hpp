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
    uint32_t code_offset;
    uint32_t prim_idx;
} v16_pc_loc;
V16_STATIC_ASSERT(sizeof(v16_pc_loc) == 8, "v16_pc_loc must remain 8 bytes");

typedef struct v16_sym_record {
    uint64_t            start_pc;
    uint64_t            end_pc;
    uint64_t            load_mono_ns;
    uint64_t            unload_mono_ns;
    const char         *qualname;
    const char         *filename;
    const v16_pc_loc   *pc_locs;
    const v16_prim_loc *prim_locs;
    uint32_t            pc_loc_count;
    uint32_t            prim_loc_count;
    uint32_t            epilogue_offset;
    uint16_t            prologue_bytes;
    uint16_t            epilogue_bytes;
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
    V16_STRIP_MODE_NONE          = 0,
    V16_STRIP_MODE_FULL_SIMD     = 1,
    V16_STRIP_MODE_INPLACE_SIMD  = 2,
    V16_STRIP_MODE_HAZARD_SCALAR = 3,
    V16_STRIP_MODE_STRIDED_GATHER = 4
} v16_strip_mode;

typedef struct v16_compile_metrics {
    uint32_t compile_ns;
    uint32_t frame_bytes;
    uint16_t prim_nodes_initial;
    uint16_t prim_nodes_final;
    uint16_t rc_ops_elided;
    uint16_t rc_ops_survived;
    uint16_t virt_allocs_elided;
    uint16_t virt_commits_emitted;
    uint16_t guards_hoisted_licm;
    uint16_t guards_in_loop;
    uint16_t hot_code_bytes;
    uint16_t cold_code_bytes;
    uint16_t pc_loc_count;
    uint16_t spilled_vregs;
    uint16_t cutpoint_count;
    uint8_t  strip_mode;
    uint8_t  recompile_epoch;
} v16_compile_metrics;
V16_STATIC_ASSERT(offsetof(v16_compile_metrics, frame_bytes) == 4,
                  "frame_bytes must sit at byte 4");
V16_STATIC_ASSERT(offsetof(v16_compile_metrics, spilled_vregs) == 30,
                  "spilled_vregs must sit at byte 30");
V16_STATIC_ASSERT(offsetof(v16_compile_metrics, cutpoint_count) == 32,
                  "cutpoint_count must sit at byte 32");
V16_STATIC_ASSERT(sizeof(v16_compile_metrics) == 36, "v16_compile_metrics must be 36 bytes");

typedef enum v16_step_verdict {
    V16_STEP_CONTINUE = 0,
    V16_STEP_ABORT    = 1
} v16_step_verdict;

typedef enum v16_step_granularity {
    V16_STEP_LINE_CHANGE = 0,
    V16_STEP_EVERY_PRIM  = 1
} v16_step_granularity;

typedef struct v16_step_observer {
    void              *ctx;
    uint8_t            granularity;
    uint8_t            pad_u8[7];
    v16_step_verdict (*on_step)(void *ctx,
                                uint32_t prim_pc,
                                uint8_t prim_op,
                                v16_prim_loc loc,
                                const v16_step_cursor *cursor);
} v16_step_observer;

size_t v16_copy_sym_records(v16_sym_record *out_buf, size_t max_count);

#ifdef __cplusplus
} // extern "C"

namespace v16::prim {
using prim_loc         = ::v16_prim_loc;
using pc_loc           = ::v16_pc_loc;
using reject_reason    = ::v16_reject_reason;
using strip_mode       = ::v16_strip_mode;
using compile_metrics  = ::v16_compile_metrics;
using step_verdict     = ::v16_step_verdict;
using step_granularity = ::v16_step_granularity;
using step_observer    = ::v16_step_observer;
} // namespace v16::prim

namespace v16::substrate {
using sym_record = ::v16_sym_record;

inline size_t copy_sym_records(sym_record *out_buf, size_t max_count) noexcept {
    return ::v16_copy_sym_records(out_buf, max_count);
}
} // namespace v16::substrate
#endif
#endif // V16_SUBSTRATE_DEBUG_H
