// SPDX-License-Identifier: MIT
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "substrate/abi.hpp"
#include "substrate/debug.hpp"

int main(void) {
    if (V16_ABI_VERSION != UINT32_C(1902)) return 1;
    if (V16_NO_LINE != -1) return 2;
    if (sizeof(v16_val_slot) != 64u) return 3;
    if (sizeof(v16_stream_view) != 40u) return 4;
    if (sizeof(v16_step_cursor) != 1280u) return 5;
    if (_Alignof(v16_step_cursor) != 64u) return 6;
    if (offsetof(v16_step_cursor, ext_locals) != 64u) return 7;
    if (offsetof(v16_step_cursor, slots) != 240u) return 8;
    if (sizeof(v16_cutpoint_desc) != 40u) return 9;
    if (sizeof(v16_exc_range) != 16u) return 10;
    if (sizeof(v16_sig_key) != 8u) return 11;
    if (sizeof(v16_prim_loc) != 8u) return 12;
    if (sizeof(v16_pc_loc) != 8u) return 13;
    if (sizeof(v16_compile_metrics) != 36u) return 14;
    if (offsetof(v16_compile_metrics, frame_bytes) != 4u) return 16;
    if (offsetof(v16_compile_metrics, spilled_vregs) != 30u) return 17;
    if (offsetof(v16_compile_metrics, cutpoint_count) != 32u) return 18;
    if (V16_STATUS_BOXED != 4u) return 19;

    v16_sym_record rec;
    const size_t total = v16_copy_sym_records(&rec, 0u);
    if (total != 0u) return 15;

    puts("  [OK] C11 -pedantic-errors ABI & debug layout probe passed!");
    return 0;
}
