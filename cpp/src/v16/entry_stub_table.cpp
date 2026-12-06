// SPDX-License-Identifier: MIT
#define PY_SSIZE_T_CLEAN

#include "entry_stub_table.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <sys/mman.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <libkern/OSCacheControl.h>
#include <pthread.h>
#elif defined(__linux__)
#include <sys/syscall.h>
#ifndef MFD_CLOEXEC
#define MFD_CLOEXEC 0x0001U
#endif
#endif

#include "v16/flat_ssa.hpp"
#include "v16/runtime_stats.hpp"

namespace v16 {

namespace {

inline constexpr uint32_t ARM64_BRK0 = 0xD4200000u;
inline constexpr uint8_t X64_INT3 = 0xCCu;
inline constexpr uint32_t ARM64_RET = 0xD65F03C0u;
inline constexpr uint32_t ARM64_MRS_TPIDRRO_EL0 = 0xD53BD060u;
inline constexpr uint32_t ARM64_MRS_TPIDR_EL0 = 0xD53BD040u;

#if defined(__APPLE__) && defined(__aarch64__)
struct StubJitWriteGuard {
    StubJitWriteGuard() noexcept { ::pthread_jit_write_protect_np(0); }
    ~StubJitWriteGuard() noexcept { ::pthread_jit_write_protect_np(1); }
    StubJitWriteGuard(const StubJitWriteGuard&) = delete;
    StubJitWriteGuard& operator=(const StubJitWriteGuard&) = delete;
};
#endif

bool validate_offsets_arm64(const EntryStubOffsets& o) noexcept {
    auto ok4 = [](int32_t v) noexcept { return v >= 0 && (v & 3) == 0 && v < 16384; };
    auto ok8 = [](int32_t v) noexcept { return v >= 0 && (v & 7) == 0 && v < 32768; };
    return ok4(o.expected_nargs_off) && ok8(o.fast_calls_gil_off) &&
           ok8(o.compiled_code_off) && ok8(o.compiled_globals_off) &&
           ok8(o.compiled_builtins_off) && ok8(o.self_native_fn_off) &&
           ok8(o.pyfunc_code_off) && ok8(o.pyfunc_globals_off) &&
           ok8(o.pyfunc_builtins_off) && ok8(o.shard_native_calls_off) &&
           ok8(o.shard_active_epoch_off) && o.shard_active_epoch_off < 4096 &&
           ok4(o.shard_ft_jit_depth_off);
}

bool emit_page_arm64(
    uint8_t* dst, const EntryStubPageHeader& hdr, const EntryStubOffsets& o) noexcept {
    if (!dst || !validate_offsets_arm64(o)) return false;

    // Fill entire page with `brk #0` (zero `nop`s anywhere in unreachable padding).
    for (size_t off = 0; off < STUB_PAGE_BYTES; off += 4u) {
        std::memcpy(dst + off, &ARM64_BRK0, 4u);
    }
    std::memcpy(dst, &hdr, sizeof(EntryStubPageHeader));

    size_t pos = sizeof(EntryStubPageHeader);
    auto emit32 = [&](uint32_t w) noexcept -> size_t {
        const size_t at = pos;
        std::memcpy(dst + pos, &w, 4u);
        pos += 4u;
        return at;
    };
    auto patch32 = [&](size_t at, uint32_t w) noexcept { std::memcpy(dst + at, &w, 4u); };

    auto stp64_pre = [](uint8_t rt, uint8_t rt2, uint8_t rn, int32_t imm_bytes) noexcept -> uint32_t {
        return 0xA9800000u | ((static_cast<uint32_t>(imm_bytes / 8) & 0x7Fu) << 15) |
               (static_cast<uint32_t>(rt2) << 10) | (static_cast<uint32_t>(rn) << 5) | rt;
    };
    auto stp64_off = [](uint8_t rt, uint8_t rt2, uint8_t rn, int32_t imm_bytes) noexcept -> uint32_t {
        return 0xA9000000u | ((static_cast<uint32_t>(imm_bytes / 8) & 0x7Fu) << 15) |
               (static_cast<uint32_t>(rt2) << 10) | (static_cast<uint32_t>(rn) << 5) | rt;
    };
    auto ldp64_off = [](uint8_t rt, uint8_t rt2, uint8_t rn, int32_t imm_bytes) noexcept -> uint32_t {
        return 0xA9400000u | ((static_cast<uint32_t>(imm_bytes / 8) & 0x7Fu) << 15) |
               (static_cast<uint32_t>(rt2) << 10) | (static_cast<uint32_t>(rn) << 5) | rt;
    };
    auto ldp64_post = [](uint8_t rt, uint8_t rt2, uint8_t rn, int32_t imm_bytes) noexcept -> uint32_t {
        return 0xA8C00000u | ((static_cast<uint32_t>(imm_bytes / 8) & 0x7Fu) << 15) |
               (static_cast<uint32_t>(rt2) << 10) | (static_cast<uint32_t>(rn) << 5) | rt;
    };
    auto ldr64_uoff = [](uint8_t rt, uint8_t rn, uint32_t imm_bytes) noexcept -> uint32_t {
        return 0xF9400000u | (((imm_bytes / 8u) & 0xFFFu) << 10) |
               (static_cast<uint32_t>(rn) << 5) | rt;
    };
    auto str64_uoff = [](uint8_t rt, uint8_t rn, uint32_t imm_bytes) noexcept -> uint32_t {
        return 0xF9000000u | (((imm_bytes / 8u) & 0xFFFu) << 10) |
               (static_cast<uint32_t>(rn) << 5) | rt;
    };
    auto ldr32_uoff = [](uint8_t rt, uint8_t rn, uint32_t imm_bytes) noexcept -> uint32_t {
        return 0xB9400000u | (((imm_bytes / 4u) & 0xFFFu) << 10) |
               (static_cast<uint32_t>(rn) << 5) | rt;
    };
    auto str32_uoff = [](uint8_t rt, uint8_t rn, uint32_t imm_bytes) noexcept -> uint32_t {
        return 0xB9000000u | (((imm_bytes / 4u) & 0xFFFu) << 10) |
               (static_cast<uint32_t>(rn) << 5) | rt;
    };
    auto ldrsw_uoff = [](uint8_t rt, uint8_t rn, uint32_t imm_bytes) noexcept -> uint32_t {
        return 0xB9800000u | (((imm_bytes / 4u) & 0xFFFu) << 10) |
               (static_cast<uint32_t>(rn) << 5) | rt;
    };
    auto ldrb_uoff = [](uint8_t rt, uint8_t rn, uint32_t imm_bytes) noexcept -> uint32_t {
        return 0x39400000u | ((imm_bytes & 0xFFFu) << 10) |
               (static_cast<uint32_t>(rn) << 5) | rt;
    };
    auto ldar64 = [](uint8_t rt, uint8_t rn) noexcept -> uint32_t {
        return 0xC8DFFC00u | (static_cast<uint32_t>(rn) << 5) | rt;
    };
    auto stlr64 = [](uint8_t rt, uint8_t rn) noexcept -> uint32_t {
        return 0xC89FFC00u | (static_cast<uint32_t>(rn) << 5) | rt;
    };
    auto mov_reg64 = [](uint8_t rd, uint8_t rm) noexcept -> uint32_t {
        return 0xAA0003E0u | (static_cast<uint32_t>(rm) << 16) | rd;
    };
    auto add_imm64 = [](uint8_t rd, uint8_t rn, uint32_t imm12) noexcept -> uint32_t {
        return 0x91000000u | ((imm12 & 0xFFFu) << 10) | (static_cast<uint32_t>(rn) << 5) | rd;
    };
    auto add_imm32 = [](uint8_t rd, uint8_t rn, uint32_t imm12) noexcept -> uint32_t {
        return 0x11000000u | ((imm12 & 0xFFFu) << 10) | (static_cast<uint32_t>(rn) << 5) | rd;
    };
    auto subs_imm32 = [](uint8_t rd, uint8_t rn, uint32_t imm12) noexcept -> uint32_t {
        return 0x71000000u | ((imm12 & 0xFFFu) << 10) | (static_cast<uint32_t>(rn) << 5) | rd;
    };
    auto add_lsl_64 = [](uint8_t rd, uint8_t rn, uint8_t rm, uint32_t shift) noexcept -> uint32_t {
        return 0x8B000000u | (static_cast<uint32_t>(rm) << 16) | ((shift & 0x3Fu) << 10) |
               (static_cast<uint32_t>(rn) << 5) | rd;
    };
    auto eor_lsr_64 = [](uint8_t rd, uint8_t rn, uint8_t rm, uint32_t shift) noexcept -> uint32_t {
        return 0xCA400000u | (static_cast<uint32_t>(rm) << 16) | ((shift & 0x3Fu) << 10) |
               (static_cast<uint32_t>(rn) << 5) | rd;
    };
    auto ubfx_64 = [](uint8_t rd, uint8_t rn, uint32_t lsb, uint32_t width) noexcept -> uint32_t {
        return 0xD3400000u | ((lsb & 0x3Fu) << 16) | (((lsb + width - 1u) & 0x3Fu) << 10) |
               (static_cast<uint32_t>(rn) << 5) | rd;
    };
    auto and_mask63_64 = [](uint8_t rd, uint8_t rn) noexcept -> uint32_t {
        return 0x9240F800u | (static_cast<uint32_t>(rn) << 5) | rd;
    };
    auto cmp_reg64 = [](uint8_t rn, uint8_t rm) noexcept -> uint32_t {
        return 0xEB00001Fu | (static_cast<uint32_t>(rm) << 16) | (static_cast<uint32_t>(rn) << 5);
    };
    auto movz_w = [](uint8_t rd, uint16_t imm16) noexcept -> uint32_t {
        return 0x52800000u | (static_cast<uint32_t>(imm16) << 5) | rd;
    };
    auto adr_to_zero = [](uint8_t rd, size_t pc_off) noexcept -> uint32_t {
        const int32_t delta = -static_cast<int32_t>(pc_off);
        const uint32_t u = static_cast<uint32_t>(delta);
        return 0x10000000u | ((u & 3u) << 29) | (((u >> 2) & 0x7FFFFu) << 5) | rd;
    };
    auto b_to = [](size_t from, size_t to) noexcept -> uint32_t {
        const int32_t dw =
            static_cast<int32_t>(static_cast<intptr_t>(to) - static_cast<intptr_t>(from)) / 4;
        return 0x14000000u | (static_cast<uint32_t>(dw) & 0x03FFFFFFu);
    };
    auto bl_to = [](size_t from, size_t to) noexcept -> uint32_t {
        const int32_t dw =
            static_cast<int32_t>(static_cast<intptr_t>(to) - static_cast<intptr_t>(from)) / 4;
        return 0x94000000u | (static_cast<uint32_t>(dw) & 0x03FFFFFFu);
    };
    auto cbz64_to = [](uint8_t rt, size_t from, size_t to) noexcept -> uint32_t {
        const int32_t dw =
            static_cast<int32_t>(static_cast<intptr_t>(to) - static_cast<intptr_t>(from)) / 4;
        return 0xB4000000u | ((static_cast<uint32_t>(dw) & 0x7FFFFu) << 5) | rt;
    };
    auto cbnz64_to = [](uint8_t rt, size_t from, size_t to) noexcept -> uint32_t {
        const int32_t dw =
            static_cast<int32_t>(static_cast<intptr_t>(to) - static_cast<intptr_t>(from)) / 4;
        return 0xB5000000u | ((static_cast<uint32_t>(dw) & 0x7FFFFu) << 5) | rt;
    };
    auto cbz32_to = [](uint8_t rt, size_t from, size_t to) noexcept -> uint32_t {
        const int32_t dw =
            static_cast<int32_t>(static_cast<intptr_t>(to) - static_cast<intptr_t>(from)) / 4;
        return 0x34000000u | ((static_cast<uint32_t>(dw) & 0x7FFFFu) << 5) | rt;
    };
    auto cbnz32_to = [](uint8_t rt, size_t from, size_t to) noexcept -> uint32_t {
        const int32_t dw =
            static_cast<int32_t>(static_cast<intptr_t>(to) - static_cast<intptr_t>(from)) / 4;
        return 0x35000000u | ((static_cast<uint32_t>(dw) & 0x7FFFFu) << 5) | rt;
    };
    auto bne_to = [](size_t from, size_t to) noexcept -> uint32_t {
        const int32_t dw =
            static_cast<int32_t>(static_cast<intptr_t>(to) - static_cast<intptr_t>(from)) / 4;
        return 0x54000001u | ((static_cast<uint32_t>(dw) & 0x7FFFFu) << 5);
    };
    auto blr_reg = [](uint8_t rn) noexcept -> uint32_t {
        return 0xD63F0000u | (static_cast<uint32_t>(rn) << 5);
    };

    // ------------------------------------------------------------------------
    // Shared routine 1: `stub_page_enter` (0-C-call leaf fast path!)
    // In:  x0=callable, x1=args, x2=nargsf, x3=kwnames, x4=slot_idx
    // Out: x9=self_native_fn (0 if slow done & x0=res), x21=u, x22=shard, x1=expected_nargs
    // ------------------------------------------------------------------------
    const size_t off_enter = pos;
    const bool has_fast_tid =
        (o.tid_mode == FAST_TID_MODE_ARM64_TPIDRRO || o.tid_mode == FAST_TID_MODE_ARM64_TPIDR);

    size_t fix_kwnames = 0, fix_tid_miss = 0, fix_ft_outer = 0;
    size_t fix_unpin_null = 0, fix_unpin_valid = 0, fix_unpin_nargs = 0;
    size_t fix_unpin_code = 0, fix_unpin_glob = 0, fix_unpin_buil = 0, fix_unpin_fn = 0;
    size_t fix_unpin_nested = 0;

    if (has_fast_tid) {
        fix_kwnames = emit32(0u); // cbnz x3, off_slow_enter
        emit32(adr_to_zero(10, pos));
        const uint32_t mrs_op =
            (o.tid_mode == FAST_TID_MODE_ARM64_TPIDRRO) ? ARM64_MRS_TPIDRRO_EL0 : ARM64_MRS_TPIDR_EL0;
        emit32(mrs_op | 11u);                                      // mrs x11, tpidr*_el0
        emit32(eor_lsr_64(12, 11, 11, 7u));                        // x12 = tid ^ (tid >> 7)
        emit32(ubfx_64(12, 12, 8u, 7u));                           // x12 = (x12 >> 8) & 127
        emit32(ldr64_uoff(13, 10, 32u));                           // x13 = fast_tls_table
        emit32(add_lsl_64(13, 13, 12, 4u));                        // x13 = &table[idx]
        emit32(ldr64_uoff(14, 13, 0u));                            // x14 = owner_tid
        emit32(cmp_reg64(14, 11));
        fix_tid_miss = emit32(0u);                                 // b.ne off_slow_enter
        emit32(ldr64_uoff(22, 13, 8u));                            // x22 = shard
        emit32(ldr64_uoff(15, 10, 0u));                            // x15 = slots_base
        emit32(add_lsl_64(15, 15, 4, 3u));                         // x15 = &slots_base[slot_idx]
        emit32(ldr32_uoff(12, 22, static_cast<uint32_t>(o.shard_ft_jit_depth_off)));
        const size_t fix_nested = emit32(0u);                      // cbnz w12, off_nested

        // Outermost call (`w12 == 0`): pin EBR epoch before loading active_unit!
        emit32(ldr64_uoff(13, 10, 40u));                           // x13 = &g_ebr_state
        emit32(ldrb_uoff(14, 13, 9u));                             // w14 = free_threaded
        fix_ft_outer = emit32(0u);                                 // cbnz w14, off_slow_enter
        emit32(ldar64(11, 13));                                    // x11 = epoch.load(acquire)
        emit32(add_imm64(14, 22, static_cast<uint32_t>(o.shard_active_epoch_off)));
        emit32(ldrb_uoff(9, 13, 8u));                              // w9 = membarrier
        const size_t fix_seqcst = emit32(0u);                      // cbz w9, off_outer_seqcst
        emit32(str64_uoff(11, 14, 0u));                            // active_epoch.store(ep, relaxed)
        emit32(ldar64(21, 15));                                    // x21 = active_unit.load(acquire)
        const size_t fix_mb_done = emit32(0u);                     // b off_check_unit

        const size_t off_outer_seqcst = pos;
        patch32(fix_seqcst, cbz32_to(9, fix_seqcst, off_outer_seqcst));
        emit32(stlr64(11, 14));                                    // active_epoch.store(ep, seq_cst)
        emit32(ldar64(21, 15));                                    // x21 = active_unit.load(seq_cst)
        const size_t fix_sc_done = emit32(0u);                     // b off_check_unit

        const size_t off_nested = pos;
        patch32(fix_nested, cbnz32_to(12, fix_nested, off_nested));
        emit32(ldar64(21, 15));                                    // x21 = active_unit.load(acquire)

        const size_t off_check_unit = pos;
        patch32(fix_mb_done, b_to(fix_mb_done, off_check_unit));
        patch32(fix_sc_done, b_to(fix_sc_done, off_check_unit));

        fix_unpin_null = emit32(0u);                               // cbz x21, off_unpin
        emit32(ldrb_uoff(13, 21, 0u));                             // valid_flag
        fix_unpin_valid = emit32(0u);                              // cbz w13, off_unpin
        emit32(and_mask63_64(13, 2));                              // x13 = nargs
        emit32(ldrsw_uoff(14, 21, static_cast<uint32_t>(o.expected_nargs_off)));
        emit32(cmp_reg64(13, 14));
        fix_unpin_nargs = emit32(0u);                              // b.ne off_unpin
        emit32(ldr64_uoff(13, 0, static_cast<uint32_t>(o.pyfunc_code_off)));
        emit32(ldr64_uoff(15, 21, static_cast<uint32_t>(o.compiled_code_off)));
        emit32(cmp_reg64(13, 15));
        fix_unpin_code = emit32(0u);                               // b.ne off_unpin
        emit32(ldr64_uoff(13, 0, static_cast<uint32_t>(o.pyfunc_globals_off)));
        emit32(ldr64_uoff(15, 21, static_cast<uint32_t>(o.compiled_globals_off)));
        emit32(cmp_reg64(13, 15));
        fix_unpin_glob = emit32(0u);                               // b.ne off_unpin
        emit32(ldr64_uoff(13, 0, static_cast<uint32_t>(o.pyfunc_builtins_off)));
        emit32(ldr64_uoff(15, 21, static_cast<uint32_t>(o.compiled_builtins_off)));
        emit32(cmp_reg64(13, 15));
        fix_unpin_buil = emit32(0u);                               // b.ne off_unpin
        emit32(ldr64_uoff(9, 21, static_cast<uint32_t>(o.self_native_fn_off)));
        fix_unpin_fn = emit32(0u);                                 // cbz x9, off_unpin

        // Fast-path hit! Commit depth++ and return leaf without touching stack.
        emit32(mov_reg64(1, 14));                                  // x1 = expected_nargs
        emit32(add_imm32(12, 12, 1u));
        emit32(str32_uoff(12, 22, static_cast<uint32_t>(o.shard_ft_jit_depth_off)));
        emit32(ARM64_RET);

        const size_t off_unpin = pos;
        patch32(fix_unpin_null, cbz64_to(21, fix_unpin_null, off_unpin));
        patch32(fix_unpin_valid, cbz32_to(13, fix_unpin_valid, off_unpin));
        patch32(fix_unpin_nargs, bne_to(fix_unpin_nargs, off_unpin));
        patch32(fix_unpin_code, bne_to(fix_unpin_code, off_unpin));
        patch32(fix_unpin_glob, bne_to(fix_unpin_glob, off_unpin));
        patch32(fix_unpin_buil, bne_to(fix_unpin_buil, off_unpin));
        patch32(fix_unpin_fn, cbz64_to(9, fix_unpin_fn, off_unpin));
        fix_unpin_nested = emit32(0u);                             // cbnz w12, off_slow_enter
        emit32(add_imm64(14, 22, static_cast<uint32_t>(o.shard_active_epoch_off)));
        emit32(stlr64(31, 14));                                    // stlr xzr, [active_epoch]
    }

    const size_t off_slow_enter = pos;
    if (has_fast_tid) {
        patch32(fix_kwnames, cbnz64_to(3, fix_kwnames, off_slow_enter));
        patch32(fix_tid_miss, bne_to(fix_tid_miss, off_slow_enter));
        patch32(fix_ft_outer, cbnz32_to(14, fix_ft_outer, off_slow_enter));
        patch32(fix_unpin_nested, cbnz32_to(12, fix_unpin_nested, off_slow_enter));
    }
    emit32(stp64_pre(29, 30, 31, -32));
    emit32(add_imm64(29, 31, 0));
    emit32(adr_to_zero(10, pos));
    emit32(ldr64_uoff(9, 10, 0u));
    emit32(add_lsl_64(4, 9, 4, 3u));
    emit32(add_imm64(5, 31, 16u));
    emit32(ldr64_uoff(9, 10, 8u));
    emit32(blr_reg(9));
    emit32(mov_reg64(9, 1));
    const size_t cbz_enter_done = emit32(0u);
    emit32(mov_reg64(21, 0));
    emit32(ldr64_uoff(22, 31, 16u));
    emit32(ldrsw_uoff(1, 21, static_cast<uint32_t>(o.expected_nargs_off)));
    const size_t off_enter_ret = pos;
    patch32(cbz_enter_done, cbz64_to(9, cbz_enter_done, off_enter_ret));
    emit32(ldp64_post(29, 30, 31, 32));
    emit32(ARM64_RET);

    // ------------------------------------------------------------------------
    // Shared routine 2: `stub_page_epilogue` (0-C-call inline GIL fast path!)
    // In: x0=res, x19=callable, x20=args, x21=u, x22=shard, [sp,#48]=bcode
    // ------------------------------------------------------------------------
    const size_t off_epilogue = pos;
    const size_t cbz_slow_ret = emit32(0u);
    emit32(adr_to_zero(10, pos));
    emit32(ldr64_uoff(13, 10, 40u));                               // &g_ebr_state
    emit32(ldrb_uoff(14, 13, 9u));                                 // free_threaded
    const size_t cbnz_leave_ft = emit32(0u);                       // cbnz w14, off_leave_ft

    // GIL inline leave: native_calls++, fast_calls_gil++, depth--, release epoch if 0!
    emit32(ldr64_uoff(11, 22, static_cast<uint32_t>(o.shard_native_calls_off)));
    emit32(add_imm64(11, 11, 1u));
    emit32(str64_uoff(11, 22, static_cast<uint32_t>(o.shard_native_calls_off)));
    emit32(ldr64_uoff(11, 21, static_cast<uint32_t>(o.fast_calls_gil_off)));
    emit32(add_imm64(11, 11, 1u));
    emit32(str64_uoff(11, 21, static_cast<uint32_t>(o.fast_calls_gil_off)));
    emit32(ldr32_uoff(12, 22, static_cast<uint32_t>(o.shard_ft_jit_depth_off)));
    emit32(subs_imm32(12, 12, 1u));
    emit32(str32_uoff(12, 22, static_cast<uint32_t>(o.shard_ft_jit_depth_off)));
    const size_t bne_gil_done = emit32(0u);                        // b.ne off_done
    emit32(add_imm64(14, 22, static_cast<uint32_t>(o.shard_active_epoch_off)));
    emit32(stlr64(31, 14));                                        // stlr xzr, [active_epoch]
    const size_t b_gil_done = emit32(0u);                          // b off_done

    const size_t off_leave_ft = pos;
    patch32(cbnz_leave_ft, cbnz32_to(14, cbnz_leave_ft, off_leave_ft));
    emit32(mov_reg64(19, 0));
    emit32(mov_reg64(0, 21));
    emit32(mov_reg64(1, 22));
    emit32(ldr64_uoff(9, 10, 16u));                                // fn_leave_ok
    emit32(blr_reg(9));
    emit32(mov_reg64(0, 19));
    const size_t b_ft_done = emit32(0u);

    const size_t off_slow_ret = pos;
    patch32(cbz_slow_ret, cbz64_to(0, cbz_slow_ret, off_slow_ret));
    emit32(mov_reg64(0, 19));
    emit32(mov_reg64(1, 20));
    emit32(mov_reg64(2, 21));
    emit32(ldr64_uoff(3, 31, 48u));
    emit32(mov_reg64(4, 22));
    emit32(adr_to_zero(10, pos));
    emit32(ldr64_uoff(9, 10, 24u));                                // fn_slow_return
    emit32(blr_reg(9));

    // Shared routine 3: `stub_page_done`
    const size_t off_done = pos;
    patch32(bne_gil_done, bne_to(bne_gil_done, off_done));
    patch32(b_gil_done, b_to(b_gil_done, off_done));
    patch32(b_ft_done, b_to(b_ft_done, off_done));
    emit32(ldp64_off(21, 22, 31, 32));
    emit32(ldp64_off(19, 20, 31, 16));
    emit32(ldp64_post(29, 30, 31, 64));
    emit32(ARM64_RET);

    if (pos > STUB_HEADER_BYTES) return false;

    // ------------------------------------------------------------------------
    // Emit 1,016 x 64 B per-function monomorphic stubs (`EntryStub[0..1015]`)
    // ------------------------------------------------------------------------
    for (size_t i = 0; i < STUB_SLOTS_PER_PAGE; ++i) {
        pos = STUB_HEADER_BYTES + i * STUB_SLOT_BYTES;
        const size_t slot_start = pos;
        emit32(stp64_pre(29, 30, 31, -64));
        emit32(add_imm64(29, 31, 0));
        emit32(stp64_off(19, 20, 31, 16));
        emit32(stp64_off(21, 22, 31, 32));
        emit32(str64_uoff(31, 31, 48u));                           // zero bcode at [sp,#48]
        emit32(mov_reg64(19, 0));                                  // x19 = callable
        emit32(mov_reg64(20, 1));                                  // x20 = args
        emit32(movz_w(4, static_cast<uint16_t>(i)));
        emit32(bl_to(pos, off_enter));
        emit32(cbz64_to(9, pos, off_done));
        emit32(mov_reg64(0, 20));                                  // arg0 = args (arg1 = nargs in x1)
        emit32(mov_reg64(2, 19));                                  // arg2 = callable
        emit32(add_imm64(3, 31, 48u));                             // arg3 = &bcode
        emit32(blr_reg(9));                                        // per-slot monomorphic BTB call site
        emit32(b_to(pos, off_epilogue));
        if (pos - slot_start > STUB_SLOT_BYTES) return false;
    }
    return true;
}

bool emit_page_x86_64(
    uint8_t* dst, const EntryStubPageHeader& hdr, const EntryStubOffsets& o) noexcept {
    if (!dst || o.expected_nargs_off < 0 || o.expected_nargs_off > 124 ||
        o.fast_calls_gil_off < 0 || o.fast_calls_gil_off > 120 ||
        o.shard_native_calls_off < 0 || o.shard_native_calls_off > 120 ||
        o.shard_active_epoch_off < 0 || o.shard_active_epoch_off > 120 ||
        o.shard_ft_jit_depth_off < 0 || o.shard_ft_jit_depth_off > 124 ||
        o.pyfunc_code_off < 0 || o.pyfunc_code_off > 120 ||
        o.pyfunc_globals_off < 0 || o.pyfunc_globals_off > 120 ||
        o.pyfunc_builtins_off < 0 || o.pyfunc_builtins_off > 120 ||
        o.compiled_code_off < 0 || o.compiled_globals_off < 0 ||
        o.compiled_builtins_off < 0 || o.self_native_fn_off < 0) {
        return false;
    }

    std::memset(dst, X64_INT3, STUB_PAGE_BYTES);
    std::memcpy(dst, &hdr, sizeof(EntryStubPageHeader));

    size_t pos = sizeof(EntryStubPageHeader);
    auto emit_bytes = [&](std::initializer_list<uint8_t> bs) noexcept -> size_t {
        const size_t at = pos;
        for (uint8_t b : bs) dst[pos++] = b;
        return at;
    };
    auto emit_i32 = [&](int32_t v) noexcept -> size_t {
        const size_t at = pos;
        std::memcpy(dst + pos, &v, 4u);
        pos += 4u;
        return at;
    };
    auto emit_u32 = [&](uint32_t v) noexcept -> size_t {
        const size_t at = pos;
        std::memcpy(dst + pos, &v, 4u);
        pos += 4u;
        return at;
    };
    auto patch_rel32 = [&](size_t disp_pos, size_t target) noexcept {
        const int32_t rel =
            static_cast<int32_t>(static_cast<intptr_t>(target) - static_cast<intptr_t>(disp_pos + 4u));
        std::memcpy(dst + disp_pos, &rel, 4u);
    };
    auto emit_lea_rax_page0 = [&]() noexcept {
        const int32_t disp = -static_cast<int32_t>(pos + 7u);
        emit_bytes({0x48u, 0x8Du, 0x05u});
        emit_i32(disp);
    };
    auto emit_lea_r10_page0 = [&]() noexcept {
        const int32_t disp = -static_cast<int32_t>(pos + 7u);
        emit_bytes({0x4Cu, 0x8Du, 0x15u});
        emit_i32(disp);
    };

    // ------------------------------------------------------------------------
    // Shared routine 1: `stub_page_enter` (0-C-call leaf fast path on Linux x86_64!)
    // In:  rdi=callable, rsi=args, rdx=nargsf, rcx=kwnames, r8=slot_idx
    // Out: r11=self_native_fn (0 if slow done & rax=res), r13=u, r14=shard, rsi=expected_nargs
    // ------------------------------------------------------------------------
    const size_t off_enter = pos;
    const bool has_fast_tid = (o.tid_mode == FAST_TID_MODE_X64_FS0);

    size_t fix_kwnames = 0, fix_tid_miss = 0, fix_ft_outer = 0;
    size_t fix_unpin_null = 0, fix_unpin_valid = 0, fix_unpin_nargs = 0;
    size_t fix_unpin_code = 0, fix_unpin_glob = 0, fix_unpin_buil = 0, fix_unpin_fn = 0;
    size_t fix_unpin_nested = 0;

    if (has_fast_tid) {
        emit_bytes({0x48u, 0x85u, 0xC9u});                  // test rcx, rcx
        emit_bytes({0x0Fu, 0x85u});
        fix_kwnames = emit_i32(0);                          // jnz off_slow_enter

        // mov r10, qword ptr fs:[0]
        emit_bytes({0x64u, 0x4Cu, 0x8Bu, 0x14u, 0x25u, 0x00u, 0x00u, 0x00u, 0x00u});
        emit_bytes({0x4Du, 0x89u, 0xD3u});                  // mov r11, r10
        emit_bytes({0x49u, 0xC1u, 0xEBu, 0x07u});           // shr r11, 7
        emit_bytes({0x4Du, 0x31u, 0xD3u});                  // xor r11, r10
        emit_bytes({0x49u, 0xC1u, 0xEBu, 0x08u});           // shr r11, 8
        emit_bytes({0x41u, 0x83u, 0xE3u, 0x7Fu});           // and r11d, 127
        emit_bytes({0x49u, 0xC1u, 0xE3u, 0x04u});           // shl r11, 4
        emit_lea_rax_page0();                               // rax = page_base
        emit_bytes({0x4Cu, 0x03u, 0x58u, 0x20u});           // add r11, [rax + 32] (&table[idx])
        emit_bytes({0x4Du, 0x39u, 0x13u});                  // cmp [r11], r10
        emit_bytes({0x0Fu, 0x85u});
        fix_tid_miss = emit_i32(0);                         // jne off_slow_enter
        emit_bytes({0x4Du, 0x8Bu, 0x73u, 0x08u});           // mov r14, [r11 + 8] (shard)

        emit_bytes({0x4Cu, 0x8Bu, 0x08u});                  // mov r9, [rax + 0] (slots_base)
        emit_bytes({0x4Fu, 0x8Du, 0x0Cu, 0xC1u});           // lea r9, [r9 + r8*8] (slot_ptr)
        emit_bytes({0x45u, 0x8Bu, 0x56u, static_cast<uint8_t>(o.shard_ft_jit_depth_off)}); // mov r10d, [r14+off]
        emit_bytes({0x45u, 0x85u, 0xD2u});                  // test r10d, r10d
        emit_bytes({0x75u});                                // jnz rel8 (off_nested)
        const size_t rel8_nested = pos++;

        // Outermost call (`r10d == 0`):
        emit_bytes({0x4Cu, 0x8Bu, 0x58u, 0x28u});           // mov r11, [rax + 40] (&g_ebr_state)
        emit_bytes({0x41u, 0x80u, 0x7Bu, 0x09u, 0x00u});    // cmp byte ptr [r11 + 9], 0
        emit_bytes({0x0Fu, 0x85u});
        fix_ft_outer = emit_i32(0);                         // jne off_slow_enter
        emit_bytes({0x49u, 0x8Bu, 0x03u});                  // mov rax, [r11] (ep)
        emit_bytes({0x41u, 0x80u, 0x7Bu, 0x08u, 0x00u});    // cmp byte ptr [r11 + 8], 0
        emit_bytes({0x74u});                                // je rel8 (off_outer_seqcst)
        const size_t rel8_seqcst = pos++;
        emit_bytes({0x49u, 0x89u, 0x46u, static_cast<uint8_t>(o.shard_active_epoch_off)}); // mov [r14+off], rax
        emit_bytes({0x4Du, 0x8Bu, 0x29u});                  // mov r13, [r9]
        emit_bytes({0xEBu});                                // jmp rel8 (off_check_unit)
        const size_t rel8_mb_done = pos++;

        dst[rel8_seqcst] = static_cast<uint8_t>(pos - (rel8_seqcst + 1u));
        emit_bytes({0x49u, 0x87u, 0x46u, static_cast<uint8_t>(o.shard_active_epoch_off)}); // xchg [r14+off], rax
        emit_bytes({0x4Du, 0x8Bu, 0x29u});                  // mov r13, [r9]
        emit_bytes({0xEBu});                                // jmp rel8 (off_check_unit)
        const size_t rel8_sc_done = pos++;

        dst[rel8_nested] = static_cast<uint8_t>(pos - (rel8_nested + 1u));
        emit_bytes({0x4Du, 0x8Bu, 0x29u});                  // mov r13, [r9]

        const size_t off_check_unit = pos;
        dst[rel8_mb_done] = static_cast<uint8_t>(off_check_unit - (rel8_mb_done + 1u));
        dst[rel8_sc_done] = static_cast<uint8_t>(off_check_unit - (rel8_sc_done + 1u));

        emit_bytes({0x4Du, 0x85u, 0xEDu});                  // test r13, r13
        emit_bytes({0x0Fu, 0x84u});
        fix_unpin_null = emit_i32(0);                       // jz off_unpin
        emit_bytes({0x41u, 0x80u, 0x7Du, 0x00u, 0x00u});    // cmp byte ptr [r13 + 0], 0
        emit_bytes({0x0Fu, 0x84u});
        fix_unpin_valid = emit_i32(0);                      // je off_unpin
        emit_bytes({0x48u, 0x89u, 0xD0u});                  // mov rax, rdx
        emit_bytes({0x48u, 0xD1u, 0xE0u});                  // shl rax, 1
        emit_bytes({0x48u, 0xD1u, 0xE8u});                  // shr rax, 1 (nargs)
        emit_bytes({0x4Du, 0x63u, 0x5Du, static_cast<uint8_t>(o.expected_nargs_off)}); // movsxd r11, [r13+off]
        emit_bytes({0x4Cu, 0x39u, 0xD8u});                  // cmp rax, r11
        emit_bytes({0x0Fu, 0x85u});
        fix_unpin_nargs = emit_i32(0);                      // jne off_unpin
        emit_bytes({0x48u, 0x8Bu, 0x47u, static_cast<uint8_t>(o.pyfunc_code_off)}); // mov rax, [rdi+off]
        emit_bytes({0x49u, 0x3Bu, 0x85u});
        emit_i32(o.compiled_code_off);                      // cmp rax, [r13+disp32]
        emit_bytes({0x0Fu, 0x85u});
        fix_unpin_code = emit_i32(0);                       // jne off_unpin
        emit_bytes({0x48u, 0x8Bu, 0x47u, static_cast<uint8_t>(o.pyfunc_globals_off)}); // mov rax, [rdi+off]
        emit_bytes({0x49u, 0x3Bu, 0x85u});
        emit_i32(o.compiled_globals_off);                   // cmp rax, [r13+disp32]
        emit_bytes({0x0Fu, 0x85u});
        fix_unpin_glob = emit_i32(0);                       // jne off_unpin
        emit_bytes({0x48u, 0x8Bu, 0x47u, static_cast<uint8_t>(o.pyfunc_builtins_off)}); // mov rax, [rdi+off]
        emit_bytes({0x49u, 0x3Bu, 0x85u});
        emit_i32(o.compiled_builtins_off);                  // cmp rax, [r13+disp32]
        emit_bytes({0x0Fu, 0x85u});
        fix_unpin_buil = emit_i32(0);                       // jne off_unpin
        emit_bytes({0x49u, 0x8Bu, 0x85u});
        emit_i32(o.self_native_fn_off);                     // mov rax, [r13+disp32]
        emit_bytes({0x48u, 0x85u, 0xC0u});                  // test rax, rax
        emit_bytes({0x0Fu, 0x84u});
        fix_unpin_fn = emit_i32(0);                         // jz off_unpin

        // Fast-path hit! Commit depth++ and return leaf!
        emit_bytes({0x4Cu, 0x89u, 0xDEu});                  // mov rsi, r11 (expected_nargs)
        emit_bytes({0x49u, 0x89u, 0xC3u});                  // mov r11, rax (self_native_fn)
        emit_bytes({0x41u, 0xFFu, 0x46u, static_cast<uint8_t>(o.shard_ft_jit_depth_off)}); // inc dword ptr [r14+off]
        emit_bytes({0xC3u});                                // ret

        const size_t off_unpin = pos;
        patch_rel32(fix_unpin_null, off_unpin);
        patch_rel32(fix_unpin_valid, off_unpin);
        patch_rel32(fix_unpin_nargs, off_unpin);
        patch_rel32(fix_unpin_code, off_unpin);
        patch_rel32(fix_unpin_glob, off_unpin);
        patch_rel32(fix_unpin_buil, off_unpin);
        patch_rel32(fix_unpin_fn, off_unpin);
        emit_bytes({0x45u, 0x85u, 0xD2u});                  // test r10d, r10d
        emit_bytes({0x75u});                                // jnz rel8 (off_slow_enter)
        fix_unpin_nested = pos++;
        emit_bytes({0x49u, 0xC7u, 0x46u, static_cast<uint8_t>(o.shard_active_epoch_off),
                    0x00u, 0x00u, 0x00u, 0x00u});           // mov qword ptr [r14+off], 0
    }

    const size_t off_slow_enter = pos;
    if (has_fast_tid) {
        patch_rel32(fix_kwnames, off_slow_enter);
        patch_rel32(fix_tid_miss, off_slow_enter);
        patch_rel32(fix_ft_outer, off_slow_enter);
        dst[fix_unpin_nested] = static_cast<uint8_t>(off_slow_enter - (fix_unpin_nested + 1u));
    }
    emit_bytes({0x55u});                                    // push rbp (aligns rsp to 16)
    emit_bytes({0x48u, 0x89u, 0xE5u});                      // mov rbp, rsp
    emit_bytes({0x48u, 0x83u, 0xECu, 0x10u});               // sub rsp, 16 ([rsp] = shard_out)
    emit_lea_rax_page0();                                   // rax = page_base
    emit_bytes({0x4Cu, 0x8Bu, 0x08u});                      // mov r9, [rax + 0] (slots_base)
    emit_bytes({0x4Fu, 0x8Du, 0x04u, 0xC1u});               // lea r8, [r9 + r8*8] (arg4 = slot_ptr)
    emit_bytes({0x49u, 0x89u, 0xE1u});                      // mov r9, rsp (arg5 = &shard_out)
    emit_bytes({0xFFu, 0x50u, 0x08u});                      // call qword ptr [rax + 8] (fn_enter)
    emit_bytes({0x49u, 0x89u, 0xD3u});                      // mov r11, rdx (self_native_fn)
    emit_bytes({0x4Du, 0x85u, 0xDBu});                      // test r11, r11
    emit_bytes({0x74u});                                    // jz rel8 (.L_enter_ret)
    const size_t rel8_enter_ret = pos++;
    emit_bytes({0x49u, 0x89u, 0xC5u});                      // mov r13, rax (u)
    emit_bytes({0x4Cu, 0x8Bu, 0x34u, 0x24u});               // mov r14, [rsp] (shard)
    emit_bytes({0x49u, 0x63u, 0x75u, static_cast<uint8_t>(o.expected_nargs_off)});
    dst[rel8_enter_ret] = static_cast<uint8_t>(pos - (rel8_enter_ret + 1u));
    emit_bytes({0x48u, 0x83u, 0xC4u, 0x10u});               // add rsp, 16
    emit_bytes({0x5Du});                                    // pop rbp
    emit_bytes({0xC3u});                                    // ret

    // ------------------------------------------------------------------------
    // Shared routine 2: `stub_page_epilogue` (0-C-call inline GIL fast path!)
    // In: rax=res, rbx=callable, r12=args, r13=u, r14=shard, [rsp]=bcode
    // ------------------------------------------------------------------------
    const size_t off_epilogue = pos;
    emit_bytes({0x48u, 0x85u, 0xC0u});                      // test rax, rax
    emit_bytes({0x74u});                                    // jz rel8 (.L_slow_ret)
    const size_t rel8_slow_ret = pos++;
    emit_lea_r10_page0();                                   // r10 = page_base
    emit_bytes({0x4Du, 0x8Bu, 0x5Au, 0x28u});               // mov r11, [r10 + 40] (&g_ebr_state)
    emit_bytes({0x41u, 0x80u, 0x7Bu, 0x09u, 0x00u});        // cmp byte ptr [r11 + 9], 0
    emit_bytes({0x75u});                                    // jne rel8 (.L_leave_ft)
    const size_t rel8_leave_ft = pos++;

    // GIL inline leave: native_calls++, fast_calls_gil++, depth--, release epoch if 0!
    emit_bytes({0x49u, 0xFFu, 0x46u, static_cast<uint8_t>(o.shard_native_calls_off)}); // inc qword ptr [r14+off]
    emit_bytes({0x49u, 0xFFu, 0x45u, static_cast<uint8_t>(o.fast_calls_gil_off)});     // inc qword ptr [r13+off]
    emit_bytes({0x41u, 0xFFu, 0x4Eu, static_cast<uint8_t>(o.shard_ft_jit_depth_off)}); // dec dword ptr [r14+off]
    emit_bytes({0x75u});                                    // jnz rel8 (off_done)
    const size_t rel8_gil_nested_done = pos++;
    emit_bytes({0x49u, 0xC7u, 0x46u, static_cast<uint8_t>(o.shard_active_epoch_off),
                0x00u, 0x00u, 0x00u, 0x00u});               // mov qword ptr [r14+off], 0
    emit_bytes({0xEBu});                                    // jmp rel8 (off_done)
    const size_t rel8_gil_outer_done = pos++;

    dst[rel8_leave_ft] = static_cast<uint8_t>(pos - (rel8_leave_ft + 1u));
    emit_bytes({0x48u, 0x89u, 0xC3u});                      // mov rbx, rax (save res)
    emit_bytes({0x4Cu, 0x89u, 0xEFu});                      // mov rdi, r13 (u)
    emit_bytes({0x4Cu, 0x89u, 0xF6u});                      // mov rsi, r14 (shard)
    emit_bytes({0x41u, 0xFFu, 0x52u, 0x10u});               // call qword ptr [r10 + 16] (fn_leave_ok)
    emit_bytes({0x48u, 0x89u, 0xD8u});                      // mov rax, rbx (restore res)
    emit_bytes({0xEBu});                                    // jmp rel8 (off_done)
    const size_t rel8_ft_done = pos++;

    dst[rel8_slow_ret] = static_cast<uint8_t>(pos - (rel8_slow_ret + 1u));
    emit_bytes({0x48u, 0x89u, 0xDFu});                      // mov rdi, rbx (callable)
    emit_bytes({0x4Cu, 0x89u, 0xE6u});                      // mov rsi, r12 (args)
    emit_bytes({0x4Cu, 0x89u, 0xEAu});                      // mov rdx, r13 (u)
    emit_bytes({0x48u, 0x8Bu, 0x0Cu, 0x24u});               // mov rcx, [rsp] (bcode)
    emit_bytes({0x4Du, 0x89u, 0xF0u});                      // mov r8, r14 (shard)
    emit_lea_rax_page0();                                   // rax = page_base
    emit_bytes({0xFFu, 0x50u, 0x18u});                      // call qword ptr [rax + 24] (fn_slow_return)

    // Shared routine 3: `stub_page_done`
    const size_t off_done = pos;
    dst[rel8_gil_nested_done] = static_cast<uint8_t>(off_done - (rel8_gil_nested_done + 1u));
    dst[rel8_gil_outer_done] = static_cast<uint8_t>(off_done - (rel8_gil_outer_done + 1u));
    dst[rel8_ft_done] = static_cast<uint8_t>(off_done - (rel8_ft_done + 1u));
    emit_bytes({0x48u, 0x83u, 0xC4u, 0x10u});               // add rsp, 16
    emit_bytes({0x41u, 0x5Eu});                             // pop r14
    emit_bytes({0x41u, 0x5Du});                             // pop r13
    emit_bytes({0x41u, 0x5Cu});                             // pop r12
    emit_bytes({0x5Bu});                                    // pop rbx
    emit_bytes({0x5Du});                                    // pop rbp
    emit_bytes({0xC3u});                                    // ret

    if (pos > STUB_HEADER_BYTES) return false;

    // ------------------------------------------------------------------------
    // Emit 1,016 x 64 B per-function monomorphic stubs (`EntryStub[0..1015]`)
    // ------------------------------------------------------------------------
    for (size_t i = 0; i < STUB_SLOTS_PER_PAGE; ++i) {
        pos = STUB_HEADER_BYTES + i * STUB_SLOT_BYTES;
        const size_t slot_start = pos;
        emit_bytes({0x55u});                                // push rbp
        emit_bytes({0x48u, 0x89u, 0xE5u});                  // mov rbp, rsp
        emit_bytes({0x53u});                                // push rbx
        emit_bytes({0x41u, 0x54u});                         // push r12
        emit_bytes({0x41u, 0x55u});                         // push r13
        emit_bytes({0x41u, 0x56u});                         // push r14
        emit_bytes({0x6Au, 0x00u});                         // push 0 (pad)
        emit_bytes({0x6Au, 0x00u});                         // push 0 (bcode = 0; rsp 16B aligned)
        emit_bytes({0x48u, 0x89u, 0xFBu});                  // mov rbx, rdi (callable)
        emit_bytes({0x49u, 0x89u, 0xF4u});                  // mov r12, rsi (args)
        emit_bytes({0x41u, 0xB8u});                         // mov r8d, slot_idx
        emit_u32(static_cast<uint32_t>(i));
        emit_bytes({0xE8u});                                // call stub_page_enter
        emit_i32(static_cast<int32_t>(static_cast<intptr_t>(off_enter) - static_cast<intptr_t>(pos + 4u)));
        emit_bytes({0x4Du, 0x85u, 0xDBu});                  // test r11, r11
        emit_bytes({0x0Fu, 0x84u});                         // jz stub_page_done
        emit_i32(static_cast<int32_t>(static_cast<intptr_t>(off_done) - static_cast<intptr_t>(pos + 4u)));
        emit_bytes({0x4Cu, 0x89u, 0xE7u});                  // mov rdi, r12 (arg0 = args; arg1 = rsi = nargs)
        emit_bytes({0x48u, 0x89u, 0xDAu});                  // mov rdx, rbx (arg2 = callable)
        emit_bytes({0x48u, 0x89u, 0xE1u});                  // mov rcx, rsp (arg3 = &bcode)
        emit_bytes({0x41u, 0xFFu, 0xD3u});                  // call r11 (per-slot monomorphic BTB call site)
        emit_bytes({0xE9u});                                // jmp stub_page_epilogue
        emit_i32(static_cast<int32_t>(static_cast<intptr_t>(off_epilogue) - static_cast<intptr_t>(pos + 4u)));
        if (pos - slot_start > STUB_SLOT_BYTES) return false;
    }
    return true;
}

} // namespace

EntryStubOffsets host_entry_stub_offsets() noexcept {
    static const EntryStubOffsets OFFS = []() noexcept {
        EntryStubOffsets o{};
        const CompiledPyUnit dummy{};
        const auto ubase = reinterpret_cast<uintptr_t>(&dummy);
        o.expected_nargs_off =
            static_cast<int32_t>(reinterpret_cast<uintptr_t>(&dummy.hot.expected_nargs) - ubase);
        o.fast_calls_gil_off =
            static_cast<int32_t>(reinterpret_cast<uintptr_t>(&dummy.hot.fast_calls_gil) - ubase);
        o.compiled_code_off =
            static_cast<int32_t>(reinterpret_cast<uintptr_t>(&dummy.code_obj) - ubase);
        o.compiled_globals_off =
            static_cast<int32_t>(reinterpret_cast<uintptr_t>(&dummy.compiled_globals) - ubase);
        o.compiled_builtins_off =
            static_cast<int32_t>(reinterpret_cast<uintptr_t>(&dummy.compiled_builtins) - ubase);
        o.self_native_fn_off =
            static_cast<int32_t>(reinterpret_cast<uintptr_t>(&dummy.self_native_fn) - ubase);
        o.pyfunc_code_off = static_cast<int32_t>(offsetof(PyFunctionObject, func_code));
        o.pyfunc_globals_off = static_cast<int32_t>(offsetof(PyFunctionObject, func_globals));
        o.pyfunc_builtins_off = static_cast<int32_t>(offsetof(PyFunctionObject, func_builtins));
        o.shard_native_calls_off = static_cast<int32_t>(offsetof(ThreadStatsShard, native_calls));
        o.shard_active_epoch_off = static_cast<int32_t>(offsetof(ThreadStatsShard, active_epoch));
        o.shard_ft_jit_depth_off = static_cast<int32_t>(offsetof(ThreadStatsShard, ft_jit_depth));
        o.tid_mode = host_fast_tid_mode();
        return o;
    }();
    return OFFS;
}

bool emit_entry_stub_page(
    v16::substrate::TargetArch arch, uint8_t* dst, const EntryStubPageHeader& hdr,
    const EntryStubOffsets& offs) noexcept {
    switch (arch) {
        case v16::substrate::TargetArch::ARM64:
            return emit_page_arm64(dst, hdr, offs);
        case v16::substrate::TargetArch::X86_64:
            return emit_page_x86_64(dst, hdr, offs);
    }
    return false;
}

EntryStubTable& EntryStubTable::instance() noexcept {
    static auto* table = new EntryStubTable();
    return *table;
}

bool EntryStubTable::grow_page_locked() noexcept {
    const uint32_t page_idx = page_count_.load(std::memory_order_relaxed);
    if (page_idx >= MAX_STUB_PAGES) return false;

    const size_t rw_bytes = STUB_SLOTS_PER_PAGE * sizeof(EntrySlotData);
    void* rw_raw = std::aligned_alloc(64u, rw_bytes);
    if (!rw_raw) return false;
    auto* rw_slots = new (rw_raw) EntrySlotData[STUB_SLOTS_PER_PAGE];

    EntryStubPageHeader hdr{};
    hdr.slots_base = rw_slots;
    hdr.fn_enter = reinterpret_cast<void*>(&v16_stub_enter);
    hdr.fn_leave_ok = reinterpret_cast<void*>(&v16_stub_leave_ok);
    hdr.fn_slow_return = reinterpret_cast<void*>(&v16_stub_slow_return);
    hdr.fast_tls_table = fast_tls_table();
    hdr.ebr_state = ebr_global_state();

    const auto host = v16::substrate::host_arch();
    const EntryStubOffsets offs = host_entry_stub_offsets();
    uint8_t* rx_page = nullptr;

#if defined(__APPLE__) && defined(__aarch64__)
    void* mem = ::mmap(nullptr, STUB_PAGE_BYTES, PROT_READ | PROT_WRITE | PROT_EXEC,
                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_JIT, -1, 0);
    if (mem == MAP_FAILED) {
        std::free(rw_raw);
        return false;
    }
    rx_page = static_cast<uint8_t*>(mem);
    bool emitted = false;
    {
        StubJitWriteGuard guard;
        emitted = emit_entry_stub_page(host, rx_page, hdr, offs);
    }
    ::sys_icache_invalidate(rx_page, STUB_PAGE_BYTES);
    if (!emitted) {
        ::munmap(rx_page, STUB_PAGE_BYTES);
        std::free(rw_raw);
        return false;
    }
#elif defined(__APPLE__)
    void* mem = ::mmap(nullptr, STUB_PAGE_BYTES, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) {
        std::free(rw_raw);
        return false;
    }
    rx_page = static_cast<uint8_t*>(mem);
    const bool emitted = emit_entry_stub_page(host, rx_page, hdr, offs);
    __builtin___clear_cache(
        reinterpret_cast<char*>(rx_page), reinterpret_cast<char*>(rx_page) + STUB_PAGE_BYTES);
    if (!emitted || ::mprotect(rx_page, STUB_PAGE_BYTES, PROT_READ | PROT_EXEC) != 0) {
        ::munmap(rx_page, STUB_PAGE_BYTES);
        std::free(rw_raw);
        return false;
    }
#elif defined(__linux__)
    uint8_t* rw_alias = nullptr;
    bool dual_ok = false;
#if defined(SYS_memfd_create)
    const int fd = static_cast<int>(::syscall(SYS_memfd_create, "v16_entry_stubs", MFD_CLOEXEC));
    if (fd >= 0) {
        if (::ftruncate(fd, static_cast<off_t>(STUB_PAGE_BYTES)) == 0) {
            void* rw_m = ::mmap(nullptr, STUB_PAGE_BYTES, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
            void* rx_m = (rw_m != MAP_FAILED)
                ? ::mmap(nullptr, STUB_PAGE_BYTES, PROT_READ | PROT_EXEC, MAP_SHARED, fd, 0)
                : MAP_FAILED;
            if (rw_m != MAP_FAILED && rx_m != MAP_FAILED) {
                rw_alias = static_cast<uint8_t*>(rw_m);
                rx_page = static_cast<uint8_t*>(rx_m);
                dual_ok = true;
            } else {
                if (rw_m != MAP_FAILED) ::munmap(rw_m, STUB_PAGE_BYTES);
                if (rx_m != MAP_FAILED) ::munmap(rx_m, STUB_PAGE_BYTES);
            }
        }
        ::close(fd);
    }
#endif
    if (dual_ok) {
        const bool emitted = emit_entry_stub_page(host, rw_alias, hdr, offs);
        __builtin___clear_cache(
            reinterpret_cast<char*>(rw_alias), reinterpret_cast<char*>(rw_alias) + STUB_PAGE_BYTES);
        __builtin___clear_cache(
            reinterpret_cast<char*>(rx_page), reinterpret_cast<char*>(rx_page) + STUB_PAGE_BYTES);
        ::munmap(rw_alias, STUB_PAGE_BYTES);
        if (!emitted) {
            ::munmap(rx_page, STUB_PAGE_BYTES);
            std::free(rw_raw);
            return false;
        }
    } else {
        void* mem = ::mmap(nullptr, STUB_PAGE_BYTES, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mem == MAP_FAILED) {
            std::free(rw_raw);
            return false;
        }
        rx_page = static_cast<uint8_t*>(mem);
        const bool emitted = emit_entry_stub_page(host, rx_page, hdr, offs);
        if (!emitted || ::mprotect(rx_page, STUB_PAGE_BYTES, PROT_READ | PROT_EXEC) != 0) {
            ::munmap(rx_page, STUB_PAGE_BYTES);
            std::free(rw_raw);
            return false;
        }
        __builtin___clear_cache(
            reinterpret_cast<char*>(rx_page), reinterpret_cast<char*>(rx_page) + STUB_PAGE_BYTES);
    }
#else
    std::free(rw_raw);
    return false;
#endif

    auto* page = new (std::nothrow) Page{rx_page, rw_slots};
    if (!page) {
        ::munmap(rx_page, STUB_PAGE_BYTES);
        std::free(rw_raw);
        return false;
    }

    try {
        free_slots_.reserve(free_slots_.size() + STUB_SLOTS_PER_PAGE);
    } catch (...) {
        delete page;
        ::munmap(rx_page, STUB_PAGE_BYTES);
        std::free(rw_raw);
        return false;
    }

    pages_[page_idx].store(page, std::memory_order_release);
    page_count_.store(page_idx + 1u, std::memory_order_release);

    const uint32_t base_id = page_idx * static_cast<uint32_t>(STUB_SLOTS_PER_PAGE);
    for (size_t k = STUB_SLOTS_PER_PAGE; k-- > 0;) {
        free_slots_.push_back(base_id + static_cast<uint32_t>(k));
    }
    return true;
}

uint32_t EntryStubTable::alloc_slot() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    if (free_slots_.empty() && !grow_page_locked()) {
        return ENTRY_STUB_INVALID;
    }
    const uint32_t id = free_slots_.back();
    free_slots_.pop_back();
    return id;
}

void EntryStubTable::recycle_slot(uint32_t slot_id) noexcept {
    if (slot_id == ENTRY_STUB_INVALID) return;
    store_slot(slot_id, nullptr, std::memory_order_seq_cst);
    std::lock_guard<std::mutex> lk(mu_);
    try {
        free_slots_.push_back(slot_id);
    } catch (...) {
        // Never throw across EBR/destructor paths; dropping a slot ID on OOM is safe.
    }
}

vectorcallfunc EntryStubTable::stub_fn(uint32_t slot_id) const noexcept {
    if (slot_id == ENTRY_STUB_INVALID) return nullptr;
    const uint32_t page_idx = slot_id / static_cast<uint32_t>(STUB_SLOTS_PER_PAGE);
    const uint32_t local_idx = slot_id % static_cast<uint32_t>(STUB_SLOTS_PER_PAGE);
    if (page_idx >= page_count_.load(std::memory_order_acquire)) return nullptr;
    const Page* page = pages_[page_idx].load(std::memory_order_acquire);
    if (!page || !page->rx_page) return nullptr;
    return reinterpret_cast<vectorcallfunc>(
        page->rx_page + STUB_HEADER_BYTES + static_cast<size_t>(local_idx) * STUB_SLOT_BYTES);
}

void EntryStubTable::store_slot(
    uint32_t slot_id, CompiledPyUnit* unit, std::memory_order order) noexcept {
    if (slot_id == ENTRY_STUB_INVALID) return;
    const uint32_t page_idx = slot_id / static_cast<uint32_t>(STUB_SLOTS_PER_PAGE);
    const uint32_t local_idx = slot_id % static_cast<uint32_t>(STUB_SLOTS_PER_PAGE);
    if (page_idx >= page_count_.load(std::memory_order_acquire)) return;
    Page* page = pages_[page_idx].load(std::memory_order_acquire);
    if (!page || !page->rw_slots) return;
    page->rw_slots[local_idx].active_unit.store(unit, order);
}

CompiledPyUnit* EntryStubTable::load_slot(uint32_t slot_id) const noexcept {
    if (slot_id == ENTRY_STUB_INVALID) return nullptr;
    const uint32_t page_idx = slot_id / static_cast<uint32_t>(STUB_SLOTS_PER_PAGE);
    const uint32_t local_idx = slot_id % static_cast<uint32_t>(STUB_SLOTS_PER_PAGE);
    if (page_idx >= page_count_.load(std::memory_order_acquire)) return nullptr;
    const Page* page = pages_[page_idx].load(std::memory_order_acquire);
    if (!page || !page->rw_slots) return nullptr;
    return page->rw_slots[local_idx].active_unit.load(std::memory_order_acquire);
}

bool EntryStubTable::is_stub_address(vectorcallfunc vc) const noexcept {
    if (!vc) return false;
    const auto addr = reinterpret_cast<uintptr_t>(vc);
    const uint32_t count = page_count_.load(std::memory_order_acquire);
    for (uint32_t i = 0; i < count; ++i) {
        const Page* page = pages_[i].load(std::memory_order_acquire);
        if (!page || !page->rx_page) continue;
        const auto start = reinterpret_cast<uintptr_t>(page->rx_page) + STUB_HEADER_BYTES;
        const auto end = reinterpret_cast<uintptr_t>(page->rx_page) + STUB_PAGE_BYTES;
        if (addr >= start && addr < end) return true;
    }
    return false;
}

size_t EntryStubTable::allocated_pages() const noexcept {
    return page_count_.load(std::memory_order_acquire);
}

} // namespace v16
