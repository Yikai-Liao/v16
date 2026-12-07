#include "mach_oracle.hpp"
#include "../src/substrate/reg_alloc.hpp"
#include "substrate/compile_arena.hpp"
#include "substrate/diag_ledger.hpp"
#include "substrate/executable_pool.hpp"
#include "substrate/external_span_view.hpp"
#include "substrate/hwy_splice.hpp"
#include "substrate/hwy_stencils_gen.hpp"
#include "substrate/mach_ir.hpp"
#include "substrate/simd_witness.hpp"
#include "substrate/tile_kernels.hpp"

#include <dct8/lexical_arena.hpp>

#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <string_view>
#include <thread>
#include <type_traits>
#include <vector>

#if defined(__APPLE__)
#include <malloc/malloc.h>
#endif

#if defined(__has_feature)
#if __has_feature(address_sanitizer)
#define V16_TEST_HAS_ASAN 1
#endif
#endif
#if defined(__SANITIZE_ADDRESS__)
#define V16_TEST_HAS_ASAN 1
#endif

#if !defined(V16_TEST_HAS_ASAN)
namespace {
thread_local bool g_track_heap_allocs = false;
thread_local uint64_t g_heap_alloc_count = 0;

struct ScopedHeapAllocTracker {
    ScopedHeapAllocTracker() noexcept {
        g_heap_alloc_count = 0;
        g_track_heap_allocs = true;
    }
    ~ScopedHeapAllocTracker() noexcept { g_track_heap_allocs = false; }
    ScopedHeapAllocTracker(const ScopedHeapAllocTracker&) = delete;
    ScopedHeapAllocTracker& operator=(const ScopedHeapAllocTracker&) = delete;
};

void* checked_malloc(size_t sz) {
    if (g_track_heap_allocs) ++g_heap_alloc_count;
    void* p = std::malloc(sz ? sz : 1u);
    if (!p) throw std::bad_alloc();
    return p;
}

void* checked_aligned_malloc(size_t sz, size_t align) {
    if (g_track_heap_allocs) ++g_heap_alloc_count;
    const size_t eff_align = (align < sizeof(void*)) ? sizeof(void*) : align;
    void* p = nullptr;
    if (posix_memalign(&p, eff_align, sz ? sz : eff_align) != 0 || !p) throw std::bad_alloc();
    return p;
}
} // namespace

#if defined(__APPLE__)
extern "C" {
void* malloc(size_t sz) {
    if (g_track_heap_allocs) ++g_heap_alloc_count;
    return malloc_zone_malloc(malloc_default_zone(), sz);
}
void* calloc(size_t n, size_t sz) {
    if (g_track_heap_allocs) ++g_heap_alloc_count;
    return malloc_zone_calloc(malloc_default_zone(), n, sz);
}
void* realloc(void* p, size_t sz) {
    if (g_track_heap_allocs) ++g_heap_alloc_count;
    if (!p) return malloc_zone_malloc(malloc_default_zone(), sz);
    malloc_zone_t* z = malloc_zone_from_ptr(p);
    return malloc_zone_realloc(z ? z : malloc_default_zone(), p, sz);
}
int posix_memalign(void** memptr, size_t alignment, size_t size) {
    if (g_track_heap_allocs) ++g_heap_alloc_count;
    if (!memptr || alignment < sizeof(void*) || (alignment & (alignment - 1u)) != 0) return EINVAL;
    void* p = malloc_zone_memalign(malloc_default_zone(), alignment, size ? size : 1u);
    if (!p) return ENOMEM;
    *memptr = p;
    return 0;
}
} // extern "C"
#elif defined(__linux__) && defined(__GLIBC__)
extern "C" {
void* __libc_malloc(size_t) noexcept;
void* __libc_calloc(size_t, size_t) noexcept;
void* __libc_realloc(void*, size_t) noexcept;
void* __libc_memalign(size_t, size_t) noexcept;

void* malloc(size_t sz) noexcept {
    if (g_track_heap_allocs) ++g_heap_alloc_count;
    return __libc_malloc(sz);
}
void* calloc(size_t n, size_t sz) noexcept {
    if (g_track_heap_allocs) ++g_heap_alloc_count;
    return __libc_calloc(n, sz);
}
void* realloc(void* p, size_t sz) noexcept {
    if (g_track_heap_allocs) ++g_heap_alloc_count;
    return __libc_realloc(p, sz);
}
int posix_memalign(void** memptr, size_t alignment, size_t size) noexcept {
    if (g_track_heap_allocs) ++g_heap_alloc_count;
    if (!memptr || alignment < sizeof(void*) || (alignment & (alignment - 1u)) != 0) return EINVAL;
    void* p = __libc_memalign(alignment, size ? size : 1u);
    if (!p) return ENOMEM;
    *memptr = p;
    return 0;
}
} // extern "C"
#endif

void* operator new(size_t sz) { return checked_malloc(sz); }
void* operator new[](size_t sz) { return checked_malloc(sz); }
void* operator new(size_t sz, const std::nothrow_t&) noexcept {
    if (g_track_heap_allocs) ++g_heap_alloc_count;
    return std::malloc(sz ? sz : 1u);
}
void* operator new[](size_t sz, const std::nothrow_t&) noexcept {
    if (g_track_heap_allocs) ++g_heap_alloc_count;
    return std::malloc(sz ? sz : 1u);
}
void* operator new(size_t sz, std::align_val_t al) {
    return checked_aligned_malloc(sz, static_cast<size_t>(al));
}
void* operator new[](size_t sz, std::align_val_t al) {
    return checked_aligned_malloc(sz, static_cast<size_t>(al));
}
void* operator new(size_t sz, std::align_val_t al, const std::nothrow_t&) noexcept {
    if (g_track_heap_allocs) ++g_heap_alloc_count;
    const auto raw_al = static_cast<size_t>(al);
    const size_t eff_align = (raw_al < sizeof(void*)) ? sizeof(void*) : raw_al;
    void* p = nullptr;
    return (posix_memalign(&p, eff_align, sz ? sz : eff_align) == 0) ? p : nullptr;
}
void* operator new[](size_t sz, std::align_val_t al, const std::nothrow_t&) noexcept {
    if (g_track_heap_allocs) ++g_heap_alloc_count;
    const auto raw_al = static_cast<size_t>(al);
    const size_t eff_align = (raw_al < sizeof(void*)) ? sizeof(void*) : raw_al;
    void* p = nullptr;
    return (posix_memalign(&p, eff_align, sz ? sz : eff_align) == 0) ? p : nullptr;
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { std::free(p); }
void operator delete[](void* p, size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete(void* p, size_t, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, size_t, std::align_val_t) noexcept { std::free(p); }
#endif

#define V16_CHECK(expr)                                                                     \
    do {                                                                                    \
        if (!(expr)) {                                                                      \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #expr); \
            std::abort();                                                                   \
        }                                                                                   \
    } while (0)

using namespace v16::substrate;

namespace {

ExecutableCode mat1(const CompiledArtifact& art, std::string_view sym) {
    const CodeEntrySpec spec{&art, sym};
    return materialize(std::span<const CodeEntrySpec>{&spec, 1});
}

extern "C" int64_t helper_six_args(int64_t a0, int64_t a1, int64_t a2, int64_t a3, int64_t a4,
                                   const int64_t* slot_ptr) noexcept {
    return a0 + a1 * 2 + a2 * 3 + a3 * 4 + a4 * 5 + slot_ptr[0] * 10 + slot_ptr[1] * 20;
}

extern "C" int64_t helper_twelve_args(
    int64_t a0, int64_t a1, int64_t a2, int64_t a3, int64_t a4,
    int64_t a5, int64_t a6, int64_t a7, int64_t a8, int64_t a9,
    double f0, double f1) noexcept {
    return a0 + a1 * 2 + a2 * 3 + a3 * 4 + a4 * 5 + a5 * 6 + a6 * 7 + a7 * 8 +
           a8 * 9 + a9 * 10 + static_cast<int64_t>(f0 * 10.0) +
           static_cast<int64_t>(f1 * 100.0);
}

extern "C" int64_t dummy_cold_helper(int64_t x, int64_t y) noexcept { return x * 10 + y; }

extern "C" int64_t oracle_helper_10gpr(
    int64_t a0, int64_t a1, int64_t a2, int64_t a3, int64_t a4,
    int64_t a5, int64_t a6, int64_t a7, int64_t a8, int64_t a9) noexcept {
    return a0 * 1 + a1 * 3 + a2 * 5 + a3 * 7 + a4 * 11 +
           a5 * 13 + a6 * 17 + a7 * 19 + a8 * 23 + a9 * 29;
}

extern "C" double oracle_helper_12fpr(
    double f0, double f1, double f2, double f3, double f4, double f5,
    double f6, double f7, double f8, double f9, double f10, double f11) noexcept {
    const double s0 = (f0 + f1 * 2.0) + (f2 * 3.0 + f3 * 4.0);
    const double s1 = (f4 * 5.0 + f5 * 6.0) + (f6 * 7.0 + f7 * 8.0);
    const double s2 = (f8 * 9.0 + f9 * 10.0) + (f10 * 11.0 + f11 * 12.0);
    return (s0 + s1) + s2;
}

extern "C" int64_t oracle_helper_16mixed(
    int64_t g0, int64_t g1, int64_t g2, int64_t g3,
    int64_t g4, int64_t g5, int64_t g6, int64_t g7,
    double f0, double f1, double f2, double f3,
    double f4, double f5, double f6, double f7) noexcept {
    const int64_t gs =
        g0 + g1 * 2 + g2 * 3 + g3 * 4 + g4 * 5 + g5 * 6 + g6 * 7 + g7 * 8;
    const double fs =
        f0 + f1 * 2.0 + f2 * 3.0 + f3 * 4.0 + f4 * 5.0 + f5 * 6.0 + f6 * 7.0 + f7 * 8.0;
    return gs + static_cast<int64_t>(fs * 16.0);
}

extern "C" int64_t oracle_helper_box_f64(double x) noexcept {
    return static_cast<int64_t>(std::bit_cast<uint64_t>(x) ^ 0x5A5A5A5A12345678ULL);
}

extern "C" double oracle_helper_mix_f64(double a, double b) noexcept {
    return (a * 1.5) - (b * 0.25);
}

bool oracle_dispatch_ext_call(void*,
                              uint64_t fn_addr,
                              std::span<const uint64_t> args,
                              std::span<const VRegBank>,
                              bool returns_f64,
                              uint64_t& out_bits) noexcept {
    auto as_i64 = [&](size_t i) noexcept { return static_cast<int64_t>(args[i]); };
    auto as_f64 = [&](size_t i) noexcept { return std::bit_cast<double>(args[i]); };
    auto ptr_of = [](auto fn) noexcept -> uint64_t { return reinterpret_cast<uint64_t>(fn); };

    if (fn_addr == ptr_of(static_cast<double (*)(double)>(&std::sin)) &&
        args.size() == 1 && returns_f64) {
        out_bits = std::bit_cast<uint64_t>(std::sin(as_f64(0)));
        return true;
    }
    if (fn_addr == ptr_of(&dummy_cold_helper) && args.size() == 2 && !returns_f64) {
        out_bits = static_cast<uint64_t>(dummy_cold_helper(as_i64(0), as_i64(1)));
        return true;
    }
    if (fn_addr == ptr_of(&helper_six_args) && args.size() == 6 && !returns_f64) {
        const auto* slot_ptr =
            reinterpret_cast<const int64_t*>(static_cast<uintptr_t>(args[5]));
        out_bits = static_cast<uint64_t>(
            helper_six_args(as_i64(0), as_i64(1), as_i64(2), as_i64(3), as_i64(4), slot_ptr));
        return true;
    }
    if (fn_addr == ptr_of(&helper_twelve_args) && args.size() == 12 && !returns_f64) {
        out_bits = static_cast<uint64_t>(helper_twelve_args(
            as_i64(0), as_i64(1), as_i64(2), as_i64(3), as_i64(4),
            as_i64(5), as_i64(6), as_i64(7), as_i64(8), as_i64(9),
            as_f64(10), as_f64(11)));
        return true;
    }
    if (fn_addr == ptr_of(&oracle_helper_10gpr) && args.size() == 10 && !returns_f64) {
        out_bits = static_cast<uint64_t>(oracle_helper_10gpr(
            as_i64(0), as_i64(1), as_i64(2), as_i64(3), as_i64(4),
            as_i64(5), as_i64(6), as_i64(7), as_i64(8), as_i64(9)));
        return true;
    }
    if (fn_addr == ptr_of(&oracle_helper_12fpr) && args.size() == 12 && returns_f64) {
        out_bits = std::bit_cast<uint64_t>(oracle_helper_12fpr(
            as_f64(0), as_f64(1), as_f64(2), as_f64(3), as_f64(4), as_f64(5),
            as_f64(6), as_f64(7), as_f64(8), as_f64(9), as_f64(10), as_f64(11)));
        return true;
    }
    if (fn_addr == ptr_of(&oracle_helper_16mixed) && args.size() == 16 && !returns_f64) {
        out_bits = static_cast<uint64_t>(oracle_helper_16mixed(
            as_i64(0), as_i64(1), as_i64(2), as_i64(3),
            as_i64(4), as_i64(5), as_i64(6), as_i64(7),
            as_f64(8), as_f64(9), as_f64(10), as_f64(11),
            as_f64(12), as_f64(13), as_f64(14), as_f64(15)));
        return true;
    }
    if (fn_addr == ptr_of(&oracle_helper_box_f64) && args.size() == 1 && !returns_f64) {
        out_bits = static_cast<uint64_t>(oracle_helper_box_f64(as_f64(0)));
        return true;
    }
    if (fn_addr == ptr_of(&oracle_helper_mix_f64) && args.size() == 2 && returns_f64) {
        out_bits = std::bit_cast<uint64_t>(oracle_helper_mix_f64(as_f64(0), as_f64(1)));
        return true;
    }
    return false;
}

void check_no_nops(const CompiledArtifact& art, const InspectArtifact& ins) {
    V16_CHECK(art.ok());
    V16_CHECK(!ins.disasm.empty());
    for (const auto& d : ins.disasm) {
        V16_CHECK(d.mnemonic != "nop");
    }
}

MachProgram build_loop_sum_program(CompileArena& arena) {
    MachProgram p(arena);
    p.num_params = 1;
    const uint16_t v_n = p.new_vreg(false);
    const uint16_t v_acc = p.imm_i64(0);
    const uint16_t v_i = p.imm_i64(0);
    const uint16_t v_c3 = p.imm_i64(3);
    const uint16_t l_top = p.new_label();
    const uint16_t l_done = p.new_label();
    const uint16_t l_ovf = p.new_label();

    p.mark(l_top);
    p.br_cmp(CondCode::Ge, v_i, v_n, l_done);
    const uint16_t v_mul = p.new_vreg(false);
    p.emit(MachInst{
        .op = MachOp::MulI64Ovf, .dst = v_mul, .lhs = v_i, .rhs = v_c3, .target_label = l_ovf});
    const uint16_t v_xor =
        p.bin_i64(MachOp::XorI64, v_mul, p.bin_i64(MachOp::SarI64, v_i, p.imm_i64(1)));
    p.emit(MachInst{
        .op = MachOp::AddI64Ovf, .dst = v_acc, .lhs = v_acc, .rhs = v_xor, .target_label = l_ovf});
    p.emit(MachInst{.op = MachOp::AddImmI64, .dst = v_i, .lhs = v_i, .imm32 = 1});
    p.jmp(l_top);

    p.mark(l_done);
    p.emit(MachInst{.op = MachOp::RetI64, .lhs = v_acc});
    p.mark_cold(l_ovf);
    p.emit(MachInst{.op = MachOp::RetI64, .lhs = p.imm_i64(-9999)});
    return p;
}

MachProgram build_full_fp_cold_and_6arg_program(CompileArena& arena) {
    MachProgram p(arena);
    p.num_params = 2; // (double* ptr, int64_t n)
    const FrameSlot slot_pair = p.alloc_slot(16);
    const uint16_t v_ptr = p.new_vreg(false);
    const uint16_t v_n = p.new_vreg(false);
    const uint16_t v_acc = p.imm_f64(0.25);
    const uint16_t v_i = p.imm_i64(0);
    const uint16_t l_lp = p.new_label();
    const uint16_t l_cold = p.new_label();
    const uint16_t l_cont = p.new_label();
    const uint16_t l_dn = p.new_label();
    const uint16_t c_sin = p.add_const_u64(
        reinterpret_cast<uint64_t>(static_cast<double (*)(double)>(&std::sin)), "sin");
    const uint16_t c_hlp =
        p.add_const_u64(reinterpret_cast<uint64_t>(&dummy_cold_helper), "cold_hlp");
    const uint16_t c_six =
        p.add_const_u64(reinterpret_cast<uint64_t>(&helper_six_args), "six_hlp");

    p.mark(l_lp);
    p.br_cmp(CondCode::Ge, v_i, v_n, l_dn);
    const uint16_t ep = p.bin_i64(MachOp::AddI64, v_ptr, p.sh_imm(ShiftKind::Shl, v_i, 3));
    const uint16_t fx = p.ld_f64(ep, 0);
    const uint16_t fab = p.new_vreg(true);
    p.emit(MachInst{.op = MachOp::AbsF64, .dst = fab, .lhs = fx});
    const uint16_t fsq = p.new_vreg(true);
    p.emit(MachInst{.op = MachOp::SqrtF64, .dst = fsq, .lhs = fab});
    const uint16_t fsn = p.new_vreg(true);
    p.emit(MachInst{.op = MachOp::CallConstPtrF64,
                    .num_call_args = 1,
                    .dst = fsn,
                    .const_idx = c_sin,
                    .call_arg_off = p.push_call_args({fsq})});
    const uint16_t cmp = p.new_vreg(false);
    p.emit(MachInst{
        .op = MachOp::CmpF64, .cond = CondCode::Gt, .dst = cmp, .lhs = fsn, .rhs = p.imm_f64(0.0)});
    const uint16_t sel = p.new_vreg(true);
    p.emit(MachInst{
        .op = MachOp::SelectF64, .dst = sel, .lhs = fsn, .rhs = fsq, .fn_vreg = cmp});
    const uint16_t nacc = p.bin_f64(MachOp::AddF64, v_acc, sel);
    p.emit(MachInst{.op = MachOp::MovF64, .dst = v_acc, .lhs = nacc});
    p.st_f64(ep, 0, v_acc);

    p.br_cmp_imm(CondCode::Eq, v_i, 2, l_cold);
    p.mark(l_cont);
    p.emit(MachInst{.op = MachOp::AddImmI64, .dst = v_i, .lhs = v_i, .imm32 = 1});
    p.jmp(l_lp);

    // Mid-IR cold block: must be relocated after `hot_code_bytes`!
    p.mark_cold(l_cold);
    const uint16_t hc = p.new_vreg(false);
    p.emit(MachInst{.op = MachOp::CallConstPtrI64,
                    .is_cold_call = 1,
                    .num_call_args = 2,
                    .dst = hc,
                    .const_idx = c_hlp,
                    .call_arg_off = p.push_call_args({v_i, v_n})});
    const uint16_t fhc = p.new_vreg(true);
    p.emit(MachInst{.op = MachOp::CvtI64ToF64, .dst = fhc, .lhs = hc});
    const uint16_t cacc = p.bin_f64(MachOp::AddF64, v_acc, fhc);
    p.emit(MachInst{.op = MachOp::MovF64, .dst = v_acc, .lhs = cacc});
    p.jmp(l_cont);

    p.mark(l_dn);
    const uint16_t sl = p.slot_addr(slot_pair, 0);
    p.st_i64(sl, 0, p.imm_i64(7));
    p.st_i64(sl, 8, p.imm_i64(9));
    const uint16_t six = p.new_vreg(false);
    p.emit(MachInst{.op = MachOp::CallConstPtrI64,
                    .num_call_args = 6,
                    .dst = six,
                    .const_idx = c_six,
                    .call_arg_off = p.push_call_args({
                        p.imm_i64(1), p.imm_i64(2), p.imm_i64(3),
                        p.imm_i64(4), p.imm_i64(5), sl})});
    const uint16_t fbits = p.new_vreg(false);
    p.emit(MachInst{.op = MachOp::BitcastF64ToI64, .dst = fbits, .lhs = v_acc});
    p.emit(MachInst{.op = MachOp::RetI64, .lhs = p.bin_i64(MachOp::XorI64, fbits, six)});
    return p;
}

MachProgram build_recursive_fib_program(CompileArena& arena) {
    MachProgram p(arena);
    p.num_params = 1;
    const uint16_t v_n = p.new_vreg(false);
    const uint16_t l_rec = p.new_label();
    p.br_cmp_imm(CondCode::Ge, v_n, 2, l_rec);
    p.emit(MachInst{.op = MachOp::RetI64, .lhs = v_n});
    p.mark(l_rec);
    const uint16_t r1 = p.new_vreg(false);
    const uint16_t r2 = p.new_vreg(false);
    p.emit(MachInst{.op = MachOp::CallSelfI64,
                    .num_call_args = 1,
                    .dst = r1,
                    .call_arg_off = p.push_call_args({p.add_imm(v_n, -1)})});
    p.emit(MachInst{.op = MachOp::CallSelfI64,
                    .num_call_args = 1,
                    .dst = r2,
                    .call_arg_off = p.push_call_args({p.add_imm(v_n, -2)})});
    p.emit(MachInst{.op = MachOp::RetI64, .lhs = p.bin_i64(MachOp::AddI64, r1, r2)});
    return p;
}

// Exercises unsigned CondCode, ShiftImmI64 (Shl/ShrU/Sar), AndImmI64 (-4194304 chunk mask),
// LoadU16, StoreU8, and pinned R_TLS (`rbx` on x86_64, `x19` on ARM64).
MachProgram build_v2_extensions_program(CompileArena& arena) {
    MachProgram p(arena);
    p.num_params = 4; // (uint8_t* card_buf, uint16_t* u16_ptr, int64_t* slot_buf, uint64_t val)
    const uint16_t v_cards = p.new_vreg(false);
    const uint16_t v_u16p = p.new_vreg(false);
    const uint16_t v_slot = p.new_vreg(false);
    const uint16_t v_val = p.new_vreg(false);
    const uint16_t v_tls = p.pin_tls_vreg(); // rbx(3) on x86_64, x19(19) on ARM64

    p.emit(MachInst{.op = MachOp::MovReg, .dst = v_tls, .lhs = v_slot});
    const uint16_t v_tls_val = p.ld_i64(v_tls, 64);

    const uint16_t v_neg1 = p.imm_i64(-1);
    const uint16_t v_one = p.imm_i64(1);
    const uint16_t c_ugt = p.new_vreg(false);
    p.emit(MachInst{
        .op = MachOp::CmpI64, .cond = CondCode::Ugt, .dst = c_ugt, .lhs = v_neg1, .rhs = v_one});
    const uint16_t c_ult = p.new_vreg(false);
    p.emit(MachInst{
        .op = MachOp::CmpI64, .cond = CondCode::Ult, .dst = c_ult, .lhs = v_one, .rhs = v_neg1});
    const uint16_t c_ule = p.new_vreg(false);
    p.emit(MachInst{
        .op = MachOp::CmpI64, .cond = CondCode::Ule, .dst = c_ule, .lhs = v_one, .rhs = v_one});
    const uint16_t c_uge = p.new_vreg(false);
    p.emit(MachInst{
        .op = MachOp::CmpI64, .cond = CondCode::Uge, .dst = c_uge, .lhs = v_neg1, .rhs = v_neg1});
    const uint16_t c_sum = p.bin_i64(
        MachOp::AddI64,
        p.bin_i64(MachOp::AddI64, c_ugt, c_ult),
        p.bin_i64(MachOp::AddI64, c_ule, c_uge));

    const uint16_t v_chunk = p.and_imm(v_val, -4194304);
    const uint16_t v_off = p.and_imm(v_val, 0x3FFFFF);
    const uint16_t v_card = p.sh_imm(ShiftKind::ShrU, v_off, 9);
    const uint16_t v_shl = p.sh_imm(ShiftKind::Shl, v_one, 4);
    const uint16_t v_sar = p.sh_imm(ShiftKind::Sar, p.imm_i64(-32), 2); // -8
    const uint16_t v_shru = p.sh_imm(ShiftKind::ShrU, v_neg1, 60);      // 15

    const uint16_t v_bit = p.and_imm(p.sh_imm(ShiftKind::ShrU, v_val, 5), 1);
    const uint16_t l_bit1 = p.new_label();
    const uint16_t l_bit_done = p.new_label();
    const uint16_t v_bt_res = p.imm_i64(0);
    p.emit(MachInst{.op = MachOp::BranchNonZero, .lhs = v_bit, .target_label = l_bit1});
    p.jmp(l_bit_done);
    p.mark(l_bit1);
    p.emit(MachInst{.op = MachOp::MovImm64, .dst = v_bt_res, .imm64 = 100});
    p.mark(l_bit_done);

    const uint16_t v_u16 = p.ld_u16(v_u16p, 2);
    const uint16_t v_card_ptr = p.bin_i64(MachOp::AddI64, v_cards, p.and_imm(v_card, 63));
    p.emit(MachInst{.op = MachOp::StoreU8, .lhs = v_card_ptr, .rhs = v_one, .imm32 = 0});
    p.emit(MachInst{.op = MachOp::StoreU8, .lhs = v_cards, .rhs = p.imm_i64(0x5A), .imm32 = 3});

    const uint16_t v_old = p.ld_i64(v_slot, 8);
    p.st_i64(v_slot, 8, p.add_imm(v_old, 7));

    uint16_t acc = p.bin_i64(MachOp::AddI64, c_sum, v_u16);
    acc = p.bin_i64(MachOp::AddI64, acc, v_shl);
    acc = p.bin_i64(MachOp::AddI64, acc, v_sar);
    acc = p.bin_i64(MachOp::AddI64, acc, v_shru);
    acc = p.bin_i64(MachOp::AddI64, acc, v_bt_res);
    acc = p.bin_i64(MachOp::AddI64, acc, v_old);
    acc = p.bin_i64(MachOp::AddI64, acc, v_tls_val);
    acc = p.bin_i64(MachOp::AddI64, acc, p.sh_imm(ShiftKind::ShrU, v_chunk, 22));
    p.emit(MachInst{.op = MachOp::RetI64, .lhs = acc});
    return p;
}

MachProgram build_twelve_arg_caller(CompileArena& arena) {
    MachProgram p(arena);
    p.num_params = 0;
    const uint16_t c12 =
        p.add_const_u64(reinterpret_cast<uint64_t>(&helper_twelve_args), "h12_args");
    const uint16_t res = p.new_vreg(false);
    const std::array<uint16_t, 12> args = {
        p.imm_i64(1), p.imm_i64(2), p.imm_i64(3), p.imm_i64(4), p.imm_i64(5),
        p.imm_i64(6), p.imm_i64(7), p.imm_i64(8), p.imm_i64(9), p.imm_i64(10),
        p.imm_f64(1.5), p.imm_f64(2.25)};
    p.emit(MachInst{.op = MachOp::CallConstPtrI64,
                    .num_call_args = 12,
                    .dst = res,
                    .const_idx = c12,
                    .call_arg_off = p.push_call_args(args)});
    p.emit(MachInst{.op = MachOp::RetI64, .lhs = res});
    return p;
}

void test_compile_arena_contracts() {
    static_assert(std::is_trivially_destructible_v<CompileArena>,
                  "CompileArena must be trivially destructible");
    static_assert(std::is_trivially_destructible_v<MachProgram>,
                  "MachProgram must be trivially destructible");
    static_assert(!std::is_copy_constructible_v<ExecutableCode>,
                  "ExecutableCode must be move-only");
    static_assert(!std::is_copy_assignable_v<ExecutableCode>,
                  "ExecutableCode must be move-only");
    static_assert(std::is_nothrow_move_constructible_v<ExecutableCode>);
    static_assert(std::is_nothrow_move_assignable_v<ExecutableCode>);

    {
        dct8::lexical_scope scope;
        CompileArena arena(scope, 256);
        V16_CHECK(!arena.oom());
        V16_CHECK(arena.alloc_bytes(0, 64) == nullptr);
        V16_CHECK(!arena.oom());
        V16_CHECK(arena.bytes_used() == 0);

        void* p0 = arena.alloc_bytes(32, 64);
        V16_CHECK(p0 != nullptr && !arena.oom() && arena.bytes_used() == 64);

        V16_CHECK(arena.alloc_bytes(std::numeric_limits<size_t>::max(), 64) == nullptr);
        V16_CHECK(arena.oom());
        V16_CHECK(arena.alloc_bytes(8, 8) == nullptr);
    }
    {
        dct8::lexical_scope scope;
        CompileArena arena(scope, 1024);
        V16_CHECK(arena.alloc_bytes(16, 0) == nullptr && arena.oom());
    }
    {
        dct8::lexical_scope scope;
        CompileArena arena(scope, 1024);
        V16_CHECK(arena.alloc_bytes(16, 3) == nullptr && arena.oom());
    }
    {
        dct8::lexical_scope scope;
        CompileArena arena(scope, 64);
        V16_CHECK(arena.alloc_bytes(64, 128) == nullptr && arena.oom());
    }

    {
        dct8::lexical_scope scope;
        CompileArena arena(scope, 4096);
        ArenaVec<int32_t> v(arena);
        for (int32_t i = 0; i < 20; ++i) V16_CHECK(v.push_back(i));
        V16_CHECK(v.size() == 20);
        const size_t used_before = arena.bytes_used();
        V16_CHECK(v.resize(5, 99));
        V16_CHECK(v.size() == 5 && v[4] == 4 && arena.bytes_used() == used_before);
        V16_CHECK(v.resize(8, 77));
        V16_CHECK(v.size() == 8 && v[5] == 77 && v[7] == 77);
        const int32_t ins[2] = {100, 200};
        V16_CHECK(v.insert_at(1, ins));
        V16_CHECK(v.size() == 10 && v[0] == 0 && v[1] == 100 && v[2] == 200 && v[3] == 1);
        V16_CHECK(v.append(ins, 2));
        V16_CHECK(v.size() == 12 && v[10] == 100 && v[11] == 200);
        V16_CHECK(!v.reserve(std::numeric_limits<size_t>::max()) && arena.oom());
    }

    {
        dct8::lexical_scope scope;
        CompileArena arena(scope, 8192);
        ArenaHashMap<std::string_view, int> sm(arena);
        V16_CHECK(sm.insert("alpha", 1));
        V16_CHECK(sm.insert("beta", 2));
        V16_CHECK(sm.insert("alpha", 42));
        V16_CHECK(sm.size() == 2);
        V16_CHECK(sm.find("alpha") && *sm.find("alpha") == 42);
        V16_CHECK(sm.find("beta") && *sm.find("beta") == 2);
        V16_CHECK(sm.find("gamma") == nullptr);

        ArenaHashMap<uint64_t, uint64_t> im(arena);
        for (uint64_t k = 0; k < 40; ++k) V16_CHECK(im.insert(k * 13u + 7u, k * k));
        V16_CHECK(im.size() == 40);
        uint64_t sum_v = 0;
        im.for_each([&](const uint64_t& k, const uint64_t& val) {
            V16_CHECK(im.find(k) && *im.find(k) == val);
            sum_v += val;
        });
        V16_CHECK(sum_v == 20540u);

        ArenaHashSet<void*> ps(arena);
        int a = 0;
        int b = 0;
        V16_CHECK(ps.insert(&a) && ps.insert(&b) && ps.insert(&a));
        V16_CHECK(ps.size() == 2 && ps.contains(&a) && ps.contains(&b));
    }

    {
        dct8::lexical_scope scope;
        CompileArena tiny(scope, 0);
        MachProgram mp(tiny);
        V16_CHECK(mp.new_vreg(false) == kInvalidVReg);
        V16_CHECK(mp.num_vregs == 0 && tiny.oom());

        CompiledArtifact malformed{};
        malformed.entry_offset = 128;
        V16_CHECK(malformed.code_size() == 0 && malformed.code_bytes() == nullptr);
    }

    {
        dct8::lexical_scope scope;
        CompileArena arena(scope);
        MachProgram lp = build_loop_sum_program(arena);
        CompiledArtifact art = compile_mach_program(lp, host_arch(), nullptr);
        ExecutableCode e1 = mat1(art, "move_test");
        V16_CHECK(e1.valid() && e1.entry_count() == 1);
        ExecutableCode e2(std::move(e1));
        V16_CHECK(!e1.valid() && e1.entry_count() == 0 && e1.entry_as<void*>(0) == nullptr);
        V16_CHECK(e2.valid() && e2.entry_count() == 1);
        ExecutableCode e3;
        e3 = std::move(e2);
        V16_CHECK(!e2.valid() && e2.entry_count() == 0 && e2.entry_as<void*>(0) == nullptr);
        int64_t ref = 0;
        for (int64_t i = 0; i < 10; ++i) ref += (i * 3) ^ (i >> 1);
        V16_CHECK(e3.valid() && e3.entry_as<int64_t (*)(int64_t)>()(10) == ref);
    }

    std::printf("  [OK] CompileArena / ArenaVec / ArenaHashMap / ExecutableCode passed!\n");
}

void test_deterministic_oom_sweep() {
    const VecStep soft_clip[] = {
        {VecOp::BcastF64, 0, 0, 0}, {VecOp::LoadF64, 1, 0, 0}, {VecOp::BcastF64, 2, 0, 0},
        {VecOp::FmaF64, 0, 1, 2},   {VecOp::BcastF64, 1, 0, 0}, {VecOp::MaxF64, 0, 0, 1},
        {VecOp::BcastF64, 1, 0, 0}, {VecOp::MinF64, 0, 0, 1},  {VecOp::StoreF64, 0, 0, 0},
    };
    const VecStep cov_red[] = {
        {VecOp::LoadF64, 1, 0, 0}, {VecOp::BcastF64, 2, 0, 0}, {VecOp::SubF64, 1, 1, 2},
        {VecOp::LoadF64, 2, 0, 0}, {VecOp::BcastF64, 3, 0, 0}, {VecOp::SubF64, 2, 2, 3},
        {VecOp::FmaF64, 0, 1, 2},
    };

    size_t oom_hits = 0;
    size_t ok_hits = 0;
    for (size_t budget = 0; budget <= 8192; budget += 64) {
        for (TargetArch arch : {TargetArch::ARM64, TargetArch::X86_64}) {
            auto run_one = [&](auto builder) {
                dct8::lexical_scope scope;
                CompileArena arena(scope, budget);
                MachProgram prog = builder(arena);
                CompiledArtifact art = compile_mach_program(prog, arch, nullptr);
                if (art.ok()) {
                    V16_CHECK(!arena.oom());
                    V16_CHECK(art.code_size() > 0);
                    ++ok_hits;
                } else {
                    V16_CHECK(art.error != nullptr && art.raw_buffer.empty());
                    ++oom_hits;
                }
            };
            run_one(build_loop_sum_program);
            run_one(build_full_fp_cold_and_6arg_program);
            run_one(build_recursive_fib_program);
            run_one(build_v2_extensions_program);
            run_one(build_twelve_arg_caller);
        }
    }

    if (host_simd_witness().can_splice_f64()) {
        for (size_t budget = 0; budget <= 2048; budget += 32) {
            dct8::lexical_scope scope;
            CompileArena arena(scope, budget);
            CompiledArtifact a1 = splice_vec_loop(arena, soft_clip, host_arch());
            if (!a1.ok()) V16_CHECK(a1.error != nullptr && a1.raw_buffer.empty());
            dct8::lexical_scope scope2;
            CompileArena arena2(scope2, budget);
            CompiledArtifact a2 = splice_vec_reduce_f64(arena2, cov_red, host_arch());
            if (!a2.ok()) V16_CHECK(a2.error != nullptr && a2.raw_buffer.empty());
        }
    }
    V16_CHECK(oom_hits > 0 && ok_hits > 0);
    std::printf("  [OK] Deterministic OOM sweep (0..8192B): oom_rejects=%zu ok=%zu\n",
                oom_hits, ok_hits);
}

void test_production_zero_malloc() {
    {
        dct8::lexical_scope warm_scope;
        CompileArena warm_arena(warm_scope);
        MachProgram wp = build_loop_sum_program(warm_arena);
        CompiledArtifact wart = compile_mach_program(wp, host_arch(), nullptr);
        ExecutableCode we = mat1(wart, "warm_slab");
        V16_CHECK(we.valid());
    }

    const VecStep soft_clip[] = {
        {VecOp::BcastF64, 0, 0, 0}, {VecOp::LoadF64, 1, 0, 0}, {VecOp::BcastF64, 2, 0, 0},
        {VecOp::FmaF64, 0, 1, 2},   {VecOp::BcastF64, 1, 0, 0}, {VecOp::MaxF64, 0, 0, 1},
        {VecOp::BcastF64, 1, 0, 0}, {VecOp::MinF64, 0, 0, 1},  {VecOp::StoreF64, 0, 0, 0},
    };
    const VecStep cov_red[] = {
        {VecOp::LoadF64, 1, 0, 0}, {VecOp::BcastF64, 2, 0, 0}, {VecOp::SubF64, 1, 1, 2},
        {VecOp::LoadF64, 2, 0, 0}, {VecOp::BcastF64, 3, 0, 0}, {VecOp::SubF64, 2, 2, 3},
        {VecOp::FmaF64, 0, 1, 2},
    };

#if !defined(V16_TEST_HAS_ASAN)
    {
        void* (*volatile fn_malloc)(size_t) = &std::malloc;
        void* (*volatile fn_calloc)(size_t, size_t) = &std::calloc;
        void* (*volatile fn_realloc)(void*, size_t) = &std::realloc;
        int (*volatile fn_pmemalign)(void**, size_t, size_t) = &posix_memalign;
        void (*volatile fn_free)(void*) = &std::free;
        volatile uintptr_t sink = 0;

        ScopedHeapAllocTracker tracker;
        void* p_m = fn_malloc(64);
        sink = reinterpret_cast<uintptr_t>(p_m);
        V16_CHECK(sink != 0 && g_heap_alloc_count >= 1);
        const uint64_t after_m = g_heap_alloc_count;

        void* p_r = fn_realloc(p_m, 256);
        sink = reinterpret_cast<uintptr_t>(p_r);
        V16_CHECK(sink != 0 && g_heap_alloc_count > after_m);
        const uint64_t after_r = g_heap_alloc_count;

        void* p_c = fn_calloc(8, 16);
        sink = reinterpret_cast<uintptr_t>(p_c);
        V16_CHECK(sink != 0 && g_heap_alloc_count > after_r);
        const uint64_t after_c = g_heap_alloc_count;

        void* p_a = nullptr;
        V16_CHECK(fn_pmemalign(&p_a, 64, 128) == 0);
        sink = reinterpret_cast<uintptr_t>(p_a);
        V16_CHECK(sink != 0 && g_heap_alloc_count > after_c);
        const uint64_t after_a = g_heap_alloc_count;

        fn_free(p_r);
        fn_free(p_c);
        fn_free(p_a);
        V16_CHECK(g_heap_alloc_count == after_a);

        int* p_n = new int(42);
        sink = reinterpret_cast<uintptr_t>(p_n);
        V16_CHECK(sink != 0 && g_heap_alloc_count > after_a);
        delete p_n;
    }

    uint64_t allocs = 0;
#endif
    int64_t bundle_res = 0;
    {
#if !defined(V16_TEST_HAS_ASAN)
        ScopedHeapAllocTracker tracker;
#endif
        {
            dct8::lexical_scope scope;
            CompileArena arena(scope);

            MachProgram lp = build_loop_sum_program(arena);
            MachProgram fp = build_full_fp_cold_and_6arg_program(arena);
            MachProgram fib = build_recursive_fib_program(arena);
            MachProgram v2 = build_v2_extensions_program(arena);
            MachProgram a12 = build_twelve_arg_caller(arena);

            for (TargetArch arch : {TargetArch::ARM64, TargetArch::X86_64}) {
                V16_CHECK(compile_mach_program(lp, arch, nullptr).ok());
                V16_CHECK(compile_mach_program(fp, arch, nullptr).ok());
                V16_CHECK(compile_mach_program(fib, arch, nullptr).ok());
                V16_CHECK(compile_mach_program(v2, arch, nullptr).ok());
                V16_CHECK(compile_mach_program(a12, arch, nullptr).ok());
            }
            if (host_simd_witness().can_splice_f64()) {
                V16_CHECK(splice_vec_loop(arena, soft_clip, host_arch()).ok());
                V16_CHECK(splice_vec_reduce_f64(arena, cov_red, host_arch()).ok());
            }

            // 4-entry bundle materialized into warm slab with 0 heap allocs!
            MachProgram b3(arena);
            b3.num_params = 1;
            const uint16_t p3 = b3.new_vreg(false);
            b3.emit(MachInst{.op = MachOp::RetI64, .lhs = b3.add_imm(p3, 5)});

            MachProgram b2(arena);
            b2.num_params = 1;
            const uint16_t p2 = b2.new_vreg(false);
            const uint16_t r3 = b2.new_vreg(false);
            const uint16_t a3_arr[1] = {p2};
            b2.emit_call_bundle(3, RetKind::I64, r3, a3_arr);
            b2.emit(MachInst{.op = MachOp::RetI64, .lhs = b2.add_imm(r3, 10)});

            MachProgram b1(arena);
            b1.num_params = 1;
            const uint16_t p1 = b1.new_vreg(false);
            const uint16_t r2 = b1.new_vreg(false);
            const uint16_t a2_arr[1] = {p1};
            b1.emit_call_bundle(2, RetKind::I64, r2, a2_arr);
            b1.emit(MachInst{.op = MachOp::RetI64, .lhs = b1.add_imm(r2, 20)});

            MachProgram b0(arena);
            b0.num_params = 1;
            const uint16_t p0 = b0.new_vreg(false);
            const uint16_t r1 = b0.new_vreg(false);
            const uint16_t a1_arr[1] = {p0};
            b0.emit_call_bundle(1, RetKind::I64, r1, a1_arr);
            b0.emit(MachInst{.op = MachOp::RetI64, .lhs = b0.add_imm(r1, 30)});

            const CompiledArtifact art0 = compile_mach_program(b0, host_arch(), nullptr);
            const CompiledArtifact art1 = compile_mach_program(b1, host_arch(), nullptr);
            const CompiledArtifact art2 = compile_mach_program(b2, host_arch(), nullptr);
            const CompiledArtifact art3 = compile_mach_program(b3, host_arch(), nullptr);
            const CodeEntrySpec specs[4] = {
                {&art0, "z0"}, {&art1, "z1"}, {&art2, "z2"}, {&art3, "z3"}};
            ExecutableCode bundle = materialize(specs);
            V16_CHECK(bundle.valid() && bundle.entry_count() == 4);
            bundle_res = bundle.entry_as<int64_t (*)(int64_t)>(0)(7);
        }
#if !defined(V16_TEST_HAS_ASAN)
        allocs = g_heap_alloc_count;
#endif
    }
#if !defined(V16_TEST_HAS_ASAN)
    V16_CHECK(allocs == 0);
#endif
    V16_CHECK(bundle_res == 72);
#if !defined(V16_TEST_HAS_ASAN)
    std::printf(
        "  [OK] Production zero-malloc passed: 0 heap allocs across 10 compiles + 4-entry!\n");
#else
    std::printf("  [OK] Production compile + 4-entry bundle verified under ASan!\n");
#endif
}

void test_bundle_contracts() {
    static_assert(ExecutableCode::kMaxEntries == 4u,
                  "ExecutableCode::kMaxEntries must stay fixed at 4 inline entries");
    dct8::lexical_scope scope;
    CompileArena arena(scope);

    // Entry 1 (Void): writes (a + b) to *out_ptr and returns 0 via RetI64
    MachProgram p_void(arena);
    p_void.ret_kind = RetKind::Void;
    p_void.num_params = 3; // (int64_t* out_ptr, int64_t a, int64_t b)
    const uint16_t vp_out = p_void.new_vreg(false);
    const uint16_t vp_a = p_void.new_vreg(false);
    const uint16_t vp_b = p_void.new_vreg(false);
    p_void.st_i64(vp_out, 0, p_void.bin_i64(MachOp::AddI64, vp_a, vp_b));
    p_void.emit(MachInst{.op = MachOp::RetI64, .lhs = p_void.imm_i64(0)});

    // Entry 2 (F64): returns x * 2.5 + 1.25
    MachProgram p_f64(arena);
    p_f64.ret_kind = RetKind::F64;
    p_f64.num_params = 1;
    const uint16_t px = p_f64.new_vreg(true);
    const uint16_t fx_res = p_f64.bin_f64(
        MachOp::AddF64, p_f64.bin_f64(MachOp::MulF64, px, p_f64.imm_f64(2.5)), p_f64.imm_f64(1.25));
    p_f64.emit(MachInst{.op = MachOp::RetF64, .lhs = fx_res});

    // Entry 3 (I64): 10-param sum (exercises incoming stack params on both ARM64 and x86_64!)
    MachProgram p_ten(arena);
    p_ten.num_params = 10;
    std::array<uint16_t, 10> t_params{};
    for (size_t k = 0; k < 10; ++k) t_params[k] = p_ten.new_vreg(false);
    uint16_t t_acc = t_params[0];
    for (size_t k = 1; k < 10; ++k) {
        t_acc = p_ten.bin_i64(MachOp::AddI64, t_acc, t_params[k]);
    }
    p_ten.emit(MachInst{.op = MachOp::RetI64, .lhs = t_acc});

    // Entry 0: calls Entry 1 (Void), Entry 2 (F64), and Entry 3 (I64, 10 args)
    MachProgram p_entry(arena);
    p_entry.num_params = 3; // (int64_t a, int64_t b, double x)
    const FrameSlot slot = p_entry.alloc_slot(8);
    const uint16_t ea = p_entry.new_vreg(false);
    const uint16_t eb = p_entry.new_vreg(false);
    const uint16_t ex = p_entry.new_vreg(true);
    const uint16_t sp = p_entry.slot_addr(slot, 0);
    const std::array<uint16_t, 3> a1 = {sp, ea, eb};
    p_entry.emit_call_bundle(1, RetKind::Void, kInvalidVReg, a1);
    const uint16_t r_sum = p_entry.ld_i64(sp, 0);

    const uint16_t r_fval = p_entry.new_vreg(true);
    const std::array<uint16_t, 1> a2 = {ex};
    p_entry.emit_call_bundle(2, RetKind::F64, r_fval, a2);

    const uint16_t r_ten = p_entry.new_vreg(false);
    const std::array<uint16_t, 10> a3 = {
        p_entry.imm_i64(1), p_entry.imm_i64(2), p_entry.imm_i64(3), p_entry.imm_i64(4),
        p_entry.imm_i64(5), p_entry.imm_i64(6), p_entry.imm_i64(7), p_entry.imm_i64(8),
        p_entry.imm_i64(9), p_entry.imm_i64(10)};
    p_entry.emit_call_bundle(3, RetKind::I64, r_ten, a3);

    const uint16_t fbits = p_entry.new_vreg(false);
    p_entry.emit(MachInst{.op = MachOp::BitcastF64ToI64, .dst = fbits, .lhs = r_fval});
    const uint16_t tot =
        p_entry.bin_i64(MachOp::XorI64, p_entry.bin_i64(MachOp::AddI64, r_sum, r_ten), fbits);
    p_entry.emit(MachInst{.op = MachOp::RetI64, .lhs = tot});

    for (TargetArch arch : {TargetArch::ARM64, TargetArch::X86_64}) {
        for (const MachProgram* mp : {&p_entry, &p_void, &p_f64, &p_ten}) {
            InspectArtifact ins;
            CompiledArtifact a = compile_mach_program(*mp, arch, &ins);
            check_no_nops(a, ins);
        }
    }

    const CompiledArtifact art0 = compile_mach_program(p_entry, host_arch(), nullptr);
    const CompiledArtifact art1 = compile_mach_program(p_void, host_arch(), nullptr);
    const CompiledArtifact art2 = compile_mach_program(p_f64, host_arch(), nullptr);
    const CompiledArtifact art3 = compile_mach_program(p_ten, host_arch(), nullptr);

    // Reject verifier target_idx >= kMaxBundleEntries, empty span, OOB target_idx, and >4 entries!
    {
        MachProgram p_bad_idx(arena);
        const uint16_t r_bad = p_bad_idx.new_vreg(false);
        p_bad_idx.emit_call_bundle(kMaxBundleEntries, RetKind::I64, r_bad, {});
        p_bad_idx.emit(MachInst{.op = MachOp::RetI64, .lhs = r_bad});
        const CompiledArtifact bad_ver = compile_mach_program(p_bad_idx, host_arch(), nullptr);
        V16_CHECK(!bad_ver.ok() &&
                  std::string_view(bad_ver.error).find("VERIFY_BUNDLE_CALL_INVALID") !=
                      std::string_view::npos);

        V16_CHECK(!materialize(std::span<const CodeEntrySpec>{}).valid());
        const CodeEntrySpec oob_specs[2] = {{&art0, "entry0"}, {&art1, "entry1"}};
        ExecutableCode bad_oob = materialize(oob_specs);
        V16_CHECK(!bad_oob.valid() && bad_oob.entry_count() == 0);

        const CodeEntrySpec too_many[5] = {
            {&art3, "e0"}, {&art3, "e1"}, {&art3, "e2"}, {&art3, "e3"}, {&art3, "e4"}};
        ExecutableCode bad_5 = materialize(too_many);
        V16_CHECK(!bad_5.valid() && bad_5.entry_count() == 0);
    }

    const CodeEntrySpec specs[4] = {
        {&art0, "bundle_entry"},
        {&art1, "bundle_void"},
        {&art2, "bundle_f64"},
        {&art3, "bundle_ten"},
    };
    ExecutableCode code = materialize(specs);
    V16_CHECK(code.valid());
    V16_CHECK(code.entry_count() == 4);
    V16_CHECK(code.entry_as<void*>(4) == nullptr);
    for (uint8_t i = 0; i < 4; ++i) {
        V16_CHECK((reinterpret_cast<uintptr_t>(code.entry_as<void*>(i)) & 63u) == 0);
    }

    using Entry0Fn = int64_t (*)(int64_t, int64_t, double);
    const int64_t exp =
        static_cast<int64_t>(static_cast<uint64_t>((30 + 12) + 55) ^
                             std::bit_cast<uint64_t>(4.0 * 2.5 + 1.25));
    V16_CHECK(code.entry_as<Entry0Fn>(0)(30, 12, 4.0) == exp);
    std::printf(
        "  [OK] ExecutableCode bundle (kMaxEntries=4, 64B-aligned, OOB/>4 reject) passed!\n");
}

void test_tile_kernels() {
    const auto& tk = tile_kernels();
    V16_CHECK(tk.gather_typed_f64 != nullptr);
    V16_CHECK(tk.scale_bias_f64 != nullptr);
    V16_CHECK(tk.sum_f64 != nullptr);
    V16_CHECK(tk.dot_f64 != nullptr);
    std::printf("  [OK] Highway TileKernelTable active SIMD target: %s\n", tk.target_name);

    const std::vector<size_t> lens = {0, 1, 3, 7, 16, 33, 1024, 1025, 2500};
    for (size_t n : lens) {
        std::vector<double> a(n);
        std::vector<double> b(n);
        std::vector<double> sb(n);
        double ref_sum = 0.0;
        double ref_dot = 0.0;
        for (size_t i = 0; i < n; ++i) {
            a[i] = static_cast<double>(static_cast<int64_t>(i % 97u) - 48) * 0.25;
            b[i] = static_cast<double>(static_cast<int64_t>((i * 7u) % 83u) - 41) * 0.5;
            ref_sum += a[i];
            ref_dot += a[i] * b[i];
        }
        tk.scale_bias_f64(sb.data(), a.data(), 1.5, -0.75, n);
        for (size_t i = 0; i < n; ++i) {
            V16_CHECK(std::abs(sb[i] - (a[i] * 1.5 - 0.75)) < 1e-12);
        }
        V16_CHECK(std::abs(tk.sum_f64(a.data(), n) - ref_sum) <=
                  1e-9 * static_cast<double>(n + 1u));
        V16_CHECK(std::abs(tk.dot_f64(a.data(), b.data(), n) - ref_dot) <=
                  1e-8 * static_cast<double>(n + 1u));
    }

    // Language-neutral gather_typed_f64 across GIL-like (8, 16) and 3.15t-like (24, 32) layouts!
    {
        struct FakeGilFloat {
            uint64_t rc;
            uintptr_t tp;
            double val;
        };
        struct FakeFtFloat {
            uint64_t pad[3];
            uintptr_t tp;
            double val;
        };
        constexpr uintptr_t kTypeTag = 0xDEADBEEF1234ULL;
        constexpr size_t kCount = 17;
        FakeGilFloat g_objs[kCount];
        FakeFtFloat ft_objs[kCount];
        void* g_ptrs[kCount];
        void* ft_ptrs[kCount];
        double dst[kCount]{};
        for (size_t i = 0; i < kCount; ++i) {
            g_objs[i] = {1, kTypeTag, static_cast<double>(i) * 1.25 - 3.0};
            ft_objs[i] = {{0, 0, 0}, kTypeTag, static_cast<double>(i) * -2.5 + 7.0};
            g_ptrs[i] = &g_objs[i];
            ft_ptrs[i] = &ft_objs[i];
        }
        V16_CHECK(tk.gather_typed_f64(g_ptrs,
                                      offsetof(FakeGilFloat, tp),
                                      kTypeTag,
                                      offsetof(FakeGilFloat, val),
                                      dst,
                                      kCount));
        for (size_t i = 0; i < kCount; ++i) V16_CHECK(dst[i] == g_objs[i].val);
        V16_CHECK(tk.gather_typed_f64(
            ft_ptrs, offsetof(FakeFtFloat, tp), kTypeTag, offsetof(FakeFtFloat, val), dst, kCount));
        for (size_t i = 0; i < kCount; ++i) V16_CHECK(dst[i] == ft_objs[i].val);
        ft_objs[11].tp = kTypeTag + 1;
        V16_CHECK(!tk.gather_typed_f64(
            ft_ptrs, offsetof(FakeFtFloat, tp), kTypeTag, offsetof(FakeFtFloat, val), dst, kCount));
    }
    std::printf(
        "  [OK] TileKernelTable (sum_f64, dot_f64, scale_bias_f64, gather_typed_f64) passed!\n");
}

void test_multithread_wx() {
    dct8::lexical_scope scope;
    CompileArena arena(scope);
    MachProgram prog = build_loop_sum_program(arena);
    const CompiledArtifact art = compile_mach_program(prog, host_arch(), nullptr);
    V16_CHECK(art.ok());
    ExecutableCode shared_code = mat1(art, "wx_shared_loop");
    V16_CHECK(shared_code.valid());
    auto shared_fn = shared_code.entry_as<int64_t (*)(int64_t)>();
    int64_t ref_sum = 0;
    for (int64_t i = 0; i < 200; ++i) ref_sum += (i * 3) ^ (i >> 1);

    std::atomic<bool> start{false};
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&]() {
            while (!start.load(std::memory_order_acquire)) std::this_thread::yield();
            for (int iter = 0; iter < 32; ++iter) {
                V16_CHECK(shared_fn(200) == ref_sum);
                ExecutableCode fresh = mat1(art, "wx_concurrent");
                V16_CHECK(fresh.valid());
                V16_CHECK(fresh.entry_as<int64_t (*)(int64_t)>()(200) == ref_sum);
            }
        });
    }
    start.store(true, std::memory_order_release);
    for (auto& th : threads) th.join();
    std::printf("  [OK] Multi-threaded W^X concurrent materialization & execution passed!\n");
}

struct SplitMix64 {
    uint64_t state;
    explicit constexpr SplitMix64(uint64_t seed) noexcept : state(seed) {}
    uint64_t next() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31u);
    }
    uint32_t range(uint32_t n) noexcept { return static_cast<uint32_t>(next() % n); }
    int32_t signed_range(int32_t lo, int32_t hi) noexcept {
        return lo + static_cast<int32_t>(next() % static_cast<uint64_t>(hi - lo + 1));
    }
};

void test_mach_ops_def_and_vreg_bank_contracts() {
    static_assert(K_MACH_OP_COUNT == 71u,
                  "Expected 71 MachOps (59 scalar + 12 64-bit Vec*) in mach_ops.def");
    static_assert(mach_op_name(MachOp::MovImm64) == "MovImm64");
    static_assert(mach_op_name(MachOp::CallBundleEntry) == "CallBundleEntry");
    static_assert(mach_op_name(MachOp::VecFma) == "VecFma");
    static_assert(mach_op_name(MachOp::VecReduceAdd) == "VecReduceAdd");
    static_assert(mach_op_name(static_cast<MachOp>(250)) == "<invalid>");
    static_assert(simd_vec_bytes(SimdMode::None) == 0u);
    static_assert(simd_vec_bytes(SimdMode::Neon128) == 16u);
    static_assert(simd_vec_bytes(SimdMode::Sse2_128) == 16u);
    static_assert(simd_vec_bytes(SimdMode::Avx2_256) == 32u);
    static_assert(vec_elem_bytes(VecElem::I64) == 8u);
    static_assert(vec_elem_bytes(VecElem::F64) == 8u);
    static_assert(K_MACH_OP_TABLE[static_cast<uint8_t>(MachOp::VecFma)].flags ==
                  (mach_op_flags::COALESCE_AUX | mach_op_flags::SIMD_OP));
    static_assert(K_MACH_OP_TABLE[static_cast<uint8_t>(MachOp::AddI64Ovf)].flags ==
                  (mach_op_flags::BRANCH | mach_op_flags::TWO_ADDR_X64));
    static_assert(K_MACH_OP_TABLE[static_cast<uint8_t>(MachOp::CallConstPtrF64)].dst_bank ==
                  OpBank::Fpr64);
    static_assert(K_MACH_OP_TABLE[static_cast<uint8_t>(MachOp::SelectF64)].aux_bank ==
                  OpBank::Gpr64);
    static_assert(K_MACH_OP_TABLE[static_cast<uint8_t>(MachOp::CallBundleEntry)].flags ==
                  (mach_op_flags::CALL | mach_op_flags::CALL_WITH_ARGS));

    dct8::lexical_scope scope;
    CompileArena arena(scope);

    // 1. VRegBank allocation + MachProgram move rebinds `vreg_is_float` compatibility shim cleanly.
    {
        MachProgram p1(arena);
        const uint16_t g = p1.new_vreg(VRegBank::Gpr64);
        const uint16_t f = p1.new_vreg(VRegBank::Fpr64);
        const uint16_t v = p1.new_vreg(VRegBank::Vec);
        const uint16_t b0 = p1.new_vreg(false);
        const uint16_t b1 = p1.new_vreg(true);
        V16_CHECK(p1.vreg_bank(g) == VRegBank::Gpr64 && p1.vreg_bank(f) == VRegBank::Fpr64);
        V16_CHECK(p1.vreg_bank(v) == VRegBank::Vec);
        V16_CHECK(p1.vreg_bank(b0) == VRegBank::Gpr64 && p1.vreg_bank(b1) == VRegBank::Fpr64);

        MachProgram p2(std::move(p1));
        V16_CHECK(p2.vreg_banks.size() == 5u);
        V16_CHECK(p2.vreg_is_float.resize(2u));
        p2.num_vregs = 2u;
        V16_CHECK(p2.vreg_banks.size() == 2u && p2.vreg_bank(1u) == VRegBank::Fpr64);

        MachProgram p3(arena);
        p3 = std::move(p2);
        V16_CHECK(p3.vreg_is_float.resize(1u));
        p3.num_vregs = 1u;
        V16_CHECK(p3.vreg_banks.size() == 1u && p3.vreg_bank(0u) == VRegBank::Gpr64);
    }

    // 2. Deterministic verifier rejections for Vec bank misuse, OOB MachOp/VecElem, and FP gates.
    {
        MachProgram bad_vec_op(arena);
        const uint16_t v = bad_vec_op.new_vreg(VRegBank::Vec);
        bad_vec_op.emit(MachInst{.op = MachOp::RetI64, .lhs = v});
        const CompiledArtifact a1 = compile_mach_program(bad_vec_op, host_arch(), nullptr);
        V16_CHECK(!a1.ok() &&
                  std::string_view(a1.error).find("VERIFY_BANK_MISMATCH") !=
                      std::string_view::npos);

        MachProgram bad_vec_param(arena);
        bad_vec_param.num_params = 1;
        [[maybe_unused]] const uint16_t unused_vp = bad_vec_param.new_vreg(VRegBank::Vec);
        bad_vec_param.emit(MachInst{.op = MachOp::RetI64, .lhs = bad_vec_param.imm_i64(0)});
        const CompiledArtifact a2 = compile_mach_program(bad_vec_param, host_arch(), nullptr);
        V16_CHECK(!a2.ok() &&
                  std::string_view(a2.error).find("VERIFY_PARAM_BANK_INVALID") !=
                      std::string_view::npos);

        MachProgram bad_vec_arg(arena);
        const uint16_t vv = bad_vec_arg.new_vreg(VRegBank::Vec);
        const uint16_t ci =
            bad_vec_arg.add_const_u64(reinterpret_cast<uint64_t>(&dummy_cold_helper), "hlp");
        bad_vec_arg.emit(MachInst{.op = MachOp::CallConstPtrI64,
                                  .num_call_args = 1,
                                  .dst = bad_vec_arg.new_vreg(false),
                                  .const_idx = ci,
                                  .call_arg_off = bad_vec_arg.push_call_args({vv})});
        const CompiledArtifact a3 = compile_mach_program(bad_vec_arg, host_arch(), nullptr);
        V16_CHECK(!a3.ok() &&
                  std::string_view(a3.error).find("VERIFY_CALL_ARG_BANK") !=
                      std::string_view::npos);

        MachProgram bad_op(arena);
        bad_op.emit(MachInst{.op = static_cast<MachOp>(200u)});
        const CompiledArtifact a4 = compile_mach_program(bad_op, host_arch(), nullptr);
        V16_CHECK(!a4.ok() &&
                  std::string_view(a4.error).find("VERIFY_OP_OOB") != std::string_view::npos);

        MachProgram empty_p(arena);
        const CompiledArtifact a5 = compile_mach_program(empty_p, host_arch(), nullptr);
        V16_CHECK(!a5.ok() &&
                  std::string_view(a5.error).find("VERIFY_EMPTY_PROGRAM") !=
                      std::string_view::npos);

        MachProgram no_term(arena);
        [[maybe_unused]] const uint16_t unused_c = no_term.imm_i64(42);
        const CompiledArtifact a6 = compile_mach_program(no_term, host_arch(), nullptr);
        V16_CHECK(!a6.ok() &&
                  std::string_view(a6.error).find("VERIFY_MISSING_FINAL_TERM") !=
                      std::string_view::npos);

        auto make_vec_bin = [&](MachOp op, VecElem elem) {
            MachProgram vp(arena);
            const uint16_t z = vp.vec_splat(elem);
            [[maybe_unused]] const uint16_t r = vp.vec_bin(op, elem, z, z);
            vp.emit(MachInst{.op = MachOp::RetI64, .lhs = vp.imm_i64(0)});
            return vp;
        };

        // SimdMode::None rejects Vec*; arch mismatches rejected deterministically.
        {
            MachProgram vp = make_vec_bin(MachOp::VecAdd, VecElem::F64);
            const CompiledArtifact r =
                compile_mach_program(vp, host_arch(), CompileOptions{.simd_mode = SimdMode::None});
            V16_CHECK(!r.ok() &&
                      std::string_view(r.error).find("VERIFY_SIMD_MODE_NONE") !=
                          std::string_view::npos);
            const CompiledArtifact m1 = compile_mach_program(
                vp, TargetArch::X86_64, CompileOptions{.simd_mode = SimdMode::Neon128});
            V16_CHECK(!m1.ok() &&
                      std::string_view(m1.error).find("VERIFY_SIMD_MODE_ARCH_MISMATCH") !=
                          std::string_view::npos);
            const CompiledArtifact m2 = compile_mach_program(
                vp, TargetArch::ARM64, CompileOptions{.simd_mode = SimdMode::Avx2_256});
            V16_CHECK(!m2.ok() &&
                      std::string_view(m2.error).find("VERIFY_SIMD_MODE_ARCH_MISMATCH") !=
                          std::string_view::npos);
        }

        // OOB VecElem (> F64) rejected with VERIFY_VEC_ELEM_OOB!
        {
            MachProgram bad_elem(arena);
            const uint16_t r = bad_elem.new_vreg(VRegBank::Vec);
            bad_elem.emit(MachInst{.op = MachOp::VecSplat, .aux = 2u, .dst = r});
            bad_elem.emit(MachInst{.op = MachOp::RetI64, .lhs = bad_elem.imm_i64(0)});
            const CompiledArtifact res = compile_mach_program(
                bad_elem, TargetArch::ARM64, CompileOptions{.simd_mode = SimdMode::Neon128});
            V16_CHECK(!res.ok() &&
                      std::string_view(res.error).find("VERIFY_VEC_ELEM_OOB") !=
                          std::string_view::npos);
        }

        // VecMul, VecDiv, VecMin, VecMax strictly require VecElem::F64!
        for (MachOp fp_op : {MachOp::VecMul, MachOp::VecDiv, MachOp::VecMin, MachOp::VecMax}) {
            MachProgram vp = make_vec_bin(fp_op, VecElem::I64);
            const CompiledArtifact r_arm = compile_mach_program(
                vp, TargetArch::ARM64, CompileOptions{.simd_mode = SimdMode::Neon128});
            const CompiledArtifact r_x64 = compile_mach_program(
                vp, TargetArch::X86_64, CompileOptions{.simd_mode = SimdMode::Avx2_256});
            V16_CHECK(!r_arm.ok() &&
                      std::string_view(r_arm.error).find("VERIFY_VEC_FP_ELEM_INVALID") !=
                          std::string_view::npos);
            V16_CHECK(!r_x64.ok() &&
                      std::string_view(r_x64.error).find("VERIFY_VEC_FP_ELEM_INVALID") !=
                          std::string_view::npos);
        }

        // VecFma requires VecElem::F64, allow_fma = true, and non-Sse2_128!
        {
            MachProgram fma_p(arena);
            const uint16_t z = fma_p.vec_splat(VecElem::F64);
            [[maybe_unused]] const uint16_t r = fma_p.vec_fma(z, z, z);
            fma_p.emit(MachInst{.op = MachOp::RetI64, .lhs = fma_p.imm_i64(0)});
            V16_CHECK(!compile_mach_program(
                           fma_p,
                           TargetArch::ARM64,
                           CompileOptions{.simd_mode = SimdMode::Neon128, .allow_fma = false})
                           .ok());
            V16_CHECK(compile_mach_program(
                          fma_p,
                          TargetArch::ARM64,
                          CompileOptions{.simd_mode = SimdMode::Neon128, .allow_fma = true})
                          .ok());
            V16_CHECK(compile_mach_program(
                          fma_p,
                          TargetArch::X86_64,
                          CompileOptions{.simd_mode = SimdMode::Avx2_256, .allow_fma = true})
                          .ok());
            V16_CHECK(!compile_mach_program(
                           fma_p,
                           TargetArch::X86_64,
                           CompileOptions{.simd_mode = SimdMode::Sse2_128, .allow_fma = true})
                           .ok());

            MachProgram fma_i64(arena);
            const uint16_t zi = fma_i64.vec_splat(VecElem::I64);
            const uint16_t rf = fma_i64.new_vreg(VRegBank::Vec);
            fma_i64.emit(MachInst{.op = MachOp::VecFma,
                                  .aux = static_cast<uint8_t>(VecElem::I64),
                                  .dst = rf,
                                  .lhs = zi,
                                  .rhs = zi,
                                  .fn_vreg = zi});
            fma_i64.emit(MachInst{.op = MachOp::RetI64, .lhs = fma_i64.imm_i64(0)});
            const CompiledArtifact ri = compile_mach_program(
                fma_i64,
                TargetArch::ARM64,
                CompileOptions{.simd_mode = SimdMode::Neon128, .allow_fma = true});
            V16_CHECK(!ri.ok() &&
                      std::string_view(ri.error).find("VERIFY_VEC_FMA_ELEM_INVALID") !=
                          std::string_view::npos);
        }

        // VecReduceAdd(F64) strictly gated by allow_fp_reassoc
        {
            MachProgram red_p(arena);
            const uint16_t z = red_p.vec_splat(VecElem::F64);
            const uint16_t s = red_p.vec_reduce_add(VecElem::F64, z);
            red_p.emit(MachInst{.op = MachOp::RetF64, .lhs = s});
            V16_CHECK(
                !compile_mach_program(
                     red_p,
                     TargetArch::ARM64,
                     CompileOptions{.simd_mode = SimdMode::Neon128, .allow_fp_reassoc = false})
                     .ok());
            V16_CHECK(
                compile_mach_program(
                    red_p,
                    TargetArch::ARM64,
                    CompileOptions{.simd_mode = SimdMode::Neon128, .allow_fp_reassoc = true})
                    .ok());
        }

        // VecSplat bank checks (F64 requires Fpr64, I64 requires Gpr64)
        {
            MachProgram sp_bad1(arena);
            [[maybe_unused]] const uint16_t r1 =
                sp_bad1.vec_splat(VecElem::F64, sp_bad1.imm_i64(1));
            sp_bad1.emit(MachInst{.op = MachOp::RetI64, .lhs = sp_bad1.imm_i64(0)});
            V16_CHECK(!compile_mach_program(sp_bad1, host_arch(), nullptr).ok());

            MachProgram sp_bad2(arena);
            [[maybe_unused]] const uint16_t r2 =
                sp_bad2.vec_splat(VecElem::I64, sp_bad2.imm_f64(1.0));
            sp_bad2.emit(MachInst{.op = MachOp::RetI64, .lhs = sp_bad2.imm_i64(0)});
            V16_CHECK(!compile_mach_program(sp_bad2, host_arch(), nullptr).ok());
        }
    }

    std::printf("  [OK] mach_ops.def (%zu ops), K_MACH_OP_TABLE, and VRegBank contracts passed!\n",
                K_MACH_OP_COUNT);
}

void verify_dual_isa_zero_nop(const MachProgram& prog,
                              bool* saw_gpr_spill = nullptr,
                              bool* saw_fpr_spill = nullptr) {
    for (TargetArch arch : {TargetArch::ARM64, TargetArch::X86_64}) {
        InspectArtifact ins;
        const CompiledArtifact art = compile_mach_program(prog, arch, &ins);
        check_no_nops(art, ins);
        V16_CHECK(art.code_size() > 0u);
        if (saw_gpr_spill || saw_fpr_spill) {
            for (const auto& ra : ins.reg_alloc) {
                if (ra.spilled && ra.bank == VRegBank::Gpr64 && saw_gpr_spill) {
                    *saw_gpr_spill = true;
                }
                if (ra.spilled && ra.bank == VRegBank::Fpr64 && saw_fpr_spill) {
                    *saw_fpr_spill = true;
                }
            }
        }
    }
}

void test_mach_differential_oracle() {
    using test_oracle::OracleOptions;
    using test_oracle::OracleResult;
    using test_oracle::eval_mach_bundle_oracle;
    using test_oracle::eval_mach_program_oracle;

    std::array<uint64_t, K_MACH_OP_COUNT> op_hits{};
    const OracleOptions opts{&oracle_dispatch_ext_call, nullptr, 2'000'000u, 256u, &op_hits};
    size_t total_progs = 0;
    size_t total_runs = 0;

    auto assert_bits_eq = [](uint64_t jit_bits, uint64_t orc_bits) {
        V16_CHECK(std::memcmp(&jit_bits, &orc_bits, sizeof(uint64_t)) == 0);
    };

    // 0. Oracle parity on hand-written substrate programs.
    {
        dct8::lexical_scope scope;
        CompileArena arena(scope);

        MachProgram loop_p = build_loop_sum_program(arena);
        verify_dual_isa_zero_nop(loop_p);
        ExecutableCode e_loop = mat1(compile_mach_program(loop_p, host_arch(), nullptr), "orc_lp");
        V16_CHECK(e_loop.valid());
        for (int64_t n : {int64_t{0}, int64_t{1}, int64_t{37}, int64_t{500}}) {
            const uint64_t a[1] = {static_cast<uint64_t>(n)};
            const OracleResult orc = eval_mach_program_oracle(loop_p, a, opts);
            V16_CHECK(orc.ok && orc.ret_kind == RetKind::I64);
            const uint64_t jit =
                static_cast<uint64_t>(e_loop.entry_as<int64_t (*)(int64_t)>()(n));
            assert_bits_eq(jit, orc.val0);
            ++total_runs;
        }
        ++total_progs;

        MachProgram fp_p = build_full_fp_cold_and_6arg_program(arena);
        verify_dual_isa_zero_nop(fp_p);
        ExecutableCode e_fp = mat1(compile_mach_program(fp_p, host_arch(), nullptr), "orc_fp");
        V16_CHECK(e_fp.valid());
        double jit_arr[6] = {-4.0, 9.0, -16.0, 25.0, 1.0, 4.0};
        double orc_arr[6];
        std::memcpy(orc_arr, jit_arr, sizeof(jit_arr));
        const uint64_t fp_args[2] = {reinterpret_cast<uintptr_t>(orc_arr), 6ULL};
        const OracleResult orc_fp = eval_mach_program_oracle(fp_p, fp_args, opts);
        V16_CHECK(orc_fp.ok);
        const uint64_t jit_fp =
            static_cast<uint64_t>(e_fp.entry_as<int64_t (*)(double*, int64_t)>()(jit_arr, 6));
        assert_bits_eq(jit_fp, orc_fp.val0);
        V16_CHECK(std::memcmp(jit_arr, orc_arr, sizeof(jit_arr)) == 0);
        ++total_progs;
        ++total_runs;

        MachProgram fib_p = build_recursive_fib_program(arena);
        verify_dual_isa_zero_nop(fib_p);
        ExecutableCode e_fib = mat1(compile_mach_program(fib_p, host_arch(), nullptr), "orc_fib");
        const uint64_t fib_a[1] = {14ULL};
        const OracleResult orc_fib = eval_mach_program_oracle(fib_p, fib_a, opts);
        V16_CHECK(orc_fib.ok);
        assert_bits_eq(
            static_cast<uint64_t>(e_fib.entry_as<int64_t (*)(int64_t)>()(14)), orc_fib.val0);
        ++total_progs;
        ++total_runs;

        MachProgram v2_p = build_v2_extensions_program(arena);
        verify_dual_isa_zero_nop(v2_p);
        ExecutableCode e_v2 = mat1(compile_mach_program(v2_p, host_arch(), nullptr), "orc_v2");
        uint8_t j_cards[64]{};
        uint8_t o_cards[64]{};
        uint16_t u16s[4] = {0x1111, 0xFFFF, 0x2222, 0x3333};
        int64_t j_slot[16]{};
        int64_t o_slot[16]{};
        j_slot[1] = 1000;
        o_slot[1] = 1000;
        j_slot[8] = 777;
        o_slot[8] = 777;
        const uint64_t tval = (3ULL << 22u) | (19ULL << 9u) | (1ULL << 5u);
        const uint64_t v2_a[4] = {reinterpret_cast<uintptr_t>(o_cards),
                                  reinterpret_cast<uintptr_t>(u16s),
                                  reinterpret_cast<uintptr_t>(o_slot),
                                  tval};
        const OracleResult orc_v2 = eval_mach_program_oracle(v2_p, v2_a, opts);
        V16_CHECK(orc_v2.ok);
        const uint64_t jit_v2 = static_cast<uint64_t>(
            e_v2.entry_as<int64_t (*)(uint8_t*, uint16_t*, int64_t*, uint64_t)>()(
                j_cards, u16s, j_slot, tval));
        assert_bits_eq(jit_v2, orc_v2.val0);
        V16_CHECK(std::memcmp(j_cards, o_cards, sizeof(j_cards)) == 0);
        V16_CHECK(std::memcmp(j_slot, o_slot, sizeof(j_slot)) == 0);
        ++total_progs;
        ++total_runs;

        MachProgram a12_p = build_twelve_arg_caller(arena);
        verify_dual_isa_zero_nop(a12_p);
        ExecutableCode e_12 = mat1(compile_mach_program(a12_p, host_arch(), nullptr), "orc_12");
        const OracleResult orc_12 =
            eval_mach_program_oracle(a12_p, std::span<const uint64_t>{}, opts);
        V16_CHECK(orc_12.ok);
        assert_bits_eq(static_cast<uint64_t>(e_12.entry_as<int64_t (*)()>()()), orc_12.val0);
        ++total_progs;
        ++total_runs;
    }

    SplitMix64 rng(0x5631365F4F524143ULL);

    // Category A (40 seeded programs): Random DAG + Diamonds + Hot/Cold + StackSlots + Memory
    {
        constexpr size_t kCatA = 40;
        constexpr size_t kBufBytes = 256;
        for (size_t tc = 0; tc < kCatA; ++tc) {
            dct8::lexical_scope scope;
            CompileArena arena(scope);
            MachProgram p(arena);
            p.num_params = 5; // (uint8_t* buf, int64_t a, int64_t b, double x, double y)
            const uint16_t v_buf = p.new_vreg(VRegBank::Gpr64);
            const uint16_t v_a = p.new_vreg(VRegBank::Gpr64);
            const uint16_t v_b = p.new_vreg(VRegBank::Gpr64);
            const uint16_t v_x = p.new_vreg(VRegBank::Fpr64);
            const uint16_t v_y = p.new_vreg(VRegBank::Fpr64);

            const FrameSlot fslot = p.alloc_slot(32);
            FrameSlot arr_slot = p.begin_slot_array();
            [[maybe_unused]] const uint32_t s_i0 = p.push_slot_array(arr_slot);
            [[maybe_unused]] const uint32_t s_i1 = p.push_slot_array(arr_slot);

            std::vector<uint16_t> gpool = {
                v_a,
                v_b,
                p.imm_i64(rng.signed_range(-1000, 1000)),
                p.imm_i64(static_cast<int64_t>(rng.next())),
            };
            std::vector<uint16_t> fpool = {
                v_x,
                v_y,
                p.imm_f64(static_cast<double>(rng.signed_range(-50, 50)) * 0.25),
            };

            const uint16_t s0 = p.slot_addr(fslot, 0);
            const uint16_t s1 = p.slot_addr(arr_slot, 1);
            p.st_i64(s0, 0, gpool[0]);
            p.st_f64(s0, 8, fpool[0]);
            p.emit(MachInst{.op = MachOp::StoreI32, .lhs = s0, .rhs = gpool[1], .imm32 = 16});
            p.emit(MachInst{.op = MachOp::StoreU8, .lhs = s0, .rhs = gpool[2], .imm32 = 20});
            p.st_i64(s1, 0, gpool[3]);
            gpool.push_back(p.ld_i64(s0, 0));
            fpool.push_back(p.ld_f64(s0, 8));
            {
                const uint16_t lu32 = p.new_vreg(VRegBank::Gpr64);
                p.emit(MachInst{.op = MachOp::LoadU32, .dst = lu32, .lhs = s0, .imm32 = 16});
                const uint16_t ls32 = p.new_vreg(VRegBank::Gpr64);
                p.emit(MachInst{.op = MachOp::LoadS32, .dst = ls32, .lhs = s0, .imm32 = 16});
                const uint16_t lu8 = p.new_vreg(VRegBank::Gpr64);
                p.emit(MachInst{.op = MachOp::LoadU8, .dst = lu8, .lhs = s0, .imm32 = 20});
                const uint16_t lu16 = p.ld_u16(s0, 16);
                const uint16_t ls1 = p.ld_i64(s1, 0);
                gpool.push_back(p.bin_i64(MachOp::XorI64, lu32, ls32));
                gpool.push_back(
                    p.bin_i64(MachOp::AddI64, p.bin_i64(MachOp::OrI64, lu8, lu16), ls1));
            }

            const uint32_t steps = 12u + rng.range(10u);
            for (uint32_t s = 0; s < steps; ++s) {
                const uint16_t ga = gpool[rng.range(static_cast<uint32_t>(gpool.size()))];
                const uint16_t gb = gpool[rng.range(static_cast<uint32_t>(gpool.size()))];
                const uint16_t fa = fpool[rng.range(static_cast<uint32_t>(fpool.size()))];
                const uint16_t fb = fpool[rng.range(static_cast<uint32_t>(fpool.size()))];
                switch (rng.range(14u)) {
                    case 0: gpool.push_back(p.bin_i64(MachOp::AddI64, ga, gb)); break;
                    case 1: gpool.push_back(p.bin_i64(MachOp::SubI64, ga, gb)); break;
                    case 2: gpool.push_back(p.bin_i64(MachOp::MulI64, ga, gb)); break;
                    case 3: gpool.push_back(p.bin_i64(MachOp::AndI64, ga, gb)); break;
                    case 4: gpool.push_back(p.bin_i64(MachOp::OrI64, ga, gb)); break;
                    case 5: gpool.push_back(p.bin_i64(MachOp::XorI64, ga, gb)); break;
                    case 6: {
                        const MachOp shops[2] = {MachOp::ShlI64, MachOp::SarI64};
                        gpool.push_back(p.bin_i64(shops[rng.range(2u)], ga, gb));
                        break;
                    }
                    case 7: {
                        const uint16_t r = p.new_vreg(VRegBank::Gpr64);
                        const uint32_t sub = rng.range(3u);
                        if (sub == 0u) {
                            p.emit(MachInst{.op = MachOp::NegI64, .dst = r, .lhs = ga});
                        } else if (sub == 1u) {
                            p.emit(MachInst{.op = MachOp::AddImmI64,
                                            .dst = r,
                                            .lhs = ga,
                                            .imm32 = rng.signed_range(-5000, 5000)});
                        } else {
                            p.emit(MachInst{.op = MachOp::AndImmI64,
                                            .dst = r,
                                            .lhs = ga,
                                            .imm32 = rng.signed_range(-65536, 65535)});
                        }
                        gpool.push_back(r);
                        break;
                    }
                    case 8: {
                        const auto sk = static_cast<ShiftKind>(rng.range(3u));
                        gpool.push_back(p.sh_imm(sk, ga, rng.signed_range(0, 63)));
                        break;
                    }
                    case 9: {
                        const uint16_t c = p.new_vreg(VRegBank::Gpr64);
                        p.emit(MachInst{.op = MachOp::CmpI64,
                                        .cond = static_cast<CondCode>(rng.range(10u)),
                                        .dst = c,
                                        .lhs = ga,
                                        .rhs = gb});
                        const uint16_t sel = p.new_vreg(VRegBank::Gpr64);
                        p.emit(MachInst{.op = MachOp::SelectI64,
                                        .dst = sel,
                                        .lhs = ga,
                                        .rhs = gb,
                                        .fn_vreg = c});
                        gpool.push_back(sel);
                        break;
                    }
                    case 10: {
                        const MachOp fops[4] = {
                            MachOp::AddF64, MachOp::SubF64, MachOp::MulF64, MachOp::DivF64};
                        const uint16_t denom = (rng.range(2u) == 0u)
                            ? p.bin_f64(MachOp::AddF64, p.imm_f64(1.25), fb)
                            : fb;
                        const uint32_t fi = rng.range(4u);
                        fpool.push_back(p.bin_f64(fops[fi], fa, (fi == 3u) ? denom : fb));
                        break;
                    }
                    case 11: {
                        const uint16_t r = p.new_vreg(VRegBank::Fpr64);
                        const uint32_t fu = rng.range(3u);
                        if (fu == 0u) {
                            p.emit(MachInst{.op = MachOp::NegF64, .dst = r, .lhs = fa});
                        } else if (fu == 1u) {
                            p.emit(MachInst{.op = MachOp::AbsF64, .dst = r, .lhs = fa});
                        } else {
                            const uint16_t ab = p.new_vreg(VRegBank::Fpr64);
                            p.emit(MachInst{.op = MachOp::AbsF64, .dst = ab, .lhs = fa});
                            p.emit(MachInst{.op = MachOp::SqrtF64, .dst = r, .lhs = ab});
                        }
                        fpool.push_back(r);
                        break;
                    }
                    case 12: {
                        const uint16_t c = p.new_vreg(VRegBank::Gpr64);
                        p.emit(MachInst{.op = MachOp::CmpF64,
                                        .cond = static_cast<CondCode>(rng.range(6u)),
                                        .dst = c,
                                        .lhs = fa,
                                        .rhs = fb});
                        const uint16_t sf = p.new_vreg(VRegBank::Fpr64);
                        p.emit(MachInst{.op = MachOp::SelectF64,
                                        .dst = sf,
                                        .lhs = fa,
                                        .rhs = fb,
                                        .fn_vreg = c});
                        fpool.push_back(sf);
                        break;
                    }
                    default: {
                        const uint16_t cv = p.new_vreg(VRegBank::Fpr64);
                        p.emit(MachInst{
                            .op = MachOp::CvtI64ToF64, .dst = cv, .lhs = p.and_imm(ga, 0xFFFF)});
                        const uint16_t bc = p.new_vreg(VRegBank::Gpr64);
                        p.emit(MachInst{.op = MachOp::BitcastF64ToI64, .dst = bc, .lhs = fa});
                        const uint16_t cv_bits = p.new_vreg(VRegBank::Gpr64);
                        p.emit(MachInst{.op = MachOp::BitcastF64ToI64, .dst = cv_bits, .lhs = cv});
                        gpool.push_back(p.bin_i64(MachOp::XorI64, bc, cv_bits));
                        fpool.push_back(cv);
                        break;
                    }
                }
            }

            const uint16_t v_acc = p.new_vreg(VRegBank::Gpr64);
            p.emit(MachInst{.op = MachOp::MovReg, .dst = v_acc, .lhs = gpool.back()});
            const uint16_t v_facc = p.new_vreg(VRegBank::Fpr64);
            p.emit(MachInst{.op = MachOp::MovF64, .dst = v_facc, .lhs = fpool.back()});

            const uint16_t l_cold = p.new_label();
            const uint16_t l_else = p.new_label();
            const uint16_t l_join = p.new_label();
            const auto br_kind = static_cast<uint32_t>(tc % 5u);
            if (br_kind == 0u) {
                p.emit(MachInst{
                    .op = MachOp::BranchZero, .lhs = p.and_imm(v_a, 1), .target_label = l_cold});
            } else if (br_kind == 1u) {
                p.emit(MachInst{
                    .op = MachOp::BranchNonZero, .lhs = p.and_imm(v_b, 1), .target_label = l_cold});
            } else if (br_kind == 2u) {
                p.br_cmp(static_cast<CondCode>(tc % 10u), v_a, v_b, l_cold);
            } else if (br_kind == 3u) {
                p.br_cmp_imm(
                    static_cast<CondCode>(tc % 10u), v_a, rng.signed_range(-100, 100), l_cold);
            } else {
                p.br_fcmp(static_cast<CondCode>(tc % 6u), v_x, v_y, l_cold);
            }

            p.jmp(l_else);
            p.mark_cold(l_cold);
            p.emit(MachInst{.op = MachOp::AddImmI64, .dst = v_acc, .lhs = v_acc, .imm32 = 1337});
            p.emit(MachInst{
                .op = MachOp::AddF64, .dst = v_facc, .lhs = v_facc, .rhs = p.imm_f64(3.5)});
            p.jmp(l_join);

            p.mark(l_else);
            p.emit(MachInst{.op = MachOp::AddImmI64, .dst = v_acc, .lhs = v_acc, .imm32 = -42});
            p.emit(MachInst{
                .op = MachOp::SubF64, .dst = v_facc, .lhs = v_facc, .rhs = p.imm_f64(1.25)});
            p.mark(l_join);

            p.st_i64(v_buf, 0, v_acc);
            p.st_f64(v_buf, 8, v_facc);
            p.emit(MachInst{.op = MachOp::StoreI32, .lhs = v_buf, .rhs = gpool[0], .imm32 = 16});
            p.emit(MachInst{.op = MachOp::StoreU8, .lhs = v_buf, .rhs = gpool[1], .imm32 = 20});
            p.emit(MachInst{.op = MachOp::StoreU8,
                            .lhs = v_buf,
                            .rhs = gpool[2],
                            .imm32 = static_cast<int32_t>(24u + (tc % 16u))});
            p.st_i64(v_buf, 64, p.bin_i64(MachOp::XorI64, v_acc, p.ld_i64(v_buf, 0)));

            const uint16_t fb_bits = p.new_vreg(VRegBank::Gpr64);
            p.emit(MachInst{.op = MachOp::BitcastF64ToI64, .dst = fb_bits, .lhs = v_facc});
            p.emit(MachInst{.op = MachOp::RetI64, .lhs = p.bin_i64(MachOp::XorI64, v_acc, fb_bits)});

            verify_dual_isa_zero_nop(p);
            ExecutableCode code = mat1(compile_mach_program(p, host_arch(), nullptr), "fuzz_cat_a");
            V16_CHECK(code.valid());
            using CatAFn = int64_t (*)(uint8_t*, int64_t, int64_t, double, double);
            auto fn = code.entry_as<CatAFn>();

            for (int r = 0; r < 2; ++r) {
                alignas(8) uint8_t jbuf[kBufBytes]{};
                alignas(8) uint8_t obuf[kBufBytes]{};
                for (size_t i = 0; i < kBufBytes; ++i) {
                    const auto bval =
                        static_cast<uint8_t>((i * 7u + tc + static_cast<uint32_t>(r)) & 0xFFu);
                    jbuf[i] = bval;
                    obuf[i] = bval;
                }
                const auto a = static_cast<int64_t>(rng.next());
                const auto b = static_cast<int64_t>(rng.next());
                const double x = static_cast<double>(rng.signed_range(-200, 200)) * 0.125;
                const double y = static_cast<double>(rng.signed_range(-200, 200)) * 0.125 + 0.375;
                const uint64_t oargs[5] = {reinterpret_cast<uintptr_t>(obuf),
                                           static_cast<uint64_t>(a),
                                           static_cast<uint64_t>(b),
                                           std::bit_cast<uint64_t>(x),
                                           std::bit_cast<uint64_t>(y)};
                const OracleResult orc = eval_mach_program_oracle(p, oargs, opts);
                V16_CHECK(orc.ok);
                const uint64_t jit = static_cast<uint64_t>(fn(jbuf, a, b, x, y));
                assert_bits_eq(jit, orc.val0);
                V16_CHECK(std::memcmp(jbuf, obuf, kBufBytes) == 0);
                ++total_runs;
            }
            ++total_progs;
        }
    }

    // Category B (35 seeded programs): Loops with GPR+FPR accumulators and overflow traps
    {
        constexpr size_t kCatB = 35;
        for (size_t tc = 0; tc < kCatB; ++tc) {
            dct8::lexical_scope scope;
            CompileArena arena(scope);
            MachProgram p(arena);
            p.num_params = 4; // (int64_t* out, int64_t n, int64_t step, double init_f)
            const uint16_t v_out = p.new_vreg(VRegBank::Gpr64);
            const uint16_t v_n = p.new_vreg(VRegBank::Gpr64);
            const uint16_t v_step = p.new_vreg(VRegBank::Gpr64);
            const uint16_t v_init = p.new_vreg(VRegBank::Fpr64);

            const uint16_t v_i = p.imm_i64(0);
            const uint16_t v_sum = p.imm_i64(rng.signed_range(-100, 100));
            const uint16_t v_facc = p.new_vreg(VRegBank::Fpr64);
            p.emit(MachInst{.op = MachOp::MovF64, .dst = v_facc, .lhs = v_init});
            const uint16_t l_hdr = p.new_label();
            const uint16_t l_exit = p.new_label();
            const uint16_t l_ovf = p.new_label();

            p.mark(l_hdr);
            p.br_cmp(CondCode::Ge, v_i, v_n, l_exit);
            const uint16_t v_prod = p.new_vreg(VRegBank::Gpr64);
            p.emit(MachInst{.op = MachOp::MulI64Ovf,
                            .dst = v_prod,
                            .lhs = v_i,
                            .rhs = v_step,
                            .target_label = l_ovf});
            if ((tc & 1u) == 0u) {
                p.emit(MachInst{.op = MachOp::AddI64Ovf,
                                .dst = v_sum,
                                .lhs = v_sum,
                                .rhs = v_prod,
                                .target_label = l_ovf});
            } else {
                p.emit(MachInst{.op = MachOp::SubI64Ovf,
                                .dst = v_sum,
                                .lhs = v_sum,
                                .rhs = v_prod,
                                .target_label = l_ovf});
            }
            const uint16_t v_fi = p.new_vreg(VRegBank::Fpr64);
            p.emit(MachInst{.op = MachOp::CvtI64ToF64, .dst = v_fi, .lhs = v_i});
            const uint16_t v_fnxt = p.bin_f64(
                MachOp::AddF64, p.bin_f64(MachOp::MulF64, v_facc, p.imm_f64(1.0625)), v_fi);
            p.emit(MachInst{.op = MachOp::MovF64, .dst = v_facc, .lhs = v_fnxt});
            const uint16_t v_slot =
                p.bin_i64(MachOp::AddI64, v_out, p.sh_imm(ShiftKind::Shl, p.and_imm(v_i, 7), 3));
            p.st_i64(v_slot, 0, v_sum);
            p.emit(MachInst{.op = MachOp::AddImmI64, .dst = v_i, .lhs = v_i, .imm32 = 1});
            p.jmp(l_hdr);

            p.mark(l_exit);
            const uint16_t fbits = p.new_vreg(VRegBank::Gpr64);
            p.emit(MachInst{.op = MachOp::BitcastF64ToI64, .dst = fbits, .lhs = v_facc});
            p.emit(MachInst{.op = MachOp::RetI64, .lhs = p.bin_i64(MachOp::XorI64, v_sum, fbits)});

            p.mark_cold(l_ovf);
            p.st_i64(v_out, 0, v_i);
            p.emit(MachInst{.op = MachOp::RetI64, .lhs = p.imm_i64(-77777)});

            verify_dual_isa_zero_nop(p);
            ExecutableCode code = mat1(compile_mach_program(p, host_arch(), nullptr), "fuzz_cat_b");
            V16_CHECK(code.valid());
            using CatBFn = int64_t (*)(int64_t*, int64_t, int64_t, double);
            auto fn = code.entry_as<CatBFn>();

            const int64_t steps_list[2] = {rng.signed_range(-17, 17), int64_t{1} << 60};
            for (int64_t step_v : steps_list) {
                int64_t jout[8]{};
                int64_t oout[8]{};
                const int64_t n = 12 + static_cast<int64_t>(tc % 19u);
                const double init_f = 0.5 + static_cast<double>(tc) * 0.125;
                const uint64_t oargs[4] = {reinterpret_cast<uintptr_t>(oout),
                                           static_cast<uint64_t>(n),
                                           static_cast<uint64_t>(step_v),
                                           std::bit_cast<uint64_t>(init_f)};
                const OracleResult orc = eval_mach_program_oracle(p, oargs, opts);
                V16_CHECK(orc.ok);
                const uint64_t jit = static_cast<uint64_t>(fn(jout, n, step_v, init_f));
                assert_bits_eq(jit, orc.val0);
                V16_CHECK(std::memcmp(jout, oout, sizeof(jout)) == 0);
                ++total_runs;
            }
            ++total_progs;
        }
    }

    // Category C (35 seeded programs): High register pressure forcing GPR (>20) + FPR (>26) spills
    bool saw_gpr_spill = false;
    bool saw_fpr_spill = false;
    {
        constexpr size_t kCatC = 35;
        constexpr size_t kNgpr = 22;
        constexpr size_t kNfpr = 28;
        for (size_t tc = 0; tc < kCatC; ++tc) {
            dct8::lexical_scope scope;
            CompileArena arena(scope);
            MachProgram p(arena);
            p.num_params = 2;
            const uint16_t v_si = p.new_vreg(VRegBank::Gpr64);
            const uint16_t v_sf = p.new_vreg(VRegBank::Fpr64);

            std::array<uint16_t, kNgpr> gs{};
            std::array<uint16_t, kNfpr> fs{};
            for (size_t k = 0; k < kNgpr; ++k) {
                gs[k] = p.add_imm(v_si, static_cast<int32_t>((k + 1u) * 31u + tc));
            }
            for (size_t k = 0; k < kNfpr; ++k) {
                fs[k] =
                    p.bin_f64(MachOp::AddF64, v_sf, p.imm_f64(static_cast<double>(k + 1u) * 0.25));
            }

            const uint16_t c_hlp =
                p.add_const_u64(reinterpret_cast<uint64_t>(&dummy_cold_helper), "hlp");
            const uint16_t c_fhlp =
                p.add_const_u64(reinterpret_cast<uint64_t>(&oracle_helper_mix_f64), "fhlp");
            const uint16_t call_g = p.new_vreg(VRegBank::Gpr64);
            p.emit(MachInst{.op = MachOp::CallConstPtrI64,
                            .num_call_args = 2,
                            .dst = call_g,
                            .const_idx = c_hlp,
                            .call_arg_off =
                                p.push_call_args({gs[tc % kNgpr], gs[(tc + 7u) % kNgpr]})});
            const uint16_t call_f = p.new_vreg(VRegBank::Fpr64);
            p.emit(MachInst{.op = MachOp::CallConstPtrF64,
                            .num_call_args = 2,
                            .dst = call_f,
                            .const_idx = c_fhlp,
                            .call_arg_off =
                                p.push_call_args({fs[tc % kNfpr], fs[(tc + 11u) % kNfpr]})});

            uint16_t gacc = call_g;
            for (size_t k = 0; k < kNgpr; ++k) {
                const uint16_t x = gs[(k * 5u + tc) % kNgpr];
                gacc = p.bin_i64((k & 1u) ? MachOp::XorI64 : MachOp::AddI64, gacc, x);
            }
            uint16_t facc = call_f;
            for (size_t k = 0; k < kNfpr; ++k) {
                const uint16_t y = fs[(k * 7u + tc) % kNfpr];
                facc = p.bin_f64((k & 1u) ? MachOp::SubF64 : MachOp::AddF64, facc, y);
            }
            const uint16_t fbits = p.new_vreg(VRegBank::Gpr64);
            p.emit(MachInst{.op = MachOp::BitcastF64ToI64, .dst = fbits, .lhs = facc});
            p.emit(MachInst{.op = MachOp::RetI64, .lhs = p.bin_i64(MachOp::XorI64, gacc, fbits)});

            verify_dual_isa_zero_nop(p, &saw_gpr_spill, &saw_fpr_spill);
            ExecutableCode code = mat1(compile_mach_program(p, host_arch(), nullptr), "fuzz_cat_c");
            V16_CHECK(code.valid());
            const int64_t si = rng.signed_range(-10000, 10000);
            const double sf = static_cast<double>(rng.signed_range(-100, 100)) * 0.5;
            const uint64_t oargs[2] = {static_cast<uint64_t>(si), std::bit_cast<uint64_t>(sf)};
            const OracleResult orc = eval_mach_program_oracle(p, oargs, opts);
            V16_CHECK(orc.ok);
            const uint64_t jit =
                static_cast<uint64_t>(code.entry_as<int64_t (*)(int64_t, double)>()(si, sf));
            assert_bits_eq(jit, orc.val0);
            ++total_progs;
            ++total_runs;
        }
    }
    V16_CHECK(saw_gpr_spill && saw_fpr_spill);

    // Category D (30 seeded programs): >6 GPR / >8 FPR stack args, 16 mixed args & BoxF64
    {
        constexpr size_t kCatD = 30;
        for (size_t tc = 0; tc < kCatD; ++tc) {
            dct8::lexical_scope scope;
            CompileArena arena(scope);
            MachProgram p(arena);
            p.num_params = 2;
            const uint16_t v_gi = p.new_vreg(VRegBank::Gpr64);
            const uint16_t v_gf = p.new_vreg(VRegBank::Fpr64);
            const auto kind = static_cast<uint32_t>(tc % 3u);

            if (kind == 0u) {
                std::array<uint16_t, 10> args{};
                for (size_t k = 0; k < 10; ++k) {
                    args[k] = p.add_imm(v_gi, static_cast<int32_t>(k * 3u + tc));
                }
                const uint16_t c10 =
                    p.add_const_u64(reinterpret_cast<uint64_t>(&oracle_helper_10gpr), "h10g");
                const uint16_t r10 = p.new_vreg(VRegBank::Gpr64);
                p.emit(MachInst{.op = MachOp::CallConstPtrI64,
                                .num_call_args = 10,
                                .dst = r10,
                                .const_idx = c10,
                                .call_arg_off = p.push_call_args(args)});
                const uint16_t cbox =
                    p.add_const_u64(reinterpret_cast<uint64_t>(&oracle_helper_box_f64), "hbox");
                const uint16_t rbox = p.new_vreg(VRegBank::Gpr64);
                p.emit(MachInst{.op = MachOp::CallConstPtrBoxF64,
                                .num_call_args = 1,
                                .dst = rbox,
                                .const_idx = cbox,
                                .call_arg_off = p.push_call_args({v_gf})});
                p.emit(MachInst{.op = MachOp::RetI64, .lhs = p.bin_i64(MachOp::XorI64, r10, rbox)});
            } else if (kind == 1u) {
                std::array<uint16_t, 12> fargs{};
                for (size_t k = 0; k < 12; ++k) {
                    fargs[k] = p.bin_f64(
                        MachOp::AddF64, v_gf, p.imm_f64(static_cast<double>(k) * 0.5 + 0.125));
                }
                const uint16_t c12 =
                    p.add_const_u64(reinterpret_cast<uint64_t>(&oracle_helper_12fpr), "h12f");
                const uint16_t r12 = p.new_vreg(VRegBank::Fpr64);
                p.emit(MachInst{.op = MachOp::CallConstPtrF64,
                                .num_call_args = 12,
                                .dst = r12,
                                .const_idx = c12,
                                .call_arg_off = p.push_call_args(fargs)});
                const uint16_t bits = p.new_vreg(VRegBank::Gpr64);
                p.emit(MachInst{.op = MachOp::BitcastF64ToI64, .dst = bits, .lhs = r12});
                p.emit(MachInst{.op = MachOp::RetI64, .lhs = p.bin_i64(MachOp::AddI64, bits, v_gi)});
            } else {
                const uint16_t c16 =
                    p.add_const_u64(reinterpret_cast<uint64_t>(&oracle_helper_16mixed), "h16m");
                const uint16_t cp_salt = p.ld_cp(p.add_const_u64(0x123456789ABCDEF0ULL, "salt"));
                std::array<uint16_t, 16> margs{};
                for (size_t k = 0; k < 8; ++k) {
                    margs[k] = p.add_imm(v_gi, static_cast<int32_t>(k * 5u - 10));
                }
                for (size_t k = 0; k < 8; ++k) {
                    margs[8 + k] =
                        p.bin_f64(MachOp::AddF64, v_gf, p.imm_f64(static_cast<double>(k) * 0.25));
                }
                const uint16_t r16 = p.new_vreg(VRegBank::Gpr64);
                p.emit(MachInst{.op = MachOp::CallConstPtrI64,
                                .num_call_args = 16,
                                .dst = r16,
                                .const_idx = c16,
                                .call_arg_off = p.push_call_args(margs)});
                p.emit(
                    MachInst{.op = MachOp::RetI64, .lhs = p.bin_i64(MachOp::XorI64, r16, cp_salt)});
            }

            verify_dual_isa_zero_nop(p);
            ExecutableCode code = mat1(compile_mach_program(p, host_arch(), nullptr), "fuzz_cat_d");
            V16_CHECK(code.valid());
            const int64_t bi = rng.signed_range(-500, 500);
            const double bf = static_cast<double>(rng.signed_range(-50, 50)) * 0.25;
            const uint64_t oargs[2] = {static_cast<uint64_t>(bi), std::bit_cast<uint64_t>(bf)};
            const OracleResult orc = eval_mach_program_oracle(p, oargs, opts);
            V16_CHECK(orc.ok);
            const uint64_t jit =
                static_cast<uint64_t>(code.entry_as<int64_t (*)(int64_t, double)>()(bi, bf));
            assert_bits_eq(jit, orc.val0);
            ++total_progs;
            ++total_runs;
        }
    }

    // Category E (30 seeded programs): FMA-tripwire float expressions (`allow_fma=false`)
    {
        constexpr size_t kCatE = 30;
        const double trip_a = 1.0 + 0x1p-27;
        const double trip_b = 1.0 - 0x1p-27;
        const double trip_c = -1.0;
        V16_CHECK(std::bit_cast<uint64_t>(std::fma(trip_a, trip_b, trip_c)) != 0ULL);

        for (size_t tc = 0; tc < kCatE; ++tc) {
            dct8::lexical_scope scope;
            CompileArena arena(scope);
            MachProgram p(arena);
            p.ret_kind = RetKind::F64;
            p.num_params = 4;
            const uint16_t va = p.new_vreg(VRegBank::Fpr64);
            const uint16_t vb = p.new_vreg(VRegBank::Fpr64);
            const uint16_t vc = p.new_vreg(VRegBank::Fpr64);
            const uint16_t vd = p.new_vreg(VRegBank::Fpr64);

            uint16_t cur = p.bin_f64(MachOp::AddF64, p.bin_f64(MachOp::MulF64, va, vb), vc);
            if (tc > 0u) {
                const uint16_t kahan = p.bin_f64(
                    MachOp::SubF64,
                    p.bin_f64(MachOp::MulF64, va, vd),
                    p.bin_f64(MachOp::MulF64, vb, vc));
                cur = p.bin_f64((tc & 1u) ? MachOp::AddF64 : MachOp::SubF64, cur, kahan);
                for (size_t step = 0; step < (tc % 5u); ++step) {
                    const double eps = std::ldexp(1.0, -27 - static_cast<int>(step % 4u));
                    const uint16_t u1 = p.bin_f64(MachOp::AddF64, p.imm_f64(1.0), p.imm_f64(eps));
                    const uint16_t u2 = p.bin_f64(MachOp::SubF64, p.imm_f64(1.0), p.imm_f64(eps));
                    const uint16_t prod = p.bin_f64(MachOp::MulF64, u1, u2);
                    cur = p.bin_f64(
                        MachOp::AddF64, cur, p.bin_f64(MachOp::AddF64, prod, p.imm_f64(-1.0)));
                }
            }
            p.emit(MachInst{.op = MachOp::RetF64, .lhs = cur});

            verify_dual_isa_zero_nop(p);
            ExecutableCode code = mat1(compile_mach_program(p, host_arch(), nullptr), "fuzz_cat_e");
            V16_CHECK(code.valid());
            using CatEFn = double (*)(double, double, double, double);
            auto fn = code.entry_as<CatEFn>();

            const double da =
                (tc == 0u) ? trip_a : (1.0 + std::ldexp(static_cast<double>(1u + (tc % 7u)), -27));
            const double db =
                (tc == 0u) ? trip_b : (1.0 - std::ldexp(static_cast<double>(1u + (tc % 7u)), -27));
            const double dc =
                (tc == 0u) ? trip_c : -(1.0 + std::ldexp(static_cast<double>(tc % 3u), -51));
            const double dd =
                1.0 + std::ldexp(static_cast<double>(1u + ((tc + 2u) % 5u)), -26);
            const uint64_t oargs[4] = {std::bit_cast<uint64_t>(da),
                                       std::bit_cast<uint64_t>(db),
                                       std::bit_cast<uint64_t>(dc),
                                       std::bit_cast<uint64_t>(dd)};
            const OracleResult orc = eval_mach_program_oracle(p, oargs, opts);
            V16_CHECK(orc.ok && orc.ret_kind == RetKind::F64);
            const uint64_t jit_bits = std::bit_cast<uint64_t>(fn(da, db, dc, dd));
            assert_bits_eq(jit_bits, orc.val0);
            if (tc == 0u) V16_CHECK(jit_bits == 0ULL);
            ++total_progs;
            ++total_runs;
        }
    }

    // Category F (25 seeded programs): NaN / +-0.0 / +-inf / subnormals / DBL_MAX edge cases
    {
        constexpr size_t kCatF = 25;
        static constexpr std::array<uint64_t, 14> kSpecialF64Bits = {
            0x0000000000000000ULL,
            0x8000000000000000ULL,
            0x7FF0000000000000ULL,
            0xFFF0000000000000ULL,
            0x7FF8000000000000ULL,
            0xFFF8000000000000ULL,
            0x7FF8000000001234ULL,
            0x0000000000000001ULL,
            0x8000000000000001ULL,
            0x000FFFFFFFFFFFFFULL,
            0x0010000000000000ULL,
            0x7FEFFFFFFFFFFFFFULL,
            0xFFEFFFFFFFFFFFFFULL,
            0x3FF0000000000000ULL,
        };
        for (size_t tc = 0; tc < kCatF; ++tc) {
            dct8::lexical_scope scope;
            CompileArena arena(scope);
            MachProgram p(arena);
            p.num_params = 2;
            const uint16_t va = p.new_vreg(VRegBank::Fpr64);
            const uint16_t vb = p.new_vreg(VRegBank::Fpr64);

            uint16_t mask = p.imm_i64(0);
            for (uint8_t c = 0; c < 6; ++c) {
                const uint16_t cr = p.new_vreg(VRegBank::Gpr64);
                p.emit(MachInst{.op = MachOp::CmpF64,
                                .cond = static_cast<CondCode>(c),
                                .dst = cr,
                                .lhs = va,
                                .rhs = vb});
                mask = p.bin_i64(MachOp::OrI64, mask, p.sh_imm(ShiftKind::Shl, cr, c));

                const uint16_t l_t = p.new_label();
                const uint16_t l_d = p.new_label();
                p.br_fcmp(static_cast<CondCode>(c), va, vb, l_t);
                p.jmp(l_d);
                p.mark(l_t);
                p.emit(MachInst{.op = MachOp::OrI64,
                                .dst = mask,
                                .lhs = mask,
                                .rhs = p.imm_i64(int64_t{1} << (6 + c))});
                p.mark(l_d);
            }

            const uint16_t neg_a = p.new_vreg(VRegBank::Fpr64);
            p.emit(MachInst{.op = MachOp::NegF64, .dst = neg_a, .lhs = va});
            const uint16_t abs_b = p.new_vreg(VRegBank::Fpr64);
            p.emit(MachInst{.op = MachOp::AbsF64, .dst = abs_b, .lhs = vb});
            const uint16_t sel = p.new_vreg(VRegBank::Fpr64);
            p.emit(MachInst{.op = MachOp::SelectF64,
                            .dst = sel,
                            .lhs = neg_a,
                            .rhs = abs_b,
                            .fn_vreg = p.and_imm(mask, 1)});

            uint16_t fexpr = sel;
            const auto op_sel = static_cast<uint32_t>(tc % 5u);
            if (op_sel == 0u) fexpr = p.bin_f64(MachOp::AddF64, va, vb);
            else if (op_sel == 1u) fexpr = p.bin_f64(MachOp::SubF64, va, vb);
            else if (op_sel == 2u) fexpr = p.bin_f64(MachOp::MulF64, va, vb);
            else if (op_sel == 3u) fexpr = p.bin_f64(MachOp::DivF64, va, vb);
            else {
                const uint16_t sq = p.new_vreg(VRegBank::Fpr64);
                p.emit(MachInst{.op = MachOp::SqrtF64, .dst = sq, .lhs = va});
                fexpr = sq;
            }

            const uint16_t b_sel = p.new_vreg(VRegBank::Gpr64);
            p.emit(MachInst{.op = MachOp::BitcastF64ToI64, .dst = b_sel, .lhs = sel});
            const uint16_t b_exp = p.new_vreg(VRegBank::Gpr64);
            p.emit(MachInst{.op = MachOp::BitcastF64ToI64, .dst = b_exp, .lhs = fexpr});
            const uint16_t out =
                p.bin_i64(MachOp::XorI64, mask, p.bin_i64(MachOp::XorI64, b_sel, b_exp));
            p.emit(MachInst{.op = MachOp::RetI64, .lhs = out});

            verify_dual_isa_zero_nop(p);
            ExecutableCode code = mat1(compile_mach_program(p, host_arch(), nullptr), "fuzz_cat_f");
            V16_CHECK(code.valid());
            using CatFFn = int64_t (*)(double, double);
            auto fn = code.entry_as<CatFFn>();

            for (size_t k = 0; k < 4; ++k) {
                const uint64_t ba = kSpecialF64Bits[(tc + k) % kSpecialF64Bits.size()];
                const uint64_t bb = kSpecialF64Bits[(tc * 3u + k * 5u) % kSpecialF64Bits.size()];
                const uint64_t oargs[2] = {ba, bb};
                const OracleResult orc = eval_mach_program_oracle(p, oargs, opts);
                V16_CHECK(orc.ok);
                const uint64_t jit =
                    static_cast<uint64_t>(fn(std::bit_cast<double>(ba), std::bit_cast<double>(bb)));
                assert_bits_eq(jit, orc.val0);
                ++total_runs;
            }
            ++total_progs;
        }
    }

    // Category G (20 seeded programs): INT64_MIN/INT64_MAX overflow corners, shifts, cmps
    {
        constexpr size_t kCatG = 20;
        static constexpr std::array<int64_t, 11> kI64Corners = {
            std::numeric_limits<int64_t>::min(),
            std::numeric_limits<int64_t>::min() + 1,
            -1LL,
            0LL,
            1LL,
            std::numeric_limits<int64_t>::max() - 1,
            std::numeric_limits<int64_t>::max(),
            (int64_t{1} << 32),
            (int64_t{1} << 31),
            -(int64_t{1} << 32),
            -(int64_t{1} << 31),
        };
        for (size_t tc = 0; tc < kCatG; ++tc) {
            dct8::lexical_scope scope;
            CompileArena arena(scope);
            MachProgram p(arena);
            p.num_params = 2;
            const uint16_t va = p.new_vreg(VRegBank::Gpr64);
            const uint16_t vb = p.new_vreg(VRegBank::Gpr64);

            const uint16_t v_flag = p.imm_i64(0);
            const uint16_t v_ovf_res = p.new_vreg(VRegBank::Gpr64);
            const uint16_t l_ovf = p.new_label();
            const uint16_t l_after = p.new_label();
            const MachOp ovf_ops[3] = {MachOp::AddI64Ovf, MachOp::SubI64Ovf, MachOp::MulI64Ovf};
            p.emit(MachInst{.op = ovf_ops[tc % 3u],
                            .dst = v_ovf_res,
                            .lhs = va,
                            .rhs = vb,
                            .target_label = l_ovf});
            p.jmp(l_after);
            p.mark_cold(l_ovf);
            p.emit(MachInst{.op = MachOp::MovImm64, .dst = v_flag, .imm64 = 1});
            p.mark(l_after);

            const uint16_t neg_a = p.new_vreg(VRegBank::Gpr64);
            p.emit(MachInst{.op = MachOp::NegI64, .dst = neg_a, .lhs = va});
            const uint16_t shl = p.bin_i64(MachOp::ShlI64, va, vb);
            const uint16_t sar = p.bin_i64(MachOp::SarI64, va, vb);
            uint16_t acc =
                p.bin_i64(MachOp::XorI64, v_ovf_res, p.sh_imm(ShiftKind::Shl, v_flag, 62));
            acc = p.bin_i64(MachOp::XorI64, acc, p.bin_i64(MachOp::XorI64, neg_a, shl));
            acc = p.bin_i64(MachOp::XorI64, acc, sar);
            for (uint8_t c = 0; c < 10; ++c) {
                const uint16_t cr = p.new_vreg(VRegBank::Gpr64);
                p.emit(MachInst{.op = MachOp::CmpI64,
                                .cond = static_cast<CondCode>(c),
                                .dst = cr,
                                .lhs = va,
                                .rhs = vb});
                acc = p.bin_i64(MachOp::XorI64, acc, p.sh_imm(ShiftKind::Shl, cr, c));
            }
            p.emit(MachInst{.op = MachOp::RetI64, .lhs = acc});

            verify_dual_isa_zero_nop(p);
            ExecutableCode code = mat1(compile_mach_program(p, host_arch(), nullptr), "fuzz_cat_g");
            V16_CHECK(code.valid());
            auto fn = code.entry_as<int64_t (*)(int64_t, int64_t)>();

            for (size_t k = 0; k < 5; ++k) {
                const int64_t a = kI64Corners[(tc + k) % kI64Corners.size()];
                const int64_t b = kI64Corners[(tc * 2u + k * 3u) % kI64Corners.size()];
                const uint64_t oargs[2] = {static_cast<uint64_t>(a), static_cast<uint64_t>(b)};
                const OracleResult orc = eval_mach_program_oracle(p, oargs, opts);
                V16_CHECK(orc.ok);
                assert_bits_eq(static_cast<uint64_t>(fn(a, b)), orc.val0);
                ++total_runs;
            }
            ++total_progs;
        }
    }

    // Category H (20 seeded 4-entry bundles): CallBundleEntry (Void/I64/F64), CallSelfF64, 10-FPR
    {
        constexpr size_t kCatH = 20;
        for (size_t tc = 0; tc < kCatH; ++tc) {
            dct8::lexical_scope scope;
            CompileArena arena(scope);

            // Entry 1: CallSelfF64 recursive float decay f(n, x)
            MachProgram p_recf(arena);
            p_recf.ret_kind = RetKind::F64;
            p_recf.num_params = 2;
            const uint16_t rn = p_recf.new_vreg(VRegBank::Gpr64);
            const uint16_t rx = p_recf.new_vreg(VRegBank::Fpr64);
            const uint16_t l_step = p_recf.new_label();
            p_recf.br_cmp_imm(CondCode::Gt, rn, 0, l_step);
            p_recf.emit(MachInst{.op = MachOp::RetF64, .lhs = rx});
            p_recf.mark(l_step);
            const uint16_t nx = p_recf.bin_f64(
                MachOp::AddF64,
                p_recf.bin_f64(MachOp::MulF64, rx, p_recf.imm_f64(0.5)),
                p_recf.imm_f64(1.0));
            const uint16_t rres = p_recf.new_vreg(VRegBank::Fpr64);
            p_recf.emit(MachInst{.op = MachOp::CallSelfF64,
                                 .num_call_args = 2,
                                 .dst = rres,
                                 .call_arg_off =
                                     p_recf.push_call_args({p_recf.add_imm(rn, -1), nx})});
            p_recf.emit(MachInst{.op = MachOp::RetF64, .lhs = rres});

            // Entry 2: Void side-effecting store into caller FrameSlot
            MachProgram p_void(arena);
            p_void.ret_kind = RetKind::Void;
            p_void.num_params = 2;
            const uint16_t vp_ptr = p_void.new_vreg(VRegBank::Gpr64);
            const uint16_t vp_n = p_void.new_vreg(VRegBank::Gpr64);
            p_void.st_i64(vp_ptr, 0, p_void.add_imm(vp_n, static_cast<int32_t>(100 + tc)));
            p_void.emit(MachInst{.op = MachOp::RetI64, .lhs = p_void.imm_i64(0)});

            // Entry 3: 10-FPR incoming stack-param bundle callee
            MachProgram p_f10(arena);
            p_f10.ret_kind = RetKind::F64;
            p_f10.num_params = 10;
            std::array<uint16_t, 10> fp10{};
            for (size_t k = 0; k < 10; ++k) fp10[k] = p_f10.new_vreg(VRegBank::Fpr64);
            uint16_t fsum = fp10[0];
            for (size_t k = 1; k < 10; ++k) fsum = p_f10.bin_f64(MachOp::AddF64, fsum, fp10[k]);
            p_f10.emit(MachInst{.op = MachOp::RetF64, .lhs = fsum});

            // Entry 0: calls Entry 1, Entry 2 (Void), and Entry 3 (10 FPR stack args)
            MachProgram p_root(arena);
            p_root.num_params = 3; // (int64_t n, double x, double y)
            const FrameSlot slot = p_root.alloc_slot(8);
            const uint16_t en = p_root.new_vreg(VRegBank::Gpr64);
            const uint16_t ex = p_root.new_vreg(VRegBank::Fpr64);
            const uint16_t ey = p_root.new_vreg(VRegBank::Fpr64);

            const uint16_t r_rec = p_root.new_vreg(VRegBank::Fpr64);
            const uint16_t a_rec[2] = {en, ex};
            p_root.emit_call_bundle(1, RetKind::F64, r_rec, a_rec);

            const uint16_t sp = p_root.slot_addr(slot, 0);
            const uint16_t a_void[2] = {sp, en};
            p_root.emit_call_bundle(2, RetKind::Void, kInvalidVReg, a_void);
            const uint16_t r_st = p_root.ld_i64(sp, 0);

            std::array<uint16_t, 10> a_f10{};
            for (size_t k = 0; k < 10; ++k) {
                a_f10[k] = p_root.bin_f64(MachOp::AddF64,
                                          (k & 1u) ? r_rec : ey,
                                          p_root.imm_f64(static_cast<double>(k) * 0.25));
            }
            const uint16_t r_f10 = p_root.new_vreg(VRegBank::Fpr64);
            p_root.emit_call_bundle(3, RetKind::F64, r_f10, a_f10);

            const uint16_t fb = p_root.new_vreg(VRegBank::Gpr64);
            p_root.emit(MachInst{.op = MachOp::BitcastF64ToI64, .dst = fb, .lhs = r_f10});
            const uint16_t mix =
                p_root.bin_i64(MachOp::XorI64, fb, p_root.bin_i64(MachOp::AddI64, en, r_st));
            p_root.emit(MachInst{.op = MachOp::RetI64, .lhs = mix});

            const std::array<const MachProgram*, 4> bundle_progs = {
                &p_root, &p_recf, &p_void, &p_f10};
            for (const MachProgram* bp : bundle_progs) verify_dual_isa_zero_nop(*bp);

            const CompiledArtifact arts[4] = {
                compile_mach_program(p_root, host_arch(), nullptr),
                compile_mach_program(p_recf, host_arch(), nullptr),
                compile_mach_program(p_void, host_arch(), nullptr),
                compile_mach_program(p_f10, host_arch(), nullptr),
            };
            const CodeEntrySpec specs[4] = {
                {&arts[0], "hb_root"},
                {&arts[1], "hb_recf"},
                {&arts[2], "hb_void"},
                {&arts[3], "hb_f10"},
            };
            ExecutableCode code = materialize(specs);
            V16_CHECK(code.valid() && code.entry_count() == 4);

            const auto n = static_cast<int64_t>(tc % 7u);
            const double x = static_cast<double>(rng.signed_range(-40, 40)) * 0.25;
            const double y = static_cast<double>(rng.signed_range(-40, 40)) * 0.25;
            const uint64_t oargs[3] = {
                static_cast<uint64_t>(n), std::bit_cast<uint64_t>(x), std::bit_cast<uint64_t>(y)};
            const OracleResult orc = eval_mach_bundle_oracle(bundle_progs, 0u, oargs, opts);
            V16_CHECK(orc.ok);
            const uint64_t jit = static_cast<uint64_t>(
                code.entry_as<int64_t (*)(int64_t, double, double)>(0)(n, x, y));
            assert_bits_eq(jit, orc.val0);
            ++total_progs;
            ++total_runs;
        }
    }

    // Category V: 64-bit Dual-ISA Vec* Differential Oracle (all 12 Vec* ops vs Oracle!)
    {
        const SimdMode host_mode = default_simd_mode(host_arch());
        const uint32_t vb = simd_vec_bytes(host_mode);
        auto compile_and_check_vec = [&](const MachProgram& prog,
                                         CompileOptions host_opts,
                                         bool check_sse2 = true) {
            {
                InspectArtifact ins_a;
                CompileOptions co = host_opts;
                co.simd_mode = SimdMode::Neon128;
                check_no_nops(compile_mach_program(prog, TargetArch::ARM64, co, &ins_a), ins_a);
            }
            {
                InspectArtifact ins_x;
                CompileOptions co = host_opts;
                co.simd_mode = SimdMode::Avx2_256;
                check_no_nops(compile_mach_program(prog, TargetArch::X86_64, co, &ins_x), ins_x);
            }
            if (check_sse2) {
                InspectArtifact ins_s;
                CompileOptions co = host_opts;
                co.simd_mode = SimdMode::Sse2_128;
                check_no_nops(compile_mach_program(prog, TargetArch::X86_64, co, &ins_s), ins_s);
            }
            return compile_mach_program(prog, host_arch(), host_opts, nullptr);
        };

        auto run_vec_prog = [&](const MachProgram& prog,
                                CompileOptions host_opts,
                                bool check_sse2,
                                const uint8_t* in_a,
                                const uint8_t* in_b,
                                const uint8_t* in_c,
                                int64_t s_i64,
                                double s_f64,
                                bool returns_f64 = false) {
            const CompiledArtifact art = compile_and_check_vec(prog, host_opts, check_sse2);
            V16_CHECK(art.ok());
            ExecutableCode code = mat1(art, "orc_vec");
            V16_CHECK(code.valid());

            alignas(32) uint8_t j_out[256]{};
            alignas(32) uint8_t o_out[256]{};
            OracleOptions vopts = opts;
            vopts.simd_mode = host_opts.simd_mode;
            vopts.allow_fma = host_opts.allow_fma;
            vopts.allow_fp_reassoc = host_opts.allow_fp_reassoc;

            const uint64_t oargs[6] = {
                reinterpret_cast<uintptr_t>(in_a),
                reinterpret_cast<uintptr_t>(in_b),
                reinterpret_cast<uintptr_t>(in_c),
                reinterpret_cast<uintptr_t>(o_out),
                static_cast<uint64_t>(s_i64),
                std::bit_cast<uint64_t>(s_f64),
            };
            const OracleResult orc = eval_mach_program_oracle(prog, oargs, vopts);
            V16_CHECK(orc.ok);

            uint64_t jit_bits = 0;
            if (returns_f64) {
                using FnF = double (*)(const uint8_t*, const uint8_t*, const uint8_t*, uint8_t*,
                                       int64_t, double);
                jit_bits = std::bit_cast<uint64_t>(
                    code.entry_as<FnF>()(in_a, in_b, in_c, j_out, s_i64, s_f64));
            } else {
                using FnI = int64_t (*)(const uint8_t*, const uint8_t*, const uint8_t*, uint8_t*,
                                        int64_t, double);
                jit_bits = static_cast<uint64_t>(
                    code.entry_as<FnI>()(in_a, in_b, in_c, j_out, s_i64, s_f64));
            }
            assert_bits_eq(jit_bits, orc.val0);
            V16_CHECK(std::memcmp(j_out, o_out, sizeof(j_out)) == 0);
            ++total_progs;
            ++total_runs;
        };

        // V1: Full F64 suite — Load, Store, Splat(zero+scalar), Mov, Add, Sub, Mul, Div,
        // strict Min/Max (NaN & +/-0.0!), and 32B FrameSlot round-trip.
        {
            dct8::lexical_scope scope;
            CompileArena arena(scope);
            MachProgram p(arena);
            p.num_params = 6;
            const uint16_t pa = p.new_vreg(VRegBank::Gpr64);
            const uint16_t pb = p.new_vreg(VRegBank::Gpr64);
            const uint16_t pc = p.new_vreg(VRegBank::Gpr64);
            const uint16_t po = p.new_vreg(VRegBank::Gpr64);
            [[maybe_unused]] const uint16_t si = p.new_vreg(VRegBank::Gpr64);
            const uint16_t sf = p.new_vreg(VRegBank::Fpr64);

            const FrameSlot fslot32 = p.alloc_slot(64, 32);
            const uint16_t sp32 = p.slot_addr(fslot32, 0);
            const uint16_t va = p.vec_load(VecElem::F64, pa, 0);
            const uint16_t vb_v = p.vec_load(VecElem::F64, pb, 0);
            const uint16_t vc = p.vec_load(VecElem::F64, pc, 0);
            const uint16_t vs = p.vec_splat(VecElem::F64, sf);
            const uint16_t vz = p.vec_splat(VecElem::F64);
            const uint16_t vmv = p.new_vreg(VRegBank::Vec);
            p.emit(MachInst{.op = MachOp::VecMov,
                            .aux = static_cast<uint8_t>(VecElem::F64),
                            .dst = vmv,
                            .lhs = va});

            const uint16_t vadd = p.vec_bin(MachOp::VecAdd, VecElem::F64, vmv, vb_v);
            const uint16_t vsub = p.vec_bin(MachOp::VecSub, VecElem::F64, vadd, vs);
            const uint16_t vmul = p.vec_bin(MachOp::VecMul, VecElem::F64, vsub, vc);
            const uint16_t vdenom = p.vec_bin(MachOp::VecAdd, VecElem::F64, vs, vz);
            const uint16_t vdiv = p.vec_bin(MachOp::VecDiv, VecElem::F64, vmul, vdenom);
            const uint16_t vmin = p.vec_bin(MachOp::VecMin, VecElem::F64, va, vb_v);
            const uint16_t vmax = p.vec_bin(MachOp::VecMax, VecElem::F64, va, vb_v);

            p.vec_store(VecElem::F64, sp32, 0, vmin);
            const uint16_t vrl = p.vec_load(VecElem::F64, sp32, 0);

            p.vec_store(VecElem::F64, po, 0, vdiv);
            p.vec_store(VecElem::F64, po, static_cast<int32_t>(vb), vmin);
            p.vec_store(VecElem::F64, po, static_cast<int32_t>(vb * 2u), vmax);
            p.vec_store(VecElem::F64, po, static_cast<int32_t>(vb * 3u), vrl);
            p.emit(MachInst{.op = MachOp::RetI64, .lhs = p.imm_i64(777)});

            alignas(32) double a_vals[4] = {
                -0.0, 1.0, std::numeric_limits<double>::quiet_NaN(), +0.0};
            alignas(32) double b_vals[4] = {
                +0.0, std::numeric_limits<double>::quiet_NaN(), 1.0, -0.0};
            alignas(32) double c_vals[4] = {2.5, -3.25, 0.5, 4.0};
            run_vec_prog(
                p,
                CompileOptions{
                    .simd_mode = host_mode, .allow_fma = false, .allow_fp_reassoc = false},
                true,
                reinterpret_cast<const uint8_t*>(a_vals),
                reinterpret_cast<const uint8_t*>(b_vals),
                reinterpret_cast<const uint8_t*>(c_vals),
                0,
                1.5);
            run_vec_prog(
                p,
                CompileOptions{
                    .simd_mode = host_mode, .allow_fma = false, .allow_fp_reassoc = true},
                true,
                reinterpret_cast<const uint8_t*>(a_vals),
                reinterpret_cast<const uint8_t*>(b_vals),
                reinterpret_cast<const uint8_t*>(c_vals),
                0,
                1.5);
        }

        // V2: VecFma (FMA + FNMA) + VecReduceAdd(F64) including exact `-0.0` reduction identity!
        {
            dct8::lexical_scope scope;
            CompileArena arena(scope);
            MachProgram p(arena);
            p.ret_kind = RetKind::F64;
            p.num_params = 6;
            const uint16_t pa = p.new_vreg(VRegBank::Gpr64);
            const uint16_t pb = p.new_vreg(VRegBank::Gpr64);
            const uint16_t pc = p.new_vreg(VRegBank::Gpr64);
            const uint16_t po = p.new_vreg(VRegBank::Gpr64);
            [[maybe_unused]] const uint16_t si = p.new_vreg(VRegBank::Gpr64);
            const uint16_t sf = p.new_vreg(VRegBank::Fpr64);

            const uint16_t va = p.vec_load(VecElem::F64, pa, 0);
            const uint16_t vb_v = p.vec_load(VecElem::F64, pb, 0);
            const uint16_t vc = p.vec_load(VecElem::F64, pc, 0);
            const uint16_t vf = p.vec_fma(va, vb_v, vc, false);
            const uint16_t vn = p.vec_fma(va, vb_v, vc, true);
            p.vec_store(VecElem::F64, po, 0, vf);
            p.vec_store(VecElem::F64, po, static_cast<int32_t>(vb), vn);
            const uint16_t vnz = p.vec_splat(VecElem::F64, sf);
            const uint16_t vsum = p.vec_reduce_add(VecElem::F64, vnz);
            p.emit(MachInst{.op = MachOp::RetF64, .lhs = vsum});

            const double p27 = 1.0 + std::ldexp(1.0, -27);
            const double m27 = 1.0 - std::ldexp(1.0, -27);
            alignas(32) double a_vals[4] = {p27, 1.5, -2.25, 3.75};
            alignas(32) double b_vals[4] = {m27, 2.5, 4.0, -0.5};
            alignas(32) double c_vals[4] = {-1.0, 0.125, 10.0, 1.0};
            if (host_mode != SimdMode::Sse2_128) {
                run_vec_prog(p,
                             CompileOptions{.simd_mode = host_mode,
                                            .allow_fma = true,
                                            .allow_fp_reassoc = true},
                             false,
                             reinterpret_cast<const uint8_t*>(a_vals),
                             reinterpret_cast<const uint8_t*>(b_vals),
                             reinterpret_cast<const uint8_t*>(c_vals),
                             0,
                             -0.0,
                             true);
            } else {
                alignas(32) uint8_t o_out[256]{};
                OracleOptions vopts = opts;
                vopts.simd_mode = SimdMode::Avx2_256;
                vopts.allow_fma = true;
                vopts.allow_fp_reassoc = true;
                const uint64_t oargs[6] = {reinterpret_cast<uintptr_t>(a_vals),
                                           reinterpret_cast<uintptr_t>(b_vals),
                                           reinterpret_cast<uintptr_t>(c_vals),
                                           reinterpret_cast<uintptr_t>(o_out),
                                           0ULL,
                                           std::bit_cast<uint64_t>(-0.0)};
                V16_CHECK(eval_mach_program_oracle(p, oargs, vopts).ok);
            }
        }

        // V3 (30 seeded fuzzed 64-bit Vec* programs): random F64 + I64 DAGs + FMA + ReduceAdd
        {
            constexpr size_t kVecFuzz = 30;
            for (size_t tc = 0; tc < kVecFuzz; ++tc) {
                dct8::lexical_scope scope;
                CompileArena arena(scope);
                MachProgram p(arena);
                p.num_params = 6;
                const uint16_t pa = p.new_vreg(VRegBank::Gpr64);
                const uint16_t pb = p.new_vreg(VRegBank::Gpr64);
                const uint16_t pc = p.new_vreg(VRegBank::Gpr64);
                const uint16_t po = p.new_vreg(VRegBank::Gpr64);
                const uint16_t si = p.new_vreg(VRegBank::Gpr64);
                const uint16_t sf = p.new_vreg(VRegBank::Fpr64);

                const bool use_fma = (host_mode != SimdMode::Sse2_128) && ((tc & 1u) == 0u);
                const bool use_reassoc = ((tc % 3u) == 0u);
                const bool sse2_ok = !use_fma;

                std::vector<uint16_t> fpool = {
                    p.vec_load(VecElem::F64, pa, 0),
                    p.vec_load(VecElem::F64, pb, 0),
                    p.vec_load(VecElem::F64, pc, 0),
                    p.vec_splat(VecElem::F64, sf),
                    p.vec_splat(VecElem::F64),
                };
                std::vector<uint16_t> ipool = {
                    p.vec_load(VecElem::I64, pa, 0),
                    p.vec_load(VecElem::I64, pb, 0),
                    p.vec_splat(VecElem::I64, si),
                    p.vec_splat(VecElem::I64),
                };

                const uint32_t steps = 10u + rng.range(10u);
                for (uint32_t s = 0; s < steps; ++s) {
                    const uint16_t fa = fpool[rng.range(static_cast<uint32_t>(fpool.size()))];
                    const uint16_t fb = fpool[rng.range(static_cast<uint32_t>(fpool.size()))];
                    const uint16_t fc = fpool[rng.range(static_cast<uint32_t>(fpool.size()))];
                    const uint16_t ia = ipool[rng.range(static_cast<uint32_t>(ipool.size()))];
                    const uint16_t ib = ipool[rng.range(static_cast<uint32_t>(ipool.size()))];
                    switch (rng.range(9u)) {
                        case 0: fpool.push_back(p.vec_bin(MachOp::VecAdd, VecElem::F64, fa, fb)); break;
                        case 1: fpool.push_back(p.vec_bin(MachOp::VecSub, VecElem::F64, fa, fb)); break;
                        case 2: fpool.push_back(p.vec_bin(MachOp::VecMul, VecElem::F64, fa, fb)); break;
                        case 3: fpool.push_back(p.vec_bin(MachOp::VecMin, VecElem::F64, fa, fb)); break;
                        case 4: fpool.push_back(p.vec_bin(MachOp::VecMax, VecElem::F64, fa, fb)); break;
                        case 5: {
                            if (use_fma) {
                                fpool.push_back(p.vec_fma(fa, fb, fc, (rng.range(2u) == 1u)));
                            } else {
                                const uint16_t c25 = p.vec_splat(VecElem::F64, p.imm_f64(2.5));
                                const uint16_t d = p.vec_bin(MachOp::VecAdd, VecElem::F64, c25, fb);
                                fpool.push_back(p.vec_bin(MachOp::VecDiv, VecElem::F64, fa, d));
                            }
                            break;
                        }
                        case 6:
                            ipool.push_back(p.vec_bin(MachOp::VecAdd, VecElem::I64, ia, ib));
                            break;
                        case 7:
                            ipool.push_back(p.vec_bin(MachOp::VecSub, VecElem::I64, ia, ib));
                            break;
                        default: {
                            const uint16_t mv = p.new_vreg(VRegBank::Vec);
                            p.emit(MachInst{.op = MachOp::VecMov,
                                            .aux = static_cast<uint8_t>(VecElem::I64),
                                            .dst = mv,
                                            .lhs = ia});
                            ipool.push_back(mv);
                            break;
                        }
                    }
                }
                p.vec_store(VecElem::F64, po, 0, fpool.back());
                p.vec_store(VecElem::I64, po, static_cast<int32_t>(vb), ipool.back());
                uint16_t res = p.vec_reduce_add(VecElem::I64, ipool.back());
                if (use_reassoc) {
                    const uint16_t rf = p.vec_reduce_add(VecElem::F64, fpool.back());
                    const uint16_t fb = p.new_vreg(VRegBank::Gpr64);
                    p.emit(MachInst{.op = MachOp::BitcastF64ToI64, .dst = fb, .lhs = rf});
                    res = p.bin_i64(MachOp::XorI64, res, fb);
                }
                p.emit(MachInst{.op = MachOp::RetI64, .lhs = res});

                alignas(32) double fa_in[4]{};
                alignas(32) double fb_in[4]{};
                alignas(32) double fc_in[4]{};
                for (int k = 0; k < 4; ++k) {
                    fa_in[k] = static_cast<double>(rng.signed_range(-40, 40)) * 0.25;
                    fb_in[k] = static_cast<double>(rng.signed_range(1, 40)) * 0.25;
                    fc_in[k] = static_cast<double>(rng.signed_range(-40, 40)) * 0.25;
                }
                run_vec_prog(p,
                             CompileOptions{.simd_mode = host_mode,
                                            .allow_fma = use_fma,
                                            .allow_fp_reassoc = use_reassoc},
                             sse2_ok,
                             reinterpret_cast<const uint8_t*>(fa_in),
                             reinterpret_cast<const uint8_t*>(fb_in),
                             reinterpret_cast<const uint8_t*>(fc_in),
                             rng.signed_range(-500, 500),
                             static_cast<double>(rng.signed_range(-20, 20)) * 0.5);
            }
        }

        // V4: High Vec pressure (>20 simultaneously live Vec vregs across a 10-arg external call)
        {
            dct8::lexical_scope scope;
            CompileArena arena(scope);
            MachProgram p(arena);
            p.num_params = 6;
            const uint16_t pa = p.new_vreg(VRegBank::Gpr64);
            const uint16_t pb = p.new_vreg(VRegBank::Gpr64);
            [[maybe_unused]] const uint16_t pc = p.new_vreg(VRegBank::Gpr64);
            const uint16_t po = p.new_vreg(VRegBank::Gpr64);
            const uint16_t si = p.new_vreg(VRegBank::Gpr64);
            [[maybe_unused]] const uint16_t sf = p.new_vreg(VRegBank::Fpr64);

            constexpr int kLiveVecs = 22;
            uint16_t vs[kLiveVecs]{};
            for (int k = 0; k < kLiveVecs; ++k) {
                const uint16_t v0 = p.vec_load(VecElem::I64, (k & 1) ? pb : pa, 0);
                const uint16_t sp_i = p.vec_splat(VecElem::I64, p.add_imm(si, k * 7));
                vs[k] = p.vec_bin(MachOp::VecAdd, VecElem::I64, v0, sp_i);
            }
            const uint16_t ci =
                p.add_const_u64(reinterpret_cast<uint64_t>(&oracle_helper_10gpr), "h10");
            const uint16_t a_arr[10] = {
                p.imm_i64(1), p.imm_i64(2), p.imm_i64(3), p.imm_i64(4), p.imm_i64(5),
                p.imm_i64(6), p.imm_i64(7), p.imm_i64(8), p.imm_i64(9), si};
            const uint16_t cres = p.new_vreg(VRegBank::Gpr64);
            p.emit(MachInst{.op = MachOp::CallConstPtrI64,
                            .num_call_args = 10,
                            .dst = cres,
                            .const_idx = ci,
                            .call_arg_off = p.push_call_args(a_arr)});

            uint16_t acc = vs[0];
            for (int k = 1; k < kLiveVecs; ++k) {
                acc = p.vec_bin(MachOp::VecAdd, VecElem::I64, acc, vs[k]);
            }
            p.vec_store(VecElem::I64, po, 0, acc);
            const uint16_t vsum = p.vec_reduce_add(VecElem::I64, acc);
            p.emit(MachInst{.op = MachOp::RetI64, .lhs = p.bin_i64(MachOp::AddI64, vsum, cres)});

            alignas(32) int64_t qa[4] = {10, 20, 30, 40};
            alignas(32) int64_t qb[4] = {-5, 15, -25, 35};
            run_vec_prog(p,
                         CompileOptions{.simd_mode = host_mode},
                         true,
                         reinterpret_cast<const uint8_t*>(qa),
                         reinterpret_cast<const uint8_t*>(qb),
                         reinterpret_cast<const uint8_t*>(qb),
                         13,
                         0.0);

            {
                InspectArtifact ins_a;
                const CompiledArtifact art_a = compile_mach_program(
                    p, TargetArch::ARM64, CompileOptions{.simd_mode = SimdMode::Neon128}, &ins_a);
                check_no_nops(art_a, ins_a);
                bool saw_save_q = false;
                bool saw_callee_q = false;
                for (const auto& d : ins_a.disasm) {
                    if (d.mnemonic == "save caller_q") saw_save_q = true;
                    if (d.mnemonic == "str callee_q") saw_callee_q = true;
                }
                V16_CHECK(saw_save_q && saw_callee_q);
            }
            {
                InspectArtifact ins_x;
                const CompiledArtifact art_x = compile_mach_program(
                    p, TargetArch::X86_64, CompileOptions{.simd_mode = SimdMode::Avx2_256}, &ins_x);
                check_no_nops(art_x, ins_x);
                bool saw_align32 = false;
                bool saw_vzu = false;
                for (const auto& d : ins_x.disasm) {
                    if (d.mnemonic == "and rsp, -32" && d.hex_bytes == "4883e4e0") {
                        saw_align32 = true;
                    }
                    if (d.mnemonic == "vzeroupper" && d.hex_bytes == "c5f877") saw_vzu = true;
                }
                V16_CHECK(saw_align32 && saw_vzu);
            }
            {
                InspectArtifact ins_s;
                const CompiledArtifact art_s = compile_mach_program(
                    p, TargetArch::X86_64, CompileOptions{.simd_mode = SimdMode::Sse2_128}, &ins_s);
                check_no_nops(art_s, ins_s);
                bool saw_align32 = false;
                bool saw_vzu = false;
                bool saw_vec_spill = false;
                bool saw_vec_save = false;
                for (const auto& d : ins_s.disasm) {
                    if (d.mnemonic == "and rsp, -32") saw_align32 = true;
                    if (d.mnemonic == "vzeroupper") saw_vzu = true;
                    if (d.mnemonic == "st spill vec") saw_vec_spill = true;
                    if (d.mnemonic == "save caller_vec") saw_vec_save = true;
                }
                V16_CHECK(!saw_align32 && !saw_vzu && saw_vec_spill && saw_vec_save);
            }
        }
    }

    // Verify 100% opcode coverage across ALL 71 MachOps in `mach_ops.def`!
    size_t covered_ops = 0;
    for (size_t i = 0; i < K_MACH_OP_COUNT; ++i) {
        if (op_hits[i] == 0u) {
            std::fprintf(stderr,
                         "MISSING ORACLE COVERAGE FOR MachOp: %.*s\n",
                         static_cast<int>(K_MACH_OP_TABLE[i].name.size()),
                         K_MACH_OP_TABLE[i].name.data());
        }
        V16_CHECK(op_hits[i] > 0u);
        ++covered_ops;
    }
    V16_CHECK(total_progs >= 240u);
    std::printf(
        "  [OK] Dual-ISA Differential Oracle passed: %zu progs, %zu runs, %zu/%zu MachOps!\n",
        total_progs,
        total_runs,
        covered_ops,
        K_MACH_OP_COUNT);
}

void test_vec_structural_encodings_regalloc_and_subpages() {
    // 1. Structural encoding checks:
    //    (a) `vzeroupper` before `CallBundleEntry` (skipped before `CallSelf*`) + VEX-128 scalar
    //    (b) ARM64 strict `fcmgt.2d + bsl/bit/bif` vs `allow_fp_reassoc` `fminnm.2d`
    {
        dct8::lexical_scope scope;
        CompileArena arena(scope);

        MachProgram cb_p(arena);
        cb_p.num_params = 2;
        const uint16_t cp0 = cb_p.new_vreg(VRegBank::Gpr64);
        const uint16_t cp1 = cb_p.new_vreg(VRegBank::Gpr64);
        const uint16_t cv = cb_p.vec_load(VecElem::I64, cp0, 0);
        const uint16_t cs = cb_p.vec_reduce_add(VecElem::I64, cv);
        const uint16_t cr = cb_p.new_vreg(VRegBank::Gpr64);
        const uint16_t cargs[1] = {cs};
        cb_p.emit_call_bundle(1, RetKind::I64, cr, cargs);
        const uint16_t l_base = cb_p.new_label();
        cb_p.br_cmp_imm(CondCode::Le, cp1, 0, l_base);
        const uint16_t sr = cb_p.new_vreg(VRegBank::Gpr64);
        const uint16_t sargs[2] = {cp0, cb_p.add_imm(cp1, -1)};
        cb_p.emit(MachInst{.op = MachOp::CallSelfI64,
                           .num_call_args = 2,
                           .dst = sr,
                           .call_arg_off = cb_p.push_call_args(sargs)});
        cb_p.emit(MachInst{.op = MachOp::RetI64, .lhs = cb_p.bin_i64(MachOp::AddI64, cr, sr)});
        cb_p.mark(l_base);
        cb_p.emit(MachInst{.op = MachOp::RetI64, .lhs = cr});

        InspectArtifact ins_cb;
        const CompiledArtifact art_cb = compile_mach_program(
            cb_p, TargetArch::X86_64, CompileOptions{.simd_mode = SimdMode::Avx2_256}, &ins_cb);
        check_no_nops(art_cb, ins_cb);
        bool vzu_before_bundle = false;
        bool vzu_before_self = false;
        for (size_t i = 1; i < ins_cb.disasm.size(); ++i) {
            if (ins_cb.disasm[i].mnemonic.starts_with("call bundle#")) {
                if (ins_cb.disasm[i - 1].mnemonic == "vzeroupper") vzu_before_bundle = true;
            }
            if (ins_cb.disasm[i].mnemonic == "call self") {
                if (ins_cb.disasm[i - 1].mnemonic == "vzeroupper") vzu_before_self = true;
            }
        }
        V16_CHECK(vzu_before_bundle && !vzu_before_self);

        MachProgram sc_p(arena);
        sc_p.ret_kind = RetKind::F64;
        sc_p.num_params = 1;
        const uint16_t sc_c = sc_p.new_vreg(VRegBank::Gpr64);
        const uint16_t f1 = sc_p.imm_f64(1.25);
        const uint16_t f2 = sc_p.imm_f64(2.5);
        const uint16_t fsel = sc_p.new_vreg(VRegBank::Fpr64);
        sc_p.emit(MachInst{
            .op = MachOp::SelectF64, .dst = fsel, .lhs = f1, .rhs = f2, .fn_vreg = sc_c});
        sc_p.emit(MachInst{.op = MachOp::RetF64, .lhs = fsel});
        InspectArtifact ins_sc;
        const CompiledArtifact art_sc = compile_mach_program(
            sc_p, TargetArch::X86_64, CompileOptions{.simd_mode = SimdMode::Avx2_256}, &ins_sc);
        check_no_nops(art_sc, ins_sc);
        bool saw_vex_const = false;
        bool saw_dyn_jnz = false;
        bool saw_sc_vzu = false;
        for (size_t i = 0; i < ins_sc.disasm.size(); ++i) {
            const auto& d = ins_sc.disasm[i];
            if (d.mnemonic == "vmovsd [rip]" && d.hex_bytes.size() == 16 &&
                d.hex_bytes.starts_with("c5")) {
                saw_vex_const = true;
            }
            if (d.mnemonic == "jnz +skip" && i + 1 < ins_sc.disasm.size()) {
                const auto& nxt = ins_sc.disasm[i + 1];
                const auto rel8 = static_cast<unsigned>(
                    std::strtoul(d.hex_bytes.substr(2, 2).c_str(), nullptr, 16));
                if (nxt.mnemonic == "vmovapd" && rel8 == nxt.hex_bytes.size() / 2u) {
                    saw_dyn_jnz = true;
                }
            }
            if (d.mnemonic == "vzeroupper") saw_sc_vzu = true;
        }
        V16_CHECK(saw_vex_const && saw_dyn_jnz && !saw_sc_vzu);

        MachProgram mm_p(arena);
        mm_p.num_params = 2;
        const uint16_t mp0 = mm_p.new_vreg(VRegBank::Gpr64);
        const uint16_t mp1 = mm_p.new_vreg(VRegBank::Gpr64);
        const uint16_t ma = mm_p.vec_load(VecElem::F64, mp0, 0);
        const uint16_t mb = mm_p.vec_load(VecElem::F64, mp0, 16);
        mm_p.vec_store(VecElem::F64, mp1, 0, mm_p.vec_bin(MachOp::VecMin, VecElem::F64, ma, mb));
        mm_p.emit(MachInst{.op = MachOp::RetI64, .lhs = mm_p.imm_i64(0)});
        InspectArtifact ins_strict;
        InspectArtifact ins_fast;
        V16_CHECK(
            compile_mach_program(
                mm_p,
                TargetArch::ARM64,
                CompileOptions{.simd_mode = SimdMode::Neon128, .allow_fp_reassoc = false},
                &ins_strict)
                .ok());
        V16_CHECK(
            compile_mach_program(
                mm_p,
                TargetArch::ARM64,
                CompileOptions{.simd_mode = SimdMode::Neon128, .allow_fp_reassoc = true},
                &ins_fast)
                .ok());
        bool saw_fcmgt = false;
        bool saw_sel = false;
        bool saw_fminnm_strict = false;
        bool saw_fminnm_fast = false;
        for (const auto& d : ins_strict.disasm) {
            if (d.mnemonic == "fcmgt.2d") saw_fcmgt = true;
            if (d.mnemonic == "bsl.16b" || d.mnemonic == "bit.16b" || d.mnemonic == "bif.16b") {
                saw_sel = true;
            }
            if (d.mnemonic == "fminnm.2d") saw_fminnm_strict = true;
        }
        for (const auto& d : ins_fast.disasm) {
            if (d.mnemonic == "fminnm.2d") saw_fminnm_fast = true;
        }
        V16_CHECK(saw_fcmgt && saw_sel && !saw_fminnm_strict && saw_fminnm_fast);
    }

    // 2. QBE ParallelMoveResolver exhaustive tests
    {
        using detail::MoveLoc;
        using detail::ParallelMove;
        using detail::resolve_parallel_moves;

        auto verify_pmoves = [](std::initializer_list<ParallelMove> init_moves, uint8_t scratch) {
            std::array<int64_t, 16> before_reg{};
            std::array<int64_t, 16> after_reg{};
            std::array<int64_t, 16> before_mem{};
            std::array<int64_t, 16> after_mem{};
            for (size_t i = 0; i < 16; ++i) {
                before_reg[i] = 100 + static_cast<int64_t>(i);
                before_mem[i] = 500 + static_cast<int64_t>(i);
            }
            after_reg = before_reg;
            after_mem = before_mem;

            std::vector<ParallelMove> work(init_moves.begin(), init_moves.end());
            resolve_parallel_moves(
                std::span<ParallelMove>(work.data(), work.size()),
                scratch,
                [&](const MoveLoc& dst, const MoveLoc& src) noexcept {
                    const int64_t v = (src.kind == MoveLoc::Kind::Reg)
                        ? after_reg[src.reg]
                        : after_mem[static_cast<size_t>(src.offset)];
                    if (dst.kind == MoveLoc::Kind::Reg) {
                        after_reg[dst.reg] = v;
                    } else {
                        after_mem[static_cast<size_t>(dst.offset)] = v;
                    }
                });
            for (const auto& m : init_moves) {
                const int64_t exp = (m.src.kind == MoveLoc::Kind::Reg)
                    ? before_reg[m.src.reg]
                    : before_mem[static_cast<size_t>(m.src.offset)];
                const int64_t got = (m.dst.kind == MoveLoc::Kind::Reg)
                    ? after_reg[m.dst.reg]
                    : after_mem[static_cast<size_t>(m.dst.offset)];
                V16_CHECK(got == exp);
            }
        };
        auto R = [](uint8_t r) { return MoveLoc{MoveLoc::Kind::Reg, r, 0, 0}; };
        auto M = [](int32_t o) { return MoveLoc{MoveLoc::Kind::Mem, 0, o, 0}; };
        verify_pmoves({{R(0), R(1)}, {R(1), R(0)}}, 15);
        verify_pmoves({{R(0), R(1)}, {R(1), R(2)}, {R(2), R(0)}}, 15);
        verify_pmoves({{R(0), R(1)}, {R(1), R(2)}, {R(2), R(3)}, {R(3), R(0)}}, 15);
        verify_pmoves({{R(0), R(1)}, {R(1), R(2)}, {R(2), R(3)}}, 15);
        verify_pmoves({{R(4), R(0)}, {R(0), R(1)}, {R(1), R(0)}, {R(2), R(2)}}, 15);
        verify_pmoves({{R(0), R(1)},
                       {R(1), R(0)},
                       {R(2), R(3)},
                       {R(3), R(4)},
                       {R(4), R(2)},
                       {M(0), R(0)},
                       {R(5), M(1)}},
                      15);
    }

    // 3. TPDE `ra_remat` + MIR loop-depth weights + Maglev BB-liveness across loop back-edges
    {
        dct8::lexical_scope scope;
        CompileArena arena(scope);
        MachProgram p(arena);
        p.num_params = 2;
        const uint16_t vn = p.new_vreg(VRegBank::Gpr64);
        const uint16_t vs = p.new_vreg(VRegBank::Gpr64);

        uint16_t consts[16]{};
        for (int k = 0; k < 16; ++k) consts[k] = p.imm_i64(1000 + k * 13);
        uint16_t comp[14]{};
        for (int k = 0; k < 14; ++k) comp[k] = p.bin_i64(MachOp::AddI64, vs, p.imm_i64(k + 1));

        const uint16_t v_i = p.imm_i64(0);
        const uint16_t v_acc = p.imm_i64(0);
        const uint16_t l_top = p.new_label();
        const uint16_t l_done = p.new_label();
        p.mark(l_top);
        p.br_cmp(CondCode::Ge, v_i, vn, l_done);
        p.emit(MachInst{.op = MachOp::AddI64, .dst = v_acc, .lhs = v_acc, .rhs = vs});
        p.emit(MachInst{.op = MachOp::AddImmI64, .dst = v_i, .lhs = v_i, .imm32 = 1});
        p.jmp(l_top);
        p.mark(l_done);

        uint16_t out = v_acc;
        for (int k = 0; k < 14; ++k) out = p.bin_i64(MachOp::AddI64, out, comp[k]);
        for (int k = 0; k < 16; ++k) out = p.bin_i64(MachOp::XorI64, out, consts[k]);
        p.emit(MachInst{.op = MachOp::RetI64, .lhs = out});

        for (TargetArch arch : {TargetArch::ARM64, TargetArch::X86_64}) {
            InspectArtifact ins;
            const CompiledArtifact art = compile_mach_program(p, arch, &ins);
            check_no_nops(art, ins);
            V16_CHECK(!ins.reg_alloc[v_i].spilled);
            V16_CHECK(!ins.reg_alloc[v_acc].spilled);
            V16_CHECK(!ins.reg_alloc[vs].spilled);
            int remat_hits = 0;
            for (int k = 0; k < 16; ++k) {
                if (ins.reg_alloc[consts[k]].spilled && ins.reg_alloc[consts[k]].spill_offset < 0) {
                    ++remat_hits;
                }
            }
            V16_CHECK(remat_hits > 0);
        }
        ExecutableCode code = mat1(compile_mach_program(p, host_arch(), nullptr), "remat_loop");
        V16_CHECK(code.valid());
        const uint64_t oargs[2] = {50ULL, 17ULL};
        const auto orc = test_oracle::eval_mach_program_oracle(p, oargs);
        V16_CHECK(orc.ok);
        V16_CHECK(
            static_cast<uint64_t>(code.entry_as<int64_t (*)(int64_t, int64_t)>()(50, 17)) ==
            orc.val0);
    }

    // 4. Formal-Verification Fixes (ARM64 >1 MiB cond branch, callee R_TLS save/restore, -0.0)
    {
        dct8::lexical_scope scope;
        CompileArena arena(scope);

        {
            dct8::lexical_scope big_scope;
            CompileArena big_arena(big_scope, 64ULL << 20);
            MachProgram bp(big_arena);
            bp.num_params = 1;
            const uint16_t p0 = bp.new_vreg(VRegBank::Gpr64);
            const uint16_t l_far = bp.new_label();
            bp.emit(MachInst{.op = MachOp::BranchZero, .lhs = p0, .target_label = l_far});
            const uint16_t acc = bp.imm_i64(1);
            for (int k = 0; k < 270000; ++k) {
                bp.emit(MachInst{.op = MachOp::AddImmI64, .dst = acc, .lhs = acc, .imm32 = 1});
            }
            bp.mark(l_far);
            bp.emit(MachInst{.op = MachOp::RetI64, .lhs = acc});
            const CompiledArtifact art = compile_mach_program(bp, TargetArch::ARM64, nullptr);
            V16_CHECK(!art.ok() && art.error &&
                      std::string_view(art.error).find("BRANCH_DISP_OVERFLOW_ARM64_COND") !=
                          std::string_view::npos);
        }

        // Bundle callee with `needs_tls = true` MUST save/restore `tls_gpr` (`x19`/`rbx`)!
        {
            MachProgram callee(arena);
            callee.num_params = 1;
            const uint16_t cp = callee.new_vreg(VRegBank::Gpr64);
            const uint16_t c_tls = callee.pin_tls_vreg();
            callee.emit(MachInst{.op = MachOp::MovImm64, .dst = c_tls, .imm64 = 0x1234});
            callee.emit(
                MachInst{.op = MachOp::RetI64, .lhs = callee.bin_i64(MachOp::AddI64, cp, c_tls)});

            MachProgram caller(arena);
            caller.num_params = 1;
            const uint16_t p0 = caller.new_vreg(VRegBank::Gpr64);
            uint16_t keep[12]{};
            for (int k = 0; k < 12; ++k) keep[k] = caller.add_imm(p0, (k + 1) * 11);
            const uint16_t r_call = caller.new_vreg(VRegBank::Gpr64);
            const uint16_t ca[1] = {p0};
            caller.emit_call_bundle(1, RetKind::I64, r_call, ca);
            uint16_t sum = r_call;
            for (int k = 0; k < 12; ++k) sum = caller.bin_i64(MachOp::AddI64, sum, keep[k]);
            caller.emit(MachInst{.op = MachOp::RetI64, .lhs = sum});

            for (TargetArch arch : {TargetArch::ARM64, TargetArch::X86_64}) {
                InspectArtifact ins;
                const CompiledArtifact art = compile_mach_program(callee, arch, &ins);
                check_no_nops(art, ins);
                bool saved_callee = false;
                for (const auto& d : ins.disasm) {
                    if (d.mnemonic == "str callee_x" || d.mnemonic == "save callee") {
                        saved_callee = true;
                    }
                }
                V16_CHECK(saved_callee);
            }
            const CompiledArtifact a0 = compile_mach_program(caller, host_arch(), nullptr);
            const CompiledArtifact a1 = compile_mach_program(callee, host_arch(), nullptr);
            const CodeEntrySpec specs[2] = {{&a0, "f10_caller"}, {&a1, "f10_callee"}};
            ExecutableCode code = materialize(specs);
            V16_CHECK(code.valid());
            int64_t exp = 7 + 0x1234;
            for (int k = 0; k < 12; ++k) exp += 7 + (k + 1) * 11;
            V16_CHECK(code.entry_as<int64_t (*)(int64_t)>(0)(7) == exp);
        }

        if (host_simd_witness().can_splice_f64()) {
            const VecStep sum_steps[] = {
                {VecOp::LoadF64, 1, 0, 0},
                {VecOp::AddF64, 0, 0, 1},
            };
            ExecutableCode h_negz =
                mat1(splice_vec_reduce_f64(arena, sum_steps, host_arch()), "vec_neg_zero");
            V16_CHECK(h_negz.valid());
            const size_t n = host_simd_witness().step_f64() * 2u;
            std::vector<double> neg_zeros(n, -0.0);
            const uint64_t tape[1] = {reinterpret_cast<uintptr_t>(neg_zeros.data())};
            const double res_neg =
                h_negz.entry_as<VecReduceF64Fn>()(static_cast<intptr_t>(n * 8u), tape, -0.0);
            V16_CHECK(std::bit_cast<uint64_t>(res_neg) == 0x8000000000000000ULL);
            const double res_pos =
                h_negz.entry_as<VecReduceF64Fn>()(static_cast<intptr_t>(n * 8u), tape, +0.0);
            V16_CHECK(std::bit_cast<uint64_t>(res_pos) == 0x0000000000000000ULL);
        }
    }

    // 5. 64 KiB Recyclable Code Sub-Pages test
    {
        dct8::lexical_scope scope;
        CompileArena arena(scope);
        MachProgram p_hot = build_loop_sum_program(arena);
        const CompiledArtifact art_hot = compile_mach_program(p_hot, host_arch(), nullptr);
        ExecutableCode pinned = mat1(art_hot, "pinned_hot");
        V16_CHECK(pinned.valid());
        const ExecutablePoolStats st_before = executable_pool_stats();
        V16_CHECK(st_before.subpage_bytes == K_CODE_SUBPAGE_BYTES);

        MachProgram p_dyn(arena);
        p_dyn.num_params = 1;
        const uint16_t p0 = p_dyn.new_vreg(VRegBank::Gpr64);
        uint16_t acc = p0;
        for (int k = 0; k < 400; ++k) acc = p_dyn.add_imm(acc, 1);
        p_dyn.emit(MachInst{.op = MachOp::RetI64, .lhs = acc});
        const CompiledArtifact art_dyn = compile_mach_program(p_dyn, host_arch(), nullptr);
        V16_CHECK(art_dyn.ok() && art_dyn.code_size() >= 1024u);

        uintptr_t min_pc = std::numeric_limits<uintptr_t>::max();
        uintptr_t max_pc = 0;
        bool saw_addr_reuse = false;
        uintptr_t first_dyn_pc = 0;
        for (int iter = 0; iter < 160; ++iter) {
            ExecutableCode dyn = mat1(art_dyn, "dyn_closure");
            V16_CHECK(dyn.valid());
            const auto pc = reinterpret_cast<uintptr_t>(dyn.entry_as<void*>(0));
            if (iter == 0) first_dyn_pc = pc;
            else if (pc == first_dyn_pc) saw_addr_reuse = true;
            if (pc < min_pc) min_pc = pc;
            if (pc > max_pc) max_pc = pc;
            V16_CHECK(dyn.entry_as<int64_t (*)(int64_t)>()(iter) == iter + 400);
        }
        const ExecutablePoolStats st_after = executable_pool_stats();
        V16_CHECK(st_after.recycled_subpages > st_before.recycled_subpages);
        V16_CHECK(st_after.active_slabs == st_before.active_slabs);
        V16_CHECK(saw_addr_reuse || (max_pc - min_pc) < (2ULL << 20));
        int64_t ref = 0;
        for (int64_t i = 0; i < 20; ++i) ref += (i * 3) ^ (i >> 1);
        V16_CHECK(pinned.entry_as<int64_t (*)(int64_t)>()(20) == ref);
    }

    // 6. High-pressure spilled VecMin/VecMax/VecFma & TPDE-remat `SelectI64(0)` regression tests
    {
        auto run_host_oracle_vec = [](const MachProgram& prog,
                                      CompileOptions opts,
                                      std::span<const uint8_t> in_bytes,
                                      size_t out_bytes) {
            std::vector<uint8_t> mem_jit(in_bytes.size() + out_bytes, 0);
            std::vector<uint8_t> mem_orc(in_bytes.size() + out_bytes, 0);
            std::memcpy(mem_jit.data(), in_bytes.data(), in_bytes.size());
            std::memcpy(mem_orc.data(), in_bytes.data(), in_bytes.size());
            const CompiledArtifact art = compile_mach_program(prog, host_arch(), opts, nullptr);
            V16_CHECK(art.ok());
            ExecutableCode code = mat1(art, "spill_vec_reg");
            V16_CHECK(code.valid());
            const auto jit_r = static_cast<uint64_t>(
                code.entry_as<int64_t (*)(uintptr_t, uintptr_t)>()(
                    reinterpret_cast<uintptr_t>(mem_jit.data()),
                    reinterpret_cast<uintptr_t>(mem_jit.data() + in_bytes.size())));
            const uint64_t oargs[2] = {
                reinterpret_cast<uintptr_t>(mem_orc.data()),
                reinterpret_cast<uintptr_t>(mem_orc.data() + in_bytes.size()),
            };
            const test_oracle::OracleOptions oopts{
                .simd_mode = opts.simd_mode,
                .allow_fma = opts.allow_fma,
                .allow_fp_reassoc = opts.allow_fp_reassoc,
            };
            const auto orc = test_oracle::eval_mach_program_oracle(prog, oargs, oopts);
            V16_CHECK(orc.ok);
            V16_CHECK(jit_r == orc.val0);
            V16_CHECK(std::memcmp(mem_jit.data() + in_bytes.size(),
                                  mem_orc.data() + in_bytes.size(),
                                  out_bytes) == 0);
        };

        for (SimdMode sm : {SimdMode::Avx2_256, SimdMode::Sse2_128, SimdMode::Neon128}) {
            const TargetArch arch =
                (sm == SimdMode::Neon128) ? TargetArch::ARM64 : TargetArch::X86_64;
            const uint32_t vb = simd_vec_bytes(sm);
            const bool do_fma = (sm != SimdMode::Sse2_128);
            dct8::lexical_scope scope;
            CompileArena arena(scope);
            MachProgram p(arena);
            p.num_params = 2;
            const uint16_t p_in = p.new_vreg(VRegBank::Gpr64);
            const uint16_t p_out = p.new_vreg(VRegBank::Gpr64);
            const uint16_t va = p.vec_load(VecElem::F64, p_in, static_cast<int32_t>(26u * vb));
            const uint16_t vb_v = p.vec_load(VecElem::F64, p_in, static_cast<int32_t>(27u * vb));
            const uint16_t vc = p.vec_load(VecElem::F64, p_in, static_cast<int32_t>(28u * vb));

            uint16_t hot[26]{};
            const uint16_t l_lp = p.new_label();
            const uint16_t l_dn = p.new_label();
            const uint16_t iv = p.imm_i64(0);
            const uint16_t lim = p.imm_i64(4);
            for (int k = 0; k < 26; ++k) {
                const auto off_k = static_cast<int32_t>(static_cast<uint32_t>(k) * vb);
                hot[k] = p.vec_load(VecElem::I64, p_in, off_k);
            }
            p.mark(l_lp);
            p.br_cmp(CondCode::Ge, iv, lim, l_dn);
            for (int k = 0; k < 26; ++k) {
                p.emit(MachInst{.op = MachOp::VecAdd,
                                .aux = static_cast<uint8_t>(VecElem::I64),
                                .dst = hot[k],
                                .lhs = hot[k],
                                .rhs = hot[(k + 1) % 26]});
            }
            p.emit(MachInst{.op = MachOp::AddImmI64, .dst = iv, .lhs = iv, .imm32 = 1});
            p.jmp(l_lp);
            p.mark(l_dn);

            const uint16_t v_min = p.vec_bin(MachOp::VecMin, VecElem::F64, va, vb_v);
            const uint16_t v_fma = do_fma ? p.vec_fma(va, vb_v, vc, false) : v_min;
            uint16_t acc = hot[0];
            for (int k = 1; k < 26; ++k) acc = p.vec_bin(MachOp::VecSub, VecElem::I64, acc, hot[k]);
            const uint16_t r_hot = p.vec_reduce_add(VecElem::I64, acc);
            p.vec_store(VecElem::F64, p_out, 0, v_min);
            p.vec_store(VecElem::F64, p_out, static_cast<int32_t>(vb), v_fma);
            p.emit(MachInst{.op = MachOp::RetI64, .lhs = r_hot});

            InspectArtifact ins;
            const CompileOptions opts{.simd_mode = sm, .allow_fma = do_fma};
            const CompiledArtifact art = compile_mach_program(p, arch, opts, &ins);
            check_no_nops(art, ins);
            V16_CHECK(ins.reg_alloc[va].spilled && ins.reg_alloc[vb_v].spilled &&
                      (!do_fma || ins.reg_alloc[vc].spilled));
            if (sm == SimdMode::Avx2_256) {
                bool saw_fma_mem = false;
                for (const auto& d : ins.disasm) {
                    if (d.mnemonic == "vfmadd231pd mem") saw_fma_mem = true;
                }
                V16_CHECK(saw_fma_mem);
            }
            const bool can_run =
                (arch == host_arch()) &&
                (sm != SimdMode::Avx2_256 || default_simd_mode(host_arch()) == SimdMode::Avx2_256);
            if (can_run) {
                std::vector<uint8_t> in_bytes(29u * vb, 0);
                for (size_t i = 0; i < 26u * vb; ++i) {
                    in_bytes[i] = static_cast<uint8_t>((i * 13u + 7u) & 0xFFu);
                }
                const double da[4] = {-0.0, -2.25, std::numeric_limits<double>::quiet_NaN(), 0.5};
                const double db[4] = {+0.0, 8.0, -1.5, 6.0};
                const double dc[4] = {10.0, -20.0, 30.0, -40.0};
                std::memcpy(in_bytes.data() + 26u * vb, da, vb);
                std::memcpy(in_bytes.data() + 27u * vb, db, vb);
                std::memcpy(in_bytes.data() + 28u * vb, dc, vb);
                run_host_oracle_vec(p, opts, in_bytes, 2u * vb);
            }
        }

        // `SelectI64` with TPDE-rematerialized `MovImm64(0)` preserves `ZF` on x86_64!
        {
            dct8::lexical_scope scope;
            CompileArena arena(scope);
            MachProgram p(arena);
            p.num_params = 2;
            const uint16_t p_cond = p.new_vreg(VRegBank::Gpr64);
            const uint16_t p_val = p.new_vreg(VRegBank::Gpr64);
            const uint16_t z0 = p.imm_i64(0);
            uint16_t hot[18]{};
            for (int k = 0; k < 18; ++k) hot[k] = p.add_imm(p_val, k + 1);
            const uint16_t l_lp = p.new_label();
            const uint16_t l_dn = p.new_label();
            const uint16_t iv = p.imm_i64(0);
            const uint16_t lim = p.imm_i64(3);
            p.mark(l_lp);
            p.br_cmp(CondCode::Ge, iv, lim, l_dn);
            for (int k = 0; k < 18; ++k) {
                p.emit(MachInst{
                    .op = MachOp::AddI64, .dst = hot[k], .lhs = hot[k], .rhs = hot[(k + 1) % 18]});
            }
            p.emit(MachInst{.op = MachOp::AddImmI64, .dst = iv, .lhs = iv, .imm32 = 1});
            p.jmp(l_lp);
            p.mark(l_dn);
            const uint16_t s1 = p.new_vreg(VRegBank::Gpr64);
            p.emit(MachInst{
                .op = MachOp::SelectI64, .dst = s1, .lhs = z0, .rhs = p_val, .fn_vreg = p_cond});
            const uint16_t s2 = p.new_vreg(VRegBank::Gpr64);
            p.emit(MachInst{
                .op = MachOp::SelectI64, .dst = s2, .lhs = p_val, .rhs = z0, .fn_vreg = p_cond});
            uint16_t acc =
                p.bin_i64(MachOp::AddI64, s1, p.bin_i64(MachOp::MulI64, s2, p.imm_i64(100)));
            for (int k = 0; k < 18; ++k) acc = p.bin_i64(MachOp::XorI64, acc, hot[k]);
            p.emit(MachInst{.op = MachOp::RetI64, .lhs = acc});

            InspectArtifact ins_x64;
            const CompiledArtifact art_x64 = compile_mach_program(p, TargetArch::X86_64, &ins_x64);
            check_no_nops(art_x64, ins_x64);
            V16_CHECK(ins_x64.reg_alloc[z0].spilled && ins_x64.reg_alloc[z0].spill_offset < 0);
            int cmov_checked = 0;
            bool in_select = false;
            for (const auto& d : ins_x64.disasm) {
                if (d.mnemonic == "test cond") {
                    in_select = true;
                } else if (d.mnemonic == "cmovnz") {
                    in_select = false;
                    ++cmov_checked;
                } else if (in_select) {
                    V16_CHECK(d.mnemonic != "xor r32,r32");
                }
            }
            V16_CHECK(cmov_checked == 2);

            ExecutableCode code =
                mat1(compile_mach_program(p, host_arch(), nullptr), "sel_remat_zero");
            V16_CHECK(code.valid());
            for (int64_t cond : {int64_t{0}, int64_t{1}, int64_t{-7}}) {
                const uint64_t oargs[2] = {static_cast<uint64_t>(cond), 42ULL};
                const auto orc = test_oracle::eval_mach_program_oracle(p, oargs);
                V16_CHECK(orc.ok);
                V16_CHECK(static_cast<uint64_t>(
                              code.entry_as<int64_t (*)(int64_t, int64_t)>()(cond, 42)) ==
                          orc.val0);
            }
        }
    }

    std::printf(
        "  [OK] Structural Vec encodings, ParallelMoveResolver, TPDE remat, subpages passed!\n");
}

} // namespace

int main() {
    std::printf("[test_substrate] Host=%s\n", arch_name(host_arch()).data());

    test_compile_arena_contracts();
    test_mach_ops_def_and_vreg_bank_contracts();
    test_deterministic_oom_sweep();
    test_production_zero_malloc();
    test_mach_differential_oracle();
    test_vec_structural_encodings_regalloc_and_subpages();

    {
        dct8::lexical_scope scope;
        CompileArena arena(scope);
        MachProgram loop_prog = build_loop_sum_program(arena);
        MachProgram fp_prog = build_full_fp_cold_and_6arg_program(arena);
        MachProgram fib_prog = build_recursive_fib_program(arena);
        MachProgram v2_prog = build_v2_extensions_program(arena);
        MachProgram arg12_prog = build_twelve_arg_caller(arena);

        for (TargetArch arch : {TargetArch::ARM64, TargetArch::X86_64}) {
            for (const MachProgram* mp : {&loop_prog, &fp_prog, &fib_prog, &v2_prog, &arg12_prog}) {
                InspectArtifact ins;
                CompiledArtifact art = compile_mach_program(*mp, arch, &ins);
                check_no_nops(art, ins);
                V16_CHECK(art.code_size() > 24);
            }
            InspectArtifact fp_ins;
            CompiledArtifact fp_art = compile_mach_program(fp_prog, arch, &fp_ins);
            V16_CHECK(fp_art.hot_code_bytes > 0 && fp_art.hot_code_bytes < fp_art.code_size());

            InspectArtifact v2_ins;
            CompiledArtifact v2_art = compile_mach_program(v2_prog, arch, &v2_ins);
            V16_CHECK(v2_art.ok());
            const uint8_t expected_tls = (arch == TargetArch::X86_64) ? 3u : 19u;
            V16_CHECK(v2_ins.reg_alloc[v2_prog.tls_vreg].phys_reg == expected_tls);
            V16_CHECK(!v2_ins.reg_alloc[v2_prog.tls_vreg].spilled);
            for (const auto& va : v2_ins.reg_alloc) {
                if (va.vreg != v2_prog.tls_vreg && !va.is_float && !va.spilled) {
                    V16_CHECK(va.phys_reg != expected_tls);
                }
            }
            if (arch == TargetArch::X86_64) {
                bool saw_compact_rbx = false;
                for (const auto& d : v2_ins.disasm) {
                    if (d.mnemonic == "mov r64,[m]" && d.hex_bytes.size() == 8) {
                        saw_compact_rbx = true;
                    }
                }
                V16_CHECK(saw_compact_rbx);
            }
            std::printf("  [OK] Symmetric %s backend verified (0 nop, Hot/Cold, R_TLS=%s)\n",
                        arch_name(arch).data(),
                        gpr_name(arch, expected_tls).data());
        }

        {
            MachProgram bad(arena);
            const uint16_t r = bad.slot_addr(FrameSlot{});
            bad.emit(MachInst{.op = MachOp::RetI64, .lhs = r});
            const CompiledArtifact bad_art = compile_mach_program(bad, host_arch(), nullptr);
            V16_CHECK(!bad_art.ok() && bad_art.error &&
                      std::string_view(bad_art.error).find("VERIFY_STACK_SLOT_OOB") !=
                          std::string_view::npos);

            MachProgram bad_sh(arena);
            const uint16_t x = bad_sh.imm_i64(1);
            [[maybe_unused]] const uint16_t bad_r = bad_sh.sh_imm(ShiftKind::Shl, x, 64);
            V16_CHECK(!compile_mach_program(bad_sh, host_arch(), nullptr).ok());
        }

        {
            ExecutableCode e_loop =
                mat1(compile_mach_program(loop_prog, host_arch(), nullptr), "test_loop");
            V16_CHECK(e_loop.valid());
            int64_t ref_sum = 0;
            for (int64_t i = 0; i < 1000; ++i) ref_sum += (i * 3) ^ (i >> 1);
            V16_CHECK(e_loop.entry_as<int64_t (*)(int64_t)>()(1000) == ref_sum);

            ExecutableCode e_fp =
                mat1(compile_mach_program(fp_prog, host_arch(), nullptr), "test_fp");
            V16_CHECK(e_fp.valid());
            double arr[6] = {-4.0, 9.0, -16.0, 25.0, 1.0, 4.0};
            double ref[6];
            std::memcpy(ref, arr, sizeof(arr));
            double racc = 0.25;
            for (int64_t i = 0; i < 6; ++i) {
                const double fsq = std::sqrt(std::fabs(ref[i]));
                const double fsn = std::sin(fsq);
                racc += (fsn > 0.0) ? fsn : fsq;
                ref[i] = racc;
                if (i == 2) racc += static_cast<double>(dummy_cold_helper(i, 6));
            }
            const int64_t slots[2] = {7, 9};
            const auto exp = static_cast<int64_t>(
                std::bit_cast<uint64_t>(racc) ^
                static_cast<uint64_t>(helper_six_args(1, 2, 3, 4, 5, slots)));
            using FpFn = int64_t (*)(double*, int64_t);
            const int64_t got = e_fp.entry_as<FpFn>()(arr, 6);
            V16_CHECK(got == exp);
            for (int i = 0; i < 6; ++i) V16_CHECK(std::abs(arr[i] - ref[i]) < 1e-12);

            ExecutableCode e_fib =
                mat1(compile_mach_program(fib_prog, host_arch(), nullptr), "test_fib");
            V16_CHECK(e_fib.valid());
            V16_CHECK(e_fib.entry_as<int64_t (*)(int64_t)>()(20) == 6765);

            ExecutableCode e_v2 =
                mat1(compile_mach_program(v2_prog, host_arch(), nullptr), "test_v2_ext");
            V16_CHECK(e_v2.valid());
            uint8_t cards[64]{};
            uint16_t u16s[4] = {0x1111, 0xFFFF, 0x2222, 0x3333};
            int64_t slot_buf[16]{};
            slot_buf[1] = 1000;
            slot_buf[8] = 777;
            const uint64_t test_val = (3ULL << 22u) | (19ULL << 9u) | (1ULL << 5u);
            using V2Fn = int64_t (*)(uint8_t*, uint16_t*, int64_t*, uint64_t);
            const int64_t v2_got = e_v2.entry_as<V2Fn>()(cards, u16s, slot_buf, test_val);
            V16_CHECK(v2_got == 67442);
            V16_CHECK(cards[19] == 1 && cards[3] == 0x5A);
            V16_CHECK(slot_buf[1] == 1007);

            ExecutableCode e_12 =
                mat1(compile_mach_program(arg12_prog, host_arch(), nullptr), "test_12args");
            V16_CHECK(e_12.valid());
            const int64_t exp12 =
                helper_twelve_args(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1.5, 2.25);
            V16_CHECK(e_12.entry_as<int64_t (*)()>()() == exp12);
            std::printf(
                "  [OK] Native %s execution passed: loop=%lld, v2=%lld, 12arg=%lld, fib(20)=6765\n",
                arch_name(host_arch()).data(),
                static_cast<long long>(ref_sum),
                static_cast<long long>(v2_got),
                static_cast<long long>(exp12));
        }
    }

    test_bundle_contracts();
    test_tile_kernels();
    test_multithread_wx();

    // Verify direct DCT8 lexical_arena scratch integration + Highway f64 dot
    {
        const auto& tk = tile_kernels();
        std::vector<double> a(kL1TileElems);
        std::vector<double> b(kL1TileElems);
        std::vector<double> c(kL1TileElems);
        for (size_t i = 0; i < kL1TileElems; ++i) {
            a[i] = static_cast<double>(i) * 0.5;
            b[i] = 2.0;
        }
        tk.scale_bias_f64(c.data(), a.data(), 3.0, 1.0, kL1TileElems);
        const double s = tk.dot_f64(c.data(), b.data(), kL1TileElems);
        double ref = 0.0;
        for (size_t i = 0; i < kL1TileElems; ++i) {
            ref += (static_cast<double>(i) * 0.5 * 3.0 + 1.0) * 2.0;
        }
        V16_CHECK(std::abs(s - ref) < 1e-7);
        V16_CHECK(dct8::lexical_arena::cage_base() != 0 ||
                  !dct8::lexical_arena::in_cage(a.data()));
    }

    // Verify Highway Vector Copy-and-Patch Loop Synthesizer (ARM64 + X86_64 codegen & execution)
    {
        dct8::lexical_scope scope;
        CompileArena arena(scope);
        const VecStep soft_clip[] = {
            {VecOp::BcastF64, 0, 0, 0}, {VecOp::LoadF64, 1, 0, 0}, {VecOp::BcastF64, 2, 0, 0},
            {VecOp::FmaF64, 0, 1, 2},   {VecOp::BcastF64, 1, 0, 0}, {VecOp::MaxF64, 0, 0, 1},
            {VecOp::BcastF64, 1, 0, 0}, {VecOp::MinF64, 0, 0, 1},  {VecOp::StoreF64, 0, 0, 0},
        };
        const auto& hw = host_simd_witness();
        V16_CHECK(splice_vec_loop(arena, soft_clip, TargetArch::ARM64).ok());
        const auto w_x64_avx2 = HostSimdWitness::for_testing(SimdTier::Avx2,
                                                             TargetArch::X86_64,
                                                             4,
                                                             2,
                                                             true,
                                                             0,
                                                             stencils::kTable_x86_64,
                                                             nullptr,
                                                             hw.primary_reduction_kernels);
        V16_CHECK(splice_vec_loop(arena, soft_clip, w_x64_avx2).ok());

        constexpr size_t kNumElems = 259;
        double x[kNumElems];
        double out[kNumElems] = {};
        for (size_t i = 0; i < kNumElems; ++i) {
            x[i] = (static_cast<double>(i) - 120.0) * 0.02;
        }
        auto bcast = [](double v) { return std::bit_cast<uint64_t>(v); };
        const uint64_t tape_sc[6] = {bcast(0.15),
                                     reinterpret_cast<uintptr_t>(x),
                                     bcast(1.5),
                                     bcast(-1.0),
                                     bcast(1.0),
                                     reinterpret_cast<uintptr_t>(out)};
        const VecStep cov_red[] = {
            {VecOp::LoadF64, 1, 0, 0}, {VecOp::BcastF64, 2, 0, 0}, {VecOp::SubF64, 1, 1, 2},
            {VecOp::LoadF64, 2, 0, 0}, {VecOp::BcastF64, 3, 0, 0}, {VecOp::SubF64, 2, 2, 3},
            {VecOp::FmaF64, 0, 1, 2},
        };
        if (hw.can_splice_f64()) {
            ExecutableCode h_sc =
                mat1(splice_vec_loop(arena, soft_clip, host_arch()), "vec_soft_clip");
            V16_CHECK(h_sc.valid());
            const size_t vec_n = kNumElems & ~(hw.step_f64() - 1);
            h_sc.entry_as<VecLoopFn>()(static_cast<intptr_t>(vec_n * 8u), tape_sc);
            for (size_t i = vec_n; i < kNumElems; ++i) {
                out[i] = std::min(std::max(x[i] * 1.5 + 0.15, -1.0), 1.0);
            }
            for (size_t i = 0; i < kNumElems; ++i) {
                V16_CHECK(
                    std::abs(out[i] - std::min(std::max(x[i] * 1.5 + 0.15, -1.0), 1.0)) < 1e-12);
            }

            ExecutableCode h_red =
                mat1(splice_vec_reduce_f64(arena, cov_red, host_arch()), "vec_cov_red");
            V16_CHECK(h_red.valid());
            const uint64_t tape_red[4] = {reinterpret_cast<uintptr_t>(x),
                                          bcast(0.25),
                                          reinterpret_cast<uintptr_t>(out),
                                          bcast(-0.1)};
            double acc =
                h_red.entry_as<VecReduceF64Fn>()(static_cast<intptr_t>(vec_n * 8u), tape_red, 5.0);
            for (size_t i = vec_n; i < kNumElems; ++i) {
                acc += (x[i] - 0.25) * (out[i] - (-0.1));
            }
            double ref_acc = 5.0;
            for (size_t i = 0; i < kNumElems; ++i) ref_acc += (x[i] - 0.25) * (out[i] - (-0.1));
            V16_CHECK(std::abs(acc - ref_acc) < 1e-9);

            for (uint8_t uf : {uint8_t{2}, uint8_t{4}, uint8_t{8}}) {
                const auto w_u = HostSimdWitness::for_testing(hw.tier,
                                                              host_arch(),
                                                              2,
                                                              uf,
                                                              false,
                                                              0,
                                                              hw.primary_stencils,
                                                              hw.large_buf_stencils,
                                                              hw.primary_reduction_kernels);
                ExecutableCode hu =
                    mat1(splice_vec_reduce_f64(arena, cov_red, w_u), "vec_cov_unroll");
                V16_CHECK(hu.valid());
                const size_t vn = kNumElems & ~(w_u.step_f64() - 1);
                double a_u =
                    hu.entry_as<VecReduceF64Fn>()(static_cast<intptr_t>(vn * 8u), tape_red, 5.0);
                for (size_t i = vn; i < kNumElems; ++i) {
                    a_u += (x[i] - 0.25) * (out[i] - (-0.1));
                }
                V16_CHECK(std::abs(a_u - ref_acc) < 1e-9);
            }
        }

        const auto w_scalar = HostSimdWitness::for_testing(SimdTier::Scalar,
                                                           host_arch(),
                                                           1,
                                                           1,
                                                           false,
                                                           0,
                                                           nullptr,
                                                           nullptr,
                                                           hw.primary_reduction_kernels);
        V16_CHECK(!w_scalar.can_splice_f64() && !splice_vec_loop(arena, soft_clip, w_scalar).ok());

        auto has_vzu = [](const CompiledArtifact& a) {
            const auto& b = a.raw_buffer;
            for (size_t i = 0; i + 3 <= b.size(); ++i) {
                if (b[i] == 0xC5 && b[i + 1] == 0xF8 && b[i + 2] == 0x77) return true;
            }
            return false;
        };
        const auto w_x64_vzu = HostSimdWitness::for_testing(SimdTier::Avx2,
                                                            TargetArch::X86_64,
                                                            4,
                                                            2,
                                                            true,
                                                            0,
                                                            stencils::kTable_x86_64,
                                                            nullptr,
                                                            hw.primary_reduction_kernels);
        const auto w_x64_novzu = HostSimdWitness::for_testing(SimdTier::Avx2,
                                                              TargetArch::X86_64,
                                                              4,
                                                              1,
                                                              false,
                                                              0,
                                                              stencils::kTable_x86_64,
                                                              nullptr,
                                                              hw.primary_reduction_kernels);
        V16_CHECK(has_vzu(splice_vec_loop(arena, soft_clip, w_x64_vzu)));
        V16_CHECK(!has_vzu(splice_vec_loop(arena, soft_clip, w_x64_novzu)));

        std::printf(
            "  [OK] HostSimdWitness (%s, lanes=%u, unroll=%u, step=%zu) + Copy-and-Patch passed!\n",
            simd_tier_name(hw.tier).data(),
            hw.lanes_f64,
            hw.unroll_factor,
            hw.step_f64());
    }

    // Pure-substrate ExternalSpanView 64B / 8B-aligned slot POD contract (zero <Python.h>)
    {
        static_assert(
            sizeof(ExternalSpanView) == 64 && alignof(ExternalSpanView) == 8,
            "ExternalSpanView must keep 8B alignment for 8B-aligned MachProgram FrameSlots");
        alignas(16) uint8_t raw_buf[80]{};
        auto* odd8_slot = reinterpret_cast<ExternalSpanView*>(raw_buf + 8);
        V16_CHECK((reinterpret_cast<uintptr_t>(odd8_slot) & 15u) == 8u);
        auto populate_view = [](ExternalSpanView* out, const uint8_t* valid_ptr) noexcept {
            ExternalSpanView tmp{};
            tmp.dtype = SpanDType::F64;
            tmp.len = 4;
            tmp.byte_stride = 8;
            tmp.validity_bits = valid_ptr;
            tmp.flags = SPAN_FLAG_WRITABLE | SPAN_FLAG_ARROW | SPAN_FLAG_CONTIGUOUS;
            *out = tmp;
        };
        uint8_t fake_valid = 0xFFu;
        populate_view(odd8_slot, &fake_valid);
        ExternalSpanView v = *odd8_slot;
        ExternalSpanView empty_v{};
        V16_CHECK(!empty_v.ok() && !empty_v.has_nulls() && !empty_v.is_writable());
        V16_CHECK(v.ok() && v.is_writable() && v.has_nulls());
        V16_CHECK(span_dtype_elem_bytes(SpanDType::F64) == 8);
        V16_CHECK(span_dtype_elem_bytes(SpanDType::U8) == 1);
        V16_CHECK(span_dtype_elem_bytes(SpanDType::Utf8Arrow32) == 4);
        V16_CHECK(span_dtype_elem_bytes(SpanDType::Utf8Arrow64) == 8);
        V16_CHECK(span_dtype_elem_bytes(SpanDType::BoolBitArrow) == 0);

        for (TargetArch arch : {TargetArch::ARM64, TargetArch::X86_64}) {
            dct8::lexical_scope scope;
            CompileArena arena(scope);
            MachProgram p(arena);
            p.num_params = 3;
            const uint16_t v_hot = p.new_vreg(false);
            [[maybe_unused]] const uint16_t v_unused = p.new_vreg(false);
            const uint16_t v_disc_cold = p.new_vreg(false);
            const uint16_t l_disc = p.new_label();
            p.emit(MachInst{.op = MachOp::RetI64, .lhs = v_hot});
            p.mark_cold(l_disc);
            p.emit(MachInst{.op = MachOp::RetI64, .lhs = p.add_imm(v_disc_cold, 1)});

            InspectArtifact insp;
            CompiledArtifact art = compile_mach_program(p, arch, &insp);
            V16_CHECK(art.ok());
            V16_CHECK(insp.reg_alloc.size() > v_disc_cold);
            const auto& ra_unused = insp.reg_alloc[v_unused];
            const auto& ra_cold = insp.reg_alloc[v_disc_cold];
            V16_CHECK(!ra_unused.spilled && ra_unused.phys_reg == 0xFF);
            V16_CHECK(ra_cold.spilled || ra_cold.phys_reg != 0xFF);
            V16_CHECK(ra_cold.live_start == 0u && ra_cold.live_end > 0u);
        }
        std::printf(
            "  [OK] ExternalSpanView 8B-slot + disconnected-cold param liveness passed!\n");
    }

    std::printf("[test_substrate] ALL PASSED!\n");
    return 0;
}
