#include "../src/substrate/reg_alloc.hpp"
#include "mach_oracle.hpp"
#include "substrate/runtime/arena.hpp"
#include "substrate/substrate.hpp"
#include "substrate/prim/ir.hpp"
#include "substrate/prim/scalar_eval.hpp"

#if defined(__APPLE__) || defined(__linux__)
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#include <unwind.h>
#endif
#include "substrate/mach_ir.hpp"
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
thread_local bool     g_track_heap_allocs = false;
thread_local uint64_t g_heap_alloc_count  = 0;

struct ScopedHeapAllocTracker {
    ScopedHeapAllocTracker() noexcept {
        g_heap_alloc_count  = 0;
        g_track_heap_allocs = true;
    }
    ~ScopedHeapAllocTracker() noexcept { g_track_heap_allocs = false; }
    ScopedHeapAllocTracker(const ScopedHeapAllocTracker&)            = delete;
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
    void*        p         = nullptr;
    if (posix_memalign(&p, eff_align, sz ? sz : eff_align) != 0 || !p) throw std::bad_alloc();
    return p;
}
}   // namespace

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
}   // extern "C"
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
    const auto mp_addr = reinterpret_cast<uintptr_t>(memptr);
    if (mp_addr == 0u || alignment < sizeof(void*) || (alignment & (alignment - 1u)) != 0) {
        return EINVAL;
    }
    void* p = __libc_memalign(alignment, size ? size : 1u);
    if (!p) return ENOMEM;
    *memptr = p;
    return 0;
}
}   // extern "C"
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
    const auto   raw_al    = static_cast<size_t>(al);
    const size_t eff_align = (raw_al < sizeof(void*)) ? sizeof(void*) : raw_al;
    void*        p         = nullptr;
    return (posix_memalign(&p, eff_align, sz ? sz : eff_align) == 0) ? p : nullptr;
}
void* operator new[](size_t sz, std::align_val_t al, const std::nothrow_t&) noexcept {
    if (g_track_heap_allocs) ++g_heap_alloc_count;
    const auto   raw_al    = static_cast<size_t>(al);
    const size_t eff_align = (raw_al < sizeof(void*)) ? sizeof(void*) : raw_al;
    void*        p         = nullptr;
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

extern "C" int64_t helper_six_args(
    int64_t a0, int64_t a1, int64_t a2, int64_t a3, int64_t a4, const int64_t* slot_ptr
) noexcept {
    return a0 + a1 * 2 + a2 * 3 + a3 * 4 + a4 * 5 + slot_ptr[0] * 10 + slot_ptr[1] * 20;
}

extern "C" int64_t helper_twelve_args(
    int64_t a0,
    int64_t a1,
    int64_t a2,
    int64_t a3,
    int64_t a4,
    int64_t a5,
    int64_t a6,
    int64_t a7,
    int64_t a8,
    int64_t a9,
    double  f0,
    double  f1
) noexcept {
    return a0 + a1 * 2 + a2 * 3 + a3 * 4 + a4 * 5 + a5 * 6 + a6 * 7 + a7 * 8 + a8 * 9 + a9 * 10
           + static_cast<int64_t>(f0 * 10.0) + static_cast<int64_t>(f1 * 100.0);
}

extern "C" int64_t dummy_cold_helper(int64_t x, int64_t y) noexcept { return x * 10 + y; }

extern "C" int64_t oracle_helper_10gpr(
    int64_t a0,
    int64_t a1,
    int64_t a2,
    int64_t a3,
    int64_t a4,
    int64_t a5,
    int64_t a6,
    int64_t a7,
    int64_t a8,
    int64_t a9
) noexcept {
    return a0 * 1 + a1 * 3 + a2 * 5 + a3 * 7 + a4 * 11 + a5 * 13 + a6 * 17 + a7 * 19 + a8 * 23
           + a9 * 29;
}

extern "C" double oracle_helper_12fpr(
    double f0,
    double f1,
    double f2,
    double f3,
    double f4,
    double f5,
    double f6,
    double f7,
    double f8,
    double f9,
    double f10,
    double f11
) noexcept {
    const double s0 = (f0 + f1 * 2.0) + (f2 * 3.0 + f3 * 4.0);
    const double s1 = (f4 * 5.0 + f5 * 6.0) + (f6 * 7.0 + f7 * 8.0);
    const double s2 = (f8 * 9.0 + f9 * 10.0) + (f10 * 11.0 + f11 * 12.0);
    return (s0 + s1) + s2;
}

extern "C" int64_t oracle_helper_16mixed(
    int64_t g0,
    int64_t g1,
    int64_t g2,
    int64_t g3,
    int64_t g4,
    int64_t g5,
    int64_t g6,
    int64_t g7,
    double  f0,
    double  f1,
    double  f2,
    double  f3,
    double  f4,
    double  f5,
    double  f6,
    double  f7
) noexcept {
    const int64_t gs = g0 + g1 * 2 + g2 * 3 + g3 * 4 + g4 * 5 + g5 * 6 + g6 * 7 + g7 * 8;
    const double  fs
        = f0 + f1 * 2.0 + f2 * 3.0 + f3 * 4.0 + f4 * 5.0 + f5 * 6.0 + f6 * 7.0 + f7 * 8.0;
    return gs + static_cast<int64_t>(fs * 16.0);
}

extern "C" int64_t oracle_helper_box_f64(double x) noexcept {
    return static_cast<int64_t>(std::bit_cast<uint64_t>(x) ^ 0x5A5A5A5A12345678ULL);
}

extern "C" double oracle_helper_mix_f64(double a, double b) noexcept {
    return (a * 1.5) - (b * 0.25);
}

bool oracle_dispatch_ext_call(
    void*,
    uint64_t                  fn_addr,
    std::span<const uint64_t> args,
    std::span<const VRegBank>,
    bool      returns_f64,
    uint64_t& out_bits
) noexcept {
    auto as_i64 = [&](size_t i) noexcept { return static_cast<int64_t>(args[i]); };
    auto as_f64 = [&](size_t i) noexcept { return std::bit_cast<double>(args[i]); };
    auto ptr_of = [](auto fn) noexcept -> uint64_t { return reinterpret_cast<uint64_t>(fn); };

    if (fn_addr == ptr_of(static_cast<double (*)(double)>(&std::sin)) && args.size() == 1
        && returns_f64) {
        out_bits = std::bit_cast<uint64_t>(std::sin(as_f64(0)));
        return true;
    }
    if (fn_addr == ptr_of(&dummy_cold_helper) && args.size() == 2 && !returns_f64) {
        out_bits = static_cast<uint64_t>(dummy_cold_helper(as_i64(0), as_i64(1)));
        return true;
    }
    if (fn_addr == ptr_of(&helper_six_args) && args.size() == 6 && !returns_f64) {
        const auto* slot_ptr = reinterpret_cast<const int64_t*>(static_cast<uintptr_t>(args[5]));
        out_bits             = static_cast<uint64_t>(
            helper_six_args(as_i64(0), as_i64(1), as_i64(2), as_i64(3), as_i64(4), slot_ptr)
        );
        return true;
    }
    if (fn_addr == ptr_of(&helper_twelve_args) && args.size() == 12 && !returns_f64) {
        out_bits = static_cast<uint64_t>(helper_twelve_args(
            as_i64(0),
            as_i64(1),
            as_i64(2),
            as_i64(3),
            as_i64(4),
            as_i64(5),
            as_i64(6),
            as_i64(7),
            as_i64(8),
            as_i64(9),
            as_f64(10),
            as_f64(11)
        ));
        return true;
    }
    if (fn_addr == ptr_of(&oracle_helper_10gpr) && args.size() == 10 && !returns_f64) {
        out_bits = static_cast<uint64_t>(oracle_helper_10gpr(
            as_i64(0),
            as_i64(1),
            as_i64(2),
            as_i64(3),
            as_i64(4),
            as_i64(5),
            as_i64(6),
            as_i64(7),
            as_i64(8),
            as_i64(9)
        ));
        return true;
    }
    if (fn_addr == ptr_of(&oracle_helper_12fpr) && args.size() == 12 && returns_f64) {
        out_bits = std::bit_cast<uint64_t>(oracle_helper_12fpr(
            as_f64(0),
            as_f64(1),
            as_f64(2),
            as_f64(3),
            as_f64(4),
            as_f64(5),
            as_f64(6),
            as_f64(7),
            as_f64(8),
            as_f64(9),
            as_f64(10),
            as_f64(11)
        ));
        return true;
    }
    if (fn_addr == ptr_of(&oracle_helper_16mixed) && args.size() == 16 && !returns_f64) {
        out_bits = static_cast<uint64_t>(oracle_helper_16mixed(
            as_i64(0),
            as_i64(1),
            as_i64(2),
            as_i64(3),
            as_i64(4),
            as_i64(5),
            as_i64(6),
            as_i64(7),
            as_f64(8),
            as_f64(9),
            as_f64(10),
            as_f64(11),
            as_f64(12),
            as_f64(13),
            as_f64(14),
            as_f64(15)
        ));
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
    for (const auto& d : ins.disasm) { V16_CHECK(d.mnemonic != "nop"); }
}

MachProgram build_loop_sum_program(compile_arena& arena) {
    MachProgram p(arena);
    p.num_params          = 1;
    const uint16_t v_n    = p.new_vreg(false);
    const uint16_t v_acc  = p.imm_i64(0);
    const uint16_t v_i    = p.imm_i64(0);
    const uint16_t v_c3   = p.imm_i64(3);
    const uint16_t l_top  = p.new_label();
    const uint16_t l_done = p.new_label();
    const uint16_t l_ovf  = p.new_label();

    p.mark(l_top);
    p.br_cmp(CondCode::Ge, v_i, v_n, l_done);
    const uint16_t v_mul = p.new_vreg(false);
    p.emit(
        MachInst{
            .op = MachOp::MulI64Ovf, .dst = v_mul, .lhs = v_i, .rhs = v_c3, .target_label = l_ovf
        }
    );
    const uint16_t v_xor
        = p.bin_i64(MachOp::XorI64, v_mul, p.bin_i64(MachOp::SarI64, v_i, p.imm_i64(1)));
    p.emit(
        MachInst{
            .op = MachOp::AddI64Ovf, .dst = v_acc, .lhs = v_acc, .rhs = v_xor, .target_label = l_ovf
        }
    );
    p.emit(MachInst{.op = MachOp::AddImmI64, .dst = v_i, .lhs = v_i, .imm32 = 1});
    p.jmp(l_top);

    p.mark(l_done);
    p.emit(MachInst{.op = MachOp::RetI64, .lhs = v_acc});
    p.mark_cold(l_ovf);
    p.emit(MachInst{.op = MachOp::RetI64, .lhs = p.imm_i64(-9999)});
    return p;
}

MachProgram build_full_fp_cold_and_6arg_program(compile_arena& arena) {
    MachProgram p(arena);
    p.num_params              = 2;   // (double* ptr, int64_t n)
    const FrameSlot slot_pair = p.alloc_slot(16);
    const uint16_t  v_ptr     = p.new_vreg(false);
    const uint16_t  v_n       = p.new_vreg(false);
    const uint16_t  v_acc     = p.imm_f64(0.25);
    const uint16_t  v_i       = p.imm_i64(0);
    const uint16_t  l_lp      = p.new_label();
    const uint16_t  l_cold    = p.new_label();
    const uint16_t  l_cont    = p.new_label();
    const uint16_t  l_dn      = p.new_label();
    const uint16_t  c_sin     = p.add_const_u64(
        reinterpret_cast<uint64_t>(static_cast<double (*)(double)>(&std::sin)), "sin"
    );
    const uint16_t c_hlp
        = p.add_const_u64(reinterpret_cast<uint64_t>(&dummy_cold_helper), "cold_hlp");
    const uint16_t c_six = p.add_const_u64(reinterpret_cast<uint64_t>(&helper_six_args), "six_hlp");

    p.mark(l_lp);
    p.br_cmp(CondCode::Ge, v_i, v_n, l_dn);
    const uint16_t ep  = p.bin_i64(MachOp::AddI64, v_ptr, p.sh_imm(ShiftKind::Shl, v_i, 3));
    const uint16_t fx  = p.ld_f64(ep, 0);
    const uint16_t fab = p.new_vreg(true);
    p.emit(MachInst{.op = MachOp::AbsF64, .dst = fab, .lhs = fx});
    const uint16_t fsq = p.new_vreg(true);
    p.emit(MachInst{.op = MachOp::SqrtF64, .dst = fsq, .lhs = fab});
    const uint16_t fsn = p.new_vreg(true);
    p.emit(
        MachInst{
            .op            = MachOp::CallConstPtrF64,
            .num_call_args = 1,
            .dst           = fsn,
            .const_idx     = c_sin,
            .call_arg_off  = p.push_call_args({fsq})
        }
    );
    const uint16_t cmp = p.new_vreg(false);
    p.emit(
        MachInst{
            .op   = MachOp::CmpF64,
            .cond = CondCode::Gt,
            .dst  = cmp,
            .lhs  = fsn,
            .rhs  = p.imm_f64(0.0)
        }
    );
    const uint16_t sel = p.new_vreg(true);
    p.emit(MachInst{.op = MachOp::SelectF64, .dst = sel, .lhs = fsn, .rhs = fsq, .fn_vreg = cmp});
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
    p.emit(
        MachInst{
            .op            = MachOp::CallConstPtrI64,
            .is_cold_call  = 1,
            .num_call_args = 2,
            .dst           = hc,
            .const_idx     = c_hlp,
            .call_arg_off  = p.push_call_args({v_i, v_n})
        }
    );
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
    p.emit(
        MachInst{
            .op            = MachOp::CallConstPtrI64,
            .num_call_args = 6,
            .dst           = six,
            .const_idx     = c_six,
            .call_arg_off  = p.push_call_args(
                {p.imm_i64(1), p.imm_i64(2), p.imm_i64(3), p.imm_i64(4), p.imm_i64(5), sl}
            )
        }
    );
    const uint16_t fbits = p.new_vreg(false);
    p.emit(MachInst{.op = MachOp::BitcastF64ToI64, .dst = fbits, .lhs = v_acc});
    p.emit(MachInst{.op = MachOp::RetI64, .lhs = p.bin_i64(MachOp::XorI64, fbits, six)});
    return p;
}

MachProgram build_recursive_fib_program(compile_arena& arena) {
    MachProgram p(arena);
    p.num_params         = 1;
    const uint16_t v_n   = p.new_vreg(false);
    const uint16_t l_rec = p.new_label();
    p.br_cmp_imm(CondCode::Ge, v_n, 2, l_rec);
    p.emit(MachInst{.op = MachOp::RetI64, .lhs = v_n});
    p.mark(l_rec);
    const uint16_t r1 = p.new_vreg(false);
    const uint16_t r2 = p.new_vreg(false);
    p.emit(
        MachInst{
            .op            = MachOp::CallSelfI64,
            .num_call_args = 1,
            .dst           = r1,
            .call_arg_off  = p.push_call_args({p.add_imm(v_n, -1)})
        }
    );
    p.emit(
        MachInst{
            .op            = MachOp::CallSelfI64,
            .num_call_args = 1,
            .dst           = r2,
            .call_arg_off  = p.push_call_args({p.add_imm(v_n, -2)})
        }
    );
    p.emit(MachInst{.op = MachOp::RetI64, .lhs = p.bin_i64(MachOp::AddI64, r1, r2)});
    return p;
}

// Exercises unsigned CondCode, ShiftImmI64 (Shl/ShrU/Sar), AndImmI64 (-4194304 chunk mask),
// LoadU16, StoreU8, and pinned R_TLS (`rbx` on x86_64, `x19` on ARM64).
MachProgram build_v2_extensions_program(compile_arena& arena) {
    MachProgram p(arena);
    p.num_params = 4;   // (uint8_t* card_buf, uint16_t* u16_ptr, int64_t* slot_buf, uint64_t val)
    const uint16_t v_cards = p.new_vreg(false);
    const uint16_t v_u16p  = p.new_vreg(false);
    const uint16_t v_slot  = p.new_vreg(false);
    const uint16_t v_val   = p.new_vreg(false);
    const uint16_t v_tls   = p.pin_tls_vreg();   // rbx(3) on x86_64, x19(19) on ARM64

    p.emit(MachInst{.op = MachOp::MovReg, .dst = v_tls, .lhs = v_slot});
    const uint16_t v_tls_val = p.ld_i64(v_tls, 64);

    const uint16_t v_neg1 = p.imm_i64(-1);
    const uint16_t v_one  = p.imm_i64(1);
    const uint16_t c_ugt  = p.new_vreg(false);
    p.emit(
        MachInst{
            .op = MachOp::CmpI64, .cond = CondCode::Ugt, .dst = c_ugt, .lhs = v_neg1, .rhs = v_one
        }
    );
    const uint16_t c_ult = p.new_vreg(false);
    p.emit(
        MachInst{
            .op = MachOp::CmpI64, .cond = CondCode::Ult, .dst = c_ult, .lhs = v_one, .rhs = v_neg1
        }
    );
    const uint16_t c_ule = p.new_vreg(false);
    p.emit(
        MachInst{
            .op = MachOp::CmpI64, .cond = CondCode::Ule, .dst = c_ule, .lhs = v_one, .rhs = v_one
        }
    );
    const uint16_t c_uge = p.new_vreg(false);
    p.emit(
        MachInst{
            .op = MachOp::CmpI64, .cond = CondCode::Uge, .dst = c_uge, .lhs = v_neg1, .rhs = v_neg1
        }
    );
    const uint16_t c_sum = p.bin_i64(
        MachOp::AddI64,
        p.bin_i64(MachOp::AddI64, c_ugt, c_ult),
        p.bin_i64(MachOp::AddI64, c_ule, c_uge)
    );

    const uint16_t v_chunk = p.and_imm(v_val, -4194304);
    const uint16_t v_off   = p.and_imm(v_val, 0x3FFFFF);
    const uint16_t v_card  = p.sh_imm(ShiftKind::ShrU, v_off, 9);
    const uint16_t v_shl   = p.sh_imm(ShiftKind::Shl, v_one, 4);
    const uint16_t v_sar   = p.sh_imm(ShiftKind::Sar, p.imm_i64(-32), 2);   // -8
    const uint16_t v_shru  = p.sh_imm(ShiftKind::ShrU, v_neg1, 60);         // 15

    const uint16_t v_bit      = p.and_imm(p.sh_imm(ShiftKind::ShrU, v_val, 5), 1);
    const uint16_t l_bit1     = p.new_label();
    const uint16_t l_bit_done = p.new_label();
    const uint16_t v_bt_res   = p.imm_i64(0);
    p.emit(MachInst{.op = MachOp::BranchNonZero, .lhs = v_bit, .target_label = l_bit1});
    p.jmp(l_bit_done);
    p.mark(l_bit1);
    p.emit(MachInst{.op = MachOp::MovImm64, .dst = v_bt_res, .imm64 = 100});
    p.mark(l_bit_done);

    const uint16_t v_u16      = p.ld_u16(v_u16p, 2);
    const uint16_t v_card_ptr = p.bin_i64(MachOp::AddI64, v_cards, p.and_imm(v_card, 63));
    p.emit(MachInst{.op = MachOp::StoreU8, .lhs = v_card_ptr, .rhs = v_one, .imm32 = 0});
    p.emit(MachInst{.op = MachOp::StoreU8, .lhs = v_cards, .rhs = p.imm_i64(0x5A), .imm32 = 3});

    const uint16_t v_old = p.ld_i64(v_slot, 8);
    p.st_i64(v_slot, 8, p.add_imm(v_old, 7));

    uint16_t acc = p.bin_i64(MachOp::AddI64, c_sum, v_u16);
    acc          = p.bin_i64(MachOp::AddI64, acc, v_shl);
    acc          = p.bin_i64(MachOp::AddI64, acc, v_sar);
    acc          = p.bin_i64(MachOp::AddI64, acc, v_shru);
    acc          = p.bin_i64(MachOp::AddI64, acc, v_bt_res);
    acc          = p.bin_i64(MachOp::AddI64, acc, v_old);
    acc          = p.bin_i64(MachOp::AddI64, acc, v_tls_val);
    acc          = p.bin_i64(MachOp::AddI64, acc, p.sh_imm(ShiftKind::ShrU, v_chunk, 22));
    p.emit(MachInst{.op = MachOp::RetI64, .lhs = acc});
    return p;
}

MachProgram build_twelve_arg_caller(compile_arena& arena) {
    MachProgram p(arena);
    p.num_params = 0;
    const uint16_t c12
        = p.add_const_u64(reinterpret_cast<uint64_t>(&helper_twelve_args), "h12_args");
    const uint16_t                 res = p.new_vreg(false);
    const std::array<uint16_t, 12> args
        = {p.imm_i64(1),
           p.imm_i64(2),
           p.imm_i64(3),
           p.imm_i64(4),
           p.imm_i64(5),
           p.imm_i64(6),
           p.imm_i64(7),
           p.imm_i64(8),
           p.imm_i64(9),
           p.imm_i64(10),
           p.imm_f64(1.5),
           p.imm_f64(2.25)};
    p.emit(
        MachInst{
            .op            = MachOp::CallConstPtrI64,
            .num_call_args = 12,
            .dst           = res,
            .const_idx     = c12,
            .call_arg_off  = p.push_call_args(args)
        }
    );
    p.emit(MachInst{.op = MachOp::RetI64, .lhs = res});
    return p;
}

void test_compile_arena_contracts() {
    static_assert(
        std::is_trivially_destructible_v<compile_arena>,
        "compile_arena must be trivially destructible"
    );
    static_assert(
        std::is_trivially_destructible_v<MachProgram>, "MachProgram must be trivially destructible"
    );
    static_assert(
        !std::is_copy_constructible_v<ExecutableCode>, "ExecutableCode must be move-only"
    );
    static_assert(!std::is_copy_assignable_v<ExecutableCode>, "ExecutableCode must be move-only");
    static_assert(std::is_nothrow_move_constructible_v<ExecutableCode>);
    static_assert(std::is_nothrow_move_assignable_v<ExecutableCode>);

    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope, 256);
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
        compile_arena       arena(scope, 1024);
        V16_CHECK(arena.alloc_bytes(16, 0) == nullptr && arena.oom());
    }
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope, 1024);
        V16_CHECK(arena.alloc_bytes(16, 3) == nullptr && arena.oom());
    }
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope, 64);
        V16_CHECK(arena.alloc_bytes(64, 128) == nullptr && arena.oom());
    }

    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope, 4096);
        arena_vec<int32_t>  v(arena);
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
        dct8::lexical_scope                   scope;
        compile_arena                         arena(scope, 8192);
        arena_hash_map<std::string_view, int> sm(arena);
        V16_CHECK(sm.insert("alpha", 1));
        V16_CHECK(sm.insert("beta", 2));
        V16_CHECK(sm.insert("alpha", 42));
        V16_CHECK(sm.size() == 2);
        V16_CHECK(sm.find("alpha") && *sm.find("alpha") == 42);
        V16_CHECK(sm.find("beta") && *sm.find("beta") == 2);
        V16_CHECK(sm.find("gamma") == nullptr);

        arena_hash_map<uint64_t, uint64_t> im(arena);
        for (uint64_t k = 0; k < 40; ++k) V16_CHECK(im.insert(k * 13u + 7u, k * k));
        V16_CHECK(im.size() == 40);
        uint64_t sum_v = 0;
        im.for_each([&](const uint64_t& k, const uint64_t& val) {
            V16_CHECK(im.find(k) && *im.find(k) == val);
            sum_v += val;
        });
        V16_CHECK(sum_v == 20540u);

        arena_hash_set<void*> ps(arena);
        int                   a = 0;
        int                   b = 0;
        V16_CHECK(ps.insert(&a) && ps.insert(&b) && ps.insert(&a));
        V16_CHECK(ps.size() == 2 && ps.contains(&a) && ps.contains(&b));
    }

    {
        dct8::lexical_scope scope;
        compile_arena       tiny(scope, 0);
        MachProgram         mp(tiny);
        V16_CHECK(mp.new_vreg(false) == kInvalidVReg);
        V16_CHECK(mp.num_vregs == 0 && tiny.oom());

        CompiledArtifact malformed{};
        malformed.entry_offset = 128;
        V16_CHECK(malformed.code_size() == 0 && malformed.code_bytes() == nullptr);
    }

    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        MachProgram         lp  = build_loop_sum_program(arena);
        CompiledArtifact    art = compile_mach_program(lp, host_arch(), nullptr);
        ExecutableCode      e1  = mat1(art, "move_test");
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

    std::printf("  [OK] compile_arena / arena_vec / arena_hash_map / ExecutableCode passed!\n");
}

extern "C" V16_PRESERVE_MOST uint64_t pmost_vector_clobber_leaf(uint64_t x, uint64_t y) noexcept {
    volatile double trash[16];
    for (int i = 0; i < 16; ++i) {
        trash[i] = static_cast<double>(x + static_cast<uint64_t>(i) * 131ULL) * 1.125 + 0.75;
    }
    double          acc0 = trash[0] + trash[1], acc1 = trash[2] + trash[3];
    double          acc2 = trash[4] + trash[5], acc3 = trash[6] + trash[7];
    double          acc4 = trash[8] + trash[9], acc5 = trash[10] + trash[11];
    double          acc6 = trash[12] + trash[13], acc7 = trash[14] + trash[15];
    volatile double sink = (acc0 * acc1) + (acc2 * acc3) + (acc4 * acc5) + (acc6 * acc7);
    (void)sink;
    return (x ^ 0x5A5AU) + y * 3ULL;
}

extern "C" uint64_t cabi_identity_leaf(uint64_t x) noexcept { return x + 11ULL; }

void test_pmost_call_abi() {
    for (TargetArch arch : {TargetArch::ARM64, TargetArch::X86_64}) {
        {
            dct8::lexical_scope scope;
            compile_arena       arena(scope);
            MachProgram         p(arena);
            p.ret_kind        = RetKind::F64;
            const uint16_t ci = p.add_const_u64(0x1000u, "bad_pmost_f64");
            const uint16_t r  = p.new_vreg(true);
            p.emit(
                MachInst{
                    .op = MachOp::CallConstPtrF64, .is_pmost_call = 1, .dst = r, .const_idx = ci
                }
            );
            p.emit(MachInst{.op = MachOp::RetF64, .lhs = r});
            const CompiledArtifact art = compile_mach_program(p, arch, nullptr);
            V16_CHECK(!art.ok() && std::string_view(art.error).starts_with("VERIFY_PMOST_CALL_OP"));
        }
        {
            dct8::lexical_scope scope;
            compile_arena       arena(scope);
            MachProgram         p(arena);
            const uint16_t      ci = p.add_const_u64(0x1000u, "bad_pmost_fpr_arg");
            const uint16_t      fa = p.imm_f64(2.5);
            const uint16_t      r  = p.new_vreg(false);
            p.emit(
                MachInst{
                    .op            = MachOp::CallConstPtrI64,
                    .is_pmost_call = 1,
                    .num_call_args = 1,
                    .dst           = r,
                    .const_idx     = ci,
                    .call_arg_off  = p.push_call_args({fa})
                }
            );
            p.emit(MachInst{.op = MachOp::RetI64, .lhs = r});
            const CompiledArtifact art = compile_mach_program(p, arch, nullptr);
            V16_CHECK(!art.ok() && std::string_view(art.error).starts_with("VERIFY_PMOST_FPR_ARG"));
        }
        {
            dct8::lexical_scope           scope;
            compile_arena                 arena(scope);
            MachProgram                   p(arena);
            const uint16_t                ci   = p.add_const_u64(0x1000u, "bad_pmost_arity");
            const uint16_t                a0   = p.imm_i64(1);
            const std::array<uint16_t, 9> args = {a0, a0, a0, a0, a0, a0, a0, a0, a0};
            const uint16_t                r    = p.new_vreg(false);
            p.emit(
                MachInst{
                    .op            = MachOp::CallConstPtrI64,
                    .is_pmost_call = 1,
                    .num_call_args = 9,
                    .dst           = r,
                    .const_idx     = ci,
                    .call_arg_off  = p.push_call_args(args)
                }
            );
            p.emit(MachInst{.op = MachOp::RetI64, .lhs = r});
            const CompiledArtifact art = compile_mach_program(p, arch, nullptr);
            V16_CHECK(
                !art.ok() && std::string_view(art.error).starts_with("VERIFY_PMOST_ARITY_OOB")
            );
        }
    }

    auto build_pmost_stress = [](compile_arena& arena) {
        MachProgram p(arena);
        p.num_params      = 2;
        const uint16_t p0 = p.new_vreg(false);
        const uint16_t p1 = p.new_vreg(false);
        const uint16_t fn_cabi
            = p.add_const_u64(reinterpret_cast<uint64_t>(&cabi_identity_leaf), "cabi_id");
        const uint16_t fn_pmost
            = p.add_const_u64(reinterpret_cast<uint64_t>(&pmost_vector_clobber_leaf), "pmost_leaf");

        std::array<uint16_t, 12> fv{};
        for (size_t k = 0; k < fv.size(); ++k) {
            const uint16_t base_f = p.imm_f64(static_cast<double>(k + 1) * 1.25);
            const uint16_t pf     = p.new_vreg(true);
            p.emit(MachInst{.op = MachOp::CvtI64ToF64, .dst = pf, .lhs = p0});
            fv[k] = p.bin_f64(MachOp::AddF64, base_f, pf);
        }

        const uint16_t cabi_res = p.new_vreg(false);
        p.emit(
            MachInst{
                .op            = MachOp::CallConstPtrI64,
                .num_call_args = 1,
                .dst           = cabi_res,
                .const_idx     = fn_cabi,
                .call_arg_off  = p.push_call_args({p0})
            }
        );

        std::array<uint16_t, 6> gv{};
        for (size_t k = 0; k < gv.size(); ++k) {
            gv[k] = p.add_imm(cabi_res, static_cast<int32_t>((k + 1) * 17));
        }

        const uint16_t pmost_res = p.new_vreg(false);
        p.emit(
            MachInst{
                .op            = MachOp::CallConstPtrI64,
                .is_pmost_call = 1,
                .num_call_args = 2,
                .dst           = pmost_res,
                .const_idx     = fn_pmost,
                .call_arg_off  = p.push_call_args({gv[0], p1})
            }
        );

        uint16_t g_acc = pmost_res;
        for (uint16_t g : gv) g_acc = p.bin_i64(MachOp::AddI64, g_acc, g);

        uint16_t f_acc = p.bin_f64(MachOp::AddF64, fv[0], fv[0]);
        for (size_t k = 1; k < fv.size(); ++k) f_acc = p.bin_f64(MachOp::AddF64, f_acc, fv[k]);
        const uint16_t f_bits = p.new_vreg(false);
        p.emit(MachInst{.op = MachOp::BitcastF64ToI64, .dst = f_bits, .lhs = f_acc});
        const uint16_t out_v = p.bin_i64(MachOp::XorI64, g_acc, f_bits);
        p.emit(MachInst{.op = MachOp::RetI64, .lhs = out_v});
        return p;
    };

    for (TargetArch arch : {TargetArch::ARM64, TargetArch::X86_64}) {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        MachProgram         p         = build_pmost_stress(arena);
        uint32_t            pmost_idx = 0;
        for (uint32_t i = 0; i < p.insts.size(); ++i) {
            if (p.insts[i].is_pmost_call != 0u) pmost_idx = i;
        }
        V16_CHECK(pmost_idx > 0u);

        const RuntimeArchSpec spec = get_arch_spec(arch);
        CompileOptions    opts_on{.simd_mode = default_simd_mode(arch), .allow_pmost_abi = true};
        detail::AllocPlan plan_on(arena);
        detail::allocate_registers(p, spec, opts_on, plan_on);

        const auto sv_on = plan_on.call_saves[pmost_idx];
        if (arch == TargetArch::ARM64) {
            V16_CHECK((sv_on.fpr64 & 0x0000FF00u) != 0u);
            V16_CHECK(std::popcount(plan_on.used_callee_gpr) == 2);
        } else {
            V16_CHECK(sv_on.fpr64 != 0u);
        }
        V16_CHECK(sv_on.gpr == 0u);

        CompileOptions    opts_off{.simd_mode = default_simd_mode(arch), .allow_pmost_abi = false};
        detail::AllocPlan plan_off(arena);
        detail::allocate_registers(p, spec, opts_off, plan_off);
        V16_CHECK(
            std::popcount(plan_off.used_callee_gpr) > std::popcount(plan_on.used_callee_gpr)
            || plan_off.call_saves[pmost_idx].gpr != 0u
        );

        p.insts[pmost_idx].is_cold_call = 1;
        detail::AllocPlan cold_on(arena), cold_off(arena);
        detail::allocate_registers(p, spec, opts_on, cold_on);
        detail::allocate_registers(p, spec, opts_off, cold_off);
        V16_CHECK(cold_off.call_saves[pmost_idx].gpr > cold_on.call_saves[pmost_idx].gpr);

        if (arch == TargetArch::X86_64) {
            dct8::lexical_scope s2;
            compile_arena       a2(s2);
            MachProgram         px(a2);
            px.num_params     = 2;
            const uint16_t x0 = px.new_vreg(false);
            const uint16_t x1 = px.new_vreg(false);
            const uint16_t fn_pm
                = px.add_const_u64(reinterpret_cast<uint64_t>(&pmost_vector_clobber_leaf), "pm");
            std::array<uint16_t, 11> many{};
            for (size_t k = 0; k < many.size(); ++k) {
                many[k] = px.add_imm(x0, static_cast<int32_t>(k * 13 + 3));
            }
            const uint16_t cr    = px.new_vreg(false);
            const uint32_t c_idx = static_cast<uint32_t>(px.insts.size());
            px.emit(
                MachInst{
                    .op            = MachOp::CallConstPtrI64,
                    .is_pmost_call = 1,
                    .num_call_args = 2,
                    .dst           = cr,
                    .const_idx     = fn_pm,
                    .call_arg_off  = px.push_call_args({x0, x1})
                }
            );
            uint16_t acc = cr;
            for (uint16_t mv : many) acc = px.bin_i64(MachOp::AddI64, acc, mv);
            px.emit(MachInst{.op = MachOp::RetI64, .lhs = acc});

            detail::AllocPlan px_plan(a2);
            detail::allocate_registers(px, spec, opts_on, px_plan);
            const uint32_t x64_clob = (1u << 0) | (1u << 7) | (1u << 6);
            V16_CHECK((px_plan.call_saves[c_idx].gpr & x64_clob) != 0u);
        }
    }

    for (bool allow_pm : {host_supports_pmost(), false}) {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        MachProgram         p = build_pmost_stress(arena);
        CompileOptions      opts{
            .simd_mode = default_simd_mode(host_arch()), .allow_pmost_abi = allow_pm
        };
        ExecutableCode ec = mat1(compile_mach_program(p, host_arch(), opts, nullptr), "pmost_exec");
        V16_CHECK(ec.valid());
        auto fn = ec.entry_as<uint64_t (*)(uint64_t, uint64_t)>();

        const uint64_t in0 = 29ULL, in1 = 7ULL;
        const uint64_t c_res = cabi_identity_leaf(in0);
        const uint64_t gv0   = c_res + 17ULL;
        uint64_t       g_acc = pmost_vector_clobber_leaf(gv0, in1);
        for (size_t k = 0; k < 6; ++k) g_acc += c_res + static_cast<uint64_t>((k + 1) * 17);
        double f_acc = 2.0 * (1.25 + static_cast<double>(in0));
        for (size_t k = 1; k < 12; ++k) {
            f_acc += (static_cast<double>(k + 1) * 1.25 + static_cast<double>(in0));
        }
        const uint64_t expected = g_acc ^ std::bit_cast<uint64_t>(f_acc);
        V16_CHECK(fn(in0, in1) == expected);
    }
    std::printf("  [OK] preserve_most call ABI passed!\n");
}


void test_classify_stream_views() {
    V16_CHECK(classify_stream_views({}) == V16_STRIP_MODE_NONE);
    alignas(64) uint8_t ba[512]{}, bb[512]{}, bc[512]{};
    auto                rw = [](uint8_t* x, ptrdiff_t st, size_t n, uint8_t es) noexcept {
        return stream_view{nullptr, x, st, n, 0, es, 0, 0, 0};
    };
    auto ro = [](const uint8_t* x, ptrdiff_t st, size_t n, uint8_t es) noexcept {
        return stream_view{x, nullptr, st, n, 0, es, V16_STREAM_READONLY, 0, 0};
    };
    stream_view five[5]
        = {ro(ba, 8, 8, 8), ro(ba, 8, 8, 8), ro(ba, 8, 8, 8), ro(ba, 8, 8, 8), ro(ba, 8, 8, 8)};
    V16_CHECK(classify_stream_views(five) == V16_STRIP_MODE_HAZARD_SCALAR);
    stream_view fv[3] = {rw(ba, 8, 32, 8), ro(bb, 8, 32, 8), ro(bc, 0, 32, 8)};
    V16_CHECK(classify_stream_views(fv) == V16_STRIP_MODE_FULL_SIMD);
    V16_CHECK((fv[0].stream_flags & V16_STREAM_CONTIGUOUS) != 0u);
    V16_CHECK((fv[1].stream_flags & V16_STREAM_CONTIGUOUS) != 0u);
    V16_CHECK((fv[2].stream_flags & V16_STREAM_READONLY) != 0u);
    stream_view iv[2] = {rw(ba, 8, 32, 8), ro(ba, 8, 32, 8)};
    V16_CHECK(classify_stream_views(iv) == V16_STRIP_MODE_INPLACE_SIMD);
    V16_CHECK((iv[0].stream_flags & V16_STREAM_EXACT_INPLACE_ALIAS) != 0u);
    V16_CHECK((iv[1].stream_flags & V16_STREAM_EXACT_INPLACE_ALIAS) != 0u);
    stream_view sf[2] = {rw(ba + 8, 8, 16, 8), ro(ba, 8, 16, 8)};
    V16_CHECK(classify_stream_views(sf) == V16_STRIP_MODE_HAZARD_SCALAR);
    V16_CHECK((sf[0].stream_flags & V16_STREAM_SHIFTED_HAZARD_OVERLAP) != 0u);
    stream_view sb[2] = {rw(ba, 8, 16, 8), ro(ba + 8, 8, 16, 8)};
    V16_CHECK(classify_stream_views(sb) == V16_STRIP_MODE_HAZARD_SCALAR);
    stream_view ww[2] = {rw(ba, 8, 16, 8), rw(ba, 8, 16, 8)};
    V16_CHECK(classify_stream_views(ww) == V16_STRIP_MODE_HAZARD_SCALAR);
    stream_view cw[2] = {rw(ba, 8, 16, 8), ro(ba, 4, 16, 4)};
    V16_CHECK(classify_stream_views(cw) == V16_STRIP_MODE_HAZARD_SCALAR);
    stream_view sp[2] = {rw(ba, 8, 16, 8), ro(ba + 24, 0, 16, 8)};
    V16_CHECK(classify_stream_views(sp) == V16_STRIP_MODE_HAZARD_SCALAR);
    stream_view sg64[2] = {rw(ba, 8, 16, 8), ro(bb, 16, 16, 8)};
    V16_CHECK(classify_stream_views(sg64) == V16_STRIP_MODE_STRIDED_GATHER);
    V16_CHECK((sg64[1].stream_flags & V16_STREAM_STRIDED_GATHER_SAFE) != 0u);
    stream_view sg32[2] = {rw(ba, 4, 16, 4), ro(bb, 12, 16, 4)};
    V16_CHECK(classify_stream_views(sg32) == V16_STRIP_MODE_STRIDED_GATHER);
    stream_view ni[2] = {rw(ba, 8, 8, 8), ro(bb, 9, 8, 8)};
    V16_CHECK(classify_stream_views(ni) == V16_STRIP_MODE_HAZARD_SCALAR);
    stream_view ng[2] = {rw(ba, 8, 8, 8), ro(bb + 128, -8, 8, 8)};
    V16_CHECK(classify_stream_views(ng) == V16_STRIP_MODE_HAZARD_SCALAR);
    stream_view sw[2] = {rw(ba, 16, 8, 8), ro(bb, 8, 8, 8)};
    V16_CHECK(classify_stream_views(sw) == V16_STRIP_MODE_HAZARD_SCALAR);
    stream_view ma[2] = {rw(ba, 8, 8, 8), ro(bb + 1, 8, 8, 8)};
    V16_CHECK(classify_stream_views(ma) == V16_STRIP_MODE_HAZARD_SCALAR);
    stream_view ss[2] = {rw(ba, 8, 8, 8), ro(ba, 16, 8, 8)};
    V16_CHECK(classify_stream_views(ss) == V16_STRIP_MODE_HAZARD_SCALAR);
    stream_view s2[2] = {rw(ba, 2, 8, 2), ro(bb, 4, 8, 2)};
    V16_CHECK(classify_stream_views(s2) == V16_STRIP_MODE_HAZARD_SCALAR);
    const size_t big_n = (static_cast<size_t>(1) << 30) + 4u;
    stream_view  ov[1] = {ro(bb, 16, big_n, 4)};
    V16_CHECK(classify_stream_views(ov) == V16_STRIP_MODE_HAZARD_SCALAR);
    std::printf("  [OK] classify_stream_views routing passed!\n");
}

void test_deterministic_oom_sweep() {
    size_t oom_hits = 0;
    size_t ok_hits  = 0;
    for (size_t budget = 0; budget <= 8192; budget += 64) {
        for (TargetArch arch : {TargetArch::ARM64, TargetArch::X86_64}) {
            auto run_one = [&](auto builder) {
                dct8::lexical_scope scope;
                compile_arena       arena(scope, budget);
                MachProgram         prog = builder(arena);
                CompiledArtifact    art  = compile_mach_program(prog, arch, nullptr);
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

    V16_CHECK(oom_hits > 0 && ok_hits > 0);
    std::printf(
        "  [OK] Deterministic OOM sweep (0..8192B): oom_rejects=%zu ok=%zu\n", oom_hits, ok_hits
    );
}

void test_production_zero_malloc() {
    {
        dct8::lexical_scope warm_scope;
        compile_arena       warm_arena(warm_scope);
        MachProgram         wp   = build_loop_sum_program(warm_arena);
        CompiledArtifact    wart = compile_mach_program(wp, host_arch(), nullptr);
        ExecutableCode      we   = mat1(wart, "warm_slab");
        V16_CHECK(we.valid());
    }

#if !defined(V16_TEST_HAS_ASAN)
    {
        void* (*volatile fn_malloc)(size_t)                  = &std::malloc;
        void* (*volatile fn_calloc)(size_t, size_t)          = &std::calloc;
        void* (*volatile fn_realloc)(void*, size_t)          = &std::realloc;
        int (*volatile fn_pmemalign)(void**, size_t, size_t) = &posix_memalign;
        void (*volatile fn_free)(void*)                      = &std::free;
        volatile uintptr_t sink                              = 0;

        ScopedHeapAllocTracker tracker;
        void*                  p_m = fn_malloc(64);
        sink                       = reinterpret_cast<uintptr_t>(p_m);
        V16_CHECK(sink != 0 && g_heap_alloc_count >= 1);
        const uint64_t after_m = g_heap_alloc_count;

        void* p_r = fn_realloc(p_m, 256);
        sink      = reinterpret_cast<uintptr_t>(p_r);
        V16_CHECK(sink != 0 && g_heap_alloc_count > after_m);
        const uint64_t after_r = g_heap_alloc_count;

        void* p_c = fn_calloc(8, 16);
        sink      = reinterpret_cast<uintptr_t>(p_c);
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
        sink     = reinterpret_cast<uintptr_t>(p_n);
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
            compile_arena       arena(scope);

            MachProgram lp  = build_loop_sum_program(arena);
            MachProgram fp  = build_full_fp_cold_and_6arg_program(arena);
            MachProgram fib = build_recursive_fib_program(arena);
            MachProgram v2  = build_v2_extensions_program(arena);
            MachProgram a12 = build_twelve_arg_caller(arena);

            for (TargetArch arch : {TargetArch::ARM64, TargetArch::X86_64}) {
                V16_CHECK(compile_mach_program(lp, arch, nullptr).ok());
                V16_CHECK(compile_mach_program(fp, arch, nullptr).ok());
                V16_CHECK(compile_mach_program(fib, arch, nullptr).ok());
                V16_CHECK(compile_mach_program(v2, arch, nullptr).ok());
                V16_CHECK(compile_mach_program(a12, arch, nullptr).ok());
            }

            // 4-entry bundle materialized into warm slab with 0 heap allocs!
            MachProgram b3(arena);
            b3.num_params     = 1;
            const uint16_t p3 = b3.new_vreg(false);
            b3.emit(MachInst{.op = MachOp::RetI64, .lhs = b3.add_imm(p3, 5)});

            MachProgram b2(arena);
            b2.num_params            = 1;
            const uint16_t p2        = b2.new_vreg(false);
            const uint16_t r3        = b2.new_vreg(false);
            const uint16_t a3_arr[1] = {p2};
            b2.emit_call_bundle(3, RetKind::I64, r3, a3_arr);
            b2.emit(MachInst{.op = MachOp::RetI64, .lhs = b2.add_imm(r3, 10)});

            MachProgram b1(arena);
            b1.num_params            = 1;
            const uint16_t p1        = b1.new_vreg(false);
            const uint16_t r2        = b1.new_vreg(false);
            const uint16_t a2_arr[1] = {p1};
            b1.emit_call_bundle(2, RetKind::I64, r2, a2_arr);
            b1.emit(MachInst{.op = MachOp::RetI64, .lhs = b1.add_imm(r2, 20)});

            MachProgram b0(arena);
            b0.num_params            = 1;
            const uint16_t p0        = b0.new_vreg(false);
            const uint16_t r1        = b0.new_vreg(false);
            const uint16_t a1_arr[1] = {p0};
            b0.emit_call_bundle(1, RetKind::I64, r1, a1_arr);
            b0.emit(MachInst{.op = MachOp::RetI64, .lhs = b0.add_imm(r1, 30)});

            const CompiledArtifact art0 = compile_mach_program(b0, host_arch(), nullptr);
            const CompiledArtifact art1 = compile_mach_program(b1, host_arch(), nullptr);
            const CompiledArtifact art2 = compile_mach_program(b2, host_arch(), nullptr);
            const CompiledArtifact art3 = compile_mach_program(b3, host_arch(), nullptr);
            const CodeEntrySpec    specs[4]
                = {{&art0, "z0"}, {&art1, "z1"}, {&art2, "z2"}, {&art3, "z3"}};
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
        "  [OK] Production zero-malloc passed: 0 heap allocs across 10 compiles + 4-entry!\n"
    );
#else
    std::printf("  [OK] Production compile + 4-entry bundle verified under ASan!\n");
#endif
}

void test_bundle_contracts() {
    static_assert(
        ExecutableCode::kMaxEntries == 4u,
        "ExecutableCode::kMaxEntries must stay fixed at 4 inline entries"
    );
    dct8::lexical_scope scope;
    compile_arena       arena(scope);

    // Entry 1 (Void): writes (a + b) to *out_ptr and returns 0 via RetI64
    MachProgram p_void(arena);
    p_void.ret_kind       = RetKind::Void;
    p_void.num_params     = 3;   // (int64_t* out_ptr, int64_t a, int64_t b)
    const uint16_t vp_out = p_void.new_vreg(false);
    const uint16_t vp_a   = p_void.new_vreg(false);
    const uint16_t vp_b   = p_void.new_vreg(false);
    p_void.st_i64(vp_out, 0, p_void.bin_i64(MachOp::AddI64, vp_a, vp_b));
    p_void.emit(MachInst{.op = MachOp::RetI64, .lhs = p_void.imm_i64(0)});

    // Entry 2 (F64): returns x * 2.5 + 1.25
    MachProgram p_f64(arena);
    p_f64.ret_kind        = RetKind::F64;
    p_f64.num_params      = 1;
    const uint16_t px     = p_f64.new_vreg(true);
    const uint16_t fx_res = p_f64.bin_f64(
        MachOp::AddF64, p_f64.bin_f64(MachOp::MulF64, px, p_f64.imm_f64(2.5)), p_f64.imm_f64(1.25)
    );
    p_f64.emit(MachInst{.op = MachOp::RetF64, .lhs = fx_res});

    // Entry 3 (I64): 10-param sum (exercises incoming stack params on both ARM64 and x86_64!)
    MachProgram p_ten(arena);
    p_ten.num_params = 10;
    std::array<uint16_t, 10> t_params{};
    for (size_t k = 0; k < 10; ++k) t_params[k] = p_ten.new_vreg(false);
    uint16_t t_acc = t_params[0];
    for (size_t k = 1; k < 10; ++k) { t_acc = p_ten.bin_i64(MachOp::AddI64, t_acc, t_params[k]); }
    p_ten.emit(MachInst{.op = MachOp::RetI64, .lhs = t_acc});

    // Entry 0: calls Entry 1 (Void), Entry 2 (F64), and Entry 3 (I64, 10 args)
    MachProgram p_entry(arena);
    p_entry.num_params                 = 3;   // (int64_t a, int64_t b, double x)
    const FrameSlot               slot = p_entry.alloc_slot(8);
    const uint16_t                ea   = p_entry.new_vreg(false);
    const uint16_t                eb   = p_entry.new_vreg(false);
    const uint16_t                ex   = p_entry.new_vreg(true);
    const uint16_t                sp   = p_entry.slot_addr(slot, 0);
    const std::array<uint16_t, 3> a1   = {sp, ea, eb};
    p_entry.emit_call_bundle(1, RetKind::Void, kInvalidVReg, a1);
    const uint16_t r_sum = p_entry.ld_i64(sp, 0);

    const uint16_t                r_fval = p_entry.new_vreg(true);
    const std::array<uint16_t, 1> a2     = {ex};
    p_entry.emit_call_bundle(2, RetKind::F64, r_fval, a2);

    const uint16_t                 r_ten = p_entry.new_vreg(false);
    const std::array<uint16_t, 10> a3
        = {p_entry.imm_i64(1),
           p_entry.imm_i64(2),
           p_entry.imm_i64(3),
           p_entry.imm_i64(4),
           p_entry.imm_i64(5),
           p_entry.imm_i64(6),
           p_entry.imm_i64(7),
           p_entry.imm_i64(8),
           p_entry.imm_i64(9),
           p_entry.imm_i64(10)};
    p_entry.emit_call_bundle(3, RetKind::I64, r_ten, a3);

    const uint16_t fbits = p_entry.new_vreg(false);
    p_entry.emit(MachInst{.op = MachOp::BitcastF64ToI64, .dst = fbits, .lhs = r_fval});
    const uint16_t tot
        = p_entry.bin_i64(MachOp::XorI64, p_entry.bin_i64(MachOp::AddI64, r_sum, r_ten), fbits);
    p_entry.emit(MachInst{.op = MachOp::RetI64, .lhs = tot});

    for (TargetArch arch : {TargetArch::ARM64, TargetArch::X86_64}) {
        for (const MachProgram* mp : {&p_entry, &p_void, &p_f64, &p_ten}) {
            InspectArtifact  ins;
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
        MachProgram    p_bad_idx(arena);
        const uint16_t r_bad = p_bad_idx.new_vreg(false);
        p_bad_idx.emit_call_bundle(kMaxBundleEntries, RetKind::I64, r_bad, {});
        p_bad_idx.emit(MachInst{.op = MachOp::RetI64, .lhs = r_bad});
        const CompiledArtifact bad_ver = compile_mach_program(p_bad_idx, host_arch(), nullptr);
        V16_CHECK(
            !bad_ver.ok()
            && std::string_view(bad_ver.error).find("VERIFY_BUNDLE_CALL_INVALID")
                   != std::string_view::npos
        );

        V16_CHECK(!materialize(std::span<const CodeEntrySpec>{}).valid());
        const CodeEntrySpec oob_specs[2] = {{&art0, "entry0"}, {&art1, "entry1"}};
        ExecutableCode      bad_oob      = materialize(oob_specs);
        V16_CHECK(!bad_oob.valid() && bad_oob.entry_count() == 0);

        const CodeEntrySpec too_many[5]
            = {{&art3, "e0"}, {&art3, "e1"}, {&art3, "e2"}, {&art3, "e3"}, {&art3, "e4"}};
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

    using Entry0Fn    = int64_t (*)(int64_t, int64_t, double);
    const int64_t exp = static_cast<int64_t>(
        static_cast<uint64_t>((30 + 12) + 55) ^ std::bit_cast<uint64_t>(4.0 * 2.5 + 1.25)
    );
    V16_CHECK(code.entry_as<Entry0Fn>(0)(30, 12, 4.0) == exp);
    std::printf(
        "  [OK] ExecutableCode bundle (kMaxEntries=4, 64B-aligned, OOB/>4 reject) passed!\n"
    );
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
        double              ref_sum = 0.0;
        double              ref_dot = 0.0;
        for (size_t i = 0; i < n; ++i) {
            a[i] = static_cast<double>(static_cast<int64_t>(i % 97u) - 48) * 0.25;
            b[i] = static_cast<double>(static_cast<int64_t>((i * 7u) % 83u) - 41) * 0.5;
            ref_sum += a[i];
            ref_dot += a[i] * b[i];
        }
        tk.scale_bias_f64(sb.data(), a.data(), 1.5, -0.75, n);
        for (size_t i = 0; i < n; ++i) { V16_CHECK(std::abs(sb[i] - (a[i] * 1.5 - 0.75)) < 1e-12); }
        V16_CHECK(
            std::abs(tk.sum_f64(a.data(), n) - ref_sum) <= 1e-9 * static_cast<double>(n + 1u)
        );
        V16_CHECK(
            std::abs(tk.dot_f64(a.data(), b.data(), n) - ref_dot)
            <= 1e-8 * static_cast<double>(n + 1u)
        );
    }

    // Language-neutral gather_typed_f64 across GIL-like (8, 16) and 3.15t-like (24, 32) layouts!
    {
        struct FakeGilFloat {
            uint64_t  rc;
            uintptr_t tp;
            double    val;
        };
        struct FakeFtFloat {
            uint64_t  pad[3];
            uintptr_t tp;
            double    val;
        };
        constexpr uintptr_t kTypeTag = 0xDEADBEEF1234ULL;
        constexpr size_t    kCount   = 17;
        FakeGilFloat        g_objs[kCount];
        FakeFtFloat         ft_objs[kCount];
        void*               g_ptrs[kCount];
        void*               ft_ptrs[kCount];
        double              dst[kCount]{};
        for (size_t i = 0; i < kCount; ++i) {
            g_objs[i]  = {1, kTypeTag, static_cast<double>(i) * 1.25 - 3.0};
            ft_objs[i] = {{0, 0, 0}, kTypeTag, static_cast<double>(i) * -2.5 + 7.0};
            g_ptrs[i]  = &g_objs[i];
            ft_ptrs[i] = &ft_objs[i];
        }
        V16_CHECK(tk.gather_typed_f64(
            g_ptrs, offsetof(FakeGilFloat, tp), kTypeTag, offsetof(FakeGilFloat, val), dst, kCount
        ));
        for (size_t i = 0; i < kCount; ++i) V16_CHECK(dst[i] == g_objs[i].val);
        V16_CHECK(tk.gather_typed_f64(
            ft_ptrs, offsetof(FakeFtFloat, tp), kTypeTag, offsetof(FakeFtFloat, val), dst, kCount
        ));
        for (size_t i = 0; i < kCount; ++i) V16_CHECK(dst[i] == ft_objs[i].val);
        ft_objs[11].tp = kTypeTag + 1;
        V16_CHECK(!tk.gather_typed_f64(
            ft_ptrs, offsetof(FakeFtFloat, tp), kTypeTag, offsetof(FakeFtFloat, val), dst, kCount
        ));
    }
    std::printf(
        "  [OK] TileKernelTable (sum_f64, dot_f64, scale_bias_f64, gather_typed_f64) passed!\n"
    );
}

void test_multithread_wx() {
    dct8::lexical_scope    scope;
    compile_arena          arena(scope);
    MachProgram            prog = build_loop_sum_program(arena);
    const CompiledArtifact art  = compile_mach_program(prog, host_arch(), nullptr);
    V16_CHECK(art.ok());
    ExecutableCode shared_code = mat1(art, "wx_shared_loop");
    V16_CHECK(shared_code.valid());
    auto    shared_fn = shared_code.entry_as<int64_t (*)(int64_t)>();
    int64_t ref_sum   = 0;
    for (int64_t i = 0; i < 200; ++i) ref_sum += (i * 3) ^ (i >> 1);

    std::atomic<bool>        start{false};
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
        z          = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        z          = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31u);
    }
    uint32_t range(uint32_t n) noexcept { return static_cast<uint32_t>(next() % n); }
    int32_t  signed_range(int32_t lo, int32_t hi) noexcept {
        return lo + static_cast<int32_t>(next() % static_cast<uint64_t>(hi - lo + 1));
    }
};

void test_mach_ops_def_and_vreg_bank_contracts() {
    static_assert(K_MACH_OP_COUNT == 67u, "Expected 67 pure-bank scalar MachOps in mach_ops.def");
    static_assert(mach_op_name(MachOp::MovImm64) == "MovImm64");
    static_assert(mach_op_name(MachOp::CallBundleEntry) == "CallBundleEntry");
    static_assert(mach_op_name(MachOp::MemBarrier) == "MemBarrier");
    static_assert(mach_op_name(MachOp::DeoptSpill) == "DeoptSpill");
    static_assert(mach_op_name(MachOp::LoadS8) == "LoadS8");
    static_assert(mach_op_name(MachOp::LoadS16) == "LoadS16");
    static_assert(mach_op_name(MachOp::StoreI16) == "StoreI16");
    static_assert(mach_op_name(MachOp::LoadF32AsF64) == "LoadF32AsF64");
    static_assert(mach_op_name(MachOp::StoreF64AsF32) == "StoreF64AsF32");
    static_assert(mach_op_name(static_cast<MachOp>(250)) == "<invalid>");
    static_assert(K_MACH_OP_TABLE[static_cast<uint8_t>(MachOp::LoadS8)].dst_bank == OpBank::Gpr64);
    static_assert(
        K_MACH_OP_TABLE[static_cast<uint8_t>(MachOp::LoadS16)].flags == mach_op_flags::MEM_READ
    );
    static_assert(
        K_MACH_OP_TABLE[static_cast<uint8_t>(MachOp::StoreI16)].rhs_bank == OpBank::Gpr64
    );
    static_assert(
        K_MACH_OP_TABLE[static_cast<uint8_t>(MachOp::LoadF32AsF64)].dst_bank == OpBank::Fpr64
    );
    static_assert(
        K_MACH_OP_TABLE[static_cast<uint8_t>(MachOp::StoreF64AsF32)].rhs_bank == OpBank::Fpr64
    );
    static_assert(
        K_MACH_OP_TABLE[static_cast<uint8_t>(MachOp::StoreF64AsF32)].flags
        == mach_op_flags::MEM_WRITE
    );
    static_assert(
        K_MACH_OP_TABLE[static_cast<uint8_t>(MachOp::AddI64Ovf)].flags
        == (mach_op_flags::BRANCH | mach_op_flags::TWO_ADDR_X64)
    );
    static_assert(
        K_MACH_OP_TABLE[static_cast<uint8_t>(MachOp::CallConstPtrF64)].dst_bank == OpBank::Fpr64
    );
    static_assert(
        K_MACH_OP_TABLE[static_cast<uint8_t>(MachOp::SelectF64)].aux_bank == OpBank::Gpr64
    );
    static_assert(
        K_MACH_OP_TABLE[static_cast<uint8_t>(MachOp::CallBundleEntry)].flags
        == (mach_op_flags::CALL | mach_op_flags::CALL_WITH_ARGS)
    );

    dct8::lexical_scope scope;
    compile_arena       arena(scope);

    // 1. VRegBank allocation + MachProgram move rebinds `vreg_is_float` compatibility shim cleanly.
    {
        MachProgram    p1(arena);
        const uint16_t g  = p1.new_vreg(VRegBank::Gpr64);
        const uint16_t f  = p1.new_vreg(VRegBank::Fpr64);
        const uint16_t b0 = p1.new_vreg(false);
        const uint16_t b1 = p1.new_vreg(true);
        V16_CHECK(p1.vreg_bank(g) == VRegBank::Gpr64 && p1.vreg_bank(f) == VRegBank::Fpr64);
        V16_CHECK(p1.vreg_bank(b0) == VRegBank::Gpr64 && p1.vreg_bank(b1) == VRegBank::Fpr64);

        MachProgram p2(std::move(p1));
        V16_CHECK(p2.vreg_banks.size() == 4u);
        V16_CHECK(p2.vreg_is_float.resize(2u));
        p2.num_vregs = 2u;
        V16_CHECK(p2.vreg_banks.size() == 2u && p2.vreg_bank(1u) == VRegBank::Fpr64);

        MachProgram p3(arena);
        p3 = std::move(p2);
        V16_CHECK(p3.vreg_is_float.resize(1u));
        p3.num_vregs = 1u;
        V16_CHECK(p3.vreg_banks.size() == 1u && p3.vreg_bank(0u) == VRegBank::Gpr64);
    }

    // 2. Deterministic verifier rejections for bank misuse, OOB MachOp, and SimdMode mismatch.
    {
        MachProgram    bad_ls8(arena);
        const uint16_t bp = bad_ls8.imm_i64(0);
        const uint16_t fd = bad_ls8.new_vreg(VRegBank::Fpr64);
        bad_ls8.emit(MachInst{.op = MachOp::LoadS8, .dst = fd, .lhs = bp});
        bad_ls8.emit(MachInst{.op = MachOp::RetF64, .lhs = fd});
        const CompiledArtifact a1 = compile_mach_program(bad_ls8, host_arch(), nullptr);
        V16_CHECK(
            !a1.ok()
            && std::string_view(a1.error).find("VERIFY_BANK_MISMATCH") != std::string_view::npos
        );

        MachProgram    bad_lf32(arena);
        const uint16_t bp2 = bad_lf32.imm_i64(0);
        const uint16_t gd  = bad_lf32.new_vreg(VRegBank::Gpr64);
        bad_lf32.emit(MachInst{.op = MachOp::LoadF32AsF64, .dst = gd, .lhs = bp2});
        bad_lf32.emit(MachInst{.op = MachOp::RetI64, .lhs = gd});
        const CompiledArtifact a2 = compile_mach_program(bad_lf32, host_arch(), nullptr);
        V16_CHECK(
            !a2.ok()
            && std::string_view(a2.error).find("VERIFY_BANK_MISMATCH") != std::string_view::npos
        );

        MachProgram    bad_sf32(arena);
        const uint16_t bp3 = bad_sf32.imm_i64(0);
        bad_sf32.emit(MachInst{.op = MachOp::StoreF64AsF32, .lhs = bp3, .rhs = bp3});
        bad_sf32.emit(MachInst{.op = MachOp::RetI64, .lhs = bp3});
        const CompiledArtifact a3 = compile_mach_program(bad_sf32, host_arch(), nullptr);
        V16_CHECK(
            !a3.ok()
            && std::string_view(a3.error).find("VERIFY_BANK_MISMATCH") != std::string_view::npos
        );

        MachProgram bad_op(arena);
        bad_op.emit(MachInst{.op = static_cast<MachOp>(200u)});
        const CompiledArtifact a4 = compile_mach_program(bad_op, host_arch(), nullptr);
        V16_CHECK(
            !a4.ok() && std::string_view(a4.error).find("VERIFY_OP_OOB") != std::string_view::npos
        );

        MachProgram            empty_p(arena);
        const CompiledArtifact a5 = compile_mach_program(empty_p, host_arch(), nullptr);
        V16_CHECK(
            !a5.ok()
            && std::string_view(a5.error).find("VERIFY_EMPTY_PROGRAM") != std::string_view::npos
        );

        MachProgram                     no_term(arena);
        [[maybe_unused]] const uint16_t unused_c = no_term.imm_i64(42);
        const CompiledArtifact          a6 = compile_mach_program(no_term, host_arch(), nullptr);
        V16_CHECK(
            !a6.ok()
            && std::string_view(a6.error).find("VERIFY_MISSING_FINAL_TERM")
                   != std::string_view::npos
        );

        // SimdMode / TargetArch mismatches rejected deterministically.
        {
            MachProgram sp(arena);
            sp.emit(MachInst{.op = MachOp::RetI64, .lhs = sp.imm_i64(0)});
            const CompiledArtifact m1 = compile_mach_program(
                sp, TargetArch::X86_64, CompileOptions{.simd_mode = SimdMode::Neon128}
            );
            V16_CHECK(
                !m1.ok()
                && std::string_view(m1.error).find("VERIFY_SIMD_MODE_ARCH_MISMATCH")
                       != std::string_view::npos
            );
            const CompiledArtifact m2 = compile_mach_program(
                sp, TargetArch::ARM64, CompileOptions{.simd_mode = SimdMode::Avx2_256}
            );
            V16_CHECK(
                !m2.ok()
                && std::string_view(m2.error).find("VERIFY_SIMD_MODE_ARCH_MISMATCH")
                       != std::string_view::npos
            );
        }

        MachProgram    bad_si16(arena);
        const uint16_t bp4 = bad_si16.imm_i64(0);
        const uint16_t fv4 = bad_si16.imm_f64(1.5);
        bad_si16.emit(MachInst{.op = MachOp::StoreI16, .lhs = bp4, .rhs = fv4});
        bad_si16.emit(MachInst{.op = MachOp::RetI64, .lhs = bp4});
        const CompiledArtifact a7 = compile_mach_program(bad_si16, host_arch(), nullptr);
        V16_CHECK(
            !a7.ok()
            && std::string_view(a7.error).find("VERIFY_BANK_MISMATCH") != std::string_view::npos
        );

        MachProgram    bad_ls16(arena);
        const uint16_t bp5 = bad_ls16.imm_i64(0);
        const uint16_t fd5 = bad_ls16.new_vreg(VRegBank::Fpr64);
        bad_ls16.emit(MachInst{.op = MachOp::LoadS16, .dst = fd5, .lhs = bp5});
        bad_ls16.emit(MachInst{.op = MachOp::RetF64, .lhs = fd5});
        const CompiledArtifact a8 = compile_mach_program(bad_ls16, host_arch(), nullptr);
        V16_CHECK(
            !a8.ok()
            && std::string_view(a8.error).find("VERIFY_BANK_MISMATCH") != std::string_view::npos
        );
    }

    std::printf(
        "  [OK] mach_ops.def (%zu ops), K_MACH_OP_TABLE, and VRegBank contracts passed!\n",
        K_MACH_OP_COUNT
    );
}

void verify_dual_isa_zero_nop(
    const MachProgram& prog, bool* saw_gpr_spill = nullptr, bool* saw_fpr_spill = nullptr
) {
    for (TargetArch arch : {TargetArch::ARM64, TargetArch::X86_64}) {
        InspectArtifact        ins;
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
    size_t              total_progs = 0;
    size_t              total_runs  = 0;

    auto assert_bits_eq = [](uint64_t jit_bits, uint64_t orc_bits) {
        V16_CHECK(std::memcmp(&jit_bits, &orc_bits, sizeof(uint64_t)) == 0);
    };

    // Verify indirect native calls on both target emitters and the host oracle.
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        MachProgram         p(arena);
        p.num_params          = 3;
        const uint16_t target = p.new_vreg(VRegBank::Gpr64);
        const uint16_t lhs    = p.new_vreg(VRegBank::Gpr64);
        const uint16_t rhs    = p.new_vreg(VRegBank::Gpr64);
        const uint16_t result = p.new_vreg(VRegBank::Gpr64);
        const uint16_t args[] = {lhs, rhs};
        p.emit(
            MachInst{
                .op            = MachOp::CallIndirectI64,
                .num_call_args = 2,
                .dst           = result,
                .lhs           = target,
                .call_arg_off  = p.push_call_args(args)
            }
        );
        p.emit(MachInst{.op = MachOp::RetI64, .lhs = result});
        verify_dual_isa_zero_nop(p);
        ExecutableCode code = mat1(compile_mach_program(p, host_arch(), nullptr), "indirect_call");
        V16_CHECK(code.valid());
        const uint64_t     call_args[] = {reinterpret_cast<uintptr_t>(&dummy_cold_helper), 7u, 9u};
        const OracleResult oracle      = eval_mach_program_oracle(p, call_args, opts);
        V16_CHECK(oracle.ok && oracle.val0 == 79u);
        using IndirectFn = int64_t (*)(uint64_t, int64_t, int64_t);
        V16_CHECK(code.entry_as<IndirectFn>()(call_args[0], 7, 9) == 79);
        ++total_runs;
        ++total_progs;
    }

    // 0. Oracle parity on hand-written substrate programs.
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);

        MachProgram loop_p = build_loop_sum_program(arena);
        verify_dual_isa_zero_nop(loop_p);
        ExecutableCode e_loop = mat1(compile_mach_program(loop_p, host_arch(), nullptr), "orc_lp");
        V16_CHECK(e_loop.valid());
        for (int64_t n : {int64_t{0}, int64_t{1}, int64_t{37}, int64_t{500}}) {
            const uint64_t     a[1] = {static_cast<uint64_t>(n)};
            const OracleResult orc  = eval_mach_program_oracle(loop_p, a, opts);
            V16_CHECK(orc.ok && orc.ret_kind == RetKind::I64);
            const uint64_t jit = static_cast<uint64_t>(e_loop.entry_as<int64_t (*)(int64_t)>()(n));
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
        const uint64_t     fp_args[2] = {reinterpret_cast<uintptr_t>(orc_arr), 6ULL};
        const OracleResult orc_fp     = eval_mach_program_oracle(fp_p, fp_args, opts);
        V16_CHECK(orc_fp.ok);
        const uint64_t jit_fp
            = static_cast<uint64_t>(e_fp.entry_as<int64_t (*)(double*, int64_t)>()(jit_arr, 6));
        assert_bits_eq(jit_fp, orc_fp.val0);
        V16_CHECK(std::memcmp(jit_arr, orc_arr, sizeof(jit_arr)) == 0);
        ++total_progs;
        ++total_runs;

        MachProgram fib_p = build_recursive_fib_program(arena);
        verify_dual_isa_zero_nop(fib_p);
        ExecutableCode e_fib = mat1(compile_mach_program(fib_p, host_arch(), nullptr), "orc_fib");
        const uint64_t fib_a[1]    = {14ULL};
        const OracleResult orc_fib = eval_mach_program_oracle(fib_p, fib_a, opts);
        V16_CHECK(orc_fib.ok);
        assert_bits_eq(
            static_cast<uint64_t>(e_fib.entry_as<int64_t (*)(int64_t)>()(14)), orc_fib.val0
        );
        ++total_progs;
        ++total_runs;

        MachProgram v2_p = build_v2_extensions_program(arena);
        verify_dual_isa_zero_nop(v2_p);
        ExecutableCode e_v2 = mat1(compile_mach_program(v2_p, host_arch(), nullptr), "orc_v2");
        uint8_t        j_cards[64]{};
        uint8_t        o_cards[64]{};
        uint16_t       u16s[4] = {0x1111, 0xFFFF, 0x2222, 0x3333};
        int64_t        j_slot[16]{};
        int64_t        o_slot[16]{};
        j_slot[1]           = 1000;
        o_slot[1]           = 1000;
        j_slot[8]           = 777;
        o_slot[8]           = 777;
        const uint64_t tval = (3ULL << 22u) | (19ULL << 9u) | (1ULL << 5u);
        const uint64_t v2_a[4]
            = {reinterpret_cast<uintptr_t>(o_cards),
               reinterpret_cast<uintptr_t>(u16s),
               reinterpret_cast<uintptr_t>(o_slot),
               tval};
        const OracleResult orc_v2 = eval_mach_program_oracle(v2_p, v2_a, opts);
        V16_CHECK(orc_v2.ok);
        const uint64_t jit_v2 = static_cast<uint64_t>(
            e_v2.entry_as<int64_t (*)(uint8_t*, uint16_t*, int64_t*, uint64_t)>()(
                j_cards, u16s, j_slot, tval
            )
        );
        assert_bits_eq(jit_v2, orc_v2.val0);
        V16_CHECK(std::memcmp(j_cards, o_cards, sizeof(j_cards)) == 0);
        V16_CHECK(std::memcmp(j_slot, o_slot, sizeof(j_slot)) == 0);
        ++total_progs;
        ++total_runs;

        MachProgram a12_p = build_twelve_arg_caller(arena);
        verify_dual_isa_zero_nop(a12_p);
        ExecutableCode     e_12 = mat1(compile_mach_program(a12_p, host_arch(), nullptr), "orc_12");
        const OracleResult orc_12
            = eval_mach_program_oracle(a12_p, std::span<const uint64_t>{}, opts);
        V16_CHECK(orc_12.ok);
        assert_bits_eq(static_cast<uint64_t>(e_12.entry_as<int64_t (*)()>()()), orc_12.val0);
        ++total_progs;
        ++total_runs;
    }

    SplitMix64 rng(0x5631365F4F524143ULL);

    // Category A (40 seeded programs): Random DAG + Diamonds + Hot/Cold + StackSlots + Memory
    {
        constexpr size_t kCatA     = 40;
        constexpr size_t kBufBytes = 256;
        for (size_t tc = 0; tc < kCatA; ++tc) {
            dct8::lexical_scope scope;
            compile_arena       arena(scope);
            MachProgram         p(arena);
            p.num_params         = 5;   // (uint8_t* buf, int64_t a, int64_t b, double x, double y)
            const uint16_t v_buf = p.new_vreg(VRegBank::Gpr64);
            const uint16_t v_a   = p.new_vreg(VRegBank::Gpr64);
            const uint16_t v_b   = p.new_vreg(VRegBank::Gpr64);
            const uint16_t v_x   = p.new_vreg(VRegBank::Fpr64);
            const uint16_t v_y   = p.new_vreg(VRegBank::Fpr64);

            const FrameSlot                 fslot    = p.alloc_slot(32);
            FrameSlot                       arr_slot = p.begin_slot_array();
            [[maybe_unused]] const uint32_t s_i0     = p.push_slot_array(arr_slot);
            [[maybe_unused]] const uint32_t s_i1     = p.push_slot_array(arr_slot);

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
                const uint16_t ls1  = p.ld_i64(s1, 0);
                gpool.push_back(p.bin_i64(MachOp::XorI64, lu32, ls32));
                gpool.push_back(
                    p.bin_i64(MachOp::AddI64, p.bin_i64(MachOp::OrI64, lu8, lu16), ls1)
                );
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
                    const uint16_t r   = p.new_vreg(VRegBank::Gpr64);
                    const uint32_t sub = rng.range(3u);
                    if (sub == 0u) {
                        p.emit(MachInst{.op = MachOp::NegI64, .dst = r, .lhs = ga});
                    } else if (sub == 1u) {
                        p.emit(
                            MachInst{
                                .op    = MachOp::AddImmI64,
                                .dst   = r,
                                .lhs   = ga,
                                .imm32 = rng.signed_range(-5000, 5000)
                            }
                        );
                    } else {
                        p.emit(
                            MachInst{
                                .op    = MachOp::AndImmI64,
                                .dst   = r,
                                .lhs   = ga,
                                .imm32 = rng.signed_range(-65536, 65535)
                            }
                        );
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
                    p.emit(
                        MachInst{
                            .op   = MachOp::CmpI64,
                            .cond = static_cast<CondCode>(rng.range(10u)),
                            .dst  = c,
                            .lhs  = ga,
                            .rhs  = gb
                        }
                    );
                    const uint16_t sel = p.new_vreg(VRegBank::Gpr64);
                    p.emit(
                        MachInst{
                            .op = MachOp::SelectI64, .dst = sel, .lhs = ga, .rhs = gb, .fn_vreg = c
                        }
                    );
                    gpool.push_back(sel);
                    break;
                }
                case 10: {
                    const MachOp fops[4]
                        = {MachOp::AddF64, MachOp::SubF64, MachOp::MulF64, MachOp::DivF64};
                    const uint16_t denom = (rng.range(2u) == 0u) ?
                                               p.bin_f64(MachOp::AddF64, p.imm_f64(1.25), fb) :
                                               fb;
                    const uint32_t fi    = rng.range(4u);
                    fpool.push_back(p.bin_f64(fops[fi], fa, (fi == 3u) ? denom : fb));
                    break;
                }
                case 11: {
                    const uint16_t r  = p.new_vreg(VRegBank::Fpr64);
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
                    p.emit(
                        MachInst{
                            .op   = MachOp::CmpF64,
                            .cond = static_cast<CondCode>(rng.range(6u)),
                            .dst  = c,
                            .lhs  = fa,
                            .rhs  = fb
                        }
                    );
                    const uint16_t sf = p.new_vreg(VRegBank::Fpr64);
                    p.emit(
                        MachInst{
                            .op = MachOp::SelectF64, .dst = sf, .lhs = fa, .rhs = fb, .fn_vreg = c
                        }
                    );
                    fpool.push_back(sf);
                    break;
                }
                default: {
                    const uint16_t cv = p.new_vreg(VRegBank::Fpr64);
                    p.emit(
                        MachInst{.op = MachOp::CvtI64ToF64, .dst = cv, .lhs = p.and_imm(ga, 0xFFFF)}
                    );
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

            const uint16_t l_cold  = p.new_label();
            const uint16_t l_else  = p.new_label();
            const uint16_t l_join  = p.new_label();
            const auto     br_kind = static_cast<uint32_t>(tc % 5u);
            if (br_kind == 0u) {
                p.emit(
                    MachInst{
                        .op = MachOp::BranchZero, .lhs = p.and_imm(v_a, 1), .target_label = l_cold
                    }
                );
            } else if (br_kind == 1u) {
                p.emit(
                    MachInst{
                        .op           = MachOp::BranchNonZero,
                        .lhs          = p.and_imm(v_b, 1),
                        .target_label = l_cold
                    }
                );
            } else if (br_kind == 2u) {
                p.br_cmp(static_cast<CondCode>(tc % 10u), v_a, v_b, l_cold);
            } else if (br_kind == 3u) {
                p.br_cmp_imm(
                    static_cast<CondCode>(tc % 10u), v_a, rng.signed_range(-100, 100), l_cold
                );
            } else {
                p.br_fcmp(static_cast<CondCode>(tc % 6u), v_x, v_y, l_cold);
            }

            p.jmp(l_else);
            p.mark_cold(l_cold);
            p.emit(MachInst{.op = MachOp::AddImmI64, .dst = v_acc, .lhs = v_acc, .imm32 = 1337});
            p.emit(
                MachInst{.op = MachOp::AddF64, .dst = v_facc, .lhs = v_facc, .rhs = p.imm_f64(3.5)}
            );
            p.jmp(l_join);

            p.mark(l_else);
            p.emit(MachInst{.op = MachOp::AddImmI64, .dst = v_acc, .lhs = v_acc, .imm32 = -42});
            p.emit(
                MachInst{.op = MachOp::SubF64, .dst = v_facc, .lhs = v_facc, .rhs = p.imm_f64(1.25)}
            );
            p.mark(l_join);

            p.st_i64(v_buf, 0, v_acc);
            p.st_f64(v_buf, 8, v_facc);
            p.emit(MachInst{.op = MachOp::StoreI32, .lhs = v_buf, .rhs = gpool[0], .imm32 = 16});
            p.emit(MachInst{.op = MachOp::StoreU8, .lhs = v_buf, .rhs = gpool[1], .imm32 = 20});
            p.emit(
                MachInst{
                    .op    = MachOp::StoreU8,
                    .lhs   = v_buf,
                    .rhs   = gpool[2],
                    .imm32 = static_cast<int32_t>(24u + (tc % 16u))
                }
            );
            p.st_i64(v_buf, 64, p.bin_i64(MachOp::XorI64, v_acc, p.ld_i64(v_buf, 0)));

            const uint16_t fb_bits = p.new_vreg(VRegBank::Gpr64);
            p.emit(MachInst{.op = MachOp::BitcastF64ToI64, .dst = fb_bits, .lhs = v_facc});
            p.emit(
                MachInst{.op = MachOp::RetI64, .lhs = p.bin_i64(MachOp::XorI64, v_acc, fb_bits)}
            );

            verify_dual_isa_zero_nop(p);
            ExecutableCode code = mat1(compile_mach_program(p, host_arch(), nullptr), "fuzz_cat_a");
            V16_CHECK(code.valid());
            using CatAFn = int64_t (*)(uint8_t*, int64_t, int64_t, double, double);
            auto fn      = code.entry_as<CatAFn>();

            for (int r = 0; r < 2; ++r) {
                alignas(8) uint8_t jbuf[kBufBytes]{};
                alignas(8) uint8_t obuf[kBufBytes]{};
                for (size_t i = 0; i < kBufBytes; ++i) {
                    const auto bval
                        = static_cast<uint8_t>((i * 7u + tc + static_cast<uint32_t>(r)) & 0xFFu);
                    jbuf[i] = bval;
                    obuf[i] = bval;
                }
                const auto     a = static_cast<int64_t>(rng.next());
                const auto     b = static_cast<int64_t>(rng.next());
                const double   x = static_cast<double>(rng.signed_range(-200, 200)) * 0.125;
                const double   y = static_cast<double>(rng.signed_range(-200, 200)) * 0.125 + 0.375;
                const uint64_t oargs[5]
                    = {reinterpret_cast<uintptr_t>(obuf),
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
            compile_arena       arena(scope);
            MachProgram         p(arena);
            p.num_params          = 4;   // (int64_t* out, int64_t n, int64_t step, double init_f)
            const uint16_t v_out  = p.new_vreg(VRegBank::Gpr64);
            const uint16_t v_n    = p.new_vreg(VRegBank::Gpr64);
            const uint16_t v_step = p.new_vreg(VRegBank::Gpr64);
            const uint16_t v_init = p.new_vreg(VRegBank::Fpr64);

            const uint16_t v_i    = p.imm_i64(0);
            const uint16_t v_sum  = p.imm_i64(rng.signed_range(-100, 100));
            const uint16_t v_facc = p.new_vreg(VRegBank::Fpr64);
            p.emit(MachInst{.op = MachOp::MovF64, .dst = v_facc, .lhs = v_init});
            const uint16_t l_hdr  = p.new_label();
            const uint16_t l_exit = p.new_label();
            const uint16_t l_ovf  = p.new_label();

            p.mark(l_hdr);
            p.br_cmp(CondCode::Ge, v_i, v_n, l_exit);
            const uint16_t v_prod = p.new_vreg(VRegBank::Gpr64);
            p.emit(
                MachInst{
                    .op           = MachOp::MulI64Ovf,
                    .dst          = v_prod,
                    .lhs          = v_i,
                    .rhs          = v_step,
                    .target_label = l_ovf
                }
            );
            if ((tc & 1u) == 0u) {
                p.emit(
                    MachInst{
                        .op           = MachOp::AddI64Ovf,
                        .dst          = v_sum,
                        .lhs          = v_sum,
                        .rhs          = v_prod,
                        .target_label = l_ovf
                    }
                );
            } else {
                p.emit(
                    MachInst{
                        .op           = MachOp::SubI64Ovf,
                        .dst          = v_sum,
                        .lhs          = v_sum,
                        .rhs          = v_prod,
                        .target_label = l_ovf
                    }
                );
            }
            const uint16_t v_fi = p.new_vreg(VRegBank::Fpr64);
            p.emit(MachInst{.op = MachOp::CvtI64ToF64, .dst = v_fi, .lhs = v_i});
            const uint16_t v_fnxt = p.bin_f64(
                MachOp::AddF64, p.bin_f64(MachOp::MulF64, v_facc, p.imm_f64(1.0625)), v_fi
            );
            p.emit(MachInst{.op = MachOp::MovF64, .dst = v_facc, .lhs = v_fnxt});
            const uint16_t v_slot
                = p.bin_i64(MachOp::AddI64, v_out, p.sh_imm(ShiftKind::Shl, p.and_imm(v_i, 7), 3));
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
            auto fn      = code.entry_as<CatBFn>();

            const int64_t steps_list[2] = {rng.signed_range(-17, 17), int64_t{1} << 60};
            for (int64_t step_v : steps_list) {
                int64_t        jout[8]{};
                int64_t        oout[8]{};
                const int64_t  n      = 12 + static_cast<int64_t>(tc % 19u);
                const double   init_f = 0.5 + static_cast<double>(tc) * 0.125;
                const uint64_t oargs[4]
                    = {reinterpret_cast<uintptr_t>(oout),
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
            compile_arena       arena(scope);
            MachProgram         p(arena);
            p.num_params        = 2;
            const uint16_t v_si = p.new_vreg(VRegBank::Gpr64);
            const uint16_t v_sf = p.new_vreg(VRegBank::Fpr64);

            std::array<uint16_t, kNgpr> gs{};
            std::array<uint16_t, kNfpr> fs{};
            for (size_t k = 0; k < kNgpr; ++k) {
                gs[k] = p.add_imm(v_si, static_cast<int32_t>((k + 1u) * 31u + tc));
            }
            for (size_t k = 0; k < kNfpr; ++k) {
                fs[k] = p.bin_f64(
                    MachOp::AddF64, v_sf, p.imm_f64(static_cast<double>(k + 1u) * 0.25)
                );
            }

            const uint16_t c_hlp
                = p.add_const_u64(reinterpret_cast<uint64_t>(&dummy_cold_helper), "hlp");
            const uint16_t c_fhlp
                = p.add_const_u64(reinterpret_cast<uint64_t>(&oracle_helper_mix_f64), "fhlp");
            const uint16_t call_g = p.new_vreg(VRegBank::Gpr64);
            p.emit(
                MachInst{
                    .op            = MachOp::CallConstPtrI64,
                    .num_call_args = 2,
                    .dst           = call_g,
                    .const_idx     = c_hlp,
                    .call_arg_off  = p.push_call_args({gs[tc % kNgpr], gs[(tc + 7u) % kNgpr]})
                }
            );
            const uint16_t call_f = p.new_vreg(VRegBank::Fpr64);
            p.emit(
                MachInst{
                    .op            = MachOp::CallConstPtrF64,
                    .num_call_args = 2,
                    .dst           = call_f,
                    .const_idx     = c_fhlp,
                    .call_arg_off  = p.push_call_args({fs[tc % kNfpr], fs[(tc + 11u) % kNfpr]})
                }
            );

            uint16_t gacc = call_g;
            for (size_t k = 0; k < kNgpr; ++k) {
                const uint16_t x = gs[(k * 5u + tc) % kNgpr];
                gacc             = p.bin_i64((k & 1u) ? MachOp::XorI64 : MachOp::AddI64, gacc, x);
            }
            uint16_t facc = call_f;
            for (size_t k = 0; k < kNfpr; ++k) {
                const uint16_t y = fs[(k * 7u + tc) % kNfpr];
                facc             = p.bin_f64((k & 1u) ? MachOp::SubF64 : MachOp::AddF64, facc, y);
            }
            const uint16_t fbits = p.new_vreg(VRegBank::Gpr64);
            p.emit(MachInst{.op = MachOp::BitcastF64ToI64, .dst = fbits, .lhs = facc});
            p.emit(MachInst{.op = MachOp::RetI64, .lhs = p.bin_i64(MachOp::XorI64, gacc, fbits)});

            verify_dual_isa_zero_nop(p, &saw_gpr_spill, &saw_fpr_spill);
            ExecutableCode code = mat1(compile_mach_program(p, host_arch(), nullptr), "fuzz_cat_c");
            V16_CHECK(code.valid());
            const int64_t      si       = rng.signed_range(-10000, 10000);
            const double       sf       = static_cast<double>(rng.signed_range(-100, 100)) * 0.5;
            const uint64_t     oargs[2] = {static_cast<uint64_t>(si), std::bit_cast<uint64_t>(sf)};
            const OracleResult orc      = eval_mach_program_oracle(p, oargs, opts);
            V16_CHECK(orc.ok);
            const uint64_t jit
                = static_cast<uint64_t>(code.entry_as<int64_t (*)(int64_t, double)>()(si, sf));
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
            compile_arena       arena(scope);
            MachProgram         p(arena);
            p.num_params        = 2;
            const uint16_t v_gi = p.new_vreg(VRegBank::Gpr64);
            const uint16_t v_gf = p.new_vreg(VRegBank::Fpr64);
            const auto     kind = static_cast<uint32_t>(tc % 3u);

            if (kind == 0u) {
                std::array<uint16_t, 10> args{};
                for (size_t k = 0; k < 10; ++k) {
                    args[k] = p.add_imm(v_gi, static_cast<int32_t>(k * 3u + tc));
                }
                const uint16_t c10
                    = p.add_const_u64(reinterpret_cast<uint64_t>(&oracle_helper_10gpr), "h10g");
                const uint16_t r10 = p.new_vreg(VRegBank::Gpr64);
                p.emit(
                    MachInst{
                        .op            = MachOp::CallConstPtrI64,
                        .num_call_args = 10,
                        .dst           = r10,
                        .const_idx     = c10,
                        .call_arg_off  = p.push_call_args(args)
                    }
                );
                const uint16_t cbox
                    = p.add_const_u64(reinterpret_cast<uint64_t>(&oracle_helper_box_f64), "hbox");
                const uint16_t rbox = p.new_vreg(VRegBank::Gpr64);
                p.emit(
                    MachInst{
                        .op            = MachOp::CallConstPtrBoxF64,
                        .num_call_args = 1,
                        .dst           = rbox,
                        .const_idx     = cbox,
                        .call_arg_off  = p.push_call_args({v_gf})
                    }
                );
                p.emit(MachInst{.op = MachOp::RetI64, .lhs = p.bin_i64(MachOp::XorI64, r10, rbox)});
            } else if (kind == 1u) {
                std::array<uint16_t, 12> fargs{};
                for (size_t k = 0; k < 12; ++k) {
                    fargs[k] = p.bin_f64(
                        MachOp::AddF64, v_gf, p.imm_f64(static_cast<double>(k) * 0.5 + 0.125)
                    );
                }
                const uint16_t c12
                    = p.add_const_u64(reinterpret_cast<uint64_t>(&oracle_helper_12fpr), "h12f");
                const uint16_t r12 = p.new_vreg(VRegBank::Fpr64);
                p.emit(
                    MachInst{
                        .op            = MachOp::CallConstPtrF64,
                        .num_call_args = 12,
                        .dst           = r12,
                        .const_idx     = c12,
                        .call_arg_off  = p.push_call_args(fargs)
                    }
                );
                const uint16_t bits = p.new_vreg(VRegBank::Gpr64);
                p.emit(MachInst{.op = MachOp::BitcastF64ToI64, .dst = bits, .lhs = r12});
                p.emit(
                    MachInst{.op = MachOp::RetI64, .lhs = p.bin_i64(MachOp::AddI64, bits, v_gi)}
                );
            } else {
                const uint16_t c16
                    = p.add_const_u64(reinterpret_cast<uint64_t>(&oracle_helper_16mixed), "h16m");
                const uint16_t cp_salt = p.ld_cp(p.add_const_u64(0x123456789ABCDEF0ULL, "salt"));
                std::array<uint16_t, 16> margs{};
                for (size_t k = 0; k < 8; ++k) {
                    margs[k] = p.add_imm(v_gi, static_cast<int32_t>(k * 5u - 10));
                }
                for (size_t k = 0; k < 8; ++k) {
                    margs[8 + k]
                        = p.bin_f64(MachOp::AddF64, v_gf, p.imm_f64(static_cast<double>(k) * 0.25));
                }
                const uint16_t r16 = p.new_vreg(VRegBank::Gpr64);
                p.emit(
                    MachInst{
                        .op            = MachOp::CallConstPtrI64,
                        .num_call_args = 16,
                        .dst           = r16,
                        .const_idx     = c16,
                        .call_arg_off  = p.push_call_args(margs)
                    }
                );
                p.emit(
                    MachInst{.op = MachOp::RetI64, .lhs = p.bin_i64(MachOp::XorI64, r16, cp_salt)}
                );
            }

            verify_dual_isa_zero_nop(p);
            ExecutableCode code = mat1(compile_mach_program(p, host_arch(), nullptr), "fuzz_cat_d");
            V16_CHECK(code.valid());
            const int64_t      bi       = rng.signed_range(-500, 500);
            const double       bf       = static_cast<double>(rng.signed_range(-50, 50)) * 0.25;
            const uint64_t     oargs[2] = {static_cast<uint64_t>(bi), std::bit_cast<uint64_t>(bf)};
            const OracleResult orc      = eval_mach_program_oracle(p, oargs, opts);
            V16_CHECK(orc.ok);
            const uint64_t jit
                = static_cast<uint64_t>(code.entry_as<int64_t (*)(int64_t, double)>()(bi, bf));
            assert_bits_eq(jit, orc.val0);
            ++total_progs;
            ++total_runs;
        }
    }

    // Category E (30 seeded programs): FMA-tripwire float expressions (`allow_fma=false`)
    {
        constexpr size_t kCatE  = 30;
        const double     trip_a = 1.0 + 0x1p-27;
        const double     trip_b = 1.0 - 0x1p-27;
        const double     trip_c = -1.0;
        V16_CHECK(std::bit_cast<uint64_t>(std::fma(trip_a, trip_b, trip_c)) != 0ULL);

        for (size_t tc = 0; tc < kCatE; ++tc) {
            dct8::lexical_scope scope;
            compile_arena       arena(scope);
            MachProgram         p(arena);
            p.ret_kind        = RetKind::F64;
            p.num_params      = 4;
            const uint16_t va = p.new_vreg(VRegBank::Fpr64);
            const uint16_t vb = p.new_vreg(VRegBank::Fpr64);
            const uint16_t vc = p.new_vreg(VRegBank::Fpr64);
            const uint16_t vd = p.new_vreg(VRegBank::Fpr64);

            uint16_t cur = p.bin_f64(MachOp::AddF64, p.bin_f64(MachOp::MulF64, va, vb), vc);
            if (tc > 0u) {
                const uint16_t kahan = p.bin_f64(
                    MachOp::SubF64,
                    p.bin_f64(MachOp::MulF64, va, vd),
                    p.bin_f64(MachOp::MulF64, vb, vc)
                );
                cur = p.bin_f64((tc & 1u) ? MachOp::AddF64 : MachOp::SubF64, cur, kahan);
                for (size_t step = 0; step < (tc % 5u); ++step) {
                    const double   eps  = std::ldexp(1.0, -27 - static_cast<int>(step % 4u));
                    const uint16_t u1   = p.bin_f64(MachOp::AddF64, p.imm_f64(1.0), p.imm_f64(eps));
                    const uint16_t u2   = p.bin_f64(MachOp::SubF64, p.imm_f64(1.0), p.imm_f64(eps));
                    const uint16_t prod = p.bin_f64(MachOp::MulF64, u1, u2);
                    cur                 = p.bin_f64(
                        MachOp::AddF64, cur, p.bin_f64(MachOp::AddF64, prod, p.imm_f64(-1.0))
                    );
                }
            }
            p.emit(MachInst{.op = MachOp::RetF64, .lhs = cur});

            verify_dual_isa_zero_nop(p);
            ExecutableCode code = mat1(compile_mach_program(p, host_arch(), nullptr), "fuzz_cat_e");
            V16_CHECK(code.valid());
            using CatEFn = double (*)(double, double, double, double);
            auto fn      = code.entry_as<CatEFn>();

            const double da = (tc == 0u) ?
                                  trip_a :
                                  (1.0 + std::ldexp(static_cast<double>(1u + (tc % 7u)), -27));
            const double db = (tc == 0u) ?
                                  trip_b :
                                  (1.0 - std::ldexp(static_cast<double>(1u + (tc % 7u)), -27));
            const double dc
                = (tc == 0u) ? trip_c : -(1.0 + std::ldexp(static_cast<double>(tc % 3u), -51));
            const double   dd = 1.0 + std::ldexp(static_cast<double>(1u + ((tc + 2u) % 5u)), -26);
            const uint64_t oargs[4]
                = {std::bit_cast<uint64_t>(da),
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
        constexpr size_t                          kCatF           = 25;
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
            compile_arena       arena(scope);
            MachProgram         p(arena);
            p.num_params      = 2;
            const uint16_t va = p.new_vreg(VRegBank::Fpr64);
            const uint16_t vb = p.new_vreg(VRegBank::Fpr64);

            uint16_t mask = p.imm_i64(0);
            for (uint8_t c = 0; c < 6; ++c) {
                const uint16_t cr = p.new_vreg(VRegBank::Gpr64);
                p.emit(
                    MachInst{
                        .op   = MachOp::CmpF64,
                        .cond = static_cast<CondCode>(c),
                        .dst  = cr,
                        .lhs  = va,
                        .rhs  = vb
                    }
                );
                mask = p.bin_i64(MachOp::OrI64, mask, p.sh_imm(ShiftKind::Shl, cr, c));

                const uint16_t l_t = p.new_label();
                const uint16_t l_d = p.new_label();
                p.br_fcmp(static_cast<CondCode>(c), va, vb, l_t);
                p.jmp(l_d);
                p.mark(l_t);
                p.emit(
                    MachInst{
                        .op  = MachOp::OrI64,
                        .dst = mask,
                        .lhs = mask,
                        .rhs = p.imm_i64(int64_t{1} << (6 + c))
                    }
                );
                p.mark(l_d);
            }

            const uint16_t neg_a = p.new_vreg(VRegBank::Fpr64);
            p.emit(MachInst{.op = MachOp::NegF64, .dst = neg_a, .lhs = va});
            const uint16_t abs_b = p.new_vreg(VRegBank::Fpr64);
            p.emit(MachInst{.op = MachOp::AbsF64, .dst = abs_b, .lhs = vb});
            const uint16_t sel = p.new_vreg(VRegBank::Fpr64);
            p.emit(
                MachInst{
                    .op      = MachOp::SelectF64,
                    .dst     = sel,
                    .lhs     = neg_a,
                    .rhs     = abs_b,
                    .fn_vreg = p.and_imm(mask, 1)
                }
            );

            uint16_t   fexpr  = sel;
            const auto op_sel = static_cast<uint32_t>(tc % 5u);
            if (op_sel == 0u)
                fexpr = p.bin_f64(MachOp::AddF64, va, vb);
            else if (op_sel == 1u)
                fexpr = p.bin_f64(MachOp::SubF64, va, vb);
            else if (op_sel == 2u)
                fexpr = p.bin_f64(MachOp::MulF64, va, vb);
            else if (op_sel == 3u)
                fexpr = p.bin_f64(MachOp::DivF64, va, vb);
            else {
                const uint16_t sq = p.new_vreg(VRegBank::Fpr64);
                p.emit(MachInst{.op = MachOp::SqrtF64, .dst = sq, .lhs = va});
                fexpr = sq;
            }

            const uint16_t b_sel = p.new_vreg(VRegBank::Gpr64);
            p.emit(MachInst{.op = MachOp::BitcastF64ToI64, .dst = b_sel, .lhs = sel});
            const uint16_t b_exp = p.new_vreg(VRegBank::Gpr64);
            p.emit(MachInst{.op = MachOp::BitcastF64ToI64, .dst = b_exp, .lhs = fexpr});
            const uint16_t out
                = p.bin_i64(MachOp::XorI64, mask, p.bin_i64(MachOp::XorI64, b_sel, b_exp));
            p.emit(MachInst{.op = MachOp::RetI64, .lhs = out});

            verify_dual_isa_zero_nop(p);
            ExecutableCode code = mat1(compile_mach_program(p, host_arch(), nullptr), "fuzz_cat_f");
            V16_CHECK(code.valid());
            using CatFFn = int64_t (*)(double, double);
            auto fn      = code.entry_as<CatFFn>();

            for (size_t k = 0; k < 4; ++k) {
                const uint64_t ba = kSpecialF64Bits[(tc + k) % kSpecialF64Bits.size()];
                const uint64_t bb = kSpecialF64Bits[(tc * 3u + k * 5u) % kSpecialF64Bits.size()];
                const uint64_t oargs[2] = {ba, bb};
                const OracleResult orc  = eval_mach_program_oracle(p, oargs, opts);
                V16_CHECK(orc.ok);
                const uint64_t jit = static_cast<uint64_t>(
                    fn(std::bit_cast<double>(ba), std::bit_cast<double>(bb))
                );
                assert_bits_eq(jit, orc.val0);
                ++total_runs;
            }
            ++total_progs;
        }
    }

    // Category G (20 seeded programs): INT64_MIN/INT64_MAX overflow corners, shifts, cmps
    {
        constexpr size_t                         kCatG       = 20;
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
            compile_arena       arena(scope);
            MachProgram         p(arena);
            p.num_params      = 2;
            const uint16_t va = p.new_vreg(VRegBank::Gpr64);
            const uint16_t vb = p.new_vreg(VRegBank::Gpr64);

            const uint16_t v_flag     = p.imm_i64(0);
            const uint16_t v_ovf_res  = p.new_vreg(VRegBank::Gpr64);
            const uint16_t l_ovf      = p.new_label();
            const uint16_t l_after    = p.new_label();
            const MachOp   ovf_ops[3] = {MachOp::AddI64Ovf, MachOp::SubI64Ovf, MachOp::MulI64Ovf};
            p.emit(
                MachInst{
                    .op           = ovf_ops[tc % 3u],
                    .dst          = v_ovf_res,
                    .lhs          = va,
                    .rhs          = vb,
                    .target_label = l_ovf
                }
            );
            p.jmp(l_after);
            p.mark_cold(l_ovf);
            p.emit(MachInst{.op = MachOp::MovImm64, .dst = v_flag, .imm64 = 1});
            p.mark(l_after);

            const uint16_t neg_a = p.new_vreg(VRegBank::Gpr64);
            p.emit(MachInst{.op = MachOp::NegI64, .dst = neg_a, .lhs = va});
            const uint16_t shl = p.bin_i64(MachOp::ShlI64, va, vb);
            const uint16_t sar = p.bin_i64(MachOp::SarI64, va, vb);
            uint16_t       acc
                = p.bin_i64(MachOp::XorI64, v_ovf_res, p.sh_imm(ShiftKind::Shl, v_flag, 62));
            acc = p.bin_i64(MachOp::XorI64, acc, p.bin_i64(MachOp::XorI64, neg_a, shl));
            acc = p.bin_i64(MachOp::XorI64, acc, sar);
            for (uint8_t c = 0; c < 10; ++c) {
                const uint16_t cr = p.new_vreg(VRegBank::Gpr64);
                p.emit(
                    MachInst{
                        .op   = MachOp::CmpI64,
                        .cond = static_cast<CondCode>(c),
                        .dst  = cr,
                        .lhs  = va,
                        .rhs  = vb
                    }
                );
                acc = p.bin_i64(MachOp::XorI64, acc, p.sh_imm(ShiftKind::Shl, cr, c));
            }
            p.emit(MachInst{.op = MachOp::RetI64, .lhs = acc});

            verify_dual_isa_zero_nop(p);
            ExecutableCode code = mat1(compile_mach_program(p, host_arch(), nullptr), "fuzz_cat_g");
            V16_CHECK(code.valid());
            auto fn = code.entry_as<int64_t (*)(int64_t, int64_t)>();

            for (size_t k = 0; k < 5; ++k) {
                const int64_t      a        = kI64Corners[(tc + k) % kI64Corners.size()];
                const int64_t      b        = kI64Corners[(tc * 2u + k * 3u) % kI64Corners.size()];
                const uint64_t     oargs[2] = {static_cast<uint64_t>(a), static_cast<uint64_t>(b)};
                const OracleResult orc      = eval_mach_program_oracle(p, oargs, opts);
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
            compile_arena       arena(scope);

            // Entry 1: CallSelfF64 recursive float decay f(n, x)
            MachProgram p_recf(arena);
            p_recf.ret_kind       = RetKind::F64;
            p_recf.num_params     = 2;
            const uint16_t rn     = p_recf.new_vreg(VRegBank::Gpr64);
            const uint16_t rx     = p_recf.new_vreg(VRegBank::Fpr64);
            const uint16_t l_step = p_recf.new_label();
            p_recf.br_cmp_imm(CondCode::Gt, rn, 0, l_step);
            p_recf.emit(MachInst{.op = MachOp::RetF64, .lhs = rx});
            p_recf.mark(l_step);
            const uint16_t nx = p_recf.bin_f64(
                MachOp::AddF64,
                p_recf.bin_f64(MachOp::MulF64, rx, p_recf.imm_f64(0.5)),
                p_recf.imm_f64(1.0)
            );
            const uint16_t rres = p_recf.new_vreg(VRegBank::Fpr64);
            p_recf.emit(
                MachInst{
                    .op            = MachOp::CallSelfF64,
                    .num_call_args = 2,
                    .dst           = rres,
                    .call_arg_off  = p_recf.push_call_args({p_recf.add_imm(rn, -1), nx})
                }
            );
            p_recf.emit(MachInst{.op = MachOp::RetF64, .lhs = rres});

            // Entry 2: Void side-effecting store into caller FrameSlot
            MachProgram p_void(arena);
            p_void.ret_kind       = RetKind::Void;
            p_void.num_params     = 2;
            const uint16_t vp_ptr = p_void.new_vreg(VRegBank::Gpr64);
            const uint16_t vp_n   = p_void.new_vreg(VRegBank::Gpr64);
            p_void.st_i64(vp_ptr, 0, p_void.add_imm(vp_n, static_cast<int32_t>(100 + tc)));
            p_void.emit(MachInst{.op = MachOp::RetI64, .lhs = p_void.imm_i64(0)});

            // Entry 3: 10-FPR incoming stack-param bundle callee
            MachProgram p_f10(arena);
            p_f10.ret_kind   = RetKind::F64;
            p_f10.num_params = 10;
            std::array<uint16_t, 10> fp10{};
            for (size_t k = 0; k < 10; ++k) fp10[k] = p_f10.new_vreg(VRegBank::Fpr64);
            uint16_t fsum = fp10[0];
            for (size_t k = 1; k < 10; ++k) fsum = p_f10.bin_f64(MachOp::AddF64, fsum, fp10[k]);
            p_f10.emit(MachInst{.op = MachOp::RetF64, .lhs = fsum});

            // Entry 0: calls Entry 1, Entry 2 (Void), and Entry 3 (10 FPR stack args)
            MachProgram p_root(arena);
            p_root.num_params    = 3;   // (int64_t n, double x, double y)
            const FrameSlot slot = p_root.alloc_slot(8);
            const uint16_t  en   = p_root.new_vreg(VRegBank::Gpr64);
            const uint16_t  ex   = p_root.new_vreg(VRegBank::Fpr64);
            const uint16_t  ey   = p_root.new_vreg(VRegBank::Fpr64);

            const uint16_t r_rec    = p_root.new_vreg(VRegBank::Fpr64);
            const uint16_t a_rec[2] = {en, ex};
            p_root.emit_call_bundle(1, RetKind::F64, r_rec, a_rec);

            const uint16_t sp        = p_root.slot_addr(slot, 0);
            const uint16_t a_void[2] = {sp, en};
            p_root.emit_call_bundle(2, RetKind::Void, kInvalidVReg, a_void);
            const uint16_t r_st = p_root.ld_i64(sp, 0);

            std::array<uint16_t, 10> a_f10{};
            for (size_t k = 0; k < 10; ++k) {
                a_f10[k] = p_root.bin_f64(
                    MachOp::AddF64,
                    (k & 1u) ? r_rec : ey,
                    p_root.imm_f64(static_cast<double>(k) * 0.25)
                );
            }
            const uint16_t r_f10 = p_root.new_vreg(VRegBank::Fpr64);
            p_root.emit_call_bundle(3, RetKind::F64, r_f10, a_f10);

            const uint16_t fb = p_root.new_vreg(VRegBank::Gpr64);
            p_root.emit(MachInst{.op = MachOp::BitcastF64ToI64, .dst = fb, .lhs = r_f10});
            const uint16_t mix
                = p_root.bin_i64(MachOp::XorI64, fb, p_root.bin_i64(MachOp::AddI64, en, r_st));
            p_root.emit(MachInst{.op = MachOp::RetI64, .lhs = mix});

            const std::array<const MachProgram*, 4> bundle_progs
                = {&p_root, &p_recf, &p_void, &p_f10};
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

            const auto     n        = static_cast<int64_t>(tc % 7u);
            const double   x        = static_cast<double>(rng.signed_range(-40, 40)) * 0.25;
            const double   y        = static_cast<double>(rng.signed_range(-40, 40)) * 0.25;
            const uint64_t oargs[3] = {
                static_cast<uint64_t>(n), std::bit_cast<uint64_t>(x), std::bit_cast<uint64_t>(y)
            };
            const OracleResult orc = eval_mach_bundle_oracle(bundle_progs, 0u, oargs, opts);
            V16_CHECK(orc.ok);
            const uint64_t jit = static_cast<uint64_t>(
                code.entry_as<int64_t (*)(int64_t, double, double)>(0)(n, x, y)
            );
            assert_bits_eq(jit, orc.val0);
            ++total_progs;
            ++total_runs;
        }
    }

    // Category N: Narrow Scalar Memory Ops (`LoadS8`, `LoadS16`, `StoreI16`,
    // `LoadF32AsF64`, `StoreF64AsF32`) Dual-ISA Encodings, Execution & Differential Oracle
    {
        // N1: `LoadS8`, `LoadS16`, `StoreI16` (-128/-1/127, -32768/32767, neg/unaligned offsets)
        {
            dct8::lexical_scope scope;
            compile_arena       arena(scope);
            MachProgram         p(arena);
            p.num_params = 3;   // (uint8_t* mid, int64_t v_neg_unaligned, int64_t v_pos_aligned)
            const uint16_t v_mid = p.new_vreg(VRegBank::Gpr64);
            const uint16_t v_a16 = p.new_vreg(VRegBank::Gpr64);
            const uint16_t v_b16 = p.new_vreg(VRegBank::Gpr64);

            // Force high-GPR (`r8..r15`) StoreI16 to verify `0x66` precedes `REX` on x86_64.
            uint16_t hi_g[8]{};
            for (int k = 0; k < 8; ++k) {
                hi_g[k] = p.bin_i64(MachOp::MulI64, v_a16, p.imm_i64(k + 2));
            }
            p.emit(MachInst{.op = MachOp::StoreI16, .lhs = v_mid, .rhs = v_a16, .imm32 = -3});
            p.emit(MachInst{.op = MachOp::StoreI16, .lhs = v_mid, .rhs = v_b16, .imm32 = 6});
            p.emit(MachInst{.op = MachOp::StoreI16, .lhs = v_mid, .rhs = hi_g[6], .imm32 = 11});

            auto ld_s8 = [&](int32_t off) {
                const uint16_t r = p.new_vreg(VRegBank::Gpr64);
                p.emit(MachInst{.op = MachOp::LoadS8, .dst = r, .lhs = v_mid, .imm32 = off});
                return r;
            };
            auto ld_s16 = [&](int32_t off) {
                const uint16_t r = p.new_vreg(VRegBank::Gpr64);
                p.emit(MachInst{.op = MachOp::LoadS16, .dst = r, .lhs = v_mid, .imm32 = off});
                return r;
            };

            const uint16_t b_m128 = ld_s8(-16);
            const uint16_t b_m1   = ld_s8(-15);
            const uint16_t b_p127 = ld_s8(1);
            const uint16_t b_far  = ld_s8(300);
            const uint16_t h_m3   = ld_s16(-3);
            const uint16_t h_p3   = ld_s16(3);
            const uint16_t h_p6   = ld_s16(6);
            const uint16_t h_p11  = ld_s16(11);

            uint16_t acc = p.bin_i64(MachOp::AddI64, b_m128, p.sh_imm(ShiftKind::ShrU, b_m128, 48));
            acc = p.bin_i64(MachOp::AddI64, acc, p.bin_i64(MachOp::MulI64, b_m1, p.imm_i64(17)));
            acc = p.bin_i64(MachOp::AddI64, acc, b_p127);
            acc = p.bin_i64(MachOp::AddI64, acc, b_far);
            acc = p.bin_i64(MachOp::AddI64, acc, p.bin_i64(MachOp::XorI64, h_m3, h_p3));
            acc = p.bin_i64(MachOp::AddI64, acc, p.sh_imm(ShiftKind::ShrU, h_m3, 48));
            acc = p.bin_i64(MachOp::AddI64, acc, p.bin_i64(MachOp::SubI64, h_p6, h_p11));
            for (int k = 0; k < 8; ++k) acc = p.bin_i64(MachOp::AddI64, acc, hi_g[k]);
            for (int k = 0; k < 6; ++k) acc = p.bin_i64(MachOp::XorI64, acc, hi_g[k]);
            p.emit(MachInst{.op = MachOp::RetI64, .lhs = acc});

            auto arm_word = [](const std::string& hx) noexcept -> uint32_t {
                uint32_t w = 0;
                for (size_t k = 0; k < 4 && k * 2 + 1 < hx.size(); ++k) {
                    const std::string sub = hx.substr(k * 2, 2);
                    const auto b = static_cast<uint32_t>(std::strtoul(sub.c_str(), nullptr, 16));
                    w |= (b << (k * 8u));
                }
                return w;
            };
            {
                InspectArtifact ins_a;
                check_no_nops(compile_mach_program(p, TargetArch::ARM64, &ins_a), ins_a);
                bool sc_sb = false, un_sb = false, sc_sh = false, un_sh = false;
                bool sc_st = false, un_st = false;
                for (const auto& d : ins_a.disasm) {
                    const uint32_t w = arm_word(d.hex_bytes);
                    if ((w & 0xFFC00000u) == 0x39800000u) sc_sb = true;
                    if ((w & 0xFFE00000u) == 0x38800000u) un_sb = true;
                    if ((w & 0xFFC00000u) == 0x79800000u) sc_sh = true;
                    if ((w & 0xFFE00000u) == 0x78800000u) un_sh = true;
                    if ((w & 0xFFC00000u) == 0x79000000u) sc_st = true;
                    if ((w & 0xFFE00000u) == 0x78000000u) un_st = true;
                }
                V16_CHECK(sc_sb && un_sb && sc_sh && un_sh && sc_st && un_st);
            }
            {
                InspectArtifact ins_x;
                check_no_nops(compile_mach_program(p, TargetArch::X86_64, &ins_x), ins_x);
                int cnt_s8 = 0, cnt_s16 = 0, cnt_st16 = 0, cnt_st16_rex = 0;
                for (const auto& d : ins_x.disasm) {
                    if (d.mnemonic == "movsx s8" && d.hex_bytes.find("0fbe") != std::string::npos) {
                        ++cnt_s8;
                    }
                    if (d.mnemonic == "movsx s16"
                        && d.hex_bytes.find("0fbf") != std::string::npos) {
                        ++cnt_s16;
                    }
                    if (d.mnemonic == "mov [m],r16") {
                        V16_CHECK(d.hex_bytes.starts_with("66"));
                        ++cnt_st16;
                        if (d.hex_bytes.size() >= 6 && d.hex_bytes[2] == '4') ++cnt_st16_rex;
                    }
                }
                V16_CHECK(cnt_s8 == 4 && cnt_s16 == 4 && cnt_st16 == 3 && cnt_st16_rex >= 1);
            }

            ExecutableCode code = mat1(compile_mach_program(p, host_arch(), nullptr), "orc_n1");
            V16_CHECK(code.valid());
            using N1Fn              = int64_t (*)(uint8_t*, int64_t, int64_t);
            const int64_t a_vals[3] = {int64_t{-32768} | (int64_t{0x5A5A} << 16), -1, 32767};
            const int64_t b_vals[3] = {32767, -32768, -1};
            for (size_t k = 0; k < 3; ++k) {
                uint8_t jbuf[512];
                uint8_t obuf[512];
                std::memset(jbuf, 0xA5, sizeof(jbuf));
                uint8_t* jmid     = jbuf + 128;
                jmid[-16]         = static_cast<uint8_t>(int8_t{-128});
                jmid[-15]         = static_cast<uint8_t>(int8_t{-1});
                jmid[1]           = static_cast<uint8_t>(int8_t{127});
                jmid[300]         = static_cast<uint8_t>(int8_t{-42});
                const int16_t pre = (k == 0) ? int16_t{32767} : int16_t{-32768};
                std::memcpy(jmid + 3, &pre, sizeof(pre));
                std::memcpy(obuf, jbuf, sizeof(jbuf));

                const uint64_t oargs[3]
                    = {reinterpret_cast<uintptr_t>(obuf + 128),
                       static_cast<uint64_t>(a_vals[k]),
                       static_cast<uint64_t>(b_vals[k])};
                const OracleResult orc = eval_mach_program_oracle(p, oargs, opts);
                V16_CHECK(orc.ok);
                const uint64_t jit
                    = static_cast<uint64_t>(code.entry_as<N1Fn>()(jmid, a_vals[k], b_vals[k]));
                assert_bits_eq(jit, orc.val0);
                V16_CHECK(std::memcmp(jbuf, obuf, sizeof(jbuf)) == 0);
                V16_CHECK(jmid[-4] == 0xA5u && jmid[-1] == 0xA5u);
                ++total_runs;
            }
            ++total_progs;
        }

        // N2: `LoadF32AsF64` & `StoreF64AsF32` (f32 rounding, 3.5e38->inf, -0.0, NaN,
        // non-destructive Fpr64 `rhs`, SSE vs VEX-128 x86_64 & ARM64 encodings)
        {
            dct8::lexical_scope scope;
            compile_arena       arena(scope);
            MachProgram         pf(arena);
            pf.ret_kind          = RetKind::F64;
            pf.num_params        = 2;   // (uint8_t* mid, double v_src)
            const uint16_t v_mid = pf.new_vreg(VRegBank::Gpr64);
            const uint16_t v_src = pf.new_vreg(VRegBank::Fpr64);

            pf.emit(MachInst{.op = MachOp::StoreF64AsF32, .lhs = v_mid, .rhs = v_src, .imm32 = -5});
            pf.emit(MachInst{.op = MachOp::StoreF64AsF32, .lhs = v_mid, .rhs = v_src, .imm32 = 8});
            const uint16_t rl_neg = pf.new_vreg(VRegBank::Fpr64);
            pf.emit(MachInst{.op = MachOp::LoadF32AsF64, .dst = rl_neg, .lhs = v_mid, .imm32 = -5});
            const uint16_t rl_pre = pf.new_vreg(VRegBank::Fpr64);
            pf.emit(MachInst{.op = MachOp::LoadF32AsF64, .dst = rl_pre, .lhs = v_mid, .imm32 = 3});
            const uint16_t rl_pos = pf.new_vreg(VRegBank::Fpr64);
            pf.emit(MachInst{.op = MachOp::LoadF32AsF64, .dst = rl_pos, .lhs = v_mid, .imm32 = 8});

            pf.st_f64(v_mid, 16, v_src);
            pf.st_f64(v_mid, 24, rl_neg);
            pf.st_f64(v_mid, 32, rl_pre);
            pf.st_f64(v_mid, 40, rl_pos);
            pf.emit(MachInst{.op = MachOp::RetF64, .lhs = v_src});

            {
                InspectArtifact ins_a;
                check_no_nops(compile_mach_program(pf, TargetArch::ARM64, &ins_a), ins_a);
                bool sc_lds = false, un_lds = false, cvt_ds = false;
                bool cvt_sd16 = false, sc_sts = false, un_sts = false;
                for (const auto& d : ins_a.disasm) {
                    if (d.mnemonic == "ldr s" && d.hex_bytes.ends_with("bd")) sc_lds = true;
                    if (d.mnemonic == "ldr s" && d.hex_bytes.ends_with("bc")) un_lds = true;
                    if (d.mnemonic == "fcvt d, s") cvt_ds = true;
                    if (d.mnemonic == "fcvt s16, d") {
                        const std::string b0 = d.hex_bytes.substr(0, 2);
                        if ((std::strtoul(b0.c_str(), nullptr, 16) & 0x1Fu) == 16u) cvt_sd16 = true;
                    }
                    if (d.mnemonic == "str s" && d.hex_bytes.ends_with("bd")) sc_sts = true;
                    if (d.mnemonic == "str s" && d.hex_bytes.ends_with("bc")) un_sts = true;
                }
                V16_CHECK(sc_lds && un_lds && cvt_ds && cvt_sd16 && sc_sts && un_sts);
            }
            {
                InspectArtifact ins_sse;
                InspectArtifact ins_vex;
                check_no_nops(
                    compile_mach_program(
                        pf,
                        TargetArch::X86_64,
                        CompileOptions{.simd_mode = SimdMode::Sse2_128},
                        &ins_sse
                    ),
                    ins_sse
                );
                check_no_nops(
                    compile_mach_program(
                        pf,
                        TargetArch::X86_64,
                        CompileOptions{.simd_mode = SimdMode::Avx2_256},
                        &ins_vex
                    ),
                    ins_vex
                );
                int sse_ld = 0, sse_cvt = 0, sse_st = 0;
                for (const auto& d : ins_sse.disasm) {
                    V16_CHECK(!d.hex_bytes.starts_with("c4") && !d.hex_bytes.starts_with("c5"));
                    if (d.mnemonic == "cvtss2sd xmm,[m]" && d.hex_bytes.starts_with("f3")) ++sse_ld;
                    if (d.mnemonic == "cvtsd2ss" && d.hex_bytes.starts_with("f2")) ++sse_cvt;
                    if (d.mnemonic == "movss [m],xmm" && d.hex_bytes.starts_with("f3")) ++sse_st;
                }
                V16_CHECK(sse_ld == 3 && sse_cvt == 2 && sse_st == 2);

                int vex_ld = 0, vex_cvt = 0, vex_st = 0;
                for (const auto& d : ins_vex.disasm) {
                    const bool is_vex
                        = d.hex_bytes.starts_with("c4") || d.hex_bytes.starts_with("c5");
                    if (d.mnemonic == "vcvtss2sd xmm,[m]" && is_vex) ++vex_ld;
                    if (d.mnemonic == "vcvtsd2ss" && is_vex) ++vex_cvt;
                    if (d.mnemonic == "vmovss [m],xmm" && is_vex) ++vex_st;
                }
                V16_CHECK(vex_ld == 3 && vex_cvt == 2 && vex_st == 2);
            }

            ExecutableCode code = mat1(compile_mach_program(pf, host_arch(), nullptr), "orc_n2");
            V16_CHECK(code.valid());
            using N2Fn            = double (*)(uint8_t*, double);
            const double cases[8] = {
                1.0 + 0x1p-40,
                1.0 + 0x1p-24,
                (1.0 + 0x1p-23) + 0x1p-24,
                3.5e38,
                -3.5e38,
                -0.0,
                +0.0,
                std::numeric_limits<double>::quiet_NaN(),
            };
            const float pre_f32[4]
                = {-0.0f,
                   -12.375f,
                   std::numeric_limits<float>::infinity(),
                   std::numeric_limits<float>::quiet_NaN()};
            for (size_t k = 0; k < 8; ++k) {
                uint8_t jbuf[128];
                uint8_t obuf[128];
                std::memset(jbuf, 0x5C, sizeof(jbuf));
                uint8_t* jmid = jbuf + 32;
                std::memcpy(jmid + 3, &pre_f32[k & 3u], sizeof(float));
                std::memcpy(obuf, jbuf, sizeof(jbuf));

                const double       src_v    = cases[k];
                const uint64_t     src_bits = std::bit_cast<uint64_t>(src_v);
                const uint64_t     oargs[2] = {reinterpret_cast<uintptr_t>(obuf + 32), src_bits};
                const OracleResult orc      = eval_mach_program_oracle(pf, oargs, opts);
                V16_CHECK(orc.ok && orc.ret_kind == RetKind::F64);
                const double   jit_d   = code.entry_as<N2Fn>()(jmid, src_v);
                const uint64_t jit_ret = std::bit_cast<uint64_t>(jit_d);
                assert_bits_eq(jit_ret, src_bits);
                assert_bits_eq(jit_ret, orc.val0);
                V16_CHECK(std::memcmp(jbuf, obuf, sizeof(jbuf)) == 0);
                float    st_f = 0.0f;
                uint64_t rl_b = 0;
                std::memcpy(&st_f, jmid + 8, sizeof(st_f));
                std::memcpy(&rl_b, jmid + 24, sizeof(rl_b));
                if (k == 1) V16_CHECK(st_f == 1.0f);
                if (k == 2) V16_CHECK(st_f == (1.0f + 0x1p-22f));
                if (k == 3) V16_CHECK(std::isinf(st_f) && st_f > 0.0f);
                if (k == 5) {
                    V16_CHECK(std::bit_cast<uint32_t>(st_f) == 0x80000000u);
                    V16_CHECK(rl_b == 0x8000000000000000ULL);
                }
                if (k == 7) V16_CHECK(std::isnan(st_f));
                ++total_runs;
            }
            ++total_progs;
        }

        // N3: Spilled GPR (>20) + FPR (>28) pressure across all 5 narrow scalar ops
        {
            dct8::lexical_scope scope;
            compile_arena       arena(scope);
            MachProgram         ps(arena);
            ps.num_params        = 3;   // (uint8_t* mid, int64_t s_i, double s_f)
            const uint16_t p_mid = ps.new_vreg(VRegBank::Gpr64);
            const uint16_t p_si  = ps.new_vreg(VRegBank::Gpr64);
            const uint16_t p_sf  = ps.new_vreg(VRegBank::Fpr64);

            uint16_t gs[22]{};
            uint16_t fs[28]{};
            for (int k = 0; k < 22; ++k) gs[k] = ps.add_imm(p_si, k * 17 - 100);
            for (int k = 0; k < 28; ++k) {
                fs[k] = ps.bin_f64(MachOp::AddF64, p_sf, ps.imm_f64(static_cast<double>(k) * 0.5));
            }
            ps.emit(MachInst{.op = MachOp::StoreI16, .lhs = p_mid, .rhs = gs[21], .imm32 = -2});
            ps.emit(MachInst{.op = MachOp::StoreF64AsF32, .lhs = p_mid, .rhs = fs[27], .imm32 = 4});
            const uint16_t r_s8 = ps.new_vreg(VRegBank::Gpr64);
            ps.emit(MachInst{.op = MachOp::LoadS8, .dst = r_s8, .lhs = p_mid, .imm32 = -1});
            const uint16_t r_s16 = ps.new_vreg(VRegBank::Gpr64);
            ps.emit(MachInst{.op = MachOp::LoadS16, .dst = r_s16, .lhs = p_mid, .imm32 = -2});
            const uint16_t r_f32 = ps.new_vreg(VRegBank::Fpr64);
            ps.emit(MachInst{.op = MachOp::LoadF32AsF64, .dst = r_f32, .lhs = p_mid, .imm32 = 4});

            uint16_t gsum = ps.bin_i64(MachOp::AddI64, r_s8, r_s16);
            for (int k = 0; k < 22; ++k) gsum = ps.bin_i64(MachOp::XorI64, gsum, gs[k]);
            uint16_t fsum = r_f32;
            for (int k = 0; k < 28; ++k) fsum = ps.bin_f64(MachOp::AddF64, fsum, fs[k]);
            const uint16_t fb = ps.new_vreg(VRegBank::Gpr64);
            ps.emit(MachInst{.op = MachOp::BitcastF64ToI64, .dst = fb, .lhs = fsum});
            ps.emit(MachInst{.op = MachOp::RetI64, .lhs = ps.bin_i64(MachOp::XorI64, gsum, fb)});

            bool g_sp = false, f_sp = false;
            verify_dual_isa_zero_nop(ps, &g_sp, &f_sp);
            V16_CHECK(g_sp && f_sp);

            uint8_t        jbuf[64]{}, obuf[64]{};
            ExecutableCode code = mat1(compile_mach_program(ps, host_arch(), nullptr), "orc_n3");
            V16_CHECK(code.valid());
            const double   init_f = 1.0 + 0x1p-40;
            const uint64_t oargs[3]
                = {reinterpret_cast<uintptr_t>(obuf + 16),
                   static_cast<uint64_t>(-12345),
                   std::bit_cast<uint64_t>(init_f)};
            const OracleResult orc = eval_mach_program_oracle(ps, oargs, opts);
            V16_CHECK(orc.ok);
            using N3Fn = int64_t (*)(uint8_t*, int64_t, double);
            const uint64_t jit
                = static_cast<uint64_t>(code.entry_as<N3Fn>()(jbuf + 16, -12345, init_f));
            assert_bits_eq(jit, orc.val0);
            V16_CHECK(std::memcmp(jbuf, obuf, sizeof(jbuf)) == 0);
            ++total_runs;
            ++total_progs;
        }

        // orc_n4: MachOp::DeoptSpill under GPR/FPR spill pressure, remat consts, f32 narrow,
        // FrameSlot addr, and sparse unbound zeroed slots vs reference oracle!
        {
            struct DeoptSnap {
                uint32_t     calls      = 0;
                uint32_t     cp         = 0;
                uint32_t     fault      = 0;
                uint32_t     len        = 0;
                int64_t      frame_word = 0;
                v16_val_slot slots[12]{};
            };
            auto snap_cb
                = +[](
                       uint32_t cp, uint32_t fk, const v16_val_slot* sl, uint32_t n, void* raw
                   ) -> int32_t {
                auto* dst = static_cast<DeoptSnap*>(raw);
                ++dst->calls;
                dst->cp                     = cp;
                dst->fault                  = fk;
                dst->len                    = n;
                volatile double fpr_clobber = static_cast<double>(cp + 3u) * 1.61803398875;
                (void)fpr_clobber;
                std::memset(dst->slots, 0xA5, sizeof(dst->slots));
                if (sl != nullptr && n <= 12u) {
                    std::memcpy(dst->slots, sl, static_cast<size_t>(n) * sizeof(v16_val_slot));
                    if (n > 11u && sl[11].u64 >= 4096ULL) {
                        const auto* wp
                            = reinterpret_cast<const void*>(static_cast<uintptr_t>(sl[11].u64));
                        std::memcpy(&dst->frame_word, wp, sizeof(int64_t));
                    }
                }
                return 0;
            };
            DeoptSnap           snap{};
            dct8::lexical_scope scope;
            compile_arena       arena(scope);
            MachProgram         pd(arena);
            pd.num_params          = 2;
            const uint16_t  p_xi   = pd.new_vreg(VRegBank::Gpr64);
            const uint16_t  p_xf   = pd.new_vreg(VRegBank::Fpr64);
            const FrameSlot fslot  = pd.alloc_slot(16, 8);
            const uint16_t  s_addr = pd.slot_addr(fslot, 1u);
            pd.st_i64(s_addr, 0, p_xi);

            uint16_t gv[20]{};
            uint16_t fv[24]{};
            for (int k = 0; k < 20; ++k) gv[k] = pd.add_imm(p_xi, k * 13 + 5);
            for (int k = 0; k < 24; ++k) {
                const uint16_t cf = pd.imm_f64(static_cast<double>(k) * 0.25);
                fv[k]             = pd.bin_f64(MachOp::AddF64, p_xf, cf);
            }
            const uint16_t rem_i    = pd.imm_i64(1234);
            const uint16_t rem_c    = pd.imm_i64(0x123456789ABCDEF0LL);
            const uint16_t cold_lbl = pd.new_label();
            pd.br_cmp_imm(CondCode::Lt, p_xi, 0, cold_lbl);

            uint16_t gacc = rem_i;
            for (int k = 0; k < 20; ++k) gacc = pd.bin_i64(MachOp::AddI64, gacc, gv[k]);
            uint16_t facc = fv[0];
            for (int k = 1; k < 24; ++k) facc = pd.bin_f64(MachOp::AddF64, facc, fv[k]);
            const uint16_t fbits = pd.new_vreg(VRegBank::Gpr64);
            pd.emit(MachInst{.op = MachOp::BitcastF64ToI64, .dst = fbits, .lhs = facc});
            const uint16_t xret = pd.bin_i64(MachOp::XorI64, gacc, fbits);
            pd.emit(MachInst{.op = MachOp::RetI64, .lhs = xret});

            pd.mark_cold(cold_lbl);
            const auto            rep_i64  = static_cast<uint8_t>(v16::prim::val_rep::i64);
            const auto            rep_f64  = static_cast<uint8_t>(v16::prim::val_rep::f64);
            const auto            rep_f32  = static_cast<uint8_t>(v16::prim::val_rep::f32);
            const deopt_slot_spec specs[7] = {
                {.vreg = gv[0], .slot_idx = 0u, .rep_tag = rep_i64},
                {.vreg = gv[19], .slot_idx = 2u, .rep_tag = rep_i64},
                {.vreg = fv[0], .slot_idx = 4u, .rep_tag = rep_f64},
                {.vreg = fv[23], .slot_idx = 5u, .rep_tag = rep_f32},
                {.vreg = rem_i, .slot_idx = 7u, .rep_tag = rep_i64},
                {.vreg = rem_c, .slot_idx = 9u, .rep_tag = rep_i64},
                {.vreg = s_addr, .slot_idx = 11u, .rep_tag = rep_i64},
            };
            pd.deopt_spill_fn_addr  = reinterpret_cast<uintptr_t>(snap_cb);
            pd.deopt_spill_ctx_addr = reinterpret_cast<uintptr_t>(&snap);
            const uint32_t pidx     = pd.add_deopt_plan(7u, 1u, 12u, specs);
            V16_CHECK(pidx != UINT32_MAX && pd.finalize_deopt_meta());
            pd.emit_deopt_spill(pidx);
            const uint16_t post_fb = pd.new_vreg(VRegBank::Gpr64);
            pd.emit(MachInst{.op = MachOp::BitcastF64ToI64, .dst = post_fb, .lhs = fv[0]});
            pd.emit(
                MachInst{.op = MachOp::RetI64, .lhs = pd.bin_i64(MachOp::XorI64, gv[0], post_fb)}
            );

            bool g_sp = false, f_sp = false;
            verify_dual_isa_zero_nop(pd, &g_sp, &f_sp);
            V16_CHECK(g_sp && f_sp);

            ExecutableCode code = mat1(compile_mach_program(pd, host_arch(), nullptr), "orc_n4");
            V16_CHECK(code.valid());
            using N4Fn                      = int64_t (*)(int64_t, double);
            const uint64_t     oargs_hot[2] = {10ULL, std::bit_cast<uint64_t>(1.5)};
            const OracleResult orc_hot      = eval_mach_program_oracle(pd, oargs_hot, opts);
            V16_CHECK(orc_hot.ok && snap.calls == 0u);
            assert_bits_eq(static_cast<uint64_t>(code.entry_as<N4Fn>()(10, 1.5)), orc_hot.val0);
            V16_CHECK(snap.calls == 0u);

            const uint64_t oargs_cold[2]
                = {static_cast<uint64_t>(-7LL), std::bit_cast<uint64_t>(2.25)};
            const OracleResult orc_cold = eval_mach_program_oracle(pd, oargs_cold, opts);
            V16_CHECK(orc_cold.ok && snap.calls == 1u && snap.cp == 7u && snap.len == 12u);
            const DeoptSnap orc_snap = snap;
            snap                     = DeoptSnap{};
            const uint64_t jit_cold  = static_cast<uint64_t>(code.entry_as<N4Fn>()(-7, 2.25));
            assert_bits_eq(jit_cold, orc_cold.val0);
            V16_CHECK(snap.calls == 1u && snap.cp == 7u && snap.fault == 1u && snap.len == 12u);
            V16_CHECK(std::memcmp(snap.slots, orc_snap.slots, 11u * sizeof(v16_val_slot)) == 0);
            const v16_val_slot zero_slot{};
            for (uint32_t u : {1u, 3u, 6u, 8u, 10u}) {
                V16_CHECK(std::memcmp(&snap.slots[u], &zero_slot, sizeof(v16_val_slot)) == 0);
            }
            V16_CHECK(snap.slots[11].u64 != 0ULL && snap.frame_word == -7LL);
            total_runs += 2u;
            ++total_progs;
        }
    }

    // Verify live host-resume storage and caller output pointers during frame spill.
    {
        struct Output {
            uint64_t value = 0;
        };
        struct SpillContext {
            uint64_t observed = 0;
        };
        auto spill = +[](const deopt_spill_frame* frame, void* raw) -> uint32_t {
            auto* ctx = static_cast<SpillContext*>(raw);
            std::memcpy(&ctx->observed, frame->host_res_base, sizeof(ctx->observed));
            static_cast<Output*>(frame->call_out)->value = ctx->observed + 1u;
            return 0;
        };
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        MachProgram         p(arena);
        p.num_params              = 1;
        const uint16_t  out_arg   = p.new_vreg(VRegBank::Gpr64);
        const FrameSlot host_res  = p.alloc_slot(64);
        const FrameSlot out_home  = p.alloc_slot(8);
        const uint16_t  host_addr = p.slot_addr(host_res);
        const uint16_t  value     = p.imm_i64(0x123456789abcdef0LL);
        p.st_i64(host_addr, 0, value);
        const uint16_t out_addr = p.slot_addr(out_home);
        p.st_i64(out_addr, 0, out_arg);
        p.deopt_host_res_slot_off = host_res.offset;
        p.deopt_out_ptr_slot_off  = out_home.offset;
        p.deopt_frame_flags
            = DEOPT_FRAME_SPILL_V2 | DEOPT_FRAME_HAS_HOST_RES | DEOPT_FRAME_HAS_OUT_PTR;
        SpillContext context{};
        p.deopt_spill_fn_addr  = reinterpret_cast<uintptr_t>(spill);
        p.deopt_spill_ctx_addr = reinterpret_cast<uintptr_t>(&context);
        const uint32_t plan    = p.add_deopt_plan(4u, 2u, 0u, {});
        V16_CHECK(plan != UINT32_MAX && p.finalize_deopt_meta());
        p.emit_deopt_spill(plan);
        p.emit(MachInst{.op = MachOp::RetI64, .lhs = value});
        verify_dual_isa_zero_nop(p);
        ExecutableCode code = mat1(compile_mach_program(p, host_arch(), nullptr), "live_spill");
        V16_CHECK(code.valid());
        Output             oracle_out{};
        const uint64_t     args[] = {reinterpret_cast<uintptr_t>(&oracle_out)};
        const OracleResult oracle = eval_mach_program_oracle(p, args, opts);
        V16_CHECK(oracle.ok && context.observed == 0x123456789abcdef0ULL);
        V16_CHECK(oracle_out.value == context.observed + 1u);
        context = SpillContext{};
        Output jit_out{};
        using SpillFn        = int64_t (*)(Output*);
        const int64_t result = code.entry_as<SpillFn>()(&jit_out);
        V16_CHECK(result == static_cast<int64_t>(0x123456789abcdef0ULL));
        V16_CHECK(context.observed == 0x123456789abcdef0ULL);
        V16_CHECK(jit_out.value == context.observed + 1u);
        ++total_runs;
        ++total_progs;
    }

    // Exercise MemBarrier (acquire, release, and seq_cst) across Dual-ISA + Oracle.
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        MachProgram         mb_p(arena);
        mb_p.num_params      = 1;
        const uint16_t ptr_v = mb_p.new_vreg(VRegBank::Gpr64);
        const uint16_t val_v = mb_p.ld_i64(ptr_v, 0);
        mb_p.emit(MachInst{.op = MachOp::MemBarrier, .aux = 1u});
        const uint16_t out_v = mb_p.add_imm(val_v, 5);
        mb_p.emit(MachInst{.op = MachOp::MemBarrier, .aux = 2u});
        mb_p.st_i64(ptr_v, 0, out_v);
        mb_p.emit(MachInst{.op = MachOp::MemBarrier, .aux = 3u});
        mb_p.emit(MachInst{.op = MachOp::RetI64, .lhs = out_v});
        verify_dual_isa_zero_nop(mb_p);

        ExecutableCode mb_code = mat1(compile_mach_program(mb_p, host_arch(), nullptr), "orc_mb");
        V16_CHECK(mb_code.valid());
        int64_t            cell_orc = 37, cell_jit = 37;
        const uint64_t     oa[1]  = {static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&cell_orc))};
        const OracleResult orc_mb = eval_mach_program_oracle(mb_p, oa, opts);
        V16_CHECK(orc_mb.ok && cell_orc == 42);
        using MbFn = int64_t (*)(int64_t*);
        assert_bits_eq(static_cast<uint64_t>(mb_code.entry_as<MbFn>()(&cell_jit)), orc_mb.val0);
        V16_CHECK(cell_jit == 42);
        ++total_runs;
        ++total_progs;
    }

    // Verify 100% opcode coverage across ALL 66 MachOps in `mach_ops.def`!
    size_t covered_ops = 0;
    for (size_t i = 0; i < K_MACH_OP_COUNT; ++i) {
        if (op_hits[i] == 0u) {
            std::fprintf(
                stderr,
                "MISSING ORACLE COVERAGE FOR MachOp: %.*s\n",
                static_cast<int>(K_MACH_OP_TABLE[i].name.size()),
                K_MACH_OP_TABLE[i].name.data()
            );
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
        K_MACH_OP_COUNT
    );
}

void test_structural_encodings_regalloc_and_subpages() {
    // 1. Structural VEX-128 scalar FP encoding check under `SimdMode::Avx2_256`
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);

        MachProgram sc_p(arena);
        sc_p.ret_kind       = RetKind::F64;
        sc_p.num_params     = 1;
        const uint16_t sc_c = sc_p.new_vreg(VRegBank::Gpr64);
        const uint16_t f1   = sc_p.imm_f64(1.25);
        const uint16_t f2   = sc_p.imm_f64(2.5);
        const uint16_t fsel = sc_p.new_vreg(VRegBank::Fpr64);
        sc_p.emit(
            MachInst{.op = MachOp::SelectF64, .dst = fsel, .lhs = f1, .rhs = f2, .fn_vreg = sc_c}
        );
        sc_p.emit(MachInst{.op = MachOp::RetF64, .lhs = fsel});
        InspectArtifact        ins_sc;
        const CompiledArtifact art_sc = compile_mach_program(
            sc_p, TargetArch::X86_64, CompileOptions{.simd_mode = SimdMode::Avx2_256}, &ins_sc
        );
        check_no_nops(art_sc, ins_sc);
        bool saw_vex_const = false;
        bool saw_dyn_jnz   = false;
        bool saw_sc_vzu    = false;
        for (size_t i = 0; i < ins_sc.disasm.size(); ++i) {
            const auto& d = ins_sc.disasm[i];
            if (d.mnemonic == "vmovsd [rip]" && d.hex_bytes.size() == 16
                && d.hex_bytes.starts_with("c5")) {
                saw_vex_const = true;
            }
            if (d.mnemonic == "jnz +skip" && i + 1 < ins_sc.disasm.size()) {
                const auto& nxt  = ins_sc.disasm[i + 1];
                const auto  rel8 = static_cast<unsigned>(
                    std::strtoul(d.hex_bytes.substr(2, 2).c_str(), nullptr, 16)
                );
                if (nxt.mnemonic == "vmovapd" && rel8 == nxt.hex_bytes.size() / 2u) {
                    saw_dyn_jnz = true;
                }
            }
            if (d.mnemonic == "vzeroupper") saw_sc_vzu = true;
        }
        V16_CHECK(saw_vex_const && saw_dyn_jnz && !saw_sc_vzu);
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
                    const int64_t v = (src.kind == MoveLoc::Kind::Reg) ?
                                          after_reg[src.reg] :
                                          after_mem[static_cast<size_t>(src.offset)];
                    if (dst.kind == MoveLoc::Kind::Reg) {
                        after_reg[dst.reg] = v;
                    } else {
                        after_mem[static_cast<size_t>(dst.offset)] = v;
                    }
                }
            );
            for (const auto& m : init_moves) {
                const int64_t exp = (m.src.kind == MoveLoc::Kind::Reg) ?
                                        before_reg[m.src.reg] :
                                        before_mem[static_cast<size_t>(m.src.offset)];
                const int64_t got = (m.dst.kind == MoveLoc::Kind::Reg) ?
                                        after_reg[m.dst.reg] :
                                        after_mem[static_cast<size_t>(m.dst.offset)];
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
        verify_pmoves(
            {{R(0), R(1)},
             {R(1), R(0)},
             {R(2), R(3)},
             {R(3), R(4)},
             {R(4), R(2)},
             {M(0), R(0)},
             {R(5), M(1)}},
            15
        );
    }

    // 3. TPDE `ra_remat` + MIR loop-depth weights + Maglev BB-liveness across loop back-edges
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        MachProgram         p(arena);
        p.num_params      = 2;
        const uint16_t vn = p.new_vreg(VRegBank::Gpr64);
        const uint16_t vs = p.new_vreg(VRegBank::Gpr64);

        uint16_t consts[16]{};
        for (int k = 0; k < 16; ++k) consts[k] = p.imm_i64(1000 + k * 13);
        uint16_t comp[14]{};
        for (int k = 0; k < 14; ++k) comp[k] = p.bin_i64(MachOp::AddI64, vs, p.imm_i64(k + 1));

        const uint16_t v_i    = p.imm_i64(0);
        const uint16_t v_acc  = p.imm_i64(0);
        const uint16_t l_top  = p.new_label();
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
            InspectArtifact        ins;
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
        const auto     orc      = test_oracle::eval_mach_program_oracle(p, oargs);
        V16_CHECK(orc.ok);
        V16_CHECK(
            static_cast<uint64_t>(code.entry_as<int64_t (*)(int64_t, int64_t)>()(50, 17))
            == orc.val0
        );
    }

    // 4. Formal-Verification Fixes (ARM64 >1 MiB cond branch, callee R_TLS save/restore, -0.0)
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);

        {
            dct8::lexical_scope big_scope;
            compile_arena       big_arena(big_scope, 64ULL << 20);
            MachProgram         bp(big_arena);
            bp.num_params        = 1;
            const uint16_t p0    = bp.new_vreg(VRegBank::Gpr64);
            const uint16_t acc   = bp.imm_i64(1);
            const uint16_t l_far = bp.new_label();
            bp.emit(MachInst{.op = MachOp::BranchZero, .lhs = p0, .target_label = l_far});
            for (int k = 0; k < 270000; ++k) {
                bp.emit(MachInst{.op = MachOp::AddImmI64, .dst = acc, .lhs = acc, .imm32 = 1});
            }
            bp.mark(l_far);
            bp.emit(MachInst{.op = MachOp::RetI64, .lhs = acc});
            const CompiledArtifact art = compile_mach_program(bp, TargetArch::ARM64, nullptr);
            V16_CHECK(
                !art.ok() && art.error
                && std::string_view(art.error).find("BRANCH_DISP_OVERFLOW_ARM64_COND")
                       != std::string_view::npos
            );
        }

        // Bundle callee with `needs_tls = true` MUST save/restore `tls_gpr` (`x19`/`rbx`)!
        {
            MachProgram callee(arena);
            callee.num_params    = 1;
            const uint16_t cp    = callee.new_vreg(VRegBank::Gpr64);
            const uint16_t c_tls = callee.pin_tls_vreg();
            callee.emit(MachInst{.op = MachOp::MovImm64, .dst = c_tls, .imm64 = 0x1234});
            callee.emit(
                MachInst{.op = MachOp::RetI64, .lhs = callee.bin_i64(MachOp::AddI64, cp, c_tls)}
            );

            MachProgram caller(arena);
            caller.num_params = 1;
            const uint16_t p0 = caller.new_vreg(VRegBank::Gpr64);
            uint16_t       keep[12]{};
            for (int k = 0; k < 12; ++k) keep[k] = caller.add_imm(p0, (k + 1) * 11);
            const uint16_t r_call = caller.new_vreg(VRegBank::Gpr64);
            const uint16_t ca[1]  = {p0};
            caller.emit_call_bundle(1, RetKind::I64, r_call, ca);
            uint16_t sum = r_call;
            for (int k = 0; k < 12; ++k) sum = caller.bin_i64(MachOp::AddI64, sum, keep[k]);
            caller.emit(MachInst{.op = MachOp::RetI64, .lhs = sum});

            for (TargetArch arch : {TargetArch::ARM64, TargetArch::X86_64}) {
                InspectArtifact        ins;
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
            const CompiledArtifact a0       = compile_mach_program(caller, host_arch(), nullptr);
            const CompiledArtifact a1       = compile_mach_program(callee, host_arch(), nullptr);
            const CodeEntrySpec    specs[2] = {{&a0, "f10_caller"}, {&a1, "f10_callee"}};
            ExecutableCode         code     = materialize(specs);
            V16_CHECK(code.valid());
            int64_t exp = 7 + 0x1234;
            for (int k = 0; k < 12; ++k) exp += 7 + (k + 1) * 11;
            V16_CHECK(code.entry_as<int64_t (*)(int64_t)>(0)(7) == exp);
        }
    }

    // 5. 64 KiB Recyclable Code Sub-Pages test
    {
        dct8::lexical_scope    scope;
        compile_arena          arena(scope);
        MachProgram            p_hot   = build_loop_sum_program(arena);
        const CompiledArtifact art_hot = compile_mach_program(p_hot, host_arch(), nullptr);
        ExecutableCode         pinned  = mat1(art_hot, "pinned_hot");
        V16_CHECK(pinned.valid());
        const ExecutablePoolStats st_before = executable_pool_stats();
        V16_CHECK(st_before.subpage_bytes == K_CODE_SUBPAGE_BYTES);

        MachProgram p_dyn(arena);
        p_dyn.num_params   = 1;
        const uint16_t p0  = p_dyn.new_vreg(VRegBank::Gpr64);
        uint16_t       acc = p0;
        for (int k = 0; k < 400; ++k) acc = p_dyn.add_imm(acc, 1);
        p_dyn.emit(MachInst{.op = MachOp::RetI64, .lhs = acc});
        const CompiledArtifact art_dyn = compile_mach_program(p_dyn, host_arch(), nullptr);
        V16_CHECK(art_dyn.ok() && art_dyn.code_size() >= 1024u);

        uintptr_t min_pc         = std::numeric_limits<uintptr_t>::max();
        uintptr_t max_pc         = 0;
        bool      saw_addr_reuse = false;
        uintptr_t first_dyn_pc   = 0;
        for (int iter = 0; iter < 160; ++iter) {
            ExecutableCode dyn = mat1(art_dyn, "dyn_closure");
            V16_CHECK(dyn.valid());
            const auto pc = reinterpret_cast<uintptr_t>(dyn.entry_as<void*>(0));
            if (iter == 0)
                first_dyn_pc = pc;
            else if (pc == first_dyn_pc)
                saw_addr_reuse = true;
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

    // 6. TPDE-remat `SelectI64(0)` `ZF` preservation regression test
    {

        // `SelectI64` with TPDE-rematerialized `MovImm64(0)` preserves `ZF` on x86_64!
        {
            dct8::lexical_scope scope;
            compile_arena       arena(scope);
            MachProgram         p(arena);
            p.num_params          = 2;
            const uint16_t p_cond = p.new_vreg(VRegBank::Gpr64);
            const uint16_t p_val  = p.new_vreg(VRegBank::Gpr64);
            const uint16_t z0     = p.imm_i64(0);
            uint16_t       hot[18]{};
            for (int k = 0; k < 18; ++k) hot[k] = p.add_imm(p_val, k + 1);
            const uint16_t l_lp = p.new_label();
            const uint16_t l_dn = p.new_label();
            const uint16_t iv   = p.imm_i64(0);
            const uint16_t lim  = p.imm_i64(3);
            p.mark(l_lp);
            p.br_cmp(CondCode::Ge, iv, lim, l_dn);
            for (int k = 0; k < 18; ++k) {
                p.emit(
                    MachInst{
                        .op = MachOp::AddI64, .dst = hot[k], .lhs = hot[k], .rhs = hot[(k + 1) % 18]
                    }
                );
            }
            p.emit(MachInst{.op = MachOp::AddImmI64, .dst = iv, .lhs = iv, .imm32 = 1});
            p.jmp(l_lp);
            p.mark(l_dn);
            const uint16_t s1 = p.new_vreg(VRegBank::Gpr64);
            p.emit(
                MachInst{
                    .op = MachOp::SelectI64, .dst = s1, .lhs = z0, .rhs = p_val, .fn_vreg = p_cond
                }
            );
            const uint16_t s2 = p.new_vreg(VRegBank::Gpr64);
            p.emit(
                MachInst{
                    .op = MachOp::SelectI64, .dst = s2, .lhs = p_val, .rhs = z0, .fn_vreg = p_cond
                }
            );
            uint16_t acc
                = p.bin_i64(MachOp::AddI64, s1, p.bin_i64(MachOp::MulI64, s2, p.imm_i64(100)));
            for (int k = 0; k < 18; ++k) acc = p.bin_i64(MachOp::XorI64, acc, hot[k]);
            p.emit(MachInst{.op = MachOp::RetI64, .lhs = acc});

            InspectArtifact        ins_x64;
            const CompiledArtifact art_x64 = compile_mach_program(p, TargetArch::X86_64, &ins_x64);
            check_no_nops(art_x64, ins_x64);
            V16_CHECK(ins_x64.reg_alloc[z0].spilled && ins_x64.reg_alloc[z0].spill_offset < 0);
            int  cmov_checked = 0;
            bool in_select    = false;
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

            ExecutableCode code
                = mat1(compile_mach_program(p, host_arch(), nullptr), "sel_remat_zero");
            V16_CHECK(code.valid());
            for (int64_t cond : {int64_t{0}, int64_t{1}, int64_t{-7}}) {
                const uint64_t oargs[2] = {static_cast<uint64_t>(cond), 42ULL};
                const auto     orc      = test_oracle::eval_mach_program_oracle(p, oargs);
                V16_CHECK(orc.ok);
                V16_CHECK(
                    static_cast<uint64_t>(code.entry_as<int64_t (*)(int64_t, int64_t)>()(cond, 42))
                    == orc.val0
                );
            }
        }
    }

    std::printf("  [OK] Structural VEX-128, ParallelMoveResolver, TPDE remat, subpages passed!\n");
}

#if defined(__APPLE__) || defined(__linux__)
struct UnwindCapture {
    uintptr_t jit_lo{0};
    uintptr_t jit_hi{0};
    size_t    frames{0};
    bool      saw_jit_frame{false};
    bool      saw_above_jit{false};
};

_Unwind_Reason_Code unwind_visit_cb(struct _Unwind_Context* ctx, void* arg) noexcept {
    auto*           cap = static_cast<UnwindCapture*>(arg);
    const uintptr_t ip  = static_cast<uintptr_t>(_Unwind_GetIP(ctx));
    ++cap->frames;
    if (ip >= cap->jit_lo && ip < cap->jit_hi) {
        cap->saw_jit_frame = true;
    } else if (cap->saw_jit_frame && ip != 0u) {
        cap->saw_above_jit = true;
    }
    return (cap->frames >= 32u) ? _URC_END_OF_STACK : _URC_NO_REASON;
}

extern "C" int64_t unwind_probe_helper(int64_t cap_addr, int64_t bias) noexcept {
    auto* cap = reinterpret_cast<UnwindCapture*>(static_cast<uintptr_t>(cap_addr));
    (void)_Unwind_Backtrace(&unwind_visit_cb, cap);
    return bias + static_cast<int64_t>(cap->frames);
}
#endif

struct ReclaimCountCtx {
    std::atomic<uint32_t>* count{nullptr};
};

void on_test_unit_reclaim(void* raw) noexcept {
    auto* ctx = static_cast<ReclaimCountCtx*>(raw);
    if (ctx && ctx->count) ctx->count->fetch_add(1u, std::memory_order_relaxed);
}

void test_code_pool_sym_arena_and_unwind() {
    // 1. Canonical STL snake_case compile_arena, arena_vec, arena_hash_map, arena_hash_set
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        arena_vec<uint32_t> vec(arena);
        for (uint32_t i = 0; i < 64u; ++i) V16_CHECK(vec.push_back(i * 3u));
        V16_CHECK(vec.size() == 64u && vec[21] == 63u && vec.back() == 189u);
        const uint32_t extra[2] = {777u, 888u};
        V16_CHECK(vec.insert_at(2u, std::span<const uint32_t>(extra, 2u)));
        V16_CHECK(vec.size() == 66u && vec[2] == 777u && vec[3] == 888u && vec[4] == 6u);

        arena_hash_map<uint64_t, uint32_t> map(arena);
        for (uint32_t i = 0; i < 48u; ++i) V16_CHECK(map.insert(uint64_t{1000u + i}, i * 5u));
        V16_CHECK(map.size() == 48u && map.contains(1024u) && !map.contains(9999u));
        const uint32_t* found = map.find(1024u);
        V16_CHECK(found != nullptr && *found == 120u);

        arena_hash_set<std::string_view> set(arena);
        V16_CHECK(set.insert("prim::guard_type") && set.insert("prim::add_i64"));
        V16_CHECK(set.contains("prim::guard_type") && !set.contains("prim::missing"));
        V16_CHECK(!arena.oom());
    }

    // 2. Slab offset-0 256 B spill trampoline + sym_arena persistence across retirement
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        MachProgram         p(arena);
        p.num_params      = 1;
        const uint16_t v0 = p.new_vreg(VRegBank::Gpr64);
        p.emit(MachInst{.op = MachOp::RetI64, .lhs = p.add_imm(v0, 19)});
        const CompiledArtifact art = compile_mach_program(p, host_arch(), nullptr);
        V16_CHECK(art.ok());

        const v16::prim::pc_loc   pcl[1] = {{.code_offset = 0u, .prim_idx = 0u}};
        const v16::prim::prim_loc prl[1] = {{.bc_offset = 4u, .py_lineno = 12}};
        code_entry_spec           spec{};
        spec.artifact       = &art;
        spec.symbol_name    = "v16::test::tramp_and_sym";
        spec.filename       = "test_substrate.py";
        spec.pc_locs        = pcl;
        spec.prim_locs      = prl;
        spec.prologue_bytes = 8u;
        spec.epilogue_bytes = 8u;
        spec.epilogue_offset
            = static_cast<uint32_t>(art.code_size() >= 8u ? art.code_size() - 8u : 0u);

        std::atomic<uint32_t> reclaims{0};
        ReclaimCountCtx       rctx{&reclaims};
        compiled_unit* u = acquire_compiled_unit(std::span<const code_entry_spec>(&spec, 1u));
        V16_CHECK(u != nullptr && u->slab_idx != 0u && u->sym_record_id != 0u);
        u->reclaim_ctx = &rctx;
        u->on_reclaim  = &on_test_unit_reclaim;

        uint8_t* tramp_pc = slab_trampoline_pc(u);
        V16_CHECK(tramp_pc != nullptr);
        const auto entry_addr = reinterpret_cast<uintptr_t>(u->entry_ptrs[0]);
        const auto tramp_addr = reinterpret_cast<uintptr_t>(tramp_pc);
        V16_CHECK(entry_addr >= tramp_addr + SLAB_TRAMPOLINE_BYTES);
        V16_CHECK(entry_addr < tramp_addr + CODE_SLAB_BYTES);

        MachProgram tp(arena);
        tp.emit(MachInst{.op = MachOp::RetI64, .lhs = tp.imm_i64(4242)});
        const CompiledArtifact tart = compile_mach_program(tp, host_arch(), nullptr);
        V16_CHECK(tart.ok() && tart.raw_buffer.size() <= SLAB_TRAMPOLINE_BYTES);
        V16_CHECK(install_slab_trampoline(u->slab_idx, tart.raw_buffer));
        auto tramp_fn = reinterpret_cast<int64_t (*)()>(tramp_pc + tart.entry_offset);
        V16_CHECK(tramp_fn() == 4242);

        const uint32_t              sid = u->sym_record_id;
        std::vector<v16_sym_record> recs(sid + 4u);
        const size_t                n_live = v16_copy_sym_records(recs.data(), recs.size());
        V16_CHECK(n_live >= sid);
        const v16_sym_record live_rec = recs[sid - 1u];
        V16_CHECK(live_rec.start_pc == static_cast<uint64_t>(entry_addr));
        V16_CHECK(live_rec.load_mono_ns > 0u && live_rec.unload_mono_ns == 0u);
        V16_CHECK(std::string_view(live_rec.qualname) == "v16::test::tramp_and_sym");
        V16_CHECK(live_rec.pc_loc_count == 1u && live_rec.prim_loc_count == 1u);

        release_unit_pin(u);
        V16_CHECK(reclaims.load(std::memory_order_relaxed) == 1u);

        const size_t n_ret = v16_copy_sym_records(recs.data(), recs.size());
        V16_CHECK(n_ret >= sid);
        const v16_sym_record ret_rec = recs[sid - 1u];
        V16_CHECK(ret_rec.unload_mono_ns >= ret_rec.load_mono_ns);
        V16_CHECK(std::string_view(ret_rec.qualname) == "v16::test::tramp_and_sym");
        V16_CHECK(tramp_fn() == 4242);
    }
#if defined(__APPLE__) || defined(__linux__)
    // 3. Per-slab 64B .eh_frame DWARF FDE stack unwinding across native JIT frame
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        MachProgram         p(arena);
        p.num_params          = 2;
        const uint16_t p_cap  = p.new_vreg(VRegBank::Gpr64);
        const uint16_t p_bias = p.new_vreg(VRegBank::Gpr64);
        const uint16_t c_fn
            = p.add_const_u64(reinterpret_cast<uint64_t>(&unwind_probe_helper), "unwind_hlp");
        const uint16_t call_r = p.new_vreg(VRegBank::Gpr64);
        p.emit(
            MachInst{
                .op            = MachOp::CallConstPtrI64,
                .num_call_args = 2,
                .dst           = call_r,
                .const_idx     = c_fn,
                .call_arg_off  = p.push_call_args({p_cap, p_bias})
            }
        );
        p.emit(MachInst{.op = MachOp::RetI64, .lhs = call_r});

        const CompiledArtifact art = compile_mach_program(p, host_arch(), nullptr);
        V16_CHECK(art.ok());
        ExecutableCode code = mat1(art, "v16::test::unwind_bridge");
        V16_CHECK(code.valid());

        UnwindCapture cap{};
        cap.jit_lo          = reinterpret_cast<uintptr_t>(code.entry_as<void*>());
        cap.jit_hi          = cap.jit_lo + code.code_bytes();
        using UnwindEntryFn = int64_t (*)(int64_t, int64_t);
        const int64_t rv    = code.entry_as<UnwindEntryFn>()(
            static_cast<int64_t>(reinterpret_cast<uintptr_t>(&cap)), 100
        );
        V16_CHECK(rv > 102);
        V16_CHECK(cap.saw_jit_frame && cap.saw_above_jit);
    }
#endif

    // 4. Multithreaded try_pin_unit / release_unit_pin lock-free epoch safety + profile quarantine
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        MachProgram         p(arena);
        p.num_params      = 1;
        const uint16_t v0 = p.new_vreg(VRegBank::Gpr64);
        p.emit(MachInst{.op = MachOp::RetI64, .lhs = p.add_imm(v0, 77)});
        const CompiledArtifact art = compile_mach_program(p, host_arch(), nullptr);
        V16_CHECK(art.ok());
        const code_entry_spec spec{&art, "v16::test::mt_pin"};

        set_profile_quarantine(true);
        V16_CHECK(profile_quarantine_active());

        std::atomic<compiled_unit*> slot{
            acquire_compiled_unit(std::span<const code_entry_spec>(&spec, 1u))
        };
        V16_CHECK(slot.load() != nullptr);

        std::atomic<bool>        stop{false};
        std::vector<std::thread> readers;
        for (int t = 0; t < 4; ++t) {
            readers.emplace_back([&]() {
                while (!stop.load(std::memory_order_acquire)) {
                    if (compiled_unit* u = try_pin_unit(slot)) {
                        auto fn = reinterpret_cast<int64_t (*)(int64_t)>(u->entry_ptrs[0]);
                        V16_CHECK(fn(23) == 100);
                        release_unit_pin(u);
                    }
                }
            });
        }
        for (int iter = 0; iter < 96; ++iter) {
            compiled_unit* fresh
                = acquire_compiled_unit(std::span<const code_entry_spec>(&spec, 1u));
            V16_CHECK(fresh != nullptr);
            compiled_unit* old = slot.exchange(fresh, std::memory_order_acq_rel);
            if (old) {
                old->detached.store(1u, std::memory_order_release);
                release_unit_pin(old);
            }
        }
        stop.store(true, std::memory_order_release);
        for (auto& th : readers) th.join();
        if (compiled_unit* rem = slot.exchange(nullptr, std::memory_order_acq_rel)) {
            rem->detached.store(1u, std::memory_order_release);
            release_unit_pin(rem);
        }

        const code_pool_stats st_q = get_code_pool_stats();
        V16_CHECK(st_q.quarantined_subpages >= 1u);
        V16_CHECK(st_q.unit_allocs == st_q.unit_reclaims + st_q.live_units);

        set_profile_quarantine(false);
        V16_CHECK(!profile_quarantine_active());
        const code_pool_stats st_d = get_code_pool_stats();
        V16_CHECK(st_d.quarantined_subpages == 0u);
    }

#if defined(__APPLE__) || defined(__linux__)
    // 5. Dependency pins retain a detached callee subpage until caller retirement.
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        MachProgram         p(arena);
        p.emit(MachInst{.op = MachOp::RetI64, .lhs = p.imm_i64(9)});
        const CompiledArtifact art = compile_mach_program(p, host_arch(), nullptr);
        V16_CHECK(art.ok());
        const code_entry_spec spec{&art, "v16::test::dependency_pin"};
        set_alloc_mode(alloc_mode::quarantine_poison);
        compiled_unit* callee = acquire_compiled_unit(std::span<const code_entry_spec>(&spec, 1u));
        compiled_unit* caller = acquire_compiled_unit(std::span<const code_entry_spec>(&spec, 1u));
        V16_CHECK(callee && caller);
        uint8_t* const rx     = callee->subpage_base;
        compiled_unit* deps[] = {callee, callee};
        V16_CHECK(attach_callee_dependencies(caller, deps));
        V16_CHECK(callee->pin_count.load() == 2u);
        callee->detached.store(1u, std::memory_order_release);
        V16_CHECK(!callees_still_attached(caller));
        release_unit_pin(callee);
        V16_CHECK(callee->pin_count.load() == 1u && callee->subpage_base == rx);
        release_unit_pin(caller);
        V16_CHECK(callee->pin_count.load() == 0u && callee->subpage_base == nullptr);
        set_alloc_mode(alloc_mode::normal);
    }

    // 6. Forked quarantine_poison deterministic trap verification
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        MachProgram         p(arena);
        p.emit(MachInst{.op = MachOp::RetI64, .lhs = p.imm_i64(9)});
        const CompiledArtifact art = compile_mach_program(p, host_arch(), nullptr);
        V16_CHECK(art.ok());
        const code_entry_spec spec{&art, "v16::test::poison"};

        const pid_t pid = ::fork();
        V16_CHECK(pid >= 0);
        if (pid == 0) {
            set_alloc_mode(alloc_mode::quarantine_poison);
            compiled_unit* u = acquire_compiled_unit(std::span<const code_entry_spec>(&spec, 1u));
            if (!u) _exit(2);
            auto stale_fn = reinterpret_cast<int64_t (*)()>(u->entry_ptrs[0]);
            if (stale_fn() != 9) _exit(3);
            release_unit_pin(u);
            volatile int64_t dead = stale_fn();
            (void)dead;
            _exit(0);
        }
        int status = 0;
        V16_CHECK(::waitpid(pid, &status, 0) == pid);
        V16_CHECK(WIFSIGNALED(status));
        const int sig = WTERMSIG(status);
        V16_CHECK(sig == SIGILL || sig == SIGSEGV || sig == SIGBUS);
    }
#endif

    std::printf("  [OK] code_pool, sym_arena, .eh_frame unwind, and quarantine passed!\n");
}
}   // namespace

int main() {
    std::printf("[test_substrate] Host=%s\n", arch_name(host_arch()).data());

    test_compile_arena_contracts();
    test_mach_ops_def_and_vreg_bank_contracts();
    test_deterministic_oom_sweep();
    test_production_zero_malloc();
    test_mach_differential_oracle();
    test_structural_encodings_regalloc_and_subpages();

    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        MachProgram         loop_prog  = build_loop_sum_program(arena);
        MachProgram         fp_prog    = build_full_fp_cold_and_6arg_program(arena);
        MachProgram         fib_prog   = build_recursive_fib_program(arena);
        MachProgram         v2_prog    = build_v2_extensions_program(arena);
        MachProgram         arg12_prog = build_twelve_arg_caller(arena);

        for (TargetArch arch : {TargetArch::ARM64, TargetArch::X86_64}) {
            for (const MachProgram* mp : {&loop_prog, &fp_prog, &fib_prog, &v2_prog, &arg12_prog}) {
                InspectArtifact  ins;
                CompiledArtifact art = compile_mach_program(*mp, arch, &ins);
                check_no_nops(art, ins);
                V16_CHECK(art.code_size() > 24);
            }
            InspectArtifact  fp_ins;
            CompiledArtifact fp_art = compile_mach_program(fp_prog, arch, &fp_ins);
            V16_CHECK(fp_art.hot_code_bytes > 0 && fp_art.hot_code_bytes < fp_art.code_size());

            InspectArtifact  v2_ins;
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
            std::printf(
                "  [OK] Symmetric %s backend verified (0 nop, Hot/Cold, R_TLS=%s)\n",
                arch_name(arch).data(),
                gpr_name(arch, expected_tls).data()
            );
        }

        {
            MachProgram    bad(arena);
            const uint16_t r = bad.slot_addr(FrameSlot{});
            bad.emit(MachInst{.op = MachOp::RetI64, .lhs = r});
            const CompiledArtifact bad_art = compile_mach_program(bad, host_arch(), nullptr);
            V16_CHECK(
                !bad_art.ok() && bad_art.error
                && std::string_view(bad_art.error).find("VERIFY_STACK_SLOT_OOB")
                       != std::string_view::npos
            );

            MachProgram                     bad_sh(arena);
            const uint16_t                  x     = bad_sh.imm_i64(1);
            [[maybe_unused]] const uint16_t bad_r = bad_sh.sh_imm(ShiftKind::Shl, x, 64);
            V16_CHECK(!compile_mach_program(bad_sh, host_arch(), nullptr).ok());
        }

        {
            ExecutableCode e_loop
                = mat1(compile_mach_program(loop_prog, host_arch(), nullptr), "test_loop");
            V16_CHECK(e_loop.valid());
            int64_t ref_sum = 0;
            for (int64_t i = 0; i < 1000; ++i) ref_sum += (i * 3) ^ (i >> 1);
            V16_CHECK(e_loop.entry_as<int64_t (*)(int64_t)>()(1000) == ref_sum);

            ExecutableCode e_fp
                = mat1(compile_mach_program(fp_prog, host_arch(), nullptr), "test_fp");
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
            const auto    exp      = static_cast<int64_t>(
                std::bit_cast<uint64_t>(racc)
                ^ static_cast<uint64_t>(helper_six_args(1, 2, 3, 4, 5, slots))
            );
            using FpFn        = int64_t (*)(double*, int64_t);
            const int64_t got = e_fp.entry_as<FpFn>()(arr, 6);
            V16_CHECK(got == exp);
            for (int i = 0; i < 6; ++i) V16_CHECK(std::abs(arr[i] - ref[i]) < 1e-12);

            ExecutableCode e_fib
                = mat1(compile_mach_program(fib_prog, host_arch(), nullptr), "test_fib");
            V16_CHECK(e_fib.valid());
            V16_CHECK(e_fib.entry_as<int64_t (*)(int64_t)>()(20) == 6765);

            ExecutableCode e_v2
                = mat1(compile_mach_program(v2_prog, host_arch(), nullptr), "test_v2_ext");
            V16_CHECK(e_v2.valid());
            uint8_t  cards[64]{};
            uint16_t u16s[4] = {0x1111, 0xFFFF, 0x2222, 0x3333};
            int64_t  slot_buf[16]{};
            slot_buf[1]             = 1000;
            slot_buf[8]             = 777;
            const uint64_t test_val = (3ULL << 22u) | (19ULL << 9u) | (1ULL << 5u);
            using V2Fn              = int64_t (*)(uint8_t*, uint16_t*, int64_t*, uint64_t);
            const int64_t v2_got    = e_v2.entry_as<V2Fn>()(cards, u16s, slot_buf, test_val);
            V16_CHECK(v2_got == 67442);
            V16_CHECK(cards[19] == 1 && cards[3] == 0x5A);
            V16_CHECK(slot_buf[1] == 1007);

            ExecutableCode e_12
                = mat1(compile_mach_program(arg12_prog, host_arch(), nullptr), "test_12args");
            V16_CHECK(e_12.valid());
            const int64_t exp12 = helper_twelve_args(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1.5, 2.25);
            V16_CHECK(e_12.entry_as<int64_t (*)()>()() == exp12);
            std::printf(
                "  [OK] Native %s execution passed: loop=%lld, v2=%lld, 12arg=%lld, fib(20)=6765\n",
                arch_name(host_arch()).data(),
                static_cast<long long>(ref_sum),
                static_cast<long long>(v2_got),
                static_cast<long long>(exp12)
            );
        }
    }

    test_bundle_contracts();
    test_tile_kernels();
    test_multithread_wx();
    test_code_pool_sym_arena_and_unwind();
    test_pmost_call_abi();
    test_classify_stream_views();

    // Verify direct DCT8 lexical_arena scratch integration + Highway f64 dot
    {
        const auto&         tk = tile_kernels();
        std::vector<double> a(kL1TileElems);
        std::vector<double> b(kL1TileElems);
        std::vector<double> c(kL1TileElems);
        for (size_t i = 0; i < kL1TileElems; ++i) {
            a[i] = static_cast<double>(i) * 0.5;
            b[i] = 2.0;
        }
        tk.scale_bias_f64(c.data(), a.data(), 3.0, 1.0, kL1TileElems);
        const double s   = tk.dot_f64(c.data(), b.data(), kL1TileElems);
        double       ref = 0.0;
        for (size_t i = 0; i < kL1TileElems; ++i) {
            ref += (static_cast<double>(i) * 0.5 * 3.0 + 1.0) * 2.0;
        }
        V16_CHECK(std::abs(s - ref) < 1e-7);
        V16_CHECK(dct8::lexical_arena::cage_base() != 0 || !dct8::lexical_arena::in_cage(a.data()));
    }

    // Verify the active Highway stream-kernel table is available.
    const auto& kernels = tile_kernels();
    V16_CHECK(kernels.target_name != nullptr);
    V16_CHECK(kernels.sum_f64 != nullptr);
    V16_CHECK(kernels.dot_f64 != nullptr);

    {
        using enum v16::prim::scalar_op;
        using enum v16::prim::scalar_status;
        using v16::prim::cpython_hypot;
        using v16::prim::eval_f64_libm;
        using v16::prim::eval_prim_scalar_node;
        using v16::prim::eval_scalar_prim;
        constexpr v16_val_slot pf{.f64 = -2.25}, pi{.i64 = -13};
        static_assert(eval_scalar_prim(i64_neg, {.i64 = -42}, pf).val.i64 == 42);
        static_assert(eval_scalar_prim(i64_sub, {.i64 = 50}, {.i64 = 8}).val.i64 == 42);
        static_assert(eval_scalar_prim(i64_lshift, {.i64 = 3}, {.i64 = 4}).val.i64 == 48);
        static_assert(eval_scalar_prim(f64_neg, {.f64 = -3.5}, pi).val.f64 == 3.5);
        static_assert(eval_scalar_prim(f64_abs, {.f64 = -0.0}, pi).val.f64 == 0.0);
        V16_CHECK(eval_f64_libm(f64_add, 1.0, 2.0).status == domain_err);
        V16_CHECK(
            std::bit_cast<uint64_t>(cpython_hypot(0x1.c0daac37a5c39p+86, 0x1.52fa971244850p+60))
            == 0x455c0daac37a5c39ULL
        );
        V16_CHECK(
            std::bit_cast<uint64_t>(cpython_hypot(0x1.5158105667dc1p-127, 0x1.25deee9d227a3p-153))
            == 0x3805158105667dc2ULL
        );
        v16_val_slot         out{};
        v16::prim::prim_node sn{};
        sn.op    = static_cast<uint8_t>(v16::prim::prim_op::unary);
        sn.rep   = v16::prim::val_rep::f64;
        sn.subop = static_cast<uint8_t>(v16::prim::unary_kind::sqrt);
        V16_CHECK(
            eval_prim_scalar_node(
                sn, {.f64 = std::bit_cast<double>(0xfff8000000000000ULL)}, pi, out, true
            )
            && std::isnan(out.f64)
        );
    }

    // Rideau-Leroy post-regalloc negative controls (zero-vreg layout, hot/cold fallthrough,
    // FPR TLS pin, dead-marked assigned vreg) + try_pin_unit detached bounded termination.
    {
        for (TargetArch arch : {TargetArch::ARM64, TargetArch::X86_64}) {
            const RuntimeArchSpec spec = get_arch_spec(arch);
            const CompileOptions  copts{.simd_mode = default_simd_mode(arch)};

            // 1. nv == 0 && ninst > 0 must still validate layout fallthrough bounds.
            {
                dct8::lexical_scope scope;
                compile_arena       arena(scope);
                MachProgram         prog(arena);
                const uint16_t      l0 = prog.new_label();
                prog.mark(l0);
                prog.jmp(l0);
                detail::AllocPlan plan(arena);
                (void)plan.call_saves.resize(prog.insts.size(), {});
                (void)plan.layout.push_back(
                    {0u, static_cast<uint32_t>(prog.insts.size()), 99u, false}
                );
                const char* err = nullptr;
                V16_CHECK(!detail::validate_allocated_program(prog, spec, copts, plan, err));
                V16_CHECK(err != nullptr && std::string_view(err) == "REGALLOC_LAYOUT_INVALID");
            }

            // 2. Hot/Cold split fallthrough mismatch (missing or misdirected fallthrough_lbl).
            {
                dct8::lexical_scope scope;
                compile_arena       arena(scope);
                MachProgram         prog(arena);
                const uint16_t      v0     = prog.new_vreg(false);
                const uint16_t      l_cold = prog.new_label();
                const uint16_t      l_hot2 = prog.new_label();
                prog.num_params            = 1u;
                prog.emit({.op = MachOp::BranchZero, .lhs = v0, .target_label = l_hot2});
                prog.mark_cold(l_cold);
                prog.emit({.op = MachOp::RetI64, .lhs = v0});
                prog.mark(l_hot2);
                prog.emit({.op = MachOp::RetI64, .lhs = v0});

                detail::AllocPlan plan(arena);
                detail::allocate_registers(prog, spec, copts, plan);
                const char* ok_err = nullptr;
                V16_CHECK(detail::validate_allocated_program(prog, spec, copts, plan, ok_err));

                const uint16_t saved_ft        = plan.layout[0].fallthrough_lbl;
                plan.layout[0].fallthrough_lbl = 0xFFFFu;
                const char* ft_err             = nullptr;
                V16_CHECK(!detail::validate_allocated_program(prog, spec, copts, plan, ft_err));
                V16_CHECK(
                    ft_err != nullptr && std::string_view(ft_err) == "REGALLOC_LAYOUT_INVALID"
                );

                plan.layout[0].fallthrough_lbl = l_hot2;
                const char* bad_lbl_err        = nullptr;
                V16_CHECK(
                    !detail::validate_allocated_program(prog, spec, copts, plan, bad_lbl_err)
                );
                V16_CHECK(
                    bad_lbl_err != nullptr
                    && std::string_view(bad_lbl_err) == "REGALLOC_LAYOUT_INVALID"
                );
                plan.layout[0].fallthrough_lbl = saved_ft;
            }

            // 3. Fpr64 tls_vreg must be rejected.
            {
                dct8::lexical_scope scope;
                compile_arena       arena(scope);
                MachProgram         prog(arena);
                const uint16_t      vf = prog.new_vreg(true);
                prog.needs_tls         = true;
                prog.tls_vreg          = vf;
                const uint16_t vr      = prog.imm_i64(0);
                prog.emit({.op = MachOp::RetI64, .lhs = vr});

                detail::AllocPlan plan(arena);
                (void)plan.vregs.push_back(
                    {0u, VRegBank::Fpr64, true, false, spec.tls_gpr, 0, 0u, 1u}
                );
                (void)plan.vregs.push_back(
                    {1u, VRegBank::Gpr64, false, false, spec.alloc_gprs[0], 0, 0u, 1u}
                );
                (void)plan.remat_def.resize(2u, detail::K_NO_REMAT);
                (void)plan.call_saves.resize(prog.insts.size(), {});
                (void)plan.layout.push_back(
                    {0u, static_cast<uint32_t>(prog.insts.size()), 0xFFFFu, false}
                );
                plan.used_callee_gpr = (1u << spec.tls_gpr)
                                       | (spec.uses_pinned_const_reg && !prog.const_pool.empty() ?
                                              (1u << spec.const_pool_gpr) :
                                              0u)
                                       | (spec.callee_saved_gpr_mask & (1u << spec.alloc_gprs[0]));
                const char* err      = nullptr;
                V16_CHECK(!detail::validate_allocated_program(prog, spec, copts, plan, err));
                V16_CHECK(err != nullptr && std::string_view(err) == "REGALLOC_TLS_PIN_VIOLATION");
            }

            // 4. Dead-marked (live_start > live_end) vreg carrying a physical reg must fail.
            {
                dct8::lexical_scope scope;
                compile_arena       arena(scope);
                MachProgram         prog(arena);
                (void)prog.new_vreg(false);
                prog.num_params   = 1u;
                const uint16_t vr = prog.imm_i64(7);
                prog.emit({.op = MachOp::RetI64, .lhs = vr});

                detail::AllocPlan plan(arena);
                detail::allocate_registers(prog, spec, copts, plan);
                plan.vregs[0].live_start = 5u;
                plan.vregs[0].live_end   = 0u;
                plan.vregs[0].spilled    = false;
                plan.vregs[0].phys_reg   = spec.alloc_gprs[0];
                const char* err          = nullptr;
                V16_CHECK(!detail::validate_allocated_program(prog, spec, copts, plan, err));
                V16_CHECK(err != nullptr && std::string_view(err) == "REGALLOC_DEAD_VREG_ASSIGNED");
            }
        }

        // 5. try_pin_unit terminates without spinning when slot still points to a detached unit.
        {
            dct8::lexical_scope scope;
            compile_arena       arena(scope);
            MachProgram         prog(arena);
            prog.emit({.op = MachOp::RetI64, .lhs = prog.imm_i64(11)});
            const CompiledArtifact art = compile_mach_program(prog, host_arch(), nullptr);
            V16_CHECK(art.ok());
            const code_entry_spec spec{.artifact = &art, .symbol_name = "v16::test::detached_pin"};
            compiled_unit* u = acquire_compiled_unit(std::span<const code_entry_spec>(&spec, 1u));
            V16_CHECK(u != nullptr);
            u->pin_count.fetch_add(1u, std::memory_order_relaxed);
            u->detached.store(1u, std::memory_order_release);
            std::atomic<compiled_unit*> slot{u};
            V16_CHECK(try_pin_unit(slot) == nullptr);
            release_unit_pin(u);
            release_unit_pin(u);
        }
        std::printf("  [OK] Regalloc negative controls & detached try_pin_unit passed!\n");
    }

    // ARM64 top-of-frame .eh_frame alignment (CFA = x29 + 16), [sp, #+off] positive scaled
    // addressing across 16B / >512B / >4096B frames, and 256B slab deopt trampoline isolation.
    {
        auto rd32 = [](std::span<const uint8_t> buf, size_t off) noexcept {
            uint32_t w = 0;
            std::memcpy(&w, buf.data() + off, 4u);
            return w;
        };
        alignas(64) uint8_t tramp_a64[SLAB_TRAMPOLINE_BYTES]{};
        alignas(64) uint8_t tramp_x64[SLAB_TRAMPOLINE_BYTES]{};
        const size_t        sz_a64 = build_deopt_slab_trampoline(TargetArch::ARM64, tramp_a64);
        const size_t        sz_x64 = build_deopt_slab_trampoline(TargetArch::X86_64, tramp_x64);
        V16_CHECK(sz_a64 > 0u && sz_a64 <= SLAB_TRAMPOLINE_BYTES && (sz_a64 % 4u) == 0u);
        V16_CHECK(sz_x64 > 0u && sz_x64 <= SLAB_TRAMPOLINE_BYTES);
        uint32_t ta0 = 0, ta1 = 0, ta_end1 = 0, ta_end0 = 0;
        std::memcpy(&ta0, tramp_a64 + 0u, 4u);
        std::memcpy(&ta1, tramp_a64 + 4u, 4u);
        std::memcpy(&ta_end1, tramp_a64 + sz_a64 - 8u, 4u);
        std::memcpy(&ta_end0, tramp_a64 + sz_a64 - 4u, 4u);
        V16_CHECK(ta0 == 0xA9BF7BFDu && ta1 == 0x910003FDu);
        V16_CHECK(ta_end1 == 0xA8C17BFDu && ta_end0 == 0xD65F03C0u);
        V16_CHECK(
            tramp_x64[0] == 0x55u && tramp_x64[sz_x64 - 2u] == 0xC9u
            && tramp_x64[sz_x64 - 1u] == 0xC3u
        );

        // 1. Minimal 16B leaf frame: 8B prologue (no sub sp,#0 nop) and 8B epilogue.
        {
            dct8::lexical_scope scope;
            compile_arena       arena(scope);
            MachProgram         p(arena);
            p.num_params      = 1;
            const uint16_t v0 = p.new_vreg(VRegBank::Gpr64);
            p.emit({.op = MachOp::RetI64, .lhs = v0});
            InspectArtifact        ins{};
            const CompiledArtifact art = compile_mach_program(p, TargetArch::ARM64, &ins);
            check_no_nops(art, ins);
            V16_CHECK(art.spill_bytes == 0u && p.scratch_bytes() == 0u);
            V16_CHECK(rd32(art.raw_buffer, art.entry_offset) == 0xA9BF7BFDu);
            V16_CHECK(rd32(art.raw_buffer, art.entry_offset + 4u) == 0x910003FDu);
            V16_CHECK((rd32(art.raw_buffer, art.entry_offset + 8u) & 0xFF8003FFu) != 0xD10003FFu);
            V16_CHECK(rd32(art.raw_buffer, art.raw_buffer.size() - 8u) == 0xA8C17BFDu);
            V16_CHECK(rd32(art.raw_buffer, art.raw_buffer.size() - 4u) == 0xD65F03C0u);
        }

        // 2. >512B frame + 10 incoming args: [sp, #+off] spills & [x29, #(16+off)] stack args.
        {
            dct8::lexical_scope scope;
            compile_arena       arena(scope);
            MachProgram         p(arena);
            p.num_params = 10;
            uint16_t args[10]{};
            for (int i = 0; i < 10; ++i) args[i] = p.new_vreg(VRegBank::Gpr64);
            (void)p.alloc_slot(560, 8);
            uint16_t live[24]{};
            for (int i = 0; i < 24; ++i) live[i] = p.add_imm(args[i % 10], i * 3 + 1);
            uint16_t acc = live[0];
            for (int i = 1; i < 24; ++i) acc = p.bin_i64(MachOp::AddI64, acc, live[i]);
            p.emit({.op = MachOp::RetI64, .lhs = acc});
            InspectArtifact        ins{};
            const CompiledArtifact art = compile_mach_program(p, TargetArch::ARM64, &ins);
            check_no_nops(art, ins);
            V16_CHECK(art.spill_bytes > 0u && p.scratch_bytes() + art.spill_bytes > 512u);
            V16_CHECK(rd32(art.raw_buffer, art.entry_offset) == 0xA9BF7BFDu);
            V16_CHECK(rd32(art.raw_buffer, art.entry_offset + 4u) == 0x910003FDu);
            // Third word encodes sub sp, sp, #(fb - 16) (Rn=31, Rd=31).
            const uint32_t w_sub = rd32(art.raw_buffer, art.entry_offset + 8u);
            V16_CHECK((w_sub & 0xFF8003FFu) == 0xD10003FFu);
            bool saw_fp_arg8 = false, saw_fp_arg9 = false, saw_sp_spill = false;
            for (size_t off = art.entry_offset; off + 4u <= art.raw_buffer.size(); off += 4u) {
                const uint32_t w = rd32(art.raw_buffer, off);
                if ((w & 0xFFFFFFE0u) == (0xF94003A0u | (2u << 10))) saw_fp_arg8 = true;
                if ((w & 0xFFFFFFE0u) == (0xF94003A0u | (3u << 10))) saw_fp_arg9 = true;
                if ((w & 0xFFC003E0u) == 0xF90003E0u) saw_sp_spill = true;
            }
            V16_CHECK(saw_fp_arg8 && saw_fp_arg9 && saw_sp_spill);
        }

        // 3. >4096B scratch slot address uses extended-register ADD Xd, SP, Xd, UXTX #0.
        {
            dct8::lexical_scope scope;
            compile_arena       arena(scope);
            MachProgram         p(arena);
            (void)p.alloc_slot(4160, 8);
            const FrameSlot hi  = p.alloc_slot(16, 8);
            const uint16_t  ptr = p.slot_addr(hi, 1u);
            p.emit({.op = MachOp::RetI64, .lhs = ptr});
            InspectArtifact        ins{};
            const CompiledArtifact art = compile_mach_program(p, TargetArch::ARM64, &ins);
            check_no_nops(art, ins);
            V16_CHECK(p.scratch_bytes() + art.spill_bytes >= 4176u);
            bool saw_uxtx_sp_add = false;
            for (size_t off = art.entry_offset; off + 4u <= art.raw_buffer.size(); off += 4u) {
                if ((rd32(art.raw_buffer, off) & 0xFFE0FFE0u) == 0x8B2063E0u) {
                    saw_uxtx_sp_add = true;
                }
            }
            V16_CHECK(saw_uxtx_sp_add);
        }

        // 4. Custom-trampoline slab isolation & lazy default-trampoline restoration.
        {
            dct8::lexical_scope scope;
            compile_arena       arena(scope);
            MachProgram         tp(arena);
            tp.emit({.op = MachOp::RetI64, .lhs = tp.imm_i64(7788)});
            const CompiledArtifact tart = compile_mach_program(tp, host_arch(), nullptr);
            V16_CHECK(tart.ok());

            MachProgram           dp(arena);
            const deopt_slot_spec sp0[1]
                = {{.vreg     = dp.imm_i64(42),
                    .slot_idx = 0u,
                    .rep_tag  = static_cast<uint8_t>(v16::prim::val_rep::i64)}};
            uint32_t hits   = 0;
            auto     hit_cb = +[](
                                   uint32_t, uint32_t, const v16_val_slot* sl, uint32_t n, void* raw
                               ) -> int32_t {
                if (sl && n == 1u && sl[0].i64 == 42) ++(*static_cast<uint32_t*>(raw));
                return 0;
            };
            dp.deopt_spill_fn_addr  = reinterpret_cast<uintptr_t>(hit_cb);
            dp.deopt_spill_ctx_addr = reinterpret_cast<uintptr_t>(&hits);
            const uint32_t pidx     = dp.add_deopt_plan(1u, 0u, 1u, sp0);
            V16_CHECK(pidx != UINT32_MAX && dp.finalize_deopt_meta());
            dp.emit_deopt_spill(pidx);
            dp.emit({.op = MachOp::RetI64, .lhs = dp.imm_i64(99)});
            const CompiledArtifact dart = compile_mach_program(dp, host_arch(), nullptr);
            V16_CHECK(dart.ok());

            const code_entry_spec dspec{.artifact = &dart, .symbol_name = "v16::test::deopt_iso"};
            compiled_unit* ud = acquire_compiled_unit(std::span<const code_entry_spec>(&dspec, 1u));
            V16_CHECK(ud != nullptr);
            V16_CHECK(!install_slab_trampoline(ud->slab_idx, tart.raw_buffer));
            auto dfn = reinterpret_cast<int64_t (*)()>(ud->entry_ptrs[0]);
            V16_CHECK(dfn() == 99 && hits == 1u);
            release_unit_pin(ud);
        }
        std::printf("  [OK] ARM64 top-of-frame .eh_frame & slab trampoline isolation passed!\n");
    }

    std::printf("[test_substrate] ALL PASSED!\n");
    return 0;
}
