#include "substrate/compile_arena.hpp"
#include "substrate/diag_ledger.hpp"
#include "substrate/executable_pool.hpp"
#include "substrate/hwy_splice.hpp"
#include "substrate/hwy_stencils_gen.hpp"
#include "substrate/mach_ir.hpp"
#include "substrate/parallel_exec.hpp"
#include "substrate/simd_witness.hpp"

#include <dct8/lexical_arena.hpp>

#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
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
void* operator new(size_t sz, std::align_val_t al) { return checked_aligned_malloc(sz, size_t(al)); }
void* operator new[](size_t sz, std::align_val_t al) { return checked_aligned_malloc(sz, size_t(al)); }
void* operator new(size_t sz, std::align_val_t al, const std::nothrow_t&) noexcept {
    if (g_track_heap_allocs) ++g_heap_alloc_count;
    const size_t eff_align = (size_t(al) < sizeof(void*)) ? sizeof(void*) : size_t(al);
    void* p = nullptr;
    return (posix_memalign(&p, eff_align, sz ? sz : eff_align) == 0) ? p : nullptr;
}
void* operator new[](size_t sz, std::align_val_t al, const std::nothrow_t&) noexcept {
    if (g_track_heap_allocs) ++g_heap_alloc_count;
    const size_t eff_align = (size_t(al) < sizeof(void*)) ? sizeof(void*) : size_t(al);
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

#define V16_CHECK(expr)                                                                   \
    do {                                                                                  \
        if (!(expr)) {                                                                    \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #expr); \
            std::abort();                                                                 \
        }                                                                                 \
    } while (0)

using namespace v16::substrate;

namespace {

ExecutableCode mat1(const CompiledArtifact& art, std::string_view sym) {
    const CodeEntrySpec spec{&art, sym};
    return materialize(std::span<const CodeEntrySpec>{&spec, 1});
}

struct PairI64Ret {
    int64_t a;
    int64_t b;
};

struct PairF64Ret {
    double a;
    double b;
};

extern "C" int64_t helper_six_args(int64_t a0, int64_t a1, int64_t a2, int64_t a3, int64_t a4, const int64_t* slot_ptr) noexcept {
    return a0 + a1 * 2 + a2 * 3 + a3 * 4 + a4 * 5 + slot_ptr[0] * 10 + slot_ptr[1] * 20;
}

extern "C" int64_t helper_twelve_args(
    int64_t a0, int64_t a1, int64_t a2, int64_t a3, int64_t a4,
    int64_t a5, int64_t a6, int64_t a7, int64_t a8, int64_t a9,
    double f0, double f1) noexcept {
    return a0 + a1 * 2 + a2 * 3 + a3 * 4 + a4 * 5 + a5 * 6 + a6 * 7 + a7 * 8 +
           a8 * 9 + a9 * 10 + int64_t(f0 * 10.0) + int64_t(f1 * 100.0);
}

extern "C" int64_t dummy_cold_helper(int64_t x, int64_t y) noexcept { return x * 10 + y; }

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
    uint16_t v_n = p.new_vreg(false), v_acc = p.imm_i64(0), v_i = p.imm_i64(0), v_c3 = p.imm_i64(3);
    uint16_t l_top = p.new_label(), l_done = p.new_label(), l_ovf = p.new_label();

    p.mark(l_top);
    p.br_cmp(CondCode::Ge, v_i, v_n, l_done);
    uint16_t v_mul = p.new_vreg(false);
    p.emit(MachInst{.op = MachOp::MulI64Ovf, .dst = v_mul, .lhs = v_i, .rhs = v_c3, .target_label = l_ovf});
    uint16_t v_xor = p.bin_i64(MachOp::XorI64, v_mul, p.bin_i64(MachOp::SarI64, v_i, p.imm_i64(1)));
    p.emit(MachInst{.op = MachOp::AddI64Ovf, .dst = v_acc, .lhs = v_acc, .rhs = v_xor, .target_label = l_ovf});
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
    p.num_params = 3;
    FrameSlot slot_pair = p.alloc_slot(16);
    uint16_t v_ptr = p.new_vreg(false), v_n = p.new_vreg(false), v_fn = p.new_vreg(false);
    uint16_t v_acc = p.imm_f64(0.25), v_i = p.imm_i64(0);
    uint16_t l_lp = p.new_label(), l_cold = p.new_label(), l_cont = p.new_label(), l_dn = p.new_label();
    uint16_t c_sin = p.add_const_u64(reinterpret_cast<uint64_t>(static_cast<double (*)(double)>(&std::sin)), "sin");
    uint16_t c_hlp = p.add_const_u64(reinterpret_cast<uint64_t>(&dummy_cold_helper), "cold_hlp");

    p.mark(l_lp);
    p.br_cmp(CondCode::Ge, v_i, v_n, l_dn);
    uint16_t ep = p.bin_i64(MachOp::AddI64, v_ptr, p.sh_imm(ShiftKind::Shl, v_i, 3));
    uint16_t fx = p.ld_f64(ep, 0);
    uint16_t fab = p.new_vreg(true); p.emit(MachInst{.op = MachOp::AbsF64, .dst = fab, .lhs = fx});
    uint16_t fsq = p.new_vreg(true); p.emit(MachInst{.op = MachOp::SqrtF64, .dst = fsq, .lhs = fab});
    uint16_t fsn = p.new_vreg(true);
    p.emit(MachInst{.op = MachOp::CallConstPtrF64, .num_call_args = 1, .dst = fsn, .const_idx = c_sin, .call_arg_off = p.push_call_args({fsq})});
    uint16_t cmp = p.new_vreg(false); p.emit(MachInst{.op = MachOp::CmpF64, .cond = CondCode::Gt, .dst = cmp, .lhs = fsn, .rhs = p.imm_f64(0.0)});
    uint16_t sel = p.new_vreg(true); p.emit(MachInst{.op = MachOp::SelectF64, .dst = sel, .lhs = fsn, .rhs = fsq, .fn_vreg = cmp});
    uint16_t nacc = p.bin_f64(MachOp::AddF64, v_acc, sel);
    p.emit(MachInst{.op = MachOp::MovF64, .dst = v_acc, .lhs = nacc});
    p.st_f64(ep, 0, v_acc);

    p.br_cmp_imm(CondCode::Eq, v_i, 2, l_cold);
    p.mark(l_cont);
    p.emit(MachInst{.op = MachOp::AddImmI64, .dst = v_i, .lhs = v_i, .imm32 = 1});
    p.jmp(l_lp);

    // Mid-IR cold block: must be relocated after `hot_code_bytes`!
    p.mark_cold(l_cold);
    uint16_t hc = p.new_vreg(false);
    p.emit(MachInst{.op = MachOp::CallConstPtrI64, .is_cold_call = 1, .num_call_args = 2, .dst = hc, .const_idx = c_hlp, .call_arg_off = p.push_call_args({v_i, v_n})});
    uint16_t fhc = p.new_vreg(true); p.emit(MachInst{.op = MachOp::CvtI64ToF64, .dst = fhc, .lhs = hc});
    uint16_t cacc = p.bin_f64(MachOp::AddF64, v_acc, fhc);
    p.emit(MachInst{.op = MachOp::MovF64, .dst = v_acc, .lhs = cacc});
    p.jmp(l_cont);

    p.mark(l_dn);
    uint16_t sl = p.slot_addr(slot_pair, 0);
    p.st_i64(sl, 0, p.imm_i64(7));
    p.st_i64(sl, 8, p.imm_i64(9));
    uint16_t six = p.new_vreg(false);
    p.emit(MachInst{.op = MachOp::CallRegI64, .num_call_args = 6, .dst = six, .fn_vreg = v_fn,
                    .call_arg_off = p.push_call_args({p.imm_i64(1), p.imm_i64(2), p.imm_i64(3), p.imm_i64(4), p.imm_i64(5), sl})});
    uint16_t out_i = p.new_vreg(false);
    p.emit(MachInst{.op = MachOp::CvtF64ToI64, .dst = out_i, .lhs = p.bin_f64(MachOp::MulF64, v_acc, p.imm_f64(1000.0))});
    p.emit(MachInst{.op = MachOp::RetI64, .lhs = p.bin_i64(MachOp::AddI64, out_i, six)});
    return p;
}

MachProgram build_recursive_fib_program(CompileArena& arena) {
    MachProgram p(arena);
    p.num_params = 1;
    uint16_t v_n = p.new_vreg(false);
    uint16_t l_rec = p.new_label();
    p.br_cmp_imm(CondCode::Ge, v_n, 2, l_rec);
    p.emit(MachInst{.op = MachOp::RetI64, .lhs = v_n});
    p.mark(l_rec);
    uint16_t r1 = p.new_vreg(false), r2 = p.new_vreg(false);
    p.emit(MachInst{.op = MachOp::CallSelfI64, .num_call_args = 1, .dst = r1, .call_arg_off = p.push_call_args({p.add_imm(v_n, -1)})});
    p.emit(MachInst{.op = MachOp::CallSelfI64, .num_call_args = 1, .dst = r2, .call_arg_off = p.push_call_args({p.add_imm(v_n, -2)})});
    p.emit(MachInst{.op = MachOp::RetI64, .lhs = p.bin_i64(MachOp::AddI64, r1, r2)});
    return p;
}

// Exercises ALL 8 new substrate v2 IR extensions: unsigned CondCode, ShrU64 (with x86 `bt`),
// ShiftImmI64 (Shl/ShrU/Sar), AndImmI64 (-4194304 chunk mask), LoadU16, StoreU8Idx (reg + imm),
// LoadAcquireI64, StoreReleaseI64, and pinned R_TLS (`rbx` / `x19`).
MachProgram build_v2_extensions_program(CompileArena& arena) {
    MachProgram p(arena);
    p.num_params = 4; // (uint8_t* card_buf, uint16_t* u16_ptr, int64_t* atomic_slot, uint64_t val)
    uint16_t v_cards = p.new_vreg(false);
    uint16_t v_u16p  = p.new_vreg(false);
    uint16_t v_atom  = p.new_vreg(false);
    uint16_t v_val   = p.new_vreg(false);
    uint16_t v_tls   = p.pin_tls_vreg(); // Must pin to rbx(3) on x86_64, x19(19) on ARM64!

    // Initialize pinned R_TLS to v_atom (exercises [rbx + 64] disp8 addressing!)
    p.emit(MachInst{.op = MachOp::MovReg, .dst = v_tls, .lhs = v_atom});
    uint16_t v_tls_val = p.ld_i64(v_tls, 64);

    // Unsigned comparisons: (-1ULL) > 1ULL (`Ugt`), 1ULL < (-1ULL) (`Ult`), `Ule`, `Uge`
    uint16_t v_neg1 = p.imm_i64(-1);
    uint16_t v_one  = p.imm_i64(1);
    uint16_t c_ugt = p.new_vreg(false); p.emit(MachInst{.op = MachOp::CmpI64, .cond = CondCode::Ugt, .dst = c_ugt, .lhs = v_neg1, .rhs = v_one});
    uint16_t c_ult = p.new_vreg(false); p.emit(MachInst{.op = MachOp::CmpI64, .cond = CondCode::Ult, .dst = c_ult, .lhs = v_one, .rhs = v_neg1});
    uint16_t c_ule = p.new_vreg(false); p.emit(MachInst{.op = MachOp::CmpI64, .cond = CondCode::Ule, .dst = c_ule, .lhs = v_one, .rhs = v_one});
    uint16_t c_uge = p.new_vreg(false); p.emit(MachInst{.op = MachOp::CmpI64, .cond = CondCode::Uge, .dst = c_uge, .lhs = v_neg1, .rhs = v_neg1});
    uint16_t c_sum = p.bin_i64(MachOp::AddI64, p.bin_i64(MachOp::AddI64, c_ugt, c_ult), p.bin_i64(MachOp::AddI64, c_ule, c_uge));

    // Bit shifts + masks: 4 MiB chunk mask (-4194304), offset mask (0x3FFFFF), ShrU64 + bt peephole
    uint16_t v_chunk = p.and_imm(v_val, -4194304);
    uint16_t v_off   = p.and_imm(v_val, 0x3FFFFF);
    uint16_t v_card  = p.sh_imm(ShiftKind::ShrU, v_off, 9);
    uint16_t v_shl   = p.sh_imm(ShiftKind::Shl, v_one, 4);
    uint16_t v_sar   = p.sh_imm(ShiftKind::Sar, p.imm_i64(-32), 2); // -8
    uint16_t v_shru  = p.bin_i64(MachOp::ShrU64, v_neg1, p.imm_i64(60)); // 0xF = 15

    // Bit-test sequence `(v_val >> bit_idx) & 1` -> triggers native `bt` on x86_64!
    uint16_t v_bidx  = p.imm_i64(5);
    uint16_t v_sh_bt = p.bin_i64(MachOp::ShrU64, v_val, v_bidx);
    uint16_t v_bit   = p.and_imm(v_sh_bt, 1);
    uint16_t l_bit1  = p.new_label(), l_bit_done = p.new_label();
    uint16_t v_bt_res = p.imm_i64(0);
    p.emit(MachInst{.op = MachOp::BranchNonZero, .lhs = v_bit, .target_label = l_bit1});
    p.jmp(l_bit_done);
    p.mark(l_bit1);
    p.emit(MachInst{.op = MachOp::MovImm64, .dst = v_bt_res, .imm64 = 100});
    p.mark(l_bit_done);

    // Narrow memory ops: LoadU16 (zero-extending 0xFFFF -> 65535) + StoreU8Idx (imm 1 + reg 0x5A)
    uint16_t v_u16 = p.ld_u16(v_u16p, 2);
    p.st_u8_idx(v_cards, p.and_imm(v_card, 63), kInvalidVReg, 1);
    p.st_u8_idx(v_cards, p.imm_i64(3), p.imm_i64(0x5A));

    // Acquire load + release store at non-zero offset (+8)
    uint16_t v_old = p.ld_acq_i64(v_atom, 8);
    p.st_rel_i64(v_atom, 8, p.add_imm(v_old, 7));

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
    p.num_params = 1;
    uint16_t v_fn = p.new_vreg(false);
    uint16_t res = p.new_vreg(false);
    std::array<uint16_t, 12> args = {
        p.imm_i64(1), p.imm_i64(2), p.imm_i64(3), p.imm_i64(4), p.imm_i64(5),
        p.imm_i64(6), p.imm_i64(7), p.imm_i64(8), p.imm_i64(9), p.imm_i64(10),
        p.imm_f64(1.5), p.imm_f64(2.25)
    };
    p.emit(MachInst{.op = MachOp::CallRegI64, .num_call_args = 12, .dst = res, .fn_vreg = v_fn,
                    .call_arg_off = p.push_call_args(args)});
    p.emit(MachInst{.op = MachOp::RetI64, .lhs = res});
    return p;
}

void test_compile_arena_contracts() {
    static_assert(std::is_trivially_destructible_v<CompileArena>, "CompileArena must be trivially destructible");
    static_assert(std::is_trivially_destructible_v<MachProgram>, "MachProgram must be trivially destructible");
    static_assert(!std::is_copy_constructible_v<ExecutableCode>, "ExecutableCode must be move-only");
    static_assert(!std::is_copy_assignable_v<ExecutableCode>, "ExecutableCode must be move-only");
    static_assert(std::is_nothrow_move_constructible_v<ExecutableCode>);
    static_assert(std::is_nothrow_move_assignable_v<ExecutableCode>);

    // 1. bytes==0 short-circuit does NOT latch oom_; invalid align latches oom_; sticky oom_
    {
        dct8::lexical_scope scope;
        CompileArena arena(scope, 256);
        V16_CHECK(!arena.oom());
        V16_CHECK(arena.alloc_bytes(0, 64) == nullptr);
        V16_CHECK(!arena.oom());
        V16_CHECK(arena.bytes_used() == 0);

        void* p0 = arena.alloc_bytes(32, 64);
        V16_CHECK(p0 != nullptr && !arena.oom() && arena.bytes_used() == 64);

        // Overflow request rejected cleanly and latches oom_
        V16_CHECK(arena.alloc_bytes(std::numeric_limits<size_t>::max(), 64) == nullptr);
        V16_CHECK(arena.oom());
        // Sticky oom_: subsequent small alloc must also fail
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
        // Alignment-aware budget check: pad + align_up(bytes, 64) > max_bytes
        dct8::lexical_scope scope;
        CompileArena arena(scope, 64);
        V16_CHECK(arena.alloc_bytes(64, 128) == nullptr && arena.oom());
    }

    // 2. ArenaVec shrinking resize, append, insert_at, and overflow guard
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

    // 3. ArenaHashMap (string_view, integral, pointer keys) + overwrite without rehash + OOM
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
        int a = 0, b = 0;
        V16_CHECK(ps.insert(&a) && ps.insert(&b) && ps.insert(&a));
        V16_CHECK(ps.size() == 2 && ps.contains(&a) && ps.contains(&b));
    }

    // 4. MachProgram::new_vreg() does not increment num_vregs on OOM; CompiledArtifact underflow guard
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

    // 5. ExecutableCode move-only zeroes moved-from object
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

    std::printf("  [OK] CompileArena / ArenaVec / ArenaHashMap / MachProgram / ExecutableCode contracts passed!\n");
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

    size_t oom_hits = 0, ok_hits = 0;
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
    std::printf("  [OK] Deterministic OOM sweep (0..8192B step 64, ARM64+x86_64+Hwy): oom_rejects=%zu ok=%zu\n",
                oom_hits, ok_hits);
}

void test_production_zero_malloc() {
    // Warm up slab pool + DCT8 TLS slice outside the zero-malloc measurement window.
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
    // Self-check: verify the observer catches direct C malloc/calloc/realloc/posix_memalign
    // AND C++ operator new, while ignoring free(). Indirect calls prevent -O3 elision.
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

            // 3-entry bundle (Entry 0 -> Entry 1 -> Entry 2) materialized into warm slab with 0 heap allocs!
            MachProgram b2(arena);
            b2.num_params = 1;
            uint16_t p2 = b2.new_vreg(false);
            b2.emit(MachInst{.op = MachOp::RetI64, .lhs = b2.add_imm(p2, 10)});

            MachProgram b1(arena);
            b1.num_params = 1;
            uint16_t p1 = b1.new_vreg(false);
            uint16_t r2 = b1.new_vreg(false);
            const uint16_t a2_arr[1] = {p1};
            b1.emit_call_bundle(2, CallConv::NativeC, RetKind::I64, r2, kInvalidVReg, a2_arr);
            b1.emit(MachInst{.op = MachOp::RetI64, .lhs = b1.add_imm(r2, 20)});

            MachProgram b0(arena);
            b0.num_params = 1;
            uint16_t p0 = b0.new_vreg(false);
            uint16_t r1 = b0.new_vreg(false);
            const uint16_t a1_arr[1] = {p0};
            b0.emit_call_bundle(1, CallConv::NativeC, RetKind::I64, r1, kInvalidVReg, a1_arr);
            b0.emit(MachInst{.op = MachOp::RetI64, .lhs = b0.add_imm(r1, 30)});

            CompiledArtifact art0 = compile_mach_program(b0, host_arch(), nullptr);
            CompiledArtifact art1 = compile_mach_program(b1, host_arch(), nullptr);
            CompiledArtifact art2 = compile_mach_program(b2, host_arch(), nullptr);
            const CodeEntrySpec specs[3] = {{&art0, "z0"}, {&art1, "z1"}, {&art2, "z2"}};
            ExecutableCode bundle = materialize(specs);
            V16_CHECK(bundle.valid() && bundle.entry_count() == 3);
            bundle_res = bundle.entry_as<int64_t (*)(int64_t)>(0)(7);
        }
#if !defined(V16_TEST_HAS_ASAN)
        allocs = g_heap_alloc_count;
#endif
    }
#if !defined(V16_TEST_HAS_ASAN)
    V16_CHECK(allocs == 0);
#endif
    V16_CHECK(bundle_res == 67);
#if !defined(V16_TEST_HAS_ASAN)
    std::printf("  [OK] Production zero-malloc verification passed: 0 C/C++ heap allocs across 10 compiles + 2 Hwy splices + 3-entry bundle!\n");
#else
    std::printf("  [OK] Production compile + 3-entry bundle verified under ASan!\n");
#endif
}

void test_bundle_fastjit_tailjump_and_retpair() {
    dct8::lexical_scope scope;
    CompileArena arena(scope);

    // Entry 1 (FastJit): returns PairI64(a + b, a - b)
    MachProgram p_pair(arena);
    p_pair.call_conv = CallConv::FastJit;
    p_pair.ret_kind = RetKind::PairI64;
    p_pair.num_params = 2;
    uint16_t pa = p_pair.new_vreg(false), pb = p_pair.new_vreg(false);
    p_pair.ret_pair(RetKind::PairI64, p_pair.bin_i64(MachOp::AddI64, pa, pb), p_pair.bin_i64(MachOp::SubI64, pa, pb));

    // Entry 2 (FastJit): returns F64Status(x * 2.5, 42)
    MachProgram p_fstat(arena);
    p_fstat.call_conv = CallConv::FastJit;
    p_fstat.ret_kind = RetKind::F64Status;
    p_fstat.num_params = 1;
    uint16_t px = p_fstat.new_vreg(true);
    p_fstat.ret_pair(RetKind::F64Status, p_fstat.bin_f64(MachOp::MulF64, px, p_fstat.imm_f64(2.5)), p_fstat.imm_i64(42));

    // Entry 3 (FastJit): 10-param sum (exercises incoming stack params on both ARM64 and x86_64!)
    MachProgram p_ten(arena);
    p_ten.call_conv = CallConv::FastJit;
    p_ten.num_params = 10;
    std::array<uint16_t, 10> t_params{};
    for (int k = 0; k < 10; ++k) t_params[size_t(k)] = p_ten.new_vreg(false);
    uint16_t t_acc = t_params[0];
    for (int k = 1; k < 10; ++k) {
        t_acc = p_ten.bin_i64(MachOp::AddI64, t_acc, t_params[size_t(k)]);
    }
    p_ten.emit(MachInst{.op = MachOp::RetI64, .lhs = t_acc});

    // Entry 5 (FastJit): returns PairF64(x + y, x - y) in (d0, d1) / (xmm0, xmm1)
    MachProgram p_fpair(arena);
    p_fpair.call_conv = CallConv::FastJit;
    p_fpair.ret_kind = RetKind::PairF64;
    p_fpair.num_params = 2;
    uint16_t fpx = p_fpair.new_vreg(true), fpy = p_fpair.new_vreg(true);
    p_fpair.ret_pair(RetKind::PairF64, p_fpair.bin_f64(MachOp::AddF64, fpx, fpy), p_fpair.bin_f64(MachOp::SubF64, fpx, fpy));

    // Entry 6 (FastJit): PairF64 register-swap edge case (returns (y, x) directly from (d0, d1)/(xmm0, xmm1))
    MachProgram p_fswap(arena);
    p_fswap.call_conv = CallConv::FastJit;
    p_fswap.ret_kind = RetKind::PairF64;
    p_fswap.num_params = 2;
    uint16_t fsx = p_fswap.new_vreg(true), fsy = p_fswap.new_vreg(true);
    p_fswap.ret_pair(RetKind::PairF64, fsy, fsx);

    // Entry 0 (NativeC): calls Entry 1 (PairI64), Entry 2 (F64Status), Entry 3 (10 args), and Entry 5 (PairF64)
    MachProgram p_entry(arena);
    p_entry.num_params = 3; // (int64_t a, int64_t b, double x)
    uint16_t ea = p_entry.new_vreg(false), eb = p_entry.new_vreg(false), ex = p_entry.new_vreg(true);
    uint16_t r_sum = p_entry.new_vreg(false), r_diff = p_entry.new_vreg(false);
    std::array<uint16_t, 2> a1 = {ea, eb};
    p_entry.emit_call_bundle(1, CallConv::FastJit, RetKind::PairI64, r_sum, r_diff, a1);

    uint16_t r_fval = p_entry.new_vreg(true), r_stat = p_entry.new_vreg(false);
    std::array<uint16_t, 1> a2 = {ex};
    p_entry.emit_call_bundle(2, CallConv::FastJit, RetKind::F64Status, r_fval, r_stat, a2);

    uint16_t r_ten = p_entry.new_vreg(false);
    std::array<uint16_t, 10> a3 = {
        p_entry.imm_i64(1), p_entry.imm_i64(2), p_entry.imm_i64(3), p_entry.imm_i64(4), p_entry.imm_i64(5),
        p_entry.imm_i64(6), p_entry.imm_i64(7), p_entry.imm_i64(8), p_entry.imm_i64(9), p_entry.imm_i64(10)
    };
    p_entry.emit_call_bundle(3, CallConv::FastJit, RetKind::I64, r_ten, kInvalidVReg, a3);

    uint16_t r_fpsum = p_entry.new_vreg(true), r_fpdiff = p_entry.new_vreg(true);
    std::array<uint16_t, 2> a5 = {ex, p_entry.imm_f64(1.5)};
    p_entry.emit_call_bundle(5, CallConv::FastJit, RetKind::PairF64, r_fpsum, r_fpdiff, a5);
    uint16_t fp_mix = p_entry.bin_f64(
        MachOp::AddF64,
        p_entry.bin_f64(MachOp::MulF64, r_fpsum, p_entry.imm_f64(4.0)),
        p_entry.bin_f64(MachOp::MulF64, r_fpdiff, p_entry.imm_f64(2.0)));

    uint16_t fi = p_entry.new_vreg(false), fpi = p_entry.new_vreg(false);
    p_entry.emit(MachInst{.op = MachOp::CvtF64ToI64, .dst = fi, .lhs = r_fval});
    p_entry.emit(MachInst{.op = MachOp::CvtF64ToI64, .dst = fpi, .lhs = fp_mix});
    uint16_t tot = p_entry.bin_i64(MachOp::AddI64, r_sum, r_diff);
    tot = p_entry.bin_i64(MachOp::AddI64, tot, fi);
    tot = p_entry.bin_i64(MachOp::AddI64, tot, r_stat);
    tot = p_entry.bin_i64(MachOp::AddI64, tot, r_ten);
    tot = p_entry.bin_i64(MachOp::AddI64, tot, fpi);
    p_entry.emit(MachInst{.op = MachOp::RetI64, .lhs = tot});

    // Entry 4 (NativeC): TailJumpBundleEntry directly into Entry 1 (PairI64)
    MachProgram p_tail(arena);
    p_tail.num_params = 2;
    uint16_t ta = p_tail.new_vreg(false), tb = p_tail.new_vreg(false);
    std::array<uint16_t, 2> targs = {ta, tb};
    p_tail.emit_tail_jump_bundle(1, CallConv::FastJit, targs);

    // Entry 7 (NativeC): TailJumpBundleEntry directly into Entry 5 (PairF64)
    MachProgram p_tail_fp(arena);
    p_tail_fp.num_params = 2;
    uint16_t tfx = p_tail_fp.new_vreg(true), tfy = p_tail_fp.new_vreg(true);
    std::array<uint16_t, 2> tfargs = {tfx, tfy};
    p_tail_fp.emit_tail_jump_bundle(5, CallConv::FastJit, tfargs);

    for (TargetArch arch : {TargetArch::ARM64, TargetArch::X86_64}) {
        for (const MachProgram* mp : {&p_entry, &p_pair, &p_fstat, &p_ten, &p_tail, &p_fpair, &p_fswap, &p_tail_fp}) {
            InspectArtifact ins;
            CompiledArtifact a = compile_mach_program(*mp, arch, &ins);
            check_no_nops(a, ins);
        }
    }

    const CompiledArtifact art0 = compile_mach_program(p_entry, host_arch(), nullptr);
    const CompiledArtifact art1 = compile_mach_program(p_pair, host_arch(), nullptr);
    const CompiledArtifact art2 = compile_mach_program(p_fstat, host_arch(), nullptr);
    const CompiledArtifact art3 = compile_mach_program(p_ten, host_arch(), nullptr);
    const CompiledArtifact art4 = compile_mach_program(p_tail, host_arch(), nullptr);
    const CompiledArtifact art5 = compile_mach_program(p_fpair, host_arch(), nullptr);
    const CompiledArtifact art6 = compile_mach_program(p_fswap, host_arch(), nullptr);
    const CompiledArtifact art7 = compile_mach_program(p_tail_fp, host_arch(), nullptr);

    // Reject OOB target_idx BEFORE writing any bytes (art0 references target_idx 1, 2, 3, 5!)
    {
        const CodeEntrySpec oob_specs[2] = {{&art0, "entry0"}, {&art1, "entry1"}};
        ExecutableCode bad = materialize(oob_specs);
        V16_CHECK(!bad.valid());
        V16_CHECK(bad.entry_count() == 0);
        V16_CHECK(!materialize(std::span<const CodeEntrySpec>{}).valid());
    }

    const CodeEntrySpec specs[8] = {
        {&art0, "bundle_entry"},   {&art1, "bundle_pair"},  {&art2, "bundle_fstat"},
        {&art3, "bundle_ten"},     {&art4, "bundle_tail"},  {&art5, "bundle_fpair"},
        {&art6, "bundle_fswap"},   {&art7, "bundle_tail_fp"},
    };
    ExecutableCode code = materialize(specs);
    V16_CHECK(code.valid());
    V16_CHECK(code.entry_count() == 8);
    V16_CHECK(code.entry_as<void*>(8) == nullptr);
    for (uint8_t i = 0; i < 8; ++i) {
        V16_CHECK((reinterpret_cast<uintptr_t>(code.entry_as<void*>(i)) & 63u) == 0);
    }

    using Entry0Fn = int64_t (*)(int64_t, int64_t, double);
    // (30+12) + (30-12) + int(4.0*2.5) + 42 + 55 + int((4.0+1.5)*4.0 + (4.0-1.5)*2.0) = 167 + 27 = 194
    V16_CHECK(code.entry_as<Entry0Fn>(0)(30, 12, 4.0) == 194);

    using TailPairFn = PairI64Ret (*)(int64_t, int64_t);
    const PairI64Ret pr = code.entry_as<TailPairFn>(4)(50, 13);
    V16_CHECK(pr.a == 63 && pr.b == 37);

    using PairF64Fn = PairF64Ret (*)(double, double);
    const PairF64Ret fp_sw = code.entry_as<PairF64Fn>(6)(3.25, -7.5);
    V16_CHECK(fp_sw.a == -7.5 && fp_sw.b == 3.25);
    const PairF64Ret fp_tl = code.entry_as<PairF64Fn>(7)(7.0, 2.5);
    V16_CHECK(fp_tl.a == 9.5 && fp_tl.b == 4.5);
    std::printf("  [OK] ExecutableCode bundle (8 entries, 64B-aligned, FastJit, TailJump, RetPair/PairF64, OOB rejection) passed!\n");
}

void test_tile_kernels_and_narrowing() {
    const auto& tk = tile_kernels();
    std::printf("  [OK] Highway TileKernelTable active SIMD target: %s\n", tk.target_name);

    // 1. Differential oracle for sum_i64_checked, sign_mag_or_i64, add_i64_checked, dot_i64_checked
    const std::vector<size_t> lens = {0, 1, 3, 7, 16, 33, 1024, 1025, 2500};
    for (size_t n : lens) {
        std::vector<int64_t> a(n), b(n), out_add(n);
        // i16 range (|v| <= 500)
        __int128 ref_sum = 0, ref_dot = 0;
        for (size_t i = 0; i < n; ++i) {
            a[i] = int64_t((i * 17u) % 901u) - 450;
            b[i] = int64_t((i * 31u) % 801u) - 400;
            ref_sum += a[i];
            ref_dot += __int128(a[i]) * __int128(b[i]);
        }
        V16_CHECK(tk.sign_mag_or_i64(a.data(), n) <= 0x3FFULL);
        int64_t got_sum = 0, got_dot = 0;
        V16_CHECK(tk.sum_i64_checked(a.data(), n, &got_sum) && got_sum == int64_t(ref_sum));
        V16_CHECK(tk.dot_i64_checked(a.data(), b.data(), n, &got_dot) && got_dot == int64_t(ref_dot));
        V16_CHECK(tk.add_i64_checked(out_add.data(), a.data(), b.data(), n));
        for (size_t i = 0; i < n; ++i) V16_CHECK(out_add[i] == a[i] + b[i]);

        // i32 range (|v| <= 10^6)
        ref_sum = 0; ref_dot = 0;
        for (size_t i = 0; i < n; ++i) {
            a[i] = (int64_t(i % 1000) - 500) * 1500;
            b[i] = (int64_t((i * 7) % 1000) - 500) * 1200;
            ref_sum += a[i];
            ref_dot += __int128(a[i]) * __int128(b[i]);
        }
        V16_CHECK(tk.sum_i64_checked(a.data(), n, &got_sum) && got_sum == int64_t(ref_sum));
        V16_CHECK(tk.dot_i64_checked(a.data(), b.data(), n, &got_dot) && got_dot == int64_t(ref_dot));
        V16_CHECK(tk.add_i64_checked(out_add.data(), a.data(), b.data(), n));
        for (size_t i = 0; i < n; ++i) V16_CHECK(out_add[i] == a[i] + b[i]);
    }

    // Overflow & boundary checks (MUST return false, never silently wrap!)
    {
        const int64_t ovf_pos[2] = {std::numeric_limits<int64_t>::max(), 1};
        const int64_t ovf_neg[2] = {std::numeric_limits<int64_t>::min(), -1};
        const int64_t ok_edge[3] = {std::numeric_limits<int64_t>::max(), -5, 5};
        int64_t s = 0;
        V16_CHECK(!tk.sum_i64_checked(ovf_pos, 2, &s));
        V16_CHECK(!tk.sum_i64_checked(ovf_neg, 2, &s));
        V16_CHECK(tk.sum_i64_checked(ok_edge, 3, &s) && s == std::numeric_limits<int64_t>::max());

        const int64_t add_a[2] = {std::numeric_limits<int64_t>::max(), 1};
        const int64_t add_b[2] = {1, 2};
        int64_t add_d[2] = {};
        V16_CHECK(!tk.add_i64_checked(add_d, add_a, add_b, 2));

        const int64_t dot_a[2] = {1LL << 40, 1};
        const int64_t dot_b[2] = {1LL << 40, 1};
        V16_CHECK(!tk.dot_i64_checked(dot_a, dot_b, 2, &s));

        const int64_t exact_i16[2] = {-32768, 32767};
        const int64_t beyond_i16[2] = {-32769, 32767};
        V16_CHECK(tk.sign_mag_or_i64(exact_i16, 2) == 0x7FFFULL);
        V16_CHECK(tk.sign_mag_or_i64(beyond_i16, 2) == 0xFFFFULL);
    }

    // 2. Language-neutral gather_typed_f64 across GIL-like (8, 16) and 3.15t-like (24, 32) layouts!
    {
        struct FakeGilFloat { uint64_t rc; uintptr_t tp; double val; };
        struct FakeFtFloat  { uint64_t pad[3]; uintptr_t tp; double val; };
        constexpr uintptr_t kTypeTag = 0xDEADBEEF1234ULL;
        constexpr size_t N = 17;
        FakeGilFloat g_objs[N]; FakeFtFloat ft_objs[N];
        void* g_ptrs[N]; void* ft_ptrs[N];
        double dst[N]{};
        for (size_t i = 0; i < N; ++i) {
            g_objs[i] = {1, kTypeTag, double(i) * 1.25 - 3.0};
            ft_objs[i] = {{0, 0, 0}, kTypeTag, double(i) * -2.5 + 7.0};
            g_ptrs[i] = &g_objs[i];
            ft_ptrs[i] = &ft_objs[i];
        }
        V16_CHECK(tk.gather_typed_f64(g_ptrs, offsetof(FakeGilFloat, tp), kTypeTag, offsetof(FakeGilFloat, val), dst, N));
        for (size_t i = 0; i < N; ++i) V16_CHECK(dst[i] == g_objs[i].val);
        V16_CHECK(tk.gather_typed_f64(ft_ptrs, offsetof(FakeFtFloat, tp), kTypeTag, offsetof(FakeFtFloat, val), dst, N));
        for (size_t i = 0; i < N; ++i) V16_CHECK(dst[i] == ft_objs[i].val);
        ft_objs[11].tp = kTypeTag + 1;
        V16_CHECK(!tk.gather_typed_f64(ft_ptrs, offsetof(FakeFtFloat, tp), kTypeTag, offsetof(FakeFtFloat, val), dst, N));
    }
    std::printf("  [OK] sum_i64_checked + i16/i32 narrowing + gather_typed_f64 passed!\n");
}

void test_multithread_wx_and_parallel_exec() {
    // 1. Concurrent W^X code materialization + execution (Linux memfd_create dual-mapping / macOS MAP_JIT)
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
        threads.emplace_back([&, t]() {
            while (!start.load(std::memory_order_acquire)) std::this_thread::yield();
            for (int iter = 0; iter < 32; ++iter) {
                V16_CHECK(shared_fn(200) == ref_sum);
                ExecutableCode fresh = mat1(art, "wx_concurrent");
                V16_CHECK(fresh.valid());
                V16_CHECK(fresh.entry_as<int64_t (*)(int64_t)>()(200) == ref_sum);
            }
            (void)t;
        });
    }
    start.store(true, std::memory_order_release);
    for (auto& th : threads) th.join();

    // 2. parallel_exec: submit_background_task + parallel_for_range
    std::atomic<int> bg_done{0};
    submit_background_task(+[](void* ctx) noexcept {
        static_cast<std::atomic<int>*>(ctx)->store(1, std::memory_order_release);
    }, &bg_done);
    while (bg_done.load(std::memory_order_acquire) == 0) std::this_thread::yield();

    constexpr size_t kRangeN = 32768;
    std::vector<uint32_t> hits(kRangeN, 0u);
    parallel_for_range(kRangeN, 1024, +[](void* ctx, unsigned, size_t first, size_t last) noexcept {
        auto* arr = static_cast<uint32_t*>(ctx);
        for (size_t i = first; i < last; ++i) arr[i] = uint32_t(i + 1);
    }, hits.data());
    for (size_t i = 0; i < kRangeN; ++i) V16_CHECK(hits[i] == uint32_t(i + 1));

    // 3. Deterministic contiguous chunk_id ordering & bitwise-exact FP reduction
    constexpr size_t DET_N = 65537u;
    constexpr size_t DET_GRAIN = 1024u;
    const unsigned max_chunks = parallel_max_chunks();
    const unsigned workers = parallel_worker_count();
    const size_t expected_chunks = (workers > 1u)
        ? std::min<size_t>(static_cast<size_t>(PARALLEL_CHUNKS_PER_WORKER) * workers, DET_N / DET_GRAIN)
        : 1u;
    V16_CHECK(expected_chunks <= max_chunks);

    uint64_t ref_bits = 0u;
    for (int trial = 0; trial < 12; ++trial) {
        struct DetCtx {
            std::vector<uint32_t> seen;
            std::vector<size_t> firsts;
            std::vector<size_t> lasts;
            std::vector<double> partials;
        };
        DetCtx dctx{
            std::vector<uint32_t>(max_chunks, 0u),
            std::vector<size_t>(max_chunks, 0u),
            std::vector<size_t>(max_chunks, 0u),
            std::vector<double>(max_chunks, 0.0),
        };
        parallel_for_range(
            DET_N, DET_GRAIN,
            +[](void* raw, unsigned chunk_id, size_t first, size_t last) noexcept {
                auto* d = static_cast<DetCtx*>(raw);
                V16_CHECK(chunk_id < d->seen.size());
                d->seen[chunk_id] += 1u;
                d->firsts[chunk_id] = first;
                d->lasts[chunk_id] = last;
                double acc = 0.0;
                for (size_t i = first; i < last; ++i) {
                    const double sign = (i & 1u) ? -1.0 : 1.0;
                    acc += sign / (static_cast<double>(i) + 1.125);
                }
                d->partials[chunk_id] = acc;
            },
            &dctx);

        size_t cursor = 0u;
        double total = 0.0;
        for (size_t c = 0u; c < expected_chunks; ++c) {
            V16_CHECK(dctx.seen[c] == 1u);
            V16_CHECK(dctx.firsts[c] == cursor);
            V16_CHECK(dctx.lasts[c] > dctx.firsts[c]);
            cursor = dctx.lasts[c];
            total += dctx.partials[c];
        }
        V16_CHECK(cursor == DET_N);
        for (size_t c = expected_chunks; c < max_chunks; ++c) V16_CHECK(dctx.seen[c] == 0u);
        const uint64_t bits = std::bit_cast<uint64_t>(total);
        if (trial == 0) ref_bits = bits;
        else V16_CHECK(bits == ref_bits);
    }

    // 4. Small-work (< MIN_PARALLEL_WORK) serial fallback
    {
        struct SerialCheckCtx {
            std::thread::id expected_tid;
            std::atomic<uint32_t> calls{0u};
            size_t got_first = 0u;
            size_t got_last = 0u;
            unsigned got_chunk = 999u;
        };
        constexpr size_t SMALL_N = MIN_PARALLEL_WORK - 1u;
        SerialCheckCtx sctx{std::this_thread::get_id()};
        parallel_for_range(
            SMALL_N, 1024u,
            +[](void* raw, unsigned chunk_id, size_t first, size_t last) noexcept {
                auto* s = static_cast<SerialCheckCtx*>(raw);
                V16_CHECK(std::this_thread::get_id() == s->expected_tid);
                s->calls.fetch_add(1u, std::memory_order_relaxed);
                s->got_chunk = chunk_id;
                s->got_first = first;
                s->got_last = last;
            },
            &sctx);
        V16_CHECK(sctx.calls.load() == 1u && sctx.got_chunk == 0u && sctx.got_first == 0u && sctx.got_last == SMALL_N);
    }

    // 5. Nested parallel_for_range serial fallback (both host thread & worker threads)
    {
        struct NestedCtx {
            std::atomic<uint32_t> outer_chunks{0u};
            std::atomic<uint32_t> bad_nested{0u};
        };
        NestedCtx nctx{};
        parallel_for_range(
            DET_N, DET_GRAIN,
            +[](void* raw, unsigned, size_t, size_t) noexcept {
                auto* n = static_cast<NestedCtx*>(raw);
                n->outer_chunks.fetch_add(1u, std::memory_order_relaxed);
                struct InnerCtx {
                    std::thread::id owner_tid;
                    uint32_t inner_calls = 0u;
                    bool ok = true;
                };
                InnerCtx ictx{std::this_thread::get_id()};
                parallel_for_range(
                    MIN_PARALLEL_WORK, 1024u,
                    +[](void* iraw, unsigned chunk_id, size_t first, size_t last) noexcept {
                        auto* in = static_cast<InnerCtx*>(iraw);
                        ++in->inner_calls;
                        if (std::this_thread::get_id() != in->owner_tid ||
                            chunk_id != 0u || first != 0u || last != MIN_PARALLEL_WORK) {
                            in->ok = false;
                        }
                    },
                    &ictx);
                if (!ictx.ok || ictx.inner_calls != 1u) {
                    n->bad_nested.fetch_add(1u, std::memory_order_relaxed);
                }
            },
            &nctx);
        V16_CHECK(nctx.outer_chunks.load() == expected_chunks);
        V16_CHECK(nctx.bad_nested.load() == 0u);
    }

    // 6. Active concurrent host thread (>1) & on_worker() serial fallback
    {
        std::atomic<bool> peer_ready{false};
        std::atomic<bool> peer_release{false};
        std::thread peer([&]() {
            ParallelActiveThreadGuard peer_guard;
            peer_ready.store(true, std::memory_order_release);
            while (!peer_release.load(std::memory_order_acquire)) std::this_thread::yield();
        });
        while (!peer_ready.load(std::memory_order_acquire)) std::this_thread::yield();

        struct OversubCtx {
            std::thread::id caller_tid;
            uint32_t calls = 0u;
            bool ok = true;
        };
        OversubCtx octx{std::this_thread::get_id()};
        parallel_for_range(
            DET_N, DET_GRAIN,
            +[](void* raw, unsigned chunk_id, size_t first, size_t last) noexcept {
                auto* o = static_cast<OversubCtx*>(raw);
                ++o->calls;
                if (std::this_thread::get_id() != o->caller_tid ||
                    chunk_id != 0u || first != 0u || last != DET_N) {
                    o->ok = false;
                }
            },
            &octx);
        peer_release.store(true, std::memory_order_release);
        peer.join();
        V16_CHECK(octx.ok && octx.calls == 1u);
    }
    {
        struct WorkerTaskCtx {
            std::atomic<int> done{0};
            std::atomic<bool> ok{false};
        };
        WorkerTaskCtx wctx{};
        submit_background_task(
            +[](void* raw) noexcept {
                auto* w = static_cast<WorkerTaskCtx*>(raw);
                struct InnerCtx {
                    std::thread::id worker_tid;
                    uint32_t calls = 0u;
                    bool ok = true;
                };
                InnerCtx ictx{std::this_thread::get_id()};
                parallel_for_range(
                    MIN_PARALLEL_WORK, 1024u,
                    +[](void* iraw, unsigned chunk_id, size_t first, size_t last) noexcept {
                        auto* in = static_cast<InnerCtx*>(iraw);
                        ++in->calls;
                        if (std::this_thread::get_id() != in->worker_tid ||
                            chunk_id != 0u || first != 0u || last != MIN_PARALLEL_WORK) {
                            in->ok = false;
                        }
                    },
                    &ictx);
                w->ok.store(ictx.ok && ictx.calls == 1u, std::memory_order_release);
                w->done.store(1, std::memory_order_release);
            },
            &wctx);
        while (wctx.done.load(std::memory_order_acquire) == 0) std::this_thread::yield();
        V16_CHECK(wctx.ok.load(std::memory_order_acquire));
    }

    std::printf("  [OK] Multi-threaded W^X stress + parallel_for_range (%zu elems, %zu deterministic chunks) passed!\n",
                kRangeN, expected_chunks);
}

} // namespace

int main() {
    std::printf("[test_substrate] Host=%s | Parallel=%s (workers=%u)\n",
                arch_name(host_arch()).data(), active_parallel_name(), parallel_worker_count());

    test_compile_arena_contracts();
    test_deterministic_oom_sweep();
    test_production_zero_malloc();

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
            // Verify Hot/Cold 2-pass layout on fp_prog (mid-IR cold block relocated to tail!)
            InspectArtifact fp_ins;
            CompiledArtifact fp_art = compile_mach_program(fp_prog, arch, &fp_ins);
            V16_CHECK(fp_art.hot_code_bytes > 0 && fp_art.hot_code_bytes < fp_art.code_size());

            // Verify R_TLS pinning: x19(19) on ARM64, rbx(3) (NOT r12!) on x86_64
            InspectArtifact v2_ins;
            CompiledArtifact v2_art = compile_mach_program(v2_prog, arch, &v2_ins);
            V16_CHECK(v2_art.ok());
            const uint8_t expected_tls = (arch == TargetArch::X86_64) ? 3u : 19u;
            V16_CHECK(v2_ins.reg_alloc[v2_prog.tls_vreg].phys_reg == expected_tls);
            V16_CHECK(!v2_ins.reg_alloc[v2_prog.tls_vreg].spilled);
            for (const auto& va : v2_ins.reg_alloc) {
                if (va.vreg != v2_prog.tls_vreg && !va.is_float && !va.spilled)
                    V16_CHECK(va.phys_reg != expected_tls);
            }
            if (arch == TargetArch::X86_64) {
                bool saw_bt = false, saw_compact_rbx = false;
                for (const auto& d : v2_ins.disasm) {
                    if (d.mnemonic == "bt") saw_bt = true;
                    // 4-byte `mov r64, [rbx + 64]` = 8 hex chars (disp8, no SIB!)
                    if (d.mnemonic == "mov r64,[m]" && d.hex_bytes.size() == 8) saw_compact_rbx = true;
                }
                V16_CHECK(saw_bt);
                V16_CHECK(saw_compact_rbx);
            }
            std::printf("  [OK] Symmetric %s backend verified across all v2 IR suites (0 nop, Hot/Cold, R_TLS=%s)\n",
                        arch_name(arch).data(), gpr_name(arch, expected_tls).data());
        }

        // Verify deterministic rejection of invalid IR before emission
        {
            MachProgram bad(arena);
            uint16_t r = bad.slot_addr(FrameSlot{});
            bad.emit(MachInst{.op = MachOp::RetI64, .lhs = r});
            CompiledArtifact bad_art = compile_mach_program(bad, host_arch(), nullptr);
            V16_CHECK(!bad_art.ok() && bad_art.error &&
                      std::string_view(bad_art.error).find("VERIFY_STACK_SLOT_OOB") != std::string_view::npos);

            MachProgram bad_sh(arena);
            uint16_t x = bad_sh.imm_i64(1);
            bad_sh.sh_imm(ShiftKind::Shl, x, 64);
            V16_CHECK(!compile_mach_program(bad_sh, host_arch(), nullptr).ok());
        }

        // Native execution on host_arch()
        {
            ExecutableCode e_loop = mat1(compile_mach_program(loop_prog, host_arch(), nullptr), "test_loop");
            V16_CHECK(e_loop.valid());
            int64_t ref_sum = 0;
            for (int64_t i = 0; i < 1000; ++i) ref_sum += (i * 3) ^ (i >> 1);
            V16_CHECK(e_loop.entry_as<int64_t (*)(int64_t)>()(1000) == ref_sum);

            ExecutableCode e_fp = mat1(compile_mach_program(fp_prog, host_arch(), nullptr), "test_fp");
            V16_CHECK(e_fp.valid());
            double arr[6] = {-4.0, 9.0, -16.0, 25.0, 1.0, 4.0};
            double ref[6]; std::memcpy(ref, arr, sizeof(arr));
            double racc = 0.25;
            for (int64_t i = 0; i < 6; ++i) {
                double fsq = std::sqrt(std::fabs(ref[i]));
                double fsn = std::sin(fsq);
                racc += (fsn > 0.0) ? fsn : fsq;
                ref[i] = racc;
                if (i == 2) racc += double(dummy_cold_helper(i, 6));
            }
            int64_t slots[2] = {7, 9};
            int64_t exp = int64_t(racc * 1000.0) + helper_six_args(1, 2, 3, 4, 5, slots);
            using FpFn = int64_t (*)(double*, int64_t, void*);
            int64_t got = e_fp.entry_as<FpFn>()(arr, 6, reinterpret_cast<void*>(&helper_six_args));
            V16_CHECK(got == exp);
            for (int i = 0; i < 6; ++i) V16_CHECK(std::abs(arr[i] - ref[i]) < 1e-12);

            ExecutableCode e_fib = mat1(compile_mach_program(fib_prog, host_arch(), nullptr), "test_fib");
            V16_CHECK(e_fib.valid());
            V16_CHECK(e_fib.entry_as<int64_t (*)(int64_t)>()(20) == 6765);

            // Execute v2 extensions natively!
            ExecutableCode e_v2 = mat1(compile_mach_program(v2_prog, host_arch(), nullptr), "test_v2_ext");
            V16_CHECK(e_v2.valid());
            uint8_t cards[64]{};
            uint16_t u16s[4] = {0x1111, 0xFFFF, 0x2222, 0x3333};
            int64_t atom_buf[16]{};
            atom_buf[1] = 1000;
            atom_buf[8] = 777; // byte offset +64 via R_TLS!
            const uint64_t test_val = (3ULL << 22) | (19ULL << 9) | (1ULL << 5);
            using V2Fn = int64_t (*)(uint8_t*, uint16_t*, int64_t*, uint64_t);
            const int64_t v2_got = e_v2.entry_as<V2Fn>()(cards, u16s, atom_buf, test_val);
            // 4 + 65535 + 16 + (-8) + 15 + 100 + 1000 + 777 + 3 = 67442
            V16_CHECK(v2_got == 67442);
            V16_CHECK(cards[19] == 1 && cards[3] == 0x5A);
            V16_CHECK(atom_buf[1] == 1007);

            // Execute 12-argument call (exercising stack args on both ARM64 & x86_64!)
            ExecutableCode e_12 = mat1(compile_mach_program(arg12_prog, host_arch(), nullptr), "test_12args");
            V16_CHECK(e_12.valid());
            const int64_t exp12 = helper_twelve_args(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1.5, 2.25);
            V16_CHECK(e_12.entry_as<int64_t (*)(void*)>()(reinterpret_cast<void*>(&helper_twelve_args)) == exp12);
            std::printf("  [OK] Native %s execution passed: loop=%lld, v2_ext=%lld, 12arg=%lld, fib(20)=6765\n",
                        arch_name(host_arch()).data(), (long long)ref_sum, (long long)v2_got, (long long)exp12);
        }
    }

    test_bundle_fastjit_tailjump_and_retpair();
    test_tile_kernels_and_narrowing();
    test_multithread_wx_and_parallel_exec();

    // Verify direct DCT8 lexical_arena scratch integration + Highway f64 dot
    {
        const auto& tk = tile_kernels();
        std::vector<double> a(kL1TileElems), b(kL1TileElems), c(kL1TileElems);
        for (size_t i = 0; i < kL1TileElems; ++i) { a[i] = double(i) * 0.5; b[i] = 2.0; }
        tk.scale_bias_f64(c.data(), a.data(), 3.0, 1.0, kL1TileElems);
        double s = tk.dot_f64(c.data(), b.data(), kL1TileElems);
        double ref = 0.0;
        for (size_t i = 0; i < kL1TileElems; ++i) ref += (double(i) * 0.5 * 3.0 + 1.0) * 2.0;
        V16_CHECK(std::abs(s - ref) < 1e-7);
        V16_CHECK(dct8::lexical_arena::cage_base() != 0 || !dct8::lexical_arena::in_cage(a.data()));
    }

    // Verify Highway Vector Copy-and-Patch Loop Synthesizer (ARM64 + X86_64 codegen & live fused execution)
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
        const auto w_x64_avx2 = HostSimdWitness::for_testing(
            SimdTier::Avx2, TargetArch::X86_64, 4, 2, true, 0, stencils::kTable_x86_64, nullptr, hw.primary_reduction_kernels);
        V16_CHECK(splice_vec_loop(arena, soft_clip, w_x64_avx2).ok());

        constexpr size_t N = 259;
        double x[N], out[N] = {};
        for (size_t i = 0; i < N; ++i) x[i] = (double(i) - 120.0) * 0.02;
        auto bcast = [](double v) { uint64_t u; std::memcpy(&u, &v, 8); return u; };
        const uint64_t tape_sc[6] = {
            bcast(0.15), reinterpret_cast<uintptr_t>(x), bcast(1.5),
            bcast(-1.0), bcast(1.0), reinterpret_cast<uintptr_t>(out)
        };
        const VecStep cov_red[] = {
            {VecOp::LoadF64, 1, 0, 0}, {VecOp::BcastF64, 2, 0, 0}, {VecOp::SubF64, 1, 1, 2},
            {VecOp::LoadF64, 2, 0, 0}, {VecOp::BcastF64, 3, 0, 0}, {VecOp::SubF64, 2, 2, 3},
            {VecOp::FmaF64, 0, 1, 2},
        };
        if (hw.can_splice_f64()) {
            ExecutableCode h_sc = mat1(splice_vec_loop(arena, soft_clip, host_arch()), "vec_soft_clip");
            V16_CHECK(h_sc.valid());
            const size_t vec_n = N & ~(hw.step_f64() - 1);
            h_sc.entry_as<VecLoopFn>()(intptr_t(vec_n * 8), tape_sc);
            for (size_t i = vec_n; i < N; ++i) out[i] = std::min(std::max(x[i] * 1.5 + 0.15, -1.0), 1.0);
            for (size_t i = 0; i < N; ++i) V16_CHECK(std::abs(out[i] - std::min(std::max(x[i] * 1.5 + 0.15, -1.0), 1.0)) < 1e-12);

            ExecutableCode h_red = mat1(splice_vec_reduce_f64(arena, cov_red, host_arch()), "vec_cov_red");
            V16_CHECK(h_red.valid());
            const uint64_t tape_red[4] = {
                reinterpret_cast<uintptr_t>(x), bcast(0.25), reinterpret_cast<uintptr_t>(out), bcast(-0.1)
            };
            double acc = h_red.entry_as<VecReduceF64Fn>()(intptr_t(vec_n * 8), tape_red, 5.0);
            for (size_t i = vec_n; i < N; ++i) acc += (x[i] - 0.25) * (out[i] - (-0.1));
            double ref_acc = 5.0;
            for (size_t i = 0; i < N; ++i) ref_acc += (x[i] - 0.25) * (out[i] - (-0.1));
            V16_CHECK(std::abs(acc - ref_acc) < 1e-9);

            for (uint8_t uf : {uint8_t(2), uint8_t(4), uint8_t(8)}) {
                const auto w_u = HostSimdWitness::for_testing(
                    hw.tier, host_arch(), 2, uf, false, 0, hw.primary_stencils, hw.large_buf_stencils, hw.primary_reduction_kernels);
                ExecutableCode hu = mat1(splice_vec_reduce_f64(arena, cov_red, w_u), "vec_cov_unroll");
                V16_CHECK(hu.valid());
                const size_t vn = N & ~(w_u.step_f64() - 1);
                double a_u = hu.entry_as<VecReduceF64Fn>()(intptr_t(vn * 8), tape_red, 5.0);
                for (size_t i = vn; i < N; ++i) a_u += (x[i] - 0.25) * (out[i] - (-0.1));
                V16_CHECK(std::abs(a_u - ref_acc) < 1e-9);
            }
        }

        const auto w_scalar = HostSimdWitness::for_testing(
            SimdTier::Scalar, host_arch(), 1, 1, false, 0, nullptr, nullptr, hw.primary_reduction_kernels);
        V16_CHECK(!w_scalar.can_splice_f64() && !splice_vec_loop(arena, soft_clip, w_scalar).ok());

        auto has_vzu = [](const CompiledArtifact& a) {
            const auto& b = a.raw_buffer;
            for (size_t i = 0; i + 3 <= b.size(); ++i)
                if (b[i] == 0xC5 && b[i + 1] == 0xF8 && b[i + 2] == 0x77) return true;
            return false;
        };
        const auto w_x64_vzu = HostSimdWitness::for_testing(
            SimdTier::Avx2, TargetArch::X86_64, 4, 2, true, 0, stencils::kTable_x86_64, nullptr, hw.primary_reduction_kernels);
        const auto w_x64_novzu = HostSimdWitness::for_testing(
            SimdTier::Avx2, TargetArch::X86_64, 4, 1, false, 0, stencils::kTable_x86_64, nullptr, hw.primary_reduction_kernels);
        V16_CHECK(has_vzu(splice_vec_loop(arena, soft_clip, w_x64_vzu)));
        V16_CHECK(!has_vzu(splice_vec_loop(arena, soft_clip, w_x64_novzu)));

        std::printf("  [OK] HostSimdWitness (%s, lanes=%u, unroll=%u, step=%zu) + Vector Copy-and-Patch passed!\n",
                    simd_tier_name(hw.tier).data(), hw.lanes_f64, hw.unroll_factor, hw.step_f64());
    }

    std::printf("[test_substrate] ALL PASSED!\n");
    return 0;
}
