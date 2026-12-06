#include "substrate/diag_ledger.hpp"
#include "substrate/executable_pool.hpp"
#include "substrate/hwy_splice.hpp"
#include "substrate/hwy_stencils_gen.hpp"
#include "substrate/mach_ir.hpp"
#include "substrate/parallel_exec.hpp"
#include "substrate/simd_witness.hpp"

#if defined(V16_HAS_DCT8)
#include <dct8/lexical_arena.hpp>
#endif

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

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

void check_no_nops(const CompiledArtifact& art) {
    V16_CHECK(art.ok());
    for (const auto& d : art.disasm) {
        V16_CHECK(d.mnemonic != "nop");
    }
}

MachProgram build_loop_sum_program() {
    MachProgram p;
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

MachProgram build_full_fp_cold_and_6arg_program() {
    MachProgram p;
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

MachProgram build_recursive_fib_program() {
    MachProgram p;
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
MachProgram build_v2_extensions_program() {
    MachProgram p;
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

MachProgram build_twelve_arg_caller() {
    MachProgram p;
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

void test_bundle_fastjit_tailjump_and_retpair() {
    // Entry 1 (FastJit): returns PairI64(a + b, a - b)
    MachProgram p_pair;
    p_pair.call_conv = CallConv::FastJit;
    p_pair.ret_kind = RetKind::PairI64;
    p_pair.num_params = 2;
    uint16_t pa = p_pair.new_vreg(false), pb = p_pair.new_vreg(false);
    p_pair.ret_pair(RetKind::PairI64, p_pair.bin_i64(MachOp::AddI64, pa, pb), p_pair.bin_i64(MachOp::SubI64, pa, pb));

    // Entry 2 (FastJit): returns F64Status(x * 2.5, 42)
    MachProgram p_fstat;
    p_fstat.call_conv = CallConv::FastJit;
    p_fstat.ret_kind = RetKind::F64Status;
    p_fstat.num_params = 1;
    uint16_t px = p_fstat.new_vreg(true);
    p_fstat.ret_pair(RetKind::F64Status, p_fstat.bin_f64(MachOp::MulF64, px, p_fstat.imm_f64(2.5)), p_fstat.imm_i64(42));

    // Entry 3 (FastJit): 10-param sum (exercises incoming stack params on both ARM64 and x86_64!)
    MachProgram p_ten;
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
    MachProgram p_fpair;
    p_fpair.call_conv = CallConv::FastJit;
    p_fpair.ret_kind = RetKind::PairF64;
    p_fpair.num_params = 2;
    uint16_t fpx = p_fpair.new_vreg(true), fpy = p_fpair.new_vreg(true);
    p_fpair.ret_pair(RetKind::PairF64, p_fpair.bin_f64(MachOp::AddF64, fpx, fpy), p_fpair.bin_f64(MachOp::SubF64, fpx, fpy));

    // Entry 6 (FastJit): PairF64 register-swap edge case (returns (y, x) directly from (d0, d1)/(xmm0, xmm1))
    MachProgram p_fswap;
    p_fswap.call_conv = CallConv::FastJit;
    p_fswap.ret_kind = RetKind::PairF64;
    p_fswap.num_params = 2;
    uint16_t fsx = p_fswap.new_vreg(true), fsy = p_fswap.new_vreg(true);
    p_fswap.ret_pair(RetKind::PairF64, fsy, fsx);

    // Entry 0 (NativeC): calls Entry 1 (PairI64), Entry 2 (F64Status), Entry 3 (10 args), and Entry 5 (PairF64)
    MachProgram p_entry;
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
    MachProgram p_tail;
    p_tail.num_params = 2;
    uint16_t ta = p_tail.new_vreg(false), tb = p_tail.new_vreg(false);
    std::array<uint16_t, 2> targs = {ta, tb};
    p_tail.emit_tail_jump_bundle(1, CallConv::FastJit, targs);

    // Entry 7 (NativeC): TailJumpBundleEntry directly into Entry 5 (PairF64)
    MachProgram p_tail_fp;
    p_tail_fp.num_params = 2;
    uint16_t tfx = p_tail_fp.new_vreg(true), tfy = p_tail_fp.new_vreg(true);
    std::array<uint16_t, 2> tfargs = {tfx, tfy};
    p_tail_fp.emit_tail_jump_bundle(5, CallConv::FastJit, tfargs);

    for (TargetArch arch : {TargetArch::ARM64, TargetArch::X86_64}) {
        check_no_nops(compile_mach_program(p_entry, arch, true));
        check_no_nops(compile_mach_program(p_pair, arch, true));
        check_no_nops(compile_mach_program(p_fstat, arch, true));
        check_no_nops(compile_mach_program(p_ten, arch, true));
        check_no_nops(compile_mach_program(p_tail, arch, true));
        check_no_nops(compile_mach_program(p_fpair, arch, true));
        check_no_nops(compile_mach_program(p_fswap, arch, true));
        check_no_nops(compile_mach_program(p_tail_fp, arch, true));
    }

    const CompiledArtifact art0 = compile_mach_program(p_entry, host_arch(), false);
    const CompiledArtifact art1 = compile_mach_program(p_pair, host_arch(), false);
    const CompiledArtifact art2 = compile_mach_program(p_fstat, host_arch(), false);
    const CompiledArtifact art3 = compile_mach_program(p_ten, host_arch(), false);
    const CompiledArtifact art4 = compile_mach_program(p_tail, host_arch(), false);
    const CompiledArtifact art5 = compile_mach_program(p_fpair, host_arch(), false);
    const CompiledArtifact art6 = compile_mach_program(p_fswap, host_arch(), false);
    const CompiledArtifact art7 = compile_mach_program(p_tail_fp, host_arch(), false);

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
    MachProgram prog = build_loop_sum_program();
    const CompiledArtifact art = compile_mach_program(prog, host_arch(), false);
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
    std::printf("  [OK] Multi-threaded W^X stress + parallel_for_range (%zu elems) passed!\n", kRangeN);
}

} // namespace

int main() {
    std::printf("[test_substrate] Host=%s | Parallel=%s (workers=%u)\n",
                arch_name(host_arch()).data(), active_parallel_name(), parallel_worker_count());

    MachProgram loop_prog = build_loop_sum_program();
    MachProgram fp_prog = build_full_fp_cold_and_6arg_program();
    MachProgram fib_prog = build_recursive_fib_program();
    MachProgram v2_prog = build_v2_extensions_program();
    MachProgram arg12_prog = build_twelve_arg_caller();

    for (TargetArch arch : {TargetArch::ARM64, TargetArch::X86_64}) {
        for (const MachProgram* mp : {&loop_prog, &fp_prog, &fib_prog, &v2_prog, &arg12_prog}) {
            CompiledArtifact art = compile_mach_program(*mp, arch, true);
            check_no_nops(art);
            V16_CHECK(art.code_size() > 24);
        }
        // Verify Hot/Cold 2-pass layout on fp_prog (mid-IR cold block relocated to tail!)
        CompiledArtifact fp_art = compile_mach_program(fp_prog, arch, true);
        V16_CHECK(fp_art.hot_code_bytes > 0 && fp_art.hot_code_bytes < fp_art.code_size());

        // Verify R_TLS pinning: x19(19) on ARM64, rbx(3) (NOT r12!) on x86_64
        CompiledArtifact v2_art = compile_mach_program(v2_prog, arch, true);
        const uint8_t expected_tls = (arch == TargetArch::X86_64) ? 3u : 19u;
        V16_CHECK(v2_art.reg_alloc[v2_prog.tls_vreg].phys_reg == expected_tls);
        V16_CHECK(!v2_art.reg_alloc[v2_prog.tls_vreg].spilled);
        for (const auto& va : v2_art.reg_alloc) {
            if (va.vreg != v2_prog.tls_vreg && !va.is_float && !va.spilled)
                V16_CHECK(va.phys_reg != expected_tls);
        }
        if (arch == TargetArch::X86_64) {
            bool saw_bt = false, saw_compact_rbx = false;
            for (const auto& d : v2_art.disasm) {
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
        MachProgram bad;
        uint16_t r = bad.slot_addr(FrameSlot{});
        bad.emit(MachInst{.op = MachOp::RetI64, .lhs = r});
        CompiledArtifact bad_art = compile_mach_program(bad, host_arch(), false);
        V16_CHECK(!bad_art.ok() && bad_art.error.find("VERIFY_STACK_SLOT_OOB") != std::string::npos);

        MachProgram bad_sh;
        uint16_t x = bad_sh.imm_i64(1);
        bad_sh.sh_imm(ShiftKind::Shl, x, 64);
        V16_CHECK(!compile_mach_program(bad_sh, host_arch(), false).ok());
    }

    // Native execution on host_arch()
    {
        ExecutableCode e_loop = mat1(compile_mach_program(loop_prog, host_arch(), false), "test_loop");
        V16_CHECK(e_loop.valid());
        int64_t ref_sum = 0;
        for (int64_t i = 0; i < 1000; ++i) ref_sum += (i * 3) ^ (i >> 1);
        V16_CHECK(e_loop.entry_as<int64_t (*)(int64_t)>()(1000) == ref_sum);

        ExecutableCode e_fp = mat1(compile_mach_program(fp_prog, host_arch(), false), "test_fp");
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

        ExecutableCode e_fib = mat1(compile_mach_program(fib_prog, host_arch(), false), "test_fib");
        V16_CHECK(e_fib.valid());
        V16_CHECK(e_fib.entry_as<int64_t (*)(int64_t)>()(20) == 6765);

        // Execute v2 extensions natively!
        ExecutableCode e_v2 = mat1(compile_mach_program(v2_prog, host_arch(), false), "test_v2_ext");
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
        ExecutableCode e_12 = mat1(compile_mach_program(arg12_prog, host_arch(), false), "test_12args");
        V16_CHECK(e_12.valid());
        const int64_t exp12 = helper_twelve_args(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1.5, 2.25);
        V16_CHECK(e_12.entry_as<int64_t (*)(void*)>()(reinterpret_cast<void*>(&helper_twelve_args)) == exp12);
        std::printf("  [OK] Native %s execution passed: loop=%lld, v2_ext=%lld, 12arg=%lld, fib(20)=6765\n",
                    arch_name(host_arch()).data(), (long long)ref_sum, (long long)v2_got, (long long)exp12);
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
#if defined(V16_HAS_DCT8)
        V16_CHECK(dct8::lexical_arena::cage_base() != 0 || !dct8::lexical_arena::in_cage(a.data()));
#endif
    }

    // Verify Highway Vector Copy-and-Patch Loop Synthesizer (ARM64 + X86_64 codegen & live fused execution)
    {
        const VecStep soft_clip[] = {
            {VecOp::BcastF64, 0, 0, 0}, {VecOp::LoadF64, 1, 0, 0}, {VecOp::BcastF64, 2, 0, 0},
            {VecOp::FmaF64, 0, 1, 2},   {VecOp::BcastF64, 1, 0, 0}, {VecOp::MaxF64, 0, 0, 1},
            {VecOp::BcastF64, 1, 0, 0}, {VecOp::MinF64, 0, 0, 1},  {VecOp::StoreF64, 0, 0, 0},
        };
        const auto& hw = host_simd_witness();
        V16_CHECK(splice_vec_loop(soft_clip, TargetArch::ARM64).ok());
        const auto w_x64_avx2 = HostSimdWitness::for_testing(
            SimdTier::Avx2, TargetArch::X86_64, 4, 2, true, 0, stencils::kTable_x86_64, nullptr, hw.primary_reduction_kernels);
        V16_CHECK(splice_vec_loop(soft_clip, w_x64_avx2).ok());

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
            ExecutableCode h_sc = mat1(splice_vec_loop(soft_clip, host_arch()), "vec_soft_clip");
            V16_CHECK(h_sc.valid());
            const size_t vec_n = N & ~(hw.step_f64() - 1);
            h_sc.entry_as<VecLoopFn>()(intptr_t(vec_n * 8), tape_sc);
            for (size_t i = vec_n; i < N; ++i) out[i] = std::min(std::max(x[i] * 1.5 + 0.15, -1.0), 1.0);
            for (size_t i = 0; i < N; ++i) V16_CHECK(std::abs(out[i] - std::min(std::max(x[i] * 1.5 + 0.15, -1.0), 1.0)) < 1e-12);

            ExecutableCode h_red = mat1(splice_vec_reduce_f64(cov_red, host_arch()), "vec_cov_red");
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
                ExecutableCode hu = mat1(splice_vec_reduce_f64(cov_red, w_u), "vec_cov_unroll");
                V16_CHECK(hu.valid());
                const size_t vn = N & ~(w_u.step_f64() - 1);
                double a_u = hu.entry_as<VecReduceF64Fn>()(intptr_t(vn * 8), tape_red, 5.0);
                for (size_t i = vn; i < N; ++i) a_u += (x[i] - 0.25) * (out[i] - (-0.1));
                V16_CHECK(std::abs(a_u - ref_acc) < 1e-9);
            }
        }

        const auto w_scalar = HostSimdWitness::for_testing(
            SimdTier::Scalar, host_arch(), 1, 1, false, 0, nullptr, nullptr, hw.primary_reduction_kernels);
        V16_CHECK(!w_scalar.can_splice_f64() && !splice_vec_loop(soft_clip, w_scalar).ok());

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
        V16_CHECK(has_vzu(splice_vec_loop(soft_clip, w_x64_vzu)));
        V16_CHECK(!has_vzu(splice_vec_loop(soft_clip, w_x64_novzu)));

        std::printf("  [OK] HostSimdWitness (%s, lanes=%u, unroll=%u, step=%zu) + Vector Copy-and-Patch passed!\n",
                    simd_tier_name(hw.tier).data(), hw.lanes_f64, hw.unroll_factor, hw.step_f64());
    }

    std::printf("[test_substrate] ALL PASSED!\n");
    return 0;
}
