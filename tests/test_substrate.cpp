#include "substrate/bedrock_hooks.hpp"
#include "substrate/diag_ledger.hpp"
#include "substrate/executable_pool.hpp"
#include "substrate/hwy_kernels.hpp"
#include "substrate/mach_ir.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#define FULMEN_CHECK(expr)                                                                \
    do {                                                                                  \
        if (!(expr)) {                                                                    \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #expr); \
            std::abort();                                                                 \
        }                                                                                 \
    } while (0)

using namespace fulmen::substrate;

namespace {

extern "C" int64_t dummy_cold_helper(int64_t x, int64_t y) noexcept { return x * 10 + y; }

MachProgram build_loop_sum_program() {
    MachProgram p; p.num_int_params = 1;
    uint16_t v_n = p.new_vreg(false), v_acc = p.imm_i64(0), v_i = p.imm_i64(0), v_c1 = p.imm_i64(1), v_c3 = p.imm_i64(3);
    uint16_t l_top = p.new_label(), l_done = p.new_label(), l_ovf = p.new_label();

    p.mark(l_top);
    p.br_cmp(CondCode::Ge, v_i, v_n, l_done);
    uint16_t v_mul = p.new_vreg(false);
    p.emit(MachInst{.op = MachOp::MulI64Ovf, .dst = v_mul, .lhs = v_i, .rhs = v_c3, .target_label = l_ovf});
    uint16_t v_xor = p.bin_i64(MachOp::XorI64, v_mul, p.bin_i64(MachOp::SarI64, v_i, v_c1));
    p.emit(MachInst{.op = MachOp::AddI64Ovf, .dst = v_acc, .lhs = v_acc, .rhs = v_xor, .target_label = l_ovf});
    p.emit(MachInst{.op = MachOp::AddI64, .dst = v_i, .lhs = v_i, .rhs = v_c1});
    p.jmp(l_top);

    p.mark(l_done);
    p.emit(MachInst{.op = MachOp::RetI64, .lhs = v_acc});
    p.mark(l_ovf);
    p.emit(MachInst{.op = MachOp::RetI64, .lhs = p.imm_i64(-9999)});
    return p;
}

// Exercises ALL floating-point, conversion, conditional select, memory, libm & cold_call ops
// to verify 100% ARM64 <-> x86_64 symmetry with ZERO silent `nop` fallbacks!
MachProgram build_full_fp_and_cold_call_program() {
    MachProgram p; p.num_int_params = 2;
    uint16_t v_ptr = p.new_vreg(false), v_n = p.new_vreg(false);
    uint16_t v_acc = p.imm_f64(0.25), v_i = p.imm_i64(0), v_1 = p.imm_i64(1);
    uint16_t l_lp = p.new_label(), l_cold = p.new_label(), l_cont = p.new_label(), l_dn = p.new_label();
    uint16_t c_sin = p.add_const_u64(reinterpret_cast<uint64_t>(static_cast<double (*)(double)>(&std::sin)), "sin");
    uint16_t c_hlp = p.add_const_u64(reinterpret_cast<uint64_t>(&dummy_cold_helper), "cold_hlp");

    p.mark(l_lp);
    p.br_cmp(CondCode::Ge, v_i, v_n, l_dn);
    uint16_t off = p.bin_i64(MachOp::ShlI64, v_i, p.imm_i64(3));
    uint16_t ep = p.bin_i64(MachOp::AddI64, v_ptr, off);
    uint16_t fx = p.ld_f64(ep, 0);
    uint16_t fab = p.new_vreg(true); p.emit(MachInst{.op = MachOp::AbsF64, .dst = fab, .lhs = fx});
    uint16_t fsq = p.new_vreg(true); p.emit(MachInst{.op = MachOp::SqrtF64, .dst = fsq, .lhs = fab});
    uint16_t fsn = p.new_vreg(true); p.emit(MachInst{.op = MachOp::CallConstPtrF64, .num_call_args = 1, .dst = fsn, .lhs = fsq, .const_idx = c_sin});
    uint16_t cmp = p.new_vreg(false); p.emit(MachInst{.op = MachOp::CmpF64, .cond = CondCode::Gt, .dst = cmp, .lhs = fsn, .rhs = p.imm_f64(0.0)});
    uint16_t sel = p.new_vreg(true); p.emit(MachInst{.op = MachOp::SelectF64, .dst = sel, .lhs = fsn, .rhs = fsq, .extra_arg2 = cmp});
    v_acc = p.bin_f64(MachOp::AddF64, v_acc, sel);
    p.st_f64(ep, 0, v_acc);

    // Trigger cold_call on i == 2 to verify caller-saved GPR & FPR preservation!
    p.br_cmp(CondCode::Eq, v_i, p.imm_i64(2), l_cold);
    p.mark(l_cont);
    p.emit(MachInst{.op = MachOp::AddI64, .dst = v_i, .lhs = v_i, .rhs = v_1});
    p.jmp(l_lp);

    p.mark(l_cold);
    uint16_t hc = p.new_vreg(false);
    p.emit(MachInst{.op = MachOp::CallConstPtrI64, .is_cold_call = true, .num_call_args = 2, .dst = hc, .lhs = v_i, .rhs = v_n, .const_idx = c_hlp});
    uint16_t fhc = p.new_vreg(true); p.emit(MachInst{.op = MachOp::CvtI64ToF64, .dst = fhc, .lhs = hc});
    p.emit(MachInst{.op = MachOp::MovF64, .dst = v_acc, .lhs = p.bin_f64(MachOp::AddF64, v_acc, fhc)});
    p.jmp(l_cont);

    p.mark(l_dn);
    uint16_t out_i = p.new_vreg(false);
    p.emit(MachInst{.op = MachOp::CvtF64ToI64, .dst = out_i, .lhs = p.bin_f64(MachOp::MulF64, v_acc, p.imm_f64(1000.0))});
    p.emit(MachInst{.op = MachOp::RetI64, .lhs = out_i});
    return p;
}

} // namespace

int main() {
    std::printf("[test_substrate] Active Highway SIMD Target: %s | Local GC: %s\n",
                hwy_kernels::active_simd_target_name(), active_local_gc_name());

    MachProgram loop_prog = build_loop_sum_program();
    for (TargetArch arch : {TargetArch::ARM64, TargetArch::X86_64, TargetArch::RISCV64, TargetArch::LoongArch64}) {
        CompiledArtifact art = compile_mach_program(loop_prog, arch, true);
        FULMEN_CHECK(art.ok());
        FULMEN_CHECK(art.code_size() > 24);
        for (const auto& d : art.disasm) FULMEN_CHECK(d.mnemonic != "nop");
        std::printf("  [OK] Integer loop %s emitted %zu bytes (0 nop instructions)\n", arch_name(arch).data(), art.code_size());
    }

    // Verify 100% ARM64 & x86_64 symmetry on full FP + libm + cold_call IR, and explicit rejection on RV64/LA64!
    MachProgram fp_prog = build_full_fp_and_cold_call_program();
    for (TargetArch arch : {TargetArch::ARM64, TargetArch::X86_64}) {
        CompiledArtifact art = compile_mach_program(fp_prog, arch, true);
        FULMEN_CHECK(art.ok());
        for (const auto& d : art.disasm) FULMEN_CHECK(d.mnemonic != "nop");
        std::printf("  [OK] Symmetric FP+ColdCall %s emitted %zu bytes (%zu instructions, 0 nop shells)\n",
                    arch_name(arch).data(), art.code_size(), art.disasm.size());
    }
    for (TargetArch arch : {TargetArch::RISCV64, TargetArch::LoongArch64}) {
        CompiledArtifact art = compile_mach_program(fp_prog, arch, true);
        FULMEN_CHECK(!art.ok()); // Must reject explicitly, NEVER emit nop!
    }

    // Execute full FP + cold_call program natively on host_arch() and verify exact numerical result!
    {
        CompiledArtifact host_fp = compile_mach_program(fp_prog, host_arch(), false);
        ExecutableCodeHandle exec = materialize_executable(host_fp, "test_fp_cold");
        FULMEN_CHECK(exec.valid());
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
        int64_t got = exec.entry_as<int64_t (*)(double*, int64_t)>()(arr, 6);
        int64_t exp = int64_t(racc * 1000.0);
        FULMEN_CHECK(got == exp);
        for (int i = 0; i < 6; ++i) FULMEN_CHECK(std::abs(arr[i] - ref[i]) < 1e-12);
        std::printf("  [OK] Host %s FP + cold_call self-preservation exact match (%lld)\n", arch_name(host_arch()).data(), (long long)got);
    }

    std::printf("[test_substrate] ALL PASSED!\n");
    return 0;
}
