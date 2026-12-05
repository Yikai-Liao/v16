#include "substrate/bedrock_hooks.hpp"
#include "substrate/diag_ledger.hpp"
#include "substrate/executable_pool.hpp"
#include "substrate/mach_ir.hpp"
#include "substrate/tile_kernels.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <thread>

#define FULMEN_CHECK(expr)                                                                \
    do {                                                                                  \
        if (!(expr)) {                                                                    \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #expr); \
            std::abort();                                                                 \
        }                                                                                 \
    } while (0)

using namespace fulmen::substrate;

namespace {

extern "C" int64_t helper_six_args(int64_t a0, int64_t a1, int64_t a2, int64_t a3, int64_t a4, const int64_t* slot_ptr) noexcept {
    return a0 + a1 * 2 + a2 * 3 + a3 * 4 + a4 * 5 + slot_ptr[0] * 10 + slot_ptr[1] * 20;
}

extern "C" int64_t dummy_cold_helper(int64_t x, int64_t y) noexcept { return x * 10 + y; }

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
    p.mark(l_ovf);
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
    uint16_t ep = p.bin_i64(MachOp::AddI64, v_ptr, p.bin_i64(MachOp::ShlI64, v_i, p.imm_i64(3)));
    uint16_t fx = p.ld_f64(ep, 0);
    uint16_t fab = p.new_vreg(true); p.emit(MachInst{.op = MachOp::AbsF64, .dst = fab, .lhs = fx});
    uint16_t fsq = p.new_vreg(true); p.emit(MachInst{.op = MachOp::SqrtF64, .dst = fsq, .lhs = fab});
    uint16_t fsn = p.new_vreg(true);
    p.emit(MachInst{.op = MachOp::CallConstPtrF64, .num_call_args = 1, .dst = fsn, .call_args = {fsq}, .const_idx = c_sin});
    uint16_t cmp = p.new_vreg(false); p.emit(MachInst{.op = MachOp::CmpF64, .cond = CondCode::Gt, .dst = cmp, .lhs = fsn, .rhs = p.imm_f64(0.0)});
    uint16_t sel = p.new_vreg(true); p.emit(MachInst{.op = MachOp::SelectF64, .dst = sel, .lhs = fsn, .rhs = fsq, .fn_vreg = cmp});
    uint16_t nacc = p.bin_f64(MachOp::AddF64, v_acc, sel);
    p.emit(MachInst{.op = MachOp::MovF64, .dst = v_acc, .lhs = nacc});
    p.st_f64(ep, 0, v_acc);

    p.br_cmp_imm(CondCode::Eq, v_i, 2, l_cold);
    p.mark(l_cont);
    p.emit(MachInst{.op = MachOp::AddImmI64, .dst = v_i, .lhs = v_i, .imm32 = 1});
    p.jmp(l_lp);

    p.mark(l_cold);
    uint16_t hc = p.new_vreg(false);
    p.emit(MachInst{.op = MachOp::CallConstPtrI64, .is_cold_call = true, .num_call_args = 2, .dst = hc, .call_args = {v_i, v_n}, .const_idx = c_hlp});
    uint16_t fhc = p.new_vreg(true); p.emit(MachInst{.op = MachOp::CvtI64ToF64, .dst = fhc, .lhs = hc});
    uint16_t cacc = p.bin_f64(MachOp::AddF64, v_acc, fhc);
    p.emit(MachInst{.op = MachOp::MovF64, .dst = v_acc, .lhs = cacc});
    p.jmp(l_cont);

    p.mark(l_dn);
    // Test FrameSlot + 6-argument CallRegI64
    uint16_t sl = p.slot_addr(slot_pair, 0);
    p.st_i64(sl, 0, p.imm_i64(7));
    p.st_i64(sl, 8, p.imm_i64(9));
    uint16_t six = p.new_vreg(false);
    p.emit(MachInst{.op = MachOp::CallRegI64, .num_call_args = 6, .dst = six, .fn_vreg = v_fn,
                    .call_args = {p.imm_i64(1), p.imm_i64(2), p.imm_i64(3), p.imm_i64(4), p.imm_i64(5), sl}});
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
    p.emit(MachInst{.op = MachOp::CallSelfI64, .num_call_args = 1, .dst = r1, .call_args = {p.add_imm(v_n, -1)}});
    p.emit(MachInst{.op = MachOp::CallSelfI64, .num_call_args = 1, .dst = r2, .call_args = {p.add_imm(v_n, -2)}});
    p.emit(MachInst{.op = MachOp::RetI64, .lhs = p.bin_i64(MachOp::AddI64, r1, r2)});
    return p;
}

} // namespace

int main() {
    std::printf("[test_substrate] Host=%s | LocalGC=%s | Parallel=%s (workers=%u)\n",
                arch_name(host_arch()).data(), active_local_gc_name(), active_parallel_name(), parallel_worker_count());

    MachProgram loop_prog = build_loop_sum_program();
    MachProgram fp_prog = build_full_fp_cold_and_6arg_program();
    MachProgram fib_prog = build_recursive_fib_program();

    for (TargetArch arch : {TargetArch::ARM64, TargetArch::X86_64}) {
        for (const MachProgram* mp : {&loop_prog, &fp_prog, &fib_prog}) {
            CompiledArtifact art = compile_mach_program(*mp, arch, true);
            FULMEN_CHECK(art.ok());
            FULMEN_CHECK(art.code_size() > 24);
            for (const auto& d : art.disasm) FULMEN_CHECK(d.mnemonic != "nop");
        }
        std::printf("  [OK] Symmetric %s backend verified across all IR suites (0 nop instructions)\n", arch_name(arch).data());
    }

    // Verify MachProgram FrameSlot out-of-bounds rejection before emission
    {
        MachProgram bad;
        bad.num_params = 0;
        uint16_t r = bad.slot_addr(FrameSlot{}); // unallocated slot -> offset -1
        bad.emit(MachInst{.op = MachOp::RetI64, .lhs = r});
        CompiledArtifact bad_art = compile_mach_program(bad, host_arch(), false);
        FULMEN_CHECK(!bad_art.ok() && bad_art.error.find("VERIFY_STACK_SLOT_OOB") != std::string::npos);
    }

    // Execute all 3 programs natively on host_arch() (tested on BOTH arm64 AND arch -x86_64!)
    {
        ExecutableCodeHandle e_loop = materialize_executable(compile_mach_program(loop_prog, host_arch(), false), "test_loop");
        FULMEN_CHECK(e_loop.valid());
        int64_t ref_sum = 0;
        for (int64_t i = 0; i < 1000; ++i) ref_sum += (i * 3) ^ (i >> 1);
        FULMEN_CHECK(e_loop.entry_as<int64_t (*)(int64_t)>()(1000) == ref_sum);

        ExecutableCodeHandle e_fp = materialize_executable(compile_mach_program(fp_prog, host_arch(), false), "test_fp");
        FULMEN_CHECK(e_fp.valid());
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
        FULMEN_CHECK(got == exp);
        for (int i = 0; i < 6; ++i) FULMEN_CHECK(std::abs(arr[i] - ref[i]) < 1e-12);

        ExecutableCodeHandle e_fib = materialize_executable(compile_mach_program(fib_prog, host_arch(), false), "test_fib");
        FULMEN_CHECK(e_fib.valid());
        FULMEN_CHECK(e_fib.entry_as<int64_t (*)(int64_t)>()(20) == 6765);
        std::printf("  [OK] Native %s execution passed: loop=%lld, fp+6arg=%lld, recursive_fib(20)=6765\n",
                    arch_name(host_arch()).data(), (long long)ref_sum, (long long)got);
    }

    // Verify L1-Tiled Highway Primitive Table + PulseGC lexical_region + unipar background task dispatch
    {
        const auto& tk = tile_kernels();
        std::printf("  [OK] Highway TileKernelTable active SIMD target: %s\n", tk.target_name);
        uint64_t m = fulmen_local_enter();
        auto* a = static_cast<double*>(fulmen_local_alloc(kL1TileElems * sizeof(double)));
        auto* b = static_cast<double*>(fulmen_local_alloc(kL1TileElems * sizeof(double)));
        auto* c = static_cast<double*>(fulmen_local_alloc(kL1TileElems * sizeof(double)));
        for (size_t i = 0; i < kL1TileElems; ++i) { a[i] = double(i) * 0.5; b[i] = 2.0; }
        tk.scale_bias_f64(c, a, 3.0, 1.0, kL1TileElems);
        double s = tk.dot_f64(c, b, kL1TileElems);
        double ref = 0.0;
        for (size_t i = 0; i < kL1TileElems; ++i) ref += (double(i) * 0.5 * 3.0 + 1.0) * 2.0;
        FULMEN_CHECK(std::abs(s - ref) < 1e-7);
        fulmen_local_leave(m);

        std::atomic<int> done{0};
        submit_background_task(+[](void* ctx) noexcept {
            static_cast<std::atomic<int>*>(ctx)->store(1, std::memory_order_release);
        }, &done);
        while (done.load(std::memory_order_acquire) == 0) std::this_thread::yield();
    }

    std::printf("[test_substrate] ALL PASSED!\n");
    return 0;
}
