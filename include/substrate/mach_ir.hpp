#pragma once

#include "substrate/arch_traits.hpp"
#include "substrate/bedrock_hooks.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace fulmen::substrate {

enum class MachOp : uint8_t {
    Nop = 0, MovImm64, LoadConstPool, LoadConstF64, MovReg, MovF64,
    LoadI64, LoadU32, LoadS32, LoadU8, StoreI64, StoreI32, LoadF64, StoreF64,
    AddI64, SubI64, MulI64, AndI64, OrI64, XorI64, ShlI64, SarI64, NegI64, SelectI64,
    AddI64Ovf, SubI64Ovf, MulI64Ovf,
    CvtI64ToF64, CvtF64ToI64,
    AddF64, SubF64, MulF64, DivF64, NegF64, SqrtF64, AbsF64, SelectF64,
    CmpI64, CmpF64,
    Label, Jump, BranchZero, BranchNonZero, BranchCmpI64,
    CallConstPtrI64, CallConstPtrF64, RetI64,
};

enum class CondCode : uint8_t { Eq = 0, Ne = 1, Lt = 2, Le = 3, Gt = 4, Ge = 5 };
constexpr uint16_t kInvalidVReg = 0xFFFF;

struct MachInst {
    MachOp op = MachOp::Nop;
    CondCode cond = CondCode::Eq;
    bool is_cold_call = false;
    uint8_t num_call_args = 0;
    uint16_t dst = kInvalidVReg;
    uint16_t lhs = kInvalidVReg;
    uint16_t rhs = kInvalidVReg;
    uint16_t extra_arg2 = kInvalidVReg;
    uint16_t extra_arg3 = kInvalidVReg;
    uint16_t target_label = 0;
    uint16_t const_idx = 0;
    int32_t imm32 = 0;
    int64_t imm64 = 0;
    uint32_t ssa_id = 0;
    uint32_t py_line = 0;
};

struct ConstPoolEntry { uint64_t raw_bits = 0; std::string sym_label; };

struct MachProgram {
    uint8_t num_int_params = 0;
    uint16_t num_vregs = 0;
    uint16_t num_labels = 0;
    std::vector<bool> vreg_is_float;
    std::vector<ConstPoolEntry> const_pool;
    std::vector<MachInst> insts;

    uint16_t new_vreg(bool is_float = false) { uint16_t id = num_vregs++; vreg_is_float.push_back(is_float); return id; }
    uint16_t new_label() { return num_labels++; }

    uint16_t add_const_u64(uint64_t bits, std::string label) {
        for (size_t i = 0; i < const_pool.size(); ++i)
            if (const_pool[i].raw_bits == bits && const_pool[i].sym_label == label) return uint16_t(i);
        uint16_t id = uint16_t(const_pool.size());
        const_pool.push_back(ConstPoolEntry{bits, std::move(label)});
        return id;
    }
    uint16_t add_const_f64(double val, std::string label) {
        uint64_t bits = 0; __builtin_memcpy(&bits, &val, sizeof(double));
        return add_const_u64(bits, std::move(label));
    }

    void emit(MachInst mi) { insts.push_back(mi); }
    uint16_t imm_i64(int64_t v, uint32_t line = 0, uint32_t sid = 0) {
        uint16_t r = new_vreg(false);
        if (v >= -32768 && v <= 65535) insts.push_back(MachInst{.op = MachOp::MovImm64, .dst = r, .imm64 = v, .ssa_id = sid, .py_line = line});
        else insts.push_back(MachInst{.op = MachOp::LoadConstPool, .dst = r, .const_idx = add_const_u64(uint64_t(v), "imm64"), .ssa_id = sid, .py_line = line});
        return r;
    }
    uint16_t imm_f64(double v, uint32_t line = 0, uint32_t sid = 0) {
        uint16_t r = new_vreg(true);
        insts.push_back(MachInst{.op = MachOp::LoadConstF64, .dst = r, .const_idx = add_const_f64(v, "f64"), .ssa_id = sid, .py_line = line});
        return r;
    }
    uint16_t ld_cp(uint16_t ci, uint32_t line = 0, uint32_t sid = 0) {
        uint16_t r = new_vreg(false); insts.push_back(MachInst{.op = MachOp::LoadConstPool, .dst = r, .const_idx = ci, .ssa_id = sid, .py_line = line}); return r;
    }
    uint16_t ld_i64(uint16_t b, int32_t off, uint32_t line = 0, uint32_t sid = 0) {
        uint16_t r = new_vreg(false); insts.push_back(MachInst{.op = MachOp::LoadI64, .dst = r, .lhs = b, .imm32 = off, .ssa_id = sid, .py_line = line}); return r;
    }
    uint16_t ld_f64(uint16_t b, int32_t off, uint32_t line = 0, uint32_t sid = 0) {
        uint16_t r = new_vreg(true); insts.push_back(MachInst{.op = MachOp::LoadF64, .dst = r, .lhs = b, .imm32 = off, .ssa_id = sid, .py_line = line}); return r;
    }
    void st_i64(uint16_t b, int32_t off, uint16_t v, uint32_t line = 0, uint32_t sid = 0) {
        insts.push_back(MachInst{.op = MachOp::StoreI64, .lhs = b, .rhs = v, .imm32 = off, .ssa_id = sid, .py_line = line});
    }
    void st_f64(uint16_t b, int32_t off, uint16_t v, uint32_t line = 0, uint32_t sid = 0) {
        insts.push_back(MachInst{.op = MachOp::StoreF64, .lhs = b, .rhs = v, .imm32 = off, .ssa_id = sid, .py_line = line});
    }
    uint16_t bin_i64(MachOp op, uint16_t a, uint16_t b, uint32_t line = 0, uint32_t sid = 0) {
        uint16_t r = new_vreg(false); insts.push_back(MachInst{.op = op, .dst = r, .lhs = a, .rhs = b, .ssa_id = sid, .py_line = line}); return r;
    }
    uint16_t bin_f64(MachOp op, uint16_t a, uint16_t b, uint32_t line = 0, uint32_t sid = 0) {
        uint16_t r = new_vreg(true); insts.push_back(MachInst{.op = op, .dst = r, .lhs = a, .rhs = b, .ssa_id = sid, .py_line = line}); return r;
    }
    void br_cmp(CondCode cc, uint16_t a, uint16_t b, uint16_t lbl, uint32_t line = 0, uint32_t sid = 0) {
        insts.push_back(MachInst{.op = MachOp::BranchCmpI64, .cond = cc, .lhs = a, .rhs = b, .target_label = lbl, .ssa_id = sid, .py_line = line});
    }
    void mark(uint16_t lbl, uint32_t line = 0) { insts.push_back(MachInst{.op = MachOp::Label, .target_label = lbl, .py_line = line}); }
    void jmp(uint16_t lbl, uint32_t line = 0, uint32_t sid = 0) { insts.push_back(MachInst{.op = MachOp::Jump, .target_label = lbl, .ssa_id = sid, .py_line = line}); }
};

struct AsmLineRecord { uint32_t code_offset = 0, ssa_id = 0, py_line = 0; std::string hex_bytes, mnemonic; };
struct VRegAllocationInfo { uint16_t vreg = 0; bool is_float = false, spilled = false; uint8_t phys_reg = 0xFF; int32_t spill_offset = 0; uint32_t live_start = 0, live_end = 0; };

struct CompiledArtifact {
    TargetArch arch = TargetArch::ARM64;
    uint32_t const_pool_bytes = 0, entry_offset = 0;
    std::vector<uint8_t> raw_buffer;
    std::vector<VRegAllocationInfo> reg_alloc;
    std::vector<AsmLineRecord> disasm;
    std::string error;

    bool ok() const noexcept { return error.empty(); }
    const uint8_t* code_bytes() const noexcept { return raw_buffer.data() + entry_offset; }
    size_t code_size() const noexcept { return raw_buffer.size() - entry_offset; }
};

CompiledArtifact compile_mach_program(const MachProgram& prog, TargetArch arch, bool record_disasm = true);

} // namespace fulmen::substrate
