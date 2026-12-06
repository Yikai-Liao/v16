#pragma once

// ============================================================================
// Unified64 Machine IR (`ARM64` & `X86_64` 100% Symmetric Contract, Zero Nop)
// ----------------------------------------------------------------------------
// Every `MachOp` lowers identically on ARM64 and x86_64 with exact per-call
// caller-saved register preservation and frame-pointer preservation.
// ============================================================================

#include "substrate/arch_traits.hpp"
#include "substrate/bedrock_hooks.hpp"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace fulmen::substrate {

enum class MachOp : uint8_t {
    MovImm64 = 0, LoadConstPool, LoadConstF64, MovReg, MovF64, StackSlotAddr,
    LoadI64, LoadU32, LoadS32, LoadU8, StoreI64, StoreI32, StoreU8, LoadF64, StoreF64,
    AddI64, SubI64, MulI64, AndI64, OrI64, XorI64, ShlI64, SarI64, NegI64, SelectI64,
    AddImmI64, SubImmI64, AddI64Ovf, SubI64Ovf, MulI64Ovf,
    CvtI64ToF64, CvtF64ToI64, BitcastF64ToI64, BitcastI64ToF64,
    AddF64, SubF64, MulF64, DivF64, NegF64, SqrtF64, AbsF64, SelectF64,
    CmpI64, CmpF64,
    Label, Jump, BranchZero, BranchNonZero, BranchCmpI64, BranchCmpImmI64, BranchCmpF64,
    CallConstPtrI64, CallRegI64, CallConstPtrF64, CallConstPtrBoxF64,
    CallSelfI64, CallSelfF64, RetI64, RetF64,
};

enum class CondCode : uint8_t { Eq = 0, Ne = 1, Lt = 2, Le = 3, Gt = 4, Ge = 5 };
constexpr uint16_t kInvalidVReg = 0xFFFF;

struct MachInst {
    MachOp op = MachOp::MovImm64;
    CondCode cond = CondCode::Eq;
    bool is_cold_call = false;
    uint8_t num_call_args = 0;
    uint16_t dst = kInvalidVReg;
    uint16_t lhs = kInvalidVReg;
    uint16_t rhs = kInvalidVReg;
    uint16_t fn_vreg = kInvalidVReg;
    std::array<uint16_t, 6> call_args{kInvalidVReg, kInvalidVReg, kInvalidVReg, kInvalidVReg, kInvalidVReg, kInvalidVReg};
    uint16_t target_label = 0;
    uint16_t const_idx = 0;
    int32_t imm32 = 0;
    int64_t imm64 = 0;
    uint32_t ssa_id = 0;
    uint32_t py_line = 0;
};

struct ConstPoolEntry { uint64_t raw_bits = 0; std::string sym_label; };

// Typed handle to frame-local scratch memory owned exclusively by `MachProgram`.
// Hides byte-offset layout, 8-byte alignment, and CPython's `PY_VECTORCALL_ARGUMENTS_OFFSET`
// `args[-1]` prefix word so callers never compute raw byte offsets or frame totals.
// Failure semantics: invalid or out-of-range `FrameSlot` access emits offset `-1`,
// rejected deterministically by `verify_mach_program` before code generation.
struct FrameSlot {
    static constexpr int32_t kGrowableArray = -2;
    int32_t offset = -1;
    uint32_t bytes = 0;
    constexpr bool valid() const noexcept { return offset >= 0 || offset == kGrowableArray; }
    constexpr uint32_t count_qwords() const noexcept { return bytes / 8u; }
};

class MachProgram {
    uint32_t fixed_bytes_ = 0;
    uint32_t array_qwords_ = 0;

public:
    uint8_t num_params = 0;
    uint16_t num_vregs = 0;
    uint16_t num_labels = 0;
    std::vector<bool> vreg_is_float;
    std::vector<ConstPoolEntry> const_pool;
    std::vector<MachInst> insts;

    uint32_t fixed_scratch_bytes() const noexcept { return (fixed_bytes_ + 7u) & ~7u; }
    uint32_t scratch_bytes() const noexcept { return fixed_scratch_bytes() + array_qwords_ * 8u; }

    int32_t resolve_slot_offset(int32_t sym_off) const noexcept {
        if (sym_off >= 0) {
            return (uint32_t(sym_off) + 8u <= fixed_scratch_bytes()) ? sym_off : -1;
        }
        if (sym_off <= FrameSlot::kGrowableArray) {
            const uint32_t idx = uint32_t(-(sym_off - FrameSlot::kGrowableArray));
            return (idx < array_qwords_) ? int32_t(fixed_scratch_bytes() + idx * 8u) : -1;
        }
        return -1;
    }

    FrameSlot alloc_slot(uint32_t bytes = 8, uint32_t align = 8) {
        const uint32_t a = (align < 8u) ? 8u : align;
        fixed_bytes_ = (fixed_bytes_ + a - 1u) & ~(a - 1u);
        FrameSlot s{int32_t(fixed_bytes_), (bytes + 7u) & ~7u};
        fixed_bytes_ += s.bytes;
        return s;
    }

    FrameSlot alloc_vectorcall_staging(uint32_t max_args = 8) {
        FrameSlot raw = alloc_slot((1u + max_args) * 8u, 8u);
        return FrameSlot{raw.offset + 8, max_args * 8u};
    }

    FrameSlot begin_slot_array() {
        return FrameSlot{FrameSlot::kGrowableArray, array_qwords_ * 8u};
    }

    uint32_t push_slot_array(FrameSlot& arr) {
        if (arr.offset != FrameSlot::kGrowableArray) std::abort();
        const uint32_t idx = array_qwords_++;
        arr.bytes = array_qwords_ * 8u;
        return idx;
    }

    void truncate_slot_array(FrameSlot& arr, uint32_t qwords) {
        if (arr.offset != FrameSlot::kGrowableArray) std::abort();
        array_qwords_ = qwords;
        arr.bytes = array_qwords_ * 8u;
    }

    uint16_t new_vreg(bool is_float = false) {
        uint16_t id = num_vregs++;
        vreg_is_float.push_back(is_float);
        return id;
    }
    uint16_t new_label() { return num_labels++; }

    uint16_t add_const_u64(uint64_t bits, std::string label) {
        for (size_t i = 0; i < const_pool.size(); ++i)
            if (const_pool[i].raw_bits == bits && const_pool[i].sym_label == label) return uint16_t(i);
        uint16_t id = uint16_t(const_pool.size());
        const_pool.push_back(ConstPoolEntry{bits, std::move(label)});
        return id;
    }
    uint16_t add_const_f64(double val, std::string label) {
        uint64_t bits = 0;
        std::memcpy(&bits, &val, sizeof(double));
        return add_const_u64(bits, std::move(label));
    }

    void emit(MachInst mi) { insts.push_back(mi); }
    uint16_t imm_i64(int64_t v, uint32_t line = 0, uint32_t sid = 0) {
        uint16_t r = new_vreg(false);
        if (v >= -65536 && v <= 65535)
            insts.push_back(MachInst{.op = MachOp::MovImm64, .dst = r, .imm64 = v, .ssa_id = sid, .py_line = line});
        else
            insts.push_back(MachInst{.op = MachOp::LoadConstPool, .dst = r, .const_idx = add_const_u64(uint64_t(v), "imm64"), .ssa_id = sid, .py_line = line});
        return r;
    }
    uint16_t imm_f64(double v, uint32_t line = 0, uint32_t sid = 0) {
        uint16_t r = new_vreg(true);
        insts.push_back(MachInst{.op = MachOp::LoadConstF64, .dst = r, .const_idx = add_const_f64(v, "f64"), .ssa_id = sid, .py_line = line});
        return r;
    }
    uint16_t ld_cp(uint16_t ci, uint32_t line = 0, uint32_t sid = 0) {
        uint16_t r = new_vreg(false);
        insts.push_back(MachInst{.op = MachOp::LoadConstPool, .dst = r, .const_idx = ci, .ssa_id = sid, .py_line = line});
        return r;
    }
    MachInst make_slot_addr_inst(uint16_t dst, FrameSlot s, uint32_t elem_idx = 0, uint32_t line = 0, uint32_t sid = 0) const {
        int32_t off = -1;
        if (s.offset >= 0 && (elem_idx + 1u) * 8u <= s.bytes) {
            off = s.offset + int32_t(elem_idx * 8u);
        } else if (s.offset == FrameSlot::kGrowableArray && elem_idx < array_qwords_) {
            off = FrameSlot::kGrowableArray - int32_t(elem_idx);
        }
        return MachInst{.op = MachOp::StackSlotAddr, .dst = dst, .imm32 = off, .ssa_id = sid, .py_line = line};
    }
    uint16_t slot_addr(FrameSlot s, uint32_t elem_idx = 0, uint32_t line = 0, uint32_t sid = 0) {
        uint16_t r = new_vreg(false);
        insts.push_back(make_slot_addr_inst(r, s, elem_idx, line, sid));
        return r;
    }
    void insert_before_label(uint16_t lbl, const std::vector<MachInst>& seq) {
        if (seq.empty()) return;
        for (auto it = insts.begin(); it != insts.end(); ++it) {
            if (it->op == MachOp::Label && it->target_label == lbl) {
                insts.insert(it, seq.begin(), seq.end());
                return;
            }
        }
        std::abort();
    }
    uint16_t ld_i64(uint16_t b, int32_t off, uint32_t line = 0, uint32_t sid = 0) {
        uint16_t r = new_vreg(false);
        insts.push_back(MachInst{.op = MachOp::LoadI64, .dst = r, .lhs = b, .imm32 = off, .ssa_id = sid, .py_line = line});
        return r;
    }
    uint16_t ld_f64(uint16_t b, int32_t off, uint32_t line = 0, uint32_t sid = 0) {
        uint16_t r = new_vreg(true);
        insts.push_back(MachInst{.op = MachOp::LoadF64, .dst = r, .lhs = b, .imm32 = off, .ssa_id = sid, .py_line = line});
        return r;
    }
    void st_i64(uint16_t b, int32_t off, uint16_t v, uint32_t line = 0, uint32_t sid = 0) {
        insts.push_back(MachInst{.op = MachOp::StoreI64, .lhs = b, .rhs = v, .imm32 = off, .ssa_id = sid, .py_line = line});
    }
    void st_f64(uint16_t b, int32_t off, uint16_t v, uint32_t line = 0, uint32_t sid = 0) {
        insts.push_back(MachInst{.op = MachOp::StoreF64, .lhs = b, .rhs = v, .imm32 = off, .ssa_id = sid, .py_line = line});
    }
    uint16_t bin_i64(MachOp op, uint16_t a, uint16_t b, uint32_t line = 0, uint32_t sid = 0) {
        uint16_t r = new_vreg(false);
        insts.push_back(MachInst{.op = op, .dst = r, .lhs = a, .rhs = b, .ssa_id = sid, .py_line = line});
        return r;
    }
    uint16_t add_imm(uint16_t a, int32_t imm, uint32_t line = 0, uint32_t sid = 0) {
        uint16_t r = new_vreg(false);
        insts.push_back(MachInst{.op = MachOp::AddImmI64, .dst = r, .lhs = a, .imm32 = imm, .ssa_id = sid, .py_line = line});
        return r;
    }
    uint16_t bin_f64(MachOp op, uint16_t a, uint16_t b, uint32_t line = 0, uint32_t sid = 0) {
        uint16_t r = new_vreg(true);
        insts.push_back(MachInst{.op = op, .dst = r, .lhs = a, .rhs = b, .ssa_id = sid, .py_line = line});
        return r;
    }
    void br_cmp(CondCode cc, uint16_t a, uint16_t b, uint16_t lbl, uint32_t line = 0, uint32_t sid = 0) {
        insts.push_back(MachInst{.op = MachOp::BranchCmpI64, .cond = cc, .lhs = a, .rhs = b, .target_label = lbl, .ssa_id = sid, .py_line = line});
    }
    void br_cmp_imm(CondCode cc, uint16_t a, int32_t imm, uint16_t lbl, uint32_t line = 0, uint32_t sid = 0) {
        insts.push_back(MachInst{.op = MachOp::BranchCmpImmI64, .cond = cc, .lhs = a, .target_label = lbl, .imm32 = imm, .ssa_id = sid, .py_line = line});
    }
    void br_fcmp(CondCode cc, uint16_t a, uint16_t b, uint16_t lbl, uint32_t line = 0, uint32_t sid = 0) {
        insts.push_back(MachInst{.op = MachOp::BranchCmpF64, .cond = cc, .lhs = a, .rhs = b, .target_label = lbl, .ssa_id = sid, .py_line = line});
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
