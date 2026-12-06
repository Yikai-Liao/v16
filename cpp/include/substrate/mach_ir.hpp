// SPDX-License-Identifier: MIT
#pragma once

// ============================================================================
// Unified64 Machine IR (`ARM64` & `X86_64` 100% Symmetric Contract, Zero Nop)
// ----------------------------------------------------------------------------
// Every `MachOp` lowers identically on ARM64 and x86_64 with Hot/Cold two-pass
// layout, exact caller-saved register preservation, pinned `R_TLS` (`x19`/
// `rbx`), 16-arg call pools, intra-bundle calls/tail jumps, and multi-value
// returns (`PairI64`, `F64Status`, `PairF64`) while keeping `MachInst` at 32 B.
//
// Production compiles are 100% arena-backed via `CompileArena` (zero heap
// allocations, trivially destructible `MachProgram` and `CompiledArtifact`).
// Heap-owning disassembly and register-allocation tables live in optional
// `InspectArtifact*` populated only when requested (e.g. `dry_run` / `inspect`).
// ============================================================================

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "substrate/arch_traits.hpp"
#include "substrate/compile_arena.hpp"

namespace v16::substrate {

enum class VRegBank : uint8_t { Gpr64 = 0, Fpr64 = 1, Vec = 2 };

enum class OpBank : uint8_t { None = 0, Gpr64 = 1, Fpr64 = 2, Vec = 3, Dynamic = 4 };

enum class SimdMode : uint8_t { None = 0, Neon128 = 1, Sse2_128 = 2, Avx2_256 = 3 };

enum class VecElem : uint8_t { U8 = 0, I16 = 1, I32 = 2, I64 = 3, F64 = 4 };

[[nodiscard]] constexpr uint32_t simd_vec_bytes(SimdMode m) noexcept {
    switch (m) {
        case SimdMode::None:     return 0u;
        case SimdMode::Neon128:  return 16u;
        case SimdMode::Sse2_128: return 16u;
        case SimdMode::Avx2_256: return 32u;
    }
    return 0u;
}

[[nodiscard]] constexpr uint32_t vec_elem_bytes(VecElem e) noexcept {
    switch (e) {
        case VecElem::U8:  return 1u;
        case VecElem::I16: return 2u;
        case VecElem::I32: return 4u;
        case VecElem::I64: return 8u;
        case VecElem::F64: return 8u;
    }
    return 1u;
}

[[nodiscard]] constexpr uint32_t vec_lanes(SimdMode m, VecElem e) noexcept {
    return simd_vec_bytes(m) / vec_elem_bytes(e);
}

struct CompileOptions {
    SimdMode simd_mode = SimdMode::None;
    bool allow_fma = false;
    bool allow_fp_reassoc = false;
};

enum class MachOp : uint8_t {
#define MACH_OP(Name, DstBank, LhsBank, RhsBank, AuxBank, Flags) Name,
#include "substrate/mach_ops.def"
#undef MACH_OP
};

struct MachOpDesc {
    std::string_view name;
    OpBank dst_bank;
    OpBank lhs_bank;
    OpBank rhs_bank;
    OpBank aux_bank;
    uint32_t flags;
};

namespace mach_op_flags {
inline constexpr uint32_t NONE           = 0u;
inline constexpr uint32_t BRANCH         = 1u << 0;
inline constexpr uint32_t UNCOND_TERM    = 1u << 1;
inline constexpr uint32_t CALL           = 1u << 2;
inline constexpr uint32_t CALL_WITH_ARGS = 1u << 3;
inline constexpr uint32_t CONST_POOL     = 1u << 4;
inline constexpr uint32_t TWO_ADDR_X64   = 1u << 5;
inline constexpr uint32_t COALESCE_AUX   = 1u << 6;
inline constexpr uint32_t MEM_READ       = 1u << 7;
inline constexpr uint32_t MEM_WRITE      = 1u << 8;
inline constexpr uint32_t RETURNS_PAIR   = 1u << 9;
inline constexpr uint32_t SIMD_OP        = 1u << 10;

constexpr auto build_mach_op_table() noexcept {
    return std::to_array<MachOpDesc>({
#define MACH_OP(Name, DstBank, LhsBank, RhsBank, AuxBank, Flags)                          \
    MachOpDesc{#Name, OpBank::DstBank, OpBank::LhsBank, OpBank::RhsBank, OpBank::AuxBank, \
               static_cast<uint32_t>(Flags)},
#include "substrate/mach_ops.def"
#undef MACH_OP
    });
}
} // namespace mach_op_flags

inline constexpr auto K_MACH_OP_TABLE = mach_op_flags::build_mach_op_table();
inline constexpr size_t K_MACH_OP_COUNT = K_MACH_OP_TABLE.size();
static_assert(K_MACH_OP_COUNT <= 255u, "MachOp must fit in uint8_t");

[[nodiscard]] constexpr const MachOpDesc& mach_op_desc(MachOp op) noexcept {
    return K_MACH_OP_TABLE[static_cast<uint8_t>(op)];
}

[[nodiscard]] constexpr std::string_view mach_op_name(MachOp op) noexcept {
    const size_t idx = static_cast<size_t>(op);
    return (idx < K_MACH_OP_COUNT) ? K_MACH_OP_TABLE[idx].name : std::string_view{"<invalid>"};
}

enum class CondCode : uint8_t {
    Eq = 0, Ne = 1, Lt = 2, Le = 3, Gt = 4, Ge = 5,
    Ult = 6, Ule = 7, Ugt = 8, Uge = 9,
};

enum class ShiftKind : uint8_t { Shl = 0, ShrU = 1, Sar = 2 };
enum class CallConv : uint8_t { NativeC = 0, FastJit = 1 };
enum class RetKind : uint8_t { Void = 0, I64 = 1, F64 = 2, PairI64 = 3, F64Status = 4, PairF64 = 5 };
enum class BundleRelocKind : uint8_t { Arm64Branch26 = 0, X64Rel32 = 1 };

constexpr uint16_t kInvalidVReg = 0xFFFF;
constexpr uint8_t kMaxCallArgs = 16;

struct MachInst {
    MachOp op = MachOp::MovImm64;
    CondCode cond = CondCode::Eq;
    uint8_t is_cold_call : 1 = 0;
    uint8_t aux : 3 = 0;            // ShiftKind (ShiftImmI64) or RetKind (CallBundleEntry/RetPair)
    uint8_t call_conv : 1 = 0;      // CallConv (NativeC=0, FastJit=1)
    uint8_t is_cold_label : 1 = 0;  // Marks a cold Label for Hot/Cold 2-pass layout
    uint8_t pad_ : 2 = 0;
    uint8_t num_call_args = 0;
    uint16_t dst = kInvalidVReg;
    uint16_t lhs = kInvalidVReg;
    uint16_t rhs = kInvalidVReg;
    uint16_t fn_vreg = kInvalidVReg; // fn ptr / Select cond / StoreU8Idx val / CallBundleEntry dst2
    uint16_t target_label = 0;       // branch label OR target entry idx for *BundleEntry
    uint16_t const_idx = 0;
    uint16_t call_arg_off = 0;       // start offset in MachProgram::call_arg_pool
    uint16_t ssa_id = 0;
    int32_t imm32 = 0;
    int32_t imm64 = 0;               // MovImm64 sign-extended immediate (>32-bit uses LoadConstPool)
    uint32_t py_line = 0;
};
static_assert(sizeof(MachInst) == 32, "MachInst must stay compact at 32 bytes");
static_assert(std::is_trivially_copyable_v<MachInst> && std::is_trivially_destructible_v<MachInst>);

[[nodiscard]] constexpr OpBank mach_op_dst_bank(const MachInst& ins) noexcept {
    const OpBank b = K_MACH_OP_TABLE[static_cast<uint8_t>(ins.op)].dst_bank;
    if (b != OpBank::Dynamic) return b;
    if (ins.op == MachOp::VecReduceAdd) {
        return (static_cast<VecElem>(ins.aux) == VecElem::F64) ? OpBank::Fpr64 : OpBank::Gpr64;
    }
    const auto rk = static_cast<RetKind>(ins.aux);
    if (rk == RetKind::Void) return OpBank::None;
    return (rk == RetKind::F64 || rk == RetKind::F64Status || rk == RetKind::PairF64) ? OpBank::Fpr64 : OpBank::Gpr64;
}

[[nodiscard]] constexpr OpBank mach_op_dst2_bank(const MachInst& ins) noexcept {
    if ((K_MACH_OP_TABLE[static_cast<uint8_t>(ins.op)].flags & mach_op_flags::RETURNS_PAIR) == 0u) return OpBank::None;
    const auto rk = static_cast<RetKind>(ins.aux);
    return (rk == RetKind::PairF64) ? OpBank::Fpr64 : ((rk == RetKind::PairI64 || rk == RetKind::F64Status) ? OpBank::Gpr64 : OpBank::None);
}

[[nodiscard]] constexpr OpBank mach_op_lhs_bank(const MachInst& ins) noexcept {
    const OpBank b = K_MACH_OP_TABLE[static_cast<uint8_t>(ins.op)].lhs_bank;
    if (b != OpBank::Dynamic) return b;
    if (ins.op == MachOp::VecSplat) {
        if (ins.lhs == kInvalidVReg) return OpBank::None;
        return (static_cast<VecElem>(ins.aux) == VecElem::F64) ? OpBank::Fpr64 : OpBank::Gpr64;
    }
    const auto rk = static_cast<RetKind>(ins.aux);
    return (rk == RetKind::F64Status || rk == RetKind::PairF64) ? OpBank::Fpr64 : OpBank::Gpr64;
}

[[nodiscard]] constexpr OpBank mach_op_rhs_bank(const MachInst& ins) noexcept {
    const OpBank b = K_MACH_OP_TABLE[static_cast<uint8_t>(ins.op)].rhs_bank;
    return (b != OpBank::Dynamic) ? b : ((static_cast<RetKind>(ins.aux) == RetKind::PairF64) ? OpBank::Fpr64 : OpBank::Gpr64);
}

struct ConstPoolEntry {
    uint64_t raw_bits = 0;
    const char* sym_label = "";
};
static_assert(std::is_trivially_copyable_v<ConstPoolEntry> && std::is_trivially_destructible_v<ConstPoolEntry>);

struct InspectConstEntry {
    uint64_t raw_bits = 0;
    std::string sym_label;
};

struct BundleReloc {
    uint32_t code_offset = 0; // Byte offset relative to CompiledArtifact::entry_offset
    uint8_t target_idx = 0;   // Target entry index within materialized bundle
    BundleRelocKind kind = BundleRelocKind::Arm64Branch26;
};
static_assert(std::is_trivially_copyable_v<BundleReloc> && std::is_trivially_destructible_v<BundleReloc>);

// Typed handle to frame-local scratch memory owned exclusively by `MachProgram`.
// Hides byte-offset layout and 8-byte alignment so callers never compute raw
// stack frame offsets or totals. Invalid or out-of-range `FrameSlot` access
// emits offset `-1`, rejected deterministically by `verify_mach_program`.
struct FrameSlot {
    static constexpr int32_t kGrowableArray = -2;
    static constexpr int32_t K_ALIGNED32_BASE = -0x40000000;
    int32_t offset = -1;
    uint32_t bytes = 0;
    constexpr bool valid() const noexcept {
        return offset >= 0 || offset == kGrowableArray || offset <= K_ALIGNED32_BASE;
    }
    constexpr uint32_t count_qwords() const noexcept { return bytes / 8u; }
};

struct MachProgramData {
    CallConv call_conv = CallConv::NativeC;
    RetKind ret_kind = RetKind::I64;
    bool needs_tls = false;
    uint8_t num_params = 0;
    uint16_t num_vregs = 0;
    uint16_t num_labels = 0;
    uint16_t tls_vreg = kInvalidVReg;
    ArenaVec<VRegBank> vreg_banks;
    ArenaVec<ConstPoolEntry> const_pool;
    ArenaVec<uint16_t> call_arg_pool;
    ArenaVec<MachInst> insts;

    explicit MachProgramData(CompileArena& arena) noexcept
        : vreg_banks(arena), const_pool(arena), call_arg_pool(arena), insts(arena) {}
    MachProgramData(const MachProgramData&) = delete;
    MachProgramData& operator=(const MachProgramData&) = delete;
    MachProgramData(MachProgramData&&) noexcept = default;
    MachProgramData& operator=(MachProgramData&&) noexcept = default;
    ~MachProgramData() = default;
};

class MachProgram : public MachProgramData {
    CompileArena* arena_ = nullptr;
    uint32_t fixed_bytes_ = 0;
    uint32_t vec_fixed_bytes_ = 0;
    uint32_t array_qwords_ = 0;

public:
    // Compatibility shim solely for `cpp/src/v16/flat_ssa.cpp` checkpoint rollback until retired.
    struct LegacyVRegFloatResizeShim {
        ArenaVec<VRegBank>* banks_ = nullptr;
        [[nodiscard]] bool resize(size_t n) noexcept { return banks_->resize(n); }
    } vreg_is_float;

    explicit MachProgram(CompileArena& arena) noexcept
        : MachProgramData(arena), arena_(&arena), vreg_is_float{&vreg_banks} {}

    MachProgram(const MachProgram&) = delete;
    MachProgram& operator=(const MachProgram&) = delete;
    MachProgram(MachProgram&& other) noexcept
        : MachProgramData(std::move(other)), arena_(other.arena_), fixed_bytes_(other.fixed_bytes_),
          vec_fixed_bytes_(other.vec_fixed_bytes_), array_qwords_(other.array_qwords_),
          vreg_is_float{&vreg_banks} {}
    MachProgram& operator=(MachProgram&& other) noexcept {
        if (this != &other) {
            MachProgramData::operator=(std::move(other));
            arena_ = other.arena_;
            fixed_bytes_ = other.fixed_bytes_;
            vec_fixed_bytes_ = other.vec_fixed_bytes_;
            array_qwords_ = other.array_qwords_;
            vreg_is_float.banks_ = &vreg_banks;
        }
        return *this;
    }
    ~MachProgram() = default;

    [[nodiscard]] CompileArena& arena() const noexcept { return *arena_; }
    [[nodiscard]] bool oom() const noexcept { return arena_->oom(); }

    [[nodiscard]] uint32_t fixed_scratch_bytes() const noexcept { return (fixed_bytes_ + 7u) & ~7u; }
    [[nodiscard]] uint32_t scratch_bytes() const noexcept { return fixed_scratch_bytes() + array_qwords_ * 8u; }
    [[nodiscard]] uint32_t vec_scratch_bytes() const noexcept { return (vec_fixed_bytes_ + 31u) & ~31u; }

    [[nodiscard]] static constexpr bool is_aligned32_slot_off(int32_t sym_off) noexcept {
        return sym_off <= FrameSlot::K_ALIGNED32_BASE;
    }

    [[nodiscard]] int32_t resolve_aligned32_slot_offset(int32_t sym_off) const noexcept {
        if (sym_off > FrameSlot::K_ALIGNED32_BASE) return -1;
        const int64_t diff = int64_t(FrameSlot::K_ALIGNED32_BASE) - int64_t(sym_off);
        if (diff < 0 || diff > int64_t(vec_scratch_bytes())) return -1;
        const uint32_t off = static_cast<uint32_t>(diff);
        return (off + 8u <= vec_scratch_bytes()) ? int32_t(off) : -1;
    }

    [[nodiscard]] int32_t resolve_slot_offset(int32_t sym_off) const noexcept {
        if (sym_off >= 0) {
            return (uint32_t(sym_off) + 8u <= fixed_scratch_bytes()) ? sym_off : -1;
        }
        if (sym_off <= FrameSlot::K_ALIGNED32_BASE) return -1;
        if (sym_off <= FrameSlot::kGrowableArray) {
            const uint32_t idx = uint32_t(-(sym_off - FrameSlot::kGrowableArray));
            return (idx < array_qwords_) ? int32_t(fixed_scratch_bytes() + idx * 8u) : -1;
        }
        return -1;
    }

    FrameSlot alloc_slot(uint32_t bytes = 8, uint32_t align = 8) noexcept {
        if (align >= 32u) {
            vec_fixed_bytes_ = (vec_fixed_bytes_ + 31u) & ~31u;
            const uint32_t sz = (bytes == 0u) ? 32u : ((bytes + 31u) & ~31u);
            FrameSlot s{FrameSlot::K_ALIGNED32_BASE - int32_t(vec_fixed_bytes_), sz};
            vec_fixed_bytes_ += sz;
            return s;
        }
        const uint32_t a = (align < 8u) ? 8u : align;
        fixed_bytes_ = (fixed_bytes_ + a - 1u) & ~(a - 1u);
        FrameSlot s{int32_t(fixed_bytes_), (bytes + 7u) & ~7u};
        fixed_bytes_ += s.bytes;
        return s;
    }

    FrameSlot begin_slot_array() noexcept {
        return FrameSlot{FrameSlot::kGrowableArray, array_qwords_ * 8u};
    }

    uint32_t push_slot_array(FrameSlot& arr) noexcept {
        if (arr.offset != FrameSlot::kGrowableArray) std::abort();
        const uint32_t idx = array_qwords_++;
        arr.bytes = array_qwords_ * 8u;
        return idx;
    }

    void truncate_slot_array(FrameSlot& arr, uint32_t qwords) noexcept {
        if (arr.offset != FrameSlot::kGrowableArray) std::abort();
        array_qwords_ = qwords;
        arr.bytes = array_qwords_ * 8u;
    }

    uint16_t new_vreg(VRegBank bank) noexcept {
        if (num_vregs == kInvalidVReg) {
            arena_->mark_oom();
            return kInvalidVReg;
        }
        if (!vreg_banks.push_back(bank)) {
            return kInvalidVReg;
        }
        return num_vregs++;
    }

    uint16_t new_vreg(bool is_float = false) noexcept {
        return new_vreg(is_float ? VRegBank::Fpr64 : VRegBank::Gpr64);
    }

    [[nodiscard]] VRegBank vreg_bank(uint16_t v) const noexcept { return vreg_banks[v]; }

    uint16_t pin_tls_vreg() noexcept {
        needs_tls = true;
        if (tls_vreg == kInvalidVReg) tls_vreg = new_vreg(false);
        return tls_vreg;
    }

    uint16_t new_label() noexcept {
        if (num_labels == 0xFFFFu) {
            arena_->mark_oom();
            return 0xFFFFu;
        }
        return num_labels++;
    }

    uint16_t add_const_u64(uint64_t bits, const char* label = "") noexcept {
        for (size_t i = 0; i < const_pool.size(); ++i) {
            if (const_pool[i].raw_bits == bits) return uint16_t(i);
        }
        if (const_pool.size() >= 0xFFFFu) {
            arena_->mark_oom();
            return 0;
        }
        const uint16_t id = uint16_t(const_pool.size());
        if (!const_pool.push_back(ConstPoolEntry{bits, label ? label : ""})) return 0;
        return id;
    }

    uint16_t add_const_f64(double val, const char* label = "") noexcept {
        return add_const_u64(std::bit_cast<uint64_t>(val), label);
    }

    uint16_t push_call_args(std::span<const uint16_t> args) noexcept {
        if (args.size() > 0xFFFFu || call_arg_pool.size() > 0xFFFFu - args.size()) {
            arena_->mark_oom();
            return 0;
        }
        const uint16_t off = static_cast<uint16_t>(call_arg_pool.size());
        if (!call_arg_pool.append(args)) return 0;
        return off;
    }

    uint16_t push_call_args(std::initializer_list<uint16_t> args) noexcept {
        return push_call_args(std::span<const uint16_t>(args.begin(), args.size()));
    }

    [[nodiscard]] std::span<const uint16_t> call_args_of(const MachInst& ins) const noexcept {
        if (ins.num_call_args == 0) return {};
        if (size_t(ins.call_arg_off) + size_t(ins.num_call_args) > call_arg_pool.size()) return {};
        return {call_arg_pool.data() + ins.call_arg_off, ins.num_call_args};
    }

    void emit(MachInst mi) noexcept { (void)insts.push_back(mi); }

    uint16_t imm_i64(int64_t v, uint32_t line = 0, uint32_t sid = 0) noexcept {
        uint16_t r = new_vreg(false);
        if (v >= -65536 && v <= 65535)
            emit(MachInst{.op = MachOp::MovImm64, .dst = r, .ssa_id = uint16_t(sid), .imm64 = int32_t(v), .py_line = line});
        else
            emit(MachInst{.op = MachOp::LoadConstPool, .dst = r, .const_idx = add_const_u64(uint64_t(v), "imm64"), .ssa_id = uint16_t(sid), .py_line = line});
        return r;
    }

    uint16_t imm_f64(double v, uint32_t line = 0, uint32_t sid = 0) noexcept {
        uint16_t r = new_vreg(true);
        emit(MachInst{.op = MachOp::LoadConstF64, .dst = r, .const_idx = add_const_f64(v, "f64"), .ssa_id = uint16_t(sid), .py_line = line});
        return r;
    }

    uint16_t ld_cp(uint16_t ci, uint32_t line = 0, uint32_t sid = 0) noexcept {
        uint16_t r = new_vreg(false);
        emit(MachInst{.op = MachOp::LoadConstPool, .dst = r, .const_idx = ci, .ssa_id = uint16_t(sid), .py_line = line});
        return r;
    }

    [[nodiscard]] MachInst make_slot_addr_inst(uint16_t dst, FrameSlot s, uint32_t elem_idx = 0, uint32_t line = 0, uint32_t sid = 0) const noexcept {
        int32_t off = -1;
        if (s.offset >= 0 && (elem_idx + 1u) * 8u <= s.bytes) {
            off = s.offset + int32_t(elem_idx * 8u);
        } else if (s.offset <= FrameSlot::K_ALIGNED32_BASE && (elem_idx + 1u) * 8u <= s.bytes) {
            off = s.offset - int32_t(elem_idx * 8u);
        } else if (s.offset == FrameSlot::kGrowableArray && elem_idx < array_qwords_) {
            off = FrameSlot::kGrowableArray - int32_t(elem_idx);
        }
        return MachInst{.op = MachOp::StackSlotAddr, .dst = dst, .ssa_id = uint16_t(sid), .imm32 = off, .py_line = line};
    }

    uint16_t slot_addr(FrameSlot s, uint32_t elem_idx = 0, uint32_t line = 0, uint32_t sid = 0) noexcept {
        uint16_t r = new_vreg(false);
        emit(make_slot_addr_inst(r, s, elem_idx, line, sid));
        return r;
    }

    void insert_before_label(uint16_t lbl, std::span<const MachInst> seq) noexcept {
        if (seq.empty() || arena_->oom()) return;
        for (size_t i = 0; i < insts.size(); ++i) {
            if (insts[i].op == MachOp::Label && insts[i].target_label == lbl) {
                (void)insts.insert_at(i, seq);
                return;
            }
        }
        std::abort();
    }

    void insert_before_label(uint16_t lbl, std::initializer_list<MachInst> seq) noexcept {
        insert_before_label(lbl, std::span<const MachInst>(seq.begin(), seq.size()));
    }

    uint16_t ld_i64(uint16_t b, int32_t off, uint32_t line = 0, uint32_t sid = 0) noexcept {
        uint16_t r = new_vreg(false);
        emit(MachInst{.op = MachOp::LoadI64, .dst = r, .lhs = b, .ssa_id = uint16_t(sid), .imm32 = off, .py_line = line});
        return r;
    }

    uint16_t ld_u16(uint16_t b, int32_t off, uint32_t line = 0, uint32_t sid = 0) noexcept {
        uint16_t r = new_vreg(false);
        emit(MachInst{.op = MachOp::LoadU16, .dst = r, .lhs = b, .ssa_id = uint16_t(sid), .imm32 = off, .py_line = line});
        return r;
    }

    uint16_t ld_acq_i64(uint16_t b, int32_t off = 0, uint32_t line = 0, uint32_t sid = 0) noexcept {
        uint16_t r = new_vreg(false);
        emit(MachInst{.op = MachOp::LoadAcquireI64, .dst = r, .lhs = b, .ssa_id = uint16_t(sid), .imm32 = off, .py_line = line});
        return r;
    }

    uint16_t ld_f64(uint16_t b, int32_t off, uint32_t line = 0, uint32_t sid = 0) noexcept {
        uint16_t r = new_vreg(true);
        emit(MachInst{.op = MachOp::LoadF64, .dst = r, .lhs = b, .ssa_id = uint16_t(sid), .imm32 = off, .py_line = line});
        return r;
    }

    void st_i64(uint16_t b, int32_t off, uint16_t v, uint32_t line = 0, uint32_t sid = 0) noexcept {
        emit(MachInst{.op = MachOp::StoreI64, .lhs = b, .rhs = v, .ssa_id = uint16_t(sid), .imm32 = off, .py_line = line});
    }

    void st_rel_i64(uint16_t b, int32_t off, uint16_t v, uint32_t line = 0, uint32_t sid = 0) noexcept {
        emit(MachInst{.op = MachOp::StoreReleaseI64, .lhs = b, .rhs = v, .ssa_id = uint16_t(sid), .imm32 = off, .py_line = line});
    }

    void st_u8_idx(uint16_t base, uint16_t idx, uint16_t val_vreg, int32_t imm_val = 0, uint32_t line = 0, uint32_t sid = 0) noexcept {
        emit(MachInst{.op = MachOp::StoreU8Idx, .lhs = base, .rhs = idx, .fn_vreg = val_vreg, .ssa_id = uint16_t(sid), .imm32 = imm_val, .py_line = line});
    }

    void st_f64(uint16_t b, int32_t off, uint16_t v, uint32_t line = 0, uint32_t sid = 0) noexcept {
        emit(MachInst{.op = MachOp::StoreF64, .lhs = b, .rhs = v, .ssa_id = uint16_t(sid), .imm32 = off, .py_line = line});
    }

    uint16_t bin_i64(MachOp op, uint16_t a, uint16_t b, uint32_t line = 0, uint32_t sid = 0) noexcept {
        uint16_t r = new_vreg(false);
        emit(MachInst{.op = op, .dst = r, .lhs = a, .rhs = b, .ssa_id = uint16_t(sid), .py_line = line});
        return r;
    }

    uint16_t add_imm(uint16_t a, int32_t imm, uint32_t line = 0, uint32_t sid = 0) noexcept {
        uint16_t r = new_vreg(false);
        emit(MachInst{.op = MachOp::AddImmI64, .dst = r, .lhs = a, .ssa_id = uint16_t(sid), .imm32 = imm, .py_line = line});
        return r;
    }

    uint16_t and_imm(uint16_t a, int32_t mask, uint32_t line = 0, uint32_t sid = 0) noexcept {
        uint16_t r = new_vreg(false);
        emit(MachInst{.op = MachOp::AndImmI64, .dst = r, .lhs = a, .ssa_id = uint16_t(sid), .imm32 = mask, .py_line = line});
        return r;
    }

    uint16_t sh_imm(ShiftKind sk, uint16_t a, int32_t sh, uint32_t line = 0, uint32_t sid = 0) noexcept {
        uint16_t r = new_vreg(false);
        emit(MachInst{.op = MachOp::ShiftImmI64, .aux = uint8_t(sk), .dst = r, .lhs = a, .ssa_id = uint16_t(sid), .imm32 = sh, .py_line = line});
        return r;
    }

    uint16_t bin_f64(MachOp op, uint16_t a, uint16_t b, uint32_t line = 0, uint32_t sid = 0) noexcept {
        uint16_t r = new_vreg(true);
        emit(MachInst{.op = op, .dst = r, .lhs = a, .rhs = b, .ssa_id = uint16_t(sid), .py_line = line});
        return r;
    }

    void br_cmp(CondCode cc, uint16_t a, uint16_t b, uint16_t lbl, uint32_t line = 0, uint32_t sid = 0) noexcept {
        emit(MachInst{.op = MachOp::BranchCmpI64, .cond = cc, .lhs = a, .rhs = b, .target_label = lbl, .ssa_id = uint16_t(sid), .py_line = line});
    }

    void br_cmp_imm(CondCode cc, uint16_t a, int32_t imm, uint16_t lbl, uint32_t line = 0, uint32_t sid = 0) noexcept {
        emit(MachInst{.op = MachOp::BranchCmpImmI64, .cond = cc, .lhs = a, .target_label = lbl, .ssa_id = uint16_t(sid), .imm32 = imm, .py_line = line});
    }

    void br_fcmp(CondCode cc, uint16_t a, uint16_t b, uint16_t lbl, uint32_t line = 0, uint32_t sid = 0) noexcept {
        emit(MachInst{.op = MachOp::BranchCmpF64, .cond = cc, .lhs = a, .rhs = b, .target_label = lbl, .ssa_id = uint16_t(sid), .py_line = line});
    }

    void emit_call_bundle(uint8_t target_idx, CallConv cc, RetKind rk, uint16_t dst, uint16_t dst2,
                          std::span<const uint16_t> args, uint32_t line = 0, bool cold = false) noexcept {
        const uint16_t off = push_call_args(args);
        emit(MachInst{
            .op = MachOp::CallBundleEntry, .is_cold_call = cold, .aux = uint8_t(rk),
            .call_conv = uint8_t(cc), .num_call_args = uint8_t(args.size()),
            .dst = dst, .fn_vreg = dst2, .target_label = target_idx, .call_arg_off = off, .py_line = line,
        });
    }

    void emit_tail_jump_bundle(uint8_t target_idx, CallConv cc, std::span<const uint16_t> args, uint32_t line = 0) noexcept {
        const uint16_t off = push_call_args(args);
        emit(MachInst{
            .op = MachOp::TailJumpBundleEntry, .call_conv = uint8_t(cc),
            .num_call_args = uint8_t(args.size()), .target_label = target_idx, .call_arg_off = off, .py_line = line,
        });
    }

    void ret_pair(RetKind rk, uint16_t r0, uint16_t r1, uint32_t line = 0) noexcept {
        emit(MachInst{.op = MachOp::RetPair, .aux = uint8_t(rk), .lhs = r0, .rhs = r1, .py_line = line});
    }

    void mark(uint16_t lbl, uint32_t line = 0) noexcept { emit(MachInst{.op = MachOp::Label, .target_label = lbl, .py_line = line}); }
    void mark_cold(uint16_t lbl, uint32_t line = 0) noexcept { emit(MachInst{.op = MachOp::Label, .is_cold_label = 1, .target_label = lbl, .py_line = line}); }
    void jmp(uint16_t lbl, uint32_t line = 0, uint32_t sid = 0) noexcept { emit(MachInst{.op = MachOp::Jump, .target_label = lbl, .ssa_id = uint16_t(sid), .py_line = line}); }

    uint16_t vec_load(VecElem elem, uint16_t base, int32_t off = 0, uint32_t line = 0, uint32_t sid = 0) noexcept {
        uint16_t r = new_vreg(VRegBank::Vec);
        emit(MachInst{.op = MachOp::VecLoad, .aux = uint8_t(elem), .dst = r, .lhs = base, .ssa_id = uint16_t(sid), .imm32 = off, .py_line = line});
        return r;
    }

    void vec_store(VecElem elem, uint16_t base, int32_t off, uint16_t val, uint32_t line = 0, uint32_t sid = 0) noexcept {
        emit(MachInst{.op = MachOp::VecStore, .aux = uint8_t(elem), .lhs = base, .rhs = val, .ssa_id = uint16_t(sid), .imm32 = off, .py_line = line});
    }

    uint16_t vec_splat(VecElem elem, uint16_t scalar = kInvalidVReg, uint32_t line = 0, uint32_t sid = 0) noexcept {
        uint16_t r = new_vreg(VRegBank::Vec);
        emit(MachInst{.op = MachOp::VecSplat, .aux = uint8_t(elem), .dst = r, .lhs = scalar, .ssa_id = uint16_t(sid), .py_line = line});
        return r;
    }

    uint16_t vec_bin(MachOp op, VecElem elem, uint16_t a, uint16_t b, uint32_t line = 0, uint32_t sid = 0) noexcept {
        uint16_t r = new_vreg(VRegBank::Vec);
        emit(MachInst{.op = op, .aux = uint8_t(elem), .dst = r, .lhs = a, .rhs = b, .ssa_id = uint16_t(sid), .py_line = line});
        return r;
    }

    uint16_t vec_fma(uint16_t a, uint16_t b, uint16_t acc, bool negate = false, uint32_t line = 0, uint32_t sid = 0) noexcept {
        uint16_t r = new_vreg(VRegBank::Vec);
        emit(MachInst{.op = MachOp::VecFma, .aux = uint8_t(VecElem::F64), .pad_ = uint8_t(negate ? 1u : 0u),
                      .dst = r, .lhs = a, .rhs = b, .fn_vreg = acc, .ssa_id = uint16_t(sid), .py_line = line});
        return r;
    }

    uint16_t vec_shift_imm(MachOp op, VecElem elem, uint16_t a, int32_t sh, uint32_t line = 0, uint32_t sid = 0) noexcept {
        uint16_t r = new_vreg(VRegBank::Vec);
        emit(MachInst{.op = op, .aux = uint8_t(elem), .dst = r, .lhs = a, .ssa_id = uint16_t(sid), .imm32 = sh, .py_line = line});
        return r;
    }

    uint16_t vec_select(VecElem elem, uint16_t mask, uint16_t tval, uint16_t fval, uint32_t line = 0, uint32_t sid = 0) noexcept {
        uint16_t r = new_vreg(VRegBank::Vec);
        emit(MachInst{.op = MachOp::VecSelect, .aux = uint8_t(elem), .dst = r, .lhs = tval, .rhs = fval, .fn_vreg = mask, .ssa_id = uint16_t(sid), .py_line = line});
        return r;
    }

    uint16_t vec_widen_sum_i64(VecElem src_elem, uint16_t a, uint32_t line = 0, uint32_t sid = 0) noexcept {
        uint16_t r = new_vreg(VRegBank::Vec);
        emit(MachInst{.op = MachOp::VecWidenSumI64, .aux = uint8_t(src_elem), .dst = r, .lhs = a, .ssa_id = uint16_t(sid), .py_line = line});
        return r;
    }

    uint16_t vec_mask_to_bits(VecElem elem, uint16_t a, uint32_t line = 0, uint32_t sid = 0) noexcept {
        uint16_t r = new_vreg(VRegBank::Gpr64);
        emit(MachInst{.op = MachOp::VecMaskToBits, .aux = uint8_t(elem), .dst = r, .lhs = a, .ssa_id = uint16_t(sid), .py_line = line});
        return r;
    }

    uint16_t vec_reduce_add(VecElem elem, uint16_t a, uint32_t line = 0, uint32_t sid = 0) noexcept {
        uint16_t r = new_vreg(elem == VecElem::F64 ? VRegBank::Fpr64 : VRegBank::Gpr64);
        emit(MachInst{.op = MachOp::VecReduceAdd, .aux = uint8_t(elem), .dst = r, .lhs = a, .ssa_id = uint16_t(sid), .py_line = line});
        return r;
    }

    void vec_br_any_msb(VecElem elem, uint16_t a, uint16_t lbl, uint32_t line = 0, uint32_t sid = 0) noexcept {
        emit(MachInst{.op = MachOp::VecBranchAnyMsb, .aux = uint8_t(elem), .lhs = a, .target_label = lbl, .ssa_id = uint16_t(sid), .py_line = line});
    }
};
static_assert(std::is_trivially_destructible_v<MachProgram>,
              "MachProgram must be trivially destructible");

struct AsmLineRecord {
    uint32_t code_offset = 0, ssa_id = 0, py_line = 0;
    std::string hex_bytes, mnemonic;
};

struct VRegAllocationInfo {
    uint16_t vreg = 0;
    VRegBank bank = VRegBank::Gpr64;
    bool is_float = false; // Mirrors `bank == VRegBank::Fpr64` for `_v16` inspect callers.
    bool spilled = false;
    uint8_t phys_reg = 0xFF;
    int32_t spill_offset = 0;
    uint32_t live_start = 0, live_end = 0;
};
static_assert(std::is_trivially_copyable_v<VRegAllocationInfo> &&
              std::is_trivially_destructible_v<VRegAllocationInfo>);

// Heap-owning diagnostic output populated ONLY when explicitly requested (`inspect_out != nullptr`).
struct InspectArtifact {
    std::vector<VRegAllocationInfo> reg_alloc;
    std::vector<AsmLineRecord> disasm;
};

// Arena-backed compiled machine-code view valid for the lifetime of the enclosing `CompileArena`.
struct CompiledArtifact {
    TargetArch arch = TargetArch::ARM64;
    uint32_t const_pool_bytes = 0;
    uint32_t entry_offset = 0;
    uint32_t hot_code_bytes = 0;
    std::span<const uint8_t> raw_buffer;
    std::span<const BundleReloc> bundle_relocs;
    const char* error = nullptr;

    [[nodiscard]] bool ok() const noexcept { return error == nullptr || error[0] == '\0'; }
    [[nodiscard]] const uint8_t* code_bytes() const noexcept {
        return (raw_buffer.size() >= entry_offset) ? (raw_buffer.data() + entry_offset) : nullptr;
    }
    [[nodiscard]] size_t code_size() const noexcept {
        return (raw_buffer.size() >= entry_offset) ? (raw_buffer.size() - entry_offset) : 0u;
    }
};
static_assert(std::is_trivially_destructible_v<CompiledArtifact>,
              "CompiledArtifact must be trivially destructible");

[[nodiscard]] SimdMode default_simd_mode(TargetArch arch) noexcept;

[[nodiscard]] CompiledArtifact compile_mach_program(
    const MachProgram& prog, TargetArch arch, CompileOptions opts,
    InspectArtifact* inspect_out = nullptr) noexcept;

[[nodiscard]] CompiledArtifact compile_mach_program(
    const MachProgram& prog, TargetArch arch, InspectArtifact* inspect_out = nullptr) noexcept;

} // namespace v16::substrate
