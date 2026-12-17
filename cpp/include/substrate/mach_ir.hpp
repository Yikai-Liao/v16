// SPDX-License-Identifier: MIT
#pragma once

// Unified64 Machine IR (ARM64 & X86_64 symmetric contract, zero nop, arena-backed).

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "substrate/abi.hpp"
#include "substrate/arch_traits.hpp"
#include "substrate/runtime/arena.hpp"

namespace v16::substrate {

enum class VRegBank : uint8_t { Gpr64 = 0, Fpr64 = 1 };
enum class OpBank : uint8_t { None = 0, Gpr64 = 1, Fpr64 = 2 };
enum class SimdMode : uint8_t { None = 0, Neon128 = 1, Sse2_128 = 2, Avx2_256 = 3 };

struct CompileOptions {
    SimdMode simd_mode        = SimdMode::None;
    bool     allow_fma        = false;
    bool     allow_fp_reassoc = false;
    bool     allow_pmost_abi  = host_supports_pmost();
};

enum class MachOp : uint8_t {
#define MACH_OP(Name, DstBank, LhsBank, RhsBank, AuxBank, Flags) Name,
#include "substrate/mach_ops.def"
#undef MACH_OP
};

struct MachOpDesc {
    std::string_view name;
    OpBank           dst_bank;
    OpBank           lhs_bank;
    OpBank           rhs_bank;
    OpBank           aux_bank;
    uint32_t         flags;
};

namespace mach_op_flags {
inline constexpr uint32_t NONE           = 0u;
inline constexpr uint32_t BRANCH         = 1u << 0;
inline constexpr uint32_t UNCOND_TERM    = 1u << 1;
inline constexpr uint32_t CALL           = 1u << 2;
inline constexpr uint32_t CALL_WITH_ARGS = 1u << 3;
inline constexpr uint32_t CONST_POOL     = 1u << 4;
inline constexpr uint32_t TWO_ADDR_X64   = 1u << 5;
inline constexpr uint32_t MEM_READ       = 1u << 6;
inline constexpr uint32_t MEM_WRITE      = 1u << 7;

constexpr auto build_mach_op_table() noexcept {
    return std::to_array<MachOpDesc>({
#define MACH_OP(Name, DstBank, LhsBank, RhsBank, AuxBank, Flags) \
    MachOpDesc{                                                  \
        #Name,                                                   \
        OpBank::DstBank,                                         \
        OpBank::LhsBank,                                         \
        OpBank::RhsBank,                                         \
        OpBank::AuxBank,                                         \
        static_cast<uint32_t>(Flags)                             \
    },
#include "substrate/mach_ops.def"
#undef MACH_OP
    });
}
}   // namespace mach_op_flags

inline constexpr auto   K_MACH_OP_TABLE = mach_op_flags::build_mach_op_table();
inline constexpr size_t K_MACH_OP_COUNT = K_MACH_OP_TABLE.size();
static_assert(K_MACH_OP_COUNT <= 255u);

[[nodiscard]] constexpr std::string_view mach_op_name(MachOp op) noexcept {
    const auto idx = static_cast<size_t>(op);
    return idx < K_MACH_OP_COUNT ? K_MACH_OP_TABLE[idx].name : std::string_view{"<invalid>"};
}

enum class CondCode : uint8_t {
    Eq  = 0,
    Ne  = 1,
    Lt  = 2,
    Le  = 3,
    Gt  = 4,
    Ge  = 5,
    Ult = 6,
    Ule = 7,
    Ugt = 8,
    Uge = 9,
};

enum class ShiftKind : uint8_t { Shl = 0, ShrU = 1, Sar = 2 };
enum class RetKind : uint8_t { Void = 0, I64 = 1, F64 = 2 };

constexpr uint16_t kInvalidVReg = 0xFFFF;
constexpr uint8_t  kMaxCallArgs = 16;

struct MachInst {
    MachOp   op                = MachOp::MovImm64;
    CondCode cond              = CondCode::Eq;
    uint8_t  is_cold_call : 1  = 0;
    uint8_t  aux : 3           = 0;
    uint8_t  is_cold_label : 1 = 0;
    uint8_t  is_pmost_call : 1 = 0;
    uint8_t  pad_ : 2          = 0;
    uint8_t  num_call_args     = 0;
    uint16_t dst               = kInvalidVReg;
    uint16_t lhs               = kInvalidVReg;
    uint16_t rhs               = kInvalidVReg;
    uint16_t fn_vreg           = kInvalidVReg;
    uint16_t target_label      = 0;
    uint16_t const_idx         = 0;
    uint16_t call_arg_off      = 0;
    uint16_t ssa_id            = 0;
    int32_t  imm32             = 0;
    int32_t  imm64             = 0;
    uint32_t py_line           = 0;
};
static_assert(sizeof(MachInst) == 32);
static_assert(std::is_trivially_copyable_v<MachInst> && std::is_trivially_destructible_v<MachInst>);

[[nodiscard]] constexpr OpBank mach_op_dst_bank(const MachInst& ins) noexcept {
    return K_MACH_OP_TABLE[static_cast<uint8_t>(ins.op)].dst_bank;
}

struct ConstPoolEntry {
    uint64_t    raw_bits  = 0;
    const char* sym_label = "";
};
static_assert(
    std::is_trivially_copyable_v<ConstPoolEntry> && std::is_trivially_destructible_v<ConstPoolEntry>
);

struct FrameSlot {
    int32_t                          offset = -1;
    uint32_t                         bytes  = 0;
    [[nodiscard]] constexpr bool     valid() const noexcept { return offset >= 0; }
    [[nodiscard]] constexpr uint32_t count_qwords() const noexcept { return bytes / 8u; }
};

enum class deopt_loc_kind : uint8_t {
    gpr        = 0,
    fpr        = 1,
    spill_slot = 2,
    const_bits = 3,
    frame_addr = 4,
};

inline constexpr uint8_t DEOPT_FRAME_HAS_HOST_RES = 1u << 0;
inline constexpr uint8_t DEOPT_FRAME_HAS_OUT_PTR  = 1u << 1;

struct alignas(8) deopt_meta_header {
    uint64_t spill_fn_addr    = 0;
    uint64_t spill_ctx_addr   = 0;
    int32_t  spill_bias       = 0;
    int32_t  host_res_off     = 0;
    int32_t  out_ptr_home_off = 0;
    uint16_t site_count       = 0;
    uint8_t  is_x86_64        = 0;
    uint8_t  frame_flags      = 0;
};
static_assert(sizeof(deopt_meta_header) == 32);

struct deopt_spill_frame {
    const v16_val_slot* live_slots    = nullptr;
    const uint8_t*      frame_base    = nullptr;
    void*               host_res_base = nullptr;
    void*               call_out      = nullptr;
    uint32_t            cutpoint_id   = 0;
    uint32_t            fault_kind    = 0;
    uint32_t            slot_count    = 0;
    uint32_t            reserved_u32  = 0;
};
static_assert(sizeof(deopt_spill_frame) == 48);
using deopt_frame_spill_cb_t = uint32_t (*)(const deopt_spill_frame* frame, void* ctx);

struct alignas(8) deopt_meta_site {
    uint32_t spill_len      = 0;
    uint32_t binding_offset = 0;
    uint16_t binding_count  = 0;
    uint16_t cp_id          = 0;
    uint16_t fault_kind     = 0;
    uint16_t reserved_u16   = 0;
};
static_assert(sizeof(deopt_meta_site) == 16);

struct alignas(8) deopt_meta_binding {
    uint64_t imm_bits = 0;
    int32_t  byte_off = 0;
    uint16_t slot_idx = 0;
    uint8_t  rep_tag  = 0;
    uint8_t  loc_kind = 0;
};
static_assert(sizeof(deopt_meta_binding) == 16);

struct deopt_slot_spec {
    uint16_t vreg     = kInvalidVReg;
    uint16_t slot_idx = 0;
    uint8_t  rep_tag  = 0;
    uint8_t  pad[3]   = {0, 0, 0};
};

struct deopt_site_plan {
    uint32_t spill_len     = 0;
    uint32_t binding_start = 0;
    uint16_t binding_count = 0;
    uint16_t cp_id         = 0;
    uint16_t fault_kind    = 0;
    uint16_t reserved_u16  = 0;
};

struct MachProgramData {
    RetKind                    ret_kind                = RetKind::I64;
    uint8_t                    num_params              = 0;
    uint16_t                   num_vregs               = 0;
    uint16_t                   num_labels              = 0;
    uint16_t                   deopt_meta_cp_start     = 0xFFFFu;
    uint16_t                   deopt_meta_cp_words     = 0;
    uint64_t                   deopt_spill_fn_addr     = 0;
    uint64_t                   deopt_spill_ctx_addr    = 0;
    int32_t                    deopt_host_res_slot_off = -1;
    int32_t                    deopt_out_ptr_slot_off  = -1;
    uint8_t                    deopt_frame_flags       = 0;
    arena_vec<VRegBank>        vreg_banks;
    arena_vec<ConstPoolEntry>  const_pool;
    arena_vec<uint16_t>        call_arg_pool;
    arena_vec<deopt_slot_spec> deopt_bindings;
    arena_vec<deopt_site_plan> deopt_plans;
    arena_vec<MachInst>        insts;

    explicit MachProgramData(compile_arena& arena) noexcept :
        vreg_banks(arena), const_pool(arena), call_arg_pool(arena), deopt_bindings(arena),
        deopt_plans(arena), insts(arena) {}
};

/// Arena-backed Unified64 machine IR program builder.
class MachProgram : public MachProgramData {
    compile_arena* arena_       = nullptr;
    uint32_t       fixed_bytes_ = 0;

    void emit_op(
        MachOp   op,
        uint16_t dst,
        uint16_t lhs,
        uint16_t rhs,
        int32_t  imm,
        uint32_t ln,
        uint32_t sid,
        CondCode cc   = CondCode::Eq,
        uint16_t lbl  = 0,
        uint8_t  aux  = 0,
        uint16_t cidx = 0
    ) noexcept {
        MachInst mi{};
        mi.op           = op;
        mi.cond         = cc;
        mi.aux          = aux;
        mi.dst          = dst;
        mi.lhs          = lhs;
        mi.rhs          = rhs;
        mi.target_label = lbl;
        mi.const_idx    = cidx;
        mi.ssa_id       = static_cast<uint16_t>(sid);
        mi.imm32        = imm;
        mi.py_line      = ln;
        emit(mi);
    }

    uint16_t def_op(
        MachOp   op,
        bool     fp,
        uint16_t lhs,
        uint16_t rhs,
        int32_t  imm,
        uint32_t ln,
        uint32_t sid,
        uint8_t  aux  = 0,
        uint16_t cidx = 0
    ) noexcept {
        const uint16_t r = new_vreg(fp);
        emit_op(op, r, lhs, rhs, imm, ln, sid, CondCode::Eq, 0, aux, cidx);
        return r;
    }

public:
    explicit MachProgram(compile_arena& arena) noexcept : MachProgramData(arena), arena_(&arena) {}

    MachProgram(const MachProgram&)                = delete;
    MachProgram& operator=(const MachProgram&)     = delete;
    MachProgram(MachProgram&&) noexcept            = default;
    MachProgram& operator=(MachProgram&&) noexcept = default;

    [[nodiscard]] compile_arena& arena() const noexcept { return *arena_; }
    [[nodiscard]] bool           oom() const noexcept { return arena_->oom(); }
    [[nodiscard]] uint32_t scratch_bytes() const noexcept { return (fixed_bytes_ + 7u) & ~7u; }

    [[nodiscard]] int32_t resolve_slot_offset(int32_t sym_off) const noexcept {
        return (sym_off >= 0 && static_cast<uint32_t>(sym_off) + 8u <= scratch_bytes()) ? sym_off :
                                                                                          -1;
    }

    FrameSlot alloc_slot(uint32_t bytes = 8, uint32_t align = 8) noexcept {
        const uint32_t a = align < 8u ? 8u : align;
        fixed_bytes_     = (fixed_bytes_ + a - 1u) & ~(a - 1u);
        const FrameSlot s{static_cast<int32_t>(fixed_bytes_), (bytes + 7u) & ~7u};
        fixed_bytes_ += s.bytes;
        return s;
    }

    uint16_t new_vreg(VRegBank bank) noexcept {
        if (num_vregs == kInvalidVReg || !vreg_banks.push_back(bank)) {
            arena_->mark_oom();
            return kInvalidVReg;
        }
        return num_vregs++;
    }

    uint16_t new_vreg(bool is_float = false) noexcept {
        return new_vreg(is_float ? VRegBank::Fpr64 : VRegBank::Gpr64);
    }

    [[nodiscard]] VRegBank vreg_bank(uint16_t v) const noexcept { return vreg_banks[v]; }

    uint16_t new_label() noexcept {
        if (num_labels == 0xFFFFu) {
            arena_->mark_oom();
            return 0xFFFFu;
        }
        return num_labels++;
    }

    uint16_t add_const_u64(uint64_t bits, const char* label = "") noexcept {
        for (size_t i = 0; i < const_pool.size(); ++i) {
            if (const_pool[i].raw_bits == bits) return static_cast<uint16_t>(i);
        }
        if (const_pool.size() >= 0xFFFFu) {
            arena_->mark_oom();
            return 0;
        }
        const auto id = static_cast<uint16_t>(const_pool.size());
        return const_pool.push_back(ConstPoolEntry{bits, label ? label : ""}) ? id : 0;
    }

    uint16_t push_call_args(std::span<const uint16_t> args) noexcept {
        if (args.size() > 0xFFFFu || call_arg_pool.size() > 0xFFFFu - args.size()) {
            arena_->mark_oom();
            return 0;
        }
        const auto off = static_cast<uint16_t>(call_arg_pool.size());
        return call_arg_pool.append(args) ? off : 0;
    }

    uint16_t push_call_args(std::initializer_list<uint16_t> args) noexcept {
        return push_call_args(std::span<const uint16_t>(args.begin(), args.size()));
    }

    [[nodiscard]] std::span<const uint16_t> call_args_of(const MachInst& ins) const noexcept {
        const size_t end = static_cast<size_t>(ins.call_arg_off) + ins.num_call_args;
        if (ins.num_call_args == 0 || end > call_arg_pool.size()) return {};
        return {call_arg_pool.data() + ins.call_arg_off, ins.num_call_args};
    }

    [[nodiscard]] uint16_t reserve_const_words(
        uint16_t words, const char* lbl = "deopt_meta"
    ) noexcept {
        if (words == 0u || const_pool.size() > 0xFFFFu - words) {
            if (words != 0u) arena_->mark_oom();
            return 0xFFFFu;
        }
        const auto start = static_cast<uint16_t>(const_pool.size());
        for (uint16_t i = 0u; i < words; ++i) {
            if (!const_pool.push_back(ConstPoolEntry{0ULL, lbl ? lbl : ""})) return 0xFFFFu;
        }
        return start;
    }

    [[nodiscard]] uint32_t add_deopt_plan(
        uint16_t                         cp_id,
        uint16_t                         fault_kind,
        uint32_t                         spill_len,
        std::span<const deopt_slot_spec> specs
    ) noexcept {
        if (specs.size() > UINT16_MAX || deopt_plans.size() >= UINT16_MAX
            || deopt_bindings.size() > UINT32_MAX - specs.size()) {
            arena_->mark_oom();
            return UINT32_MAX;
        }
        const auto b_start = static_cast<uint32_t>(deopt_bindings.size());
        if (!specs.empty() && !deopt_bindings.append(specs)) return UINT32_MAX;
        const auto            pidx = static_cast<uint32_t>(deopt_plans.size());
        const deopt_site_plan pl{
            spill_len, b_start, static_cast<uint16_t>(specs.size()), cp_id, fault_kind, 0u
        };
        return deopt_plans.push_back(pl) ? pidx : UINT32_MAX;
    }

    [[nodiscard]] std::span<const deopt_slot_spec> deopt_specs_of(
        const MachInst& ins
    ) const noexcept {
        if (ins.op != MachOp::DeoptSpill || ins.imm32 < 0) return {};
        const auto pidx = static_cast<size_t>(ins.imm32);
        if (pidx >= deopt_plans.size()) return {};
        const auto& pl = deopt_plans[pidx];
        if (static_cast<size_t>(pl.binding_start) + pl.binding_count > deopt_bindings.size())
            return {};
        return {deopt_bindings.data() + pl.binding_start, pl.binding_count};
    }

    [[nodiscard]] bool finalize_deopt_meta() noexcept {
        if (deopt_plans.empty()) return true;
        const size_t bytes = sizeof(deopt_meta_header)
                             + deopt_plans.size() * sizeof(deopt_meta_site)
                             + deopt_bindings.size() * sizeof(deopt_meta_binding);
        if (bytes / sizeof(uint64_t) > UINT16_MAX) {
            arena_->mark_oom();
            return false;
        }
        deopt_meta_cp_words = static_cast<uint16_t>(bytes / sizeof(uint64_t));
        deopt_meta_cp_start = reserve_const_words(deopt_meta_cp_words);
        return deopt_meta_cp_start != 0xFFFFu;
    }

    void emit(MachInst mi) noexcept { (void)insts.push_back(mi); }

    void emit_deopt_spill(uint32_t plan_idx) noexcept {
        MachInst mi{};
        mi.op           = MachOp::DeoptSpill;
        mi.is_cold_call = 1;
        mi.imm32        = static_cast<int32_t>(plan_idx);
        emit(mi);
    }

    uint16_t imm_i64(int64_t v, uint32_t ln = 0, uint32_t sid = 0) noexcept {
        if (v >= -65536 && v <= 65535) {
            const uint16_t r = new_vreg(false);
            MachInst       mi{};
            mi.op      = MachOp::MovImm64;
            mi.dst     = r;
            mi.ssa_id  = static_cast<uint16_t>(sid);
            mi.imm64   = static_cast<int32_t>(v);
            mi.py_line = ln;
            emit(mi);
            return r;
        }
        return ld_cp(add_const_u64(static_cast<uint64_t>(v), "imm64"), ln, sid);
    }

    uint16_t imm_f64(double v, uint32_t ln = 0, uint32_t sid = 0) noexcept {
        return def_op(
            MachOp::LoadConstF64,
            true,
            kInvalidVReg,
            kInvalidVReg,
            0,
            ln,
            sid,
            0,
            add_const_u64(std::bit_cast<uint64_t>(v), "f64")
        );
    }

    uint16_t ld_cp(uint16_t ci, uint32_t ln = 0, uint32_t sid = 0) noexcept {
        return def_op(MachOp::LoadConstPool, false, kInvalidVReg, kInvalidVReg, 0, ln, sid, 0, ci);
    }

    uint16_t slot_addr(FrameSlot s, uint32_t idx = 0, uint32_t ln = 0, uint32_t sid = 0) noexcept {
        const int32_t off
            = (s.offset >= 0 && (idx + 1u) * 8u <= s.bytes) ? s.offset + int32_t(idx * 8u) : -1;
        return def_op(MachOp::StackSlotAddr, false, kInvalidVReg, kInvalidVReg, off, ln, sid);
    }

    uint16_t ld_i64(uint16_t b, int32_t off, uint32_t ln = 0, uint32_t sid = 0) noexcept {
        return def_op(MachOp::LoadI64, false, b, kInvalidVReg, off, ln, sid);
    }
    uint16_t ld_u16(uint16_t b, int32_t off, uint32_t ln = 0, uint32_t sid = 0) noexcept {
        return def_op(MachOp::LoadU16, false, b, kInvalidVReg, off, ln, sid);
    }
    uint16_t ld_f64(uint16_t b, int32_t off, uint32_t ln = 0, uint32_t sid = 0) noexcept {
        return def_op(MachOp::LoadF64, true, b, kInvalidVReg, off, ln, sid);
    }
    void st_i64(uint16_t b, int32_t off, uint16_t v, uint32_t ln = 0, uint32_t sid = 0) noexcept {
        emit_op(MachOp::StoreI64, kInvalidVReg, b, v, off, ln, sid);
    }
    void st_f64(uint16_t b, int32_t off, uint16_t v, uint32_t ln = 0, uint32_t sid = 0) noexcept {
        emit_op(MachOp::StoreF64, kInvalidVReg, b, v, off, ln, sid);
    }
    uint16_t bin_i64(
        MachOp op, uint16_t a, uint16_t b, uint32_t ln = 0, uint32_t sid = 0
    ) noexcept {
        return def_op(op, false, a, b, 0, ln, sid);
    }
    uint16_t bin_f64(
        MachOp op, uint16_t a, uint16_t b, uint32_t ln = 0, uint32_t sid = 0
    ) noexcept {
        return def_op(op, true, a, b, 0, ln, sid);
    }
    uint16_t add_imm(uint16_t a, int32_t imm, uint32_t ln = 0, uint32_t sid = 0) noexcept {
        return def_op(MachOp::AddImmI64, false, a, kInvalidVReg, imm, ln, sid);
    }
    uint16_t and_imm(uint16_t a, int32_t mask, uint32_t ln = 0, uint32_t sid = 0) noexcept {
        return def_op(MachOp::AndImmI64, false, a, kInvalidVReg, mask, ln, sid);
    }
    uint16_t sh_imm(
        ShiftKind sk, uint16_t a, int32_t sh, uint32_t ln = 0, uint32_t sid = 0
    ) noexcept {
        return def_op(MachOp::ShiftImmI64, false, a, kInvalidVReg, sh, ln, sid, uint8_t(sk));
    }
    void br_cmp(
        CondCode cc, uint16_t a, uint16_t b, uint16_t lbl, uint32_t ln = 0, uint32_t sid = 0
    ) noexcept {
        emit_op(MachOp::BranchCmpI64, kInvalidVReg, a, b, 0, ln, sid, cc, lbl);
    }
    void br_cmp_imm(
        CondCode cc, uint16_t a, int32_t imm, uint16_t lbl, uint32_t ln = 0, uint32_t sid = 0
    ) noexcept {
        emit_op(MachOp::BranchCmpImmI64, kInvalidVReg, a, kInvalidVReg, imm, ln, sid, cc, lbl);
    }
    void br_fcmp(
        CondCode cc, uint16_t a, uint16_t b, uint16_t lbl, uint32_t ln = 0, uint32_t sid = 0
    ) noexcept {
        emit_op(MachOp::BranchCmpF64, kInvalidVReg, a, b, 0, ln, sid, cc, lbl);
    }
    void mark(uint16_t lbl, uint32_t ln = 0) noexcept {
        emit_op(
            MachOp::Label, kInvalidVReg, kInvalidVReg, kInvalidVReg, 0, ln, 0, CondCode::Eq, lbl
        );
    }
    void mark_cold(uint16_t lbl, uint32_t ln = 0) noexcept {
        MachInst mi{};
        mi.op            = MachOp::Label;
        mi.is_cold_label = 1;
        mi.target_label  = lbl;
        mi.py_line       = ln;
        emit(mi);
    }
    void jmp(uint16_t lbl, uint32_t ln = 0, uint32_t sid = 0) noexcept {
        emit_op(
            MachOp::Jump, kInvalidVReg, kInvalidVReg, kInvalidVReg, 0, ln, sid, CondCode::Eq, lbl
        );
    }
};
static_assert(std::is_trivially_destructible_v<MachProgram>);

struct AsmLineRecord {
    uint32_t    code_offset = 0;
    uint32_t    ssa_id      = 0;
    uint32_t    py_line     = 0;
    std::string hex_bytes;
    std::string mnemonic;
};

struct VRegAllocationInfo {
    uint16_t vreg         = 0;
    VRegBank bank         = VRegBank::Gpr64;
    bool     is_float     = false;
    bool     spilled      = false;
    uint8_t  phys_reg     = 0xFF;
    int32_t  spill_offset = 0;
    uint32_t live_start   = 0;
    uint32_t live_end     = 0;
};
static_assert(
    std::is_trivially_copyable_v<VRegAllocationInfo>
    && std::is_trivially_destructible_v<VRegAllocationInfo>
);

struct InspectArtifact {
    std::vector<VRegAllocationInfo> reg_alloc;
    std::vector<AsmLineRecord>      disasm;
};

struct mach_pc_mark {
    uint32_t code_offset = 0;
    uint32_t ssa_id      = 0;
};
static_assert(
    std::is_trivially_copyable_v<mach_pc_mark> && std::is_trivially_destructible_v<mach_pc_mark>
);

struct CompiledArtifact {
    TargetArch                    arch             = TargetArch::ARM64;
    uint32_t                      const_pool_bytes = 0;
    uint32_t                      entry_offset     = 0;
    uint32_t                      hot_code_bytes   = 0;
    uint32_t                      spill_bytes      = 0;
    uint16_t                      spilled_vregs    = 0;
    uint16_t                      pad_u16          = 0;
    std::span<const uint8_t>      raw_buffer;
    std::span<const uint32_t>     tramp_relocs;
    std::span<const mach_pc_mark> pc_marks;
    const char*                   error = nullptr;

    [[nodiscard]] bool ok() const noexcept { return error == nullptr || error[0] == '\0'; }
    [[nodiscard]] const uint8_t* code_bytes() const noexcept {
        return raw_buffer.size() >= entry_offset ? raw_buffer.data() + entry_offset : nullptr;
    }
    [[nodiscard]] size_t code_size() const noexcept {
        return raw_buffer.size() >= entry_offset ? raw_buffer.size() - entry_offset : 0u;
    }
};
static_assert(std::is_trivially_destructible_v<CompiledArtifact>);

[[nodiscard]] SimdMode         default_simd_mode(TargetArch arch) noexcept;
[[nodiscard]] CompiledArtifact compile_mach_program(
    const MachProgram& prog,
    TargetArch         arch,
    CompileOptions     opts,
    InspectArtifact*   inspect_out = nullptr
) noexcept;
[[nodiscard]] CompiledArtifact compile_mach_program(
    const MachProgram& prog, TargetArch arch, InspectArtifact* inspect_out = nullptr
) noexcept;

}   // namespace v16::substrate
