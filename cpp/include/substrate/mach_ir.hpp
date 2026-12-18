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
    SimdMode simd_mode = SimdMode::None;
    bool     allow_fma = false, allow_fp_reassoc = false, allow_pmost_abi = host_supports_pmost();
};

enum class MachOp : uint8_t {
#define MACH_OP(Name, DstBank, LhsBank, RhsBank, AuxBank, Flags) Name,
#include "substrate/mach_ops.def"
#undef MACH_OP
};

struct MachOpDesc {
    std::string_view name;
    OpBank           dst_bank, lhs_bank, rhs_bank, aux_bank;
    uint32_t         flags;
};

namespace mach_op_flags {
inline constexpr uint32_t NONE = 0u, BRANCH = 1u << 0, UNCOND_TERM = 1u << 1, CALL = 1u << 2;
inline constexpr uint32_t CALL_WITH_ARGS = 1u << 3, CONST_POOL = 1u << 4, TWO_ADDR_X64 = 1u << 5;
inline constexpr uint32_t MEM_READ = 1u << 6, MEM_WRITE = 1u << 7;
}   // namespace mach_op_flags

inline constexpr auto K_MACH_OP_TABLE = []() consteval {
    using namespace mach_op_flags;
    return std::to_array<MachOpDesc>({
#define MACH_OP(N, D, L, R, A, F) {#N, OpBank::D, OpBank::L, OpBank::R, OpBank::A, uint32_t(F)},
#include "substrate/mach_ops.def"
#undef MACH_OP
    });
}();
inline constexpr size_t K_MACH_OP_COUNT = K_MACH_OP_TABLE.size();
static_assert(K_MACH_OP_COUNT <= 255u);

/// Return human-readable mnemonic name for op.
[[nodiscard]] constexpr std::string_view mach_op_name(MachOp op) noexcept {
    const auto idx = static_cast<size_t>(op);
    return idx < K_MACH_OP_COUNT ? K_MACH_OP_TABLE[idx].name : std::string_view{"<invalid>"};
}

enum class CondCode : uint8_t { Eq, Ne, Lt, Le, Gt, Ge, Ult, Ule, Ugt, Uge };
enum class ShiftKind : uint8_t { Shl = 0, ShrU = 1, Sar = 2 };
enum class RetKind : uint8_t { Void = 0, I64 = 1, F64 = 2 };

constexpr uint16_t kInvalidVReg = 0xFFFF;
constexpr uint8_t  kMaxCallArgs = 16;

struct MachInst {
    MachOp   op               = MachOp::MovImm64;
    CondCode cond             = CondCode::Eq;
    uint8_t  is_cold_call : 1 = 0, aux : 3 = 0, is_cold_label : 1 = 0, is_pmost_call : 1 = 0;
    uint8_t  pad_ : 2 = 0, num_call_args = 0;
    uint16_t dst = kInvalidVReg, lhs = kInvalidVReg, rhs = kInvalidVReg, fn_vreg = kInvalidVReg;
    uint16_t target_label = 0, const_idx = 0, call_arg_off = 0, ssa_id = 0;
    int32_t  imm32 = 0, imm64 = 0;
    uint32_t py_line = 0;
};
static_assert(sizeof(MachInst) == 32 && std::is_trivially_copyable_v<MachInst>);

/// Return destination register bank for ins.
[[nodiscard]] constexpr OpBank mach_op_dst_bank(const MachInst& ins) noexcept {
    return K_MACH_OP_TABLE[static_cast<uint8_t>(ins.op)].dst_bank;
}

struct ConstPoolEntry {
    uint64_t    raw_bits  = 0;
    const char* sym_label = "";
};

struct FrameSlot {
    int32_t                      offset = -1;
    uint32_t                     bytes  = 0;
    [[nodiscard]] constexpr bool valid() const noexcept { return offset >= 0; }
};

enum class deopt_loc_kind : uint8_t { gpr, fpr, spill_slot, const_bits, frame_addr };
inline constexpr uint8_t DEOPT_FRAME_HAS_HOST_RES = 1u << 0, DEOPT_FRAME_HAS_OUT_PTR = 1u << 1;

struct alignas(8) deopt_meta_header {
    uint64_t spill_fn_addr = 0, spill_ctx_addr = 0;
    int32_t  spill_bias = 0, host_res_off = 0, out_ptr_home_off = 0;
    uint16_t site_count = 0;
    uint8_t  is_x86_64 = 0, frame_flags = 0;
};
static_assert(sizeof(deopt_meta_header) == 32);

struct deopt_spill_frame {
    const v16_val_slot* live_slots    = nullptr;
    const uint8_t*      frame_base    = nullptr;
    void *              host_res_base = nullptr, *call_out = nullptr;
    uint32_t            cutpoint_id = 0, fault_kind = 0, slot_count = 0, reserved_u32 = 0;
};
static_assert(sizeof(deopt_spill_frame) == 48);
using deopt_frame_spill_cb_t = uint32_t (*)(const deopt_spill_frame* frame, void* ctx);

struct alignas(8) deopt_meta_site {
    uint32_t spill_len = 0, binding_offset = 0;
    uint16_t binding_count = 0, cp_id = 0, fault_kind = 0, reserved_u16 = 0;
};
static_assert(sizeof(deopt_meta_site) == 16);

struct alignas(8) deopt_meta_binding {
    uint64_t imm_bits = 0;
    int32_t  byte_off = 0;
    uint16_t slot_idx = 0;
    uint8_t  rep_tag = 0, loc_kind = 0;
};
static_assert(sizeof(deopt_meta_binding) == 16);

struct deopt_slot_spec {
    uint16_t vreg = kInvalidVReg, slot_idx = 0;
    uint8_t  rep_tag = 0, pad[3]{};
};

struct deopt_site_plan {
    uint32_t spill_len = 0, binding_start = 0;
    uint16_t binding_count = 0, cp_id = 0, fault_kind = 0, reserved_u16 = 0;
};

struct MachProgramData {
    RetKind                    ret_kind   = RetKind::I64;
    uint8_t                    num_params = 0;
    uint16_t                   num_vregs = 0, num_labels = 0;
    uint16_t                   deopt_meta_cp_start = 0xFFFFu, deopt_meta_cp_words = 0;
    uint64_t                   deopt_spill_fn_addr = 0, deopt_spill_ctx_addr = 0;
    int32_t                    deopt_host_res_slot_off = -1, deopt_out_ptr_slot_off = -1;
    uint8_t                    deopt_frame_flags = 0;
    arena_vec<VRegBank>        vreg_banks;
    arena_vec<ConstPoolEntry>  const_pool;
    arena_vec<uint16_t>        call_arg_pool;
    arena_vec<deopt_slot_spec> deopt_bindings;
    arena_vec<deopt_site_plan> deopt_plans;
    arena_vec<MachInst>        insts;

    explicit MachProgramData(compile_arena& a) noexcept :
        vreg_banks(a), const_pool(a), call_arg_pool(a), deopt_bindings(a), deopt_plans(a),
        insts(a) {}
};

/// Arena-backed Unified64 machine IR program builder.
class MachProgram : public MachProgramData {
    compile_arena* arena_       = nullptr;
    uint32_t       fixed_bytes_ = 0, cur_line_ = 0;
    uint16_t       cur_sid_ = 0;

    [[nodiscard]] uint32_t rl(uint32_t ln) const noexcept { return ln == ~0u ? cur_line_ : ln; }
    [[nodiscard]] uint16_t rs(uint32_t s) const noexcept {
        return s == ~0u ? cur_sid_ : uint16_t(s);
    }
    void put(
        MachOp op, uint16_t d, uint16_t l, uint16_t r, int32_t imm, uint32_t ln, uint32_t s
    ) noexcept {
        MachInst mi{};
        mi.op      = op;
        mi.dst     = d;
        mi.lhs     = l;
        mi.rhs     = r;
        mi.ssa_id  = rs(s);
        mi.imm32   = imm;
        mi.py_line = rl(ln);
        emit(mi);
    }
    uint16_t def(
        MachOp op, bool fp, uint16_t l, uint16_t r, int32_t imm, uint32_t ln, uint32_t s
    ) noexcept {
        const uint16_t d = new_vreg(fp);
        return put(op, d, l, r, imm, ln, s), d;
    }
    void put_br(
        MachOp   op,
        CondCode cc,
        uint16_t l,
        uint16_t r,
        int32_t  imm,
        uint16_t lbl,
        uint32_t ln,
        uint32_t s
    ) noexcept {
        MachInst mi{};
        mi.op           = op;
        mi.cond         = cc;
        mi.lhs          = l;
        mi.rhs          = r;
        mi.target_label = lbl;
        mi.ssa_id       = rs(s);
        mi.imm32        = imm;
        mi.py_line      = rl(ln);
        emit(mi);
    }

public:
    explicit MachProgram(compile_arena& a) noexcept : MachProgramData(a), arena_(&a) {}
    MachProgram(const MachProgram&)                = delete;
    MachProgram& operator=(const MachProgram&)     = delete;
    MachProgram(MachProgram&&) noexcept            = default;
    MachProgram& operator=(MachProgram&&) noexcept = default;

    [[nodiscard]] compile_arena& arena() const noexcept { return *arena_; }
    [[nodiscard]] bool           oom() const noexcept { return arena_->oom(); }
    [[nodiscard]] uint32_t scratch_bytes() const noexcept { return (fixed_bytes_ + 7u) & ~7u; }
    [[nodiscard]] VRegBank vreg_bank(uint16_t v) const noexcept { return vreg_banks[v]; }
    void                   set_loc(uint32_t ln, uint32_t sid = 0) noexcept {
        cur_line_ = ln;
        cur_sid_  = uint16_t(sid);
    }
    [[nodiscard]] uint32_t cur_line() const noexcept { return cur_line_; }
    [[nodiscard]] uint16_t cur_sid() const noexcept { return cur_sid_; }

    [[nodiscard]] int32_t resolve_slot_offset(int32_t off) const noexcept {
        return (off >= 0 && uint32_t(off) + 8u <= scratch_bytes()) ? off : -1;
    }
    FrameSlot alloc_slot(uint32_t bytes = 8, uint32_t align = 8) noexcept {
        const uint32_t a = align < 8u ? 8u : align;
        fixed_bytes_     = (fixed_bytes_ + a - 1u) & ~(a - 1u);
        const FrameSlot s{static_cast<int32_t>(fixed_bytes_), (bytes + 7u) & ~7u};
        fixed_bytes_ += s.bytes;
        return s;
    }
    uint16_t new_vreg(VRegBank bank) noexcept {
        if (num_vregs == kInvalidVReg || !vreg_banks.push_back(bank))
            return arena_->mark_oom(), kInvalidVReg;
        return num_vregs++;
    }
    uint16_t new_vreg(bool fp = false) noexcept {
        return new_vreg(fp ? VRegBank::Fpr64 : VRegBank::Gpr64);
    }
    uint16_t new_label() noexcept {
        return num_labels == 0xFFFFu ? (arena_->mark_oom(), 0xFFFFu) : num_labels++;
    }
    uint16_t add_const_u64(uint64_t bits, const char* lbl = "") noexcept {
        for (size_t i = 0; i < const_pool.size(); ++i)
            if (const_pool[i].raw_bits == bits) return static_cast<uint16_t>(i);
        if (const_pool.size() >= 0xFFFFu) return arena_->mark_oom(), 0;
        const auto id = static_cast<uint16_t>(const_pool.size());
        return const_pool.push_back({bits, lbl ? lbl : ""}) ? id : 0;
    }
    uint16_t push_call_args(std::span<const uint16_t> args) noexcept {
        if (args.size() > 0xFFFFu || call_arg_pool.size() > 0xFFFFu - args.size())
            return arena_->mark_oom(), 0;
        const auto off = static_cast<uint16_t>(call_arg_pool.size());
        return call_arg_pool.append(args) ? off : 0;
    }
    uint16_t push_call_args(std::initializer_list<uint16_t> a) noexcept {
        return push_call_args({a.begin(), a.size()});
    }
    [[nodiscard]] std::span<const uint16_t> call_args_of(const MachInst& ins) const noexcept {
        const size_t end = size_t(ins.call_arg_off) + ins.num_call_args;
        if (ins.num_call_args == 0 || end > call_arg_pool.size()) return {};
        return {call_arg_pool.data() + ins.call_arg_off, ins.num_call_args};
    }
    [[nodiscard]] uint32_t add_deopt_plan(
        uint16_t cp, uint16_t fk, uint32_t len, std::span<const deopt_slot_spec> sp
    ) noexcept {
        if (sp.size() > UINT16_MAX || deopt_plans.size() >= UINT16_MAX
            || deopt_bindings.size() > UINT32_MAX - sp.size())
            return arena_->mark_oom(), UINT32_MAX;
        const auto bs = static_cast<uint32_t>(deopt_bindings.size());
        if (!sp.empty() && !deopt_bindings.append(sp)) return UINT32_MAX;
        const auto idx = static_cast<uint32_t>(deopt_plans.size());
        return deopt_plans.push_back({len, bs, uint16_t(sp.size()), cp, fk, 0u}) ? idx : UINT32_MAX;
    }
    [[nodiscard]] std::span<const deopt_slot_spec> deopt_specs_of(
        const MachInst& ins
    ) const noexcept {
        if (ins.op != MachOp::DeoptSpill || ins.imm32 < 0
            || size_t(ins.imm32) >= deopt_plans.size())
            return {};
        const auto& pl = deopt_plans[size_t(ins.imm32)];
        if (size_t(pl.binding_start) + pl.binding_count > deopt_bindings.size()) return {};
        return {deopt_bindings.data() + pl.binding_start, pl.binding_count};
    }
    [[nodiscard]] bool finalize_deopt_meta() noexcept {
        if (deopt_plans.empty()) return true;
        const size_t bytes = sizeof(deopt_meta_header)
                             + deopt_plans.size() * sizeof(deopt_meta_site)
                             + deopt_bindings.size() * sizeof(deopt_meta_binding);
        const size_t words = bytes / 8u;
        if (words == 0u || words > UINT16_MAX || const_pool.size() > 0xFFFFu - words)
            return arena_->mark_oom(), false;
        deopt_meta_cp_words = static_cast<uint16_t>(words);
        deopt_meta_cp_start = static_cast<uint16_t>(const_pool.size());
        for (size_t i = 0; i < words; ++i)
            if (!const_pool.push_back({0ULL, "deopt_meta"})) return false;
        return true;
    }

    void emit(MachInst mi) noexcept { (void)insts.push_back(mi); }
    void emit_mi(
        MachOp   op,
        uint16_t d   = kInvalidVReg,
        uint16_t l   = kInvalidVReg,
        uint16_t r   = kInvalidVReg,
        int32_t  imm = 0
    ) noexcept {
        put(op, d, l, r, imm, ~0u, ~0u);
    }
    uint16_t def_mi(
        MachOp op, bool fp, uint16_t l = kInvalidVReg, uint16_t r = kInvalidVReg, int32_t imm = 0
    ) noexcept {
        return def(op, fp, l, r, imm, ~0u, ~0u);
    }
    uint16_t def_ovf(MachOp op, uint16_t l, uint16_t r, uint16_t lbl) noexcept {
        const uint16_t d = new_vreg(false);
        MachInst       mi{};
        mi.op           = op;
        mi.dst          = d;
        mi.lhs          = l;
        mi.rhs          = r;
        mi.target_label = lbl;
        mi.ssa_id       = cur_sid_;
        mi.py_line      = cur_line_;
        return emit(mi), d;
    }
    void emit_br_op(MachOp op, uint16_t v, uint16_t lbl) noexcept {
        put_br(op, CondCode::Eq, v, kInvalidVReg, 0, lbl, ~0u, ~0u);
    }
    void emit_ret(MachOp op, uint16_t v) noexcept {
        put(op, kInvalidVReg, v, kInvalidVReg, 0, 0, 0);
    }
    void emit_fence(uint8_t order) noexcept {
        MachInst mi{};
        mi.op      = MachOp::MemBarrier;
        mi.aux     = order;
        mi.ssa_id  = cur_sid_;
        mi.py_line = cur_line_;
        emit(mi);
    }
    void emit_deopt_spill(uint32_t plan_idx) noexcept {
        MachInst mi{};
        mi.op           = MachOp::DeoptSpill;
        mi.is_cold_call = 1;
        mi.imm32        = static_cast<int32_t>(plan_idx);
        emit(mi);
    }
    uint16_t imm_i64(int64_t v, uint32_t ln = ~0u, uint32_t sid = ~0u) noexcept {
        if (v >= -65536 && v <= 65535) {
            const uint16_t r = new_vreg(false);
            MachInst       mi{};
            mi.op      = MachOp::MovImm64;
            mi.dst     = r;
            mi.ssa_id  = rs(sid);
            mi.imm64   = static_cast<int32_t>(v);
            mi.py_line = rl(ln);
            return emit(mi), r;
        }
        return ld_cp(add_const_u64(static_cast<uint64_t>(v), "imm64"), ln, sid);
    }
    uint16_t ld_cp(uint16_t ci, uint32_t ln = ~0u, uint32_t sid = ~0u) noexcept {
        const uint16_t r = new_vreg(false);
        MachInst       mi{};
        mi.op        = MachOp::LoadConstPool;
        mi.dst       = r;
        mi.const_idx = ci;
        mi.ssa_id    = rs(sid);
        mi.py_line   = rl(ln);
        return emit(mi), r;
    }
    uint16_t imm_f64(double v, uint32_t ln = ~0u, uint32_t sid = ~0u) noexcept {
        const uint16_t r = new_vreg(true);
        MachInst       mi{};
        mi.op        = MachOp::LoadConstF64;
        mi.dst       = r;
        mi.const_idx = add_const_u64(std::bit_cast<uint64_t>(v), "f64");
        mi.ssa_id    = rs(sid);
        mi.py_line   = rl(ln);
        return emit(mi), r;
    }
    uint16_t slot_addr(
        FrameSlot s, uint32_t idx = 0, uint32_t ln = ~0u, uint32_t sid = ~0u
    ) noexcept {
        const int32_t off
            = (s.offset >= 0 && (idx + 1u) * 8u <= s.bytes) ? s.offset + int32_t(idx * 8u) : -1;
        return def(MachOp::StackSlotAddr, false, kInvalidVReg, kInvalidVReg, off, ln, sid);
    }
    uint16_t ld_i64(uint16_t b, int32_t off, uint32_t ln = ~0u, uint32_t sid = ~0u) noexcept {
        return def(MachOp::LoadI64, false, b, kInvalidVReg, off, ln, sid);
    }
    uint16_t ld_u16(uint16_t b, int32_t off, uint32_t ln = ~0u, uint32_t sid = ~0u) noexcept {
        return def(MachOp::LoadU16, false, b, kInvalidVReg, off, ln, sid);
    }
    uint16_t ld_f64(uint16_t b, int32_t off, uint32_t ln = ~0u, uint32_t sid = ~0u) noexcept {
        return def(MachOp::LoadF64, true, b, kInvalidVReg, off, ln, sid);
    }
    void st_i64(
        uint16_t b, int32_t off, uint16_t v, uint32_t ln = ~0u, uint32_t sid = ~0u
    ) noexcept {
        put(MachOp::StoreI64, kInvalidVReg, b, v, off, ln, sid);
    }
    void st_f64(
        uint16_t b, int32_t off, uint16_t v, uint32_t ln = ~0u, uint32_t sid = ~0u
    ) noexcept {
        put(MachOp::StoreF64, kInvalidVReg, b, v, off, ln, sid);
    }
    uint16_t bin_i64(
        MachOp op, uint16_t a, uint16_t b, uint32_t ln = ~0u, uint32_t sid = ~0u
    ) noexcept {
        return def(op, false, a, b, 0, ln, sid);
    }
    uint16_t bin_f64(
        MachOp op, uint16_t a, uint16_t b, uint32_t ln = ~0u, uint32_t sid = ~0u
    ) noexcept {
        return def(op, true, a, b, 0, ln, sid);
    }
    uint16_t add_imm(uint16_t a, int32_t imm, uint32_t ln = ~0u, uint32_t sid = ~0u) noexcept {
        return def(MachOp::AddImmI64, false, a, kInvalidVReg, imm, ln, sid);
    }
    uint16_t and_imm(uint16_t a, int32_t m, uint32_t ln = ~0u, uint32_t sid = ~0u) noexcept {
        return def(MachOp::AndImmI64, false, a, kInvalidVReg, m, ln, sid);
    }
    uint16_t sh_imm(
        ShiftKind sk, uint16_t a, int32_t sh, uint32_t ln = ~0u, uint32_t sid = ~0u
    ) noexcept {
        const uint16_t r = new_vreg(false);
        MachInst       mi{};
        mi.op      = MachOp::ShiftImmI64;
        mi.aux     = static_cast<uint8_t>(sk);
        mi.dst     = r;
        mi.lhs     = a;
        mi.ssa_id  = rs(sid);
        mi.imm32   = sh;
        mi.py_line = rl(ln);
        return emit(mi), r;
    }
    void br_cmp(
        CondCode cc, uint16_t a, uint16_t b, uint16_t l, uint32_t ln = ~0u, uint32_t s = ~0u
    ) noexcept {
        put_br(MachOp::BranchCmpI64, cc, a, b, 0, l, ln, s);
    }
    void br_cmp_imm(
        CondCode cc, uint16_t a, int32_t v, uint16_t l, uint32_t ln = ~0u, uint32_t s = ~0u
    ) noexcept {
        put_br(MachOp::BranchCmpImmI64, cc, a, kInvalidVReg, v, l, ln, s);
    }
    void br_fcmp(
        CondCode cc, uint16_t a, uint16_t b, uint16_t l, uint32_t ln = ~0u, uint32_t s = ~0u
    ) noexcept {
        put_br(MachOp::BranchCmpF64, cc, a, b, 0, l, ln, s);
    }
    void mark(uint16_t lbl, uint32_t ln = ~0u) noexcept {
        put_br(MachOp::Label, CondCode::Eq, kInvalidVReg, kInvalidVReg, 0, lbl, ln, 0);
    }
    void mark_cold(uint16_t lbl, uint32_t ln = 0) noexcept {
        MachInst mi{};
        mi.op            = MachOp::Label;
        mi.is_cold_label = 1;
        mi.target_label  = lbl;
        mi.py_line       = ln;
        emit(mi);
    }
    void jmp(uint16_t lbl, uint32_t ln = ~0u, uint32_t s = ~0u) noexcept {
        put_br(MachOp::Jump, CondCode::Eq, kInvalidVReg, kInvalidVReg, 0, lbl, ln, s);
    }
};
static_assert(std::is_trivially_destructible_v<MachProgram>);

struct AsmLineRecord {
    uint32_t    code_offset = 0, ssa_id = 0, py_line = 0;
    std::string hex_bytes, mnemonic;
};

struct VRegAllocationInfo {
    uint16_t vreg     = 0;
    VRegBank bank     = VRegBank::Gpr64;
    bool     is_float = false, spilled = false;
    uint8_t  phys_reg     = 0xFF;
    int32_t  spill_offset = 0;
    uint32_t live_start = 0, live_end = 0;
};

struct InspectArtifact {
    std::vector<VRegAllocationInfo> reg_alloc;
    std::vector<AsmLineRecord>      disasm;
};

struct mach_pc_mark {
    uint32_t code_offset = 0, ssa_id = 0;
};

struct CompiledArtifact {
    TargetArch arch             = TargetArch::ARM64;
    uint32_t   const_pool_bytes = 0, entry_offset = 0, hot_code_bytes = 0, spill_bytes = 0;
    uint16_t   spilled_vregs = 0, pad_u16 = 0;
    std::span<const uint8_t>      raw_buffer;
    std::span<const uint32_t>     tramp_relocs;
    std::span<const mach_pc_mark> pc_marks;
    const char*                   error = nullptr;

    [[nodiscard]] bool           ok() const noexcept { return !error || error[0] == '\0'; }
    [[nodiscard]] const uint8_t* code_bytes() const noexcept {
        return raw_buffer.size() >= entry_offset ? raw_buffer.data() + entry_offset : nullptr;
    }
    [[nodiscard]] size_t code_size() const noexcept {
        return raw_buffer.size() >= entry_offset ? raw_buffer.size() - entry_offset : 0u;
    }
};

[[nodiscard]] SimdMode         default_simd_mode(TargetArch arch) noexcept;
[[nodiscard]] CompiledArtifact compile_mach_program(
    const MachProgram& p, TargetArch a, CompileOptions o, InspectArtifact* out = nullptr
) noexcept;
[[nodiscard]] CompiledArtifact compile_mach_program(
    const MachProgram& p, TargetArch a, InspectArtifact* out = nullptr
) noexcept;

}   // namespace v16::substrate
