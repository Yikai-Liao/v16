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
    const auto i = static_cast<size_t>(op);
    return i < K_MACH_OP_COUNT ? K_MACH_OP_TABLE[i].name : std::string_view{"<invalid>"};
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
    uint8_t                    num_params = 0, deopt_frame_flags = 0;
    uint16_t                   num_vregs = 0, num_labels = 0;
    uint16_t                   deopt_meta_cp_start = 0xFFFFu, deopt_meta_cp_words = 0;
    uint64_t                   deopt_spill_fn_addr = 0, deopt_spill_ctx_addr = 0;
    int32_t                    deopt_host_res_slot_off = -1, deopt_out_ptr_slot_off = -1;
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
    using enum MachOp;
    using u16                = uint16_t;
    using u32                = uint32_t;
    using i32                = int32_t;
    using u16_span           = std::span<const u16>;
    using spec_span          = std::span<const deopt_slot_spec>;
    static constexpr u16 kNo = kInvalidVReg;

    compile_arena* arena_       = nullptr;
    u32            fixed_bytes_ = 0, cur_line_ = 0;
    u16            cur_sid_ = 0;

    [[nodiscard]] u32 rl(u32 ln) const noexcept { return ln == ~0u ? cur_line_ : ln; }
    [[nodiscard]] u16 rs(u32 s) const noexcept { return s == ~0u ? cur_sid_ : u16(s); }
    [[nodiscard]] u16 fail_u16(u16 v = 0) noexcept {
        arena_->mark_oom();
        return v;
    }

    [[nodiscard]] MachInst mk(MachOp op, u32 ln = ~0u, u32 s = ~0u) const noexcept {
        return {.op = op, .ssa_id = rs(s), .py_line = rl(ln)};
    }
    void put(MachOp op, u16 d, u16 l, u16 r, i32 m = 0, u32 ln = ~0u, u32 s = ~0u) noexcept {
        emit(
            {.op = op, .dst = d, .lhs = l, .rhs = r, .ssa_id = rs(s), .imm32 = m, .py_line = rl(ln)}
        );
    }
    void put_m(MachOp op, u16 l, u16 r, i32 m, u32 ln, u32 s) noexcept {
        put(op, kNo, l, r, m, ln, s);
    }
    u16 def_ins(bool fp, MachInst m) noexcept {
        m.dst = new_vreg(fp);
        emit(m);
        return m.dst;
    }
    u16 def(MachOp op, bool fp, u16 l, u16 r, i32 m = 0, u32 ln = ~0u, u32 s = ~0u) noexcept {
        const u16 d = new_vreg(fp);
        put(op, d, l, r, m, ln, s);
        return d;
    }
    u16 def_g(MachOp op, u16 l, u16 r, i32 m, u32 ln, u32 s) noexcept {
        return def(op, false, l, r, m, ln, s);
    }
    u16 def_f(MachOp op, u16 l, u16 r, i32 m, u32 ln, u32 s) noexcept {
        return def(op, true, l, r, m, ln, s);
    }
    void put_br(
        MachOp op, CondCode c, u16 l, u16 r, i32 m, u16 b, u32 ln = ~0u, u32 s = ~0u
    ) noexcept {
        MachInst mi     = mk(op, ln, s);
        mi.cond         = c;
        mi.lhs          = l;
        mi.rhs          = r;
        mi.target_label = b;
        mi.imm32        = m;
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
    [[nodiscard]] u32      scratch_bytes() const noexcept { return (fixed_bytes_ + 7u) & ~7u; }
    [[nodiscard]] VRegBank vreg_bank(u16 v) const noexcept { return vreg_banks[v]; }
    [[nodiscard]] u32      cur_line() const noexcept { return cur_line_; }
    [[nodiscard]] u16      cur_sid() const noexcept { return cur_sid_; }
    void                   set_loc(u32 ln, u32 sid = 0) noexcept {
        cur_line_ = ln;
        cur_sid_  = u16(sid);
    }

    [[nodiscard]] i32 resolve_slot_offset(i32 off) const noexcept {
        return (off >= 0 && u32(off) + 8u <= scratch_bytes()) ? off : -1;
    }
    FrameSlot alloc_slot(u32 bytes = 8, u32 align = 8) noexcept {
        const u32 a  = align < 8u ? 8u : align;
        fixed_bytes_ = (fixed_bytes_ + a - 1u) & ~(a - 1u);
        const FrameSlot s{i32(fixed_bytes_), (bytes + 7u) & ~7u};
        fixed_bytes_ += s.bytes;
        return s;
    }
    u16 new_vreg(VRegBank bank) noexcept {
        if (num_vregs == kNo || !vreg_banks.push_back(bank)) return fail_u16(kNo);
        return num_vregs++;
    }
    u16 new_vreg(bool fp = false) noexcept {
        return new_vreg(fp ? VRegBank::Fpr64 : VRegBank::Gpr64);
    }
    u16 new_label() noexcept { return num_labels < 0xFFFFu ? num_labels++ : fail_u16(0xFFFFu); }

    u16 add_const_u64(uint64_t bits, const char* lbl = "") noexcept {
        for (size_t i = 0; i < const_pool.size(); ++i)
            if (const_pool[i].raw_bits == bits) return u16(i);
        if (const_pool.size() >= 0xFFFFu) return fail_u16();
        const auto id = u16(const_pool.size());
        return const_pool.push_back({bits, lbl ? lbl : ""}) ? id : 0;
    }
    u16 push_call_args(u16_span a) noexcept {
        if (a.size() > 0xFFFFu || call_arg_pool.size() > 0xFFFFu - a.size()) return fail_u16();
        const auto off = u16(call_arg_pool.size());
        return call_arg_pool.append(a) ? off : 0;
    }
    u16 push_call_args(std::initializer_list<u16> a) noexcept {
        return push_call_args({a.begin(), a.size()});
    }

    [[nodiscard]] u16_span call_args_of(const MachInst& ins) const noexcept {
        const size_t end = size_t(ins.call_arg_off) + ins.num_call_args;
        if (!ins.num_call_args || end > call_arg_pool.size()) return {};
        return {call_arg_pool.data() + ins.call_arg_off, ins.num_call_args};
    }
    [[nodiscard]] u32 add_deopt_plan(u16 cp, u16 fk, u32 len, spec_span sp) noexcept {
        if (sp.size() > UINT16_MAX || deopt_plans.size() >= UINT16_MAX
            || deopt_bindings.size() > UINT32_MAX - sp.size()) {
            arena_->mark_oom();
            return UINT32_MAX;
        }
        const auto bs = u32(deopt_bindings.size());
        if (!sp.empty() && !deopt_bindings.append(sp)) return UINT32_MAX;
        const auto idx = u32(deopt_plans.size());
        return deopt_plans.push_back({len, bs, u16(sp.size()), cp, fk, 0u}) ? idx : UINT32_MAX;
    }
    [[nodiscard]] spec_span deopt_specs_of(const MachInst& ins) const noexcept {
        if (ins.op != DeoptSpill || ins.imm32 < 0 || size_t(ins.imm32) >= deopt_plans.size())
            return {};
        const auto& pl = deopt_plans[size_t(ins.imm32)];
        if (size_t(pl.binding_start) + pl.binding_count > deopt_bindings.size()) return {};
        return {deopt_bindings.data() + pl.binding_start, pl.binding_count};
    }
    [[nodiscard]] bool finalize_deopt_meta() noexcept {
        if (deopt_plans.empty()) return true;
        const size_t w = (sizeof(deopt_meta_header) + deopt_plans.size() * sizeof(deopt_meta_site)
                          + deopt_bindings.size() * sizeof(deopt_meta_binding))
                         / 8u;
        if (!w || w > UINT16_MAX || const_pool.size() > 0xFFFFu - w) {
            arena_->mark_oom();
            return false;
        }
        deopt_meta_cp_words = u16(w);
        deopt_meta_cp_start = u16(const_pool.size());
        for (size_t i = 0; i < w; ++i)
            if (!const_pool.push_back({0ULL, "deopt_meta"})) return false;
        return true;
    }

    void emit(MachInst mi) noexcept { (void)insts.push_back(mi); }
    void emit_mi(MachOp o, u16 d = kNo, u16 l = kNo, u16 r = kNo, i32 m = 0) { put(o, d, l, r, m); }
    u16  def_mi(MachOp o, bool fp, u16 l = kNo, u16 r = kNo, i32 m = 0) {
        return def(o, fp, l, r, m);
    }
    void br_z(u16 v, u16 lb) { put_br(BranchZero, CondCode::Eq, v, kNo, 0, lb); }
    void br_nz(u16 v, u16 lb) { put_br(BranchNonZero, CondCode::Eq, v, kNo, 0, lb); }
    void mov_v(bool fp, u16 d, u16 s) { put(fp ? MovF64 : MovReg, d, s, kNo, 0); }
    void emit_ret(MachOp op, u16 v) { put(op, kNo, v, kNo, 0, 0, 0); }

    u16 def_ovf(MachOp op, u16 l, u16 r, u16 b) {
        MachInst m     = mk(op);
        m.lhs          = l;
        m.rhs          = r;
        m.target_label = b;
        return def_ins(false, m);
    }
    void emit_fence(uint8_t o) {
        emit({.op = MemBarrier, .aux = o, .ssa_id = cur_sid_, .py_line = cur_line_});
    }
    u16 emit_cmp(bool fp, CondCode cc, u16 a, u16 b) {
        MachInst m = mk(fp ? CmpF64 : CmpI64);
        m.cond     = cc;
        m.lhs      = a;
        m.rhs      = b;
        return def_ins(false, m);
    }
    u16 emit_sel(bool fp, u16 tv, u16 fv, u16 cv) {
        MachInst m = mk(fp ? SelectF64 : SelectI64);
        m.lhs      = tv;
        m.rhs      = fv;
        m.fn_vreg  = cv;
        return def_ins(fp, m);
    }
    void emit_deopt_spill(u32 idx) {
        emit({.op = DeoptSpill, .is_cold_call = 1, .imm32 = i32(idx)});
    }
    u16 ld_cp(u16 ci, u32 l = ~0u, u32 s = ~0u) {
        MachInst m  = mk(LoadConstPool, l, s);
        m.const_idx = ci;
        return def_ins(false, m);
    }
    u16 imm_i64(int64_t v, u32 l = ~0u, u32 s = ~0u) {
        if (v < -65536 || v > 65535) return ld_cp(add_const_u64(uint64_t(v), "imm64"), l, s);
        MachInst m = mk(MovImm64, l, s);
        m.imm64    = i32(v);
        return def_ins(false, m);
    }
    u16 imm_f64(double v, u32 l = ~0u, u32 s = ~0u) {
        MachInst m  = mk(LoadConstF64, l, s);
        m.const_idx = add_const_u64(std::bit_cast<uint64_t>(v), "f64");
        return def_ins(true, m);
    }
    u16 slot_addr(FrameSlot s, u32 i = 0, u32 l = ~0u, u32 id = ~0u) {
        const i32 o = (s.offset >= 0 && (i + 1u) * 8u <= s.bytes) ? s.offset + i32(i * 8u) : -1;
        return def_g(StackSlotAddr, kNo, kNo, o, l, id);
    }
    u16 sh_imm(ShiftKind sk, u16 a, i32 sh, u32 l = ~0u, u32 s = ~0u) {
        MachInst m = mk(ShiftImmI64, l, s);
        m.aux      = uint8_t(sk);
        m.lhs      = a;
        m.imm32    = sh;
        return def_ins(false, m);
    }
    void mark_cold(u16 lb, u32 l = 0) {
        emit({.op = Label, .is_cold_label = 1, .target_label = lb, .py_line = l});
    }

    u16  ld_i64(u16 b, i32 o, u32 l = ~0u, u32 s = ~0u) { return def_g(LoadI64, b, kNo, o, l, s); }
    u16  ld_u16(u16 b, i32 o, u32 l = ~0u, u32 s = ~0u) { return def_g(LoadU16, b, kNo, o, l, s); }
    u16  ld_f64(u16 b, i32 o, u32 l = ~0u, u32 s = ~0u) { return def_f(LoadF64, b, kNo, o, l, s); }
    void st_i64(u16 b, i32 o, u16 v, u32 l = ~0u, u32 s = ~0u) { put_m(StoreI64, b, v, o, l, s); }
    void st_f64(u16 b, i32 o, u16 v, u32 l = ~0u, u32 s = ~0u) { put_m(StoreF64, b, v, o, l, s); }
    u16  bin_i64(MachOp o, u16 a, u16 b, u32 l = ~0u, u32 s = ~0u) {
        return def_g(o, a, b, 0, l, s);
    }
    u16 bin_f64(MachOp o, u16 a, u16 b, u32 l = ~0u, u32 s = ~0u) {
        return def_f(o, a, b, 0, l, s);
    }
    u16 add_imm(u16 a, i32 m, u32 l = ~0u, u32 s = ~0u) {
        return def_g(AddImmI64, a, kNo, m, l, s);
    }
    u16 and_imm(u16 a, i32 m, u32 l = ~0u, u32 s = ~0u) {
        return def_g(AndImmI64, a, kNo, m, l, s);
    }
    void br_cmp(CondCode c, u16 a, u16 b, u16 lb, u32 l = ~0u, u32 s = ~0u) {
        put_br(BranchCmpI64, c, a, b, 0, lb, l, s);
    }
    void br_cmp_imm(CondCode c, u16 a, i32 v, u16 lb, u32 l = ~0u, u32 s = ~0u) {
        put_br(BranchCmpImmI64, c, a, kNo, v, lb, l, s);
    }
    void br_fcmp(CondCode c, u16 a, u16 b, u16 lb, u32 l = ~0u, u32 s = ~0u) {
        put_br(BranchCmpF64, c, a, b, 0, lb, l, s);
    }
    void mark(u16 lb, u32 l = ~0u) { put_br(Label, CondCode::Eq, kNo, kNo, 0, lb, l, 0); }
    void jmp(u16 lb, u32 l = ~0u, u32 s = ~0u) {
        put_br(Jump, CondCode::Eq, kNo, kNo, 0, lb, l, s);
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
    const MachProgram& prog, TargetArch arch, CompileOptions opts, InspectArtifact* io = nullptr
) noexcept;
[[nodiscard]] CompiledArtifact compile_mach_program(
    const MachProgram& prog, TargetArch arch, InspectArtifact* io = nullptr
) noexcept;

}   // namespace v16::substrate
