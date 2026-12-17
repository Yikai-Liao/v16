// SPDX-License-Identifier: MIT
#pragma once

// ============================================================================
// Unified64 Machine IR (`ARM64` & `X86_64` 100% Symmetric Contract, Zero Nop)
// ----------------------------------------------------------------------------
// Every `MachOp` lowers identically on ARM64 and x86_64 with Hot/Cold two-pass
// layout, exact caller-saved register preservation, pinned `R_TLS` (`x19`/
// `rbx`), 16-arg call pools, and intra-bundle calls while keeping `MachInst`
// compact at 32 B.
//
// Production compiles are 100% arena-backed via `compile_arena` (zero heap
// allocations, trivially destructible `MachProgram` and `CompiledArtifact`).
// Heap-owning disassembly and register-allocation tables live in optional
// `InspectArtifact*` populated only when requested (`dry_run` / `inspect`).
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
#include <utility>
#include <vector>

#include "substrate/abi.hpp"
#include "substrate/arch_traits.hpp"
#include "substrate/runtime/arena.hpp"

namespace v16::substrate {

enum class VRegBank : uint8_t { Gpr64 = 0, Fpr64 = 1 };

enum class OpBank : uint8_t { None = 0, Gpr64 = 1, Fpr64 = 2, Dynamic = 3 };

enum class SimdMode : uint8_t { None = 0, Neon128 = 1, Sse2_128 = 2, Avx2_256 = 3 };

struct CompileOptions {
    SimdMode simd_mode = SimdMode::None;
    bool allow_fma = false;
    bool allow_fp_reassoc = false;
    bool allow_pmost_abi = host_supports_pmost();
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
inline constexpr uint32_t MEM_READ       = 1u << 6;
inline constexpr uint32_t MEM_WRITE      = 1u << 7;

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

[[nodiscard]] constexpr std::string_view mach_op_name(MachOp op) noexcept {
    const size_t idx = static_cast<size_t>(op);
    return (idx < K_MACH_OP_COUNT) ? K_MACH_OP_TABLE[idx].name : std::string_view{"<invalid>"};
}

enum class CondCode : uint8_t {
    Eq = 0, Ne = 1, Lt = 2, Le = 3, Gt = 4, Ge = 5,
    Ult = 6, Ule = 7, Ugt = 8, Uge = 9,
};

enum class ShiftKind : uint8_t { Shl = 0, ShrU = 1, Sar = 2 };
enum class RetKind : uint8_t { Void = 0, I64 = 1, F64 = 2 };
enum class BundleRelocKind : uint8_t { Arm64Branch26 = 0, X64Rel32 = 1 };

constexpr uint16_t kInvalidVReg = 0xFFFF;
constexpr uint8_t kMaxCallArgs = 16;
constexpr uint8_t kMaxBundleEntries = 4;
inline constexpr uint8_t SLAB_TRAMPOLINE_TARGET = 0xFFu;

struct MachInst {
    MachOp op = MachOp::MovImm64;
    CondCode cond = CondCode::Eq;
    uint8_t is_cold_call : 1 = 0;
    uint8_t aux : 3 = 0;            // ShiftKind or RetKind
    uint8_t is_cold_label : 1 = 0;  // Marks a cold Label for Hot/Cold 2-pass layout
    uint8_t is_pmost_call : 1 = 0;  // Clang preserve_most C leaf (CallConstPtrI64, GPR args only)
    uint8_t pad_ : 2 = 0;
    uint8_t num_call_args = 0;
    uint16_t dst = kInvalidVReg;
    uint16_t lhs = kInvalidVReg;
    uint16_t rhs = kInvalidVReg;
    uint16_t fn_vreg = kInvalidVReg; // SelectI64 / SelectF64 condition vreg
    uint16_t target_label = 0;       // branch label OR target entry idx for CallBundleEntry
    uint16_t const_idx = 0;
    uint16_t call_arg_off = 0;       // start offset in MachProgram::call_arg_pool
    uint16_t ssa_id = 0;
    int32_t imm32 = 0;
    int32_t imm64 = 0;               // MovImm64 sign-extended imm32 (>32-bit uses LoadConstPool)
    uint32_t py_line = 0;
};
static_assert(sizeof(MachInst) == 32, "MachInst must stay compact at 32 bytes");
static_assert(std::is_trivially_copyable_v<MachInst> && std::is_trivially_destructible_v<MachInst>);

[[nodiscard]] constexpr OpBank mach_op_dst_bank(const MachInst& ins) noexcept {
    const OpBank b = K_MACH_OP_TABLE[static_cast<uint8_t>(ins.op)].dst_bank;
    if (b != OpBank::Dynamic) return b;
    const auto rk = static_cast<RetKind>(ins.aux);
    if (rk == RetKind::Void) return OpBank::None;
    return (rk == RetKind::F64) ? OpBank::Fpr64 : OpBank::Gpr64;
}

struct ConstPoolEntry {
    uint64_t raw_bits = 0;
    const char* sym_label = "";
};
static_assert(std::is_trivially_copyable_v<ConstPoolEntry> &&
              std::is_trivially_destructible_v<ConstPoolEntry>);

struct InspectConstEntry {
    uint64_t raw_bits = 0;
    std::string sym_label;
};

struct BundleReloc {
    uint32_t code_offset = 0; // Byte offset relative to CompiledArtifact::entry_offset
    uint8_t target_idx = 0;   // Target entry index within materialized bundle
    BundleRelocKind kind = BundleRelocKind::Arm64Branch26;
};
static_assert(std::is_trivially_copyable_v<BundleReloc> &&
              std::is_trivially_destructible_v<BundleReloc>);

struct FrameSlot {
    static constexpr int32_t kGrowableArray = -2;
    int32_t offset = -1;
    uint32_t bytes = 0;
    constexpr bool valid() const noexcept {
        return offset >= 0 || offset == kGrowableArray;
    }
    constexpr uint32_t count_qwords() const noexcept { return bytes / 8u; }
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
inline constexpr uint8_t DEOPT_FRAME_SPILL_V2     = 1u << 2;

struct alignas(8) deopt_meta_header {
    uint64_t spill_fn_addr    = 0;
    uint64_t spill_ctx_addr = 0;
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
    RetKind ret_kind = RetKind::I64;
    bool needs_tls = false;
    uint8_t num_params = 0;
    uint16_t num_vregs = 0;
    uint16_t num_labels = 0;
    uint16_t tls_vreg = kInvalidVReg;
    uint16_t deopt_meta_cp_start = 0xFFFFu;
    uint16_t deopt_meta_cp_words = 0;
    uint64_t deopt_spill_fn_addr = 0;
    uint64_t deopt_spill_ctx_addr = 0;
    int32_t                    deopt_host_res_slot_off = -1;
    int32_t                    deopt_out_ptr_slot_off  = -1;
    uint8_t                    deopt_frame_flags       = 0;
    arena_vec<VRegBank> vreg_banks;
    arena_vec<ConstPoolEntry> const_pool;
    arena_vec<uint16_t> call_arg_pool;
    arena_vec<deopt_slot_spec> deopt_bindings;
    arena_vec<deopt_site_plan> deopt_plans;
    arena_vec<MachInst> insts;

    explicit MachProgramData(compile_arena& arena) noexcept
        : vreg_banks(arena),
          const_pool(arena),
          call_arg_pool(arena),
          deopt_bindings(arena),
          deopt_plans(arena),
          insts(arena) {}
};

class MachProgram : public MachProgramData {
    compile_arena* arena_ = nullptr;
    uint32_t fixed_bytes_ = 0;
    uint32_t array_qwords_ = 0;

public:
    // Compatibility shim solely for `cpp/src/v16/flat_ssa.cpp` checkpoint rollback until retired.
    struct LegacyVRegFloatResizeShim {
        arena_vec<VRegBank>* banks_ = nullptr;
        [[nodiscard]] bool resize(size_t n) noexcept { return banks_->resize(n); }
    } vreg_is_float;

    explicit MachProgram(compile_arena& arena) noexcept
        : MachProgramData(arena), arena_(&arena), vreg_is_float{&vreg_banks} {}

    MachProgram(const MachProgram&) = delete;
    MachProgram& operator=(const MachProgram&) = delete;
    MachProgram(MachProgram&& other) noexcept
        : MachProgramData(std::move(other)),
          arena_(other.arena_),
          fixed_bytes_(other.fixed_bytes_),
          array_qwords_(other.array_qwords_),
          vreg_is_float{&vreg_banks} {}
    MachProgram& operator=(MachProgram&& other) noexcept {
        if (this != &other) {
            MachProgramData::operator=(std::move(other));
            arena_ = other.arena_;
            fixed_bytes_ = other.fixed_bytes_;
            array_qwords_ = other.array_qwords_;
            vreg_is_float.banks_ = &vreg_banks;
        }
        return *this;
    }

    [[nodiscard]] compile_arena& arena() const noexcept { return *arena_; }
    [[nodiscard]] bool oom() const noexcept { return arena_->oom(); }

    [[nodiscard]] uint32_t fixed_scratch_bytes() const noexcept { return (fixed_bytes_ + 7u) & ~7u; }
    [[nodiscard]] uint32_t scratch_bytes() const noexcept {
        return fixed_scratch_bytes() + array_qwords_ * 8u;
    }

    [[nodiscard]] int32_t resolve_slot_offset(int32_t sym_off) const noexcept {
        if (sym_off >= 0) {
            return (static_cast<uint32_t>(sym_off) + 8u <= fixed_scratch_bytes()) ? sym_off : -1;
        }
        if (sym_off <= FrameSlot::kGrowableArray) {
            const auto idx = static_cast<uint32_t>(-(sym_off - FrameSlot::kGrowableArray));
            return (idx < array_qwords_) ? static_cast<int32_t>(fixed_scratch_bytes() + idx * 8u)
                                         : -1;
        }
        return -1;
    }

    FrameSlot alloc_slot(uint32_t bytes = 8, uint32_t align = 8) noexcept {
        const uint32_t a = (align < 8u) ? 8u : align;
        fixed_bytes_ = (fixed_bytes_ + a - 1u) & ~(a - 1u);
        FrameSlot s{static_cast<int32_t>(fixed_bytes_), (bytes + 7u) & ~7u};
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
            if (const_pool[i].raw_bits == bits) return static_cast<uint16_t>(i);
        }
        if (const_pool.size() >= 0xFFFFu) {
            arena_->mark_oom();
            return 0;
        }
        const auto id = static_cast<uint16_t>(const_pool.size());
        if (!const_pool.push_back(ConstPoolEntry{bits, label ? label : ""})) return 0;
        return id;
    }

    uint16_t push_call_args(std::span<const uint16_t> args) noexcept {
        if (args.size() > 0xFFFFu || call_arg_pool.size() > 0xFFFFu - args.size()) {
            arena_->mark_oom();
            return 0;
        }
        const auto off = static_cast<uint16_t>(call_arg_pool.size());
        if (!call_arg_pool.append(args)) return 0;
        return off;
    }

    uint16_t push_call_args(std::initializer_list<uint16_t> args) noexcept {
        return push_call_args(std::span<const uint16_t>(args.begin(), args.size()));
    }

    [[nodiscard]] std::span<const uint16_t> call_args_of(const MachInst& ins) const noexcept {
        if (ins.num_call_args == 0) return {};
        const size_t end = static_cast<size_t>(ins.call_arg_off) + ins.num_call_args;
        if (end > call_arg_pool.size()) return {};
        return {call_arg_pool.data() + ins.call_arg_off, ins.num_call_args};
    }

    [[nodiscard]] uint16_t reserve_const_words(uint16_t word_count,
                                               const char* label = "deopt_meta") noexcept {
        if (word_count == 0u) return 0xFFFFu;
        if (const_pool.size() > 0xFFFFu - word_count) {
            arena_->mark_oom();
            return 0xFFFFu;
        }
        const auto start = static_cast<uint16_t>(const_pool.size());
        for (uint16_t i = 0u; i < word_count; ++i) {
            if (!const_pool.push_back(ConstPoolEntry{0ULL, label ? label : ""})) return 0xFFFFu;
        }
        return start;
    }

    [[nodiscard]] uint32_t add_deopt_plan(uint16_t cp_id,
                                          uint16_t fault_kind,
                                          uint32_t spill_len,
                                          std::span<const deopt_slot_spec> specs) noexcept {
        if (specs.size() > UINT16_MAX || deopt_plans.size() >= UINT16_MAX ||
            deopt_bindings.size() > UINT32_MAX - specs.size()) {
            arena_->mark_oom();
            return UINT32_MAX;
        }
        const auto b_start = static_cast<uint32_t>(deopt_bindings.size());
        if (!specs.empty() && !deopt_bindings.append(specs)) return UINT32_MAX;
        const auto pidx = static_cast<uint32_t>(deopt_plans.size());
        if (!deopt_plans.push_back(deopt_site_plan{
                .spill_len = spill_len,
                .binding_start = b_start,
                .binding_count = static_cast<uint16_t>(specs.size()),
                .cp_id = cp_id,
                .fault_kind = fault_kind,
            })) {
            return UINT32_MAX;
        }
        return pidx;
    }

    [[nodiscard]] std::span<const deopt_slot_spec> deopt_specs_of(
        const MachInst& ins) const noexcept {
        if (ins.op != MachOp::DeoptSpill || ins.imm32 < 0) return {};
        const auto pidx = static_cast<size_t>(ins.imm32);
        if (pidx >= deopt_plans.size()) return {};
        const auto& pl = deopt_plans[pidx];
        if (static_cast<size_t>(pl.binding_start) + pl.binding_count > deopt_bindings.size()) {
            return {};
        }
        return {deopt_bindings.data() + pl.binding_start, pl.binding_count};
    }

    [[nodiscard]] bool finalize_deopt_meta() noexcept {
        if (deopt_plans.empty()) return true;
        const size_t total_bytes = sizeof(deopt_meta_header) +
                                   deopt_plans.size() * sizeof(deopt_meta_site) +
                                   deopt_bindings.size() * sizeof(deopt_meta_binding);
        const size_t words = total_bytes / sizeof(uint64_t);
        if (words > UINT16_MAX) {
            arena_->mark_oom();
            return false;
        }
        deopt_meta_cp_words = static_cast<uint16_t>(words);
        deopt_meta_cp_start = reserve_const_words(deopt_meta_cp_words);
        return deopt_meta_cp_start != 0xFFFFu;
    }

    void emit_deopt_spill(uint32_t plan_idx) noexcept {
        emit(MachInst{
            .op = MachOp::DeoptSpill,
            .is_cold_call = 1,
            .imm32 = static_cast<int32_t>(plan_idx),
        });
    }

    void emit(MachInst mi) noexcept { [[maybe_unused]] const bool ok = insts.push_back(mi); }

    uint16_t imm_i64(int64_t v, uint32_t line = 0, uint32_t sid = 0) noexcept {
        const uint16_t r = new_vreg(false);
        if (v >= -65536 && v <= 65535) {
            emit(MachInst{.op = MachOp::MovImm64,
                          .dst = r,
                          .ssa_id = static_cast<uint16_t>(sid),
                          .imm64 = static_cast<int32_t>(v),
                          .py_line = line});
        } else {
            const uint16_t ci = add_const_u64(static_cast<uint64_t>(v), "imm64");
            emit(MachInst{.op = MachOp::LoadConstPool,
                          .dst = r,
                          .const_idx = ci,
                          .ssa_id = static_cast<uint16_t>(sid),
                          .py_line = line});
        }
        return r;
    }

    uint16_t imm_f64(double v, uint32_t line = 0, uint32_t sid = 0) noexcept {
        const uint16_t r = new_vreg(true);
        emit(MachInst{.op = MachOp::LoadConstF64,
                      .dst = r,
                      .const_idx = add_const_u64(std::bit_cast<uint64_t>(v), "f64"),
                      .ssa_id = static_cast<uint16_t>(sid),
                      .py_line = line});
        return r;
    }

    uint16_t ld_cp(uint16_t ci, uint32_t line = 0, uint32_t sid = 0) noexcept {
        const uint16_t r = new_vreg(false);
        emit(MachInst{.op = MachOp::LoadConstPool,
                      .dst = r,
                      .const_idx = ci,
                      .ssa_id = static_cast<uint16_t>(sid),
                      .py_line = line});
        return r;
    }

    [[nodiscard]] MachInst make_slot_addr_inst(uint16_t dst, FrameSlot s, uint32_t elem_idx = 0,
                                               uint32_t line = 0, uint32_t sid = 0) const noexcept {
        int32_t off = -1;
        if (s.offset >= 0 && (elem_idx + 1u) * 8u <= s.bytes) {
            off = s.offset + static_cast<int32_t>(elem_idx * 8u);
        } else if (s.offset == FrameSlot::kGrowableArray && elem_idx < array_qwords_) {
            off = FrameSlot::kGrowableArray - static_cast<int32_t>(elem_idx);
        }
        return MachInst{.op = MachOp::StackSlotAddr,
                        .dst = dst,
                        .ssa_id = static_cast<uint16_t>(sid),
                        .imm32 = off,
                        .py_line = line};
    }

    uint16_t slot_addr(FrameSlot s, uint32_t elem_idx = 0, uint32_t line = 0,
                       uint32_t sid = 0) noexcept {
        const uint16_t r = new_vreg(false);
        emit(make_slot_addr_inst(r, s, elem_idx, line, sid));
        return r;
    }

    void insert_before_label(uint16_t lbl, std::span<const MachInst> seq) noexcept {
        if (seq.empty() || arena_->oom()) return;
        for (size_t i = 0; i < insts.size(); ++i) {
            if (insts[i].op == MachOp::Label && insts[i].target_label == lbl) {
                [[maybe_unused]] const bool ok = insts.insert_at(i, seq);
                return;
            }
        }
        std::abort();
    }

    uint16_t ld_i64(uint16_t b, int32_t off, uint32_t line = 0, uint32_t sid = 0) noexcept {
        const uint16_t r = new_vreg(false);
        emit(MachInst{.op = MachOp::LoadI64,
                      .dst = r,
                      .lhs = b,
                      .ssa_id = static_cast<uint16_t>(sid),
                      .imm32 = off,
                      .py_line = line});
        return r;
    }

    uint16_t ld_u16(uint16_t b, int32_t off, uint32_t line = 0, uint32_t sid = 0) noexcept {
        const uint16_t r = new_vreg(false);
        emit(MachInst{.op = MachOp::LoadU16,
                      .dst = r,
                      .lhs = b,
                      .ssa_id = static_cast<uint16_t>(sid),
                      .imm32 = off,
                      .py_line = line});
        return r;
    }

    uint16_t ld_f64(uint16_t b, int32_t off, uint32_t line = 0, uint32_t sid = 0) noexcept {
        const uint16_t r = new_vreg(true);
        emit(MachInst{.op = MachOp::LoadF64,
                      .dst = r,
                      .lhs = b,
                      .ssa_id = static_cast<uint16_t>(sid),
                      .imm32 = off,
                      .py_line = line});
        return r;
    }

    void st_i64(uint16_t b, int32_t off, uint16_t v, uint32_t line = 0, uint32_t sid = 0) noexcept {
        emit(MachInst{.op = MachOp::StoreI64,
                      .lhs = b,
                      .rhs = v,
                      .ssa_id = static_cast<uint16_t>(sid),
                      .imm32 = off,
                      .py_line = line});
    }

    void st_f64(uint16_t b, int32_t off, uint16_t v, uint32_t line = 0, uint32_t sid = 0) noexcept {
        emit(MachInst{.op = MachOp::StoreF64,
                      .lhs = b,
                      .rhs = v,
                      .ssa_id = static_cast<uint16_t>(sid),
                      .imm32 = off,
                      .py_line = line});
    }

    uint16_t bin_i64(MachOp op, uint16_t a, uint16_t b, uint32_t line = 0,
                     uint32_t sid = 0) noexcept {
        const uint16_t r = new_vreg(false);
        emit(MachInst{.op = op,
                      .dst = r,
                      .lhs = a,
                      .rhs = b,
                      .ssa_id = static_cast<uint16_t>(sid),
                      .py_line = line});
        return r;
    }

    uint16_t add_imm(uint16_t a, int32_t imm, uint32_t line = 0, uint32_t sid = 0) noexcept {
        const uint16_t r = new_vreg(false);
        emit(MachInst{.op = MachOp::AddImmI64,
                      .dst = r,
                      .lhs = a,
                      .ssa_id = static_cast<uint16_t>(sid),
                      .imm32 = imm,
                      .py_line = line});
        return r;
    }

    uint16_t and_imm(uint16_t a, int32_t mask, uint32_t line = 0, uint32_t sid = 0) noexcept {
        const uint16_t r = new_vreg(false);
        emit(MachInst{.op = MachOp::AndImmI64,
                      .dst = r,
                      .lhs = a,
                      .ssa_id = static_cast<uint16_t>(sid),
                      .imm32 = mask,
                      .py_line = line});
        return r;
    }

    uint16_t sh_imm(ShiftKind sk, uint16_t a, int32_t sh, uint32_t line = 0,
                    uint32_t sid = 0) noexcept {
        const uint16_t r = new_vreg(false);
        emit(MachInst{.op = MachOp::ShiftImmI64,
                      .aux = static_cast<uint8_t>(sk),
                      .dst = r,
                      .lhs = a,
                      .ssa_id = static_cast<uint16_t>(sid),
                      .imm32 = sh,
                      .py_line = line});
        return r;
    }

    uint16_t bin_f64(MachOp op, uint16_t a, uint16_t b, uint32_t line = 0,
                     uint32_t sid = 0) noexcept {
        const uint16_t r = new_vreg(true);
        emit(MachInst{.op = op,
                      .dst = r,
                      .lhs = a,
                      .rhs = b,
                      .ssa_id = static_cast<uint16_t>(sid),
                      .py_line = line});
        return r;
    }

    void br_cmp(CondCode cc, uint16_t a, uint16_t b, uint16_t lbl, uint32_t line = 0,
                uint32_t sid = 0) noexcept {
        emit(MachInst{.op = MachOp::BranchCmpI64,
                      .cond = cc,
                      .lhs = a,
                      .rhs = b,
                      .target_label = lbl,
                      .ssa_id = static_cast<uint16_t>(sid),
                      .py_line = line});
    }

    void br_cmp_imm(CondCode cc, uint16_t a, int32_t imm, uint16_t lbl, uint32_t line = 0,
                    uint32_t sid = 0) noexcept {
        emit(MachInst{.op = MachOp::BranchCmpImmI64,
                      .cond = cc,
                      .lhs = a,
                      .target_label = lbl,
                      .ssa_id = static_cast<uint16_t>(sid),
                      .imm32 = imm,
                      .py_line = line});
    }

    void br_fcmp(CondCode cc, uint16_t a, uint16_t b, uint16_t lbl, uint32_t line = 0,
                 uint32_t sid = 0) noexcept {
        emit(MachInst{.op = MachOp::BranchCmpF64,
                      .cond = cc,
                      .lhs = a,
                      .rhs = b,
                      .target_label = lbl,
                      .ssa_id = static_cast<uint16_t>(sid),
                      .py_line = line});
    }

    void emit_call_bundle(uint8_t target_idx, RetKind rk, uint16_t dst,
                          std::span<const uint16_t> args, uint32_t line = 0,
                          bool cold = false) noexcept {
        const uint16_t off = push_call_args(args);
        emit(MachInst{
            .op = MachOp::CallBundleEntry,
            .is_cold_call = cold,
            .aux = static_cast<uint8_t>(rk),
            .num_call_args = static_cast<uint8_t>(args.size()),
            .dst = dst,
            .target_label = target_idx,
            .call_arg_off = off,
            .py_line = line,
        });
    }

    void mark(uint16_t lbl, uint32_t line = 0) noexcept {
        emit(MachInst{.op = MachOp::Label, .target_label = lbl, .py_line = line});
    }
    void mark_cold(uint16_t lbl, uint32_t line = 0) noexcept {
        emit(MachInst{.op = MachOp::Label,
                      .is_cold_label = 1,
                      .target_label = lbl,
                      .py_line = line});
    }
    void jmp(uint16_t lbl, uint32_t line = 0, uint32_t sid = 0) noexcept {
        emit(MachInst{.op = MachOp::Jump,
                      .target_label = lbl,
                      .ssa_id = static_cast<uint16_t>(sid),
                      .py_line = line});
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

struct InspectArtifact {
    std::vector<VRegAllocationInfo> reg_alloc;
    std::vector<AsmLineRecord> disasm;
};

struct mach_pc_mark {
    uint32_t code_offset = 0;
    uint32_t ssa_id      = 0;
};
static_assert(std::is_trivially_copyable_v<mach_pc_mark> &&
              std::is_trivially_destructible_v<mach_pc_mark>);

struct CompiledArtifact {
    TargetArch arch = TargetArch::ARM64;
    uint32_t const_pool_bytes = 0;
    uint32_t entry_offset = 0;
    uint32_t hot_code_bytes = 0;
    uint32_t spill_bytes = 0;
    uint16_t spilled_vregs = 0;
    uint16_t pad_u16 = 0;
    std::span<const uint8_t> raw_buffer;
    std::span<const BundleReloc> bundle_relocs;
    std::span<const mach_pc_mark> pc_marks;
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
