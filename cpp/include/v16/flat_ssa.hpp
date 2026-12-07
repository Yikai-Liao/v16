#pragma once

// ============================================================================
// V16 Python 3.15+ Mixed-Mode Speculative SSA Compiler Interface
// ----------------------------------------------------------------------------
// Combines PEP 649/749 Type-Hint optimistic priors, PEP 659 adaptive inline
// caches, L1-tiled Google Highway strip-mining, dual-entry unboxed recursion,
// and universal CPython C-API / vectorcall wheel interoperability.
// ============================================================================

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include "substrate/diag_ledger.hpp"
#include "substrate/executable_pool.hpp"
#include "substrate/mach_ir.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace v16 {

enum class ValType : uint8_t { Unknown = 0, Int64 = 1, Float64 = 2, Bool = 3, PyObj = 4 };

enum class HintKind : uint8_t {
    None = 0, Int64, Float64, Bool, ListF64, ListI64, Buffer1DF64, BytesBuf, ExactClass
};

struct ParamHint {
    HintKind kind = HintKind::None;
    PyTypeObject* cls = nullptr;
};

struct ParamHints {
    static constexpr size_t kMax = 16;
    std::array<ParamHint, kMax> items{};
    size_t count = 0;

    [[nodiscard]] size_t size() const noexcept { return count; }
    [[nodiscard]] bool empty() const noexcept { return count == 0; }
    [[nodiscard]] ParamHint& operator[](size_t i) noexcept { return items[i]; }
    [[nodiscard]] const ParamHint& operator[](size_t i) const noexcept { return items[i]; }
    [[nodiscard]] const ParamHint* begin() const noexcept { return items.data(); }
    [[nodiscard]] const ParamHint* end() const noexcept { return items.data() + count; }
};

enum class SsaOp : uint8_t {
    ParamInt64 = 0, ParamFloat64, ParamBool, ParamPyObj, ConstInt64,
    Move, IntToFloat, FloatToInt,
    AddI64, SubI64, MulI64, FloorDivI64, ModI64, BitAndI64, BitOrI64, BitXorI64, ShlI64, SarI64,
    AddF64, SubF64, MulF64, DivF64, SqrtF64, AbsF64,
    CmpI64, CmpF64,
    LoadArrayF64, StoreArrayF64, LoadArrayI32, StoreArrayI32, StoreSlotFloatInplace,
    Label, Jump, BranchFalse, BranchTrue, BranchCmpI64,
    CallLibm1F64, CallLibm2F64, CallTileLoopF64, SpliceVecLoop, CallSelfUnboxed,
    CallCFunctionNoArgs, CallCFunctionO, CallVectorcall,
    BoxInt64, BoxFloat64, BoxBool, RetPyObj,
};

struct alignas(16) FlatSsaInst {
    SsaOp op = SsaOp::ParamInt64;
    ValType type = ValType::Unknown;
    v16::substrate::CondCode cond = v16::substrate::CondCode::Eq;
    uint8_t aux_u8 = 0;
    uint16_t dst = 0xFFFF, lhs = 0xFFFF, rhs = 0xFFFF, extra = 0xFFFF;
    uint32_t py_line = 0;
};
static_assert(sizeof(FlatSsaInst) == 16, "FlatSsaInst must be 16 bytes");

using JitNativeEntryFn = PyObject* (*)(PyObject* const* args, int64_t nargs, void* callable_ctx, int64_t* out_bailout);

namespace ic {
struct IcRecipe;
} // namespace ic

inline constexpr size_t METH_PIC_WAY = 8u;

// 4-Way Polymorphic Attribute Inline Cache backed by unified `IcRecipe` (owned by `CompiledPyUnit`).
// Slot 0 supports inline Unified64 fast-path checks for standard 16-byte-header
// `Py_TPFLAGS_INLINE_VALUES` heap instances; slots 0..3 serve polymorphic lookups
// and mutations across InlineValues, FixedSlot (`__slots__`), and 48 B SWAR objects.
struct AttrPicEntry {
    PyTypeObject* tp = nullptr;      // +0
    uint32_t tp_ver = 0;             // +8
    int32_t byte_off = 0;            // +12
    int32_t valid_off = 0;           // +16 (0 for fixed __slots__, tp_basicsize + 3 for inline_values)
    uint16_t slot_idx = 0;           // +20 (index in PyDictValues::values or SWAR slot)
    uint8_t kind = 0;                // +22 (0 = empty, 1 = inline_values, 2 = fixed_slot, 3 = swar)
    uint8_t can_store = 0;           // +23 (1 iff writable without descriptor)
    const void* swar_shape = nullptr;// +24 (non-owning const swar::SwarShapeDescriptor*)
    ic::IcRecipe* recipe = nullptr;  // +32 (owned canonical IcRecipe, freed in ~AttrPicSite)
};
static_assert(sizeof(AttrPicEntry) == 40u, "AttrPicEntry must be 40 bytes");

struct alignas(64) AttrPicSite {
    PyObject* attr_name = nullptr;      // +0
    PyTypeObject* fast_i16_tp = nullptr;// +8  (non-null iff entries[0] is inline_values with tp_basicsize == 16)
    uint32_t fast_i16_ver = 0;          // +16
    int32_t fast_i16_off = 0;           // +20
    AttrPicEntry entries[4]{};          // +24

    AttrPicSite() noexcept = default;
    ~AttrPicSite() noexcept;
    AttrPicSite(const AttrPicSite&) = delete;
    AttrPicSite& operator=(const AttrPicSite&) = delete;
};

// 8-Way Polymorphic Method Dispatch Cache backed by unified `IcRecipe` (owned by `CompiledPyUnit`).
// Cache line 0 holds `tps[8]` (64 B) for single-line polymorphic scanning across 6-8 subclasses.
struct MethPicEntry {
    PyTypeObject* tp = nullptr;
    uint32_t tp_ver = 0;
    int32_t expected_nargs = -1;
    PyFunctionObject* fn = nullptr;
    JitNativeEntryFn native_entry = nullptr;
    vectorcallfunc orig_vectorcall = nullptr;
    struct CompiledPyUnit* unit_ptr = nullptr;
    std::shared_ptr<struct CompiledPyUnit> unit_hold;
    const void* shadow_dk_ptr = nullptr;
    int64_t shadow_nentries = -1;
    uint32_t shadow_dk_ver = 0;
    int32_t shadow_match_idx = -1;
    int32_t shadow_val_off = 0;
    int32_t shadow_nentries_off = 0;
    int32_t shadow_dk_ver_off = 0;
    int32_t valid_off = 0;
    uint8_t shadow_mode = 0; // 0 = slow check, 1 = slotted, 2 = inline negative cache, 3 = SWAR
    const void* swar_shape = nullptr;
    ic::IcRecipe* recipe = nullptr;
};

struct alignas(64) MethPicSite {
    PyTypeObject* tps[METH_PIC_WAY]{}; // Cache line 0: 8 type pointers (64 B)
    PyObject* meth_name = nullptr;
    MethPicEntry entries[METH_PIC_WAY]{};

    MethPicSite() noexcept = default;
    ~MethPicSite() noexcept;
    MethPicSite(const MethPicSite&) = delete;
    MethPicSite& operator=(const MethPicSite&) = delete;
};

// Read-only ZJIT warmup micro-profile & Luau per-parameter `trusted_hint_mask` view passed into compiler.
struct CompileProfileView {
    uint64_t trusted_hint_mask = ~0ULL; // Bit i == 1 => param i's PEP 649 type hint is trusted
    uint64_t param_poly_mask = 0ULL;    // Bit i == 1 => param i observed >=2 types in N=4 warmup/bailout
    uint8_t warmup_samples = 0u;
    uint8_t poly_site_count = 0u;
};

// Cache-line-isolated hot execution header read by compiled direct `VectorcallEntry`
// and `MethPicSite` fast paths (zero `g_enabled` or epoch-array polling).
struct alignas(64) HotUnitState {
    std::atomic<uint8_t> valid_flag{0};      // +0: 1 iff valid & active; 0 iff disabled or invalidated
    uint8_t pad_[3]{};                       // +1..+3
    int32_t expected_nargs{0};               // +4: read by EntryStub page header
    uint64_t fast_calls_gil{0};              // +8: legacy GIL-mode counter (kept at +8 for ABI stability)
#if defined(Py_GIL_DISABLED)
    // Isolate mutable 3.15t counters onto their own cache line so valid_flag stays read-mostly.
    alignas(64) std::atomic<uint64_t> fast_calls_ft{0};
    std::atomic<uint64_t> bailout_calls{0};
#else
    std::atomic<uint64_t> fast_calls_ft{0};  // +16: flushed call count from per-thread call_cache[16]
    std::atomic<uint64_t> bailout_calls{0};  // +24: bailout call counter
#endif
};
static_assert(offsetof(HotUnitState, valid_flag) == 0, "HotUnitState::valid_flag must be at +0");
static_assert(offsetof(HotUnitState, expected_nargs) == 4, "HotUnitState::expected_nargs must be at +4");
static_assert(offsetof(HotUnitState, fast_calls_gil) == 8, "HotUnitState::fast_calls_gil must be at +8");

struct WatchedDictKey {
    PyObject* dict = nullptr;         // Non-owning dict watched via PyDict_Watch
    PyObject* interned_key = nullptr; // Interned PyUnicode* key (nullptr => whole-dict wildcard)
    PyObject* expected_val = nullptr; // Raw identity pointer for no-op filter (never dereferenced)
};

[[nodiscard]] uint64_t read_unit_pending_calls(uint64_t unit_uid) noexcept;
void register_unit_pending_calls(uint64_t unit_uid) noexcept;
void erase_unit_pending_calls(uint64_t unit_uid) noexcept;

struct InspectPayload {
    std::vector<FlatSsaInst> ssa_insts;
    std::vector<std::string> ssa_dump;
    std::vector<v16::substrate::InspectConstEntry> const_pool;
    std::vector<v16::substrate::VRegAllocationInfo> reg_alloc;
    std::vector<v16::substrate::AsmLineRecord> disasm;
    std::vector<v16::substrate::MissedOptRecord> missed_opts;

    void clear() noexcept {
        ssa_insts.clear();
        ssa_dump.clear();
        const_pool.clear();
        reg_alloc.clear();
        disasm.clear();
        missed_opts.clear();
    }
};

struct CompiledPyUnit {
    HotUnitState hot{};
    uint64_t unit_uid = 0;
    uint32_t code_id = 0;
    std::string qualname;
    int expected_nargs = 0;
    v16::substrate::TargetArch target_arch = v16::substrate::host_arch();
    size_t native_code_bytes = 0;
    size_t vectorcall_code_bytes = 0;
    bool compile_ok = false;
    bool has_inner_exec = false;
    uint8_t unboxed_1arg_kind = 0; // 0 = none, 1 = int64(PyObject*, int64_t*), 2 = double(PyObject*, int64_t*)
    bool used_type_hints = false;
    bool has_loop = false;
    bool is_explicit_jit = false;
    uint32_t fast_ops = 0;
    uint32_t generic_fallback_ops = 0;
    uint64_t compile_watcher_epoch = 0;
    PyObject* code_obj = nullptr;
    PyObject* compiled_globals = nullptr;
    PyObject* compiled_builtins = nullptr;
    void* self_native_fn = nullptr;
    vectorcallfunc vectorcall_entry = nullptr;
    vectorcallfunc orig_vectorcall = nullptr;
    std::string error;

    std::array<ValType, 16> param_types{};
    uint64_t hinted_param_mask = 0ULL;
    ParamHints compiled_param_hints{};
    std::vector<v16::substrate::LoweredIntrinsicRecord> intrinsics;

    // Single co-located W^X bundle: [FastEntry/OuterGuard (0)(, InnerUnboxed (1))]
    v16::substrate::ExecutableCode exec_handle;
    std::vector<v16::substrate::ExecutableCode> vec_kernels;
    std::vector<std::unique_ptr<AttrPicSite>> attr_pics;
    std::vector<std::unique_ptr<MethPicSite>> meth_pics;
    std::vector<PyObject*> owned_py_refs;
    std::vector<PyObject*> watched_dicts;
    std::vector<WatchedDictKey> watched_dict_keys;
    std::vector<PyFunctionObject*> watched_funcs;

    // Null in Production; populated ONLY when inspect/dry_run diagnostics are requested.
    std::unique_ptr<InspectPayload> inspect_data;

    bool is_valid() const noexcept { return hot.valid_flag.load(std::memory_order_acquire) != 0; }
    uint64_t total_native_calls() const noexcept {
        return hot.fast_calls_gil + hot.fast_calls_ft.load(std::memory_order_relaxed) +
               read_unit_pending_calls(unit_uid);
    }
    uint64_t total_bailout_calls() const noexcept {
        return hot.bailout_calls.load(std::memory_order_relaxed);
    }

    void clear_py_refs() noexcept {
        if (Py_IsInitialized() && !Py_IsFinalizing()) {
            for (PyObject* o : owned_py_refs) Py_XDECREF(o);
        }
        owned_py_refs.clear();
    }

    void reset_for_retry() noexcept {
        native_code_bytes = 0;
        vectorcall_code_bytes = 0;
        compile_ok = false;
        has_inner_exec = false;
        unboxed_1arg_kind = 0;
        used_type_hints = false;
        fast_ops = 0;
        generic_fallback_ops = 0;
        self_native_fn = nullptr;
        vectorcall_entry = nullptr;
        error.clear();
        param_types.fill(ValType::PyObj);
        hinted_param_mask = 0ULL;
        compiled_param_hints = ParamHints{};
        intrinsics.clear();
        exec_handle.release();
        vec_kernels.clear();
        attr_pics.clear();
        meth_pics.clear();
        clear_py_refs();
        watched_dicts.clear();
        watched_dict_keys.clear();
        watched_funcs.clear();
        if (inspect_data) inspect_data->clear();
    }

    void copy_inspect_const_pool(const v16::substrate::MachProgram& mp) {
        if (!inspect_data) return;
        inspect_data->const_pool.clear();
        inspect_data->const_pool.reserve(mp.const_pool.size());
        for (size_t i = 0; i < mp.const_pool.size(); ++i) {
            const auto& c = mp.const_pool[i];
            inspect_data->const_pool.push_back({c.raw_bits, c.sym_label ? std::string(c.sym_label) : std::string()});
        }
    }

    ~CompiledPyUnit() {
        erase_unit_pending_calls(unit_uid);
        clear_py_refs();
    }
};

ParamHints extract_param_hints(
    PyFunctionObject* fn, PyCodeObject* co, uint64_t trusted_hint_mask = ~0ULL) noexcept;
bool can_jit_bytecode(PyCodeObject* co, bool& out_has_loop, bool explicit_jit = false) noexcept;
bool verify_cpython_ic_contract(std::string& out_detail) noexcept;
bool is_profitable_native_unit(const CompiledPyUnit& u) noexcept;
uint64_t current_type_watcher_epoch() noexcept;
bool query_direct_jit_callee(
    PyFunctionObject* fn, int32_t total_args,
    JitNativeEntryFn& out_entry, std::shared_ptr<CompiledPyUnit>& out_unit,
    int32_t& out_state, vectorcallfunc* out_orig_vc = nullptr) noexcept;
bool ensure_1arg_jit_unit(
    PyFunctionObject* fn, PyObject* sample_arg,
    std::shared_ptr<CompiledPyUnit>& out_unit) noexcept;
PyObject* call_orig_vectorcall(
    PyFunctionObject* fn, PyObject* const* args, size_t nargsf, PyObject* kwnames) noexcept;

std::shared_ptr<CompiledPyUnit> compile_python_function(
    PyFunctionObject* func_obj, PyCodeObject* code_obj,
    PyObject* const* sample_args, Py_ssize_t nargs, uint64_t current_watcher_epoch,
    v16::substrate::TargetArch target_arch = v16::substrate::host_arch(),
    bool materialize_exec = true, bool allow_type_hints = true,
    bool require_profitable = false,
    const CompileProfileView* profile_view = nullptr);

} // namespace v16
