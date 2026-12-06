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

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace v16::pyjit {

enum class ValType : uint8_t { Unknown = 0, Int64 = 1, Float64 = 2, Bool = 3, PyObj = 4 };

enum class HintKind : uint8_t {
    None = 0, Int64, Float64, Bool, ListF64, ListI64, Buffer1DF64, BytesBuf, ExactClass
};

struct ParamHint {
    HintKind kind = HintKind::None;
    PyTypeObject* cls = nullptr;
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

// 4-Way Polymorphic Attribute Inline Cache (owned by `CompiledPyUnit`).
// Slot 0 supports inline Unified64 fast-path checks for standard 16-byte-header
// `Py_TPFLAGS_INLINE_VALUES` heap instances; slots 0..3 serve polymorphic lookups
// and mutations without `PyObject_GetAttr` / `PyObject_SetAttr` dictionary probes.
struct AttrPicEntry {
    PyTypeObject* tp = nullptr; // +0
    uint32_t tp_ver = 0;        // +8
    int32_t byte_off = 0;       // +12
    int32_t valid_off = 0;      // +16 (0 for fixed __slots__, tp_basicsize + 3 for inline_values)
    uint16_t slot_idx = 0;      // +20 (index in PyDictValues::values)
    uint8_t kind = 0;           // +22 (0 = empty, 1 = inline_values, 2 = fixed_slot)
    uint8_t can_store = 0;      // +23 (1 iff tp_setattro == PyObject_GenericSetAttr && no descriptor)
};
static_assert(sizeof(AttrPicEntry) == 24, "AttrPicEntry must be 24 bytes");

struct alignas(64) AttrPicSite {
    PyObject* attr_name = nullptr;      // +0
    PyTypeObject* fast_i16_tp = nullptr;// +8  (non-null iff entries[0] is inline_values with tp_basicsize == 16)
    uint32_t fast_i16_ver = 0;          // +16
    int32_t fast_i16_off = 0;           // +20
    AttrPicEntry entries[4]{};          // +24
};

// 4-Way Polymorphic Method Dispatch Cache (owned by `CompiledPyUnit`).
// Maps `(Py_TYPE(self), tp_version_tag)` directly to the resolved `PyFunctionObject*`
// and (when compiled) its native `JitNativeEntryFn`, push-invalidated via `unit->hot.valid_flag`.
struct MethPicEntry {
    PyTypeObject* tp = nullptr;
    uint32_t tp_ver = 0;
    int32_t expected_nargs = -1;
    PyFunctionObject* fn = nullptr;
    JitNativeEntryFn native_entry = nullptr;
    struct CompiledPyUnit* unit_ptr = nullptr;
    std::shared_ptr<struct CompiledPyUnit> unit_hold;
};

struct alignas(64) MethPicSite {
    PyObject* meth_name = nullptr;
    MethPicEntry entries[4]{};
};

// Cache-line-isolated hot execution header read by compiled direct `VectorcallEntry`
// and `MethPicSite` fast paths (zero `g_enabled` or epoch-array polling).
struct alignas(64) HotUnitState {
    std::atomic<uint8_t> valid_flag{0};      // +0: 1 iff valid & active; 0 iff disabled or invalidated
    uint8_t pad_[7]{};                       // +1..+7
    uint64_t fast_calls_gil{0};              // +8: GIL-mode non-atomic counter (same cache line!)
#if defined(Py_GIL_DISABLED)
    // Isolate mutable 3.15t counters onto their own cache line so valid_flag stays read-mostly.
    alignas(64) std::atomic<uint64_t> fast_calls_ft{0};
    std::atomic<uint64_t> bailout_calls{0};
#else
    std::atomic<uint64_t> fast_calls_ft{0};  // +16: unused in GIL mode
    std::atomic<uint64_t> bailout_calls{0};  // +24: bailout call counter
#endif
};
static_assert(offsetof(HotUnitState, valid_flag) == 0, "HotUnitState::valid_flag must be at +0");
static_assert(offsetof(HotUnitState, fast_calls_gil) == 8, "HotUnitState::fast_calls_gil must be at +8");

struct CompiledPyUnit {
    HotUnitState hot{};
    uint32_t code_id = 0;
    std::string qualname;
    int expected_nargs = 0;
    bool used_type_hints = false;
    bool has_loop = false;
    bool is_explicit_jit = false;
    uint32_t fast_ops = 0;
    uint32_t generic_fallback_ops = 0;
    uint64_t compile_watcher_epoch = 0;
    PyObject* compiled_globals = nullptr;
    void* self_native_fn = nullptr;
    vectorcallfunc vectorcall_entry = nullptr;

    std::vector<ValType> param_types;
    std::vector<FlatSsaInst> ssa_insts;
    std::vector<std::string> ssa_dump;
    std::vector<v16::substrate::ConstPoolEntry> const_pool;
    std::vector<v16::substrate::LoweredIntrinsicRecord> intrinsics;
    std::vector<v16::substrate::MissedOptRecord> missed_opts;

    v16::substrate::CompiledArtifact artifact;
    v16::substrate::ExecutableCode inner_exec;
    v16::substrate::ExecutableCode exec_handle;
    v16::substrate::ExecutableCode vectorcall_exec;
    std::vector<v16::substrate::ExecutableCode> vec_kernels;
    std::vector<std::unique_ptr<AttrPicSite>> attr_pics;
    std::vector<std::unique_ptr<MethPicSite>> meth_pics;
    std::vector<PyObject*> owned_py_refs;
    std::vector<PyObject*> watched_dicts;

    bool is_valid() const noexcept { return hot.valid_flag.load(std::memory_order_acquire) != 0; }
    uint64_t total_native_calls() const noexcept {
        return hot.fast_calls_gil + hot.fast_calls_ft.load(std::memory_order_relaxed);
    }
    uint64_t total_bailout_calls() const noexcept {
        return hot.bailout_calls.load(std::memory_order_relaxed);
    }

    ~CompiledPyUnit() { if (Py_IsInitialized() && !Py_IsFinalizing()) { for (PyObject* o : owned_py_refs) Py_XDECREF(o); } }
};

std::vector<ParamHint> extract_param_hints(PyFunctionObject* fn, PyCodeObject* co) noexcept;
bool can_jit_bytecode(PyCodeObject* co, bool& out_has_loop, bool explicit_jit = false) noexcept;
bool verify_cpython_ic_contract(std::string& out_detail) noexcept;
bool is_profitable_native_unit(const CompiledPyUnit& u) noexcept;
uint64_t current_type_watcher_epoch() noexcept;
bool query_direct_jit_callee(
    PyFunctionObject* fn, int32_t total_args,
    JitNativeEntryFn& out_entry, std::shared_ptr<CompiledPyUnit>& out_unit,
    int32_t& out_state) noexcept;

std::shared_ptr<CompiledPyUnit> compile_python_function(
    PyFunctionObject* func_obj, PyCodeObject* code_obj,
    PyObject* const* sample_args, Py_ssize_t nargs, uint64_t current_watcher_epoch,
    v16::substrate::TargetArch target_arch = v16::substrate::host_arch(),
    bool materialize_exec = true, bool allow_type_hints = true,
    bool require_profitable = false);

} // namespace v16::pyjit
