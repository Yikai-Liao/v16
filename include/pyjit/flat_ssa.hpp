#pragma once

// ============================================================================
// Fulmen Python 3.15+ Mixed-Mode Speculative SSA Compiler Interface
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

namespace fulmen::pyjit {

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
    AddI64, SubI64, MulI64, FloorDivI64, ModI64, BitAndI64, SarI64,
    AddF64, SubF64, MulF64, DivF64, SqrtF64, AbsF64,
    CmpI64, CmpF64,
    LoadArrayF64, StoreArrayF64, LoadArrayI32, StoreArrayI32, StoreSlotFloatInplace,
    Label, Jump, BranchFalse, BranchTrue, BranchCmpI64,
    CallLibm1F64, CallLibm2F64, CallTileLoopF64, CallSelfUnboxed,
    CallCFunctionNoArgs, CallCFunctionO, CallVectorcall,
    BoxInt64, BoxFloat64, BoxBool, RetPyObj,
};

struct alignas(16) FlatSsaInst {
    SsaOp op = SsaOp::ParamInt64;
    ValType type = ValType::Unknown;
    fulmen::substrate::CondCode cond = fulmen::substrate::CondCode::Eq;
    uint8_t aux_u8 = 0;
    uint16_t dst = 0xFFFF, lhs = 0xFFFF, rhs = 0xFFFF, extra = 0xFFFF;
    uint32_t py_line = 0;
};
static_assert(sizeof(FlatSsaInst) == 16, "FlatSsaInst must be 16 bytes");

using JitNativeEntryFn = PyObject* (*)(PyObject* const* args, int64_t nargs, void* callable_ctx, int64_t* out_bailout);

struct CompiledPyUnit {
    uint32_t code_id = 0;
    std::string qualname;
    int expected_nargs = 0;
    bool used_type_hints = false;
    uint64_t compile_watcher_epoch = 0;
    PyObject* compiled_globals = nullptr;

    std::vector<ValType> param_types;
    std::vector<FlatSsaInst> ssa_insts;
    std::vector<std::string> ssa_dump;
    std::vector<fulmen::substrate::ConstPoolEntry> const_pool;
    std::vector<fulmen::substrate::LoweredIntrinsicRecord> intrinsics;
    std::vector<fulmen::substrate::MissedOptRecord> missed_opts;

    fulmen::substrate::CompiledArtifact artifact;
    fulmen::substrate::ExecutableCodeHandle inner_exec;
    fulmen::substrate::ExecutableCodeHandle exec_handle;
    std::vector<PyObject*> owned_py_refs;
    std::vector<PyObject*> watched_dicts;

    std::atomic<uint64_t> native_calls{0};
    std::atomic<uint64_t> bailout_calls{0};

    ~CompiledPyUnit() { for (PyObject* o : owned_py_refs) Py_XDECREF(o); }
};

std::vector<ParamHint> extract_param_hints(PyFunctionObject* fn, PyCodeObject* co) noexcept;
bool can_jit_bytecode(PyCodeObject* co, bool& out_has_loop, bool explicit_jit = false) noexcept;
bool verify_cpython_ic_contract(std::string& out_detail) noexcept;

std::shared_ptr<CompiledPyUnit> compile_python_function(
    PyFunctionObject* func_obj, PyCodeObject* code_obj,
    PyObject* const* sample_args, Py_ssize_t nargs, uint64_t current_watcher_epoch,
    fulmen::substrate::TargetArch target_arch = fulmen::substrate::host_arch(),
    bool materialize_exec = true, bool allow_type_hints = true);

} // namespace fulmen::pyjit
