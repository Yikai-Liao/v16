// SPDX-License-Identifier: MIT
#pragma once

// Function metadata registry, 4-slot polymorphic sig_table, push watcher subscriptions,
// pinned callee DAG lifetime management, and inspection/telemetry builders for v16::py.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <Python.h>

#include "runtime/compat.hpp"
#include "substrate/mach_ir.hpp"
#include "substrate/prim/ir.hpp"
#include "substrate/prim/lower.hpp"
#include "substrate/runtime/code_pool.hpp"

namespace v16::py {

inline constexpr uint32_t K_HOST_OP_BASE = 0x40000000u;

enum class HostOpKind : uint8_t {
    DropRef = 0,
    Global  = 1,
    Cell    = 2,
    Attr    = 3,
    Subscr  = 4,
    Number  = 5,
    Compare = 6,
    Call    = 7,
    Build   = 8,
    Mutate  = 9,
    Unpack  = 10,
    Iter    = 11,
    Exc     = 12,
    Meta    = 13,
};

namespace host_sub {
inline constexpr int32_t GLOBAL_LOAD = 0, GLOBAL_STORE = 1, GLOBAL_DEL = 2;
inline constexpr int32_t CELL_NEW = 0, CELL_LOAD = 1, CELL_STORE = 2, CELL_DEL = 3, CELL_REF = 4;
inline constexpr int32_t ATTR_GET = 0, ATTR_SET = 1, ATTR_DEL = 2, ATTR_INLINE_GET = 3,
                         ATTR_INLINE_SET = 4, ATTR_SUPER = 5;
inline constexpr int32_t SUBSCR_GET = 0, SUBSCR_SET = 1, SUBSCR_DEL = 2, SUBSCR_SLICE_GET = 3,
                         SUBSCR_SLICE_SET = 4, SUBSCR_SET_SCALAR = 5;
inline constexpr int32_t NUM_NEG = 100, NUM_POS = 101, NUM_INV = 102, NUM_NOT = 103,
                         NUM_BOOL = 104;
inline constexpr int32_t CMP_IS = 100, CMP_IS_NOT = 101, CMP_IN = 102, CMP_NOT_IN = 103;
inline constexpr int32_t CL_POS = 0, CL_KW = 1, CL_EX = 2;
inline constexpr int32_t BLD_TUPLE = 0, BLD_LIST = 1, BLD_SET = 2, BLD_MAP = 3,
                         BLD_SLICE = 4, BLD_STR = 5, FMT_VAL = 10, CONV_STR = 11,
                         CONV_REPR = 12, CONV_ASCII = 13;
inline constexpr int32_t MUT_LIST_APPEND = 0, MUT_LIST_EXTEND = 1, MUT_SET_ADD = 2,
                         MUT_SET_UPDATE = 3, MUT_MAP_ADD = 4, MUT_DICT_UPDATE = 5,
                         MUT_DICT_MERGE = 6;
inline constexpr int32_t UNPACK_INIT = 0, UNPACK_TAKE = 1;
inline constexpr int32_t ITER_GET = 0, ITER_NEXT = 1, ITER_TAKE = 2;
inline constexpr int32_t EXC_PUSH = 0, EXC_POP = 1, EXC_MATCH = 2, EXC_RAISE = 3,
                         EXC_RERAISE = 4, EXC_WITH_START = 5, EXC_FETCH = 6, EXC_ZERO_DIV = 7,
                         EXC_SAVE_SLOT = 8, EXC_UNWIND_SLOT = 9, EXC_SPECIAL_BASE = 10;
inline constexpr int32_t META_MAKE_FN = 0, META_IMPORT_NAME = 2, META_IMPORT_FROM = 3,
                         META_INTRINSIC_1 = 4, META_INTRINSIC_2 = 5, META_SET_FN_BASE = 10;
} // namespace host_sub

struct HostOpDesc {
    HostOpKind    kind        = HostOpKind::DropRef;
    prim::val_rep out_rep     = prim::val_rep::void_;
    bool          steals_refs = false;
    uint8_t       catch_mode  = 0;
    uint32_t      bc_off      = 0;
    uint32_t      obj_mask    = 0xFFFFFFFFu;
    int32_t       imm0        = 0;
    int32_t       imm1        = 0;
    PyObject*     obj0        = nullptr;
    PyObject*     obj1        = nullptr;
};

struct DirectCalleeSlot {
    PyFunctionObject* callee_fn    = nullptr;
    uint8_t           arity        = 0;
    uint8_t           ret_count    = 1;
    bool              returns_none = false;
    prim::val_rep     arg_reps[16]{};
    prim::val_rep     ret_reps[4]{};
};

struct VirtCtorDesc {
    PyTypeObject*              tp = nullptr;
    std::vector<PyObject*>     field_names;
    std::vector<prim::val_rep> field_reps;
};

struct DictWatchDep {
    PyObject* dict     = nullptr;
    PyObject* key      = nullptr;
    PyObject* expected = nullptr;
};

struct TypeWatchDep {
    PyTypeObject* tp               = nullptr;
    uint32_t      expected_version = 0;
};

struct IrSnapshotRow {
    uint32_t    id      = 0;
    uint32_t    bb      = 0;
    const char* op      = "";
    const char* rep     = "";
    int32_t     py_line = -1;
};

struct RangeDeoptDesc {
    uint16_t cur_slot   = UINT16_MAX;
    uint16_t stop_slot  = 0;
    uint16_t step_slot  = 0;
    uint16_t stack_slot = 0;
    bool     advance    = true;
};

struct FnMeta;

struct UnitRuntimeData {
    substrate::compiled_unit*                         self_unit       = nullptr;
    FnMeta*                                           owner_meta      = nullptr;
    PyFunctionObject*                                 owner_fn        = nullptr;
    uint8_t                                           detached_byte   = 0;
    uintptr_t                                         safepoint_trip  = 0;
    uint8_t                                           arg_count       = 0;
    uint8_t                                           ret_count       = 1;
    bool                                              returns_none    = false;
    bool                                              used_type_hints = false;
    uint8_t                                           bool_const_mask = 0;
    uint8_t                                           bool_const_vals = 0;
    uint32_t                                          compile_seq     = 0;
    substrate::TargetArch                             target_arch     = substrate::host_arch();
    prim::val_rep                                     arg_reps[16]{};
    prim::val_rep                                     ret_reps[4]{};
    std::byte*                                        frozen_buf      = nullptr;
    size_t                                            frozen_cap      = 0;
    size_t                                            frozen_used     = 0;
    std::unique_ptr<substrate::compile_arena>         frozen_arena;
    prim::prim_graph*                                 resume_g        = nullptr;
    std::string                                       qualname;
    std::string                                       filename;
    int32_t                                           firstlineno     = 1;
    prim::compile_metrics                             metrics{};
    substrate::InspectArtifact                        inspect_art{};
    std::vector<IrSnapshotRow>                        ir_rows;
    std::vector<prim::field_desc>                     fields;
    std::vector<HostOpDesc>                           host_ops;
    std::vector<DirectCalleeSlot>                     callee_slots;
    std::vector<prim::direct_callee_desc>             callee_descs;
    std::vector<substrate::compiled_unit*>            pinned_callees;
    std::vector<VirtCtorDesc>                         virt_ctors;
    std::vector<DictWatchDep>                         dict_deps;
    std::vector<TypeWatchDep>                         type_deps;
    std::vector<PyFunctionObject*>                    extra_fn_deps;
    std::vector<PyObject*>                            pinned_objs;
    std::vector<uint16_t>                             cp_widen_local;
    std::vector<RangeDeoptDesc>                       cp_range_info;
    std::vector<std::vector<prim::val_rep>>           cp_slot_reps;
    std::vector<std::vector<uint16_t>>                cp_owned_slots;
    std::vector<std::vector<std::pair<uint16_t, uint16_t>>> cp_virt_locals;

    UnitRuntimeData() = default;
    ~UnitRuntimeData() noexcept;
    UnitRuntimeData(const UnitRuntimeData&)            = delete;
    UnitRuntimeData& operator=(const UnitRuntimeData&) = delete;

    /// Pin a Python object for the lifetime of this compiled unit.
    void pin_object(PyObject* obj);
};

struct SigSlot {
    prim::sig_key                          key{};
    std::atomic<substrate::compiled_unit*> unit{nullptr};
    std::atomic<bool>                      occupied{false};
};

struct FnMeta {
    PyFunctionObject*     fn                = nullptr;
    PyCodeObject*         watched_code      = nullptr;
    vectorcallfunc        interp_vectorcall = nullptr;
    std::atomic<uint64_t> call_count{0};
    std::atomic<uint64_t> fn_native_calls{0};
    std::atomic<uint64_t> fn_bailout_calls{0};
    std::atomic<int64_t>  fn_warmup{-1};
    std::atomic<int8_t>   fn_type_hints{-1};
    std::atomic<bool>     explicit_jit{false};
    std::atomic<bool>     compiling{false};
    std::atomic<bool>     demoted{false};
    std::atomic<bool>     destroyed{false};
    std::atomic<bool>     ever_invalidated{false};
    std::atomic<bool>     distrust_hints{false};
    std::atomic<uint8_t>  hint_misses{0};
    std::atomic<uint32_t> dep_epoch{1};
    std::atomic<uint32_t> recompile_epoch{0};
    std::atomic<uint32_t> total_deopts{0};
    std::atomic<uint64_t> widened_local_mask{0};
    SigSlot               slots[4]{};
};

struct VerifyRestoreToken {
    bool           existed       = false;
    bool           prev_explicit = false;
    int64_t        prev_warmup   = -1;
    int8_t         prev_hints    = -1;
    vectorcallfunc prev_vcall    = nullptr;
};

void init_runtime_registry() noexcept;
void reinit_registry_after_fork() noexcept;
[[nodiscard]] vectorcallfunc stock_function_vectorcall() noexcept;

void enable_runtime(uint64_t warmup, bool type_hints, bool parallel_loops) noexcept;
void disable_runtime() noexcept;
[[nodiscard]] bool is_runtime_enabled() noexcept;
[[nodiscard]] uint32_t runtime_disable_depth() noexcept;
void enter_runtime_disabled() noexcept;
void exit_runtime_disabled() noexcept;
[[nodiscard]] uint64_t global_warmup_threshold() noexcept;
[[nodiscard]] bool global_type_hints_enabled() noexcept;
[[nodiscard]] bool global_parallel_enabled() noexcept;

[[nodiscard]] bool scan_py315_eligibility(PyCodeObject* co, bool allow_short_leaf,
                                          prim::reject_reason& out_reason) noexcept;
[[nodiscard]] bool check_code_eligible(PyCodeObject* co, bool allow_short_leaf,
                                       prim::reject_reason& out_reason) noexcept;
[[nodiscard]] FnMeta* find_fn_meta(PyFunctionObject* fn) noexcept;
[[nodiscard]] FnMeta* get_or_create_fn_meta(PyFunctionObject* fn) noexcept;
void instrument_py_function(PyFunctionObject* fn, int64_t warmup, int8_t type_hints) noexcept;
[[nodiscard]] VerifyRestoreToken begin_verify_py_function(PyFunctionObject* fn) noexcept;
void end_verify_py_function(PyFunctionObject* fn, const VerifyRestoreToken& tok) noexcept;

void detach_all_meta_units(FnMeta* meta) noexcept;
[[nodiscard]] bool publish_compiled_unit(FnMeta* meta, const prim::sig_key& key,
                                         bool is_generic_slot, substrate::compiled_unit* unit,
                                         UnitRuntimeData* ud,
                                         uint32_t expected_dep_epoch = 0u) noexcept;
void on_compiled_unit_reclaim(void* raw_ctx) noexcept;

void record_cold_reject(prim::reject_reason reason, PyCodeObject* co = nullptr) noexcept;
void record_native_call(FnMeta* meta = nullptr) noexcept;
void record_bailout_call(FnMeta* meta = nullptr) noexcept;
void record_deopt_event(uint64_t steps, FnMeta* meta = nullptr) noexcept;
void record_active_unit_metrics(const prim::compile_metrics& m, uint32_t recomp_epoch) noexcept;
void record_strip_exec_mode(prim::strip_mode mode) noexcept;

void set_runtime_compile_fuel(int64_t fuel) noexcept;
[[nodiscard]] bool consume_compile_fuel() noexcept;
void set_runtime_max_code_bytes(int64_t max_bytes) noexcept;
[[nodiscard]] bool check_code_bytes_budget(size_t add_bytes) noexcept;
[[nodiscard]] bool set_runtime_allocator_mode(const char* mode_str) noexcept;

[[nodiscard]] PyObject* build_stats_dict(bool reset);
[[nodiscard]] PyObject* build_inspect_dict(PyFunctionObject* fn);
[[nodiscard]] PyObject* build_compiled_units_list();
[[nodiscard]] PyObject* build_top_bailouts_list();
[[nodiscard]] PyObject* build_memory_report_dict();
[[nodiscard]] PyObject* build_unit_dict(const UnitRuntimeData& ud);
[[nodiscard]] PyObject* build_rejected_dry_run_dict(const char* arch_s, const char* err_msg);

} // namespace v16::py
