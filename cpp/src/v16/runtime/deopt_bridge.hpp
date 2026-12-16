// SPDX-License-Identifier: MIT
#pragma once

// Per-thread activation stack, D5 prim::resume_boxed host callbacks, PEP 3118 buffer RAII,
// and CPython 3.15 C-API execution helpers for v16::py.

#include <cstdint>
#include <vector>

#include <Python.h>

#include "runtime/registry.hpp"
#include "substrate/prim/stepper.hpp"

namespace v16::py {

inline constexpr uint8_t K_SPAN_POL_WRITABLE = 0x80u;
inline constexpr uint8_t K_SPAN_REP_MASK     = 0x1Fu;

struct ActiveActivation {
    ActiveActivation*      prev          = nullptr;
    UnitRuntimeData*       ud            = nullptr;
    PyFunctionObject*      fn            = nullptr;
    PyObject*              entry_args[16]{};
    Py_buffer              bufs[V16_MAX_STREAMS]{};
    prim::stream_view      views[V16_MAX_STREAMS]{};
    bool                   span_held[V16_MAX_STREAMS]{};
#ifdef Py_GIL_DISABLED
    PyCriticalSection      cs1[16]{};
    PyCriticalSection2     cs2[16]{};
    uint8_t                cs_arity[16]{};
#endif
    PyObject*              cold_stk_shadow[64]{};
    PyObject*              iter_val      = nullptr;
    PyObject*              cur_exc       = nullptr;
    std::vector<PyObject*> exc_stack;
    std::vector<PyObject*> scratch_objs;
    PyObject*              deopt_result  = nullptr;
    bool                   deopt_handled = false;

    ActiveActivation(UnitRuntimeData* u, PyFunctionObject* f) noexcept;
    ~ActiveActivation() noexcept;
    ActiveActivation(const ActiveActivation&)            = delete;
    ActiveActivation& operator=(const ActiveActivation&) = delete;
};

[[nodiscard]] ActiveActivation* current_activation() noexcept;

[[nodiscard]] PyObject* box_slot_value(prim::val_slot s, prim::val_rep rep) noexcept;
[[nodiscard]] bool try_unbox_to_slot(PyObject* obj, prim::val_rep rep, prim::val_slot& out,
                                     bool pep484_float = false) noexcept;

uint64_t box_i64_helper(int64_t v) noexcept;
uint64_t box_f64_helper(double v) noexcept;
int64_t  unbox_i64_helper(uint64_t raw, int32_t* ok_out) noexcept;
double   unbox_f64_helper(uint64_t raw, int32_t* ok_out) noexcept;

uint64_t span_view_base_leaf(uint64_t slot, int64_t req_len, uint64_t classify_count) noexcept;
int64_t  span_view_stride_leaf(uint64_t slot) noexcept;
int32_t  span_acquire_helper(uint64_t raw_obj, uint32_t slot, uint32_t policy, void* ctx) noexcept;
void     span_release_helper(uint32_t slot, void* ctx) noexcept;

void cs_enter_helper(uint64_t lhs_obj, uint64_t rhs_obj, uint32_t slot) noexcept;
void cs_exit_helper(uint32_t slot) noexcept;

int64_t  commit_virt_helper(uint32_t tag, const uint64_t* args,
                            uint32_t argc, int32_t* err_out) noexcept;
uint32_t direct_call_helper(uint32_t call_id, const uint64_t* args, uint32_t argc,
                            prim::prim_call_out* out, void* ctx) noexcept;
int32_t  on_deopt_spill_helper(uint32_t cp_id, uint32_t fault_kind,
                               const prim::val_slot* live_slots,
                               uint32_t slot_count, void* ctx) noexcept;

} // namespace v16::py
