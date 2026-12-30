// SPDX-License-Identifier: MIT
// Sole Py_BUILD_CORE translation unit in V16 (defined strictly via CMake file property).
#define PY_SSIZE_T_CLEAN

#include "runtime/island.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>

#include <Python.h>
#include <opcode_ids.h>
#include <internal/pycore_ceval.h>
#include <internal/pycore_code.h>
#include <internal/pycore_dict.h>
#include <internal/pycore_instruments.h>
#include <internal/pycore_interp_structs.h>
#define NEED_OPCODE_METADATA
#include <internal/pycore_opcode_metadata.h>

namespace v16::py::island {
namespace {

std::atomic<const uintptr_t*> g_primary_eval_breaker{nullptr};
alignas(64) std::atomic<uintptr_t> g_clean_eval_breaker{0};
static_assert(
    std::atomic<uintptr_t>::is_always_lock_free && sizeof(std::atomic<uintptr_t>) == sizeof(uintptr_t)
);

bool has_active_or_registered_monitoring(PyThreadState* ts) noexcept {
    if (!ts) return false;
    if (ts->c_tracefunc != nullptr || ts->c_profilefunc != nullptr) return true;
    if (!ts->interp) return false;
    if (ts->interp->sys_tracing_threads != 0 || ts->interp->sys_profiling_threads != 0) return true;
    for (size_t i = 0; i < _PY_MONITORING_UNGROUPED_EVENTS; ++i)
        if (ts->interp->monitors.tools[i] != 0u) return true;
    for (int tid = 0; tid < PY_MONITORING_TOOL_IDS; ++tid)
        if (ts->interp->monitoring_tool_names[tid] != nullptr) return true;
    return false;
}

PyObject* monitoring_disable_sentinel() noexcept {
    static PyMutex   mu{};
    static PyObject* cached = nullptr;
    PyMutex_Lock(&mu);
    if (!cached) {
        if (PyObject* mon = PySys_GetObject("monitoring")) {
            PyObject* val = PyObject_GetAttrString(mon, "DISABLE");
            if (val)
                cached = val;   // Keep immortal/borrowed reference alive for interpreter lifetime.
            else
                PyErr_Clear();
        }
    }
    PyObject* out = cached;
    PyMutex_Unlock(&mu);
    return out;
}

}   // namespace

/// Strip PEP 669 monitoring wrappers and adaptive specialization back to base opcode.
uint8_t base_opcode(uint8_t op) noexcept {
    const uint8_t u   = _PyCode_Deinstrument(op);
    const uint8_t raw = u != 0u ? u : op;
    const uint8_t d   = _PyOpcode_Deopt[raw];
    return d != 0u ? d : raw;
}

/// Return inline cache unit count for an instrumented or specialized opcode byte.
uint8_t inline_cache_units(uint8_t raw_op) noexcept {
    const uint8_t u   = _PyCode_Deinstrument(raw_op);
    const uint8_t raw = u != 0u ? u : raw_op;
    return std::max(_PyOpcode_Caches[raw], _PyOpcode_Caches[base_opcode(raw)]);
}

/// Return direct pointer to 2-byte wordcode stream inside PyCodeObject.
const uint16_t* direct_code_units(PyCodeObject* co, Py_ssize_t& out_len) noexcept {
    if (!co) {
        out_len = 0;
        return nullptr;
    }
    out_len = Py_SIZE(co);
    return reinterpret_cast<const uint16_t*>(_PyCode_CODE(co));
}

void init_eval_breaker_anchor() noexcept {
    PyThreadState* ts = PyThreadState_GetUnchecked();
    if (!ts) return;
    const uintptr_t* expected = nullptr;
    (void)g_primary_eval_breaker.compare_exchange_strong(
        expected, &ts->eval_breaker, std::memory_order_release
    );
}

const uintptr_t* eval_breaker_address(
    uintptr_t& out_clean, const uintptr_t** out_clean_addr
) noexcept {
    if (out_clean_addr) *out_clean_addr = nullptr;
    PyThreadState*   ts      = PyThreadState_GetUnchecked();
    const uintptr_t* primary = g_primary_eval_breaker.load(std::memory_order_acquire);
    const uintptr_t* addr    = primary;
    if (!addr && ts) {
        // Fallback to interpreter-lifetime instrumentation_version so worker exit never dangles.
        addr = ts->interp ? &ts->interp->ceval.instrumentation_version : &ts->eval_breaker;
    }
    if (!addr) {
        out_clean = 0u;
        return nullptr;
    }
    const uintptr_t cur = _Py_atomic_load_uintptr_relaxed(const_cast<uintptr_t*>(addr));
    out_clean           = cur & ~static_cast<uintptr_t>(_PY_EVAL_EVENTS_MASK);
    if (out_clean_addr && primary && addr == primary) {
        sync_clean_eval_breaker();
        if (!has_active_or_registered_monitoring(ts)
            && g_clean_eval_breaker.load(std::memory_order_acquire) == out_clean)
            *out_clean_addr = reinterpret_cast<const uintptr_t*>(&g_clean_eval_breaker);
    }
    return addr;
}

void sync_clean_eval_breaker() noexcept {
    const uintptr_t* addr = g_primary_eval_breaker.load(std::memory_order_acquire);
    if (!addr) return;
    const uintptr_t cur = _Py_atomic_load_uintptr_relaxed(const_cast<uintptr_t*>(addr));
    if (cur == g_clean_eval_breaker.load(std::memory_order_relaxed)) return;
    if ((cur & static_cast<uintptr_t>(_PY_EVAL_EVENTS_MASK)) != 0u) return;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    PyThreadState* ts = PyThreadState_GetUnchecked();
    if (!ts || !ts->interp || has_active_or_registered_monitoring(ts)) return;
    if (_Py_atomic_load_uintptr_relaxed(const_cast<uintptr_t*>(addr)) != cur) return;
    g_clean_eval_breaker.store(cur, std::memory_order_release);
}

int handle_pending_eval() noexcept {
    PyThreadState* ts = PyThreadState_GetUnchecked();
    if (!ts) return PyErr_CheckSignals();
    if ((_Py_atomic_load_uintptr_relaxed(&ts->eval_breaker) & _PY_EVAL_EVENTS_MASK) == 0u) return 0;
    return _Py_HandlePending(ts);
}

bool has_active_observation(PyCodeObject* co) noexcept {
    PyThreadState* ts = PyThreadState_GetUnchecked();
    if (!ts) return false;
    if (ts->c_tracefunc != nullptr || ts->c_profilefunc != nullptr) return true;
    if (ts->interp != nullptr) {
        const auto& gm = ts->interp->monitors;
        for (size_t i = 0; i < _PY_MONITORING_UNGROUPED_EVENTS; ++i)
            if (gm.tools[i] != 0u) return true;
    }
    if (co != nullptr && co->_co_monitoring != nullptr) {
        const auto& am = co->_co_monitoring->active_monitors;
        for (size_t i = 0; i < _PY_MONITORING_UNGROUPED_EVENTS; ++i)
            if (am.tools[i] != 0u) return true;
    }
    return false;
}

int fire_line_event(PyCodeObject* co, int32_t lineno, bool& out_disabled) noexcept {
    out_disabled      = false;
    PyThreadState* ts = PyThreadState_GetUnchecked();
    if (!ts || !ts->interp || !co) {
        out_disabled = true;
        return 0;
    }
    uint8_t tools = ts->interp->monitors.tools[PY_MONITORING_EVENT_LINE];
    if (co->_co_monitoring != nullptr)
        tools |= co->_co_monitoring->active_monitors.tools[PY_MONITORING_EVENT_LINE];
    if (tools == 0u) {
        out_disabled = true;
        return 0;
    }
    PyObject* disable_obj  = monitoring_disable_sentinel();
    bool      any_active   = false;
    bool      all_disabled = true;
    for (int tid = 0; tid < PY_MONITORING_TOOL_IDS; ++tid) {
        if ((tools & (1u << tid)) == 0u) continue;
        PyObject* cb = ts->interp->monitoring_callables[tid][PY_MONITORING_EVENT_LINE];
        if (!cb || cb == Py_None) continue;
        any_active = true;
        Py_INCREF(cb);
        PyObject* line_obj = PyLong_FromLong(lineno);
        if (!line_obj) {
            Py_DECREF(cb);
            return -1;
        }
        PyObject* res = PyObject_CallFunctionObjArgs(
            cb, reinterpret_cast<PyObject*>(co), line_obj, nullptr
        );
        Py_DECREF(line_obj);
        Py_DECREF(cb);
        if (!res) return -1;
        if (res != disable_obj) all_disabled = false;
        Py_DECREF(res);
    }
    out_disabled = !any_active || all_disabled;
    return 0;
}

size_t pydictv_valid_offset() noexcept { return offsetof(PyDictValues, valid); }

size_t pydictv_values_offset() noexcept { return offsetof(PyDictValues, values); }

}   // namespace v16::py::island
