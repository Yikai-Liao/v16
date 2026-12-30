// SPDX-License-Identifier: MIT
#include "vectorcall_dispatch.hpp"

#include <array>
#include <stdexcept>
#include <string>

#include "substrate/arch_traits.hpp"
#include "substrate/mach_ir.hpp"
#include "runtime_bridge.hpp"
#include "substrate/prim/lower.hpp"
#include "substrate/prim/ssa_builder.hpp"
#include "substrate/runtime/code_pool.hpp"

using namespace v16;
using namespace v16::py;
using namespace v16::prim;

namespace {
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct StatusContext {
    int spill_mode = 0;
};

uint32_t test_spill_cb(const substrate::deopt_spill_frame* frame, void* raw_ctx) {
    auto* out = static_cast<prim_call_out*>(frame->call_out);
    auto* ctx = static_cast<StatusContext*>(raw_ctx);
    if (ctx->spill_mode == 1) {
        out->status          = V16_STATUS_BOXED;
        out->rets[0].obj_ref = py_box_i64(919);
        return V16_STATUS_BOXED;
    }
    PyErr_SetString(PyExc_ZeroDivisionError, "boom");
    out->status = V16_STATUS_EXC;
    return V16_STATUS_EXC;
}

/// Compile and install a typed primitive graph into a Python function's SigSlot table.
substrate::compiled_unit* install(
    PyFunctionObject*        fn,
    std::span<const val_rep> reps,
    val_rep                  ret,
    binary_kind              op = binary_kind::add
) {
    dct8::lexical_scope      scope;
    substrate::compile_arena arena(scope);
    prim_graph               graph(arena, static_cast<uint32_t>(reps.size()));
    slot_ssa_builder         ssa(graph, static_cast<uint32_t>(reps.size()));
    ssa.begin_block(0);
    std::array<val<any_rep>, 4> args{};
    for (size_t i = 0; i < reps.size(); ++i)
        args[i] = {ssa.bind_entry_param(static_cast<uint16_t>(i), reps[i]).id};
    val<any_rep> result{};
    if (reps.empty()) {
        result = {ssa.emit().constant<int64_t>(42).id};
    } else if (reps.size() == 1) {
        result = args[0];
    } else if (ret == val_rep::f64) {
        std::array<val<double>, 2> fp_args{};
        for (size_t i = 0; i < 2; ++i) {
            if (reps[i] == val_rep::f64) {
                fp_args[i] = {args[i].id};
            } else {
                fp_args[i]
                    = ssa.emit().cast<double, int64_t>(cast_kind::int_to_float_ieee, {args[i].id});
            }
        }
        result = {ssa.emit().binary<double>(op, fp_args[0], fp_args[1]).id};
    } else {
        result = {ssa.emit().binary<int64_t>(op, {args[0].id}, {args[1].id}).id};
    }
    ssa.emit_return(std::span<const val<any_rep>>(&result, 1));
    check(ssa.finalize(), "SSA finalization failed");
    lower_env    env{};
    lower_config cfg{};
    cfg.abi      = entry_abi::prim_status_out;
    cfg.qualname = "vectorcall_probe";
    cfg.filename = "<vectorcall-probe>";
    auto* unit   = compile_prim_unit(graph, env, cfg, substrate::host_arch());
    check(unit != nullptr, "primitive compilation failed");
    auto* meta = ensure_fn_meta_fast(fn, jit_vectorcall_meta, py_vectorcall_trampoline);
    unit->expected_dep_epoch = uint32_t(meta->dep_epoch.load(std::memory_order_acquire));
    check(
        meta
            && install_sig_slot(
                meta,
                pack_sig_slot_key(reps, ret),
                unit,
                meta->dep_epoch.load(std::memory_order_acquire)
            ),
        "SigSlot installation failed"
    );
    return unit;
}

/// Exercise status callbacks, detached fallback, and metadata invalidation.
void test_four_statuses_and_invalidation(PyObject* globals) {
    auto* fn = reinterpret_cast<PyFunctionObject*>(PyDict_GetItemString(globals, "status"));
    check(fn != nullptr, "missing status function");

    dct8::lexical_scope      scope;
    substrate::compile_arena arena(scope);
    prim_graph               graph(arena, 1u);
    slot_ssa_builder         ssa(graph, 1u);
    ssa.begin_block(0);
    const auto x       = ssa.bind_entry_param(0, val_rep::i64);
    const auto zero    = ssa.emit().constant<int64_t>(0);
    const auto nonzero = ssa.emit().compare<int64_t>(cmp_pred::ne, {x.id}, zero);
    ssa.emit().guard_pred(nonzero, 0);
    const auto         answer = ssa.emit().constant<int64_t>(42);
    const val<any_rep> ret{answer.id};
    ssa.emit_return(std::span<const val<any_rep>>(&ret, 1));
    check(ssa.finalize(), "status SSA finalization failed");

    uint8_t       detached_byte = 0;
    StatusContext ctx{};
    lower_env     env{};
    env.detached_flag_addr   = &detached_byte;
    env.on_deopt_spill_frame = test_spill_cb;
    env.deopt_ctx            = &ctx;
    lower_config cfg{};
    cfg.abi      = entry_abi::prim_status_out;
    cfg.qualname = "vectorcall_status";
    cfg.filename = "<vectorcall-probe>";
    auto* unit   = compile_prim_unit(graph, env, cfg, substrate::host_arch());
    check(unit != nullptr, "status compilation failed");
    auto*            meta = ensure_fn_meta_fast(fn, jit_vectorcall_meta, py_vectorcall_trampoline);
    const std::array reps{val_rep::i64};
    unit->expected_dep_epoch = uint32_t(meta->dep_epoch.load(std::memory_order_acquire));
    check(
        meta
            && install_sig_slot(
                meta,
                pack_sig_slot_key(reps, val_rep::i64),
                unit,
                meta->dep_epoch.load(std::memory_order_acquire)
            ),
        "status SigSlot installation failed"
    );

    PyObject* result = PyRun_String("assert status(1) == 42", Py_single_input, globals, globals);
    check(result != nullptr, "status OK failed");
    Py_DECREF(result);

    ctx.spill_mode    = 1;
    const auto deopts = meta->deopt_count.load(std::memory_order_relaxed);
    result            = PyRun_String("assert status(0) == 919", Py_single_input, globals, globals);
    check(
        result != nullptr && meta->deopt_count.load(std::memory_order_relaxed) == deopts + 1,
        "status BOXED failed"
    );
    Py_XDECREF(result);

    ctx.spill_mode = 2;
    result         = PyRun_String(
        "try:\n status(0)\nexcept ZeroDivisionError:\n pass\nelse:\n raise AssertionError",
        Py_single_input,
        globals,
        globals
    );
    check(result != nullptr, "status EXC failed");
    Py_DECREF(result);

    const auto bailouts = meta->bailout_calls.load(std::memory_order_relaxed);
    detached_byte       = 1;
    result              = PyRun_String("assert status(1) == 42", Py_single_input, globals, globals);
    check(
        result != nullptr && meta->bailout_calls.load(std::memory_order_relaxed) == bailouts + 1,
        "status DETACHED failed"
    );
    Py_DECREF(result);

    invalidate_fn_meta(meta);
    result = PyRun_String("assert status(1) == 42", Py_single_input, globals, globals);
    check(result != nullptr, "invalidated fallback failed");
    Py_DECREF(result);
}

/// Run vectorcall dispatch checks.
PyObject* run_all_tests(PyObject*, PyObject*) {
    bool ok = false;
    try {
        set_process_jit_enabled(true, 1, true);
        init_registry_watchers();
        PyObject* globals = PyDict_New();
        check(globals != nullptr, "globals allocation failed");
        const char* source
            = "def add(a, b): return a + b\ndef zero(): return 42\ndef status(x): return x + 41\n";
        check(
            PyRun_String(source, Py_file_input, globals, globals) != nullptr,
            "fixture creation failed"
        );
        auto* add  = reinterpret_cast<PyFunctionObject*>(PyDict_GetItemString(globals, "add"));
        auto* zero = reinterpret_cast<PyFunctionObject*>(PyDict_GetItemString(globals, "zero"));
        check(add && zero, "missing functions");
        test_four_statuses_and_invalidation(globals);
        const std::array ints{val_rep::i64, val_rep::i64};
        const std::array floats{val_rep::f64, val_rep::f64};
        const std::array mixed{val_rep::i64, val_rep::f64};
        install(add, ints, val_rep::i64);
        install(add, floats, val_rep::f64);
        install(add, mixed, val_rep::f64);
        install(zero, std::span<const val_rep>{}, val_rep::i64);
        PyObject* result = PyRun_String(
            "assert add((1 << 60) + 7, 10) == (1 << 60) + 17\n"
            "assert add(1.25, 2.5) == 3.75\n"
            "assert add(2, 0.5) == 2.5\nassert zero() == 42\n"
            "assert add('a', 'b') == 'ab' and add(True, 2) == 3\n"
            "assert add(a=1, b=2) == 3\n"
            "import threading\n"
            "ts=[threading.Thread(target=lambda: [add(i, 1) for i in range(100)]) for _ in "
            "range(4)]\n"
            "[t.start() for t in ts]; [t.join() for t in ts]\n",
            Py_file_input,
            globals,
            globals
        );
        check(result != nullptr, "vectorcall assertions failed");
        Py_DECREF(result);
        Py_DECREF(globals);
        set_process_jit_enabled(false);
        ok = true;
        Py_RETURN_NONE;
    } catch (const std::exception& e) {
        set_process_jit_enabled(false);
        if (!ok && !PyErr_Occurred()) PyErr_SetString(PyExc_AssertionError, e.what());
        return nullptr;
    }
}
}   // namespace

static PyMethodDef methods[] = {
    {"run_all_tests", run_all_tests, METH_NOARGS, "Run vectorcall dispatch checks."},
    {nullptr, nullptr, 0, nullptr},
};
static PyModuleDef module
    = {PyModuleDef_HEAD_INIT,
       "py_vectorcall_dispatch_probe",
       nullptr,
       -1,
       methods,
       nullptr,
       nullptr,
       nullptr,
       nullptr};

/// Initialize the vectorcall dispatch probe extension.
PyMODINIT_FUNC PyInit_py_vectorcall_dispatch_probe() {
    PyObject* mod = PyModule_Create(&module);
#ifdef Py_GIL_DISABLED
    if (mod != nullptr) PyUnstable_Module_SetGIL(mod, Py_MOD_GIL_NOT_USED);
#endif
    return mod;
}
