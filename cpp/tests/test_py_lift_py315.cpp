// SPDX-License-Identifier: MIT
#ifndef PY_SSIZE_T_CLEAN
#define PY_SSIZE_T_CLEAN
#endif
#include <Python.h>

#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "lift_py315.hpp"
#include "substrate/arch_traits.hpp"
#include "substrate/prim/lower.hpp"
#include "substrate/runtime/code_pool.hpp"

#define V16_CHECK(condition)                                                                   \
    do {                                                                                       \
        if (!(condition)) {                                                                    \
            PyErr_Print();                                                                     \
            std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #condition); \
            std::abort();                                                                      \
        }                                                                                      \
    } while (false)

namespace {

namespace prim      = v16::prim;
namespace substrate = v16::substrate;
using v16::py::LiftStatus;

#ifdef Py_GIL_DISABLED
constexpr bool IS_FREE_THREADED = true;
#else
constexpr bool IS_FREE_THREADED = false;
#endif

/// Exercise native scalar entries against CPython and verify unsupported bytecode rejection.
void run_all_tests() {
    PyObject* cases = PyModule_New("_py_lift_cases");
    V16_CHECK(cases != nullptr);
    PyObject* dict = PyModule_GetDict(cases);
    V16_CHECK(dict != nullptr);
    PyObject* executed = PyRun_String(
        "def f_int(a, b):\n"
        "    x = (a + b) * 3\n"
        "    return x - (a // b)\n"
        "def f_flt(x, y):\n"
        "    return (x * 2.5 + y) / 1.5\n"
        "def f_float_div(x, y):\n"
        "    return x / y\n"
        "def f_float_const():\n"
        "    return -0.0\n"
        "def f_bit(a, b):\n"
        "    return (a & b) | (a ^ b)\n"
        "def f_div(a, b):\n"
        "    return a / b\n"
        "def f_mix(a, b):\n"
        "    return a + 1.5\n"
        "def f_bool():\n"
        "    return True\n"
        "def f_unbound():\n"
        "    x\n"
        "    x = 1\n"
        "    return x\n"
        "def f_var(*args):\n"
        "    return 1\n"
        "def f_gen(x):\n"
        "    yield x\n"
        "def f_br(x):\n"
        "    return 1 if x else 2\n"
        "def f_list(x):\n"
        "    return [x, x]\n",
        Py_file_input,
        dict,
        dict
    );
    V16_CHECK(executed != nullptr);
    Py_DECREF(executed);

    {
        dct8::lexical_scope      scope;
        substrate::compile_arena arena(scope);
        PyObject*                fn = PyDict_GetItemString(dict, "f_int");
        V16_CHECK(fn != nullptr && PyFunction_Check(fn));
        constexpr std::array reps{prim::val_rep::i64, prim::val_rep::i64};
        auto                 out = v16::py::lift_py315_to_prim(
            reinterpret_cast<PyFunctionObject*>(fn), reps, IS_FREE_THREADED, arena
        );
        V16_CHECK(
            out.status == LiftStatus::Ok && out.opt_g != nullptr && out.frozen_resume_g != nullptr
        );
        prim::lower_result lres{};
        prim::lower_config cfg{};
        cfg.abi    = prim::entry_abi::c_scalar;
        auto* unit = prim::compile_prim_unit(*out.opt_g, {}, cfg, substrate::host_arch(), &lres);
        V16_CHECK(
            lres.ok() && unit != nullptr && unit->entry_count > 0 && unit->entry_ptrs[0] != nullptr
        );
        // The c_scalar entry has the integer signature declared by reps.
        auto native = reinterpret_cast<int64_t (*)(int64_t, int64_t)>(unit->entry_ptrs[0]);
        constexpr std::array<std::array<int64_t, 2>, 3> inputs{{{10, 3}, {-7, 2}, {0, 5}}};
        for (const auto& args : inputs) {
            PyObject* result = PyObject_CallFunction(
                fn, "LL", static_cast<long long>(args[0]), static_cast<long long>(args[1])
            );
            V16_CHECK(result != nullptr);
            const auto expected = PyLong_AsLongLong(result);
            Py_DECREF(result);
            V16_CHECK(!PyErr_Occurred());
            V16_CHECK(native(args[0], args[1]) == expected);
        }
        substrate::release_unit_pin(unit);
        prim::free_frozen_prim_graph(const_cast<prim::prim_graph*>(out.frozen_resume_g));
    }

    {
        dct8::lexical_scope      scope;
        substrate::compile_arena arena(scope);
        PyObject*                fn = PyDict_GetItemString(dict, "f_flt");
        V16_CHECK(fn != nullptr && PyFunction_Check(fn));
        constexpr std::array reps{prim::val_rep::f64, prim::val_rep::f64};
        auto                 out = v16::py::lift_py315_to_prim(
            reinterpret_cast<PyFunctionObject*>(fn), reps, IS_FREE_THREADED, arena
        );
        V16_CHECK(
            out.status == LiftStatus::Ok && out.opt_g != nullptr && out.frozen_resume_g != nullptr
        );
        prim::lower_result lres{};
        prim::lower_config cfg{};
        cfg.abi    = prim::entry_abi::c_scalar;
        auto* unit = prim::compile_prim_unit(*out.opt_g, {}, cfg, substrate::host_arch(), &lres);
        V16_CHECK(
            lres.ok() && unit != nullptr && unit->entry_count > 0 && unit->entry_ptrs[0] != nullptr
        );
        // The c_scalar entry has the floating-point signature declared by reps.
        auto native = reinterpret_cast<double (*)(double, double)>(unit->entry_ptrs[0]);
        constexpr std::array<std::array<double, 2>, 4> inputs{
            {{10.0, 3.0}, {-7.0, 2.0}, {0.0, 5.0}, {-0.0, -0.0}}
        };
        for (const auto& args : inputs) {
            PyObject* result = PyObject_CallFunction(fn, "dd", args[0], args[1]);
            V16_CHECK(result != nullptr);
            const double expected = PyFloat_AsDouble(result);
            Py_DECREF(result);
            V16_CHECK(!PyErr_Occurred());
            V16_CHECK(
                std::bit_cast<uint64_t>(native(args[0], args[1]))
                == std::bit_cast<uint64_t>(expected)
            );
        }
        substrate::release_unit_pin(unit);
        prim::free_frozen_prim_graph(const_cast<prim::prim_graph*>(out.frozen_resume_g));
    }

    {
        dct8::lexical_scope      scope;
        substrate::compile_arena arena(scope);
        PyObject*                fn = PyDict_GetItemString(dict, "f_float_div");
        V16_CHECK(fn != nullptr && PyFunction_Check(fn));
        constexpr std::array reps{prim::val_rep::f64, prim::val_rep::f64};
        auto                 out = v16::py::lift_py315_to_prim(
            reinterpret_cast<PyFunctionObject*>(fn), reps, IS_FREE_THREADED, arena
        );
        V16_CHECK(
            out.status == LiftStatus::Ok && out.opt_g != nullptr && out.frozen_resume_g != nullptr
        );
        V16_CHECK(out.frozen_resume_g->cutpoints.size() == 1u);
        const auto& cp = out.frozen_resume_g->cutpoints[0];
        V16_CHECK(cp.resume_prim_pc < out.frozen_resume_g->nodes.size());
        const auto& div_node = out.frozen_resume_g->nodes[cp.resume_prim_pc];
        V16_CHECK(div_node.op == static_cast<uint8_t>(prim::prim_op::binary));
        V16_CHECK(div_node.subop == static_cast<uint8_t>(prim::binary_kind::div_ieee));

        prim::lower_result lres{};
        prim::lower_config cfg{};
        cfg.abi    = prim::entry_abi::prim_status_out;
        auto* unit = prim::compile_prim_unit(*out.opt_g, {}, cfg, substrate::host_arch(), &lres);
        V16_CHECK(lres.ok() && unit != nullptr);
        using status_fn_t = uint32_t (*)(double, double, prim::prim_call_out*);
        auto native       = reinterpret_cast<status_fn_t>(unit->entry_ptrs[0]);
        for (const double denominator : {0.0, -0.0}) {
            prim::prim_call_out call_out{};
            const uint32_t      status = native(1.0, denominator, &call_out);
            V16_CHECK(status != V16_STATUS_OK);
            V16_CHECK(call_out.status != V16_STATUS_OK);
        }
        substrate::release_unit_pin(unit);
        prim::free_frozen_prim_graph(const_cast<prim::prim_graph*>(out.frozen_resume_g));
    }

    {
        dct8::lexical_scope      scope;
        substrate::compile_arena arena(scope);
        PyObject*                fn = PyDict_GetItemString(dict, "f_bit");
        V16_CHECK(fn != nullptr && PyFunction_Check(fn));
        constexpr std::array reps{prim::val_rep::i64, prim::val_rep::i64};
        auto                 out = v16::py::lift_py315_to_prim(
            reinterpret_cast<PyFunctionObject*>(fn), reps, IS_FREE_THREADED, arena
        );
        V16_CHECK(out.status == LiftStatus::Ok);
        prim::lower_result lres{};
        prim::lower_config cfg{};
        auto* unit = prim::compile_prim_unit(*out.opt_g, {}, cfg, substrate::host_arch(), &lres);
        V16_CHECK(lres.ok() && unit != nullptr);
        auto native = reinterpret_cast<int64_t (*)(int64_t, int64_t)>(unit->entry_ptrs[0]);
        V16_CHECK(native(7, 3) == 7);
        substrate::release_unit_pin(unit);
        prim::free_frozen_prim_graph(const_cast<prim::prim_graph*>(out.frozen_resume_g));
    }

    {
        dct8::lexical_scope      scope;
        substrate::compile_arena arena(scope);
        PyObject*                fn = PyDict_GetItemString(dict, "f_float_const");
        V16_CHECK(fn != nullptr && PyFunction_Check(fn));
        constexpr std::array<prim::val_rep, 0> reps{};
        auto                                   out = v16::py::lift_py315_to_prim(
            reinterpret_cast<PyFunctionObject*>(fn), reps, IS_FREE_THREADED, arena
        );
        V16_CHECK(out.status == LiftStatus::Ok);
        prim::lower_result lres{};
        prim::lower_config cfg{};
        auto* unit = prim::compile_prim_unit(*out.opt_g, {}, cfg, substrate::host_arch(), &lres);
        V16_CHECK(lres.ok() && unit != nullptr);
        auto native = reinterpret_cast<double (*)()>(unit->entry_ptrs[0]);
        V16_CHECK(std::bit_cast<uint64_t>(native()) == std::bit_cast<uint64_t>(-0.0));
        substrate::release_unit_pin(unit);
        prim::free_frozen_prim_graph(const_cast<prim::prim_graph*>(out.frozen_resume_g));
    }

    {
        dct8::lexical_scope      scope;
        substrate::compile_arena arena(scope);
        constexpr std::array     reps{prim::val_rep::i64, prim::val_rep::i64};
        for (const char* name : {"f_div", "f_mix"}) {
            PyObject* fn = PyDict_GetItemString(dict, name);
            V16_CHECK(fn != nullptr && PyFunction_Check(fn));
            auto out = v16::py::lift_py315_to_prim(
                reinterpret_cast<PyFunctionObject*>(fn), reps, IS_FREE_THREADED, arena
            );
            V16_CHECK(out.status == LiftStatus::Ok && out.opt_g != nullptr);
            prim::free_frozen_prim_graph(const_cast<prim::prim_graph*>(out.frozen_resume_g));
        }
        PyObject* bool_fn = PyDict_GetItemString(dict, "f_bool");
        V16_CHECK(bool_fn != nullptr && PyFunction_Check(bool_fn));
        constexpr std::array<prim::val_rep, 0> no_reps{};
        auto                                   bool_out = v16::py::lift_py315_to_prim(
            reinterpret_cast<PyFunctionObject*>(bool_fn), no_reps, IS_FREE_THREADED, arena
        );
        V16_CHECK(bool_out.status == LiftStatus::Ok && bool_out.opt_g != nullptr);
        prim::free_frozen_prim_graph(const_cast<prim::prim_graph*>(bool_out.frozen_resume_g));
        PyObject* var_fn = PyDict_GetItemString(dict, "f_var");
        V16_CHECK(var_fn != nullptr && PyFunction_Check(var_fn));
        auto var_out = v16::py::lift_py315_to_prim(
            reinterpret_cast<PyFunctionObject*>(var_fn), no_reps, IS_FREE_THREADED, arena
        );
        V16_CHECK(var_out.status == LiftStatus::UnsupportedCodeFlags);

        PyObject* unbound_fn = PyDict_GetItemString(dict, "f_unbound");
        V16_CHECK(unbound_fn != nullptr && PyFunction_Check(unbound_fn));
        auto unbound_out = v16::py::lift_py315_to_prim(
            reinterpret_cast<PyFunctionObject*>(unbound_fn), no_reps, IS_FREE_THREADED, arena
        );
        V16_CHECK(unbound_out.status == LiftStatus::UnsupportedOpcode);
    }

    {
        dct8::lexical_scope      scope;
        substrate::compile_arena arena(scope);
        constexpr std::array     reps{prim::val_rep::i64};
        PyObject*                fn = PyDict_GetItemString(dict, "f_gen");
        V16_CHECK(fn != nullptr && PyFunction_Check(fn));
        auto out = v16::py::lift_py315_to_prim(
            reinterpret_cast<PyFunctionObject*>(fn), reps, IS_FREE_THREADED, arena
        );
        V16_CHECK(out.status == LiftStatus::UnsupportedCodeFlags);
        prim::free_frozen_prim_graph(const_cast<prim::prim_graph*>(out.frozen_resume_g));
    }

    {
        dct8::lexical_scope      scope;
        substrate::compile_arena arena(scope);
        constexpr std::array     reps{prim::val_rep::i64};
        PyObject*                fn = PyDict_GetItemString(dict, "f_br");
        V16_CHECK(fn != nullptr && PyFunction_Check(fn));
        auto out = v16::py::lift_py315_to_prim(
            reinterpret_cast<PyFunctionObject*>(fn), reps, IS_FREE_THREADED, arena
        );
        V16_CHECK(out.status == LiftStatus::Ok && out.opt_g != nullptr);
        prim::lower_result lres{};
        prim::lower_config cfg{};
        auto* unit = prim::compile_prim_unit(*out.opt_g, {}, cfg, substrate::host_arch(), &lres);
        V16_CHECK(lres.ok() && unit != nullptr);
        auto native = reinterpret_cast<int64_t (*)(int64_t)>(unit->entry_ptrs[0]);
        for (int64_t x : {0, 1, -9}) {
            PyObject* expected = PyObject_CallFunction(fn, "L", static_cast<long long>(x));
            V16_CHECK(expected != nullptr && native(x) == PyLong_AsLongLong(expected));
            Py_DECREF(expected);
        }
        substrate::release_unit_pin(unit);
        prim::free_frozen_prim_graph(const_cast<prim::prim_graph*>(out.frozen_resume_g));

        fn = PyDict_GetItemString(dict, "f_list");
        V16_CHECK(fn != nullptr && PyFunction_Check(fn));
        auto unsupported = v16::py::lift_py315_to_prim(
            reinterpret_cast<PyFunctionObject*>(fn), reps, IS_FREE_THREADED, arena
        );
        V16_CHECK(unsupported.status == LiftStatus::UnsupportedOpcode);
    }
    Py_DECREF(cases);
}

PyObject* py_run_all_tests(PyObject*, PyObject*) {
    run_all_tests();
    Py_RETURN_NONE;
}

PyMethodDef methods[] = {
    {"run_all_tests", py_run_all_tests, METH_NOARGS, nullptr},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef module = {
    PyModuleDef_HEAD_INIT,
    "py_lift_probe",
    nullptr,
    -1,
    methods,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
};

}   // namespace

/// Create the probe module with an explicit test entry point.
PyMODINIT_FUNC PyInit_py_lift_probe() {
    PyObject* result = PyModule_Create(&module);
    if (result == nullptr) return nullptr;
#ifdef Py_GIL_DISABLED
    if (PyUnstable_Module_SetGIL(result, Py_MOD_GIL_NOT_USED) < 0) {
        Py_DECREF(result);
        return nullptr;
    }
#endif
    return result;
}
