// SPDX-License-Identifier: MIT
#include <Python.h>

#include <cassert>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "registry.hpp"
#include "substrate/arch_traits.hpp"
#include "substrate/prim/lower.hpp"
#include "substrate/prim/ssa_builder.hpp"
#include "substrate/runtime/code_pool.hpp"

namespace {

using namespace v16;
using namespace v16::prim;
using namespace v16::substrate;

void require_test(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

/// Build and compile a constant-returning graph into a real executable code-pool unit.
substrate::compiled_unit* make_dummy_unit() {
    dct8::lexical_scope scope;
    compile_arena       arena(scope);
    prim_graph          g(arena, 1u);
    graph_builder       b(g);
    b.set_block(0u);
    auto         value = b.constant<int64_t>(42);
    val<any_rep> result{value.id};
    b.emit_return(std::span<const val<any_rep>>(&result, 1u));
    lower_env    env{};
    lower_config cfg{};
    cfg.qualname = "registry_test";
    cfg.filename = "registry_test.py";
    return compile_prim_unit(g, env, cfg, host_arch());
}

PyObject* probe_worker(PyObject*, PyObject* args) {
    PyObject* fn_obj;
    PyObject* dict_obj;
    PyObject* type_obj;
    if (!PyArg_ParseTuple(args, "OOO:probe_worker", &fn_obj, &dict_obj, &type_obj)) return nullptr;
    if (!PyFunction_Check(fn_obj) || !PyDict_Check(dict_obj) || !PyType_Check(type_obj)) {
        PyErr_SetString(PyExc_TypeError, "probe_worker expects function, dict, and type");
        return nullptr;
    }

    auto* fn   = reinterpret_cast<PyFunctionObject*>(fn_obj);
    auto* meta = py::ensure_fn_meta(fn, fn->vectorcall);
    if (!meta || !py::subscribe_dict_watch(dict_obj, meta)
        || !py::subscribe_type_watch(reinterpret_cast<PyTypeObject*>(type_obj), meta)) {
        PyErr_SetString(PyExc_RuntimeError, "registry worker setup failed");
        return nullptr;
    }
    auto* unit = make_dummy_unit();
    if (!unit || !py::install_sig_slot(meta, 0x1001u, unit, 0u, 1u)) {
        if (unit) substrate::release_unit_pin(unit);
        PyErr_SetString(PyExc_RuntimeError, "registry worker unit installation failed");
        return nullptr;
    }
    Py_RETURN_NONE;
}

PyObject* execute_script(const char* source) {
    PyObject* globals = PyDict_New();
    if (!globals) return nullptr;
    PyObject* builtins = PyEval_GetBuiltins();
    if (PyDict_SetItemString(globals, "__builtins__", builtins) < 0) {
        Py_DECREF(globals);
        return nullptr;
    }
    PyObject* result = PyRun_String(source, Py_file_input, globals, globals);
    Py_DECREF(globals);
    return result;
}

/// Run registry lifecycle and concurrent watcher checks from Python.
PyObject* run_all_tests(PyObject*, PyObject*) {
    try {
        py::init_registry_watchers();

        PyObject* globals = PyDict_New();
        require_test(globals != nullptr, "failed to allocate test globals");
        PyObject* builtins = PyEval_GetBuiltins();
        require_test(
            PyDict_SetItemString(globals, "__builtins__", builtins) == 0,
            "failed to install builtins"
        );
        const char* setup = "def registry_fn():\n"
                            "    return 1\n"
                            "def destroy_fn():\n"
                            "    return 2\n"
                            "class RegistryType:\n"
                            "    pass\n";
        require_test(
            PyRun_String(setup, Py_file_input, globals, globals) != nullptr,
            "failed to create registry fixtures"
        );

        auto* fn
            = reinterpret_cast<PyFunctionObject*>(PyDict_GetItemString(globals, "registry_fn"));
        auto* type = reinterpret_cast<PyTypeObject*>(PyDict_GetItemString(globals, "RegistryType"));
        require_test(fn != nullptr && type != nullptr, "missing registry fixtures");
        auto* meta = py::ensure_fn_meta(fn, fn->vectorcall);
        require_test(meta != nullptr, "function registration failed");
        auto* unit = make_dummy_unit();
        require_test(
            unit != nullptr && py::install_sig_slot(meta, 0x2001u, unit, 0u, 1u),
            "initial unit installation failed"
        );
        require_test(
            meta->sig_table[0].entry_pc.load(std::memory_order_acquire) != 0,
            "initial entry point was not published"
        );
        require_test(py::registry_compiled_fn_count() >= 1, "compiled function was not counted");

        PyObject* src = PyDict_New();
        require_test(src != nullptr, "dict source allocation failed");
        PyObject* initial_value = PyLong_FromLong(0);
        require_test(
            initial_value != nullptr && PyDict_SetItemString(src, "initial", initial_value) == 0,
            "dict source initialization failed"
        );
        Py_DECREF(initial_value);
        PyObject* watched_dst = PyDict_New();
        require_test(watched_dst != nullptr, "watched destination allocation failed");
        require_test(py::subscribe_dict_watch(watched_dst, meta), "dict subscription failed");
        unit = make_dummy_unit();
        require_test(
            unit != nullptr && py::install_sig_slot(meta, 0x2005u, unit, 0u, 1u),
            "dict clone unit installation failed"
        );
        const auto dict_before = substrate::get_code_pool_stats().unit_reclaims;
        require_test(PyDict_Merge(watched_dst, src, 1) == 0, "dict merge failed");
        require_test(
            meta->sig_table[0].entry_pc.load(std::memory_order_acquire) == 0,
            "dict clone did not detach the unit"
        );
        require_test(
            substrate::get_code_pool_stats().unit_reclaims > dict_before,
            "dict clone did not reclaim the unit"
        );
        Py_DECREF(watched_dst);
        Py_DECREF(src);

        PyObject* dict = PyDict_New();
        require_test(dict != nullptr, "dict allocation failed");
        require_test(py::subscribe_dict_watch(dict, meta), "dict subscription failed");
        unit = make_dummy_unit();
        require_test(
            unit != nullptr && py::install_sig_slot(meta, 0x2002u, unit, 0u, 1u),
            "dict ADDED unit installation failed"
        );
        const auto modified_before = substrate::get_code_pool_stats().unit_reclaims;
        PyObject*  changed_value   = PyLong_FromLong(1);
        require_test(
            changed_value != nullptr && PyDict_SetItemString(dict, "changed", changed_value) == 0,
            "dict ADDED mutation failed"
        );
        Py_DECREF(changed_value);
        require_test(
            meta->sig_table[0].entry_pc.load(std::memory_order_acquire) == 0,
            "dict ADDED did not detach the unit"
        );
        require_test(
            substrate::get_code_pool_stats().unit_reclaims > modified_before,
            "dict mutation did not reclaim the unit"
        );
        auto install_dict_unit = [&](uint64_t key, const char* message) {
            auto* next = make_dummy_unit();
            require_test(next != nullptr && py::install_sig_slot(meta, key, next, 0u, 1u), message);
        };
        install_dict_unit(0x2010u, "dict modified unit installation failed");
        changed_value = PyLong_FromLong(2);
        require_test(
            changed_value != nullptr && PyDict_SetItemString(dict, "changed", changed_value) == 0,
            "dict modification failed"
        );
        Py_DECREF(changed_value);
        require_test(
            meta->sig_table[0].entry_pc.load(std::memory_order_acquire) == 0,
            "dict MODIFIED did not detach the unit"
        );

        install_dict_unit(0x2011u, "dict deleted unit installation failed");
        require_test(PyDict_DelItemString(dict, "changed") == 0, "dict deletion failed");
        require_test(
            meta->sig_table[0].entry_pc.load(std::memory_order_acquire) == 0,
            "dict DELETED did not detach the unit"
        );

        install_dict_unit(0x2012u, "dict cleared unit installation failed");
        PyDict_Clear(dict);
        require_test(
            meta->sig_table[0].entry_pc.load(std::memory_order_acquire) == 0,
            "dict CLEARED did not detach the unit"
        );

        PyObject* dying_dict = PyDict_New();
        require_test(
            dying_dict != nullptr && py::subscribe_dict_watch(dying_dict, meta),
            "deallocated dict subscription failed"
        );
        install_dict_unit(0x2013u, "dict deallocated unit installation failed");
        Py_DECREF(dying_dict);
        require_test(
            meta->sig_table[0].entry_pc.load(std::memory_order_acquire) == 0,
            "dict DEALLOCATED did not detach the unit"
        );

        require_test(py::subscribe_type_watch(type, meta), "type subscription failed");
        unit = make_dummy_unit();
        require_test(
            unit != nullptr && py::install_sig_slot(meta, 0x2003u, unit, 0u, 1u),
            "type mutation reinstall failed"
        );
        const auto type_before = substrate::get_code_pool_stats().unit_reclaims;
        PyObject*  type_value  = PyLong_FromLong(7);
        require_test(
            type_value != nullptr
                && PyObject_SetAttrString(reinterpret_cast<PyObject*>(type), "changed", type_value)
                       == 0,
            "type mutation failed"
        );
        Py_XDECREF(type_value);
        require_test(
            meta->sig_table[0].entry_pc.load(std::memory_order_acquire) == 0,
            "type mutation did not detach the unit"
        );
        require_test(
            substrate::get_code_pool_stats().unit_reclaims > type_before,
            "type mutation did not reclaim the unit"
        );
        install_dict_unit(0x2014u, "function defaults unit installation failed");
        PyObject* defaults = PyTuple_New(0);
        require_test(
            defaults != nullptr
                && PyFunction_SetDefaults(reinterpret_cast<PyObject*>(fn), defaults) == 0,
            "function defaults mutation failed"
        );
        Py_DECREF(defaults);
        require_test(
            meta->sig_table[0].entry_pc.load(std::memory_order_acquire) == 0,
            "function MODIFY_DEFAULTS did not detach the unit"
        );

        auto* destroy_fn
            = reinterpret_cast<PyFunctionObject*>(PyDict_GetItemString(globals, "destroy_fn"));
        auto* destroy_meta = py::ensure_fn_meta(destroy_fn, destroy_fn->vectorcall);
        require_test(destroy_meta != nullptr, "destroy function registration failed");
        unit = make_dummy_unit();
        require_test(
            unit != nullptr && py::install_sig_slot(destroy_meta, 0x2004u, unit, 0u, 1u),
            "destroy function unit installation failed"
        );
        Py_INCREF(destroy_fn);
        require_test(
            PyDict_DelItemString(globals, "destroy_fn") == 0, "destroy function removal failed"
        );
        Py_DECREF(destroy_fn);
        require_test(PyGC_Collect() >= 0, "function collection failed");
        require_test(
            destroy_meta->destroyed.load(std::memory_order_acquire),
            "function destroy watcher did not run"
        );
        require_test(
            py::lookup_fn_meta(destroy_fn) == nullptr,
            "destroyed function remained in the shard registry"
        );
        require_test(
            destroy_meta->sig_table[0].entry_pc.load(std::memory_order_acquire) == 0,
            "function destroy did not detach the unit"
        );

        PyObject* stress = execute_script(
            "import gc, sys, threading\n"
            "def registry_fn():\n"
            "    return 3\n"
            "probe_worker = __import__('py_registry_probe').probe_worker\n"
            "shared = registry_fn\n"
            "shared_dict = {}\n"
            "class SharedType:\n"
            "    pass\n"
            "before = sys.getrefcount(shared)\n"
            "errors = []\n"
            "def worker(i):\n"
            "    try:\n"
            "        for n in range(8):\n"
            "            probe_worker(shared, shared_dict, SharedType)\n"
            "            shared_dict['value'] = (i, n)\n"
            "            shared_dict.copy()\n"
            "            setattr(SharedType, 'value', (i, n))\n"
            "    except BaseException as exc:\n"
            "        errors.append(exc)\n"
            "threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]\n"
            "for thread in threads: thread.start()\n"
            "for thread in threads: thread.join()\n"
            "assert not errors, errors\n"
            "assert sys.getrefcount(shared) == before\n"
        );
        require_test(stress != nullptr, "thread stress script failed");
        Py_DECREF(stress);

        meta->compiling.store(true, std::memory_order_release);
        py::reinit_registry_after_fork_child();
        require_test(
            !meta->compiling.load(std::memory_order_acquire),
            "fork-child reinitialization did not clear compiling state"
        );
        install_dict_unit(0x2015u, "post-fork watcher unit installation failed");
        require_test(
            PyDict_SetItemString(dict, "after_fork", Py_None) == 0,
            "post-fork watched dict mutation failed"
        );
        require_test(
            meta->sig_table[0].entry_pc.load(std::memory_order_acquire) == 0,
            "watchers were inactive after fork-child reinitialization"
        );
        Py_DECREF(dict);
        Py_DECREF(globals);
        Py_RETURN_NONE;
    } catch (const std::exception& exc) {
        PyErr_SetString(PyExc_AssertionError, exc.what());
        return nullptr;
    }
}

PyMethodDef methods[] = {
    {"run_all_tests", run_all_tests, METH_NOARGS, nullptr},
    {"probe_worker", probe_worker, METH_VARARGS, nullptr},
    {},
};

PyModuleDef_Slot slots[] = {
#ifdef Py_GIL_DISABLED
    {Py_mod_gil, Py_MOD_GIL_NOT_USED},
#endif
    {},
};

PyModuleDef module = {
    PyModuleDef_HEAD_INIT,
    "py_registry_probe",
    nullptr,
    0,
    methods,
    slots,
    nullptr,
    nullptr,
    nullptr,
};

}   // namespace

PyMODINIT_FUNC PyInit_py_registry_probe() { return PyModuleDef_Init(&module); }
