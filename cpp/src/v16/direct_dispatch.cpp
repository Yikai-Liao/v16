#define PY_SSIZE_T_CLEAN

#include "v16/direct_dispatch.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <span>
#include <string_view>

#include "substrate/compile_arena.hpp"
#include "substrate/executable_pool.hpp"
#include "substrate/mach_ir.hpp"
#include "entry_stub_table.hpp"
#include "v16/flat_ssa.hpp"
#include "v16/runtime_stats.hpp"

namespace v16 {

void store_fn_vectorcall(PyFunctionObject* fn, vectorcallfunc vc, uint32_t func_ver) noexcept {
    if (!fn || !vc) return;
#if defined(Py_GIL_DISABLED)
    static_assert(std::atomic_ref<vectorcallfunc>::is_always_lock_free,
                  "vectorcallfunc must support lock-free atomic_ref on 3.15t");
    static_assert(std::atomic_ref<uint32_t>::is_always_lock_free,
                  "func_version must support lock-free atomic_ref on 3.15t");
    std::atomic_ref<uint32_t>(fn->func_version).store(func_ver, std::memory_order_release);
    std::atomic_ref<vectorcallfunc>(fn->vectorcall).store(vc, std::memory_order_release);
#else
    PyFunction_SetVectorcall(fn, vc);
    fn->func_version = func_ver;
#endif
}

vectorcallfunc load_fn_vectorcall(PyFunctionObject* fn) noexcept {
    if (!fn) return nullptr;
#if defined(Py_GIL_DISABLED)
    return std::atomic_ref<vectorcallfunc>(fn->vectorcall).load(std::memory_order_acquire);
#else
    return fn->vectorcall;
#endif
}

bool function_has_annotations(PyFunctionObject* fn) noexcept {
    if (!fn) return false;
    bool has_annotate = false;
    PyObject* ann = nullptr;
    Py_BEGIN_CRITICAL_SECTION(fn);
    has_annotate = (fn->func_annotate != nullptr);
    if (!has_annotate && fn->func_annotations && PyDict_Check(fn->func_annotations)) {
        ann = Py_NewRef(fn->func_annotations);
    }
    Py_END_CRITICAL_SECTION();
    if (has_annotate) return true;
    if (!ann) return false;
    const bool non_empty = PyDict_Size(ann) > 0;
    Py_DECREF(ann);
    return non_empty;
}

bool is_code_jit_eligible(PyCodeObject* co, bool& out_has_loop, bool explicit_jit) noexcept {
    out_has_loop = false;
    if (!co || co->co_argcount > 16 || co->co_kwonlyargcount != 0 || co->co_ncellvars > 0) {
        return false;
    }
    if (co->co_flags & (CO_VARARGS | CO_VARKEYWORDS | CO_GENERATOR | CO_COROUTINE | CO_ASYNC_GENERATOR)) {
        return false;
    }
    if (co->co_filename && PyUnicode_Check(co->co_filename)) {
        const char* fnm = PyUnicode_AsUTF8(co->co_filename);
        if (fnm && std::strncmp(fnm, "<frozen", 7) == 0) return false;
    }
    if (co->co_name && PyUnicode_Check(co->co_name)) {
        const char* cnm = PyUnicode_AsUTF8(co->co_name);
        if (cnm && std::strcmp(cnm, "__annotate__") == 0) return false;
    }
    return can_jit_bytecode(co, out_has_loop, explicit_jit);
}

const PyObject* const* resolve_vectorcall_args(
    PyFunctionObject* fn, PyCodeObject* co, PyObject* const* args,
    Py_ssize_t nargs, PyObject* kwnames, PyObject* buf[16], Py_ssize_t& out_n) noexcept {
    if (kwnames) return nullptr;
    const Py_ssize_t exp = co->co_argcount;
    if (nargs == exp) {
        out_n = exp;
        return args;
    }
    if (nargs > exp || exp > 16 || !fn->func_defaults || !PyTuple_Check(fn->func_defaults)) {
        return nullptr;
    }
    const Py_ssize_t ndef = PyTuple_GET_SIZE(fn->func_defaults);
    const Py_ssize_t min_a = exp - ndef;
    if (nargs < min_a) return nullptr;
    for (Py_ssize_t i = 0; i < nargs; ++i) buf[i] = args[i];
    for (Py_ssize_t i = nargs; i < exp; ++i) buf[i] = PyTuple_GET_ITEM(fn->func_defaults, i - min_a);
    out_n = exp;
    return buf;
}

bool materialize_unit_bundle(
    v16::substrate::CompileArena& arena,
    CompiledPyUnit& unit,
    const v16::substrate::CompiledArtifact& fast_art,
    const v16::substrate::CompiledArtifact* inner_art,
    const v16::substrate::InspectArtifact* fast_inspect,
    const v16::substrate::InspectArtifact* inner_inspect) noexcept {
    using namespace v16::substrate;
    if (!fast_art.ok() || (inner_art && !inner_art->ok()) || arena.oom()) return false;

    CodeEntrySpec specs[2]{};
    specs[0] = CodeEntrySpec{&fast_art, unit.qualname, fast_inspect};
    size_t nspecs = 1;
    char inner_sym_buf[256];
    if (inner_art) {
        const int in_len = std::snprintf(
            inner_sym_buf, sizeof(inner_sym_buf), "%.*s.inner",
            static_cast<int>(std::min<size_t>(unit.qualname.size(), 240u)), unit.qualname.data());
        const std::string_view inner_sym(
            inner_sym_buf,
            in_len > 0 ? std::min<size_t>(static_cast<size_t>(in_len), sizeof(inner_sym_buf) - 1u)
                       : 0u);
        specs[1] = CodeEntrySpec{inner_art, inner_sym, inner_inspect};
        nspecs = 2;
    }

    unit.exec_handle = materialize(std::span<const CodeEntrySpec>(specs, nspecs));
    if (!unit.exec_handle.valid() || unit.exec_handle.entry_count() != nspecs) {
        unit.exec_handle.release();
        return false;
    }
    unit.hot.expected_nargs = static_cast<int32_t>(unit.expected_nargs);
    unit.self_native_fn = unit.exec_handle.entry_as<void*>(0);
    unit.vectorcall_entry = nullptr;
    unit.vectorcall_code_bytes = STUB_SLOT_BYTES;
    unit.has_inner_exec = (inner_art != nullptr);
    return unit.self_native_fn != nullptr;
}

} // namespace v16
