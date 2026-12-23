// SPDX-License-Identifier: MIT
#include <memory>
#include <thread>
#include <vector>

#include <Python.h>

#include "runtime/compat.hpp"
#include "runtime/island.hpp"
#include "runtime/manifest.hpp"

namespace {
using namespace v16::py;

struct release {
    void operator()(PyObject* obj) const { Py_DECREF(obj); }
};
using owned = std::unique_ptr<PyObject, release>;

#define V16_CHECK(expr)                                                          \
    do {                                                                         \
        if (!(expr)) {                                                           \
            if (!PyErr_Occurred()) PyErr_SetString(PyExc_AssertionError, #expr); \
            return false;                                                        \
        }                                                                        \
    } while (false)

bool test_compat() {
#if PY_VERSION_HEX >= 0x030D0000
    static_assert(sizeof(mutex) == 1);
#endif
    mutex mu;
    owned mp(PyDict_New()), key(PyUnicode_FromString("manifest key")), val(PyList_New(0));
    V16_CHECK(mp && key && val);
    {
        lock_guard guard(mu);
        V16_CHECK(read_unicode_cached_hash(key.get()) == -1);
        V16_CHECK(PyDict_SetItem(mp.get(), key.get(), val.get()) == 0);
    }
    lock_guard guard(mu);
    V16_CHECK(read_unicode_cached_hash(key.get()) == PyObject_Hash(key.get()));
    PyObject* result = nullptr;
    V16_CHECK(dict_get_item_ref(mp.get(), key.get(), &result) == 1);
    owned item(result);
    V16_CHECK(PyDict_DelItem(mp.get(), key.get()) == 0);
    V16_CHECK(item.get() == val.get() && Py_REFCNT(val.get()) == 2);
    V16_CHECK(dict_get_item_ref(mp.get(), key.get(), &result) == 0);
    V16_CHECK(!result && !PyErr_Occurred());
    result = val.get();
    V16_CHECK(dict_get_item_ref(mp.get(), val.get(), &result) == -1);
    V16_CHECK(!result && PyErr_ExceptionMatches(PyExc_TypeError));
    PyErr_Clear();
    V16_RACE_PAUSE(3u);
    configure_race_pause(uint64_t{1} << 3u, 1u);
    V16_RACE_PAUSE(3u);
    configure_race_pause(0ULL, 0u);

    mutex fork_mu;
    fork_mu.lock();
    V16_CHECK(fork_mu.reinit_after_fork());
    {
        lock_guard after_fork(fork_mu);
    }
    return true;
}

bool test_refs() {
    const auto& rc = host_rc_contract();
    V16_CHECK(rc.incref_pmost && rc.decref_pmost && rc.incref_cabi && rc.decref_cabi);
    V16_CHECK(is_immortal_obj(Py_None));
    const auto before = Py_REFCNT(Py_None);
    V16_CHECK(rc.decref_pmost(reinterpret_cast<uint64_t>(Py_None)) == 0);
    V16_CHECK(Py_REFCNT(Py_None) == before);

    owned obj(PyList_New(0));
    V16_CHECK(obj && !is_immortal_obj(obj.get()));
    const auto raw = reinterpret_cast<uint64_t>(obj.get());
    V16_CHECK(rc.decref_pmost(raw) == 1 && Py_REFCNT(obj.get()) == 1);
    rc.incref_pmost(raw);
    V16_CHECK(Py_REFCNT(obj.get()) == 2);
#ifdef Py_REF_DEBUG
    V16_CHECK(rc.decref_pmost(raw) == 1 && Py_REFCNT(obj.get()) == 2);
    rc.decref_cabi(raw);
#else
    V16_CHECK(rc.decref_pmost(raw) == 0 && Py_REFCNT(obj.get()) == 1);
#endif
    rc.incref_cabi(raw);
    V16_CHECK(Py_REFCNT(obj.get()) == 2);
    rc.decref_cabi(raw);
    V16_CHECK(Py_REFCNT(obj.get()) == 1);

#ifdef Py_GIL_DISABLED
    V16_CHECK(rc.is_free_threaded && rc.inline_binding == V16_BIND_DISABLED);
    V16_CHECK(obj->ob_tid == _Py_ThreadId());
    uint32_t status    = 0;
    bool     unchanged = false;
    // Transfer a shared reference back to the test so dropping the owner's last
    // local ref below produces a real merged object without manufacturing BRC flags.

    std::thread worker([&] {
        const auto state = PyGILState_Ensure();
        rc.incref_cabi(raw);
        const auto shared = obj->ob_ref_shared;
        status            = rc.decref_pmost(raw);
        unchanged         = obj->ob_tid != 0 && obj->ob_tid != _Py_ThreadId()
                            && obj->ob_ref_shared == shared && obj->ob_ref_local == 1;
        PyGILState_Release(state);
    });
    auto*       state = PyEval_SaveThread();
    worker.join();
    PyEval_RestoreThread(state);
    V16_CHECK(unchanged && status == 1 && Py_REFCNT(obj.get()) == 2);
    rc.decref_cabi(raw);
    V16_CHECK(obj->ob_tid == 0 && Py_REFCNT(obj.get()) == 1);
    V16_CHECK(rc.decref_pmost(raw) == 1 && Py_REFCNT(obj.get()) == 1);
#ifndef Py_REF_DEBUG
    rc.incref_pmost(raw);
    V16_CHECK(Py_REFCNT(obj.get()) == 2);
    V16_CHECK(rc.decref_pmost(raw) == 0 && Py_REFCNT(obj.get()) == 1);
#endif
#elif !defined(Py_REF_DEBUG)
    V16_CHECK(!rc.is_free_threaded && rc.inline_binding == V16_BIND_INLINE_OFFSET);
    V16_CHECK(rc.refcnt_offset == offsetof(PyObject, ob_refcnt));
    V16_CHECK(rc.refcnt_width == sizeof(obj->ob_refcnt));
    V16_CHECK((rc.immortal_bit_check & Py_None->ob_refcnt) != 0);
    V16_CHECK((rc.immortal_bit_check & obj->ob_refcnt) == 0);
    // Simulate a non-canonical immortal refcount (bit 31 set, low bit perturbed from initial).
    const auto saved_none_rc = Py_None->ob_refcnt;
    const auto perturbed_rc = static_cast<Py_ssize_t>(static_cast<uint64_t>(saved_none_rc) ^ 1ULL);
    Py_None->ob_refcnt = perturbed_rc;
    const bool still_immortal = is_immortal_obj(Py_None);
    const uint32_t dec_status = rc.decref_pmost(reinterpret_cast<uint64_t>(Py_None));
    const bool untouched = (Py_None->ob_refcnt == perturbed_rc);
    Py_None->ob_refcnt = saved_none_rc;
    V16_CHECK(still_immortal && dec_status == 0u && untouched);
#endif
    return true;
}

bool test_exceptions() {
    owned scope(PyDict_New());
    V16_CHECK(scope);
    // Compare every field, including multi-byte lengths and cleanup handlers, with dis.
    constexpr auto source = R"py(
import dis
exec("def f(x):\n try:\n" + "  x += 1\n" * 90 + " except ValueError:\n  return x\n")
code = f.__code__
expected = [(e.start, e.end, e.target, e.depth, e.lasti)
            for e in dis.Bytecode(f).exception_entries]
empty = (lambda: None).__code__
invalid = [code.replace(co_exceptiontable=t) for t in (
    b'\x00\x01\x01\x00', b'\xc0\x00\x01\x01\x00', b'\x80\x81\x01\x00',
    b'\x82\x01\x01\x00\x80\x01\x01\x00',
    code.co_exceptiontable[:-1], b'\x80\x00\x01\x00', b'\x80\x01\x01\x7f\x7f\x7f\x00',
    b'\xff\x7f\x7f\x7f\x7f\x3f\x01\x01\x00', b'\x80\x01\x7f\x3f\x00')]
)py";

    owned result(PyRun_String(source, Py_file_input, scope.get(), scope.get()));
    V16_CHECK(result);
    const auto lookup = [&](const char* name) { return PyDict_GetItemString(scope.get(), name); };
    std::vector<v16_exc_range> ranges;
    V16_CHECK(decode_exception_table(reinterpret_cast<PyCodeObject*>(lookup("code")), ranges));
    V16_CHECK(!ranges.empty());
    owned actual(PyList_New(0));
    V16_CHECK(actual);
    for (const auto& r : ranges) {
        owned row(Py_BuildValue(
            "(IIIii)",
            r.start_bc_offset,
            r.end_bc_offset,
            r.handler_bb_id,
            r.stack_depth,
            r.push_lasti
        ));
        V16_CHECK(row && PyList_Append(actual.get(), row.get()) == 0);
    }
    V16_CHECK(PyObject_RichCompareBool(actual.get(), lookup("expected"), Py_EQ) == 1);
    auto* invalid = lookup("invalid");
    for (Py_ssize_t i = 0; i < PyList_GET_SIZE(invalid); ++i) {
        auto* code = reinterpret_cast<PyCodeObject*>(PyList_GET_ITEM(invalid, i));
        V16_CHECK(!decode_exception_table(code, ranges) && !ranges.empty());
    }
    V16_CHECK(decode_exception_table(reinterpret_cast<PyCodeObject*>(lookup("empty")), ranges));
    V16_CHECK(ranges.empty());
    return true;
}

/// Verify the core island and pure public C-API fallback capabilities.
bool test_island() {
    PyObject* gil_enabled = PySys_GetObject("_is_gil_enabled");
    V16_CHECK(gil_enabled != nullptr);
    owned expected_gil(PyObject_CallNoArgs(gil_enabled));
    V16_CHECK(expected_gil != nullptr);
    const int expected_gil_enabled = PyObject_IsTrue(expected_gil.get());
    V16_CHECK(expected_gil_enabled >= 0);
    V16_CHECK(island::is_gil_enabled_runtime() == (expected_gil_enabled != 0));
#if defined(V16_PURE_PUBLIC_FALLBACK)
    V16_CHECK(!island::is_active());
#else
    V16_CHECK(island::is_active());
#endif
    for (uint32_t idx = 0; idx < 12u; ++idx) {
        owned cst(island::load_common_constant(idx));
        V16_CHECK(cst != nullptr);
        if (idx == 7u) V16_CHECK(cst.get() == Py_None);
        if (idx == 9u) V16_CHECK(cst.get() == Py_True);
        if (idx == 10u) V16_CHECK(cst.get() == Py_False);
        if (idx == 11u) V16_CHECK(PyLong_AsLong(cst.get()) == -1);
    }
    V16_CHECK(island::load_common_constant(12u) == nullptr && PyErr_Occurred());
    PyErr_Clear();

    PyThreadState* ts = PyThreadState_GET();
    uintptr_t clean_eb = 0u;
    const uintptr_t* eb_ptr = island::eval_breaker_address(ts, clean_eb);
    if (island::is_active()) V16_CHECK(eb_ptr != nullptr);
    else V16_CHECK(eb_ptr == nullptr && clean_eb == 0u);
    V16_CHECK(island::handle_pending_eval(ts) == 0);

    owned scope(PyDict_New());
    V16_CHECK(scope != nullptr);
    constexpr auto tb_src = R"py(
class BoxObj:
    def __init__(self, v):
        self.v = v

def plain_fn(seed):
    local = seed + 1
    raise ValueError(local)

def make_closure(seed):
    captured = seed
    def inner():
        local = captured + 1
        raise ValueError(local)
    return inner

inst = BoxObj(987)
closure_fn = make_closure(41)
)py";
    owned run_tb(PyRun_String(tb_src, Py_file_input, scope.get(), scope.get()));
    V16_CHECK(run_tb != nullptr);
    auto* plain_fn = reinterpret_cast<PyFunctionObject*>(
        PyDict_GetItemString(scope.get(), "plain_fn"));
    auto* closure_fn = reinterpret_cast<PyFunctionObject*>(
        PyDict_GetItemString(scope.get(), "closure_fn"));
    PyObject* inst = PyDict_GetItemString(scope.get(), "inst");
    V16_CHECK(plain_fn && closure_fn && inst);

    PyObject* raw_pco = PyFunction_GetCode(reinterpret_cast<PyObject*>(plain_fn));
    auto*     plain_co = reinterpret_cast<PyCodeObject*>(raw_pco);
    V16_CHECK(!island::has_active_observation(ts, plain_co));
    Py_ssize_t cu_len = 0;
    const uint16_t* cu = island::direct_code_units(plain_co, cu_len);
    if (island::is_active()) V16_CHECK(cu != nullptr && cu_len > 0);
    else V16_CHECK(cu == nullptr && cu_len == 0);

    if (island::is_active()) {
        owned iv(island::load_inline_dict_value(inst, Py_TYPE(inst), 0u));
        V16_CHECK(iv != nullptr && PyLong_AsLong(iv.get()) == 987);
    } else {
        V16_CHECK(island::load_inline_dict_value(inst, Py_TYPE(inst), 0u) == nullptr);
    }

    {
        owned v_seed(PyLong_FromLong(41)), v_loc(PyLong_FromLong(42));
        PyObject* locs_plain[2] = {v_seed.get(), v_loc.get()};
        PyErr_SetObject(PyExc_ValueError, v_loc.get());
        V16_CHECK(island::attach_frame_traceback(plain_fn, 4, locs_plain, 2u));
        owned raised(PyErr_GetRaisedException());
        V16_CHECK(raised != nullptr);
        owned tb(PyException_GetTraceback(raised.get()));
        V16_CHECK(tb != nullptr);
        owned frame(PyObject_GetAttrString(tb.get(), "tb_frame"));
        owned fcode(PyObject_GetAttrString(frame.get(), "f_code"));
        owned flocs(PyObject_GetAttrString(frame.get(), "f_locals"));
        V16_CHECK(fcode.get() == reinterpret_cast<PyObject*>(plain_co));
        PyObject* got_loc = PyMapping_GetItemString(flocs.get(), "local");
        owned got_guard(got_loc);
        V16_CHECK(got_loc != nullptr && PyLong_AsLong(got_loc) == 42);
    }
    {
        owned v_loc(PyLong_FromLong(42));
        PyObject* locs_clos[1] = {v_loc.get()};
        PyErr_SetObject(PyExc_ValueError, v_loc.get());
        V16_CHECK(island::attach_frame_traceback(closure_fn, 4, locs_clos, 1u));
        owned raised(PyErr_GetRaisedException());
        V16_CHECK(raised != nullptr);
        owned tb(PyException_GetTraceback(raised.get()));
        V16_CHECK(tb != nullptr);
        owned frame(PyObject_GetAttrString(tb.get(), "tb_frame"));
        owned flocs(PyObject_GetAttrString(frame.get(), "f_locals"));
        PyObject* got_loc = PyMapping_GetItemString(flocs.get(), "local");
        owned got_guard(got_loc);
        V16_CHECK(got_loc != nullptr && PyLong_AsLong(got_loc) == 42);
    }
    return true;
}

PyObject* run_all_tests(PyObject*, PyObject*) {
    try {
        const auto desc = probe_int_layout_desc();
        if (!desc.enabled || desc.digit_shift != PyLong_SHIFT || desc.non_size_bits != 3
            || desc.sign_mask != 3
            || desc.lv_tag_offset != offsetof(PyLongObject, long_value.lv_tag)
            || desc.ob_digit0_offset != offsetof(PyLongObject, long_value.ob_digit)) {
            if (!PyErr_Occurred()) PyErr_SetString(PyExc_AssertionError, "PyLong layout mismatch");
            return nullptr;
        }
        if (!test_compat() || !test_refs() || !test_exceptions() || !test_island()) return nullptr;
        Py_RETURN_NONE;
    } catch (const std::exception& exc) {
        PyErr_SetString(PyExc_RuntimeError, exc.what());
        return nullptr;
    }
}

PyMethodDef      methods[] = {{"run_all_tests", run_all_tests, METH_NOARGS, nullptr}, {}};
PyModuleDef_Slot slots[]   = {
#ifdef Py_GIL_DISABLED
    {Py_mod_gil, Py_MOD_GIL_NOT_USED},
#endif
    {}
};
#if defined(V16_MANIFEST_FALLBACK_PROBE)
#define V16_PROBE_MOD_NAME "py_manifest_fallback_probe"
#define V16_PROBE_INIT_FN  PyInit_py_manifest_fallback_probe
#else
#define V16_PROBE_MOD_NAME "py_manifest_probe"
#define V16_PROBE_INIT_FN  PyInit_py_manifest_probe
#endif

PyModuleDef module
    = {PyModuleDef_HEAD_INIT,
       V16_PROBE_MOD_NAME,
       nullptr,
       0,
       methods,
       slots,
       nullptr,
       nullptr,
       nullptr};
}   // namespace

PyMODINIT_FUNC V16_PROBE_INIT_FN() { return PyModuleDef_Init(&module); }
