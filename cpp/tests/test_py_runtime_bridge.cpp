// SPDX-License-Identifier: MIT
#include "runtime_bridge.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <span>

#include "substrate/arch_traits.hpp"
#include "substrate/prim/lower.hpp"
#include "substrate/prim/ssa_builder.hpp"
#include "substrate/runtime/code_pool.hpp"

using namespace v16;
using namespace v16::py;
using namespace v16::prim;
using namespace v16::substrate;

#define V16_CHECK(cond)                                   \
    do {                                                  \
        if (!(cond)) {                                    \
            PyErr_SetString(PyExc_AssertionError, #cond); \
            return false;                                 \
        }                                                 \
    } while (false)
#define V16_CHECK_PY(cond)                                                       \
    do {                                                                         \
        if (!(cond)) {                                                           \
            if (!PyErr_Occurred()) PyErr_SetString(PyExc_AssertionError, #cond); \
            return nullptr;                                                      \
        }                                                                        \
    } while (false)

namespace {
uint64_t raw(PyObject* obj) { return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(obj)); }

bool test_boxes() {
    PyObject* value = reinterpret_cast<PyObject*>(
        static_cast<uintptr_t>(py_box_i64(INT64_C(-9223372036854775807)))
    );
    V16_CHECK(value);
    int32_t error = 1;
    V16_CHECK(py_unbox_i64(raw(value), &error) == INT64_C(-9223372036854775807) && !error);
    Py_DECREF(value);
    for (PyObject* boolean : {Py_True, Py_False}) {
        const Py_ssize_t refcount = Py_REFCNT(boolean);
        V16_CHECK(py_unbox_i64(raw(boolean), &error) == 0 && error);
        V16_CHECK(Py_REFCNT(boolean) == refcount);
    }
    PyObject* one     = PyLong_FromLong(1);
    PyObject* eighty  = PyLong_FromLong(80);
    PyObject* shifted = PyNumber_Lshift(one, eighty);
    Py_DECREF(one);
    Py_DECREF(eighty);
    V16_CHECK(shifted);
    const Py_ssize_t refcount = Py_REFCNT(shifted);
    V16_CHECK(py_unbox_i64(raw(shifted), &error) == 0 && error);
    V16_CHECK(Py_REFCNT(shifted) == refcount);
    Py_DECREF(shifted);
    value = reinterpret_cast<PyObject*>(static_cast<uintptr_t>(py_box_f64(1.25)));
    V16_CHECK(value && py_unbox_f64(raw(value), &error) == 1.25 && !error);
    Py_DECREF(value);
    V16_CHECK(py_unbox_f64(raw(Py_True), &error) == 0.0 && error);
    return true;
}

bool check_close(double actual, double expected) {
    V16_CHECK(std::abs(actual - expected) < 1e-12);
    return true;
}

bool test_span(PyObject* owner, bool strided) {
    FrameSpanSlot source{};
    V16_CHECK(py_span_acquire_slot(&source, raw(owner), 0, V16_STREAM_READONLY, nullptr) == 0);
    const uint64_t source_arg = raw(reinterpret_cast<PyObject*>(&source));
    const int64_t  sum
        = py_stream_exec(static_cast<uint32_t>(PyStreamOp::SumF64), &source_arg, 1, 0);
    V16_CHECK(check_close(std::bit_cast<double>(sum), strided ? 5.0 : 12.0));
    const uint64_t dot_args[] = {source_arg, source_arg};
    const int64_t  dot = py_stream_exec(static_cast<uint32_t>(PyStreamOp::DotF64), dot_args, 2, 0);
    V16_CHECK(check_close(std::bit_cast<double>(dot), strided ? 14.5 : 41.0));

    PyObject* array_module = PyImport_ImportModule("array");
    V16_CHECK(array_module);
    PyObject* array_type = PyObject_GetAttrString(array_module, "array");
    Py_DECREF(array_module);
    PyObject* format = PyUnicode_FromString("d");
    PyObject* values = PyList_New(strided ? 2 : 4);
    V16_CHECK(array_type && format && values);
    for (Py_ssize_t i = 0; i < PyList_GET_SIZE(values); ++i) {
        PyList_SET_ITEM(values, i, PyFloat_FromDouble(0.0));
    }
    PyObject* output = PyObject_CallFunctionObjArgs(array_type, format, values, nullptr);
    Py_DECREF(array_type);
    Py_DECREF(format);
    Py_DECREF(values);
    V16_CHECK(output);
    const size_t  output_count = strided ? 2 : 4;
    FrameSpanSlot destination{};
    V16_CHECK(py_span_acquire_slot(&destination, raw(output), 0, 0, nullptr) == 0);
    const uint64_t scale_args[]
        = {source_arg, std::bit_cast<uint64_t>(2.0), std::bit_cast<uint64_t>(1.0)};
    V16_CHECK(
        py_stream_exec(
            static_cast<uint32_t>(PyStreamOp::ScaleBiasF64),
            scale_args,
            3,
            raw(reinterpret_cast<PyObject*>(&destination))
        )
        == static_cast<int64_t>(output_count)
    );
    for (size_t i = 0; i < output_count; ++i) {
        PyObject* item = PySequence_GetItem(output, static_cast<Py_ssize_t>(i));
        V16_CHECK(item);
        const double actual = PyFloat_AsDouble(item);
        Py_DECREF(item);
        const double x = strided ? (i == 0 ? 1.5 : 3.5) : (1.5 + i);
        V16_CHECK(check_close(actual, 2.0 * x + 1.0));
    }
    py_span_release_slot(&destination, nullptr);
    Py_DECREF(output);
    py_span_release_slot(&source, nullptr);
    return true;
}

bool test_native_status_entry() {
    dct8::lexical_scope      scope;
    substrate::compile_arena arena(scope);
    prim::prim_graph         graph(arena, 1u);
    prim::graph_builder      builder(graph);
    builder.set_block(0u);
    const auto                     value = builder.constant<int64_t>(42);
    const prim::val<prim::any_rep> result{value.id};
    builder.emit_return(std::span<const prim::val<prim::any_rep>>(&result, 1u));
    prim::lower_env    env{};
    prim::lower_config config{};
    config.abi      = prim::entry_abi::prim_status_out;
    config.qualname = "runtime_bridge_status_entry";
    prim::lower_result lower{};
    auto* unit = prim::compile_prim_unit(graph, env, config, substrate::host_arch(), &lower);
    V16_CHECK(lower.ok() && unit != nullptr && unit->entry_ptrs[0] != nullptr);
    using entry_fn            = uint32_t (*)(prim::prim_call_out*);
    auto                entry = reinterpret_cast<entry_fn>(unit->entry_ptrs[0]);
    prim::prim_call_out out{};
    V16_CHECK(entry(&out) == V16_STATUS_OK && out.status == V16_STATUS_OK);
    V16_CHECK(out.rets[0].i64 == 42);
    substrate::release_unit_pin(unit);
    return true;
}

bool test_deopt_boxed_arithmetic() {
    dct8::lexical_scope      scope;
    substrate::compile_arena arena(scope);
    prim::prim_graph         graph(arena, 1u);
    prim::graph_builder      builder(graph);
    builder.set_block(0u);
    PyObject* lhs_obj = PyLong_FromLongLong(INT64_C(1) << 62);
    PyObject* rhs_obj = PyLong_FromLongLong(INT64_C(1) << 62);
    V16_CHECK(lhs_obj && rhs_obj);
    const auto lhs = builder.constant<prim::obj_ref>(prim::obj_ref{raw(lhs_obj)});
    const auto rhs = builder.constant<prim::obj_ref>(prim::obj_ref{raw(rhs_obj)});
    const prim::val<prim::any_rep> args[] = {{lhs.id}, {rhs.id}};
    const auto                     add    = builder.call_direct<prim::obj_ref>(
        static_cast<uint16_t>(PyHostCallOp::Add), std::span<const prim::val<prim::any_rep>>(args, 2)
    );
    const uint32_t                 add_id = add.id;
    const prim::val<prim::any_rep> result{add_id};
    builder.emit_return(std::span<const prim::val<prim::any_rep>>(&result, 1u));
    prim::cutpoint_desc cp{};
    cp.cutpoint_id    = 0u;
    cp.resume_prim_pc = add_id;
    V16_CHECK(graph.cutpoints.push_back(cp));
    const prim::prim_graph* frozen = prim::freeze_prim_graph(graph);
    V16_CHECK(frozen);
    PyDeoptContext context{};
    context.frozen_resume_g     = frozen;
    const prim::val_rep ret_rep = prim::val_rep::obj_ref;
    context.ret_reps            = std::span<const prim::val_rep>(&ret_rep, 1u);
    prim::prim_call_out          out{};
    substrate::deopt_spill_frame frame{};
    frame.call_out             = &out;
    frame.cutpoint_id          = 0u;
    const Py_ssize_t lhs_count = Py_REFCNT(lhs_obj);
    const Py_ssize_t rhs_count = Py_REFCNT(rhs_obj);
    V16_CHECK(py_on_deopt_spill_frame(&frame, &context) == V16_STATUS_BOXED);
    PyObject* result_obj = reinterpret_cast<PyObject*>(static_cast<uintptr_t>(out.rets[0].obj_ref));
    V16_CHECK(PyLong_Check(result_obj));
    PyObject* expected = PyLong_FromUnsignedLongLong(UINT64_C(1) << 63);
    V16_CHECK(expected);
    V16_CHECK(PyObject_RichCompareBool(result_obj, expected, Py_EQ) == 1);
    Py_DECREF(expected);
    V16_CHECK(Py_REFCNT(lhs_obj) == lhs_count && Py_REFCNT(rhs_obj) == rhs_count);
    Py_DECREF(result_obj);
    Py_DECREF(lhs_obj);
    Py_DECREF(rhs_obj);
    prim::free_frozen_prim_graph(const_cast<prim::prim_graph*>(frozen));
    return true;
}


bool test_live_frame_cs_and_span_cleanup_on_deopt(PyObject* dict, PyObject* arr) {
    dct8::lexical_scope      scope;
    substrate::compile_arena arena(scope);
    prim::prim_graph         resume_g(arena, 0u);
    prim::graph_builder      resume_builder(resume_g);
    resume_builder.set_block(0u);
    const auto                     ret = resume_builder.constant<int64_t>(919);
    const prim::val<prim::any_rep> ret_value{ret.id};
    resume_builder.emit_return(std::span<const prim::val<prim::any_rep>>(&ret_value, 1));
    prim::cutpoint_desc resume_cp0{};
    resume_cp0.cutpoint_id         = 0;
    resume_cp0.resume_prim_pc      = ret.id;
    prim::cutpoint_desc resume_cp1 = resume_cp0;
    resume_cp1.cutpoint_id         = 1;
    resume_cp1.active_cs_mask      = 1;
    resume_cp1.active_span_mask    = 1;
    V16_CHECK(resume_g.cutpoints.push_back(resume_cp0));
    V16_CHECK(resume_g.cutpoints.push_back(resume_cp1));
    const prim::prim_graph* frozen = prim::freeze_prim_graph(resume_g);
    V16_CHECK(frozen);

    prim::prim_graph       opt_g(arena, 1u);
    prim::slot_ssa_builder ssa(opt_g, 1u);
    ssa.begin_block(0u);
    const auto flag     = ssa.bind_entry_param(0u, prim::val_rep::i64);
    auto&      builder  = ssa.emit();
    const auto dict_val = builder.constant<prim::obj_ref>(prim::obj_ref{raw(dict)});
    const auto arr_val  = builder.constant<prim::obj_ref>(prim::obj_ref{raw(arr)});
    const auto cs       = builder.critical_enter(dict_val, {}, 0u);
    const auto span     = builder.span_acquire(arr_val, 0u, sizeof(double), 0u);
    const auto zero     = builder.constant<int64_t>(0);
    const auto condition
        = builder.compare<int64_t>(prim::cmp_pred::ne, prim::val<int64_t>{flag.id}, zero);
    builder.guard_pred(condition, 1u);
    builder.span_release(span);
    builder.critical_exit(cs);
    builder.emit_return();
    V16_CHECK(ssa.finalize());
    prim::cutpoint_desc cp0{};
    cp0.cutpoint_id      = 0;
    cp0.resume_prim_pc   = span.id;
    cp0.active_cs_mask   = 1;
    cp0.active_span_mask = 0;
    prim::cutpoint_desc cp1{};
    cp1.cutpoint_id      = 1;
    cp1.resume_prim_pc   = condition.id;
    cp1.active_cs_mask   = 1;
    cp1.active_span_mask = 1;
    V16_CHECK(opt_g.cutpoints.push_back(cp0));
    V16_CHECK(opt_g.cutpoints.push_back(cp1));
    PyDeoptContext deopt_ctx{};
    deopt_ctx.frozen_resume_g = frozen;
    prim::lower_env env{};
    env.cs_slot_bytes        = sizeof(FrameCsSlot);
    env.span_slot_bytes      = sizeof(FrameSpanSlot);
    env.cs_enter_slot_fn     = py_cs_enter_slot;
    env.cs_exit_slot_fn      = py_cs_exit_slot;
    env.span_acquire_slot_fn = py_span_acquire_slot;
    env.span_release_slot_fn = py_span_release_slot;
    env.on_deopt_spill_frame = py_on_deopt_spill_frame;
    env.deopt_ctx            = &deopt_ctx;
    prim::lower_config config{};
    config.abi      = prim::entry_abi::prim_status_out;
    config.qualname = "runtime_bridge_live_frame_deopt";
    prim::lower_result lower{};
    auto* unit = prim::compile_prim_unit(opt_g, env, config, substrate::host_arch(), &lower);
    V16_CHECK(lower.ok() && unit && unit->entry_ptrs[0]);
    deopt_ctx.res_layout = lower.res_layout;
    using entry_fn       = uint32_t (*)(uint64_t, prim::prim_call_out*);
    prim::prim_call_out out{};
    const auto          entry  = reinterpret_cast<entry_fn>(unit->entry_ptrs[0]);
    const uint32_t      status = entry(0, &out);
    substrate::release_unit_pin(unit);
    prim::free_frozen_prim_graph(const_cast<prim::prim_graph*>(frozen));
    V16_CHECK(status == V16_STATUS_BOXED && out.status == V16_STATUS_BOXED);
    PyObject* boxed = reinterpret_cast<PyObject*>(static_cast<uintptr_t>(out.rets[0].obj_ref));
    V16_CHECK(boxed && PyLong_AsLong(boxed) == 919);
    Py_DECREF(boxed);
    PyObject* appended = PyObject_CallMethod(arr, "append", "d", 9.0);
    V16_CHECK(appended);
    Py_DECREF(appended);
    FrameCsSlot slot{};
    py_cs_enter_slot(&slot, raw(dict), 0, 0);
    py_cs_exit_slot(&slot);
    return true;
}

bool test_deopt_i64_overflow_promotion_chained() {
    dct8::lexical_scope      scope;
    substrate::compile_arena arena(scope);
    prim::prim_graph         graph(arena, 1u);
    prim::slot_ssa_builder   ssa(graph, 1u);
    ssa.begin_block(0u);
    auto&      builder = ssa.emit();
    const auto a       = builder.constant<int64_t>(INT64_MAX);
    const auto b       = builder.constant<int64_t>(1);
    const auto three   = builder.constant<int64_t>(3);
    const auto zero    = builder.constant<int64_t>(0);
    const auto sum
        = builder.binary<int64_t>(prim::binary_kind::add, a, b, prim::ovf_policy::deopt_on_ovf, 0u);
    ssa.write_local(0u, 0u, prim::val<prim::any_rep>{sum.id});
    const auto loaded  = ssa.read_local(0u, 0u, prim::val_rep::i64);
    const auto product = builder.binary<int64_t>(
        prim::binary_kind::mul,
        prim::val<int64_t>{loaded.id},
        three,
        prim::ovf_policy::deopt_on_ovf,
        0u
    );
    const auto                     gt = builder.compare<int64_t>(prim::cmp_pred::gt, product, zero);
    const auto                     sel = builder.select<int64_t>(gt, product, zero);
    const prim::val<prim::any_rep> result{sel.id};
    builder.emit_return(std::span<const prim::val<prim::any_rep>>(&result, 1u));
    V16_CHECK(ssa.finalize());
    prim::cutpoint_desc cp{};
    cp.cutpoint_id    = 0u;
    cp.resume_prim_pc = sum.id;
    V16_CHECK(graph.cutpoints.push_back(cp));
    const prim::prim_graph* frozen = prim::freeze_prim_graph(graph);
    V16_CHECK(frozen);
    PyDeoptContext context{};
    context.frozen_resume_g     = frozen;
    const prim::val_rep ret_rep = prim::val_rep::i64;
    context.ret_reps            = std::span<const prim::val_rep>(&ret_rep, 1u);
    prim::prim_call_out          out{};
    substrate::deopt_spill_frame frame{};
    frame.call_out    = &out;
    frame.cutpoint_id = 0u;
    V16_CHECK(py_on_deopt_spill_frame(&frame, &context) == V16_STATUS_BOXED);
    V16_CHECK(!PyErr_Occurred());
    PyObject* actual = reinterpret_cast<PyObject*>(static_cast<uintptr_t>(out.rets[0].obj_ref));
    V16_CHECK(actual && PyLong_Check(actual));
    PyObject* expected = PyLong_FromString(const_cast<char*>("27670116110564327424"), nullptr, 10);
    V16_CHECK(expected);
    V16_CHECK(PyObject_RichCompareBool(actual, expected, Py_EQ) == 1);
    Py_DECREF(expected);
    Py_DECREF(actual);
    prim::free_frozen_prim_graph(const_cast<prim::prim_graph*>(frozen));
    return true;
}

bool test_deopt_division_by_zero() {
    dct8::lexical_scope      scope;
    substrate::compile_arena arena(scope);
    prim::prim_graph         graph(arena, 1u);
    prim::graph_builder      builder(graph);
    builder.set_block(0u);
    const auto      lhs = builder.constant<int64_t>(7);
    const auto      rhs = builder.constant<int64_t>(0);
    prim::prim_node div{};
    div.op                                = static_cast<uint8_t>(prim::prim_op::divmod_floor);
    div.rep                               = prim::val_rep::i64;
    div.subop                             = static_cast<uint8_t>(prim::divmod_kind::floor_div);
    div.lhs                               = lhs.id;
    div.rhs                               = rhs.id;
    const uint32_t                 div_id = graph.emit_inst(0u, div, {});
    const prim::val<prim::any_rep> result{div_id};
    builder.emit_return(std::span<const prim::val<prim::any_rep>>(&result, 1u));
    prim::cutpoint_desc cp{};
    cp.cutpoint_id    = 0u;
    cp.resume_prim_pc = div_id;
    V16_CHECK(graph.cutpoints.push_back(cp));
    const prim::prim_graph* frozen = prim::freeze_prim_graph(graph);
    V16_CHECK(frozen);
    PyDeoptContext context{};
    context.frozen_resume_g     = frozen;
    const prim::val_rep ret_rep = prim::val_rep::i64;
    context.ret_reps            = std::span<const prim::val_rep>(&ret_rep, 1u);
    prim::prim_call_out          out{};
    substrate::deopt_spill_frame frame{};
    frame.call_out = &out;
    V16_CHECK(py_on_deopt_spill_frame(&frame, &context) == V16_STATUS_EXC);
    V16_CHECK(out.status == V16_STATUS_EXC && PyErr_ExceptionMatches(PyExc_ZeroDivisionError));
    PyErr_Clear();
    prim::free_frozen_prim_graph(const_cast<prim::prim_graph*>(frozen));
    return true;
}

bool test_deopt_caught_exception_clears_pyerr() {
    dct8::lexical_scope      scope;
    substrate::compile_arena arena(scope);
    prim::prim_graph         graph(arena, 0u);
    prim::graph_builder      builder(graph);
    builder.set_block(0u);
    builder.set_loc(4u, 0);
    const auto      lhs = builder.constant<int64_t>(7);
    const auto      rhs = builder.constant<int64_t>(0);
    prim::prim_node div{};
    div.op                                 = static_cast<uint8_t>(prim::prim_op::divmod_floor);
    div.rep                                = prim::val_rep::i64;
    div.subop                              = static_cast<uint8_t>(prim::divmod_kind::floor_div);
    div.lhs                                = lhs.id;
    div.rhs                                = rhs.id;
    const uint32_t                 div_id  = graph.emit_inst(0u, div, {});
    const auto                     ignored = builder.constant<int64_t>(0);
    const prim::val<prim::any_rep> ignored_value{ignored.id};
    builder.emit_return(std::span<const prim::val<prim::any_rep>>(&ignored_value, 1u));
    builder.set_block(1u);
    const auto                     ret = builder.constant<int64_t>(77);
    const prim::val<prim::any_rep> ret_value{ret.id};
    builder.emit_return(std::span<const prim::val<prim::any_rep>>(&ret_value, 1u));
    V16_CHECK(graph.exc_ranges.push_back(prim::exc_range{0u, 8u, 1u, 0u, 0u, 0u}));
    prim::cutpoint_desc cp{};
    cp.cutpoint_id    = 0u;
    cp.resume_prim_pc = div_id;
    V16_CHECK(graph.cutpoints.push_back(cp));
    const prim::prim_graph* frozen = prim::freeze_prim_graph(graph);
    V16_CHECK(frozen);
    PyDeoptContext context{};
    context.frozen_resume_g = frozen;
    prim::prim_call_out          out{};
    substrate::deopt_spill_frame frame{};
    frame.call_out    = &out;
    frame.cutpoint_id = 0u;
    V16_CHECK(py_on_deopt_spill_frame(&frame, &context) == V16_STATUS_BOXED);
    V16_CHECK(!PyErr_Occurred());
    PyObject* result = reinterpret_cast<PyObject*>(static_cast<uintptr_t>(out.rets[0].obj_ref));
    V16_CHECK(result && PyLong_Check(result) && PyLong_AsLong(result) == 77);
    Py_DECREF(result);
    prim::free_frozen_prim_graph(const_cast<prim::prim_graph*>(frozen));
    return true;
}

bool test_readonly_rejection() {
    PyObject* bytes = PyBytes_FromStringAndSize(nullptr, 16);
    V16_CHECK(bytes);
    FrameSpanSlot slot{};
    V16_CHECK(py_span_acquire_slot(&slot, raw(bytes), 0, 0, nullptr) == -1);
    V16_CHECK(!PyErr_Occurred());
    Py_DECREF(bytes);
    return true;
}
}   // namespace

static PyObject* cs_worker(PyObject*, PyObject* args) {
    PyObject *dict, *list;
    V16_CHECK_PY(PyArg_ParseTuple(args, "OO", &dict, &list));
    for (int n = 0; n < 1000; ++n) {
        FrameCsSlot one{};
        py_cs_enter_slot(&one, raw(dict), 0, 0);
        py_cs_exit_slot(&one);
        FrameCsSlot two{};
        py_cs_enter_slot(&two, raw(dict), raw(list), 0);
        py_cs_exit_slot(&two);
    }
    Py_RETURN_NONE;
}

static PyObject* run_all_tests(PyObject*, PyObject*) {
    V16_CHECK_PY(test_boxes());
    PyObject* array_module = PyImport_ImportModule("array");
    if (!array_module) return nullptr;
    PyObject* type = PyObject_GetAttrString(array_module, "array");
    Py_DECREF(array_module);
    PyObject* code   = PyUnicode_FromString("d");
    PyObject* values = Py_BuildValue("[dddd]", 1.5, 2.5, 3.5, 4.5);
    PyObject* arr    = PyObject_CallFunctionObjArgs(type, code, values, nullptr);
    Py_DECREF(type);
    Py_DECREF(code);
    Py_DECREF(values);
    if (!arr) return nullptr;
    V16_CHECK_PY(test_span(arr, false));
    PyObject* globals = PyDict_New();
    V16_CHECK_PY(globals && PyDict_SetItemString(globals, "a", arr) == 0);
    PyObject* view = PyRun_String("eval('memoryview(a)[::2]')", Py_eval_input, globals, globals);
    Py_DECREF(globals);
    V16_CHECK_PY(view);
    V16_CHECK_PY(test_span(view, true));
    Py_DECREF(view);
    V16_CHECK_PY(test_native_status_entry());
    V16_CHECK_PY(test_deopt_boxed_arithmetic());
    V16_CHECK_PY(test_deopt_i64_overflow_promotion_chained());
    PyObject* deopt_dict = PyDict_New();
    V16_CHECK_PY(deopt_dict && test_live_frame_cs_and_span_cleanup_on_deopt(deopt_dict, arr));
    Py_DECREF(deopt_dict);
    V16_CHECK_PY(test_deopt_division_by_zero());
    V16_CHECK_PY(test_deopt_caught_exception_clears_pyerr());
    V16_CHECK_PY(test_readonly_rejection());
    PyObject* append_result = PyObject_CallMethod(arr, "append", "d", 5.0);
    V16_CHECK_PY(append_result);
    Py_DECREF(append_result);
    PyObject* dict = PyDict_New();
    PyObject* list = PyList_New(0);
    V16_CHECK_PY(dict && list);
    PyObject* thread_globals = PyDict_New();
    V16_CHECK_PY(
        thread_globals && PyDict_SetItemString(thread_globals, "dict_obj", dict) == 0
        && PyDict_SetItemString(thread_globals, "list_obj", list) == 0
    );
    PyObject* threaded = PyRun_String(
        "import threading, py_runtime_bridge_probe\n"
        "workers = [threading.Thread(target=py_runtime_bridge_probe._cs_worker, args=(dict_obj, "
        "list_obj)) for _ in range(4)]\n"
        "[worker.start() for worker in workers]\n"
        "[worker.join() for worker in workers]",
        Py_file_input,
        thread_globals,
        thread_globals
    );
    Py_DECREF(thread_globals);
    V16_CHECK_PY(threaded);
    Py_DECREF(threaded);
    Py_DECREF(dict);
    Py_DECREF(list);
    Py_DECREF(arr);
    Py_RETURN_NONE;
}

static PyMethodDef methods[]
    = {{"run_all_tests", run_all_tests, METH_NOARGS, "Run runtime bridge tests."},
       {"_cs_worker", cs_worker, METH_VARARGS, "Exercise critical sections on a Python thread."},
       {nullptr, nullptr, 0, nullptr}};
static PyModuleDef module
    = {PyModuleDef_HEAD_INIT,
       "py_runtime_bridge_probe",
       nullptr,
       -1,
       methods,
       nullptr,
       nullptr,
       nullptr,
       nullptr};
PyMODINIT_FUNC PyInit_py_runtime_bridge_probe() {
    PyObject* mod = PyModule_Create(&module);
#ifdef Py_GIL_DISABLED
    if (mod != nullptr && PyUnstable_Module_SetGIL(mod, Py_MOD_GIL_NOT_USED) < 0) {
        Py_DECREF(mod);
        return nullptr;
    }
#endif
    return mod;
}
